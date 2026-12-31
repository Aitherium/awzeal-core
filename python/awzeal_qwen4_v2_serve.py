#!/usr/bin/env python3
"""
awzeal_qwen4_v2_serve.py — High-Concurrency Continuous-Batching + 1M-Context QSA Server for AitherZeal-35B

Drives pure-CUDA libawzeal_qwen4_v2.so (sm_120 RTX 5090 / sm_121 DGX Spark):
  - Multi-slot continuous batching (B = 1..16 concurrent users in ONE GPU forward pass + bucketed CUDA Graphs)
  - Priority-preemptible chunked prefill (64-token slices -> interactive requests jump ahead of long prefills)
  - Shared Paged KV Pool (64 tokens/page) with Hadamarized 1.58-bit TurboQuant KV (3.20 GiB @ 1,048,576 ctx!)
    or lossless FP16 KV (--kv-quant fp16), or 3-bit register-fused tq3 KV (--kv-cache tq3 / AWZEAL_KV_BITS=3),
    or exact-FP16-K + 3-bit-V k16v3 KV (--kv-cache k16v3; 12.81 GiB @ 1M)
  - Native Qwen4 QSA Sparse Indexer (4x pooled keys, top_k=2048) -> O(1) attention decode up to 1,048,576 tokens
  - Zero runtime dependencies beyond Python 3.11 stdlib (+ optional numpy for fast high-temp sampling)
"""
from __future__ import annotations

import argparse
import ctypes
import heapq
import hmac
import json
import math
import mmap
import os
import queue
import random
import re
import select
import signal
import socket
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, List, Optional

_WIN_DLL_HANDLES: list[Any] = []


def register_windows_dll_dirs(*lib_paths: str | None) -> list[str]:
    """Register DLL search paths on Windows so ctypes.CDLL resolves CUDA runtime DLLs (R6)."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return []
    candidates: list[Path] = []
    for lp in lib_paths:
        if lp:
            try:
                p = Path(lp).expanduser().resolve()
                candidates.append(p.parent if p.suffix else p)
            except OSError:
                pass
    for env_k in sorted(os.environ.keys(), reverse=True):
        if env_k == "CUDA_PATH" or env_k.startswith("CUDA_PATH_V"):
            val = os.environ.get(env_k, "").strip()
            if val:
                candidates.append(Path(val) / "bin")
    nv_root = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA"
    if nv_root.is_dir():
        for ver_dir in sorted(nv_root.iterdir(), reverse=True):
            if (ver_dir / "bin").is_dir():
                candidates.append(ver_dir / "bin")
    for raw_entry in os.environ.get("PATH", "").split(os.pathsep):
        entry = raw_entry.strip().strip('"')
        if not entry:
            continue
        p = Path(entry)
        if p.is_dir() and (any(p.glob("cublas64_*.dll")) or any(p.glob("cudart64_*.dll"))):
            candidates.append(p)
    added: list[str] = []
    seen: set[str] = set()
    for d in candidates:
        try:
            key = str(d.resolve())
        except OSError:
            key = str(d)
        if key in seen or not d.is_dir():
            continue
        seen.add(key)
        try:
            _WIN_DLL_HANDLES.append(os.add_dll_directory(key))
            added.append(key)
        except OSError:
            pass
    return added

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from awzeal_qwen4_engine import (
    PLE_TYPE_NAMES,
    Qwen4Tokenizer,
    bind_ple_type,
    format_qwen4_messages,
    mmap_base_addr,
    mmap_readonly,
    open_binary_ro,
    parse_gguf,
    pread_portable,
    resolve_ple_source,
)
try:
    from awzeal_ple_cache import AwzealMmapPle, AwzealSsdPleCache, resolve_ple_profile
except ImportError:  # pragma: no cover
    AwzealMmapPle = None  # type: ignore[misc,assignment]
    AwzealSsdPleCache = None  # type: ignore[misc,assignment]
    resolve_ple_profile = None  # type: ignore[assignment]
try:
    from awzeal_qwen4_engine import (
        Qwen4MultimodalPrefill,
        VisionUnavailableError,
        build_qwen4_multimodal_prefill,
        message_contains_vision_input,
    )
except ImportError:  # pragma: no cover - backward compat with older engine copies
    Qwen4MultimodalPrefill = Any  # type: ignore[misc,assignment]
    build_qwen4_multimodal_prefill = None  # type: ignore[assignment]

    class VisionUnavailableError(ValueError):  # type: ignore[no-redef]
        pass

    def message_contains_vision_input(msg: object) -> bool:
        if not isinstance(msg, dict):
            return False
        if isinstance(msg.get("images"), list) and msg["images"]:
            return True
        content = msg.get("content")
        if not isinstance(content, list):
            return False
        for part in content:
            if isinstance(part, dict):
                pt = str(part.get("type") or "").strip().lower()
                if pt in ("image_url", "image", "input_image", "video_url", "video", "input_video") or "image_url" in part or "image" in part:
                    return True
        return False
try:  # dynexp helper (older engine modules lack it -> fixed 256)
    from awzeal_qwen4_engine import gguf_expert_count
except ImportError:  # pragma: no cover
    def gguf_expert_count(meta, tensors=None, default=256):  # type: ignore[misc]
        return int(meta.get("qwen4exp.expert_count", default))
from awzeal_prefix_kv import PrefixKV, compute_model_sig
from awzeal_constrained import (
    TokenConstraint,
    build_request_constraint,
    normalize_offered_tools,
    parse_response_format,
    validate_json_against_schema,
)

_THINK_BLOCK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)
_TOOL_CALL_RE = re.compile(r"<tool_call>([\s\S]*?)</tool_call>", re.IGNORECASE)
_FUNC_BLOCK_RE = re.compile(r"<function=([^>\s]+)\s*>([\s\S]*?)</function>", re.IGNORECASE)
_FUNC_UNCLOSED_RE = re.compile(r"<function=([^>\s]+)\s*>([\s\S]*)$", re.IGNORECASE)
_INVOKE_BLOCK_RE = re.compile(
    r'<invoke\s+name=["\']([^"\']+)["\']\s*>([\s\S]*?)</invoke>',
    re.IGNORECASE,
)
_INVOKE_PARAM_RE = re.compile(
    r'<parameter\s+name=["\']([^"\']+)["\']\s*>([\s\S]*?)</parameter>',
    re.IGNORECASE,
)
_PARAM_SAFE_RE = re.compile(
    r"<parameter=([^>\s]+)\s*>([\s\S]*?)</parameter>(?=\s*(?:<parameter=|</function>|</tool_call>|\Z))",
    re.IGNORECASE,
)
_PARAM_FALLBACK_RE = re.compile(r"<parameter=([^>\s]+)\s*>([\s\S]*?)</parameter>", re.IGNORECASE)
_BRACKET_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_VOCAB = 248320
_MASK64 = (1 << 64) - 1

_FEATURE_BITS = (("moe_coalesced", 1), ("prefix_kv", 2), ("spec_api", 4), ("det_topk", 8), ("lb2b_kernels", 16),
                 ("prefill_race_fix", 32), ("pkv_cow_write_guard", 64), ("spec_ready", 128), ("lb2b_loaded", 256),
                 ("lb2_v3_kernels", 512), ("lb2_hybrid_loaded", 1024), ("mtp_ready", 2048),
                 ("mmproj_api", 4096), ("vision_ready", 8192), ("dflash2_ready", 16384))


def _engine_features(engine: Any) -> dict[str, Any]:
    """Feature report of the loaded engine library (unified lib exports q4_unified_features; others are inferred)."""
    lib = engine.lib
    if hasattr(lib, "q4_unified_features"):
        lib.q4_unified_features.argtypes = [ctypes.c_void_p]
        lib.q4_unified_features.restype = ctypes.c_int
        bits = int(lib.q4_unified_features(engine.handle))
        out: dict[str, Any] = {k: bool(bits & b) for k, b in _FEATURE_BITS}
        out["unified"] = True
        out["bits"] = bits
        out["n_experts"] = int(getattr(engine, "n_experts", 256))
        return out
    return {"unified": False, "prefix_kv_api": hasattr(lib, "q4_pkv_enabled"), "spec_api": hasattr(lib, "q4_spec_step")}


def _coerce_xml_param_value(raw_val: str) -> Any:
    """Coerce an XML <parameter=k>v</parameter> payload via JSON (int/float/bool/null/array/object) or keep str."""
    trimmed = raw_val.strip()
    if not trimmed:
        return ""
    try:
        return json.loads(trimmed)
    except Exception:
        return trimmed


def _make_tool_call(name: str, args_val: Any) -> dict[str, Any]:
    args_str = args_val if isinstance(args_val, str) else json.dumps(args_val, ensure_ascii=False)
    return {
        "id": f"call_{uuid.uuid4().hex[:12]}",
        "type": "function",
        "function": {"name": name, "arguments": args_str},
    }


def _extract_offered_tool_names(tools: Any) -> Optional[set[str]]:
    """Return the set of tool names offered in an OpenAI `tools` payload, or None when unrestricted."""
    if not tools or not isinstance(tools, list):
        return None
    names: set[str] = set()
    for t in tools:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = str(fn.get("name") or "").strip()
        if name:
            names.add(name)
    return names if names else None


def _parse_xml_function_blocks(
    text: str,
    allowed_tool_names: Optional[set[str]] = None,
) -> list[dict[str, Any]]:
    """Parse one or more `<function=name><parameter=k>v</parameter></function>` blocks into OpenAI tool_calls."""
    matches = list(_FUNC_BLOCK_RE.finditer(text))
    if not matches and "<function=" in text and "</parameter>" in text:
        m_unclosed = _FUNC_UNCLOSED_RE.search(text)
        if m_unclosed:
            matches = [m_unclosed]
    calls: list[dict[str, Any]] = []
    for fm in matches:
        fn_name = fm.group(1).strip()
        if not fn_name:
            continue
        if allowed_tool_names is not None and fn_name not in allowed_tool_names:
            continue
        body = fm.group(2)
        p_matches = list(_PARAM_SAFE_RE.finditer(body))
        if not p_matches and "<parameter=" in body:
            p_matches = list(_PARAM_FALLBACK_RE.finditer(body))
        params: dict[str, Any] = {}
        for pm in p_matches:
            key = pm.group(1).strip()
            if not key:
                continue
            params[key] = _coerce_xml_param_value(pm.group(2))
        calls.append(_make_tool_call(fn_name, params))
    if not calls and "<invoke" in text.lower():
        for im in _INVOKE_BLOCK_RE.finditer(text):
            fn_name = im.group(1).strip()
            if not fn_name:
                continue
            if allowed_tool_names is not None and fn_name not in allowed_tool_names:
                continue
            params = {}
            for pm in _INVOKE_PARAM_RE.finditer(im.group(2)):
                key = pm.group(1).strip()
                if key:
                    params[key] = _coerce_xml_param_value(pm.group(2))
            calls.append(_make_tool_call(fn_name, params))
    return calls


def _parse_single_tool_block(
    inner: str,
    allowed_tool_names: Optional[set[str]] = None,
) -> list[dict[str, Any]]:
    """Parse a single `<tool_call>` body: JSON, bracketed `[name]\\n{json}`, or XML `<function=...>`."""
    trimmed = inner.strip()
    if not trimmed:
        return []

    # 1. JSON format: {"name": "...", "arguments": {...}}
    try:
        obj = json.loads(trimmed)
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and obj["name"].strip():
            fn_name = obj["name"].strip()
            if allowed_tool_names is not None and fn_name not in allowed_tool_names:
                return []
            return [_make_tool_call(fn_name, obj.get("arguments", {}))]
    except Exception:
        pass

    # 2. Bracketed format: [tool_name]\n{"arg": ...}
    if trimmed.startswith("[") and "]" in trimmed:
        close_br = trimmed.find("]")
        fn_name = trimmed[1:close_br].strip()
        if fn_name and _BRACKET_NAME_RE.match(fn_name):
            if allowed_tool_names is not None and fn_name not in allowed_tool_names:
                return []
            after = trimmed[close_br + 1:].strip()
            if not after:
                return [_make_tool_call(fn_name, {})]
            try:
                av = json.loads(after)
                if isinstance(av, dict):
                    return [_make_tool_call(fn_name, av)]
            except Exception:
                pass

    # 3. Qwen / AitherZeal XML format: <function=name> or <invoke name="name">
    if "<function=" in trimmed.lower() or "<invoke" in trimmed.lower():
        return _parse_xml_function_blocks(trimmed, allowed_tool_names=allowed_tool_names)

    return []


def _pkv_mix(h: int, v: int) -> int:
    """64-bit splitmix64-style mixing matching `pkv_mix()` in `src/cuda/awzeal_prefix_kv.cuh`."""
    h &= _MASK64
    v &= _MASK64
    h ^= (v + 0x9E3779B97F4A7C15 + ((h << 6) & _MASK64) + (h >> 2)) & _MASK64
    h ^= h >> 31
    h = (h * 0xBF58476D1CE4E5B9) & _MASK64
    h ^= h >> 27
    h = (h * 0x94D049BB133111EB) & _MASK64
    h ^= h >> 33
    return h


def _llround_half_away(x: float) -> int:
    """Round halfway cases away from zero, matching C `llround()` and Rust `f64::round()`."""
    return int(math.floor(x + 0.5)) if x >= 0.0 else int(math.ceil(x - 0.5))


def _compute_lora_key(lora_scales: Optional[dict[int, float]]) -> int:
    """Canonical 64-bit Prefix-KV key for active per-request LoRA scales (0 when empty).

    Matches `pkv_compute_slot_lora_key()` in `src/cuda/awzeal_prefix_kv.cuh` and
    `compute_lora_key()` in `rust/awzeal-d/crates/zeal-server/src/prefix_kv.rs` bit-for-bit
    so `q4_pkv_restore()` preserves active slot LoRA scales (`preserve_lora=1`).
    """
    if not lora_scales:
        return 0
    h = 0xCBF29CE484222325
    any_active = False
    for aid, sc in sorted((int(k), v) for k, v in lora_scales.items()):
        # Match C `float s = ls->h_slot_scales[slot][a]` (IEEE-754 float32 stored via q4_lora_set_slot_scale)
        s = float(ctypes.c_float(float(sc)).value)
        if abs(s) <= 1e-8:
            continue
        q = _llround_half_away(s * 10000.0)
        if q == 0:
            continue
        any_active = True
        word = ((aid & 0xFFFFFFFF) << 32) | (q & 0xFFFFFFFF)
        h = _pkv_mix(h, word)
    if not any_active:
        return 0
    return 1 if h == 0 else h


def parse_lora_ids_header(raw: Optional[str]) -> List[tuple[str, float]]:
    """Parse `X-Awzeal-Lora-Ids` HTTP header into ordered `(raw_id, scale)` pairs.

    Supports comma-separated adapter IDs/names and optional `id=scale` syntax
    (e.g. `"0, 2"`, `"0=0.75, 1=0.5"`, `"metaskills=0.8, 2"`).
    Empty or whitespace-only values return `[]`. Raises `ValueError` on malformed tokens.
    """
    if raw is None:
        return []
    text = str(raw).strip()
    if not text:
        return []
    out: List[tuple[str, float]] = []
    for part in text.split(","):
        item = part.strip()
        if not item:
            continue
        if "=" in item:
            lhs, rhs = item.split("=", 1)
            raw_id = lhs.strip()
            raw_scale = rhs.strip()
            if not raw_id:
                raise ValueError(f"Empty LoRA adapter id in X-Awzeal-Lora-Ids item {item!r}")
            try:
                sc = float(raw_scale)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid LoRA scale {raw_scale!r} for adapter {raw_id!r} in X-Awzeal-Lora-Ids"
                ) from exc
            if not math.isfinite(sc):
                raise ValueError(
                    f"Non-finite LoRA scale {raw_scale!r} for adapter {raw_id!r} in X-Awzeal-Lora-Ids"
                )
            out.append((raw_id, sc))
        else:
            out.append((item, 1.0))
    return out


def _has_unclosed_tool_call(text: str) -> bool:
    """Return True if `text` opened a tool call tag (`<tool_call>`, `<function=`, `<invoke`) not yet closed."""
    if not text:
        return False
    low = text.lower()
    for open_tok, close_tok in (
        ("<tool_call>", "</tool_call>"),
        ("<function=", "</function>"),
        ("<invoke", "</invoke>"),
    ):
        oi = low.rfind(open_tok)
        if oi != -1 and low.find(close_tok, oi + len(open_tok)) == -1:
            return True
    return False


_STREAM_TOOL_OPENERS: tuple[str, ...] = ("<tool_call>", "<function=", "<invoke", "<think>")
_STREAM_TOOL_CLOSERS: tuple[tuple[str, str], ...] = (
    ("<tool_call>", "</tool_call>"),
    ("<function=", "</function>"),
    ("<invoke", "</invoke>"),
)


def _trailing_tag_prefix_len(text: str, tags: tuple[str, ...]) -> int:
    """Return length of the longest suffix of `text` that is a strict prefix of any tag in `tags`."""
    if not text:
        return 0
    low = text.lower()
    max_hold = 0
    for tag in tags:
        lim = min(len(low), len(tag) - 1)
        for k in range(lim, 0, -1):
            if low.endswith(tag[:k]):
                if k > max_hold:
                    max_hold = k
                break
    return max_hold


def _looks_like_tool_payload(raw_buf: str) -> bool:
    """Return True if a buffered tool-tag block looks like an actual tool-call payload (JSON/XML/bracketed),
    rather than literal prose mentioning `<tool_call>`."""
    s = (raw_buf or "").strip()
    low = s.lower()
    if low.startswith("<tool_call>"):
        inner = s[len("<tool_call>"):].strip()
        if inner.lower().endswith("</tool_call>"):
            inner = inner[:-len("</tool_call>")].strip()
        if not inner:
            return False
        il = inner.lower()
        return (
            inner.startswith("{")
            or inner.startswith("[")
            or "<function=" in il
            or "<invoke" in il
        )
    if low.startswith("<function=") or low.startswith("<invoke"):
        gt = s.find(">")
        if gt == -1:
            return False
        after_gt = low[gt + 1:].lstrip()
        return (
            after_gt.startswith("<parameter=")
            or "</function>" in after_gt
            or "</invoke>" in after_gt
            or after_gt.startswith("{")
        )
    return False


class _Qwen4StreamFilter:
    """Stateful SSE stream filter separating `<think>...</think>` into `reasoning_content`
    and keeping `<tool_call>` / `<function=` / `<invoke` blocks out of `delta.content`.

    Protects literal `<think>` and `<tool_call>` tags written in ordinary prose from
    swallowing the rest of an answer, and tracks dropped/unparseable tool-call payloads."""

    def __init__(
        self,
        *,
        in_think: bool = False,
        parse_tools: bool = False,
        allowed_tool_names: Optional[set[str]] = None,
    ) -> None:
        self.in_think = bool(in_think)
        self.parse_tools = bool(parse_tools)
        self.allowed_tool_names = set(allowed_tool_names) if allowed_tool_names is not None else None
        self._think_buf = ""
        self._content_buf = ""
        self._strip_leading_ws = False
        self._in_tool_closer: Optional[str] = None
        self._tool_buf = ""
        self._emitted_content = False
        self.dropped_tool_calls = 0

    def _emit_content(self, out: list[dict[str, str]], text: str) -> None:
        if text:
            if text.strip():
                self._emitted_content = True
            out.append({"content": text})

    def feed(self, delta: str) -> list[dict[str, str]]:
        if not delta:
            return []
        out: list[dict[str, str]] = []
        pending = delta
        while pending:
            if self.in_think:
                self._think_buf += pending
                pending = ""
                low = self._think_buf.lower()
                end_idx = low.find("</think>")
                if end_idx != -1:
                    r_chunk = self._think_buf[:end_idx]
                    if r_chunk:
                        out.append({"reasoning_content": r_chunk})
                    rem = self._think_buf[end_idx + len("</think>"):]
                    self._think_buf = ""
                    self.in_think = False
                    self._strip_leading_ws = True
                    pending = rem
                    continue
                hold = _trailing_tag_prefix_len(self._think_buf, ("</think>",))
                safe_n = len(self._think_buf) - hold
                if safe_n > 0:
                    out.append({"reasoning_content": self._think_buf[:safe_n]})
                    self._think_buf = self._think_buf[safe_n:]
                break

            if self._in_tool_closer is not None:
                self._tool_buf += pending
                pending = ""
                low = self._tool_buf.lower()
                ci = low.find(self._in_tool_closer)
                if ci != -1:
                    block_end = ci + len(self._in_tool_closer)
                    full_block = self._tool_buf[:block_end]
                    rem = self._tool_buf[block_end:]
                    self._tool_buf = ""
                    self._in_tool_closer = None
                    inner = full_block
                    is_wrapped = inner.lower().startswith("<tool_call>")
                    if is_wrapped and inner.lower().endswith("</tool_call>"):
                        inner = inner[len("<tool_call>"):-len("</tool_call>")]
                    parsed = (
                        _parse_single_tool_block(inner, allowed_tool_names=self.allowed_tool_names)
                        if is_wrapped
                        else _parse_xml_function_blocks(full_block, allowed_tool_names=self.allowed_tool_names)
                    )
                    if parsed:
                        self._strip_leading_ws = True
                    elif not is_wrapped and self.allowed_tool_names is not None:
                        # Bare <function=name>...</function> or <invoke ...> for an unoffered tool:
                        # preserve literal prose rather than emitting or faulting on a bogus tool call.
                        self._emit_content(out, full_block)
                    elif _looks_like_tool_payload(full_block):
                        self.dropped_tool_calls += 1
                        self._strip_leading_ws = True
                    else:
                        self._emit_content(out, full_block)
                    pending = rem
                    continue
                if self._in_tool_closer in ("</function>", "</invoke>"):
                    gt = self._tool_buf.find(">")
                    if gt != -1:
                        if self.allowed_tool_names is not None:
                            open_hdr = self._tool_buf[:gt + 1]
                            hdr_name: Optional[str] = None
                            if open_hdr.lower().startswith("<function="):
                                hdr_name = open_hdr[len("<function="):-1].strip()
                            else:
                                m_inv = re.match(r'<invoke\s+name=["\']([^"\']+)["\']\s*>$', open_hdr, re.IGNORECASE)
                                if m_inv:
                                    hdr_name = m_inv.group(1).strip()
                            if hdr_name is not None and hdr_name not in self.allowed_tool_names:
                                literal = self._tool_buf
                                self._tool_buf = ""
                                self._in_tool_closer = None
                                self._emit_content(out, literal)
                                continue
                        after_gt = self._tool_buf[gt + 1:].lstrip()
                        if after_gt:
                            al = after_gt.lower()
                            valid_cont = (
                                al.startswith("<parameter=")
                                or al.startswith(self._in_tool_closer)
                                or "<parameter=".startswith(al)
                                or self._in_tool_closer.startswith(al)
                            )
                            if not valid_cont:
                                literal = self._tool_buf
                                self._tool_buf = ""
                                self._in_tool_closer = None
                                self._emit_content(out, literal)
                                continue
                break

            self._content_buf += pending
            pending = ""
            if self._strip_leading_ws:
                stripped = self._content_buf.lstrip("\r\n")
                if stripped:
                    self._content_buf = stripped
                    self._strip_leading_ws = False
                else:
                    self._content_buf = ""
                    break

            tags = _STREAM_TOOL_OPENERS if self.parse_tools else ("<think>",)
            low = self._content_buf.lower()
            found_idx = -1
            found_tag = ""
            for tg in tags:
                idx = low.find(tg)
                if idx != -1 and (found_idx == -1 or idx < found_idx):
                    found_idx = idx
                    found_tag = tg
            if found_idx != -1:
                before = self._content_buf[:found_idx]
                after = self._content_buf[found_idx + len(found_tag):]
                self._content_buf = ""
                if found_tag == "<think>":
                    if self._emitted_content or before.strip():
                        self._emit_content(out, before + found_tag)
                        pending = after
                    else:
                        if before:
                            self._emit_content(out, before)
                        self.in_think = True
                        pending = after
                else:
                    if before:
                        self._emit_content(out, before)
                    closer = "</tool_call>"
                    for op, cl in _STREAM_TOOL_CLOSERS:
                        if op == found_tag:
                            closer = cl
                            break
                    self._in_tool_closer = closer
                    self._tool_buf = found_tag
                    pending = after
                continue

            hold = _trailing_tag_prefix_len(self._content_buf, tags)
            safe_n = len(self._content_buf) - hold
            if safe_n > 0:
                self._emit_content(out, self._content_buf[:safe_n])
                self._content_buf = self._content_buf[safe_n:]
            break
        return out

    def flush(self) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        if self.in_think and self._think_buf:
            out.append({"reasoning_content": self._think_buf})
            self._think_buf = ""
        if self._in_tool_closer is not None and self._tool_buf:
            if _looks_like_tool_payload(self._tool_buf):
                self.dropped_tool_calls += 1
            else:
                self._emit_content(out, self._tool_buf)
            self._tool_buf = ""
            self._in_tool_closer = None
        if self._in_tool_closer is None and self._content_buf:
            txt = self._content_buf.lstrip("\r\n") if self._strip_leading_ws else self._content_buf
            if txt:
                self._emit_content(out, txt)
            self._content_buf = ""
        return out


def _extract_reasoning_and_tool_calls_detailed(
    text: str,
    parse_tools: bool,
    allowed_tool_names: Optional[set[str]] = None,
) -> tuple[str, str, list[dict[str, Any]], int]:
    reasoning_parts: list[str] = []
    cleaned = text
    dropped_tool_calls = 0

    # Only extract leading `<think>...</think>` blocks at turn start so literal `<think>`
    # mentions inside ordinary prose never get stripped or swallow trailing content.
    while True:
        lead = cleaned.lstrip()
        if not lead.lower().startswith("<think>"):
            break
        m = _THINK_BLOCK_RE.match(lead)
        if m:
            part = m.group(1).strip()
            if part:
                reasoning_parts.append(part)
            cleaned = lead[m.end():]
            continue
        break

    low_clean = cleaned.lower()
    end_idx = low_clean.find("</think>")
    start_idx = low_clean.find("<think>")
    if end_idx != -1 and (start_idx == -1 or end_idx < start_idx):
        # Prompt-opened `<think>\n` block where the generated text begins inside `<think>` and closes with `</think>`.
        part = cleaned[:end_idx].strip()
        if part:
            reasoning_parts.append(part)
        cleaned = cleaned[end_idx + len("</think>"):]
    elif start_idx != -1 and "</think>" not in low_clean and cleaned[:start_idx].strip() == "":
        part = cleaned[start_idx + len("<think>"):].strip()
        if part:
            reasoning_parts.append(part)
        cleaned = cleaned[:start_idx]

    tool_calls: list[dict[str, Any]] = []
    if parse_tools:
        # 1. Paired <tool_call>...</tool_call> blocks (JSON, bracketed, or XML <function=...>)
        def _keep_tc(m: re.Match) -> str:
            nonlocal dropped_tool_calls
            parsed = _parse_single_tool_block(m.group(1), allowed_tool_names=allowed_tool_names)
            if parsed:
                tool_calls.extend(parsed)
                return ""
            if _looks_like_tool_payload(m.group(0)):
                dropped_tool_calls += 1
                return ""
            return m.group(0)

        cleaned = _TOOL_CALL_RE.sub(_keep_tc, cleaned)

        # 2. Bare `<function=name>...</function>` or `<invoke name="...">...</invoke>` outside `<tool_call>`
        if not tool_calls and "<function=" in cleaned.lower():
            def _keep_fn(m: re.Match) -> str:
                nonlocal dropped_tool_calls
                fn_name = m.group(1).strip()
                if allowed_tool_names is not None and fn_name not in allowed_tool_names:
                    return m.group(0)
                parsed = _parse_xml_function_blocks(m.group(0), allowed_tool_names=allowed_tool_names)
                if parsed:
                    tool_calls.extend(parsed)
                    return ""
                dropped_tool_calls += 1
                return ""

            cleaned = _FUNC_BLOCK_RE.sub(_keep_fn, cleaned)

        if not tool_calls and "<invoke" in cleaned.lower():
            def _keep_inv(m: re.Match) -> str:
                nonlocal dropped_tool_calls
                fn_name = m.group(1).strip()
                if allowed_tool_names is not None and fn_name not in allowed_tool_names:
                    return m.group(0)
                parsed = _parse_xml_function_blocks(m.group(0), allowed_tool_names=allowed_tool_names)
                if parsed:
                    tool_calls.extend(parsed)
                    return ""
                dropped_tool_calls += 1
                return ""

            cleaned = _INVOKE_BLOCK_RE.sub(_keep_inv, cleaned)

        # 3. Bare `[tool_name]\n{json}\n</tool_call>` when opening `<tool_call>` tag was dropped
        if not tool_calls and "[" in cleaned and "</tool_call>" in cleaned.lower():
            out_parts: list[str] = []
            cur = cleaned
            while True:
                close_idx = cur.lower().find("</tool_call>")
                if close_idx == -1:
                    break
                prefix = cur[:close_idx]
                matched = False
                open_br = prefix.rfind("[")
                if open_br != -1:
                    parsed = _parse_single_tool_block(
                        prefix[open_br:], allowed_tool_names=allowed_tool_names
                    )
                    if parsed:
                        out_parts.append(prefix[:open_br])
                        tool_calls.extend(parsed)
                        matched = True
                if not matched:
                    out_parts.append(cur[:close_idx + len("</tool_call>")])
                cur = cur[close_idx + len("</tool_call>"):]
            out_parts.append(cur)
            cleaned = "".join(out_parts)

        # 4. Detect unclosed/truncated `<tool_call>` payloads at EOF
        if not tool_calls and "<tool_call>" in cleaned.lower():
            oi = cleaned.lower().rfind("<tool_call>")
            tail_block = cleaned[oi:]
            if "</tool_call>" not in tail_block.lower() and _looks_like_tool_payload(tail_block):
                inner_tail = tail_block[len("<tool_call>"):].strip()
                parsed_tail = _parse_single_tool_block(
                    inner_tail, allowed_tool_names=allowed_tool_names
                )
                if parsed_tail:
                    tool_calls.extend(parsed_tail)
                    cleaned = cleaned[:oi]
                else:
                    dropped_tool_calls += 1
                    cleaned = cleaned[:oi]

        # 5. Strip any orphaned closing `</tool_call>` tags when tool calls were extracted
        if tool_calls and "</tool_call>" in cleaned.lower():
            cleaned = re.sub(r"</tool_call>", "", cleaned, flags=re.IGNORECASE)

        # 6. Rescue complete tool calls emitted inside `<think>`
        if not tool_calls and reasoning_parts:
            new_reasoning: list[str] = []
            for r_part in reasoning_parts:
                r_clean = r_part
                r_clean = _TOOL_CALL_RE.sub(_keep_tc, r_clean)
                if not tool_calls and "<function=" in r_clean.lower():
                    def _keep_r_fn(m: re.Match) -> str:
                        fn_name = m.group(1).strip()
                        if allowed_tool_names is not None and fn_name not in allowed_tool_names:
                            return m.group(0)
                        parsed = _parse_xml_function_blocks(
                            m.group(0), allowed_tool_names=allowed_tool_names
                        )
                        if parsed:
                            tool_calls.extend(parsed)
                            return ""
                        return m.group(0)
                    r_clean = _FUNC_BLOCK_RE.sub(_keep_r_fn, r_clean)
                if not tool_calls and "<invoke" in r_clean.lower():
                    def _keep_r_inv(m: re.Match) -> str:
                        fn_name = m.group(1).strip()
                        if allowed_tool_names is not None and fn_name not in allowed_tool_names:
                            return m.group(0)
                        parsed = _parse_xml_function_blocks(
                            m.group(0), allowed_tool_names=allowed_tool_names
                        )
                        if parsed:
                            tool_calls.extend(parsed)
                            return ""
                        return m.group(0)
                    r_clean = _INVOKE_BLOCK_RE.sub(_keep_r_inv, r_clean)
                if r_clean.strip():
                    new_reasoning.append(r_clean.strip())
            if tool_calls:
                reasoning_parts = new_reasoning

    final_clean = cleaned.strip() if (reasoning_parts or tool_calls or dropped_tool_calls) else cleaned
    return final_clean, "\n\n".join(reasoning_parts).strip(), tool_calls, dropped_tool_calls


def _extract_reasoning_and_tool_calls(
    text: str,
    parse_tools: bool,
    allowed_tool_names: Optional[set[str]] = None,
) -> tuple[str, str, list[dict[str, Any]]]:
    cleaned, reasoning, tool_calls, _dropped = _extract_reasoning_and_tool_calls_detailed(
        text, parse_tools, allowed_tool_names=allowed_tool_names
    )
    return cleaned, reasoning, tool_calls


def _sample_from_logits(
    logits_ptr,
    row_idx: int,
    greedy_id: int,
    temperature: float,
    top_p: float,
    *,
    top_k: int = 0,
    min_p: float = 0.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    repetition_penalty: float = 1.0,
    recent_ids: Optional[List[int]] = None,
    rng: Optional[random.Random] = None,
    constraint: Optional[Any] = None,
    vocab_size: int = _VOCAB,
) -> int:
    has_pen = (
        bool(recent_ids)
        and (
            abs(presence_penalty) > 1e-6
            or abs(frequency_penalty) > 1e-6
            or abs(repetition_penalty - 1.0) > 1e-6
        )
    )
    if temperature <= 1e-5 and not has_pen and constraint is None:
        return greedy_id
    V = int(vocab_size) if vocab_size and vocab_size > 0 else _VOCAB
    off = row_idx * V
    rand_u = rng.random if rng is not None else random.random
    allowed_mask = None
    allowed_ids = None
    if constraint is not None:
        allowed_mask, allowed_ids = constraint.allowed_tokens()
    try:
        import numpy as np
        arr = np.ctypeslib.as_array(logits_ptr, shape=((row_idx + 1) * V,))[off:off + V]
        lg = arr.astype(np.float64, copy=True)
        if has_pen and recent_ids:
            counts: dict[int, int] = {}
            for tid in recent_ids:
                if 0 <= tid < V:
                    counts[tid] = counts.get(tid, 0) + 1
            for tid, cnt in counts.items():
                v = lg[tid]
                if repetition_penalty != 1.0 and repetition_penalty > 0.0:
                    v = (v / repetition_penalty) if v > 0.0 else (v * repetition_penalty)
                if presence_penalty != 0.0:
                    v -= presence_penalty
                if frequency_penalty != 0.0:
                    v -= frequency_penalty * cnt
                lg[tid] = v
        if allowed_mask is not None:
            m = allowed_mask[:V] if len(allowed_mask) >= V else allowed_mask
            if len(m) == V and bool(np.any(m)):
                lg[~m] = -np.inf
        elif allowed_ids is not None:
            valid_list = [int(i) for i in allowed_ids if 0 <= int(i) < V]
            if valid_list:
                # Fast sparse mask: extract only valid logits when allowed set is small
                sub_ids = np.asarray(valid_list, dtype=np.int64)
                sub_lg = lg[sub_ids]
                if temperature <= 1e-5:
                    return int(sub_ids[int(np.argmax(sub_lg))])
                inv_t = 1.0 / max(temperature, 1e-5)
                sub_lg = sub_lg * inv_t
                sub_lg -= np.max(sub_lg)
                probs = np.exp(sub_lg)
                probs /= np.sum(probs)
                if top_k > 0 and top_k < len(probs):
                    order = np.argpartition(probs, -top_k)[-top_k:]
                    order = order[np.argsort(probs[order])[::-1]]
                else:
                    order = np.argsort(probs)[::-1]
                p_ord = probs[order]
                if min_p > 0.0 and len(p_ord) > 1:
                    thresh = float(p_ord[0]) * float(min_p)
                    keep_n = max(1, int(np.sum(p_ord >= thresh)))
                    order = order[:keep_n]
                    p_ord = p_ord[:keep_n]
                if 0.0 < top_p < 1.0 and len(p_ord) > 1:
                    p_norm = p_ord / np.sum(p_ord)
                    cdf = np.cumsum(p_norm)
                    cut = int(np.searchsorted(cdf, top_p)) + 1
                    keep_n = max(1, min(len(order), cut))
                    order = order[:keep_n]
                    p_ord = p_ord[:keep_n]
                s_p = float(np.sum(p_ord))
                if s_p <= 0.0:
                    return int(sub_ids[int(order[0])])
                u = rand_u() * s_p
                acc = 0.0
                for o_idx, pv in zip(order, p_ord):
                    acc += float(pv)
                    if acc >= u:
                        return int(sub_ids[int(o_idx)])
                return int(sub_ids[int(order[-1])])
        if temperature <= 1e-5:
            return int(np.argmax(lg))
        inv_t = 1.0 / max(temperature, 1e-5)
        lg *= inv_t
        lg -= np.max(lg)
        probs = np.exp(lg)
        probs /= np.sum(probs)
        if top_k > 0 and top_k < V:
            order = np.argpartition(probs, -top_k)[-top_k:]
            order = order[np.argsort(probs[order])[::-1]]
        else:
            order = np.argsort(probs)[::-1]
        p_ord = probs[order]
        if min_p > 0.0 and len(p_ord) > 1:
            thresh = float(p_ord[0]) * float(min_p)
            keep_n = int(np.sum(p_ord >= thresh))
            keep_n = max(1, keep_n)
            order = order[:keep_n]
            p_ord = p_ord[:keep_n]
        if 0.0 < top_p < 1.0 and len(p_ord) > 1:
            p_norm = p_ord / np.sum(p_ord)
            cdf = np.cumsum(p_norm)
            cut = int(np.searchsorted(cdf, top_p)) + 1
            keep_n = max(1, min(len(order), cut))
            order = order[:keep_n]
            p_ord = p_ord[:keep_n]
        s_p = float(np.sum(p_ord))
        if s_p <= 0.0:
            return int(order[0])
        u = rand_u() * s_p
        acc = 0.0
        for idx, pv in zip(order, p_ord):
            acc += float(pv)
            if acc >= u:
                return int(idx)
        return int(order[-1])
    except ImportError:
        valid_set: Optional[set[int]] = None
        if allowed_ids is not None:
            valid_set = {int(i) for i in allowed_ids if 0 <= int(i) < V}
        elif allowed_mask is not None:
            valid_set = {i for i in range(min(V, len(allowed_mask))) if allowed_mask[i]}
        if valid_set:
            cand_indices = sorted(valid_set)
            vals_map = {i: float(logits_ptr[off + i]) for i in cand_indices}
        else:
            cand_indices = list(range(V))
            vals_map = {i: float(logits_ptr[off + i]) for i in cand_indices}
        if has_pen and recent_ids:
            counts = {}
            for tid in recent_ids:
                if tid in vals_map:
                    counts[tid] = counts.get(tid, 0) + 1
            for tid, cnt in counts.items():
                v = vals_map[tid]
                if repetition_penalty != 1.0 and repetition_penalty > 0.0:
                    v = (v / repetition_penalty) if v > 0.0 else (v * repetition_penalty)
                if presence_penalty != 0.0:
                    v -= presence_penalty
                if frequency_penalty != 0.0:
                    v -= frequency_penalty * cnt
                vals_map[tid] = v
        if temperature <= 1e-5:
            return max(cand_indices, key=vals_map.__getitem__)
        inv_t = 1.0 / max(temperature, 1e-5)
        mx = max(vals_map.values())
        thresh = mx - 18.0 * max(temperature, 1e-5)
        cands = [(v, i) for i, v in vals_map.items() if v >= thresh]
        if not cands:
            return max(cand_indices, key=vals_map.__getitem__)
        cands.sort(reverse=True)
        lim = min(top_k, len(cands)) if top_k > 0 else min(256, len(cands))
        cands = cands[:max(1, lim)]
        exps = [math.exp((v - mx) * inv_t) for v, _ in cands]
        s = sum(exps) or 1.0
        probs_l = [e / s for e in exps]
        if min_p > 0.0 and len(probs_l) > 1:
            mp_thresh = probs_l[0] * min_p
            kept_pairs = [(p, ci) for p, ci in zip(probs_l, cands) if p >= mp_thresh]
            if kept_pairs:
                probs_l = [p for p, _ in kept_pairs]
                cands = [ci for _, ci in kept_pairs]
        if 0.0 < top_p < 1.0 and len(probs_l) > 1:
            sp0 = sum(probs_l) or 1.0
            acc = 0.0
            kept_p, kept_i = [], []
            for p, (_, idx) in zip(probs_l, cands):
                kept_p.append(p)
                kept_i.append(idx)
                acc += p / sp0
                if acc >= top_p:
                    break
            sp = sum(kept_p) or 1.0
            r = rand_u() * sp
            c = 0.0
            for p, idx in zip(kept_p, kept_i):
                c += p
                if c >= r:
                    return idx
            return kept_i[-1]
        sp = sum(probs_l) or 1.0
        r = rand_u() * sp
        c = 0.0
        for p, (_, idx) in zip(probs_l, cands):
            c += p
            if c >= r:
                return idx
        return cands[-1][1]


# KV formats: name -> q4_create_v2 kv_quant id. Exact device bytes per physical 64-token page (all 10 QSA layers incl. the
# pooled FP16 indexer keys, 40 KiB/page): fp16 = 1280 KiB K+V + 40; tq2 = 165 + 40; tq3 = 280 + 40; k16v3 = K 640 + V 140 + 40 = 820.
# The engine's q4_kv_page_bytes() is cross-checked against this table at startup.
KV_FORMATS = {"fp16": 0, "tq2": 1, "tq3": 2, "k16v3": 3}
KV_PAGE_BYTES = {0: 1320 * 1024, 1: 205 * 1024, 2: 320 * 1024, 3: 820 * 1024}
KV_KV_FORMATS = {"fp16": ("fp16", "fp16"), "tq2": ("tq2-1.58b", "tq2-1.58b"), "tq3": ("tq3-3b", "tq3-3b"),
                 "k16v3": ("fp16-exact", "tq3-3b")}
Q4_ENGINE_MAX_CTX = 1048576  # hard ceiling in q4_create_v2 (src/cuda/awzeal_qwen4_v2.cu)


def parse_max_ctx_arg(raw: Any) -> int:
    """Parse --max-ctx: 'auto'/'max'/'0'/None -> 0 (auto-size up to 1M from live VRAM); positive int -> exact cap."""
    if raw is None:
        return 0
    if isinstance(raw, int):
        return max(0, raw)
    s = str(raw).strip().lower()
    if s in ("", "auto", "max", "0"):
        return 0
    val = int(s)
    if val < 0:
        raise ValueError(f"--max-ctx must be 'auto' or a positive integer, got {raw!r}")
    return val


def compute_qwen4_kv_budget(
    *,
    free_vram_bytes: int,
    weights_bytes: int,
    state_overhead: int,
    vram_headroom_gib: float = 0.45,
    max_ctx: int | str = "auto",
    n_slots: int = 4,
    max_pages: int = 0,
    kv_quant: str = "fp16",
    n_ctx_train: int = Q4_ENGINE_MAX_CTX,
) -> dict[str, Any]:
    """Compute honest VRAM-bounded paged KV pool size and effective_max_ctx for Qwen4-v2 (up to 1M)."""
    kv_str = kv_quant.lower() if str(kv_quant).lower() in KV_FORMATS else "fp16"
    kv_int = KV_FORMATS[kv_str]
    bytes_per_page = KV_PAGE_BYTES[kv_int]
    train_ctx = int(n_ctx_train) if int(n_ctx_train or 0) > 0 else Q4_ENGINE_MAX_CTX
    model_ceiling = min(train_ctx, Q4_ENGINE_MAX_CTX)
    req_ctx = parse_max_ctx_arg(max_ctx)
    target_ctx = model_ceiling if req_ctx <= 0 else max(256, min(req_ctx, model_ceiling))
    headroom = int(max(0.1, float(vram_headroom_gib)) * (1024**3))
    avail_for_kv = max(64 * 1024 * 1024, int(free_vram_bytes) - int(weights_bytes) - int(state_overhead) - headroom)
    # q4_create_v2 allocates (max_pages + 1) physical pages (+1 dummy page for safe padding).
    max_fit_pages = max(16, int(avail_for_kv // bytes_per_page) - 1)
    slot_mult = max(1, min(int(n_slots), 4))
    pages_for_target = (target_ctx + 63) // 64
    if int(max_pages) > 0:
        desired_pages = min(int(max_pages), max_fit_pages)
    else:
        desired_pages = min(max_fit_pages, pages_for_target * slot_mult)
    effective_max_ctx = min(target_ctx, desired_pages * 64)
    return {
        "kv_quant": kv_str,
        "kv_quant_int": kv_int,
        "bytes_per_page": bytes_per_page,
        "n_ctx_train": train_ctx,
        "model_ceiling": model_ceiling,
        "max_fit_pages": max_fit_pages,
        "desired_pages": desired_pages,
        "effective_max_ctx": effective_max_ctx,
        "kv_pool_bytes": (desired_pages + 1) * bytes_per_page,
        "avail_for_kv": avail_for_kv,
    }


def _qwen4_aitherkvcache_info(eng: Any, used_p: int, tot_p: int) -> dict[str, Any]:
    kv_str = str(getattr(eng, "kv_quant_str", "fp16") or "fp16").lower()
    if kv_str not in KV_FORMATS:
        kv_str = "fp16"
    bpp = int(getattr(eng, "kv_bytes_per_page", KV_PAGE_BYTES[KV_FORMATS[kv_str]]) or KV_PAGE_BYTES[KV_FORMATS[kv_str]])
    k_fmt, v_fmt = KV_KV_FORMATS[kv_str]
    return {
        "enabled": kv_str != "fp16",
        "format": kv_str,
        "k_format": k_fmt,
        "v_format": v_fmt,
        "paged": True,
        "page_size": 64,
        "bytes_per_page": bpp,
        "bytes_per_token": bpp // 64,
        "fp16_bytes_per_page": KV_PAGE_BYTES[0],
        "compression_ratio": round(KV_PAGE_BYTES[0] / bpp, 2) if bpp > 0 else 1.0,
        "pages_used": int(used_p),
        "pages_total": int(tot_p),
        "tokens_capacity": int(tot_p) * 64,
        "kv_pool_gib": round(int(tot_p) * bpp / (1024**3), 3),
        "kv_gib_at_1m_ctx": round(16384 * bpp / (1024**3), 3),
        "qsa_sparse_indexer": True,
    }


class AwzealQwen4V2Engine:
    def __init__(
        self,
        gguf_path: str,
        lib_path: str = "/opt/awzeal/out-bonsai/libawzeal_qwen4_v2.so",
        max_ctx: int | str = "auto",
        n_slots: int = 4,
        max_pages: int = 0,
        kv_quant: str = "fp16",
        vram_headroom_gib: float = 0.45,
        ple_in_ram: bool = True,
        ple_file: str = "",
        ple_mode: str = "",
        ple_cache_mb: int = 384,
        mtp_gguf: str = "",
        mmproj_path: str = "",
        dflash2_path: str = "",
        dflash2_quant: int = -1,
    ) -> None:
        t0 = time.perf_counter()
        self.gguf_path = gguf_path
        resolved_mmproj = (mmproj_path or os.environ.get("AWZEAL_MMPROJ", "")).strip()
        self.mmproj_path: Optional[str] = None
        self.mmproj_ready: bool = False
        self.mmproj_vram_bytes: int = 0
        self.mm_patch: int = 16
        self.mm_merge: int = 2
        self.mm_proj_dim: int = 2048
        self.mm_img_size: int = 768
        self.mm_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
        self.mm_std: tuple[float, float, float] = (0.5, 0.5, 0.5)
        self._mmproj_lock = threading.Lock()
        self.meta, self.tensors, self.data_off = parse_gguf(gguf_path)
        assert self.meta.get("general.architecture") == "qwen4exp"

        (
            self.ple_path,
            self.ple_type,
            self.ple_row_bytes,
            self.ple_file_off,
            self.ple_nbytes,
            self.ple_dims,
            self.ple_is_sidecar,
        ) = resolve_ple_source(gguf_path, self.meta, self.tensors, self.data_off, ple_file=ple_file)

        self.tok = Qwen4Tokenizer(
            self.meta["tokenizer.ggml.tokens"],
            self.meta["tokenizer.ggml.merges"],
            self.meta.get("tokenizer.ggml.token_type"),
        )
        self.eos_id = int(self.meta.get("tokenizer.ggml.eos_token_id", 248046))
        self.stop_ids = {self.eos_id}
        for s_tok in ("<|im_end|>", "<|endoftext|>"):
            if s_tok in self.tok.tok_to_id:
                self.stop_ids.add(self.tok.tok_to_id[s_tok])

        self.ple_eos = int(self.meta["qwen4exp.ple.eos_token_id"])
        self.ple_image_token_id = int(self.meta.get("qwen4exp.ple.image_token_id", 248056))
        self.ple_ngram = int(self.meta["qwen4exp.ple.ngram_size"])
        self.ple_per_gram = int(self.meta["qwen4exp.ple.heads_per_ngram"])
        self.ple_mults = tuple(int(x) for x in self.meta["qwen4exp.ple.layer_multipliers"])
        self.ple_offsets = tuple(int(x) for x in self.meta["qwen4exp.ple.head_offsets"])
        self.ple_vocabs = tuple(int(x) for x in self.meta["qwen4exp.ple.head_vocab_sizes"])
        self.ple_n_heads = len(self.ple_offsets)

        register_windows_dll_dirs(lib_path)
        self.lib = ctypes.CDLL(lib_path)
        self.lib.q4_create_v2.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]
        self.lib.q4_create_v2.restype = ctypes.c_void_p
        self.lib.q4_slot_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.q4_get_kv_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        self.lib.q4_load_global.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.lib.q4_load_global.restype = ctypes.c_int
        self.lib.q4_load_layer_tensor.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int]
        self.lib.q4_load_layer_tensor.restype = ctypes.c_int
        self.lib.q4_capture_graph.argtypes = [ctypes.c_void_p]
        self.lib.q4_capture_graph.restype = ctypes.c_int
        self.lib.q4_prefill_chunk.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
        ]
        self.lib.q4_prefill_chunk.restype = ctypes.c_int32
        self.lib.q4_batch_decode.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.q4_batch_decode.restype = ctypes.c_int
        self.lib.q4_batch_decode_sampled.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.q4_batch_decode_sampled.restype = ctypes.c_int
        self.lib.q4_sample_last_gpu.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_uint64]
        self.lib.q4_sample_last_gpu.restype = ctypes.c_int32
        self.lib.q4_get_vram.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        self.lib.q4_get_logits.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]
        self._lora_adapters: List[dict[str, Any]] = []
        self._lora_default_scales: dict[int, float] = {}
        self.lora_supported = hasattr(self.lib, "q4_lora_register")
        if self.lora_supported:
            self.lib.q4_lora_register.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_float, ctypes.c_int]
            self.lib.q4_lora_register.restype = ctypes.c_int
            self.lib.q4_lora_set_tensor.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            self.lib.q4_lora_set_tensor.restype = ctypes.c_int
            self.lib.q4_lora_set_slot_scale.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float]
            self.lib.q4_lora_set_slot_scale.restype = ctypes.c_int
            self.lib.q4_lora_clear_slot.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self.lib.q4_lora_clear_slot.restype = ctypes.c_int
            self.lib.q4_lora_slot_has_active.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self.lib.q4_lora_slot_has_active.restype = ctypes.c_int
        self.logprobs_supported = hasattr(self.lib, "q4_get_logits_topk")
        if self.logprobs_supported:
            self.lib.q4_get_logits_topk.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
                ctypes.c_int32, ctypes.POINTER(ctypes.c_float),
            ]
            self.lib.q4_get_logits_topk.restype = ctypes.c_int
        if hasattr(self.lib, "q4_prefill_mm_chunk"):
            self.lib.q4_prefill_mm_chunk.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
            ]
            self.lib.q4_prefill_mm_chunk.restype = ctypes.c_int32
            self.lib.q4_set_slot_rope_delta.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int32]
            self.lib.q4_set_slot_rope_delta.restype = None
        if hasattr(self.lib, "q4_mmproj_load"):
            self.lib.q4_mmproj_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            self.lib.q4_mmproj_load.restype = ctypes.c_int
            self.lib.q4_mmproj_free.argtypes = [ctypes.c_void_p]
            self.lib.q4_mmproj_free.restype = None
            self.lib.q4_mmproj_ready.argtypes = [ctypes.c_void_p]
            self.lib.q4_mmproj_ready.restype = ctypes.c_int
            self.lib.q4_mmproj_vram_bytes.argtypes = [ctypes.c_void_p]
            self.lib.q4_mmproj_vram_bytes.restype = ctypes.c_size_t
            self.lib.q4_mmproj_dims.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
            ]
            self.lib.q4_mmproj_dims.restype = ctypes.c_int
            self.lib.q4_mmproj_encode_rgb.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            ]
            self.lib.q4_mmproj_encode_rgb.restype = ctypes.c_int

        if resolved_mmproj:
            if not os.path.isfile(resolved_mmproj):
                raise FileNotFoundError(f"--mmproj file not found: {resolved_mmproj}")
            if not (hasattr(self.lib, "q4_mmproj_load") and hasattr(self.lib, "q4_prefill_mm_chunk")):
                raise RuntimeError(
                    f"{os.path.basename(lib_path)} was built without native mmproj vision symbols "
                    "(rebuild libawzeal_qwen4_v2_unified.so)"
                )

        self._fd = open_binary_ro(gguf_path)
        self._mm = mmap_readonly(self._fd, 0)
        self._base_addr = mmap_base_addr(self._mm)

        # Auto-size KV pages cleanly from live free VRAM so we NEVER OOM co-resident OR solo!
        free_b, total_b = ctypes.c_size_t(0), ctypes.c_size_t(0)
        self.lib.q4_get_vram(ctypes.byref(free_b), ctypes.byref(total_b))
        weights_bytes = sum(nb for name, (_, _, _, nb) in self.tensors.items() if name != "per_layer_token_embd.weight")
        self.exp_type = int(self.tensors.get("blk.0.ffn_gate_exps.weight", (None, 12, 0, 0))[1])
        # KV format: fp16 (0, exact default) | tq2 = Hadamarized 1.58-bit (1, opt-in low-VRAM)
        #            | tq3 = Hadamarized 3-bit register-fused (2) | k16v3 = exact FP16 K + 3-bit V (3)
        self.kv_quant_str = kv_quant.lower() if kv_quant.lower() in KV_FORMATS else "fp16"
        kv_quant_int = KV_FORMATS[self.kv_quant_str]
        if kv_quant_int >= 2 and not hasattr(self.lib, "q4_kv_format"):
            raise RuntimeError(f"{os.path.basename(lib_path)} has no {self.kv_quant_str} KV kernels (use libawzeal_qwen4_v2_kv3*.so)")
        bytes_per_page = KV_PAGE_BYTES[kv_quant_int]
        # Per-slot GDN+PLE state = ~64 MiB + shared B=16 activation scratch ~85 MiB
        state_overhead = (n_slots + 1) * (66 * 1024 * 1024) + (110 * 1024 * 1024)
        if (hasattr(self.lib, "q4_pkv_enabled") or "pkv" in os.path.basename(lib_path)) \
                and os.environ.get("AWZEAL_PREFIX_KV", "1") != "0":
            state_overhead += int(os.environ.get("AWZEAL_PKV_MAX_ENTRIES", "4")) * 66179072
        if hasattr(self.lib, "q4_spec_step") and os.environ.get("AWZEAL_SPEC", "1") != "0":
            # speculative verify checkpoints: (K-1) x one slot's recurrent state, allocated by q4_spec_init later
            _dr = os.environ.get("AWZEAL_SPEC_DRAFTER", "sam").strip().lower()
            _dk = "16" if _dr == "dflash2_copy" else ("8" if _dr in ("dflash2", "dflash2_dcut") else "7")
            spec_k = max(2, min(16, int(os.environ.get("AWZEAL_SPEC_K", _dk))))
            state_overhead += (spec_k - 1) * 66179072
        self.mtp_gguf_path = mtp_gguf or os.environ.get("AWZEAL_MTP_GGUF", "").strip()
        self.mtp_info: Optional[dict[str, Any]] = None
        if self.mtp_gguf_path and os.path.exists(self.mtp_gguf_path):
            state_overhead += os.path.getsize(self.mtp_gguf_path) + (n_slots + 1) * (24 * 1024 * 1024) + (32 * 1024 * 1024)
        self.dflash2_path = (dflash2_path or os.environ.get("AWZEAL_DFLASH2_PATH", "")).strip()
        self.dflash2_quant = (
            int(dflash2_quant) if int(dflash2_quant) >= 0 else int(os.environ.get("AWZEAL_DFLASH2_QUANT", "0"))
        )
        self.dflash2_info: Optional[dict[str, Any]] = None
        if self.dflash2_path and os.path.exists(self.dflash2_path):
            df2_est = (560 * 1024 * 1024) if self.dflash2_quant == 1 else os.path.getsize(self.dflash2_path)
            state_overhead += df2_est + (n_slots + 1) * (11 * 1024 * 1024) + (48 * 1024 * 1024)
        if resolved_mmproj:
            mm_file_sz = os.path.getsize(resolved_mmproj)
            q8_res = os.environ.get("AWZEAL_MMPROJ_Q8_RESIDENT", "0") == "1"
            mm_est = (mm_file_sz + 96 * 1024 * 1024) if (q8_res and mm_file_sz < 750 * 1024 * 1024) else (max(mm_file_sz, 900 * 1024 * 1024) + 96 * 1024 * 1024)
            state_overhead += mm_est
        n_ctx_train = int(self.meta.get("qwen4exp.context_length", Q4_ENGINE_MAX_CTX) or Q4_ENGINE_MAX_CTX)
        budget = compute_qwen4_kv_budget(
            free_vram_bytes=int(free_b.value),
            weights_bytes=int(weights_bytes),
            state_overhead=int(state_overhead),
            vram_headroom_gib=vram_headroom_gib,
            max_ctx=max_ctx,
            n_slots=n_slots,
            max_pages=max_pages,
            kv_quant=self.kv_quant_str,
            n_ctx_train=n_ctx_train,
        )
        desired_pages = int(budget["desired_pages"])
        effective_max_ctx = int(budget["effective_max_ctx"])

        self.max_ctx = effective_max_ctx
        self.n_ctx_train = int(budget["n_ctx_train"])
        self.n_slots = n_slots
        self.max_pages = desired_pages
        self.gpu_exp_layers = 40
        eps = float(self.meta["qwen4exp.attention.layer_norm_rms_epsilon"])
        rope_base = float(self.meta["qwen4exp.rope.freq_base"])

        print(
            f"[awzeal-qwen4-v2] free_vram={free_b.value/1024**3:.2f} GiB | weights={weights_bytes/1024**3:.2f} GiB | "
            f"n_slots={n_slots} | kv={self.kv_quant_str} | pages={desired_pages} ({desired_pages*64:,} KV tokens, "
            f"{desired_pages*bytes_per_page/1024**3:.2f} GiB) | max_ctx={self.max_ctx:,} (train={self.n_ctx_train:,})",
            flush=True,
        )
        min_required_vram = weights_bytes + 128 * 1024 * 1024
        if free_b.value > 0 and free_b.value < min_required_vram:
            deficit_gib = (min_required_vram - free_b.value) / 1024**3
            raise RuntimeError(
                f"Insufficient free VRAM before load: free={free_b.value/1024**3:.2f} GiB < "
                f"required={min_required_vram/1024**3:.2f} GiB (short by {deficit_gib:.2f} GiB)."
            )
        self.lib.q4_create_v2.restype = ctypes.c_void_p
        self.handle = self.lib.q4_create_v2(self.max_ctx, n_slots, desired_pages, kv_quant_int, eps, rope_base)
        if not self.handle:
            raise RuntimeError(f"q4_create_v2 failed (KV pool of {desired_pages*bytes_per_page/1024**3:.2f} GiB, kv={self.kv_quant_str}); "
                               "see the [awzeal-qwen4-v2] FATAL line on stderr")
        if hasattr(self.lib, "q4_kv_page_bytes"):   # the engine's own byte count must match the table the sizing used
            self.lib.q4_kv_page_bytes.restype = ctypes.c_size_t
            self.lib.q4_kv_page_bytes.argtypes = [ctypes.c_void_p]
            _pb = int(self.lib.q4_kv_page_bytes(self.handle))
            if _pb != bytes_per_page:
                if os.environ.get("AWZEAL_ALLOW_SLICE_KV") == "1" and _pb > 0 and bytes_per_page % _pb == 0:
                    bytes_per_page = _pb
                else:
                    raise RuntimeError(f"KV page bytes mismatch for {self.kv_quant_str}: engine={_pb} python-table={bytes_per_page}")
        self.kv_bytes_per_page = bytes_per_page

        # dynexp: bind the routed-expert count from GGUF metadata BEFORE any tensor upload (fail closed on old libs)
        self.n_experts = gguf_expert_count(self.meta, self.tensors)
        if hasattr(self.lib, "q4_set_n_experts"):
            self.lib.q4_set_n_experts.argtypes = [ctypes.c_void_p, ctypes.c_int]
            self.lib.q4_set_n_experts.restype = ctypes.c_int
            rc_ne = int(self.lib.q4_set_n_experts(self.handle, self.n_experts))
            if rc_ne != 0:
                raise RuntimeError(f"engine rejected expert_count={self.n_experts} (rc={rc_ne})")
        elif self.n_experts != 256:
            raise RuntimeError(f"{os.path.basename(lib_path)} is fixed-256-expert; GGUF has expert_count={self.n_experts} "
                               "(use libawzeal_qwen4_v2_dynexp.so)")
        if self.n_experts != 256:
            print(f"[awzeal-qwen4-v2] dynexp: {self.n_experts} routed experts/layer", flush=True)

        # Bind PLE table dtype BEFORE any forward pass (fail-fast if non-Q5_0 and backend lacks q4_set_ple_type)
        bind_ple_type(self.lib, self.handle, self.ple_type, os.path.basename(lib_path))

        # Resolve PLE residency mode (ram / ssd-lru / mmap) and open sidecar fd if needed
        self._ple_fd = open_binary_ro(self.ple_path) if self.ple_is_sidecar else self._fd
        self._ple_buf = None
        self._ple_cache = None
        self._ple_mmap_obj = None
        self._ple_mm = None
        ple_nbytes = self.ple_nbytes
        req_ple_mode = (ple_mode or "auto").strip().lower()
        eff_cache_mb = int(ple_cache_mb)
        if req_ple_mode:
            if resolve_ple_profile is not None:
                prof = resolve_ple_profile(req_ple_mode, ple_cache_mb=eff_cache_mb, ple_nbytes=ple_nbytes)
                self.ple_mode = prof.ple_mode
                eff_cache_mb = prof.ple_cache_mb
            else:
                self.ple_mode = "mmap" if (req_ple_mode == "auto" and sys.platform == "win32") else ("ram" if req_ple_mode == "auto" else req_ple_mode)
        else:
            self.ple_mode = "mmap" if sys.platform == "win32" else ("ram" if ple_in_ram else "mmap")

        ple_dtype_name = PLE_TYPE_NAMES.get(self.ple_type, str(self.ple_type))
        src_tag = f"sidecar {os.path.basename(self.ple_path)}" if self.ple_is_sidecar else "embedded"
        if self.ple_mode == "ssd-lru":
            if AwzealSsdPleCache is None:
                if sys.platform == "win32":
                    print(
                        "[awzeal-qwen4-v2] WARNING: --ple-mode ssd-lru requires awzeal_ple_cache.py; "
                        "falling back to --ple-mode mmap on Windows (avoids 14 GiB private RAM preload)",
                        file=sys.stderr,
                        flush=True,
                    )
                    self.ple_mode = "mmap"
                else:
                    raise RuntimeError("ple_mode=ssd-lru requires awzeal_ple_cache.py")
            else:
                try:
                    self._ple_cache = AwzealSsdPleCache(
                        self._ple_fd,
                        self.ple_file_off,
                        ple_nbytes,
                        row_bytes=self.ple_row_bytes,
                        cache_mb=eff_cache_mb,
                    )
                    self.ple_ptr = self._ple_cache.ple_ptr
                    print(
                        f"[awzeal-qwen4-v2] PLE SSD-LRU cache ({eff_cache_mb} MiB, {ple_dtype_name} "
                        f"{self.ple_row_bytes} B/row, {self._ple_cache.total_slots:,} slots, {src_tag}, 0 B VRAM)",
                        flush=True,
                    )
                except Exception as exc:
                    if sys.platform == "win32":
                        print(
                            f"[awzeal-qwen4-v2] WARNING: --ple-mode ssd-lru is unavailable on Windows ({exc}); "
                            "falling back to --ple-mode mmap (demand-paged, 0 B private PLE bytearray)",
                            file=sys.stderr,
                            flush=True,
                        )
                        self._ple_cache = None
                        self.ple_mode = "mmap"
                    else:
                        raise
        if self.ple_mode == "ram":
            t_ple0 = time.perf_counter()
            buf = bytearray(ple_nbytes)
            mv = memoryview(buf)
            done = 0
            chunk = 64 * 1024 * 1024
            while done < ple_nbytes:
                blk = pread_portable(self._ple_fd, min(chunk, ple_nbytes - done), self.ple_file_off + done)
                if not blk:
                    break
                mv[done:done + len(blk)] = blk
                done += len(blk)
            self._ple_buf = buf
            self.ple_ptr = ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(self._ple_buf)))
            print(
                f"[awzeal-qwen4-v2] PLE preloaded into DDR5 RAM ({ple_nbytes/1024**3:.2f} GiB, "
                f"{ple_dtype_name} {self.ple_row_bytes} B/row, {src_tag}, 0 B VRAM) in {time.perf_counter()-t_ple0:.1f}s",
                flush=True,
            )
        elif self.ple_mode != "ssd-lru":
            self.ple_mode = "mmap"
            if AwzealMmapPle is not None and sys.platform != "win32":
                try:
                    self._ple_mmap_obj = AwzealMmapPle(
                        self._ple_fd,
                        self.ple_file_off,
                        ple_nbytes,
                        row_bytes=self.ple_row_bytes,
                    )
                    self.ple_ptr = self._ple_mmap_obj.ple_ptr
                    print(
                        f"[awzeal-qwen4-v2] PLE mapped MADV_RANDOM ({ple_nbytes/1024**3:.2f} GiB, "
                        f"{ple_dtype_name} {self.ple_row_bytes} B/row, {src_tag}, prefetch={self._ple_mmap_obj._has_prefetch})",
                        flush=True,
                    )
                except Exception:
                    self._ple_mmap_obj = None
            if self._ple_mmap_obj is None:
                if self.ple_is_sidecar:
                    self._ple_mm = mmap_readonly(self._ple_fd, 0)
                    ple_base = mmap_base_addr(self._ple_mm)
                    self.ple_ptr = ctypes.c_void_p(ple_base + self.ple_file_off)
                else:
                    self.ple_ptr = ctypes.c_void_p(self._base_addr + self.ple_file_off)

        gpu_bytes = 0
        loaded_layers = set()
        for name, (dims, tt, off, nbytes) in self.tensors.items():
            if name == "per_layer_token_embd.weight":
                continue
            buf = pread_portable(self._fd, nbytes, self.data_off + off)
            ptr = ctypes.c_char_p(buf)
            if not name.startswith("blk."):
                rc = self.lib.q4_load_global(self.handle, name.encode(), ptr, nbytes, tt)
                if rc < 0:
                    raise RuntimeError(f"Failed loading global {name}")
                if rc == 0:
                    gpu_bytes += nbytes
            else:
                parts = name.split(".", 2)
                il = int(parts[1])
                suf = parts[2]
                rc = self.lib.q4_load_layer_tensor(self.handle, il, suf.encode(), ptr, nbytes, tt, 0)
                if rc < 0:
                    raise RuntimeError(f"Failed loading {name}")
                if rc == 0:
                    gpu_bytes += nbytes
                if il not in loaded_layers and (il + 1) % 10 == 0 and suf == "ffn_down_shexp.weight":
                    loaded_layers.add(il)
                    print(f"[awzeal-qwen4-v2] loaded through layer {il+1}/40 ({gpu_bytes/1024**3:.2f} GiB GPU, {time.perf_counter()-t0:.1f}s)", flush=True)

        if self.dflash2_path:
            from awzeal_spec_verify import load_dflash2_safetensors
            self.dflash2_info = load_dflash2_safetensors(
                self.lib, self.handle, self.dflash2_path, quant_mode=self.dflash2_quant,
            )
            gpu_bytes += int(self.dflash2_info["weight_bytes"])
            print(f"[awzeal-qwen4-v2] DFlash2 draft head loaded: {os.path.basename(self.dflash2_path)} "
                  f"({self.dflash2_info['weight_mib']} MiB = {self.dflash2_info['weight_gib']} GiB, "
                  f"quant_mode={self.dflash2_info['quant_mode']}, {self.dflash2_info['load_s']}s)", flush=True)
        rc = self.lib.q4_capture_graph(self.handle)
        self.graph_captured = (rc == 0)
        if self.mtp_gguf_path:
            from awzeal_spec_verify import load_mtp_gguf
            self.mtp_info = load_mtp_gguf(self.lib, self.handle, self.mtp_gguf_path)
            gpu_bytes += int(self.mtp_info["weight_bytes"])
            print(f"[awzeal-qwen4-v2] MTP draft head loaded: {os.path.basename(self.mtp_gguf_path)} "
                  f"({self.mtp_info['weight_mib']} MiB = {self.mtp_info['weight_gib']} GiB, "
                  f"{self.mtp_info['tensors_loaded']} tensors)", flush=True)
        if resolved_mmproj:
            self.attach_mmproj(resolved_mmproj)
        self.load_s = time.perf_counter() - t0
        self.gpu_bytes = gpu_bytes
        mm_note = f" | mmproj={os.path.basename(self.mmproj_path)} ({self.mmproj_vram_bytes/1024**2:.1f} MiB)" if self.mmproj_ready and self.mmproj_path else ""
        print(
            f"[awzeal-qwen4-v2] READY in {self.load_s:.2f}s | gpu_weights={gpu_bytes/1024**3:.2f} GiB | "
            f"slots={n_slots} | kv={self.kv_quant_str} ({desired_pages*64:,} tok) | cuda_graphs={self.graph_captured}{mm_note}",
            flush=True,
        )

    def attach_mmproj(self, mmproj_path: str) -> None:
        rc = int(self.lib.q4_mmproj_load(self.handle, mmproj_path.encode("utf-8")))
        if rc != 0:
            raise RuntimeError(f"q4_mmproj_load failed rc={rc} for {mmproj_path}")
        p = ctypes.c_int(16)
        m = ctypes.c_int(2)
        d = ctypes.c_int(2048)
        sz = ctypes.c_int(768)
        mean3 = (ctypes.c_float * 3)()
        std3 = (ctypes.c_float * 3)()
        if int(
            self.lib.q4_mmproj_dims(
                self.handle, ctypes.byref(p), ctypes.byref(m), ctypes.byref(d), ctypes.byref(sz), mean3, std3
            )
        ) == 0:
            self.mm_patch = int(p.value)
            self.mm_merge = int(m.value)
            self.mm_proj_dim = int(d.value)
            self.mm_img_size = int(sz.value)
            self.mm_mean = (float(mean3[0]), float(mean3[1]), float(mean3[2]))
            self.mm_std = (float(std3[0]), float(std3[1]), float(std3[2]))
        self.mmproj_vram_bytes = int(self.lib.q4_mmproj_vram_bytes(self.handle))
        self.mmproj_path = mmproj_path
        self.mmproj_ready = True

    def encode_image_rgb(self, chw: Any, width: int, height: int) -> tuple[Any, int, int]:
        if not self.mmproj_ready:
            raise VisionUnavailableError("Engine has no `mmproj` vision projector loaded.")
        nx_exp = width // (self.mm_patch * self.mm_merge)
        ny_exp = height // (self.mm_patch * self.mm_merge)
        n_vis_exp = nx_exp * ny_exp
        out_buf = (ctypes.c_float * (n_vis_exp * self.mm_proj_dim))()
        c_nx, c_ny = ctypes.c_int(0), ctypes.c_int(0)
        chw_ptr = int(chw.ctypes.data) if hasattr(chw, "ctypes") else ctypes.addressof(chw)
        with self._mmproj_lock:
            n_vis = int(
                self.lib.q4_mmproj_encode_rgb(
                    self.handle,
                    ctypes.c_void_p(chw_ptr),
                    int(width),
                    int(height),
                    ctypes.c_void_p(ctypes.addressof(out_buf)),
                    ctypes.byref(c_nx),
                    ctypes.byref(c_ny),
                )
            )
        if n_vis != n_vis_exp:
            raise RuntimeError(f"q4_mmproj_encode_rgb failed rc={n_vis} (expected {n_vis_exp})")
        return out_buf, int(c_nx.value), int(c_ny.value)

    def prepare_multimodal_messages(
        self,
        messages: List[dict],
        *,
        enable_thinking: bool = False,
        tools: Optional[List[dict]] = None,
    ) -> Qwen4MultimodalPrefill:
        if not self.mmproj_ready:
            raise VisionUnavailableError(
                "Vision input (`image_url`) is not supported because this engine has no `mmproj` loaded."
            )
        if build_qwen4_multimodal_prefill is None:
            raise RuntimeError("build_qwen4_multimodal_prefill unavailable in awzeal_qwen4_engine")
        max_pixels = int(os.environ.get("AWZEAL_MMPROJ_MAX_PIXELS", "1048576"))
        min_pixels = int(os.environ.get("AWZEAL_MMPROJ_MIN_PIXELS", "8192"))
        return build_qwen4_multimodal_prefill(
            messages,
            self.tok,
            self.encode_image_rgb,
            enable_thinking=enable_thinking,
            tools=tools,
            max_ctx=self.max_ctx,
            patch=self.mm_patch,
            merge=self.mm_merge,
            proj_dim=self.mm_proj_dim,
            mean=self.mm_mean,
            std=self.mm_std,
            ple_image_token_id=self.ple_image_token_id,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )

    def prepare_ple_carray(self, c_arr: Any, n: int) -> None:
        """Remap raw PLE row IDs (ssd-lru) or issue MADV_WILLNEED prefetch (mmap) before GPU launch."""
        if n <= 0:
            return
        if self._ple_cache is not None:
            self._ple_cache.remap_carray_in_place(c_arr, n)
        elif self._ple_mmap_obj is not None:
            self._ple_mmap_obj.prefetch(c_arr, n, self.ple_row_bytes)

    def ple_rows_for_step(self, hist: List[int]) -> List[int]:
        eos = self.ple_eos
        ngram = self.ple_ngram
        per_gram = self.ple_per_gram
        mults = self.ple_mults
        offsets = self.ple_offsets
        vocabs = self.ple_vocabs
        hlen = len(hist)
        ctx = [hist[-1]]
        cut = False
        for s in range(1, ngram):
            idx = hlen - 1 - s
            t = -1 if (cut or idx < 0) else hist[idx]
            cut = cut or (t < 0) or (t == eos)
            ctx.append(eos if cut else t)
        rows = [0] * self.ple_n_heads
        m0 = (ctx[0] * mults[0]) & _MASK64
        for n in range(2, ngram + 1):
            mixed = m0
            for j in range(1, n):
                mixed ^= (ctx[j] * mults[j]) & _MASK64
            base = (n - 2) * per_gram
            for g in range(per_gram):
                hi = base + g
                rows[hi] = int((mixed % vocabs[hi]) + offsets[hi])
        return rows

    def ple_rows_for_slice(self, hist_prefix: List[int], new_ids: List[int]) -> List[int]:
        out: List[int] = []
        eos = self.ple_eos
        ngram = self.ple_ngram
        per_gram = self.ple_per_gram
        mults = self.ple_mults
        offsets = self.ple_offsets
        vocabs = self.ple_vocabs
        # Maintain rolling window of last `ngram` tokens
        win = list(hist_prefix[-(ngram - 1):]) if ngram > 1 else []
        for tid in new_ids:
            win.append(tid)
            if len(win) > ngram:
                del win[0]
            wlen = len(win)
            ctx = [win[-1]]
            cut = False
            for s in range(1, ngram):
                idx = wlen - 1 - s
                t = -1 if (cut or idx < 0) else win[idx]
                cut = cut or (t < 0) or (t == eos)
                ctx.append(eos if cut else t)
            m0 = (ctx[0] * mults[0]) & _MASK64
            for n in range(2, ngram + 1):
                mixed = m0
                for j in range(1, n):
                    mixed ^= (ctx[j] * mults[j]) & _MASK64
                base = (n - 2) * per_gram
                for g in range(per_gram):
                    hi = base + g
                    out.append(int((mixed % vocabs[hi]) + offsets[hi]))
        return out

    def kv_stats(self) -> tuple[int, int]:
        u, t = ctypes.c_int(0), ctypes.c_int(0)
        self.lib.q4_get_kv_stats(self.handle, ctypes.byref(u), ctypes.byref(t))
        return int(u.value), int(t.value)


    def load_lora_adapter(self, gguf_path: str) -> dict[str, Any]:
        """Load a LoRA GGUF adapter onto GPU. Default scale is ALWAYS 0.0 (never applied unless requested)."""
        if not self.lora_supported:
            raise RuntimeError("Loaded libawzeal_qwen4_v2.so does not export q4_lora_* symbols")
        from awzeal_lora_gguf import load_lora_gguf

        adapter = load_lora_gguf(gguf_path, validate_qwen4_dims=False)
        aid = len(self._lora_adapters)
        rc = int(self.lib.q4_lora_register(
            self.handle, aid, os.path.basename(gguf_path).encode("utf-8"),
            ctypes.c_float(adapter.alpha), int(adapter.rank),
        ))
        if rc != 0:
            raise RuntimeError(f"q4_lora_register failed (rc={rc}) for {gguf_path}")
        uploaded = 0
        for pair in adapter.pairs:
            a_ptr = pair.lora_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            b_ptr = pair.lora_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            rc = int(self.lib.q4_lora_set_tensor(
                self.handle, aid, pair.layer, pair.target_id,
                a_ptr, b_ptr, pair.in_dim, pair.out_dim, pair.rank,
            ))
            if rc != 0:
                raise RuntimeError(
                    f"q4_lora_set_tensor failed (rc={rc}) for blk.{pair.layer}.{pair.target_name}"
                )
            uploaded += 1
        meta = {
            "id": aid,
            "path": adapter.path,
            "architecture": adapter.architecture,
            "alpha": adapter.alpha,
            "rank": adapter.rank,
            "n_tensors": uploaded,
            "scale": 0.0,
        }
        self._lora_adapters.append(meta)
        self._lora_default_scales[aid] = 0.0
        print(
            f"[awzeal-qwen4-v2] LoRA id={aid} loaded: {os.path.basename(gguf_path)} "
            f"(rank={adapter.rank}, alpha={adapter.alpha}, pairs={uploaded}, default_scale=0.0)",
            flush=True,
        )
        return dict(meta)

    def list_lora_adapters(self) -> List[dict[str, Any]]:
        out = []
        for m in self._lora_adapters:
            row = dict(m)
            row["scale"] = float(self._lora_default_scales.get(m["id"], 0.0))
            out.append(row)
        return out

    def set_default_lora_scales(self, items: List[dict[str, Any]]) -> List[dict[str, Any]]:
        valid_ids = {m["id"] for m in self._lora_adapters}
        for item in items:
            if not isinstance(item, dict) or "id" not in item:
                continue
            aid = int(item["id"])
            if aid not in valid_ids:
                raise ValueError(f"Unknown LoRA adapter id {aid}")
            self._lora_default_scales[aid] = float(item.get("scale", 0.0))
        return self.list_lora_adapters()

    def _resolve_lora_adapter_id(self, raw_id: Any) -> int:
        valid_ids = {int(m["id"]) for m in self._lora_adapters}
        if isinstance(raw_id, bool):
            raise ValueError(f"Invalid LoRA adapter id {raw_id!r}")
        if isinstance(raw_id, int):
            if raw_id not in valid_ids:
                raise ValueError(f"Unknown LoRA adapter id {raw_id}")
            return raw_id
        if isinstance(raw_id, str):
            s = raw_id.strip()
            if not s:
                raise ValueError("Empty LoRA adapter id")
            if re.fullmatch(r"[+-]?\d+", s):
                aid = int(s)
                if aid not in valid_ids:
                    raise ValueError(f"Unknown LoRA adapter id {aid}")
                return aid
            low = s.lower()
            for m in self._lora_adapters:
                cands = set()
                for k in ("lora_id", "name", "alias"):
                    v = m.get(k)
                    if v:
                        cands.add(str(v).strip().lower())
                p = str(m.get("path") or "").strip()
                if p:
                    base = os.path.basename(p).lower()
                    cands.add(base)
                    stem = Path(base).stem
                    cands.add(stem)
                    if stem.endswith(".adapter"):
                        cands.add(stem[: -len(".adapter")])
                if low in cands:
                    return int(m["id"])
            raise ValueError(f"Unknown LoRA adapter id {s!r}")
        try:
            aid = int(raw_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid LoRA adapter id {raw_id!r}") from exc
        if aid not in valid_ids:
            raise ValueError(f"Unknown LoRA adapter id {aid}")
        return aid

    @staticmethod
    def _parse_finite_lora_scale(raw_scale: Any, label: str = "scale") -> float:
        if isinstance(raw_scale, bool):
            raise ValueError(f"Invalid LoRA {label}: {raw_scale!r}")
        try:
            sc = float(raw_scale)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid LoRA {label}: {raw_scale!r}") from exc
        if not math.isfinite(sc):
            raise ValueError(f"Non-finite LoRA {label}: {raw_scale!r}")
        return sc

    def resolve_request_lora(
        self,
        req_lora: Any = None,
        *,
        lora_header: Optional[str] = None,
        lora_ids: Any = None,
        lora_scales: Any = None,
    ) -> dict[int, float]:
        """Resolve effective non-zero {adapter_id: scale} for a request. Default is always 0.0 unless set.

        Merges `X-Awzeal-Lora-Ids` header with JSON body fields (`lora_ids`, `lora_scales`, `lora`),
        with JSON body taking explicit precedence whenever both header and body are provided.
        """
        hdr_entries = parse_lora_ids_header(lora_header)
        has_header = bool(hdr_entries)
        has_body_lora = isinstance(req_lora, list)
        has_body_ids = lora_ids is not None
        has_body_scales = lora_scales is not None
        has_body = has_body_lora or has_body_ids or has_body_scales

        if not has_header and not has_body:
            return {aid: s for aid, s in self._lora_default_scales.items() if abs(s) > 1e-8}

        merged: dict[int, float] = {}
        # 1. HTTP header `X-Awzeal-Lora-Ids`
        for raw_id, sc in hdr_entries:
            aid = self._resolve_lora_adapter_id(raw_id)
            merged[aid] = sc

        # 2. Explicit empty body override clears header/defaults
        if (
            (has_body_lora and len(req_lora) == 0 and not has_body_ids and not has_body_scales)
            or (
                has_body_ids
                and not has_body_scales
                and not has_body_lora
                and (
                    (isinstance(lora_ids, list) and len(lora_ids) == 0)
                    or (isinstance(lora_ids, str) and not lora_ids.strip())
                )
            )
        ):
            return {}

        # 3. JSON body `lora_ids`
        body_id_entries: List[tuple[int, float]] = []
        if has_body_ids:
            if isinstance(lora_ids, str):
                for raw_id, sc in parse_lora_ids_header(lora_ids):
                    body_id_entries.append((self._resolve_lora_adapter_id(raw_id), sc))
            elif isinstance(lora_ids, list):
                for item in lora_ids:
                    if isinstance(item, dict) and "id" in item:
                        aid = self._resolve_lora_adapter_id(item["id"])
                        sc = self._parse_finite_lora_scale(item.get("scale", 1.0))
                        body_id_entries.append((aid, sc))
                    elif isinstance(item, str) and "=" in item:
                        for raw_id, sc in parse_lora_ids_header(item):
                            body_id_entries.append((self._resolve_lora_adapter_id(raw_id), sc))
                    else:
                        body_id_entries.append((self._resolve_lora_adapter_id(item), 1.0))
            elif isinstance(lora_ids, int) and not isinstance(lora_ids, bool):
                body_id_entries.append((self._resolve_lora_adapter_id(lora_ids), 1.0))
            else:
                raise ValueError("lora_ids must be a list, comma-separated string, or integer")

        # 4. JSON body `lora_scales` (takes explicit precedence over header and `lora_ids` defaults)
        if has_body_scales:
            if isinstance(lora_scales, dict):
                for aid, sc in body_id_entries:
                    merged[aid] = sc
                for raw_k, raw_v in lora_scales.items():
                    aid = self._resolve_lora_adapter_id(raw_k)
                    merged[aid] = self._parse_finite_lora_scale(raw_v)
            elif isinstance(lora_scales, list):
                if not has_body_ids:
                    raise ValueError("lora_scales as a list requires lora_ids")
                if len(lora_scales) != len(body_id_entries):
                    raise ValueError(
                        f"lora_scales length ({len(lora_scales)}) must match lora_ids length ({len(body_id_entries)})"
                    )
                for (aid, _default_sc), raw_v in zip(body_id_entries, lora_scales):
                    merged[aid] = self._parse_finite_lora_scale(raw_v)
            elif isinstance(lora_scales, (int, float)) and not isinstance(lora_scales, bool):
                sc = self._parse_finite_lora_scale(lora_scales)
                if body_id_entries:
                    for aid, _ in body_id_entries:
                        merged[aid] = sc
                else:
                    for aid in list(merged.keys()):
                        merged[aid] = sc
            else:
                raise ValueError("lora_scales must be a dict, list, or number")
        elif has_body_ids:
            for aid, sc in body_id_entries:
                merged[aid] = sc

        # 5. JSON body `lora` list of {id, scale} (highest explicit precedence)
        if has_body_lora:
            if len(req_lora) == 0:
                merged.clear()
            else:
                for item in req_lora:
                    if not isinstance(item, dict) or "id" not in item:
                        continue
                    aid = self._resolve_lora_adapter_id(item["id"])
                    sc = self._parse_finite_lora_scale(item.get("scale", 0.0))
                    merged[aid] = sc

        return {aid: sc for aid, sc in merged.items() if abs(sc) > 1e-8}

    def apply_slot_lora(self, slot: int, scales: dict[int, float]) -> None:
        if not self.lora_supported:
            return
        self.lib.q4_lora_clear_slot(self.handle, int(slot))
        for aid, sc in scales.items():
            if abs(sc) > 1e-8:
                self.lib.q4_lora_set_slot_scale(self.handle, int(slot), int(aid), ctypes.c_float(float(sc)))

    def read_topk_logprobs(self, row: int, k: int, chosen_id: int) -> Optional[dict[str, Any]]:
        if not self.logprobs_supported:
            return None
        kk = max(1, min(int(k or 5), 20))
        ids = (ctypes.c_int32 * kk)()
        lps = (ctypes.c_float * kk)()
        chosen_lp = ctypes.c_float(0.0)
        rc = int(self.lib.q4_get_logits_topk(
            self.handle, int(row), kk, ids, lps, ctypes.c_int32(int(chosen_id)), ctypes.byref(chosen_lp),
        ))
        if rc != 0:
            return None
        top_list = []
        for j in range(kk):
            tid = int(ids[j])
            if tid < 0:
                continue
            top_list.append({
                "token": self.tok.decode([tid]),
                "token_id": tid,
                "logprob": round(float(lps[j]), 6),
            })
        return {
            "token": self.tok.decode([int(chosen_id)]) if chosen_id >= 0 else "",
            "token_id": int(chosen_id),
            "logprob": round(float(chosen_lp.value), 6),
            "top_logprobs": top_list,
        }


@dataclass
class _GenRequest:
    req_id: str
    priority: int
    seq_no: int
    prompt_ids: List[int]
    max_new_tokens: int
    temperature: float
    top_p: float
    stop_strs: List[str]
    out_q: queue.Queue = field(default_factory=queue.Queue)
    cancelled: threading.Event = field(default_factory=threading.Event)
    cancel_check: Optional[Any] = None
    t_submit: float = 0.0
    reasoning_budget: int = 0
    in_think: bool = False
    think_tokens: int = 0
    top_k: int = 0
    min_p: float = 0.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    seed: Optional[int] = None
    rng: Optional[random.Random] = None

    # Runtime slot state (owned exclusively by scheduler thread)
    slot: int = -1
    prefill_pos: int = 0
    hist: List[int] = field(default_factory=list)
    gen_ids: List[int] = field(default_factory=list)
    emitted: str = ""
    next_tok: int = -1
    t_prefill_start: float = 0.0
    prefill_s: float = 0.0
    t_decode_start: float = 0.0
    decode_steps: int = 0
    finish_reason: str = "length"
    reclaimed: int = 0
    has_vision: bool = False
    vis_embd_buf: Any = None
    ext_row_ids: Optional[List[int]] = None
    pos_thw_flat: Optional[List[int]] = None
    rope_delta: int = 0
    vision_encode_ms: float = 0.0
    vision_tokens: int = 0
    lora_scales: dict[int, float] = field(default_factory=dict)
    lora_key: int = 0
    pkv_system_end: int = 0
    want_logprobs: bool = False
    top_logprobs: int = 0
    token_logprobs: List[dict[str, Any]] = field(default_factory=list)
    pkv_cached_tokens: int = 0
    t_last_progress: float = 0.0
    prefill_tokens_done: int = 0
    prefill_gpu_s: float = 0.0
    constraint: Optional[Any] = None

    def needs_host_sampling(self) -> bool:
        return bool(
            self.constraint is not None
            or self.top_k > 0
            or self.min_p > 0.0
            or abs(self.presence_penalty) > 1e-6
            or abs(self.frequency_penalty) > 1e-6
            or abs(self.repetition_penalty - 1.0) > 1e-6
            or self.seed is not None
        )


def build_prefill_progress_payload(req: Any, last_prefill_tps: float = 0.0) -> dict[str, Any]:
    """Build structured live prefill progress payload for SSE frames and GET /health."""
    total = max(1, len(getattr(req, "prompt_ids", ()) or ()))
    done = min(total, max(0, int(getattr(req, "prefill_pos", 0))))
    pct = round((done * 100.0) / total, 1)
    pkv_hit = max(0, min(total, int(getattr(req, "pkv_cached_tokens", 0))))
    pf_toks = int(getattr(req, "prefill_tokens_done", 0))
    pf_s = float(getattr(req, "prefill_gpu_s", 0.0))
    if pf_s > 1e-6 and pf_toks > 0:
        tps = round(pf_toks / pf_s, 1)
    else:
        tps = round(float(last_prefill_tps or 0.0), 1)
    return {
        "phase": "prefill",
        "done": done,
        "total": total,
        "pct": pct,
        "tps": tps,
        "pkv_hit": pkv_hit,
    }


def build_sse_progress_chunk(
    req_id: str,
    created: int,
    model_id: str,
    progress: dict[str, Any],
) -> dict[str, Any]:
    """Build an OpenAI-SDK-safe SSE chunk carrying `aither_progress` metadata."""
    return {
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": int(created),
        "model": model_id,
        "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
        "aither_progress": dict(progress),
    }


DEFAULT_DRAIN_TTL_S = 45.0


def _resolve_drain_ttl_s(raw_ttl: Any = None) -> float:
    """Resolve unleased GPU drain TTL in seconds (body ttl_s -> env AWZEAL_DRAIN_TTL_S -> 45.0s)."""
    if raw_ttl is None or raw_ttl == "":
        raw_ttl = os.environ.get("AWZEAL_DRAIN_TTL_S", str(DEFAULT_DRAIN_TTL_S))
    try:
        val = float(raw_ttl)
    except (TypeError, ValueError):
        val = DEFAULT_DRAIN_TTL_S
    if not math.isfinite(val) or val <= 0.0:
        val = DEFAULT_DRAIN_TTL_S
    return max(0.01, min(val, 3600.0))


def _is_interactive(req: _GenRequest) -> bool:
    return req.priority <= 0


class _ContinuousBatchScheduler:
    """Single-GPU scheduler: bounded interleaved chunked prefill + interactive-priority admission + batched decode.

    Every scheduler tick issues AT MOST ONE bounded prefill chunk (never a whole long prompt in one
    blocking call), followed by one batched decode step for every active stream:
      * Interactive (priority 0) prefill always runs first, in `prefill_chunk`-token chunks, with one
        decode step between chunks so live streams never freeze.
      * Background prefill shares GPU time with active decode through a deficit/credit budget
        (`bg_prefill_share`, or the lower `bg_prefill_share_interactive` while an interactive stream is
        decoding) and uses smaller `prefill_chunk_busy` chunks to bound inter-token stalls.
      * Among background prefills: shortest-remaining-first with aging, so a 14k-token prompt never
        blocks a 1k-token one for minutes, and no long prompt starves.
      * `interactive_slots` slots are never handed to background requests; an interactive arrival that
        finds no free slot also reclaims a background slot whose prefill has not started yet.
      * Requests whose client disconnected are cancelled between chunks (no zombie 14k prefills).
    """

    def __init__(
        self,
        engine: AwzealQwen4V2Engine,
        model_id: str,
        extra_aliases: List[str],
        prefill_chunk: int = 128,
        prefill_chunk_busy: int = 32,
        interactive_slots: int = 1,
        bg_prefill_share: float = 0.5,
        bg_prefill_share_interactive: float = 0.2,
        prefill_aging_tps: float = 64.0,
        pkv_dir: Any = None,
        pkv_max_disk_gib: Optional[float] = None,
        prefill_progress_interval_s: Optional[float] = None,
        api_key: str = "",
    ) -> None:
        self.engine = engine
        self.model_id = model_id
        self.extra_aliases = [a.strip() for a in extra_aliases if a.strip() and a.strip() != model_id]
        self.api_key = str(api_key or "").strip()
        self.started_at = time.time()
        self.requests_served = 0
        self.last_single_tps = 0.0
        self.last_batch_tps = 0.0
        self.last_batch_size = 0
        self.last_prefill_tps = 0.0

        self.prefill_chunk = max(1, int(prefill_chunk))
        self.prefill_chunk_busy = max(1, min(int(prefill_chunk_busy), self.prefill_chunk))
        self.interactive_slots = max(0, min(int(interactive_slots), engine.n_slots - 1))
        self.bg_prefill_share = min(0.95, max(0.05, float(bg_prefill_share)))
        self.bg_prefill_share_interactive = min(0.95, max(0.05, float(bg_prefill_share_interactive)))
        self.prefill_aging_tps = max(0.0, float(prefill_aging_tps))
        self.prefill_progress_interval_s = max(
            0.1,
            float(
                prefill_progress_interval_s
                if prefill_progress_interval_s is not None
                else os.environ.get("AWZEAL_PREFILL_PROGRESS_INTERVAL_S", "1.5")
            ),
        )
        self._bg_credit = 0.0
        self.stats: dict[str, Any] = {
            "prefill_chunks": 0,
            "prefill_tokens": 0,
            "prefill_gpu_s": 0.0,
            "decode_steps": 0,
            "decode_gpu_s": 0.0,
            "slot_reclaims": 0,
            "cancelled_pending": 0,
            "cancelled_prefill": 0,
            "cancelled_decode": 0,
            "max_tick_gpu_s": 0.0,
        }

        self._cv = threading.Condition()
        self._pending: List[tuple[int, int, _GenRequest]] = []
        self._seq_counter = 0
        self._free_slots: List[int] = list(range(engine.n_slots))
        self._slot_owner: List[Optional[_GenRequest]] = [None] * engine.n_slots
        self._slot_info: List[dict[str, Any]] = [
            {"id": i, "is_processing": False, "pos": 0, "n_ctx": engine.max_ctx, "state": "idle", "priority": None, "n_prompt": 0}
            for i in range(engine.n_slots)
        ]
        self._prefilling: List[_GenRequest] = []
        self._decoding: List[_GenRequest] = []
        self._stop_ev = threading.Event()
        self._lease_lock = threading.Lock()
        self._gpu_draining: bool = False
        self._gpu_drain_started_at: Optional[float] = None
        self._gpu_drain_ttl_s: float = _resolve_drain_ttl_s()
        self._gpu_lease: Optional[dict[str, Any]] = None
        self._cuda_fatal_error: Optional[str] = None
        pkv_kwargs: dict[str, Any] = {
            "tokenizer": getattr(engine, "tok", None),
            "model_sig": compute_model_sig(
                getattr(engine, "gguf_path", ""),
                getattr(engine, "kv_quant_str", "fp16"),
                int(getattr(engine, "max_ctx", 0)),
            ),
            "model_fp": f"{model_id}:{engine.kv_quant_str}",
        }
        if pkv_dir is not None:
            pkv_kwargs["disk_dir"] = pkv_dir
        if pkv_max_disk_gib is not None:
            pkv_kwargs["max_disk_gib"] = pkv_max_disk_gib
        self._pkv = PrefixKV(engine.lib, engine.handle, **pkv_kwargs)
        _te_ids = engine.tok.encode("</think>")
        self._think_end_id: Optional[int] = int(_te_ids[-1]) if len(_te_ids) == 1 else None
        _im_ids = engine.tok.encode("<|im_end|>")
        self._im_end_id: Optional[int] = int(_im_ids[-1]) if len(_im_ids) == 1 else None
        self._worker = threading.Thread(target=self._run_loop, name="awzeal-v2-sched", daemon=True)
        self._worker.start()

    # ------------------------------------------------------------------ submission / introspection
    def submit(
        self,
        prompt_text: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop: Optional[List[str]],
        priority: int = 1,
        lora_scales: Optional[dict[int, float]] = None,
        want_logprobs: bool = False,
        top_logprobs: int = 0,
        cancel_check: Optional[Any] = None,
        reasoning_budget: int = 0,
        in_think: bool = False,
        top_k: int = 0,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        seed: Optional[int] = None,
        is_chat: bool = True,
        constraint: Optional[Any] = None,
    ) -> _GenRequest:
        prompt_ids = self.engine.tok.encode(prompt_text)
        if not prompt_ids:
            prompt_ids = [self.engine.eos_id]
        if len(prompt_ids) >= self.engine.max_ctx - 8:
            prompt_ids = prompt_ids[-(self.engine.max_ctx - 8):]
        max_new = min(max_new_tokens, max(1, self.engine.max_ctx - len(prompt_ids) - 1))
        stop_strs = [s for s in (stop or []) if s]
        scales_dict = dict(lora_scales or {})
        pkv_system_end = 0
        if is_chat and self._im_end_id is not None:
            try:
                first_end = prompt_ids.index(self._im_end_id)
                if first_end >= 64:
                    pkv_system_end = first_end + 1
            except ValueError:
                pkv_system_end = 0
        with self._cv:
            self._seq_counter += 1
            req = _GenRequest(
                req_id=uuid.uuid4().hex[:12],
                priority=priority,
                seq_no=self._seq_counter,
                prompt_ids=prompt_ids,
                max_new_tokens=max_new,
                temperature=temperature,
                top_p=top_p,
                stop_strs=stop_strs,
                cancel_check=cancel_check,
                t_submit=time.perf_counter(),
                reasoning_budget=max(0, int(reasoning_budget or 0)),
                in_think=bool(in_think),
                top_k=max(0, int(top_k or 0)),
                min_p=max(0.0, min(1.0, float(min_p or 0.0))),
                presence_penalty=float(presence_penalty or 0.0),
                frequency_penalty=float(frequency_penalty or 0.0),
                repetition_penalty=float(repetition_penalty if repetition_penalty is not None else 1.0),
                seed=(int(seed) if seed is not None else None),
                rng=(random.Random(int(seed)) if seed is not None else None),
                lora_scales=scales_dict,
                lora_key=_compute_lora_key(scales_dict),
                pkv_system_end=pkv_system_end,
                want_logprobs=bool(want_logprobs),
                top_logprobs=max(0, min(int(top_logprobs or 0), 20)),
                constraint=constraint,
            )
            heapq.heappush(self._pending, (priority, self._seq_counter, req))
            self._cv.notify()
        return req

    def submit_multimodal(
        self,
        mm_prefill: Qwen4MultimodalPrefill,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop: Optional[List[str]],
        priority: int = 1,
        cancel_check: Optional[Any] = None,
        constraint: Optional[Any] = None,
    ) -> _GenRequest:
        prompt_ids = list(mm_prefill.prompt_ids)
        max_new = min(max_new_tokens, max(1, self.engine.max_ctx - len(prompt_ids) - 1))
        stop_strs = [s for s in (stop or []) if s]
        with self._cv:
            self._seq_counter += 1
            req = _GenRequest(
                req_id=uuid.uuid4().hex[:12],
                priority=priority,
                seq_no=self._seq_counter,
                prompt_ids=prompt_ids,
                max_new_tokens=max_new,
                temperature=temperature,
                top_p=top_p,
                stop_strs=stop_strs,
                cancel_check=cancel_check,
                t_submit=time.perf_counter(),
                has_vision=bool(mm_prefill.vision_tokens > 0),
                vis_embd_buf=mm_prefill.vis_embd_buf,
                ext_row_ids=mm_prefill.ext_row_ids,
                pos_thw_flat=mm_prefill.pos_thw_flat,
                rope_delta=int(mm_prefill.rope_delta),
                vision_encode_ms=float(mm_prefill.vision_encode_ms),
                vision_tokens=int(mm_prefill.vision_tokens),
                constraint=constraint,
            )
            heapq.heappush(self._pending, (priority, self._seq_counter, req))
            self._cv.notify()
        return req

    def slots_snapshot(self) -> List[dict[str, Any]]:
        return [dict(s) for s in self._slot_info]

    # ------------------------------------------------------------------ GPU VRAM lease / slot-drain API
    def _gpu_vram_info(self) -> dict[str, Any]:
        free_mib = 0.0
        total_mib = 0.0
        try:
            free_b, total_b = ctypes.c_size_t(0), ctypes.c_size_t(0)
            self.engine.lib.q4_get_vram(ctypes.byref(free_b), ctypes.byref(total_b))
            free_mib = round(free_b.value / (1024 * 1024), 1)
            total_mib = round(total_b.value / (1024 * 1024), 1)
        except Exception:
            pass
        return {
            "vram_free_mib": free_mib,
            "vram_total_mib": total_mib,
            "gpu_weights_gib": round(getattr(self.engine, "gpu_bytes", 0) / 1024**3, 3),
            "mmproj_vram_mib": round(getattr(self.engine, "mmproj_vram_bytes", 0) / (1024 * 1024), 1),
            "weight_eviction_supported": False,
            "so_boundary": (
                "libawzeal_qwen4_v2.so pins model weights + CUDA graph to the q4_create_v2() handle "
                "(exports q4_create_v2, q4_load_global, q4_load_layer_tensor, q4_destroy_v2; no in-place "
                "CUDA weight eviction/reload symbol). Drain active slots via POST /v1/gpu/drain or "
                "POST /v1/gpu/lease before stopping the awzeal service to reclaim full VRAM."
            ),
        }

    def _expire_lease_locked(self, now: float, mono_now: Optional[float] = None) -> None:
        if mono_now is None:
            mono_now = time.monotonic()
        if self._gpu_lease is not None and now >= float(self._gpu_lease.get("expires_at", 0.0)):
            self._gpu_lease = None
            self._gpu_draining = False
            self._gpu_drain_started_at = None
        if self._gpu_draining and self._gpu_lease is None:
            if self._gpu_drain_started_at is None:
                self._gpu_drain_started_at = mono_now
            elif (mono_now - self._gpu_drain_started_at) > float(self._gpu_drain_ttl_s):
                self._gpu_draining = False
                self._gpu_drain_started_at = None

    def _gpu_lease_status_locked(self, now: float, mono_now: Optional[float] = None) -> dict[str, Any]:
        if mono_now is None:
            mono_now = time.monotonic()
        self._expire_lease_locked(now, mono_now)
        lease_copy: Optional[dict[str, Any]] = None
        if self._gpu_lease is not None:
            lease_copy = dict(self._gpu_lease)
            lease_copy["ttl_remaining_s"] = round(max(0.0, lease_copy["expires_at"] - now), 1)
        drain_ttl_s: Optional[float] = None
        drain_ttl_remaining_s: Optional[float] = None
        if self._gpu_draining and self._gpu_lease is None and self._gpu_drain_started_at is not None:
            drain_ttl_s = round(float(self._gpu_drain_ttl_s), 3)
            drain_ttl_remaining_s = round(max(0.0, float(self._gpu_drain_ttl_s) - (mono_now - self._gpu_drain_started_at)), 3)
        active_slots = sum(1 for s in self._slot_info if s["is_processing"])
        pending_count = len(self._pending)
        return {
            "leased": lease_copy is not None,
            "draining": bool(self._gpu_draining),
            "lease": lease_copy,
            "drain_ttl_s": drain_ttl_s,
            "drain_ttl_remaining_s": drain_ttl_remaining_s,
            "active_slots": active_slots,
            "n_slots": self.engine.n_slots,
            "pending": pending_count,
            "idle": active_slots == 0 and pending_count == 0,
            **self._gpu_vram_info(),
        }

    def gpu_lease_status(self) -> dict[str, Any]:
        now = time.time()
        mono_now = time.monotonic()
        with self._lease_lock:
            return self._gpu_lease_status_locked(now, mono_now)

    def is_gpu_yielding(self) -> Optional[dict[str, Any]]:
        now = time.time()
        mono_now = time.monotonic()
        with self._lease_lock:
            self._expire_lease_locked(now, mono_now)
            if not self._gpu_draining and self._gpu_lease is None:
                return None
            return self._gpu_lease_status_locked(now, mono_now)

    def _wait_slots_drained(self, timeout_s: float, cancel_pending: bool = False) -> bool:
        if cancel_pending:
            with self._cv:
                while self._pending:
                    _, _, req = heapq.heappop(self._pending)
                    req.cancelled.set()
                    req.out_q.put(("error", "GPU drain requested"))
                    self.stats["cancelled_pending"] += 1
        deadline = time.monotonic() + max(0.0, min(float(timeout_s), 60.0))
        while True:
            active = sum(1 for s in self._slot_info if s["is_processing"])
            pending = len(self._pending)
            if active == 0 and pending == 0:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    def drain_gpu(
        self,
        timeout_s: float = 15.0,
        reason: str = "gpu-yield",
        cancel_pending: bool = False,
        ttl_s: Optional[float] = None,
    ) -> dict[str, Any]:
        eff_ttl = _resolve_drain_ttl_s(ttl_s)
        now = time.time()
        mono_now = time.monotonic()
        with self._lease_lock:
            self._expire_lease_locked(now, mono_now)
            self._gpu_draining = True
            if self._gpu_lease is None:
                self._gpu_drain_started_at = mono_now
                self._gpu_drain_ttl_s = eff_ttl
        drained = self._wait_slots_drained(timeout_s=timeout_s, cancel_pending=cancel_pending)
        st = self.gpu_lease_status()
        return {
            "ok": True,
            "drained": drained,
            "reason": reason,
            "recommended_action": os.environ.get(
                "AWZEAL_GPU_YIELD_ACTION", "systemctl --user stop awzeal-v2-5070.service"
            ),
            **st,
        }

    def acquire_gpu_lease(
        self,
        holder: str = "external",
        reason: str = "gpu-render",
        ttl_s: float = 600.0,
        timeout_s: float = 15.0,
        cancel_pending: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        now = time.time()
        mono_now = time.monotonic()
        clamped_ttl = max(10.0, min(float(ttl_s), 3600.0))
        with self._lease_lock:
            self._expire_lease_locked(now, mono_now)
            if self._gpu_lease is not None and self._gpu_lease.get("holder") != holder:
                return 409, {
                    "ok": False,
                    "error": "already_leased",
                    **self._gpu_lease_status_locked(now, mono_now),
                }
            self._gpu_draining = True
            self._gpu_drain_started_at = None
            self._gpu_lease = {
                "lease_id": uuid.uuid4().hex[:12],
                "holder": holder,
                "reason": reason,
                "acquired_at": round(now, 3),
                "expires_at": round(now + clamped_ttl, 3),
                "ttl_s": round(clamped_ttl, 1),
            }
        drained = self._wait_slots_drained(timeout_s=timeout_s, cancel_pending=cancel_pending)
        st = self.gpu_lease_status()
        return 200, {
            "ok": True,
            "drained": drained,
            "recommended_action": os.environ.get(
                "AWZEAL_GPU_YIELD_ACTION", "systemctl --user stop awzeal-v2-5070.service"
            ),
            **st,
        }

    def release_gpu_lease(
        self,
        holder: Optional[str] = None,
        force: bool = False,
    ) -> tuple[int, dict[str, Any]]:
        now = time.time()
        mono_now = time.monotonic()
        with self._lease_lock:
            self._expire_lease_locked(now, mono_now)
            if (
                self._gpu_lease is not None
                and holder
                and not force
                and self._gpu_lease.get("holder") != holder
            ):
                return 409, {
                    "ok": False,
                    "error": "holder_mismatch",
                    **self._gpu_lease_status_locked(now, mono_now),
                }
            prev = self._gpu_lease
            was_draining = self._gpu_draining
            self._gpu_lease = None
            self._gpu_draining = False
            self._gpu_drain_started_at = None
            st = self._gpu_lease_status_locked(now, mono_now)
        return 200, {
            "ok": True,
            "released": (prev is not None) or was_draining,
            "previous_lease": prev,
            **st,
        }

    def prefill_progress_snapshot(self) -> List[dict[str, Any]]:
        return [
            {
                "slot": r.slot,
                "req_id": r.req_id,
                **build_prefill_progress_payload(r, self.last_prefill_tps),
            }
            for r in list(self._prefilling)
        ]

    def scheduler_status(self) -> dict[str, Any]:
        pending = [e[2] for e in list(self._pending)]
        prefilling = list(self._prefilling)
        decoding = list(self._decoding)
        st = dict(self.stats)
        st["prefill_gpu_s"] = round(st["prefill_gpu_s"], 2)
        st["decode_gpu_s"] = round(st["decode_gpu_s"], 2)
        st["max_tick_gpu_s"] = round(st["max_tick_gpu_s"], 3)
        return {
            "policy": "interleaved-chunked-prefill/v1",
            "prefill_chunk": self.prefill_chunk,
            "prefill_chunk_busy": self.prefill_chunk_busy,
            "interactive_slots": self.interactive_slots,
            "bg_prefill_share": self.bg_prefill_share,
            "bg_prefill_share_interactive": self.bg_prefill_share_interactive,
            "prefill_aging_tps": self.prefill_aging_tps,
            "pending_interactive": sum(1 for r in pending if _is_interactive(r)),
            "pending_background": sum(1 for r in pending if not _is_interactive(r)),
            "prefilling": [
                {"slot": r.slot, "priority": r.priority, "pos": r.prefill_pos, "n_prompt": len(r.prompt_ids)}
                for r in prefilling
            ],
            "prefill_progress": self.prefill_progress_snapshot(),
            "decoding": len(decoding),
            "decoding_interactive": sum(1 for r in decoding if _is_interactive(r)),
            "last_prefill_tps": self.last_prefill_tps,
            "stats": st,
            "prefix_kv": self._pkv.engine_stats(),
            "engine_features": _engine_features(self.engine),
        }

    # ------------------------------------------------------------------ slot bookkeeping
    def _release_slot(self, req: _GenRequest) -> None:
        if req.slot < 0:
            return
        slot = req.slot
        self.engine.lib.q4_slot_reset(self.engine.handle, slot)
        info = self._slot_info[slot]
        info["is_processing"] = False
        info["pos"] = 0
        info["state"] = "idle"
        info["priority"] = None
        info["n_prompt"] = 0
        self._slot_owner[slot] = None
        self._free_slots.append(slot)
        req.slot = -1

    def _finish_req(self, req: _GenRequest, reason: Optional[str] = None) -> None:
        if reason:
            req.finish_reason = reason
        dec_s = max(1e-6, (time.perf_counter() - req.t_decode_start) if req.t_decode_start > 0 else 1e-6)
        dec_steps = max(1, req.decode_steps)
        tps = round(dec_steps / dec_s, 2)
        self._release_slot(req)
        self.requests_served += 1
        req.out_q.put(
            (
                "done",
                {
                    "prompt_tokens": len(req.prompt_ids),
                    "cached_tokens": max(0, min(len(req.prompt_ids), int(getattr(req, "pkv_cached_tokens", 0)))),
                    "completion_tokens": len(req.gen_ids),
                    "prefill_ms": round(req.prefill_s * 1000.0, 1),
                    "decode_ms": round(dec_s * 1000.0, 1),
                    "decode_tps": tps,
                    "finish_reason": req.finish_reason,
                    "text": req.emitted,
                    "vision_encode_ms": round(req.vision_encode_ms, 2),
                    "vision_tokens": req.vision_tokens,
                    "token_logprobs": list(req.token_logprobs) if req.want_logprobs else None,
                    "lora_applied": [{"id": aid, "scale": sc} for aid, sc in sorted(req.lora_scales.items())],
                },
            )
        )

    def _emit_token(self, req: _GenRequest, tok_id: int) -> bool:
        """Append generated token to req, stream delta; return True if request finished."""
        if tok_id < 0:
            err_msg = f"CUDA engine returned invalid token id {tok_id}"
            self._cuda_fatal_error = err_msg
            req.finish_reason = "error"
            req.out_q.put(("error", err_msg))
            return True
        if tok_id in self.engine.stop_ids:
            req.finish_reason = "stop"
            return True
        req.gen_ids.append(tok_id)
        full_text = self.engine.tok.decode(req.gen_ids)
        hit_stop = False
        for ss in req.stop_strs:
            idx = full_text.find(ss)
            if idx >= 0:
                full_text = full_text[:idx]
                hit_stop = True
                req.finish_reason = "stop"
                break
        delta = full_text[len(req.emitted):]
        if delta:
            req.emitted = full_text
            req.out_q.put(("delta", delta))
        if hit_stop or len(req.gen_ids) >= req.max_new_tokens:
            return True
        return False

    def _reclaim_slot_for_interactive(self) -> bool:
        """Give an interactive arrival a slot held by a background request that has not started prefill.

        The victim has no KV pages / recurrent state yet, so it is simply re-queued at its original
        (priority, seq) position: zero lost work, zero state corruption.
        """
        cands = [r for r in self._prefilling if not _is_interactive(r) and r.prefill_pos == 0]
        if not cands:
            return False
        victim = max(cands, key=lambda r: r.seq_no)
        self._prefilling.remove(victim)
        self._release_slot(victim)
        victim.reclaimed += 1
        heapq.heappush(self._pending, (victim.priority, victim.seq_no, victim))
        self.stats["slot_reclaims"] += 1
        return True

    def _admit_pending(self) -> None:
        with self._cv:
            while self._pending:
                prio, _, req = self._pending[0]
                if self._is_req_cancelled(req):
                    heapq.heappop(self._pending)
                    self.stats["cancelled_pending"] += 1
                    req.out_q.put(("done", {"prompt_tokens": len(req.prompt_ids), "completion_tokens": 0, "finish_reason": "cancelled", "text": ""}))
                    continue
                interactive = prio <= 0
                if not self._free_slots:
                    if interactive and self._reclaim_slot_for_interactive():
                        continue
                    break
                if not interactive:
                    bg_busy = sum(1 for o in self._slot_owner if o is not None and not _is_interactive(o))
                    if bg_busy >= self.engine.n_slots - self.interactive_slots:
                        break  # keep the reserved interactive slot(s) free
                # Check KV page headroom before admitting long prompts when pool is nearly full
                used_p, tot_p = self.engine.kv_stats()
                need_p = (len(req.prompt_ids) + 63) // 64 + 1
                if (self._decoding or self._prefilling) and (tot_p - used_p) < need_p:
                    break  # wait until an active slot frees pages
                heapq.heappop(self._pending)
                slot = self._free_slots.pop(0)
                req.slot = slot
                req.t_prefill_start = time.perf_counter()
                req.t_last_progress = req.t_prefill_start
                self.engine.lib.q4_slot_reset(self.engine.handle, slot)
                self.engine.apply_slot_lora(slot, req.lora_scales)
                self._slot_owner[slot] = req
                info = self._slot_info[slot]
                info["is_processing"] = True
                info["pos"] = 0
                info["state"] = "prefill"
                info["priority"] = req.priority
                info["n_prompt"] = len(req.prompt_ids)
                # Keyed Prefix-KV: base requests use lora_key=0, LoRA requests use a deterministic
                # 64-bit lora_key so each adapter gets isolated Prefix-KV hits without contaminating base state.
                p_hit = self._pkv.admit(req, self._prefilling)
                if p_hit:
                    info["pos"] = p_hit
                    if p_hit < len(req.prompt_ids):
                        req.out_q.put(("progress", build_prefill_progress_payload(req, self.last_prefill_tps)))
                self._prefilling.append(req)

    @staticmethod
    def _is_req_cancelled(r: _GenRequest) -> bool:
        if r.cancelled.is_set():
            return True
        cc = r.cancel_check
        if cc is not None:
            try:
                if cc():
                    r.cancelled.set()
                    return True
            except Exception:
                pass
        return False

    def _prune_cancelled(self) -> None:
        if self._prefilling:
            keep: List[_GenRequest] = []
            for r in self._prefilling:
                if self._is_req_cancelled(r):
                    self.stats["cancelled_prefill"] += 1
                    self._finish_req(r, "cancelled")
                else:
                    keep.append(r)
            self._prefilling = keep
        if self._decoding:
            alive: List[_GenRequest] = []
            for r in self._decoding:
                if self._is_req_cancelled(r):
                    self.stats["cancelled_decode"] += 1
                    self._finish_req(r, "cancelled")
                else:
                    alive.append(r)
            self._decoding = alive

    def _pick_prefill(self) -> Optional[_GenRequest]:
        if not self._prefilling:
            return None
        # prefix-KV followers wait for their leader's shared-prefix snapshot; leaders of interactive followers
        # are prefilled at interactive priority (never slower than prefilling the follower itself)
        cands = [r for r in self._prefilling if self._pkv.runnable(r, self._prefilling)]
        if not cands:
            return None
        boost = self._pkv.leader_of_waiting(self._prefilling)
        inter = [r for r in cands if _is_interactive(r) or r in boost]
        if inter:
            return min(inter, key=lambda r: r.seq_no)
        now = time.perf_counter()
        aging = self.prefill_aging_tps
        return min(
            cands,
            key=lambda r: ((len(r.prompt_ids) - r.prefill_pos) - aging * (now - r.t_submit), r.seq_no),
        )

    # ------------------------------------------------------------------ GPU work units
    def _run_prefill_chunk(self, req: _GenRequest, chunk: int, rng_counter: int) -> tuple[float, int]:
        """Run ONE bounded prefill chunk for req. Returns (gpu_seconds, rng_counter)."""
        eng = self.engine
        lib = eng.lib
        rem = len(req.prompt_ids) - req.prefill_pos
        take = self._pkv.clamp(req, min(chunk, rem))
        sub_ids = req.prompt_ids[req.prefill_pos:req.prefill_pos + take]
        ple_flat = eng.ple_rows_for_slice(req.hist, sub_ids)
        is_last = 1 if (req.prefill_pos + take == len(req.prompt_ids)) else 0
        tok_arr = (ctypes.c_int32 * take)(*sub_ids)
        ple_arr = (ctypes.c_int32 * len(ple_flat))(*ple_flat)
        eng.prepare_ple_carray(ple_arr, len(ple_flat))
        t0 = time.perf_counter()
        if req.has_vision and req.ext_row_ids is not None and req.pos_thw_flat is not None:
            p0 = req.prefill_pos
            sub_ext = req.ext_row_ids[p0 : p0 + take]
            sub_thw = req.pos_thw_flat[3 * p0 : 3 * (p0 + take)]
            ext_arr = (ctypes.c_int32 * take)(*sub_ext)
            thw_arr = (ctypes.c_int32 * (3 * take))(*sub_thw)
            vis_ptr = (
                ctypes.cast(req.vis_embd_buf, ctypes.POINTER(ctypes.c_float))
                if req.vis_embd_buf is not None
                else ctypes.POINTER(ctypes.c_float)()
            )
            greedy = int(
                lib.q4_prefill_mm_chunk(
                    eng.handle,
                    req.slot,
                    tok_arr,
                    vis_ptr,
                    ext_arr,
                    thw_arr,
                    p0,
                    take,
                    eng.ple_ptr,
                    ple_arr,
                    is_last,
                )
            )
        else:
            greedy = int(
                lib.q4_prefill_chunk(
                    eng.handle, req.slot, tok_arr, req.prefill_pos, take,
                    eng.ple_ptr, ple_arr, is_last,
                )
            )
        dt = time.perf_counter() - t0
        self.stats["prefill_chunks"] += 1
        self.stats["prefill_tokens"] += take
        self.stats["prefill_gpu_s"] += dt
        self.last_prefill_tps = round(take / max(dt, 1e-6), 1)
        if greedy < -50:
            self._prefilling.remove(req)
            req.out_q.put(("error", f"KV page pool exhausted (rc={greedy})"))
            self._finish_req(req, "error")
            return dt, rng_counter
        if is_last and greedy < 0:
            err_msg = f"CUDA prefill failed (rc={greedy}; GPU context faulted — inspect dmesg/Xid)"
            self._cuda_fatal_error = err_msg
            sys.stderr.write(f"[awzeal-qwen4-v2] ERROR: {err_msg}\n")
            self._prefilling.remove(req)
            req.out_q.put(("error", err_msg))
            self._finish_req(req, "error")
            return dt, rng_counter
        req.hist.extend(sub_ids)
        req.prefill_pos += take
        req.prefill_tokens_done += take
        req.prefill_gpu_s += dt
        self._pkv.after_chunk(req)
        self._slot_info[req.slot]["pos"] = req.prefill_pos
        if not is_last:
            now = time.perf_counter()
            if (now - req.t_last_progress) >= self.prefill_progress_interval_s:
                req.t_last_progress = now
                req.out_q.put(("progress", build_prefill_progress_payload(req, self.last_prefill_tps)))
        if is_last:
            if req.has_vision and hasattr(lib, "q4_set_slot_rope_delta"):
                lib.q4_set_slot_rope_delta(eng.handle, req.slot, int(req.rope_delta))
                req.vis_embd_buf = None
                req.ext_row_ids = None
                req.pos_thw_flat = None
            req.prefill_s = time.perf_counter() - req.t_prefill_start
            self._prefilling.remove(req)
            if req.needs_host_sampling() and hasattr(lib, "q4_get_logits"):
                lbuf = (ctypes.c_float * _VOCAB)()
                lib.q4_get_logits(eng.handle, lbuf)
                first_tok = _sample_from_logits(
                    lbuf,
                    0,
                    greedy,
                    req.temperature,
                    req.top_p,
                    top_k=req.top_k,
                    min_p=req.min_p,
                    presence_penalty=req.presence_penalty,
                    frequency_penalty=req.frequency_penalty,
                    repetition_penalty=req.repetition_penalty,
                    recent_ids=req.gen_ids,
                    rng=req.rng,
                    constraint=req.constraint,
                )
            elif req.temperature > 1e-5:
                rng_counter = (rng_counter + 0x9E3779B97F4A7C15) & _MASK64
                first_tok = int(lib.q4_sample_last_gpu(eng.handle, req.temperature, req.top_p, rng_counter))
            else:
                first_tok = greedy
            if first_tok < 0:
                err_msg = f"CUDA sampling returned invalid token id {first_tok} (GPU context faulted)"
                self._cuda_fatal_error = err_msg
                sys.stderr.write(f"[awzeal-qwen4-v2] ERROR: {err_msg}\n")
                req.out_q.put(("error", err_msg))
                self._finish_req(req, "error")
                return dt, rng_counter
            if req.in_think and self._think_end_id is not None:
                if first_tok == self._think_end_id:
                    req.in_think = False
                else:
                    req.think_tokens += 1
            if req.constraint is not None:
                req.constraint.advance(first_tok)
            if req.want_logprobs:
                lp_entry = eng.read_topk_logprobs(0, req.top_logprobs or 5, first_tok)
                if lp_entry is not None:
                    req.token_logprobs.append(lp_entry)
            req.t_decode_start = time.perf_counter()
            if self._emit_token(req, first_tok):
                self._finish_req(req)
            else:
                req.next_tok = first_tok
                req.hist.append(first_tok)
                self._slot_info[req.slot]["state"] = "decode"
                self._decoding.append(req)
        return dt, rng_counter

    # ------------------------------------------------------------------ main loop
    def _run_loop(self) -> None:
        eng = self.engine
        lib = eng.lib
        max_b = 16
        c_slots = (ctypes.c_int32 * max_b)()
        c_toks = (ctypes.c_int32 * max_b)()
        c_pos = (ctypes.c_int32 * max_b)()
        c_out = (ctypes.c_int32 * max_b)()
        c_temps = (ctypes.c_float * max_b)()
        c_top_ps = (ctypes.c_float * max_b)()
        c_seeds = (ctypes.c_uint64 * max_b)()
        c_ple_b = (ctypes.c_int32 * (max_b * eng.ple_n_heads))()
        rng_counter = int(time.time_ns()) & ((1 << 64) - 1)

        while not self._stop_ev.is_set():
            self._admit_pending()
            self._prune_cancelled()
            if not self._prefilling and not self._decoding:
                self._bg_credit = 0.0
                with self._cv:
                    if not self._pending:
                        self._cv.wait(timeout=0.05)
                continue

            tick_gpu_s = 0.0
            # 1. At most ONE bounded prefill chunk per tick.
            pf = self._pick_prefill()
            if pf is not None:
                if _is_interactive(pf) or not self._decoding:
                    dt, rng_counter = self._run_prefill_chunk(pf, self.prefill_chunk, rng_counter)
                    tick_gpu_s += dt
                    if not self._decoding:
                        self._bg_credit = 0.0
                elif self._bg_credit >= 0.0:
                    dt, rng_counter = self._run_prefill_chunk(pf, self.prefill_chunk_busy, rng_counter)
                    tick_gpu_s += dt
                    self._bg_credit -= dt

            # 2. Step ALL active decoding slots TOGETHER in ONE batched GPU launch (interactive first).
            if self._decoding:
                if len(self._decoding) > max_b:
                    self._decoding.sort(key=lambda r: (r.priority, r.seq_no))
                batch = self._decoding[:max_b]
                B = len(batch)
                for bi, r in enumerate(batch):
                    c_slots[bi] = r.slot
                    c_toks[bi] = r.next_tok
                    c_pos[bi] = len(r.hist) - 1
                    c_temps[bi] = r.temperature
                    c_top_ps[bi] = r.top_p
                    rng_counter = (rng_counter + 0x9E3779B97F4A7C15) & _MASK64
                    c_seeds[bi] = rng_counter
                    prows = eng.ple_rows_for_step(r.hist)
                    base_p = bi * eng.ple_n_heads
                    for j, rv in enumerate(prows):
                        c_ple_b[base_p + j] = rv

                eng.prepare_ple_carray(c_ple_b, B * eng.ple_n_heads)
                use_host_sample = any(r.needs_host_sampling() for r in batch) and hasattr(lib, "q4_batch_decode")
                t_step0 = time.perf_counter()
                if use_host_sample:
                    c_logits = (ctypes.c_float * (B * _VOCAB))()
                    rc = lib.q4_batch_decode(
                        eng.handle, B, c_slots, c_toks, c_pos,
                        eng.ple_ptr, c_ple_b, c_out, c_logits,
                    )
                    if rc == 0:
                        for bi, r in enumerate(batch):
                            c_out[bi] = _sample_from_logits(
                                c_logits,
                                bi,
                                int(c_out[bi]),
                                r.temperature,
                                r.top_p,
                                top_k=r.top_k,
                                min_p=r.min_p,
                                presence_penalty=r.presence_penalty,
                                frequency_penalty=r.frequency_penalty,
                                repetition_penalty=r.repetition_penalty,
                                recent_ids=r.gen_ids,
                                rng=r.rng,
                                constraint=r.constraint,
                            )
                else:
                    rc = lib.q4_batch_decode_sampled(
                        eng.handle, B, c_slots, c_toks, c_pos,
                        eng.ple_ptr, c_ple_b, c_temps, c_top_ps, c_seeds, c_out,
                    )
                step_s = max(1e-6, time.perf_counter() - t_step0)
                tick_gpu_s += step_s
                self.stats["decode_steps"] += 1
                self.stats["decode_gpu_s"] += step_s
                if rc != 0:
                    err_msg = f"Batch decode failed (rc={rc})"
                    self._cuda_fatal_error = err_msg
                    sys.stderr.write(f"[awzeal-qwen4-v2] ERROR: {err_msg}\n")
                    for r in list(batch):
                        self._decoding.remove(r)
                        r.out_q.put(("error", err_msg))
                        self._finish_req(r, "error")
                    continue

                if B == 1:
                    self.last_single_tps = round(1.0 / step_s, 2)
                self.last_batch_tps = round(B / step_s, 2)
                self.last_batch_size = B

                # Background prefill earns GPU-time credit while decode runs (deficit round-robin).
                if any(not _is_interactive(r) for r in self._prefilling):
                    share = (
                        self.bg_prefill_share_interactive
                        if any(_is_interactive(r) for r in self._decoding)
                        else self.bg_prefill_share
                    )
                    self._bg_credit = min(1.0, self._bg_credit + step_s * share / (1.0 - share))

                still_alive: List[_GenRequest] = []
                for bi, r in enumerate(batch):
                    r.decode_steps += 1
                    self._slot_info[r.slot]["pos"] = len(r.hist)
                    tok_id = int(c_out[bi])
                    if tok_id < 0:
                        err_msg = f"CUDA decode returned invalid token id {tok_id} (GPU context faulted)"
                        self._cuda_fatal_error = err_msg
                        sys.stderr.write(f"[awzeal-qwen4-v2] ERROR: {err_msg}\n")
                        r.out_q.put(("error", err_msg))
                        self._finish_req(r, "error")
                        continue
                    # Enforce reasoning_budget cleanly: once thinking reaches the token cap,
                    # inject </think> so the model immediately emits <tool_call> or final answer.
                    # Never slice mid-tool-call: grant up to +96 grace tokens to finish an open call.
                    if r.in_think and self._think_end_id is not None:
                        if tok_id == self._think_end_id:
                            r.in_think = False
                        else:
                            r.think_tokens += 1
                            if r.reasoning_budget > 0 and r.think_tokens >= r.reasoning_budget:
                                if _has_unclosed_tool_call(r.emitted) and r.think_tokens < (r.reasoning_budget + 96):
                                    pass
                                else:
                                    tok_id = self._think_end_id
                                    r.in_think = False
                    if r.constraint is not None:
                        r.constraint.advance(tok_id)
                    if self._emit_token(r, tok_id):
                        self._finish_req(r)
                    else:
                        r.next_tok = tok_id
                        r.hist.append(tok_id)
                        still_alive.append(r)
                self._decoding = still_alive + self._decoding[max_b:]
            if tick_gpu_s > self.stats["max_tick_gpu_s"]:
                self.stats["max_tick_gpu_s"] = tick_gpu_s


def _make_handler(sched: _ContinuousBatchScheduler):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[awzeal-qwen4-v2] {self.address_string()} - {fmt % args}\n")

        def _client_gone(self) -> bool:
            """True if the peer closed its socket (FIN/RST) -- probed without consuming any bytes."""
            sock = getattr(self, "connection", None)
            if sock is None:
                return False
            try:
                fd = sock.fileno()
                if fd < 0:
                    return True
                readable, _, exceptional = select.select([sock], [], [sock], 0)
                if exceptional:
                    return True
                if not readable:
                    return False
                flags = socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0)
                return sock.recv(1, flags) == b""
            except (BlockingIOError, InterruptedError, socket.timeout):
                return False
            except OSError:
                return True

        def _next_event(self, req: _GenRequest) -> Optional[tuple[str, Any]]:
            """Wait for the next scheduler event; cancel the request (and return None) if the client left."""
            while True:
                if self._client_gone():
                    req.cancelled.set()
                    return None
                try:
                    return req.out_q.get(timeout=0.25)
                except queue.Empty:
                    if self._client_gone():
                        req.cancelled.set()
                        return None

        def _send_json(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def _is_loopback_origin(self, origin: str) -> bool:
            o = origin.strip().lower().rstrip("/")
            if not o:
                return True
            allowed_extra = {
                x.strip().lower().rstrip("/")
                for x in os.environ.get("AWZEAL_ALLOW_CORS_ORIGINS", "").split(",")
                if x.strip()
            }
            if o in allowed_extra:
                return True
            return bool(re.match(r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$", o))

        def _check_auth(self, path: str, *, is_mutation: bool = False) -> bool:
            expected = getattr(sched, "api_key", "") or ""
            auth = str(self.headers.get("Authorization") or "").strip()
            has_valid_bearer = (
                bool(expected)
                and auth.lower().startswith("bearer ")
                and hmac.compare_digest(auth[7:].strip(), expected)
            )
            # Browser CSRF guard (active even when --api-key is unset): reject foreign Origin /
            # cross-site fetch headers and browser simple-request Content-Types on mutating endpoints.
            if not has_valid_bearer:
                origin = str(self.headers.get("Origin") or "").strip()
                if origin and not self._is_loopback_origin(origin):
                    self._send_json(
                        403,
                        {
                            "error": {
                                "code": "forbidden_origin",
                                "type": "permission_error",
                                "message": f"Cross-origin request from {origin!r} rejected.",
                            }
                        },
                    )
                    return False
                sec_fetch = str(self.headers.get("Sec-Fetch-Site") or "").strip().lower()
                if sec_fetch == "cross-site":
                    self._send_json(
                        403,
                        {
                            "error": {
                                "code": "forbidden_cross_site",
                                "type": "permission_error",
                                "message": "Cross-site browser request rejected.",
                            }
                        },
                    )
                    return False
                if is_mutation:
                    ctype = str(self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                    if ctype in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data"):
                        self._send_json(
                            415,
                            {
                                "error": {
                                    "code": "unsupported_media_type",
                                    "type": "invalid_request_error",
                                    "message": "Content-Type: application/json required.",
                                }
                            },
                        )
                        return False
            if not expected:
                return True
            if path in ("/health", "/healthz") and os.environ.get("AWZEAL_AUTH_HEALTH", "0") != "1":
                return True
            if has_valid_bearer:
                return True
            self._send_json(
                401,
                {
                    "error": {
                        "code": "unauthorized",
                        "type": "authentication_error",
                        "message": "Invalid or missing Authorization: Bearer API key.",
                    }
                },
            )
            return False

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if not self._check_auth(path):
                return
            eng = sched.engine
            if path in ("/health", "/healthz"):
                used_p, tot_p = eng.kv_stats()
                active_slots = sum(1 for s in sched.slots_snapshot() if s["is_processing"])
                akv = _qwen4_aitherkvcache_info(eng, used_p, tot_p)
                n_ctx_train = int(getattr(eng, "n_ctx_train", Q4_ENGINE_MAX_CTX) or Q4_ENGINE_MAX_CTX)
                cuda_err = getattr(sched, "_cuda_fatal_error", None)
                pkv_obj = getattr(sched, "_pkv", None)
                pf_snap_fn = getattr(sched, "prefill_progress_snapshot", None)
                self._send_json(
                    503 if cuda_err else 200,
                    {
                        "status": "degraded" if cuda_err else "ok",
                        "cuda_healthy": cuda_err is None,
                        "cuda_error": cuda_err,
                        "engine": "awzeal-qwen4-v2",
                        "model": sched.model_id,
                        "gguf": os.path.basename(eng.gguf_path),
                        "mmproj": (
                            os.path.basename(eng.mmproj_path)
                            if bool(getattr(eng, "mmproj_ready", False)) and getattr(eng, "mmproj_path", None)
                            else None
                        ),
                        "vision": bool(getattr(eng, "mmproj_ready", False)),
                        "mmproj_vram_mib": round(getattr(eng, "mmproj_vram_bytes", 0) / (1024 * 1024), 1),
                        "exp_type": eng.exp_type,
                        "gpu_exp_layers": eng.gpu_exp_layers,
                        "gpu_weights_gib": round(eng.gpu_bytes / 1024**3, 3),
                        "mtp_ready": bool(getattr(eng, "mtp_info", None)),
                        "mtp_weights_gib": getattr(eng, "mtp_info", {}).get("weight_gib", 0.0) if getattr(eng, "mtp_info", None) else 0.0,
                        "dflash2_ready": bool(getattr(eng, "dflash2_info", None)),
                        "dflash2_weights_gib": getattr(eng, "dflash2_info", {}).get("weight_gib", 0.0) if getattr(eng, "dflash2_info", None) else 0.0,
                        "dflash2_quant_mode": getattr(eng, "dflash2_info", {}).get("quant_mode", 0) if getattr(eng, "dflash2_info", None) else None,
                        "ple_ram_gib": round(len(eng._ple_buf or b"") / 1024**3, 3),
                        "ple_vram_bytes": 0,
                        "ple_mode": getattr(eng, "ple_mode", "ram"),
                        "ple_type": getattr(eng, "ple_type", 6),
                        "ple_dtype": PLE_TYPE_NAMES.get(getattr(eng, "ple_type", 6), "UNKNOWN"),
                        "ple_row_bytes": getattr(eng, "ple_row_bytes", 88),
                        "ple_file": os.path.basename(eng.ple_path) if getattr(eng, "ple_is_sidecar", False) else None,
                        "cuda_graph": eng.graph_captured,
                        "max_ctx": eng.max_ctx,
                        "n_ctx": eng.max_ctx,
                        "max_model_len": eng.max_ctx,
                        "context_length": eng.max_ctx,
                        "n_ctx_train": n_ctx_train,
                        "n_slots": eng.n_slots,
                        "active_slots": active_slots,
                        "kv_quant": eng.kv_quant_str,
                        "kv_k_format": KV_KV_FORMATS[eng.kv_quant_str][0],
                        "kv_v_format": KV_KV_FORMATS[eng.kv_quant_str][1],
                        "kv_bytes_per_page": eng.kv_bytes_per_page,
                        "kv_bytes_per_token": eng.kv_bytes_per_page // 64,
                        "kv_pool_gib": round(tot_p * eng.kv_bytes_per_page / 1024**3, 3),
                        "kv_gib_at_1m_ctx": round(16384 * eng.kv_bytes_per_page / 1024**3, 3),
                        "kv_pages_used": used_p,
                        "kv_pages_total": tot_p,
                        "kv_tokens_capacity": tot_p * 64,
                        "aitherkvcache": akv,
                        "qsa_sparse_indexer": True,
                        "hadamard_block": eng.meta.get("prism.hadamard.block_size"),
                        "quant_policy": eng.meta.get("awzeal.quant.policy"),
                        "last_single_tps": sched.last_single_tps,
                        "last_batch_tps": sched.last_batch_tps,
                        "last_batch_size": sched.last_batch_size,
                        "requests_served": sched.requests_served,
                        "uptime_s": round(time.time() - sched.started_at, 1),
                        "prefix_kv": pkv_obj.engine_stats() if pkv_obj is not None else {},
                        "prefill_progress": pf_snap_fn() if callable(pf_snap_fn) else [],
                        "scheduler": sched.scheduler_status(),
                    },
                )
                return
            if path == "/v1/gpu/lease":
                lease_fn = getattr(sched, "gpu_lease_status", None)
                if callable(lease_fn):
                    self._send_json(200, lease_fn())
                else:
                    self._send_json(200, {"leased": False, "draining": False, "lease": None})
                return
            if path in ("/v1/scheduler/status", "/scheduler"):
                self._send_json(200, {**sched.scheduler_status(), "slots": sched.slots_snapshot()})
                return
            if path in ("/v1/models", "/models"):
                ids = [sched.model_id, *sched.extra_aliases]
                used_p, tot_p = eng.kv_stats()
                akv = _qwen4_aitherkvcache_info(eng, used_p, tot_p)
                n_ctx_train = int(getattr(eng, "n_ctx_train", Q4_ENGINE_MAX_CTX) or Q4_ENGINE_MAX_CTX)
                vision_ready = bool(getattr(eng, "mmproj_ready", False))
                mmproj_name = (
                    os.path.basename(eng.mmproj_path)
                    if vision_ready and getattr(eng, "mmproj_path", None)
                    else None
                )
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": mid,
                                "object": "model",
                                "created": int(sched.started_at),
                                "owned_by": "aitherium-awzeal",
                                "max_model_len": eng.max_ctx,
                                "context_length": eng.max_ctx,
                                "input_modalities": ["text", "image"] if vision_ready else ["text"],
                                "capabilities": {
                                    "vision": vision_ready,
                                    "lora": bool(getattr(eng, "lora_supported", False)),
                                    "logprobs": bool(getattr(eng, "logprobs_supported", False)),
                                    "aitherkvcache": bool(akv["enabled"]),
                                },
                                "meta": {
                                    "n_ctx": eng.max_ctx,
                                    "max_ctx": eng.max_ctx,
                                    "context_length": eng.max_ctx,
                                    "n_ctx_train": n_ctx_train,
                                    "n_slots": eng.n_slots,
                                    "kv_quant": eng.kv_quant_str,
                                    "kv_k_format": akv["k_format"],
                                    "kv_v_format": akv["v_format"],
                                    "kv_bytes_per_page": akv["bytes_per_page"],
                                    "kv_bytes_per_token": akv["bytes_per_token"],
                                    "kv_tokens_capacity": akv["tokens_capacity"],
                                    "kv_pool_gib": akv["kv_pool_gib"],
                                    "aitherkvcache": akv,
                                    "gguf": os.path.basename(eng.gguf_path),
                                    "mmproj": mmproj_name,
                                },
                            }
                            for mid in ids
                        ],
                    },
                )
                return
            if path == "/slots":
                self._send_json(200, sched.slots_snapshot())
                return
            if path == "/lora-adapters":
                self._send_json(200, eng.list_lora_adapters())
                return
            if path == "/props":
                used_p, tot_p = eng.kv_stats()
                akv = _qwen4_aitherkvcache_info(eng, used_p, tot_p)
                n_ctx_train = int(getattr(eng, "n_ctx_train", Q4_ENGINE_MAX_CTX) or Q4_ENGINE_MAX_CTX)
                self._send_json(
                    200,
                    {
                        "model_alias": sched.model_id,
                        "total_slots": eng.n_slots,
                        "default_generation_settings": {"n_ctx": eng.max_ctx},
                        "n_ctx_train": n_ctx_train,
                        "kv_quant": eng.kv_quant_str,
                        "aitherkvcache": akv,
                        "lora_supported": eng.lora_supported,
                        "logprobs_supported": eng.logprobs_supported,
                        "prefix_kv_cache": (
                            "keyed_per_lora"
                            if (
                                getattr(sched._pkv, "_has_keyed_lookup", False)
                                and getattr(sched._pkv, "_has_keyed_insert", False)
                            )
                            else "bypassed_when_lora_active"
                        ),
                    },
                )
                return
            self._send_json(404, {"error": f"Unknown path: {path}"})

        def do_POST(self) -> None:
            eng = sched.engine
            path = self.path.split("?", 1)[0]
            if not self._check_auth(path, is_mutation=True):
                return
            eng = sched.engine
            if path in ("/v1/gpu/drain", "/v1/gpu/lease", "/v1/gpu/release"):
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    body = json.loads(raw_body.decode("utf-8")) if raw_body.strip() else {}
                except Exception as exc:
                    self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                    return
                if not isinstance(body, dict):
                    self._send_json(400, {"error": "JSON object required"})
                    return
                if path == "/v1/gpu/drain":
                    raw_ttl = body.get("ttl_s")
                    drain_ttl_s: Optional[float] = None
                    if raw_ttl is not None and raw_ttl != "":
                        try:
                            drain_ttl_s = float(raw_ttl)
                        except (TypeError, ValueError):
                            self._send_json(400, {"error": f"Invalid ttl_s: {raw_ttl!r}"})
                            return
                    res = sched.drain_gpu(
                        timeout_s=float(body.get("timeout_s", 15.0)),
                        reason=str(body.get("reason", "gpu-yield")),
                        cancel_pending=bool(body.get("cancel_pending", False)),
                        ttl_s=drain_ttl_s,
                    )
                    self._send_json(200, res)
                    return
                if path == "/v1/gpu/lease":
                    code, res = sched.acquire_gpu_lease(
                        holder=str(body.get("holder", "external")),
                        reason=str(body.get("reason", "gpu-render")),
                        ttl_s=float(body.get("ttl_s", 600.0)),
                        timeout_s=float(body.get("timeout_s", 15.0)),
                        cancel_pending=bool(body.get("cancel_pending", False)),
                    )
                    self._send_json(code, res)
                    return
                code, res = sched.release_gpu_lease(
                    holder=(str(body["holder"]) if body.get("holder") else None),
                    force=bool(body.get("force", False)),
                )
                self._send_json(code, res)
                return
            if path == "/lora-adapters":
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length > 0 else b"[]"
                try:
                    items = json.loads(raw_body.decode("utf-8"))
                    if not isinstance(items, list):
                        raise ValueError("Expected JSON list of {id, scale} objects")
                    updated = eng.set_default_lora_scales(items)
                except Exception as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, updated)
                return
            if path not in ("/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions"):
                self._send_json(404, {"error": f"Unknown path: {path}"})
                return

            yield_fn = getattr(sched, "is_gpu_yielding", None)
            yield_info = yield_fn() if callable(yield_fn) else None
            if yield_info is not None:
                raw = json.dumps(
                    {
                        "error": {
                            "code": "gpu_leased",
                            "type": "service_unavailable",
                            "message": f"{sched.model_id} is currently draining or leased for GPU yield; retry shortly.",
                            "gpu_lease": yield_info,
                        }
                    }
                ).encode("utf-8")
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Retry-After", "5")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                return

            cuda_err = getattr(sched, "_cuda_fatal_error", None)
            if cuda_err:
                self._send_json(
                    503,
                    {
                        "error": {
                            "code": "cuda_engine_error",
                            "type": "server_error",
                            "message": str(cuda_err),
                        }
                    },
                )
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            lora_header = self.headers.get("X-Awzeal-Lora-Ids")
            body_lora_ids = body.get("lora_ids")
            body_lora_scales = body.get("lora_scales")
            try:
                if lora_header is not None or body_lora_ids is not None or body_lora_scales is not None:
                    lora_scales = eng.resolve_request_lora(
                        body.get("lora"),
                        lora_header=lora_header,
                        lora_ids=body_lora_ids,
                        lora_scales=body_lora_scales,
                    )
                else:
                    lora_scales = eng.resolve_request_lora(body.get("lora"))
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return

            want_logprobs = bool(body.get("logprobs")) or bool(body.get("top_logprobs"))
            top_logprobs = int(body.get("top_logprobs") or (body.get("logprobs") if isinstance(body.get("logprobs"), int) and not isinstance(body.get("logprobs"), bool) else 5))

            is_raw_completion = path in ("/v1/completions", "/completions")
            messages = body.get("messages") or []
            raw_prompt = body.get("prompt")
            if is_raw_completion:
                if not isinstance(raw_prompt, str) or not raw_prompt:
                    self._send_json(400, {"error": "prompt string is required"})
                    return
            elif not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": "messages list is required"})
                return

            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
            temperature = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 1.0))
            top_k = int(body.get("top_k") or 0)
            min_p = float(body.get("min_p") or 0.0)
            presence_penalty = float(body.get("presence_penalty") or 0.0)
            frequency_penalty = float(body.get("frequency_penalty") or 0.0)
            repetition_penalty = float(
                body.get("repetition_penalty")
                if body.get("repetition_penalty") is not None
                else (body.get("repeat_penalty") if body.get("repeat_penalty") is not None else 1.0)
            )
            raw_seed = body.get("seed")
            req_seed = int(raw_seed) if (raw_seed is not None and not isinstance(raw_seed, bool)) else None
            stream = bool(body.get("stream", False))
            stop_raw = body.get("stop")
            stop = [stop_raw] if isinstance(stop_raw, str) else (list(stop_raw) if isinstance(stop_raw, list) else None)
            ctk = body.get("chat_template_kwargs") or {}
            tools = body.get("tools") if isinstance(body.get("tools"), list) else None
            tool_choice = body.get("tool_choice")
            if tool_choice is not None:
                valid_tc = (
                    (isinstance(tool_choice, str) and tool_choice.strip().lower() in ("auto", "none", "required"))
                    or (
                        isinstance(tool_choice, dict)
                        and tool_choice.get("type") == "function"
                        and isinstance(tool_choice.get("function"), dict)
                        and bool(str(tool_choice["function"].get("name") or "").strip())
                    )
                )
                if not valid_tc:
                    self._send_json(
                        400,
                        {
                            "error": {
                                "code": "invalid_tool_choice",
                                "type": "invalid_request_error",
                                "message": f"Unsupported tool_choice: {tool_choice!r}. Expected 'auto', 'none', 'required', or {{\"type\": \"function\", \"function\": {{\"name\": \"...\"}}}}.",
                            }
                        },
                    )
                    return
                if isinstance(tool_choice, str) and tool_choice.strip().lower() == "none":
                    tools = None
            response_format = body.get("response_format")
            if response_format is not None:
                try:
                    parse_response_format(response_format)
                except ValueError as exc:
                    self._send_json(
                        400,
                        {
                            "error": {
                                "code": "invalid_response_format",
                                "type": "invalid_request_error",
                                "message": str(exc),
                            }
                        },
                    )
                    return
            raw_rb = body.get("reasoning_budget", ctk.get("reasoning_budget"))
            explicit_think = "enable_thinking" in ctk
            if explicit_think:
                enable_thinking = bool(ctk.get("enable_thinking"))
            elif raw_rb is not None:
                enable_thinking = int(raw_rb) > 0
            else:
                # AitherZeal-35B-v2 routes tool decisions inside <think>: enabling brief
                # thinking by default when tools are supplied lifts Wesyn tool accuracy from
                # ~50% to ~100% while reasoning_budget=160 keeps responses at ~1-2s.
                enable_thinking = bool(tools)
            if raw_rb is not None:
                reasoning_budget = max(0, int(raw_rb))
            elif enable_thinking and tools and not explicit_think:
                reasoning_budget = int(os.environ.get("AWZEAL_TOOL_REASONING_BUDGET", "160"))
            else:
                reasoning_budget = 0
            brief_thinking = bool(enable_thinking and 0 < reasoning_budget <= 256)

            req_constraint: Optional[TokenConstraint] = None
            if not is_raw_completion:
                # Cap thinking budget when a binding constraint is active so small max_tokens
                # still leaves room for the required tool call or structured JSON payload.
                eff_constraint_rb = reasoning_budget
                if enable_thinking and eff_constraint_rb > 0 and max_tokens > 32:
                    eff_constraint_rb = min(eff_constraint_rb, max(16, max_tokens // 2))
                try:
                    req_constraint = build_request_constraint(
                        tokenizer=getattr(sched.engine, "tok", None),
                        stop_ids=getattr(sched.engine, "stop_ids", None),
                        vocab_size=_VOCAB,
                        tools=tools,
                        tool_choice=tool_choice,
                        response_format=response_format,
                        enable_thinking=enable_thinking,
                        reasoning_budget=eff_constraint_rb,
                    )
                except ValueError as exc:
                    err_code = "invalid_tool_choice" if tool_choice is not None else "invalid_response_format"
                    self._send_json(
                        400,
                        {
                            "error": {
                                "code": err_code,
                                "type": "invalid_request_error",
                                "message": str(exc),
                            }
                        },
                    )
                    return

            # Interactive priority detection (matches AitherOS MicroScheduler headers)
            hp = (self.headers.get("X-Priority") or "").lower()
            hcp = (self.headers.get("X-Caller-Priority") or "").strip()
            raw_bp = body.get("priority")
            bp = "" if raw_bp is None else str(raw_bp).strip().lower()  # int 0 (vLLM-style) counts too
            prio = 0 if (
                hp in ("critical", "interactive", "high", "user")
                or hcp == "0"
                or bp in ("critical", "interactive", "high", "user", "0")
            ) else 2

            has_vision = any(message_contains_vision_input(m) for m in messages)
            mmproj_loaded = bool(getattr(sched.engine, "mmproj_ready", False))
            if has_vision and not mmproj_loaded:
                self._send_json(
                    400,
                    {
                        "error": {
                            "code": "vision_unavailable",
                            "type": "invalid_request_error",
                            "message": (
                                f"Model '{sched.model_id}' on engine 'awzeal-qwen4-v2' has no `mmproj` vision projector loaded; "
                                "refusing to silently strip `image_url` input."
                            ),
                        }
                    },
                )
                return

            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            if has_vision:
                try:
                    mm_prefill = sched.engine.prepare_multimodal_messages(
                        messages,
                        enable_thinking=enable_thinking,
                        tools=tools,
                    )
                except VisionUnavailableError as exc:
                    self._send_json(
                        400,
                        {
                            "error": {
                                "code": "vision_unavailable",
                                "type": "invalid_request_error",
                                "message": str(exc),
                            }
                        },
                    )
                    return
                except ValueError as exc:
                    self._send_json(
                        400,
                        {
                            "error": {
                                "code": "invalid_image_input",
                                "type": "invalid_request_error",
                                "message": str(exc),
                            }
                        },
                    )
                    return
                except Exception as exc:
                    self._send_json(
                        500,
                        {
                            "error": {
                                "code": "vision_encode_failed",
                                "type": "server_error",
                                "message": str(exc),
                            }
                        },
                    )
                    return
                req = sched.submit_multimodal(
                    mm_prefill, max_tokens, temperature, top_p, stop,
                    priority=prio, cancel_check=self._client_gone,
                    constraint=req_constraint,
                )
            else:
                if is_raw_completion:
                    prompt_text = str(raw_prompt)
                else:
                    try:
                        try:
                            prompt_text = format_qwen4_messages(
                                messages,
                                enable_thinking=enable_thinking,
                                tools=tools,
                                brief_thinking=brief_thinking,
                                tool_choice=tool_choice,
                                allow_vision=False,
                            )
                        except TypeError:
                            try:
                                prompt_text = format_qwen4_messages(
                                    messages,
                                    enable_thinking=enable_thinking,
                                    tools=tools,
                                    brief_thinking=brief_thinking,
                                    tool_choice=tool_choice,
                                )
                            except TypeError:
                                try:
                                    prompt_text = format_qwen4_messages(
                                        messages,
                                        enable_thinking=enable_thinking,
                                        tools=tools,
                                        brief_thinking=brief_thinking,
                                    )
                                except TypeError:
                                    prompt_text = format_qwen4_messages(
                                        messages,
                                        enable_thinking=enable_thinking,
                                        tools=tools,
                                    )
                    except VisionUnavailableError as exc:
                        self._send_json(
                            400,
                            {
                                "error": {
                                    "code": "vision_unavailable",
                                    "type": "invalid_request_error",
                                    "message": str(exc),
                                }
                            },
                        )
                        return
                req = sched.submit(
                    prompt_text, max_tokens, temperature, top_p, stop,
                    priority=prio, lora_scales=lora_scales,
                    want_logprobs=want_logprobs, top_logprobs=top_logprobs,
                    cancel_check=self._client_gone,
                    reasoning_budget=reasoning_budget,
                    in_think=bool(enable_thinking and not is_raw_completion),
                    top_k=top_k,
                    min_p=min_p,
                    presence_penalty=presence_penalty,
                    frequency_penalty=frequency_penalty,
                    repetition_penalty=repetition_penalty,
                    seed=req_seed,
                    is_chat=(not is_raw_completion),
                    constraint=req_constraint,
                )

            if not stream:
                stats: dict[str, Any] = {}
                err_msg: Optional[str] = None
                while True:
                    ev = self._next_event(req)
                    if ev is None:
                        return  # client disconnected -> request cancelled, slot freed between chunks
                    kind, payload = ev
                    if kind == "error":
                        err_msg = str(payload)
                    elif kind == "done":
                        stats = payload
                        break
                if err_msg:
                    self._send_json(503, {"error": err_msg})
                    return
                raw_text = stats.get("text", "")
                allowed_tool_names = _extract_offered_tool_names(tools)
                cleaned, reasoning, parsed_calls, dropped_calls = _extract_reasoning_and_tool_calls_detailed(
                    raw_text, bool(tools), allowed_tool_names=allowed_tool_names
                )
                msg_obj: dict[str, Any] = {"role": "assistant", "content": cleaned}
                if reasoning:
                    msg_obj["reasoning_content"] = reasoning
                finish_reason = stats.get("finish_reason", "stop")
                if parsed_calls:
                    msg_obj["tool_calls"] = parsed_calls
                    finish_reason = "tool_calls"
                elif dropped_calls > 0:
                    finish_reason = "tool_call_parse_error"
                    print(
                        f"[awzeal-qwen4-v2] WARNING: dropped {dropped_calls} unparseable tool call(s) on {cid}",
                        file=sys.stderr,
                        flush=True,
                    )
                choice_obj: dict[str, Any] = (
                    {"index": 0, "text": raw_text, "finish_reason": finish_reason}
                    if is_raw_completion
                    else {"index": 0, "message": msg_obj, "finish_reason": finish_reason}
                )
                if stats.get("token_logprobs") is not None:
                    choice_obj["logprobs"] = {"content": stats["token_logprobs"]}
                resp_body: dict[str, Any] = {
                    "id": cid,
                    "object": "text_completion" if is_raw_completion else "chat.completion",
                    "created": created,
                    "model": sched.model_id,
                    "choices": [choice_obj],
                    "lora_applied": stats.get("lora_applied") or [],
                    "usage": {
                        "prompt_tokens": stats.get("prompt_tokens", 0),
                        "completion_tokens": stats.get("completion_tokens", 0),
                        "total_tokens": stats.get("prompt_tokens", 0) + stats.get("completion_tokens", 0),
                        "prompt_tokens_details": {
                            "cached_tokens": int(stats.get("cached_tokens", 0)),
                        },
                    },
                    "timings": {
                        "cache_n": int(stats.get("cached_tokens", 0)),
                        "prompt_ms": stats.get("prefill_ms", 0.0),
                        "predicted_ms": stats.get("decode_ms", 0.0),
                        "predicted_per_second": stats.get("decode_tps", 0.0),
                        **(
                            {
                                "vision_encode_ms": stats.get("vision_encode_ms", 0.0),
                                "vision_tokens": stats.get("vision_tokens", 0),
                            }
                            if stats.get("vision_tokens", 0) > 0
                            else {}
                        ),
                    },
                }
                if dropped_calls > 0:
                    resp_body["tool_call_parse_errors"] = dropped_calls
                self._send_json(200, resp_body)
                return

            # Streaming SSE (concurrent across all N slots!)
            # Defer HTTP 200 SSE headers until the first non-error event so pre-first-token
            # engine/CUDA faults fail closed with HTTP 503 instead of empty HTTP 200.
            sse_started = False

            def _ensure_sse_headers() -> None:
                nonlocal sse_started
                if not sse_started:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    sse_started = True

            stats = {}
            err_msg: Optional[str] = None
            full_streamed: List[str] = []
            client_gone = False
            allowed_tool_names = _extract_offered_tool_names(tools)
            stream_filter = (
                None
                if is_raw_completion
                else _Qwen4StreamFilter(
                    in_think=bool(enable_thinking),
                    parse_tools=bool(tools),
                    allowed_tool_names=allowed_tool_names,
                )
            )
            while True:
                ev = self._next_event(req)
                if ev is None:
                    client_gone = True
                    break
                kind, payload = ev
                if kind == "error":
                    err_msg = str(payload)
                elif kind == "progress":
                    p_chunk = build_sse_progress_chunk(cid, created, sched.model_id, payload)
                    try:
                        _ensure_sse_headers()
                        self.wfile.write(f"data: {json.dumps(p_chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        req.cancelled.set()
                        client_gone = True
                        break
                elif kind == "delta":
                    full_streamed.append(payload)
                    delta_objs = (
                        [{"content": payload}]
                        if stream_filter is None
                        else stream_filter.feed(payload)
                    )
                    for d_obj in delta_objs:
                        chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": sched.model_id,
                            "choices": [{"index": 0, "delta": d_obj, "finish_reason": None}],
                        }
                        try:
                            _ensure_sse_headers()
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            req.cancelled.set()
                            client_gone = True
                            break
                    if client_gone:
                        break
                elif kind == "done":
                    stats = payload
                    break

            if client_gone:
                return

            if err_msg:
                err_payload = {
                    "error": {
                        "code": "cuda_engine_error",
                        "type": "server_error",
                        "message": err_msg,
                    }
                }
                if not sse_started:
                    self._send_json(503, err_payload)
                else:
                    try:
                        self.wfile.write(f"data: {json.dumps(err_payload)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                return

            _ensure_sse_headers()
            if stream_filter is not None:
                for d_obj in stream_filter.flush():
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": sched.model_id,
                        "choices": [{"index": 0, "delta": d_obj, "finish_reason": None}],
                    }
                    try:
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return

            finish_reason = stats.get("finish_reason", "stop")
            dropped_calls = 0
            if tools:
                raw_text = "".join(full_streamed) or stats.get("text", "")
                _c, _r, parsed_calls, dropped_calls = _extract_reasoning_and_tool_calls_detailed(
                    raw_text, True, allowed_tool_names=allowed_tool_names
                )
                if stream_filter is not None and stream_filter.dropped_tool_calls > dropped_calls:
                    dropped_calls = stream_filter.dropped_tool_calls
                if parsed_calls:
                    finish_reason = "tool_calls"
                    for idx, tc in enumerate(parsed_calls):
                        tc_delta = dict(tc, index=idx)
                        t_chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": sched.model_id,
                            "choices": [{"index": 0, "delta": {"tool_calls": [tc_delta]}, "finish_reason": None}],
                        }
                        try:
                            self.wfile.write(f"data: {json.dumps(t_chunk)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            return
                elif dropped_calls > 0:
                    finish_reason = "tool_call_parse_error"
                    print(
                        f"[awzeal-qwen4-v2] WARNING: dropped {dropped_calls} unparseable tool call(s) on {cid}",
                        file=sys.stderr,
                        flush=True,
                    )

            final_chunk: dict[str, Any] = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": sched.model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": stats.get("prompt_tokens", 0),
                    "completion_tokens": stats.get("completion_tokens", 0),
                    "total_tokens": stats.get("prompt_tokens", 0) + stats.get("completion_tokens", 0),
                    "prompt_tokens_details": {
                        "cached_tokens": int(stats.get("cached_tokens", 0)),
                    },
                },
                "timings": {
                    "cache_n": int(stats.get("cached_tokens", 0)),
                    "prompt_ms": stats.get("prefill_ms", 0.0),
                    "predicted_ms": stats.get("decode_ms", 0.0),
                    "predicted_per_second": stats.get("decode_tps", 0.0),
                    **(
                        {
                            "vision_encode_ms": stats.get("vision_encode_ms", 0.0),
                            "vision_tokens": stats.get("vision_tokens", 0),
                        }
                        if stats.get("vision_tokens", 0) > 0
                        else {}
                    ),
                },
            }
            if dropped_calls > 0:
                final_chunk["tool_call_parse_errors"] = dropped_calls
            try:
                self.wfile.write(f"data: {json.dumps(final_chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

    return Handler


def _select_scheduler_cls(engine: Any) -> type:
    """Unified engine (libawzeal_qwen4_v2_unified.so / _spec.so): speculative scheduler when the library exports
    q4_spec_* and AWZEAL_SPEC != 0 (verify width AWZEAL_SPEC_K, default 4). Plain libraries keep the base scheduler.
    Prefix-KV hooks live in the base scheduler's admit / pick / prefill methods, so SpecScheduler inherits them."""
    cls = _ContinuousBatchScheduler
    if (os.environ.get("AWZEAL_SPEC", "1") != "0" and hasattr(engine.lib, "q4_spec_step")
            and not hasattr(cls, "_spec_try_step")):
        sys.modules.setdefault("awzeal_qwen4_v2_serve", sys.modules[__name__])  # one module identity for subclassing
        from awzeal_qwen4_v2_spec_serve import SpecScheduler
        cls = SpecScheduler
    return cls


def main() -> int:
    ap = argparse.ArgumentParser(description="awzeal-qwen4-v2 high-concurrency 1M-QSA OpenAI server")
    ap.add_argument("--gguf", default="/models/Qwen4-35B-A3B-PTQ1_0-MoTE.gguf")
    ap.add_argument("--mmproj", default=os.environ.get("AWZEAL_MMPROJ", ""),
                    help="optional GGUF vision projector (mmproj-Qwen4-35B-A3B-{Q8_0,F16}.gguf; env AWZEAL_MMPROJ)")
    ap.add_argument("--lib", default="/opt/awzeal/out-bonsai/libawzeal_qwen4_v2.so")
    ap.add_argument("--model-id", default="aitherzeal-35b")
    ap.add_argument("--extra-aliases", default="")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8126)
    ap.add_argument(
        "--max-ctx",
        default=os.environ.get("AWZEAL_MAX_CTX", "auto"),
        help="Max context in tokens (up to 1048576), or 'auto' (default) to auto-size up to 1M from live free VRAM",
    )
    ap.add_argument("--n-slots", type=int, default=4)
    ap.add_argument("--max-pages", type=int, default=0, help="0 = auto-size from live free VRAM")
    _kv_bits_env = {
        "16": "fp16",
        "fp16": "fp16",
        "2": "tq2",
        "tq2": "tq2",
        "3": "tq3",
        "tq3": "tq3",
        "k16v3": "k16v3",
    }.get(os.environ.get("AWZEAL_KV_BITS", "").strip().lower(), "fp16")
    ap.add_argument(
        "--kv-quant",
        "--kv-cache",
        dest="kv_quant",
        default=_kv_bits_env,
        choices=["fp16", "tq2", "tq3", "k16v3"],
        help="KV cache format (default: fp16 exact for full answer/tool-call accuracy; env AWZEAL_KV_BITS=16|2|3|k16v3). "
             "Opt-in compressed low-VRAM modes: tq2 = 1.58-bit (~6.4x smaller KV, trades tool-call/answer accuracy for VRAM); "
             "tq3 = 3-bit register-fused K+V; k16v3 = exact FP16 K + 3-bit V (820 KiB/page = 12.81 GiB @ 1M)",
    )
    ap.add_argument("--vram-headroom-gib", type=float, default=0.45)
    ap.add_argument("--no-ple-ram", action="store_true")
    ap.add_argument("--ple-file", "--ple", dest="ple_file", default=os.environ.get("AWZEAL_PLE_FILE", ""),
                    help="Optional external PLE sidecar GGUF (env AWZEAL_PLE_FILE; required for body-only GGUFs)")
    _default_ple_mode = os.environ.get("AWZEAL_PLE_MODE", "auto")
    ap.add_argument("--ple-mode", default=_default_ple_mode,
                    choices=["", "auto", "ram", "ssd-lru", "mmap"],
                    help="PLE residency mode: ram, ssd-lru, mmap, or auto (default: ram on Windows, auto/ram on POSIX; env AWZEAL_PLE_MODE)")
    ap.add_argument("--ple-cache-mb", type=int, default=int(os.environ.get("AWZEAL_PLE_CACHE_MB", "384")),
                    help="SSD-LRU PLE cache budget in MiB when --ple-mode=ssd-lru (env AWZEAL_PLE_CACHE_MB)")
    ap.add_argument("--kv-3fs-dir", dest="kv_3fs_dir", default=os.environ.get("AWZEAL_3FS_KV_DIR", ""),
                    help="Optional L2 3FS-compatible Chunk KV tier directory (env AWZEAL_3FS_KV_DIR)")
    ap.add_argument("--kv-3fs-max-mb", dest="kv_3fs_max_mb", type=int, default=int(os.environ.get("AWZEAL_3FS_KV_MAX_MB", "4096")),
                    help="L2 3FS-KV slab capacity in MiB (env AWZEAL_3FS_KV_MAX_MB)")
    ap.add_argument("--mtp-gguf", default=os.environ.get("AWZEAL_MTP_GGUF", ""),
                    help="Optional .mtp.gguf 1-layer PTQ1_0 Eagle/MTP draft head (~0.25 GiB) for drafter=mtp")
    ap.add_argument("--dflash2-path", default=os.environ.get("AWZEAL_DFLASH2_PATH", ""),
                    help="Optional RadixArk DFlash2 model.safetensors (~0.74 GiB BF16 / 0.51 GiB Q8_0) for drafter=dflash2_copy")
    ap.add_argument("--dflash2-quant", type=int, default=int(os.environ.get("AWZEAL_DFLASH2_QUANT", "0")),
                    help="DFlash2 weight precision: 0=BF16 (fastest, exact), 1=on-load Q8_0 (-230 MiB VRAM)")
    ap.add_argument("--prefill-chunk", type=int, default=int(os.environ.get("AWZEAL_PREFILL_CHUNK", "128")),
                    help="max prompt tokens per prefill call when no stream is decoding (one chunk per scheduler tick)")
    ap.add_argument("--prefill-chunk-busy", type=int, default=int(os.environ.get("AWZEAL_PREFILL_CHUNK_BUSY", "32")),
                    help="max background prompt tokens per prefill call while streams are decoding")
    ap.add_argument("--interactive-slots", type=int, default=int(os.environ.get("AWZEAL_INTERACTIVE_SLOTS", "1")),
                    help="slots never given to background requests (reserved for X-Priority: interactive)")
    ap.add_argument("--bg-prefill-share", type=float, default=float(os.environ.get("AWZEAL_BG_PREFILL_SHARE", "0.5")),
                    help="GPU-time share of background prefill while background streams decode")
    ap.add_argument("--bg-prefill-share-interactive", type=float,
                    default=float(os.environ.get("AWZEAL_BG_PREFILL_SHARE_INTERACTIVE", "0.2")),
                    help="GPU-time share of background prefill while an interactive stream decodes")
    ap.add_argument("--prefill-aging-tps", type=float, default=float(os.environ.get("AWZEAL_PREFILL_AGING_TPS", "64")),
                    help="shortest-remaining-first aging: tokens of priority credit per second waited")
    ap.add_argument("--pkv-dir", default=os.environ.get("AWZEAL_PKV_DIR", ""),
                    help="Optional NVMe directory for persistent Prefix-KV cache across restarts (env AWZEAL_PKV_DIR)")
    ap.add_argument("--pkv-max-disk-gib", type=float, default=float(os.environ.get("AWZEAL_PKV_MAX_DISK_GIB", "8.0")),
                    help="Max NVMe disk budget in GiB for Prefix-KV cache with LRU eviction (env AWZEAL_PKV_MAX_DISK_GIB)")
    ap.add_argument("--lora", action="append", default=[],
                    help="Optional LoRA adapter GGUF path (repeatable; always initialized at scale=0.0)")
    ap.add_argument("--lora-init-without-apply", action="store_true",
                    help="Compatibility flag with llama.cpp (awzeal always defaults LoRA scale to 0.0)")
    ap.add_argument("--api-key", default=os.environ.get("AWZEAL_API_KEY", ""),
                    help="Optional Bearer API key required on /v1/* and control endpoints (env AWZEAL_API_KEY)")
    ap.add_argument("--deterministic", "--no-prefill-tc", dest="deterministic", action="store_true",
                    default=(os.environ.get("AWZEAL_DETERMINISTIC", "0").strip() not in ("", "0")),
                    help="Disable FP16/BF16 TensorCore prefill (sets AWZEAL_DETERMINISTIC=1, AWZEAL_PREFILL_TC=0) "
                         "for bit-exact FP32 temp=0 parity across prefill chunk boundaries and releases")
    args = ap.parse_args()
    if args.deterministic:
        os.environ["AWZEAL_DETERMINISTIC"] = "1"
        os.environ["AWZEAL_PREFILL_TC"] = "0"
    if args.kv_3fs_dir:
        os.environ["AWZEAL_3FS_KV_DIR"] = args.kv_3fs_dir
        os.environ["AWZEAL_3FS_KV_MAX_MB"] = str(args.kv_3fs_max_mb)

    engine = AwzealQwen4V2Engine(
        args.gguf,
        lib_path=args.lib,
        max_ctx=args.max_ctx,
        n_slots=args.n_slots,
        max_pages=args.max_pages,
        kv_quant=args.kv_quant,
        vram_headroom_gib=args.vram_headroom_gib,
        ple_in_ram=(not args.no_ple_ram),
        ple_file=args.ple_file,
        ple_mode=args.ple_mode,
        ple_cache_mb=args.ple_cache_mb,
        mtp_gguf=args.mtp_gguf,
        mmproj_path=args.mmproj,
        dflash2_path=args.dflash2_path,
        dflash2_quant=args.dflash2_quant,
    )
    for lora_path in (args.lora or []):
        engine.load_lora_adapter(lora_path)
    extra_aliases = [s.strip() for s in args.extra_aliases.split(",") if s.strip()]
    sched_cls = _select_scheduler_cls(engine)
    print(f"[awzeal-qwen4-v2] engine features: {json.dumps(_engine_features(engine))} "
          f"(AWZEAL_MOE_COALESCED={os.environ.get('AWZEAL_MOE_COALESCED', '1')}, "
          f"AWZEAL_PREFIX_KV={os.environ.get('AWZEAL_PREFIX_KV', '1')}, AWZEAL_SPEC={os.environ.get('AWZEAL_SPEC', '1')}, "
          f"AWZEAL_SPEC_K={os.environ.get('AWZEAL_SPEC_K', '7')}, scheduler={sched_cls.__name__})", flush=True)
    sched = sched_cls(
        engine, args.model_id, extra_aliases,
        prefill_chunk=args.prefill_chunk,
        prefill_chunk_busy=args.prefill_chunk_busy,
        interactive_slots=args.interactive_slots,
        bg_prefill_share=args.bg_prefill_share,
        bg_prefill_share_interactive=args.bg_prefill_share_interactive,
        prefill_aging_tps=args.prefill_aging_tps,
        pkv_dir=args.pkv_dir,
        pkv_max_disk_gib=args.pkv_max_disk_gib,
        api_key=args.api_key,
    )
    srv = ThreadingHTTPServer((args.host, args.port), _make_handler(sched))
    def _on_sigterm(_signum, _frame):
        sched._stop_ev.set()
        threading.Thread(target=srv.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, _on_sigterm)
    print(
        f"[awzeal-qwen4-v2] Listening on http://{args.host}:{args.port} "
        f"(model={args.model_id}, slots={engine.n_slots}, max_ctx={engine.max_ctx:,}, kv={engine.kv_quant_str}, "
        f"prefill_chunk={sched.prefill_chunk}/{sched.prefill_chunk_busy}, interactive_slots={sched.interactive_slots})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        sched._stop_ev.set()
        if hasattr(sched, "_pkv") and hasattr(sched._pkv, "close"):
            sched._pkv.close()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
