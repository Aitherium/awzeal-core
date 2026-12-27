#!/usr/bin/env python3
"""awzeal-superintelligence-serve — OpenAI-compatible HTTP server over libawzeal_superintelligence.

Serves AitherCore-Nano (`Superintelligence-1..3`, 72.9M–349.1M) directly from our native
pure-C AVX2/FMA/F16C engine (`src/cpu/awzeal_superintelligence.c`, zero PyTorch / zero ggml /
zero Rust toolchain required) with OpenAI `/v1/models`, `/v1/chat/completions` (blocking + SSE
streaming + `<think>` reasoning-effort control), `/v1/completions`, and `/health` endpoints.

Usage:
    python3 python/awzeal_superintelligence_serve.py \
        --model /srv/aither-models/superintelligence-1/Superintelligence-1-Q8_0.gguf \
        --port 8135 --threads 0
"""
from __future__ import annotations

import argparse
import ctypes
import heapq
import json
import math
import os
import random
import re
import struct
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


def default_cpu_threads() -> int:
    """Auto-size CPU threads to available cores (N49; never oversubscribe 4-core CPUs)."""
    env_raw = os.environ.get("AWZEAL_THREADS", "").strip()
    if env_raw:
        try:
            val = int(env_raw)
            if val > 0:
                return max(1, min(val, 64))
        except ValueError:
            pass
    avail = 0
    if hasattr(os, "sched_getaffinity"):
        try:
            avail = len(os.sched_getaffinity(0))
        except OSError:
            avail = 0
    if avail <= 0:
        avail = int(os.cpu_count() or 1)
    return max(1, min(avail, 8))


def default_model_alias(model_path: str) -> str:
    """Derive default served alias from the GGUF filename stem (N52)."""
    stem = Path(model_path).stem.strip()
    return stem or "superintelligence-1"


def register_windows_dll_dirs(lib_path: str) -> None:
    """Register DLL search directories on Windows so ctypes.CDLL finds OpenMP/MinGW deps."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    dirs: list[str] = []
    if lib_path:
        parent = str(Path(lib_path).resolve().parent)
        if os.path.isdir(parent):
            dirs.append(parent)
    for extra in ("C:\\msys64\\mingw64\\bin",):
        if os.path.isdir(extra) and extra not in dirs:
            dirs.append(extra)
    for d in dirs:
        try:
            os.add_dll_directory(d)
        except OSError:
            pass


def discover_lib(explicit: str = "") -> Path:
    """Locate libawzeal_superintelligence.{so,dylib,dll}."""
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"Requested library not found: {p}")
    root = Path(__file__).resolve().parent.parent
    names = (
        ("libawzeal_superintelligence.dll", "awzeal_superintelligence.dll")
        if sys.platform == "win32"
        else ("libawzeal_superintelligence.so", "libawzeal_superintelligence.dylib")
    )
    bdirs = (root / "build-win", root / "build", Path("/opt/awzeal/out-bonsai"))
    for bdir in bdirs:
        for name in names:
            cand = bdir / name
            if cand.is_file():
                return cand
    raise FileNotFoundError(
        "libawzeal_superintelligence not found. Build with `make superintelligence` "
        "(or `tools/build_windows.ps1` on Windows)."
    )


# ─────────────────────────────────────────────────────────────────────────────
# GGUF SentencePiece BPE Tokenizer (mirrors zeal-ffi/src/tokenizer.rs)
# ─────────────────────────────────────────────────────────────────────────────

_GGUF_SCALAR = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
    6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}


class GgufSpTokenizer:
    """Pure-stdlib SentencePiece BPE tokenizer loaded directly from a GGUF header."""

    def __init__(self, gguf_path: Path) -> None:
        self.tokens: list[str] = []
        self.scores: list[float] = []
        self.token_types: list[int] = []
        self.bos_id: int = 1
        self.eos_id: int = 32000
        self.eot_id: int = 32007
        self.unk_id: int = 0
        self.add_bos: bool = False
        self.default_temp: float = 0.6
        self.default_top_p: float = 0.95
        self.default_repeat_penalty: float = 1.05

        self._load_gguf_kv(gguf_path)

        self.piece_to_id: dict[str, int] = {}
        self.byte_to_id: dict[int, int] = {}
        self.special_tokens: dict[str, int] = {}
        for idx, tok in enumerate(self.tokens):
            self.piece_to_id[tok] = idx
            tt = self.token_types[idx] if idx < len(self.token_types) else 1
            if tt == 6 or (len(tok) == 6 and tok.startswith("<0x") and tok.endswith(">")):
                try:
                    self.byte_to_id[int(tok[3:5], 16)] = idx
                except ValueError:
                    pass
            if tt in (3, 4) or (tok.startswith("<|") and tok.endswith("|>")):
                self.special_tokens[tok] = idx
        # Also recognize <think> and </think> if present as normal or special tokens
        for st in ("<think>", "</think>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|endoftext|>"):
            if st in self.piece_to_id:
                self.special_tokens[st] = self.piece_to_id[st]
        if self.special_tokens:
            ordered = sorted(self.special_tokens.keys(), key=len, reverse=True)
            self._special_re: re.Pattern[str] | None = re.compile(
                "|".join(re.escape(k) for k in ordered)
            )
        else:
            self._special_re = None

        self.stop_ids: set[int] = {self.eos_id, self.eot_id}
        for name in ("<|end|>", "<|endoftext|>", "</s>"):
            if name in self.piece_to_id:
                self.stop_ids.add(self.piece_to_id[name])

    def _load_gguf_kv(self, path: Path) -> None:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError(f"{path} is not a GGUF file")
            _ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

            def rstr() -> str:
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", errors="replace")

            def skip_val(t: int) -> None:
                if t in _GGUF_SCALAR:
                    f.seek(struct.calcsize(_GGUF_SCALAR[t]), 1)
                elif t == 8:
                    n = struct.unpack("<Q", f.read(8))[0]
                    f.seek(n, 1)
                elif t == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et in _GGUF_SCALAR:
                        f.seek(cnt * struct.calcsize(_GGUF_SCALAR[et]), 1)
                    else:
                        for _ in range(cnt):
                            skip_val(et)
                else:
                    raise ValueError(f"Unknown GGUF type {t}")

            def rval(t: int) -> Any:
                if t in _GGUF_SCALAR:
                    return struct.unpack(_GGUF_SCALAR[t], f.read(struct.calcsize(_GGUF_SCALAR[t])))[0]
                if t == 8:
                    return rstr()
                if t == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et == 6:
                        return list(struct.unpack(f"<{cnt}f", f.read(4 * cnt)))
                    if et == 5:
                        return list(struct.unpack(f"<{cnt}i", f.read(4 * cnt)))
                    if et == 8:
                        return [rstr() for _ in range(cnt)]
                    return [rval(et) for _ in range(cnt)]
                raise ValueError(f"Unknown GGUF type {t}")

            want = {
                "tokenizer.ggml.tokens",
                "tokenizer.ggml.scores",
                "tokenizer.ggml.token_type",
                "tokenizer.ggml.bos_token_id",
                "tokenizer.ggml.eos_token_id",
                "tokenizer.ggml.eot_token_id",
                "tokenizer.ggml.unknown_token_id",
                "tokenizer.ggml.add_bos_token",
                "general.sampling.temp",
                "general.sampling.top_p",
                "general.sampling.penalty_repeat",
            }
            for _ in range(n_kv):
                k = rstr()
                t = struct.unpack("<I", f.read(4))[0]
                if k not in want:
                    skip_val(t)
                    continue
                v = rval(t)
                if k == "tokenizer.ggml.tokens":
                    self.tokens = v
                elif k == "tokenizer.ggml.scores":
                    self.scores = v
                elif k == "tokenizer.ggml.token_type":
                    self.token_types = v
                elif k == "tokenizer.ggml.bos_token_id":
                    self.bos_id = int(v)
                elif k == "tokenizer.ggml.eos_token_id":
                    self.eos_id = int(v)
                elif k == "tokenizer.ggml.eot_token_id":
                    self.eot_id = int(v)
                elif k == "tokenizer.ggml.unknown_token_id":
                    self.unk_id = int(v)
                elif k == "tokenizer.ggml.add_bos_token":
                    self.add_bos = bool(v)
                elif k == "general.sampling.temp":
                    self.default_temp = float(v)
                elif k == "general.sampling.top_p":
                    self.default_top_p = float(v)
                elif k == "general.sampling.penalty_repeat":
                    self.default_repeat_penalty = float(v)

    def _encode_plain(self, text: str) -> list[int]:
        if not text:
            return []
        norm = "▁" + text.replace(" ", "▁")
        # Linked-list BPE merge by highest token score (standard llama.cpp SentencePiece BPE)
        syms: list[str] = list(norm)
        n = len(syms)
        prev_idx = [i - 1 for i in range(n)]
        next_idx = [i + 1 if i + 1 < n else -1 for i in range(n)]
        alive = [True] * n
        heap: list[tuple[float, int, int]] = []

        def push_pair(left: int, right: int) -> None:
            if left < 0 or right < 0 or not alive[left] or not alive[right]:
                return
            merged = syms[left] + syms[right]
            tid = self.piece_to_id.get(merged)
            if tid is not None:
                sc = self.scores[tid] if tid < len(self.scores) else 0.0
                heapq.heappush(heap, (-sc, left, right))

        for i in range(n - 1):
            push_pair(i, i + 1)

        while heap:
            _neg_sc, left, right = heapq.heappop(heap)
            if not alive[left] or not alive[right] or next_idx[left] != right:
                continue
            merged = syms[left] + syms[right]
            if merged not in self.piece_to_id:
                continue
            syms[left] = merged
            alive[right] = False
            nxt = next_idx[right]
            next_idx[left] = nxt
            if nxt != -1:
                prev_idx[nxt] = left
            push_pair(prev_idx[left], left)
            push_pair(left, nxt)

        out: list[int] = []
        i = 0
        while i != -1:
            if alive[i]:
                piece = syms[i]
                tid = self.piece_to_id.get(piece)
                if tid is not None:
                    out.append(tid)
                else:
                    for b in piece.encode("utf-8"):
                        out.append(self.byte_to_id.get(b, self.unk_id))
            i = next_idx[i]
        return out

    def encode(self, text: str, add_bos: bool | None = None) -> list[int]:
        ids: list[int] = []
        if (self.add_bos if add_bos is None else add_bos) and self.bos_id >= 0:
            ids.append(self.bos_id)
        if not text:
            return ids
        if self._special_re is None:
            ids.extend(self._encode_plain(text))
            return ids
        pos = 0
        for m in self._special_re.finditer(text):
            if m.start() > pos:
                ids.extend(self._encode_plain(text[pos : m.start()]))
            ids.append(self.special_tokens[m.group(0)])
            pos = m.end()
        if pos < len(text):
            ids.extend(self._encode_plain(text[pos:]))
        return ids

    def decode_piece(self, tid: int) -> bytes:
        if tid < 0 or tid >= len(self.tokens):
            return b""
        tok = self.tokens[tid]
        tt = self.token_types[tid] if tid < len(self.token_types) else 1
        if tt == 6 or (len(tok) == 6 and tok.startswith("<0x") and tok.endswith(">")):
            try:
                return bytes([int(tok[3:5], 16)])
            except ValueError:
                pass
        if tt in (3, 4) and tok in ("<|end|>", "<|endoftext|>", "</s>", "<s>"):
            return b""
        return tok.replace("▁", " ").encode("utf-8")

    def decode(self, tids: list[int]) -> str:
        raw = b"".join(self.decode_piece(t) for t in tids)
        text = raw.decode("utf-8", errors="replace")
        if text.startswith(" "):
            text = text[1:]
        return text


# ─────────────────────────────────────────────────────────────────────────────
# Native C Engine Binding (libawzeal_superintelligence)
# ─────────────────────────────────────────────────────────────────────────────

class SuperintelligenceEngine:
    """Thread-safe ctypes wrapper around libawzeal_superintelligence.{so,dylib,dll}."""

    def __init__(
        self,
        gguf_path: Path,
        lib_path: Path,
        *,
        max_ctx: int = 2048,
        n_slots: int = 4,
        n_threads: int = 0,
    ) -> None:
        register_windows_dll_dirs(str(lib_path))
        self.lib_path = lib_path
        self.gguf_path = gguf_path
        self.tok = GgufSpTokenizer(gguf_path)

        lib = ctypes.CDLL(str(lib_path))
        lib.si_create.argtypes = [
            ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_char_p, ctypes.c_int,
        ]
        lib.si_create.restype = ctypes.c_void_p
        lib.si_destroy.argtypes = [ctypes.c_void_p]
        lib.si_n_vocab.argtypes = [ctypes.c_void_p]
        lib.si_n_vocab.restype = ctypes.c_int64
        lib.si_n_layer.argtypes = [ctypes.c_void_p]
        lib.si_n_layer.restype = ctypes.c_int64
        lib.si_max_ctx.argtypes = [ctypes.c_void_p]
        lib.si_max_ctx.restype = ctypes.c_int64
        lib.si_slot_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.si_prefill_chunk.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float),
        ]
        lib.si_prefill_chunk.restype = ctypes.c_int
        lib.si_batch_decode.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.si_batch_decode.restype = ctypes.c_int
        self._lib = lib

        err_buf = ctypes.create_string_buffer(512)
        eff_threads = n_threads if n_threads > 0 else default_cpu_threads()
        ptr = lib.si_create(
            str(gguf_path).encode("utf-8"),
            int(max_ctx),
            max(1, int(n_slots)),
            int(eff_threads),
            err_buf,
            len(err_buf),
        )
        if not ptr:
            raise RuntimeError(f"si_create failed: {err_buf.value.decode('utf-8', errors='replace')}")
        self._ptr = ptr
        self.n_vocab = int(lib.si_n_vocab(ptr))
        self.n_layer = int(lib.si_n_layer(ptr))
        self.max_ctx = int(lib.si_max_ctx(ptr))
        self.n_threads = eff_threads
        self._lock = threading.Lock()
        self._logits_buf = (ctypes.c_float * self.n_vocab)()

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self._lib.si_destroy(self._ptr)
            self._ptr = None

    @staticmethod
    def _sample(
        logits: Any,
        n_vocab: int,
        *,
        temperature: float,
        top_p: float,
        repeat_penalty: float,
        seen: list[int],
    ) -> int:
        if temperature <= 1e-4:
            if repeat_penalty > 1.0 and seen:
                recent = set(seen[-64:])
                best_i = 0
                best_v = -1e30
                for i in range(n_vocab):
                    v = logits[i]
                    if i in recent:
                        v = v / repeat_penalty if v > 0 else v * repeat_penalty
                    if v > best_v:
                        best_v = v
                        best_i = i
                return best_i
            best_i = 0
            best_v = logits[0]
            for i in range(1, n_vocab):
                v = logits[i]
                if v > best_v:
                    best_v = v
                    best_i = i
            return best_i

        inv_t = 1.0 / temperature
        recent = set(seen[-64:]) if repeat_penalty > 1.0 and seen else set()
        # Top-k prefilter (k=64) keeps pure-Python sampling sub-millisecond
        top: list[tuple[float, int]] = []
        for i in range(n_vocab):
            v = logits[i]
            if i in recent:
                v = v / repeat_penalty if v > 0 else v * repeat_penalty
            if len(top) < 64:
                heapq.heappush(top, (v, i))
            elif v > top[0][0]:
                heapq.heapreplace(top, (v, i))
        top.sort(reverse=True)
        max_v = top[0][0]
        probs = [(math.exp((v - max_v) * inv_t), i) for v, i in top]
        total = sum(p for p, _ in probs)
        if total <= 0.0:
            return top[0][1]
        normed = [(p / total, i) for p, i in probs]
        # Top-p nucleus truncation
        cum = 0.0
        kept: list[tuple[float, int]] = []
        for p, i in normed:
            kept.append((p, i))
            cum += p
            if cum >= top_p:
                break
        r = random.random() * cum
        acc = 0.0
        for p, i in kept:
            acc += p
            if r <= acc:
                return i
        return kept[-1][1]

    def generate_stream(
        self,
        prompt_ids: list[int],
        *,
        max_tokens: int = 256,
        temperature: float | None = None,
        top_p: float | None = None,
        repeat_penalty: float | None = None,
        stop_strings: list[str] | None = None,
    ):
        """Yield (token_id, delta_text, stats_or_none) one token at a time."""
        temp = self.tok.default_temp if temperature is None else float(temperature)
        tp = self.tok.default_top_p if top_p is None else float(top_p)
        rp = self.tok.default_repeat_penalty if repeat_penalty is None else float(repeat_penalty)
        stops = [s for s in (stop_strings or []) if s]

        if not prompt_ids:
            prompt_ids = [self.tok.bos_id]
        if len(prompt_ids) >= self.max_ctx:
            prompt_ids = prompt_ids[-(self.max_ctx - 1) :]

        t0 = time.perf_counter()
        with self._lock:
            self._lib.si_slot_reset(self._ptr, 0)
            arr = (ctypes.c_int32 * len(prompt_ids))(*prompt_ids)
            rc = self._lib.si_prefill_chunk(
                self._ptr, 0, arr, 0, len(prompt_ids), 1, self._logits_buf
            )
            if rc < 0:
                raise RuntimeError(f"si_prefill_chunk failed (rc={rc})")

            pos = len(prompt_ids)
            generated: list[int] = []
            seen = list(prompt_ids)
            t_first: float | None = None
            slot_arr = (ctypes.c_int32 * 1)(0)
            tok_arr = (ctypes.c_int32 * 1)(0)
            pos_arr = (ctypes.c_int32 * 1)(0)
            greedy_arr = (ctypes.c_int32 * 1)(0)

            raw_bytes = b""
            emitted_text = ""
            finish_reason = "length"
            budget = min(int(max_tokens), max(1, self.max_ctx - pos))

            for step in range(budget):
                if step == 0:
                    nxt = self._sample(
                        self._logits_buf, self.n_vocab,
                        temperature=temp, top_p=tp, repeat_penalty=rp, seen=seen,
                    )
                    t_first = time.perf_counter()
                else:
                    tok_arr[0] = generated[-1]
                    pos_arr[0] = pos
                    rc2 = self._lib.si_batch_decode(
                        self._ptr, 1, slot_arr, tok_arr, pos_arr, greedy_arr, self._logits_buf
                    )
                    if rc2 < 0:
                        raise RuntimeError(f"si_batch_decode failed (rc={rc2})")
                    pos += 1
                    nxt = self._sample(
                        self._logits_buf, self.n_vocab,
                        temperature=temp, top_p=tp, repeat_penalty=rp, seen=seen,
                    )
                if nxt in self.tok.stop_ids:
                    finish_reason = "stop"
                    break
                generated.append(nxt)
                seen.append(nxt)
                raw_bytes += self.tok.decode_piece(nxt)
                full_text = raw_bytes.decode("utf-8", errors="ignore")
                if full_text.startswith(" "):
                    full_text = full_text[1:]
                delta = full_text[len(emitted_text) :]
                emitted_text = full_text

                hit_stop = False
                for st in stops:
                    if st in emitted_text:
                        hit_stop = True
                        finish_reason = "stop"
                        break
                if hit_stop:
                    break
                yield nxt, delta, None

            t_end = time.perf_counter()
            ttft_ms = ((t_first - t0) * 1000.0) if t_first else 0.0
            gen_s = max(1e-6, (t_end - (t_first or t0)))
            stats = {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(generated),
                "total_tokens": len(prompt_ids) + len(generated),
                "finish_reason": finish_reason,
                "ttft_ms": round(ttft_ms, 2),
                "decode_tps": round(max(0, len(generated) - 1) / gen_s, 2) if len(generated) > 1 else 0.0,
            }
            yield -1, "", stats


def format_phi3_prompt(
    messages: list[dict[str, Any]],
    *,
    reasoning_effort: str = "none",
) -> str:
    """Format OpenAI messages into Superintelligence Phi-3 chat format."""
    effort = (reasoning_effort or "none").strip().lower()
    if effort not in ("none", "low", "medium", "high"):
        effort = "none"

    parts: list[str] = []
    has_system = False
    for msg in messages:
        role = str(msg.get("role") or "user").strip().lower()
        content = msg.get("content")
        if isinstance(content, list):
            content = "\n".join(
                str(c.get("text") or "") for c in content if isinstance(c, dict)
            )
        text = str(content or "")
        if role == "system":
            has_system = True
            if "reasoning effort:" not in text.lower():
                text = (text.rstrip() + f"\nReasoning effort: {effort}").strip()
            parts.append(f"<|system|>{text}<|end|>")
        elif role == "user":
            parts.append(f"<|user|>{text}<|end|>")
        elif role == "assistant":
            parts.append(f"<|assistant|>{text}<|end|>")
        elif role == "tool":
            parts.append(f"<|user|>[tool result]\n{text}<|end|>")
    if not has_system:
        parts.insert(0, f"<|system|>Reasoning effort: {effort}<|end|>")
    parts.append("<|assistant|>")
    return "".join(parts)


def split_think_content(text: str) -> tuple[str, str]:
    """Separate `<think>...</think>` blocks from final assistant content."""
    s = text.strip()
    if "<think>" in s and "</think>" in s:
        a = s.find("<think>") + len("<think>")
        b = s.find("</think>", a)
        reasoning = s[a:b].strip()
        content = (s[: s.find("<think>")] + s[b + len("</think>") :]).strip()
        return reasoning, content
    if "</think>" in s:
        # Strip orphan closing tag when not in think mode
        return "", s.replace("</think>", "").strip()
    if s.startswith("<think>"):
        # Unclosed think tag when max_tokens or stop fires early: strip the opener
        return "", s[len("<think>") :].strip()
    return "", s


# ─────────────────────────────────────────────────────────────────────────────
# OpenAI-Compatible HTTP Server
# ─────────────────────────────────────────────────────────────────────────────

def make_handler(engine: SuperintelligenceEngine, aliases: list[str]):
    primary_alias = aliases[0]

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[awzeal-si] {fmt % args}\n")

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/healthz"):
                self._send_json(200, {
                    "status": "ok",
                    "engine": "awzeal-superintelligence",
                    "model": primary_alias,
                    "max_ctx": engine.max_ctx,
                    "n_layer": engine.n_layer,
                    "n_vocab": engine.n_vocab,
                    "threads": engine.n_threads,
                })
                return
            if path in ("/v1/models", "/models"):
                now = int(time.time())
                self._send_json(200, {
                    "object": "list",
                    "data": [
                        {
                            "id": a,
                            "object": "model",
                            "created": now,
                            "owned_by": "aitherium",
                        }
                        for a in aliases
                    ],
                })
                return
            self._send_json(404, {"error": {"message": f"Not found: {path}"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except ValueError as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON: {exc}"}})
                return

            if path in ("/v1/chat/completions", "/chat/completions"):
                self._handle_chat(body)
                return
            if path in ("/v1/completions", "/completions"):
                self._handle_completions(body)
                return
            self._send_json(404, {"error": {"message": f"Not found: {path}"}})

        def _handle_chat(self, body: dict[str, Any]) -> None:
            messages = body.get("messages") or []
            if not isinstance(messages, list):
                self._send_json(400, {"error": {"message": "messages must be a list"}})
                return
            ctk = body.get("chat_template_kwargs") or {}
            enable_thinking = ctk.get("enable_thinking")
            effort = str(body.get("reasoning_effort") or "").strip().lower()
            if not effort:
                effort = "none" if enable_thinking is False else ("low" if enable_thinking is True else "none")
            prompt = format_phi3_prompt(messages, reasoning_effort=effort)
            prompt_ids = engine.tok.encode(prompt, add_bos=False)

            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 256)
            temp = body.get("temperature")
            top_p = body.get("top_p")
            rep = body.get("repeat_penalty")
            stop = body.get("stop")
            stops = [stop] if isinstance(stop, str) else (list(stop) if isinstance(stop, list) else [])
            stream = bool(body.get("stream", False))
            req_model = str(body.get("model") or primary_alias)
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            if not stream:
                chunks: list[str] = []
                stats: dict[str, Any] = {}
                for tid, delta, st in engine.generate_stream(
                    prompt_ids,
                    max_tokens=max_tokens,
                    temperature=temp,
                    top_p=top_p,
                    repeat_penalty=rep,
                    stop_strings=stops,
                ):
                    if tid == -1 and st is not None:
                        stats = st
                    elif delta:
                        chunks.append(delta)
                full = "".join(chunks)
                for s in stops:
                    if s and s in full:
                        full = full.split(s, 1)[0]
                reasoning, content = split_think_content(full)
                msg_obj: dict[str, Any] = {"role": "assistant", "content": content}
                if reasoning:
                    msg_obj["reasoning_content"] = reasoning
                self._send_json(200, {
                    "id": cid,
                    "object": "chat.completion",
                    "created": created,
                    "model": req_model,
                    "choices": [{
                        "index": 0,
                        "message": msg_obj,
                        "finish_reason": stats.get("finish_reason", "stop"),
                    }],
                    "usage": {
                        "prompt_tokens": stats.get("prompt_tokens", len(prompt_ids)),
                        "completion_tokens": stats.get("completion_tokens", 0),
                        "total_tokens": stats.get("total_tokens", len(prompt_ids)),
                    },
                    "timings": {
                        "ttft_ms": stats.get("ttft_ms", 0.0),
                        "predicted_per_second": stats.get("decode_tps", 0.0),
                    },
                })
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                stats = {}
                for tid, delta, st in engine.generate_stream(
                    prompt_ids,
                    max_tokens=max_tokens,
                    temperature=temp,
                    top_p=top_p,
                    repeat_penalty=rep,
                    stop_strings=stops,
                ):
                    if tid == -1 and st is not None:
                        stats = st
                        break
                    if delta:
                        evt = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                done_evt = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": stats.get("finish_reason", "stop"),
                    }],
                }
                self.wfile.write(f"data: {json.dumps(done_evt)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _handle_completions(self, body: dict[str, Any]) -> None:
            prompt = str(body.get("prompt") or "")
            prompt_ids = engine.tok.encode(prompt, add_bos=False)
            max_tokens = int(body.get("max_tokens") or 128)
            temp = body.get("temperature")
            top_p = body.get("top_p")
            rep = body.get("repeat_penalty")
            stop = body.get("stop")
            stops = [stop] if isinstance(stop, str) else (list(stop) if isinstance(stop, list) else [])
            req_model = str(body.get("model") or primary_alias)

            chunks: list[str] = []
            stats: dict[str, Any] = {}
            for tid, delta, st in engine.generate_stream(
                prompt_ids,
                max_tokens=max_tokens,
                temperature=temp,
                top_p=top_p,
                repeat_penalty=rep,
                stop_strings=stops,
            ):
                if tid == -1 and st is not None:
                    stats = st
                elif delta:
                    chunks.append(delta)
            text = "".join(chunks)
            for s in stops:
                if s and s in text:
                    text = text.split(s, 1)[0]
            self._send_json(200, {
                "id": f"cmpl-{uuid.uuid4().hex[:16]}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": req_model,
                "choices": [{
                    "index": 0,
                    "text": text,
                    "finish_reason": stats.get("finish_reason", "stop"),
                }],
                "usage": {
                    "prompt_tokens": stats.get("prompt_tokens", len(prompt_ids)),
                    "completion_tokens": stats.get("completion_tokens", 0),
                    "total_tokens": stats.get("total_tokens", len(prompt_ids)),
                },
            })

    return Handler


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="OpenAI HTTP server for libawzeal_superintelligence")
    ap.add_argument("--model", "--gguf", dest="model", required=True, help="Path to Superintelligence GGUF")
    ap.add_argument("--lib", default="", help="Path to libawzeal_superintelligence.{so,dylib,dll}")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8135)
    ap.add_argument("--ctx", "--max-ctx", dest="ctx", type=int, default=2048)
    ap.add_argument("--n-slots", type=int, default=4)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = auto-size)")
    ap.add_argument("--alias", "--model-id", dest="alias", default="", help="Served model ID")
    ap.add_argument("--extra-aliases", default="", help="Comma-separated additional model IDs")
    ap.add_argument("--kv-quant", default="fp16", help="KV cache format (fp16)")
    args = ap.parse_args(argv)

    gguf = Path(args.model).expanduser().resolve()
    if not gguf.is_file():
        print(f"ERROR: model GGUF not found: {gguf}", file=sys.stderr)
        return 1
    lib_path = discover_lib(args.lib)
    primary = args.alias.strip() or default_model_alias(str(gguf))
    aliases = [primary]
    for extra in (args.extra_aliases or "").split(","):
        ex = extra.strip()
        if ex and ex not in aliases:
            aliases.append(ex)

    engine = SuperintelligenceEngine(
        gguf, lib_path, max_ctx=args.ctx, n_slots=args.n_slots, n_threads=args.threads,
    )
    print(
        f"[awzeal-si] Loaded {gguf.name} ({engine.n_layer}L, vocab={engine.n_vocab}, "
        f"ctx={engine.max_ctx}, threads={engine.n_threads}) via {lib_path.name}; "
        f"serving {aliases} on http://{args.host}:{args.port}",
        flush=True,
    )
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(engine, aliases))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
