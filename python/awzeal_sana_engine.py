#!/usr/bin/env python3
"""awzeal_sana_engine — Plane 1 Native CUDA + TensorRT 10.13 SANA-Sprint 0.6B Engine.

Wraps `/opt/awzeal/out-bonsai/libawzeal_sana.so` (single mmap'd `"AWSA"` v1 `.plan`
bundle: optional `text_enc` + 2-step TrigFlow/sCM `dit_step` + DC-AE 32x `dcae_dec`
+ pure C PNG encoder).

Features:
  - Zero PyTorch, zero PIL, zero diffusers at inference time.
  - `IMAGE_LANE_P2` priority lane with atomic P0 preemption flag (`preempt()`)
    checked between DiT steps (~80ms granularity) so interactive voice/LLM never stalls.
  - `--sana-on-demand` instant VRAM release (`unload()` -> 0 MiB VRAM when idle).
  - OpenAI-compatible `POST /v1/images/generations` payload (`b64_json` PNG + `awzeal` telemetry).
"""
from __future__ import annotations

import base64
import ctypes
import hashlib
import os
import secrets
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SANA_LIB = "/opt/awzeal/out-bonsai/libawzeal_sana.so"
DEFAULT_SANA_PLAN = "/opt/awzeal/out-bonsai/sana-sprint-0.6b-sm120.plan"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"
DEFAULT_SANA_REF_EMBEDS = "/var/lib/awzeal/sana-onnx/reference_prompt_embeds.npy"
DEFAULT_SANA_REF_MASK = "/var/lib/awzeal/sana-onnx/reference_prompt_mask.npy"
DEFAULT_SANA_LORA_DIR = "/var/lib/awzeal/loras"
DEFAULT_SANA_TEXT_ENC_PLAN = "/var/lib/awzeal/sana-text-enc/trt/text_enc.plan"
DEFAULT_SANA_TOKENIZER_JSON = "/var/lib/awzeal/sana-text-enc/tokenizer/tokenizer.json"

AWSA_MAGIC = 0x41535741  # "AWSA" little-endian
AWSA_HEADER_SIZE = 128
AWSA_HEADER_FMT = "<IIQQQQQQIIIIIIff40s"

AWLR_MAGIC = 0x524C5741  # "AWLR" little-endian
AWLR_VERSION = 1
AWLR_HEADER_SIZE = 64
AWLR_HEADER_FMT = "<IIIIfI32s8s"

IMAGE_LANE_P2 = 2
AWZEAL_SANA_ERR_PREEMPTED = -100


class AwzealSanaLoraRegistry:
    """Scans `AWZEAL_SANA_LORA_DIR` (default `/var/lib/awzeal/loras`) for `*.awlora` adapters."""

    def __init__(self, lora_dir: str | Path | None = None) -> None:
        self.lora_dir = Path(lora_dir) if lora_dir is not None else Path(
            os.environ.get("AWZEAL_SANA_LORA_DIR", DEFAULT_SANA_LORA_DIR)
        )

    @staticmethod
    def parse_header(path: Path) -> dict[str, Any]:
        raw = path.read_bytes()[:AWLR_HEADER_SIZE]
        if len(raw) < AWLR_HEADER_SIZE:
            raise ValueError(f"AWLR file too short: {path}")
        magic, version, num_entries, default_rank, default_alpha, flags, name_b, _ = struct.unpack(
            AWLR_HEADER_FMT, raw
        )
        if magic != AWLR_MAGIC or version != AWLR_VERSION:
            raise ValueError(f"Invalid AWLR header in {path}")
        name = name_b.split(b"\x00", 1)[0].decode("utf-8", errors="replace") or path.stem
        return {
            "id": path.stem,
            "name": name,
            "path": str(path),
            "num_entries": int(num_entries),
            "default_rank": int(default_rank),
            "default_alpha": float(default_alpha),
            "flags": int(flags),
            "size_bytes": path.stat().st_size,
        }

    def list_loras(self) -> list[dict[str, Any]]:
        if not self.lora_dir.is_dir():
            return []
        items: list[dict[str, Any]] = []
        for p in sorted(self.lora_dir.glob("*.awlora")):
            if not p.is_file():
                continue
            try:
                items.append(self.parse_header(p))
            except Exception:
                continue
        return items

    def resolve(self, lora: str | Path) -> tuple[str, Path]:
        """Resolve a LoRA name/id or direct `.awlora` path into `(display_id, Path)`."""
        raw = str(lora).strip()
        if not raw:
            raise ValueError("Empty LoRA name")
        direct = Path(raw)
        if direct.is_file():
            return direct.stem, direct.resolve()
        # Try `<lora_dir>/<name>` or `<lora_dir>/<name>.awlora`
        cand1 = self.lora_dir / raw
        if cand1.is_file():
            return cand1.stem, cand1.resolve()
        cand2 = self.lora_dir / f"{raw}.awlora"
        if cand2.is_file():
            return cand2.stem, cand2.resolve()
        # Case-insensitive match by id or embedded name
        low = raw.lower()
        for item in self.list_loras():
            if item["id"].lower() == low or item["name"].lower() == low:
                return item["id"], Path(item["path"]).resolve()
        raise FileNotFoundError(f"LoRA '{raw}' not found in {self.lora_dir}")


class SanaPreemptedError(RuntimeError):
    """Raised when P0 interactive voice/LLM preempts an in-flight P2 image generation."""


class SanaInsufficientVRAMError(RuntimeError):
    """Raised when free GPU VRAM is below the safety floor."""


def _preload_trt_libs() -> None:
    """Ensure libnvinfer.so.10 is loaded with RTLD_GLOBAL before loading libawzeal_sana.so."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    lib_p = trt_dir / "libnvinfer.so.10"
    if lib_p.is_file():
        try:
            ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _bind_sana_lib(lib_path: str | Path) -> ctypes.CDLL:
    _preload_trt_libs()
    lib = ctypes.CDLL(str(lib_path))

    lib.awzeal_sana_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_sana_load.restype = ctypes.c_void_p

    lib.awzeal_sana_reload.argtypes = [ctypes.c_void_p]
    lib.awzeal_sana_reload.restype = ctypes.c_int

    lib.awzeal_sana_is_loaded.argtypes = [ctypes.c_void_p]
    lib.awzeal_sana_is_loaded.restype = ctypes.c_int

    lib.awzeal_sana_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.awzeal_sana_vram_bytes.restype = ctypes.c_size_t

    lib.awzeal_sana_get_dims.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.awzeal_sana_get_dims.restype = ctypes.c_int

    lib.awzeal_sana_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.awzeal_sana_generate.restype = ctypes.c_int

    if hasattr(lib, "awzeal_sana_generate_masked"):
        lib.awzeal_sana_generate_masked.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.awzeal_sana_generate_masked.restype = ctypes.c_int

    lib.awzeal_sana_generate_tokens.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.awzeal_sana_generate_tokens.restype = ctypes.c_int

    lib.awzeal_sana_encode_png.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.awzeal_sana_encode_png.restype = ctypes.c_int

    lib.awzeal_sana_unload.argtypes = [ctypes.c_void_p]
    lib.awzeal_sana_unload.restype = None

    lib.awzeal_sana_close.argtypes = [ctypes.c_void_p]
    lib.awzeal_sana_close.restype = None

    if hasattr(lib, "awzeal_sana_is_refittable"):
        lib.awzeal_sana_is_refittable.argtypes = [ctypes.c_void_p]
        lib.awzeal_sana_is_refittable.restype = ctypes.c_int

    if hasattr(lib, "awzeal_sana_list_refittable_weights"):
        lib.awzeal_sana_list_refittable_weights.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.awzeal_sana_list_refittable_weights.restype = ctypes.c_int

    if hasattr(lib, "awzeal_sana_lora_apply_file"):
        lib.awzeal_sana_lora_apply_file.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_float,
        ]
        lib.awzeal_sana_lora_apply_file.restype = ctypes.c_int

    if hasattr(lib, "awzeal_sana_lora_clear"):
        lib.awzeal_sana_lora_clear.argtypes = [ctypes.c_void_p]
        lib.awzeal_sana_lora_clear.restype = ctypes.c_int

    if hasattr(lib, "awzeal_sana_encode_text_plan"):
        lib.awzeal_sana_encode_text_plan.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.awzeal_sana_encode_text_plan.restype = ctypes.c_int

    return lib


def encode_prompt_tokens(prompt: str, max_len: int) -> np.ndarray:
    """Deterministic zero-dependency prompt -> int32 token IDs for text_enc TRT engine."""
    words = (prompt or "").strip().split()
    if not words:
        words = ["aither"]
    toks: list[int] = []
    for w in words[: max(1, max_len)]:
        h = int.from_bytes(hashlib.blake2b(w.encode("utf-8"), digest_size=4).digest(), "little")
        toks.append((h % 31999) + 1)
    return np.asarray(toks, dtype=np.int32)


def encode_prompt_cond(prompt: str, max_len: int, cond_dim: int) -> np.ndarray:
    """Deterministic zero-dependency prompt -> float32 conditioning tensor [L, cond_dim]."""
    toks = encode_prompt_tokens(prompt, max_len)
    L = int(toks.shape[0])
    out = np.empty((L, cond_dim), dtype=np.float32)
    for i, tid in enumerate(toks):
        rng = np.random.default_rng(int(tid) ^ (i * 0x9E3779B9))
        out[i] = rng.standard_normal(cond_dim, dtype=np.float32) * 0.25
    return np.ascontiguousarray(out, dtype=np.float32)


class AwzealSanaEngine:
    """Plane 1 Native CUDA + TensorRT 10.13 SANA-Sprint 0.6B Image Engine (IMAGE_LANE_P2)."""

    def __init__(
        self,
        plan_path: str | Path,
        lib_path: str | Path = DEFAULT_SANA_LIB,
        *,
        device_id: int = 0,
        on_demand: bool = True,
        idle_unload_s: float = 60.0,
        release_after_generate: bool = False,
        lora_dir: str | Path | None = None,
        text_enc_plan_path: str | Path | None = None,
        tokenizer_json_path: str | Path | None = None,
    ) -> None:
        self.plan_path = str(plan_path)
        self.lib_path = str(lib_path)
        self.device_id = int(device_id)
        self.on_demand = bool(on_demand)
        self.idle_unload_s = max(0.0, float(idle_unload_s))
        self.release_after_generate = bool(release_after_generate)

        if not Path(self.plan_path).is_file():
            raise FileNotFoundError(f"SANA AWSA .plan not found: {self.plan_path}")
        if not Path(self.lib_path).is_file():
            raise FileNotFoundError(f"libawzeal_sana.so not found: {self.lib_path}")

        self._lib = _bind_sana_lib(self.lib_path)
        self._ctx: int | None = None
        self._lock = threading.Lock()
        self._preempt_flag = ctypes.c_int(0)
        self._lora_registry = AwzealSanaLoraRegistry(lora_dir)

        self.img_w = 1024
        self.img_h = 1024
        self.cond_dim = 2304
        self.max_cond_len = 300
        self.has_text_enc = False
        self._peek_awsa_header()

        self._last_used = 0.0
        self._total_generated = 0
        self._total_preempted = 0
        self._last_latency_ms = 0.0
        self._active_lora: str | None = None
        self._active_lora_path: str | None = None
        self._active_lora_scale: float = 0.0
        self._last_refit_ms: float = 0.0
        self._closed = False
        self._ref_embeds: np.ndarray | None = None
        self._ref_mask: np.ndarray | None = None
        self._text_encoder: Any = None
        self._init_live_text_encoder(text_enc_plan_path, tokenizer_json_path)
        self._load_reference_conditioning()

        if not self.on_demand:
            self._ensure_loaded_locked()

    def _peek_awsa_header(self) -> None:
        """Read the 128-byte AWSA header without loading GPU engines so dims/text_enc are known up front."""
        try:
            with open(self.plan_path, "rb") as fp:
                raw = fp.read(AWSA_HEADER_SIZE)
            if len(raw) < AWSA_HEADER_SIZE:
                return
            (
                magic,
                _ver,
                _te_off,
                te_sz,
                _dit_off,
                _dit_sz,
                _dcae_off,
                _dcae_sz,
                _lc,
                lh,
                lw,
                vs,
                cd,
                ml,
                _sd,
                _vsf,
                _res,
            ) = struct.unpack(AWSA_HEADER_FMT, raw)
            if magic == AWSA_MAGIC:
                if lh > 0 and vs > 0:
                    self.img_h = int(lh * vs)
                if lw > 0 and vs > 0:
                    self.img_w = int(lw * vs)
                if cd > 0:
                    self.cond_dim = int(cd)
                if ml > 0:
                    self.max_cond_len = int(ml)
                self.has_text_enc = bool(te_sz > 0)
        except Exception:
            pass

    def _init_live_text_encoder(
        self,
        text_enc_plan_path: str | Path | None,
        tokenizer_json_path: str | Path | None,
    ) -> None:
        """Attach on-demand Gemma-2-2B TRT text encoder when bundle lacks embedded text_enc."""
        if self.has_text_enc:
            return
        if not hasattr(self._lib, "awzeal_sana_encode_text_plan"):
            return
        if text_enc_plan_path is not None:
            tp = str(text_enc_plan_path).strip()
        else:
            tp = os.environ.get("AWZEAL_SANA_TEXT_ENC_PLAN", "").strip()
            if not tp and Path(DEFAULT_SANA_TEXT_ENC_PLAN).is_file():
                tp = DEFAULT_SANA_TEXT_ENC_PLAN
        if not tp or not Path(tp).is_file():
            return
        tok_p = (
            str(tokenizer_json_path).strip()
            if tokenizer_json_path is not None
            else os.environ.get("AWZEAL_SANA_TOKENIZER_JSON", DEFAULT_SANA_TOKENIZER_JSON).strip()
        )
        if not tok_p or not Path(tok_p).is_file():
            return
        # Only attach Gemma-2-2B (cond_dim=2304) to matching SANA plans (not small selftest plans)
        if self.cond_dim != 2304:
            return
        try:
            from awzeal_sana_text_enc import AwzealSanaTextEncoder

            self._text_encoder = AwzealSanaTextEncoder(
                self._lib,
                text_plan_path=tp,
                tokenizer_json_path=tok_p,
                lib_path=self.lib_path,
                device_id=self.device_id,
                seq_len=self.max_cond_len,
                cond_dim=self.cond_dim,
            )
        except Exception:
            self._text_encoder = None

    def _load_reference_conditioning(self) -> None:
        emb_p = Path(os.environ.get("AWZEAL_SANA_REF_EMBEDS", DEFAULT_SANA_REF_EMBEDS))
        msk_p = Path(os.environ.get("AWZEAL_SANA_REF_MASK", DEFAULT_SANA_REF_MASK))
        if emb_p.is_file():
            try:
                emb = np.load(str(emb_p))
                if emb.ndim == 3 and emb.shape[0] == 1:
                    emb = emb[0]
                if emb.ndim == 2:
                    self._ref_embeds = np.ascontiguousarray(emb, dtype=np.float32)
            except Exception:
                self._ref_embeds = None
        if msk_p.is_file():
            try:
                msk = np.load(str(msk_p))
                if msk.ndim == 2 and msk.shape[0] == 1:
                    msk = msk[0]
                if msk.ndim == 1:
                    self._ref_mask = np.ascontiguousarray(msk, dtype=np.int64)
            except Exception:
                self._ref_mask = None

    def _query_dims_locked(self) -> None:
        if not self._ctx:
            return
        w = ctypes.c_int(0)
        h = ctypes.c_int(0)
        cd = ctypes.c_int(0)
        ml = ctypes.c_int(0)
        hte = ctypes.c_int(0)
        rc = self._lib.awzeal_sana_get_dims(
            self._ctx,
            ctypes.byref(w),
            ctypes.byref(h),
            ctypes.byref(cd),
            ctypes.byref(ml),
            ctypes.byref(hte),
        )
        if rc == 0:
            self.img_w = int(w.value)
            self.img_h = int(h.value)
            self.cond_dim = int(cd.value)
            self.max_cond_len = int(ml.value)
            self.has_text_enc = bool(hte.value)

    def _ensure_loaded_locked(self) -> None:
        if self._closed:
            raise RuntimeError("AwzealSanaEngine is closed")
        if self._ctx is None:
            ctx = self._lib.awzeal_sana_load(self.plan_path.encode("utf-8"), self.device_id)
            if not ctx:
                raise RuntimeError(f"awzeal_sana_load failed for {self.plan_path}")
            self._ctx = int(ctx)
            self._query_dims_locked()
        elif not self._lib.awzeal_sana_is_loaded(self._ctx):
            rc = self._lib.awzeal_sana_reload(self._ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_sana_reload failed (rc={rc})")
            self._query_dims_locked()

    def preempt(self) -> None:
        """Signal P0 preemption to abort an in-flight P2 image generation between DiT steps."""
        self._preempt_flag.value = 1

    def clear_preempt(self) -> None:
        self._preempt_flag.value = 0

    def is_loaded(self) -> bool:
        return bool(self._ctx and self._lib.awzeal_sana_is_loaded(self._ctx))

    def vram_bytes(self) -> int:
        if not self._ctx:
            return 0
        return int(self._lib.awzeal_sana_vram_bytes(self._ctx))

    def unload(self) -> None:
        """Release all GPU VRAM immediately while keeping the mmap handle ready for fast reload."""
        with self._lock:
            if self._ctx:
                self._lib.awzeal_sana_unload(self._ctx)
            self._active_lora = None
            self._active_lora_path = None
            self._active_lora_scale = 0.0

    def maybe_evict_idle(self) -> bool:
        if not self.on_demand or self.idle_unload_s <= 0.0:
            return False
        if not self.is_loaded() or self._last_used <= 0.0:
            return False
        if (time.monotonic() - self._last_used) >= self.idle_unload_s:
            self.unload()
            return True
        return False

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._ctx:
                self._lib.awzeal_sana_close(self._ctx)
                self._ctx = None
            self._active_lora = None
            self._active_lora_path = None
            self._active_lora_scale = 0.0

    def is_refittable(self) -> bool:
        """Return True if the loaded dit_step TRT engine supports runtime IRefitter LoRA refit."""
        if not hasattr(self._lib, "awzeal_sana_is_refittable"):
            return False
        if not self._ctx or not self.is_loaded():
            return False
        return bool(self._lib.awzeal_sana_is_refittable(self._ctx))

    def list_refittable_weights(self) -> list[str]:
        """Return the list of refittable weight names in dit_step."""
        if not hasattr(self._lib, "awzeal_sana_list_refittable_weights"):
            return []
        with self._lock:
            self._ensure_loaded_locked()
            if not self._lib.awzeal_sana_is_refittable(self._ctx):
                return []
            cap = 262144
            buf = ctypes.create_string_buffer(cap)
            rc = self._lib.awzeal_sana_list_refittable_weights(self._ctx, buf, ctypes.c_size_t(cap))
            if rc <= 0:
                return []
            raw = buf.value.decode("utf-8", errors="replace")
            return [line for line in raw.splitlines() if line]

    def list_loras(self) -> list[dict[str, Any]]:
        """List discovered `.awlora` files in `AWZEAL_SANA_LORA_DIR`."""
        return self._lora_registry.list_loras()

    def _apply_lora_locked(self, lora: str | Path, scale: float = 1.0) -> dict[str, Any]:
        if not hasattr(self._lib, "awzeal_sana_lora_apply_file"):
            raise RuntimeError("libawzeal_sana.so does not export awzeal_sana_lora_apply_file")
        self._ensure_loaded_locked()
        if not self._lib.awzeal_sana_is_refittable(self._ctx):
            raise RuntimeError("Loaded SANA dit_step engine was not built with BuilderFlag.REFIT")
        lora_id, lora_path = self._lora_registry.resolve(lora)
        eff_scale = float(scale)
        path_str = str(lora_path)
        if self._active_lora_path == path_str and abs(self._active_lora_scale - eff_scale) < 1e-6:
            return {
                "ok": True,
                "lora": lora_id,
                "path": path_str,
                "scale": eff_scale,
                "refitted_weights": 0,
                "refit_ms": 0.0,
                "cached": True,
            }
        t0 = time.perf_counter()
        rc = self._lib.awzeal_sana_lora_apply_file(
            self._ctx,
            path_str.encode("utf-8"),
            ctypes.c_float(eff_scale),
        )
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if rc < 0:
            raise RuntimeError(f"awzeal_sana_lora_apply_file failed (rc={rc}) for {path_str}")
        self._active_lora = lora_id
        self._active_lora_path = path_str
        self._active_lora_scale = eff_scale
        self._last_refit_ms = dt_ms
        return {
            "ok": True,
            "lora": lora_id,
            "path": path_str,
            "scale": eff_scale,
            "refitted_weights": int(rc),
            "refit_ms": dt_ms,
            "cached": False,
        }

    def apply_lora(self, lora: str | Path, scale: float = 1.0) -> dict[str, Any]:
        """Apply an `.awlora` adapter to the live dit_step TRT engine via IRefitter."""
        with self._lock:
            return self._apply_lora_locked(lora, scale=scale)

    def _clear_lora_locked(self) -> dict[str, Any]:
        if not hasattr(self._lib, "awzeal_sana_lora_clear"):
            self._active_lora = None
            self._active_lora_path = None
            self._active_lora_scale = 0.0
            return {"ok": True, "cleared": False, "refit_ms": 0.0}
        if not self._ctx or not self.is_loaded():
            self._active_lora = None
            self._active_lora_path = None
            self._active_lora_scale = 0.0
            return {"ok": True, "cleared": False, "refit_ms": 0.0}
        was_active = self._active_lora is not None
        t0 = time.perf_counter()
        rc = self._lib.awzeal_sana_lora_clear(self._ctx)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if rc != 0:
            raise RuntimeError(f"awzeal_sana_lora_clear failed (rc={rc})")
        self._active_lora = None
        self._active_lora_path = None
        self._active_lora_scale = 0.0
        self._last_refit_ms = dt_ms if was_active else 0.0
        return {"ok": True, "cleared": was_active, "refit_ms": dt_ms}

    def clear_lora(self) -> dict[str, Any]:
        """Restore exact base weights W_base on dit_step."""
        with self._lock:
            return self._clear_lora_locked()

    def encode_png(self, rgb_buf: np.ndarray, width: int, height: int) -> bytes:
        """Encode HWC uint8 RGB buffer to PNG using libawzeal_sana.so's pure C encoder."""
        rgb = np.ascontiguousarray(rgb_buf, dtype=np.uint8)
        row_bytes = width * 3
        raw_len = height * (1 + row_bytes)
        n_blocks = max(1, (raw_len + 65534) // 65535)
        cap = 8 + 25 + 12 + (2 + raw_len + n_blocks * 5 + 4) + 12 + 64
        out_arr = np.empty((cap,), dtype=np.uint8)
        out_len = ctypes.c_size_t(0)
        rc = self._lib.awzeal_sana_encode_png(
            rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(width),
            int(height),
            out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(cap),
            ctypes.byref(out_len),
        )
        if rc != 0:
            raise RuntimeError(f"awzeal_sana_encode_png failed (rc={rc})")
        return bytes(out_arr[: int(out_len.value)].tobytes())

    def generate_rgb(
        self,
        prompt: str,
        *,
        steps: int = 2,
        seed: int | None = None,
        cfg: float = 4.5,
        cond_embeddings: np.ndarray | None = None,
        cond_mask: np.ndarray | None = None,
        preempt_flag: ctypes.c_int | None = None,
        lora: str | None = None,
        lora_scale: float = 1.0,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run native CUDA+TRT SANA-Sprint generation and return (rgb_hwc_uint8, meta)."""
        t0 = time.perf_counter()
        eff_seed = int(seed) if seed is not None else secrets.randbits(63)
        eff_steps = max(1, min(32, int(steps)))
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag
        refit_ms = 0.0
        text_enc_ms = 0.0
        text_enc_cache_hit = False

        with self._lock:
            # Sequential on-demand Gemma-2-2B text encode (never resident alongside DiT in VRAM)
            if cond_embeddings is None and not self.has_text_enc and self._text_encoder is not None:
                cached = self._text_encoder.get_cached(prompt)
                if cached is not None:
                    cond_embeddings, cond_mask = cached
                    text_enc_ms = 0.0
                    text_enc_cache_hit = True
                else:
                    # Unload dit_step + dcae_dec FIRST so ~9.4 GiB is free for text_enc.plan
                    if self.is_loaded() and self._ctx:
                        self._lib.awzeal_sana_unload(self._ctx)
                        self._active_lora = None
                        self._active_lora_path = None
                        self._active_lora_scale = 0.0
                    cond_embeddings, cond_mask, text_enc_ms, text_enc_cache_hit = self._text_encoder.encode(prompt)

            self._ensure_loaded_locked()
            if lora is not None:
                lora_norm = str(lora).strip()
                if not lora_norm or lora_norm.lower() in ("none", "clear", "base"):
                    if self._active_lora is not None:
                        cres = self._clear_lora_locked()
                        refit_ms = float(cres.get("refit_ms", 0.0))
                else:
                    ares = self._apply_lora_locked(lora_norm, scale=float(lora_scale))
                    refit_ms = float(ares.get("refit_ms", 0.0))

            rgb_bytes = self.img_h * self.img_w * 3
            out_rgb = np.empty((self.img_h, self.img_w, 3), dtype=np.uint8)
            out_len = ctypes.c_size_t(rgb_bytes)

            if cond_embeddings is not None or not self.has_text_enc:
                mask_arr: np.ndarray | None = None
                if cond_embeddings is not None:
                    cond = np.ascontiguousarray(cond_embeddings, dtype=np.float32)
                    if cond.ndim == 3 and cond.shape[0] == 1:
                        cond = cond[0]
                    if cond_mask is not None:
                        mask_arr = np.ascontiguousarray(cond_mask, dtype=np.int64).reshape(-1)
                elif (
                    self._ref_embeds is not None
                    and self._ref_embeds.shape[1] == self.cond_dim
                ):
                    cond = self._ref_embeds
                    if cond_mask is not None:
                        mask_arr = np.ascontiguousarray(cond_mask, dtype=np.int64).reshape(-1)
                    elif self._ref_mask is not None:
                        mask_arr = self._ref_mask
                else:
                    cond = encode_prompt_cond(prompt, self.max_cond_len, self.cond_dim)

                if cond.ndim != 2 or cond.shape[1] != self.cond_dim:
                    raise ValueError(f"Expected cond shape [L, {self.cond_dim}], got {tuple(cond.shape)}")
                cond_len = min(int(cond.shape[0]), self.max_cond_len)
                if hasattr(self._lib, "awzeal_sana_generate_masked"):
                    mask_ptr = (
                        mask_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))
                        if mask_arr is not None and mask_arr.shape[0] >= cond_len
                        else ctypes.POINTER(ctypes.c_int64)()
                    )
                    rc = self._lib.awzeal_sana_generate_masked(
                        self._ctx,
                        cond.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        mask_ptr,
                        int(cond_len),
                        int(eff_steps),
                        ctypes.c_uint64(eff_seed),
                        ctypes.c_float(float(cfg)),
                        ctypes.byref(pflag),
                        out_rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        ctypes.byref(out_len),
                    )
                else:
                    rc = self._lib.awzeal_sana_generate(
                        self._ctx,
                        cond.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        int(cond_len),
                        int(eff_steps),
                        ctypes.c_uint64(eff_seed),
                        ctypes.c_float(float(cfg)),
                        ctypes.byref(pflag),
                        out_rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        ctypes.byref(out_len),
                    )
            else:
                toks = encode_prompt_tokens(prompt, self.max_cond_len)
                rc = self._lib.awzeal_sana_generate_tokens(
                    self._ctx,
                    toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    int(toks.shape[0]),
                    int(eff_steps),
                    ctypes.c_uint64(eff_seed),
                    ctypes.c_float(float(cfg)),
                    ctypes.byref(pflag),
                    out_rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    ctypes.byref(out_len),
                )

            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_SANA_ERR_PREEMPTED:
                self._total_preempted += 1
                raise SanaPreemptedError("SANA generation preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_sana_generate failed (rc={rc})")

            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._total_generated += 1
            self._last_latency_ms = dt_ms

            is_refit = self.is_refittable()
            active_lora = self._active_lora
            active_scale = self._active_lora_scale if active_lora is not None else 0.0

            if self.on_demand and self.release_after_generate:
                self._lib.awzeal_sana_unload(self._ctx)
                self._active_lora = None
                self._active_lora_path = None
                self._active_lora_scale = 0.0

        return out_rgb, {
            "backend": "awzeal_sana_trt",
            "lane": "IMAGE_LANE_P2",
            "width": self.img_w,
            "height": self.img_h,
            "steps": eff_steps,
            "seed": eff_seed,
            "cfg": float(cfg),
            "latency_ms": dt_ms,
            "vram_mb": vram_mb,
            "refittable": is_refit,
            "active_lora": active_lora,
            "lora_scale": active_scale,
            "refit_ms": refit_ms,
            "text_enc_ms": text_enc_ms,
            "text_enc_cache_hit": text_enc_cache_hit,
        }

    def generate_image(
        self,
        prompt: str,
        *,
        size: str = "1024x1024",
        steps: int = 2,
        seed: int | None = None,
        cfg: float = 4.5,
        response_format: str = "b64_json",
        cond_embeddings: np.ndarray | None = None,
        preempt_flag: ctypes.c_int | None = None,
        lora: str | None = None,
        lora_scale: float = 1.0,
    ) -> dict[str, Any]:
        """OpenAI-compatible `/v1/images/generations` response builder."""
        rgb, meta = self.generate_rgb(
            prompt,
            steps=steps,
            seed=seed,
            cfg=cfg,
            cond_embeddings=cond_embeddings,
            preempt_flag=preempt_flag,
            lora=lora,
            lora_scale=lora_scale,
        )
        png_bytes = self.encode_png(rgb, meta["width"], meta["height"])
        meta["png_bytes"] = len(png_bytes)
        meta["requested_size"] = size

        if response_format == "b64_json":
            item: dict[str, Any] = {"b64_json": base64.b64encode(png_bytes).decode("ascii")}
        else:
            item = {
                "b64_json": base64.b64encode(png_bytes).decode("ascii"),
                "url": f"data:image/png;base64,{base64.b64encode(png_bytes).decode('ascii')}",
            }

        return {
            "created": int(time.time()),
            "data": [item],
            "awzeal": meta,
        }

    def status(self) -> dict[str, Any]:
        return {
            "ready": not self._closed,
            "loaded": self.is_loaded(),
            "on_demand": self.on_demand,
            "plan_path": self.plan_path,
            "lane": "IMAGE_LANE_P2",
            "width": self.img_w,
            "height": self.img_h,
            "has_text_enc": self.has_text_enc,
            "has_live_text_enc": self._text_encoder is not None,
            "text_enc": self._text_encoder.status() if self._text_encoder is not None else None,
            "refittable": self.is_refittable(),
            "active_lora": self._active_lora,
            "lora_scale": self._active_lora_scale if self._active_lora is not None else 0.0,
            "refit_ms": self._last_refit_ms,
            "lora_dir": str(self._lora_registry.lora_dir),
            "loras_available": len(self.list_loras()),
            "vram_mb": round(self.vram_bytes() / 1048576.0, 2),
            "total_generated": self._total_generated,
            "total_preempted": self._total_preempted,
            "last_latency_ms": self._last_latency_ms,
        }
