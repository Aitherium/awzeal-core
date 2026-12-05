#!/usr/bin/env python3
"""awzeal_codec_engine — Plane 1 Native CUDA + TensorRT 10.13 Neural Audio/Video
Codec Engine (`CODEC_LANE_P2`).

Wraps `/opt/awzeal/out-bonsai/libawzeal_codec.so` (single mmap'd `"AWCD"` v1
`.plan` bundle: TensorRT 10.13 `enc_net` + `dec_net` + VRAM-resident RVQ
codebooks + fused CUDA RVQ nearest-codebook quantization & dequantization
kernels for Mimi/EnCodec-class 10-50x compression over Tailscale/`a30.link`).

Features:
  - Zero PyTorch, zero onnxruntime at inference time.
  - Compact neural token streams `uint16[n_codebooks, T]` + bit-packed wire
    transport + compression ratio & bitrate statistics.
  - `CODEC_LANE_P2` priority lane with atomic P0 preemption (`preempt()`).
  - `--on-demand` instant VRAM release (`unload()` -> 0 MiB VRAM when idle).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_CODEC_LIB = "/opt/awzeal/out-bonsai/libawzeal_codec.so"
DEFAULT_CODEC_PLAN = "/opt/awzeal/out-bonsai/codec-selftest-sm120.plan"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"

AWCD_MAGIC = 0x44435741  # "AWCD" little-endian
AWCD_VERSION = 1
AWCD_HEADER_SIZE = 128
AWCD_HEADER_FMT = "<IIQQQQQQIIIIIIIIIIIf24s"
assert struct.calcsize(AWCD_HEADER_FMT) == AWCD_HEADER_SIZE

AWCD_MODALITY_AUDIO = 0
AWCD_MODALITY_VIDEO = 1
AWCD_MODALITY_AV_HYBRID = 2

MODALITY_NAMES: dict[int, str] = {
    AWCD_MODALITY_AUDIO: "audio",
    AWCD_MODALITY_VIDEO: "video",
    AWCD_MODALITY_AV_HYBRID: "av_hybrid",
}

CODEC_LANE_P2 = 2
AWZEAL_CODEC_ERR_PREEMPTED = -100


class CodecPreemptedError(RuntimeError):
    """Raised when P0 interactive voice/LLM preempts an in-flight P2 codec task."""


class CodecInsufficientVRAMError(RuntimeError):
    """Raised when free GPU VRAM is below the safety floor."""


def _preload_trt_libs() -> None:
    """Ensure libnvinfer.so.10 is loaded with RTLD_GLOBAL before loading libawzeal_codec.so."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    lib_p = trt_dir / "libnvinfer.so.10"
    if lib_p.is_file():
        try:
            ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _bind_codec_lib(lib_path: str | Path) -> ctypes.CDLL:
    _preload_trt_libs()
    lib = ctypes.CDLL(str(lib_path))

    lib.awzeal_codec_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_codec_load.restype = ctypes.c_void_p

    lib.awzeal_codec_reload.argtypes = [ctypes.c_void_p]
    lib.awzeal_codec_reload.restype = ctypes.c_int

    lib.awzeal_codec_is_loaded.argtypes = [ctypes.c_void_p]
    lib.awzeal_codec_is_loaded.restype = ctypes.c_int

    lib.awzeal_codec_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.awzeal_codec_vram_bytes.restype = ctypes.c_size_t

    lib.awzeal_codec_get_info.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.awzeal_codec_get_info.restype = ctypes.c_int

    lib.awzeal_codec_encode.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.awzeal_codec_encode.restype = ctypes.c_int

    lib.awzeal_codec_decode.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.awzeal_codec_decode.restype = ctypes.c_int

    lib.awzeal_codec_roundtrip.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.awzeal_codec_roundtrip.restype = ctypes.c_int

    lib.awzeal_codec_unload.argtypes = [ctypes.c_void_p]
    lib.awzeal_codec_unload.restype = None

    lib.awzeal_codec_close.argtypes = [ctypes.c_void_p]
    lib.awzeal_codec_close.restype = None

    if hasattr(lib, "awzeal_codec_build_selftest_plan"):
        lib.awzeal_codec_build_selftest_plan.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.awzeal_codec_build_selftest_plan.restype = ctypes.c_int

    return lib


def pack_tokens(tokens: np.ndarray, bits_per_code: int = 8) -> bytes:
    """Bit-pack uint16[K, T] neural tokens into a compact wire bitstream for Tailscale/a30.link."""
    arr = np.asarray(tokens, dtype=np.uint16).reshape(-1)
    bits = int(bits_per_code)
    if bits <= 0 or bits > 16:
        raise ValueError(f"bits_per_code must be in 1..16, got {bits}")
    if bits == 8:
        return arr.astype(np.uint8).tobytes()
    if bits == 16:
        return arr.astype("<u2").tobytes()
    mask = (1 << bits) - 1
    out = bytearray()
    acc = 0
    acc_bits = 0
    for val in arr.tolist():
        acc |= (int(val) & mask) << acc_bits
        acc_bits += bits
        while acc_bits >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            acc_bits -= 8
    if acc_bits > 0:
        out.append(acc & 0xFF)
    return bytes(out)


def unpack_tokens(data: bytes, n_codebooks: int, num_frames: int, bits_per_code: int = 8) -> np.ndarray:
    """Unpack a compact wire bitstream back into uint16[n_codebooks, num_frames]."""
    total = int(n_codebooks) * int(num_frames)
    bits = int(bits_per_code)
    if bits <= 0 or bits > 16:
        raise ValueError(f"bits_per_code must be in 1..16, got {bits}")
    if bits == 8:
        arr = np.frombuffer(data, dtype=np.uint8, count=total).astype(np.uint16)
        return arr.reshape(int(n_codebooks), int(num_frames))
    if bits == 16:
        arr = np.frombuffer(data, dtype="<u2", count=total).astype(np.uint16)
        return arr.reshape(int(n_codebooks), int(num_frames))
    mask = (1 << bits) - 1
    out = np.empty(total, dtype=np.uint16)
    acc = 0
    acc_bits = 0
    byte_idx = 0
    n_bytes = len(data)
    for i in range(total):
        while acc_bits < bits:
            if byte_idx >= n_bytes:
                raise ValueError("Truncated neural token bitstream")
            acc |= data[byte_idx] << acc_bits
            byte_idx += 1
            acc_bits += 8
        out[i] = acc & mask
        acc >>= bits
        acc_bits -= bits
    return out.reshape(int(n_codebooks), int(num_frames))


def _coerce_signal_2d(signal: Any, expected_channels: int) -> np.ndarray:
    """Coerce 1D [S] or 2D [C, S] input into contiguous float32 [C, S]."""
    arr = np.asarray(signal, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D [S] or 2D [C, S] signal, got shape {tuple(arr.shape)}")
    if arr.shape[0] != expected_channels:
        raise ValueError(f"Expected {expected_channels} channels, got {arr.shape[0]}")
    if arr.shape[1] <= 0:
        raise ValueError("Signal cannot be empty")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _coerce_tokens_2d(tokens: Any, max_codebooks: int) -> np.ndarray:
    """Coerce 1D [T] or 2D [K, T] token stream into contiguous uint16 [K, T]."""
    arr = np.asarray(tokens, dtype=np.uint16)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D uint16[K, T] tokens, got shape {tuple(arr.shape)}")
    if arr.shape[0] <= 0 or arr.shape[0] > max_codebooks:
        raise ValueError(f"Token codebooks K={arr.shape[0]} out of range 1..{max_codebooks}")
    if arr.shape[1] <= 0:
        raise ValueError("Token stream cannot be empty")
    return np.ascontiguousarray(arr, dtype=np.uint16)


class AwzealCodecEngine:
    """Plane 1 Native CUDA + TensorRT 10.13 Neural Audio/Video Codec (`CODEC_LANE_P2`)."""

    def __init__(
        self,
        plan_path: str | Path,
        lib_path: str | Path = DEFAULT_CODEC_LIB,
        *,
        device_id: int = 0,
        on_demand: bool = True,
        idle_unload_s: float = 60.0,
        release_after_call: bool = False,
    ) -> None:
        self.plan_path = str(plan_path)
        self.lib_path = str(lib_path)
        self.device_id = int(device_id)
        self.on_demand = bool(on_demand)
        self.idle_unload_s = max(0.0, float(idle_unload_s))
        self.release_after_call = bool(release_after_call)

        if not Path(self.plan_path).is_file():
            raise FileNotFoundError(f"AWCD .plan not found: {self.plan_path}")
        if not Path(self.lib_path).is_file():
            raise FileNotFoundError(f"libawzeal_codec.so not found: {self.lib_path}")

        self._lib = _bind_codec_lib(self.lib_path)
        self._ctx: int | None = None
        self._lock = threading.Lock()
        self._preempt_flag = ctypes.c_int(0)

        self.modality = AWCD_MODALITY_AUDIO
        self.in_channels = 1
        self.sample_rate = 24000
        self.frame_samples = 2048
        self.hop_size = 64
        self.latent_dim = 32
        self.max_frames = 32
        self.n_codebooks = 4
        self.codebook_size = 256
        self.bits_per_code = 8
        self._peek_awcd_header()

        self._last_used = 0.0
        self._total_encodes = 0
        self._total_decodes = 0
        self._total_roundtrips = 0
        self._total_preempted = 0
        self._last_latency_ms = 0.0
        self._closed = False

        if not self.on_demand:
            with self._lock:
                self._ensure_loaded_locked()

    def _peek_awcd_header(self) -> None:
        """Read 128-byte AWCD header without touching GPU VRAM."""
        try:
            with open(self.plan_path, "rb") as fp:
                raw = fp.read(AWCD_HEADER_SIZE)
            if len(raw) < AWCD_HEADER_SIZE:
                return
            (
                magic,
                _ver,
                _enc_off,
                _enc_sz,
                _dec_off,
                _dec_sz,
                _cb_off,
                _cb_sz,
                modality,
                in_channels,
                sample_rate,
                frame_samples,
                hop_size,
                latent_dim,
                max_frames,
                n_codebooks,
                codebook_size,
                bits_per_code,
                _flags,
                _scale,
                _res,
            ) = struct.unpack(AWCD_HEADER_FMT, raw)
            if magic == AWCD_MAGIC:
                self.modality = int(modality)
                self.in_channels = int(in_channels)
                self.sample_rate = int(sample_rate)
                self.frame_samples = int(frame_samples)
                self.hop_size = int(hop_size)
                self.latent_dim = int(latent_dim)
                self.max_frames = int(max_frames)
                self.n_codebooks = int(n_codebooks)
                self.codebook_size = int(codebook_size)
                self.bits_per_code = int(bits_per_code)
        except Exception:
            pass

    def _query_info_locked(self) -> None:
        if not self._ctx:
            return
        mod = ctypes.c_int(0)
        ch = ctypes.c_int(0)
        sr = ctypes.c_int(0)
        fs = ctypes.c_int(0)
        hop = ctypes.c_int(0)
        ld = ctypes.c_int(0)
        mf = ctypes.c_int(0)
        nc = ctypes.c_int(0)
        cs = ctypes.c_int(0)
        bpc = ctypes.c_int(0)
        rc = self._lib.awzeal_codec_get_info(
            self._ctx,
            ctypes.byref(mod),
            ctypes.byref(ch),
            ctypes.byref(sr),
            ctypes.byref(fs),
            ctypes.byref(hop),
            ctypes.byref(ld),
            ctypes.byref(mf),
            ctypes.byref(nc),
            ctypes.byref(cs),
            ctypes.byref(bpc),
        )
        if rc == 0:
            self.modality = int(mod.value)
            self.in_channels = int(ch.value)
            self.sample_rate = int(sr.value)
            self.frame_samples = int(fs.value)
            self.hop_size = int(hop.value)
            self.latent_dim = int(ld.value)
            self.max_frames = int(mf.value)
            self.n_codebooks = int(nc.value)
            self.codebook_size = int(cs.value)
            self.bits_per_code = int(bpc.value)

    def _ensure_loaded_locked(self) -> None:
        if self._closed:
            raise RuntimeError("AwzealCodecEngine is closed")
        if self._ctx is None:
            ctx = self._lib.awzeal_codec_load(self.plan_path.encode("utf-8"), self.device_id)
            if not ctx:
                raise RuntimeError(f"awzeal_codec_load failed for {self.plan_path}")
            self._ctx = int(ctx)
            self._query_info_locked()
        elif not self._lib.awzeal_codec_is_loaded(self._ctx):
            rc = self._lib.awzeal_codec_reload(self._ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_codec_reload failed (rc={rc})")
            self._query_info_locked()

    @property
    def modality_name(self) -> str:
        return MODALITY_NAMES.get(self.modality, f"modality_{self.modality}")

    def preempt(self) -> None:
        """Signal atomic P0 preemption to abort an in-flight P2 codec job."""
        self._preempt_flag.value = 1

    def clear_preempt(self) -> None:
        self._preempt_flag.value = 0

    def is_loaded(self) -> bool:
        return bool(self._ctx and self._lib.awzeal_codec_is_loaded(self._ctx))

    def vram_bytes(self) -> int:
        if not self._ctx:
            return 0
        return int(self._lib.awzeal_codec_vram_bytes(self._ctx))

    def unload(self) -> None:
        """Release all GPU VRAM immediately (0 MiB idle) while keeping mmap ready."""
        with self._lock:
            if self._ctx:
                self._lib.awzeal_codec_unload(self._ctx)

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
                self._lib.awzeal_codec_close(self._ctx)
                self._ctx = None

    def _compression_stats(self, num_samples: int, num_frames: int, active_k: int) -> dict[str, Any]:
        raw_f32_bytes = self.in_channels * num_samples * 4
        raw_pcm16_bytes = self.in_channels * num_samples * 2
        token_u16_bytes = active_k * num_frames * 2
        packed_bits = active_k * num_frames * self.bits_per_code
        packed_bitstream_bytes = (packed_bits + 7) // 8
        duration_s = (num_samples / float(self.sample_rate)) if self.sample_rate > 0 else 0.0
        bitrate_kbps = ((packed_bits / duration_s) / 1000.0) if duration_s > 0.0 else 0.0
        return {
            "raw_f32_bytes": raw_f32_bytes,
            "raw_pcm16_bytes": raw_pcm16_bytes,
            "token_u16_bytes": token_u16_bytes,
            "packed_bitstream_bytes": packed_bitstream_bytes,
            "compression_ratio_f32": round(raw_f32_bytes / max(1, token_u16_bytes), 3),
            "compression_ratio_pcm16": round(raw_pcm16_bytes / max(1, token_u16_bytes), 3),
            "bitstream_ratio_f32": round(raw_f32_bytes / max(1, packed_bitstream_bytes), 3),
            "bitstream_ratio_pcm16": round(raw_pcm16_bytes / max(1, packed_bitstream_bytes), 3),
            "bitrate_kbps": round(bitrate_kbps, 3),
        }

    def encode(
        self,
        signal: Any,
        *,
        active_codebooks: int = 0,
        pack_bitstream: bool = False,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Encode signal [C, S] -> compact neural token stream uint16[K, T]."""
        arr = _coerce_signal_2d(signal, self.in_channels)
        num_samples = int(arr.shape[1])
        if num_samples > self.frame_samples or (num_samples % self.hop_size) != 0:
            raise ValueError(
                f"num_samples={num_samples} must be a multiple of hop_size={self.hop_size} "
                f"and <= frame_samples={self.frame_samples}"
            )
        num_frames = num_samples // self.hop_size
        eff_k = int(active_codebooks) if active_codebooks > 0 else self.n_codebooks
        if eff_k <= 0 or eff_k > self.n_codebooks:
            raise ValueError(f"active_codebooks={eff_k} out of range 1..{self.n_codebooks}")

        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag
        out_tokens = np.empty((eff_k, num_frames), dtype=np.uint16)
        out_t = ctypes.c_int(0)

        t0 = time.perf_counter()
        with self._lock:
            self._ensure_loaded_locked()
            t_exec0 = time.perf_counter()
            rc = self._lib.awzeal_codec_encode(
                self._ctx,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                num_samples,
                eff_k,
                ctypes.byref(pflag),
                out_tokens.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ctypes.byref(out_t),
            )
            exec_ms = (time.perf_counter() - t_exec0) * 1000.0
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_CODEC_ERR_PREEMPTED:
                self._total_preempted += 1
                raise CodecPreemptedError("Codec encode preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_codec_encode failed (rc={rc})")

            self._total_encodes += 1
            self._last_latency_ms = round(exec_ms, 3)

            if self.on_demand and self.release_after_call:
                self._lib.awzeal_codec_unload(self._ctx)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        res: dict[str, Any] = {
            "tokens": out_tokens,
            "num_frames": int(out_t.value),
            "compression": self._compression_stats(num_samples, int(out_t.value), eff_k),
            "awzeal": {
                "backend": "awzeal_codec_trt",
                "lane": "CODEC_LANE_P2",
                "modality": self.modality_name,
                "num_samples": num_samples,
                "num_frames": int(out_t.value),
                "active_codebooks": eff_k,
                "latency_ms": round(exec_ms, 3),
                "total_ms": total_ms,
                "vram_mb": vram_mb,
            },
        }
        if pack_bitstream:
            res["bitstream"] = pack_tokens(out_tokens, self.bits_per_code)
        return res

    def decode(
        self,
        tokens: Any,
        *,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Decode neural token stream uint16[K, T] -> reconstructed signal float32[C, S]."""
        tok = _coerce_tokens_2d(tokens, self.n_codebooks)
        eff_k, num_frames = int(tok.shape[0]), int(tok.shape[1])
        if num_frames > self.max_frames:
            raise ValueError(f"num_frames={num_frames} exceeds max_frames={self.max_frames}")

        num_samples = num_frames * self.hop_size
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag
        out_sig = np.empty((self.in_channels, num_samples), dtype=np.float32)
        out_s = ctypes.c_int(0)

        t0 = time.perf_counter()
        with self._lock:
            self._ensure_loaded_locked()
            t_exec0 = time.perf_counter()
            rc = self._lib.awzeal_codec_decode(
                self._ctx,
                tok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                num_frames,
                eff_k,
                ctypes.byref(pflag),
                out_sig.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(out_s),
            )
            exec_ms = (time.perf_counter() - t_exec0) * 1000.0
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_CODEC_ERR_PREEMPTED:
                self._total_preempted += 1
                raise CodecPreemptedError("Codec decode preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_codec_decode failed (rc={rc})")

            self._total_decodes += 1
            self._last_latency_ms = round(exec_ms, 3)

            if self.on_demand and self.release_after_call:
                self._lib.awzeal_codec_unload(self._ctx)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "signal": out_sig,
            "num_samples": int(out_s.value),
            "awzeal": {
                "backend": "awzeal_codec_trt",
                "lane": "CODEC_LANE_P2",
                "modality": self.modality_name,
                "num_frames": num_frames,
                "num_samples": int(out_s.value),
                "active_codebooks": eff_k,
                "latency_ms": round(exec_ms, 3),
                "total_ms": total_ms,
                "vram_mb": vram_mb,
            },
        }

    def roundtrip(
        self,
        signal: Any,
        *,
        active_codebooks: int = 0,
        pack_bitstream: bool = False,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Full zero-host-roundtrip VRAM encode -> RVQ quantize -> RVQ dequantize -> decode."""
        arr = _coerce_signal_2d(signal, self.in_channels)
        num_samples = int(arr.shape[1])
        if num_samples > self.frame_samples or (num_samples % self.hop_size) != 0:
            raise ValueError(
                f"num_samples={num_samples} must be a multiple of hop_size={self.hop_size} "
                f"and <= frame_samples={self.frame_samples}"
            )
        num_frames = num_samples // self.hop_size
        eff_k = int(active_codebooks) if active_codebooks > 0 else self.n_codebooks
        if eff_k <= 0 or eff_k > self.n_codebooks:
            raise ValueError(f"active_codebooks={eff_k} out of range 1..{self.n_codebooks}")

        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag
        out_tokens = np.empty((eff_k, num_frames), dtype=np.uint16)
        out_sig = np.empty((self.in_channels, num_samples), dtype=np.float32)
        out_t = ctypes.c_int(0)

        t0 = time.perf_counter()
        with self._lock:
            self._ensure_loaded_locked()
            t_exec0 = time.perf_counter()
            rc = self._lib.awzeal_codec_roundtrip(
                self._ctx,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                num_samples,
                eff_k,
                ctypes.byref(pflag),
                out_tokens.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                out_sig.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(out_t),
            )
            exec_ms = (time.perf_counter() - t_exec0) * 1000.0
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_CODEC_ERR_PREEMPTED:
                self._total_preempted += 1
                raise CodecPreemptedError("Codec roundtrip preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_codec_roundtrip failed (rc={rc})")

            self._total_roundtrips += 1
            self._last_latency_ms = round(exec_ms, 3)

            if self.on_demand and self.release_after_call:
                self._lib.awzeal_codec_unload(self._ctx)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        diff = arr - out_sig
        mse = float(np.mean(diff * diff))
        sig_pow = float(np.mean(arr * arr))
        snr_db = float(10.0 * math.log10((sig_pow + 1e-12) / (mse + 1e-12)))

        res: dict[str, Any] = {
            "tokens": out_tokens,
            "signal": out_sig,
            "num_frames": int(out_t.value),
            "mse": round(mse, 6),
            "snr_db": round(snr_db, 3),
            "compression": self._compression_stats(num_samples, int(out_t.value), eff_k),
            "awzeal": {
                "backend": "awzeal_codec_trt",
                "lane": "CODEC_LANE_P2",
                "modality": self.modality_name,
                "num_samples": num_samples,
                "num_frames": int(out_t.value),
                "active_codebooks": eff_k,
                "latency_ms": round(exec_ms, 3),
                "total_ms": total_ms,
                "vram_mb": vram_mb,
            },
        }
        if pack_bitstream:
            res["bitstream"] = pack_tokens(out_tokens, self.bits_per_code)
        return res

    def status(self) -> dict[str, Any]:
        return {
            "plan_path": self.plan_path,
            "lib_path": self.lib_path,
            "device_id": self.device_id,
            "lane": "CODEC_LANE_P2",
            "modality": self.modality_name,
            "loaded": self.is_loaded(),
            "on_demand": self.on_demand,
            "vram_bytes": self.vram_bytes(),
            "vram_mb": round(self.vram_bytes() / 1048576.0, 2),
            "in_channels": self.in_channels,
            "sample_rate": self.sample_rate,
            "frame_samples": self.frame_samples,
            "hop_size": self.hop_size,
            "latent_dim": self.latent_dim,
            "max_frames": self.max_frames,
            "n_codebooks": self.n_codebooks,
            "codebook_size": self.codebook_size,
            "bits_per_code": self.bits_per_code,
            "total_encodes": self._total_encodes,
            "total_decodes": self._total_decodes,
            "total_roundtrips": self._total_roundtrips,
            "total_preempted": self._total_preempted,
            "last_latency_ms": self._last_latency_ms,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="AwzealCodecEngine CLI smoke benchmark")
    ap.add_argument("--plan", default=DEFAULT_CODEC_PLAN, help="Path to AWCD v1 .plan bundle")
    ap.add_argument("--lib", default=DEFAULT_CODEC_LIB, help="Path to libawzeal_codec.so")
    ap.add_argument("--on-demand", action="store_true", default=False, help="Enable on-demand 0 MiB idle VRAM")
    ap.add_argument("--iters", type=int, default=20, help="Benchmark iterations")
    args = ap.parse_args()

    eng = AwzealCodecEngine(args.plan, lib_path=args.lib, on_demand=args.on_demand)
    try:
        t = np.linspace(0.0, eng.frame_samples / float(eng.sample_rate), eng.frame_samples, dtype=np.float32)
        sig = (0.5 * np.sin(2.0 * np.pi * 440.0 * t) + 0.25 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)
        sig = np.tile(sig[None, :], (eng.in_channels, 1))
        eng.roundtrip(sig)  # warmup
        lats = []
        res = None
        for _ in range(max(1, args.iters)):
            res = eng.roundtrip(sig)
            lats.append(res["awzeal"]["latency_ms"])
        summary = {
            "status": eng.status(),
            "median_roundtrip_ms": round(float(np.median(lats)), 3),
            "min_roundtrip_ms": round(float(np.min(lats)), 3),
            "compression": res["compression"] if res else {},
        }
        if args.on_demand:
            eng.unload()
            summary["vram_after_unload_bytes"] = eng.vram_bytes()
        print(json.dumps(summary, indent=2))
    finally:
        eng.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
