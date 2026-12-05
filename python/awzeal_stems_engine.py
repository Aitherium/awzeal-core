#!/usr/bin/env python3
"""awzeal_stems_engine — Plane 1 Native CUDA + TensorRT 10.13 4-Stem Audio Separation
(vocals, drums, bass, other) + 48 kHz Foley/SFX-Out Engine.

Wraps `/opt/awzeal/out-bonsai/libawzeal_stems.so` (single mmap'd `"AWST"` v1 `.plan`
bundle: `sep_net` + `sfx_dit` + `sfx_vae` + CUDA float-to-PCM16 stereo kernel +
pure-C 44-byte RIFF/WAVE encoder).

Features:
  - Zero PyTorch, zero onnxruntime, zero soundfile/scipy at inference time.
  - `STEMS_LANE_P2` priority lane with atomic P0 preemption flag (`preempt()`)
    checked at every separation chunk and every SFX DiT step.
  - `--on-demand` instant VRAM release (`unload()` -> 0 MiB VRAM when idle).
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import json
import os
import secrets
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_STEMS_LIB = "/opt/awzeal/out-bonsai/libawzeal_stems.so"
DEFAULT_STEMS_PLAN = "/opt/awzeal/out-bonsai/stems-selftest-sm120.plan"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"

AWST_MAGIC = 0x54535741  # "AWST" little-endian
AWST_VERSION = 1
AWST_HEADER_SIZE = 128
AWST_HEADER_FMT = "<IIQQQQQQIIIIIIIIII32s"

STEMS_LANE_P2 = 2
AWZEAL_STEMS_ERR_PREEMPTED = -100
STEM_NAMES: tuple[str, str, str, str] = ("vocals", "drums", "bass", "other")


class StemsPreemptedError(RuntimeError):
    """Raised when P0 interactive voice/LLM preempts an in-flight P2 stems/SFX task."""


class StemsInsufficientVRAMError(RuntimeError):
    """Raised when free GPU VRAM is below the safety floor."""


def _preload_trt_libs() -> None:
    """Ensure libnvinfer.so.10 is loaded with RTLD_GLOBAL before loading libawzeal_stems.so."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    for name in ("libnvinfer.so.10", "libnvinfer_builder_resource.so.10"):
        lib_p = trt_dir / name
        if lib_p.is_file():
            try:
                ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


def _bind_stems_lib(lib_path: str | Path) -> ctypes.CDLL:
    _preload_trt_libs()
    lib = ctypes.CDLL(str(lib_path))

    lib.awzeal_stems_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_stems_load.restype = ctypes.c_void_p

    lib.awzeal_stems_reload.argtypes = [ctypes.c_void_p]
    lib.awzeal_stems_reload.restype = ctypes.c_int

    lib.awzeal_stems_is_loaded.argtypes = [ctypes.c_void_p]
    lib.awzeal_stems_is_loaded.restype = ctypes.c_int

    lib.awzeal_stems_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.awzeal_stems_vram_bytes.restype = ctypes.c_size_t

    lib.awzeal_stems_get_info.argtypes = [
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
    lib.awzeal_stems_get_info.restype = ctypes.c_int

    lib.awzeal_stems_unload.argtypes = [ctypes.c_void_p]
    lib.awzeal_stems_unload.restype = None

    lib.awzeal_stems_close.argtypes = [ctypes.c_void_p]
    lib.awzeal_stems_close.restype = None

    lib.awzeal_stems_encode_wav.argtypes = [
        ctypes.POINTER(ctypes.c_int16),
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.awzeal_stems_encode_wav.restype = ctypes.c_int

    lib.awzeal_stems_float_to_pcm16_gpu.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int16),
        ctypes.c_int,
    ]
    lib.awzeal_stems_float_to_pcm16_gpu.restype = ctypes.c_int

    lib.awzeal_stems_separate_pcm16.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int16),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.awzeal_stems_separate_pcm16.restype = ctypes.c_int

    lib.awzeal_stems_separate_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.awzeal_stems_separate_f32.restype = ctypes.c_int

    lib.awzeal_stems_generate_sfx.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.awzeal_stems_generate_sfx.restype = ctypes.c_int

    lib.awzeal_stems_build_selftest_plan.argtypes = [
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
    lib.awzeal_stems_build_selftest_plan.restype = ctypes.c_int

    return lib


def encode_sfx_cond(prompt: str, max_len: int, cond_dim: int) -> np.ndarray:
    """Deterministic zero-dependency prompt -> float32 conditioning tensor [L, cond_dim]."""
    words = (prompt or "").strip().split()
    if not words:
        words = ["foley", "ambient"]
    toks: list[int] = []
    for w in words[: max(1, max_len)]:
        h = int.from_bytes(hashlib.blake2b(w.encode("utf-8"), digest_size=4).digest(), "little")
        toks.append((h % 31999) + 1)
    L = len(toks)
    out = np.empty((L, cond_dim), dtype=np.float32)
    for i, tid in enumerate(toks):
        rng = np.random.default_rng(int(tid) ^ (i * 0x9E3779B9))
        out[i] = rng.standard_normal(cond_dim, dtype=np.float32) * 0.35
    return np.ascontiguousarray(out, dtype=np.float32)


def parse_wav_pcm16(wav_bytes: bytes) -> tuple[np.ndarray, int, int]:
    """Minimal stdlib RIFF/WAVE PCM16 parser -> (pcm16[samples, channels], sample_rate, channels)."""
    if len(wav_bytes) < 44 or wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        raise ValueError("Invalid RIFF/WAVE header")
    pos = 12
    sample_rate = 0
    channels = 0
    bits_per_sample = 0
    audio_fmt = 0
    data_payload: bytes | None = None

    while pos + 8 <= len(wav_bytes):
        cid = wav_bytes[pos : pos + 4]
        csz = struct.unpack("<I", wav_bytes[pos + 4 : pos + 8])[0]
        body = wav_bytes[pos + 8 : pos + 8 + csz]
        if cid == b"fmt " and len(body) >= 16:
            audio_fmt, channels, sample_rate, _br, _ba, bits_per_sample = struct.unpack("<HHIIHH", body[:16])
        elif cid == b"data":
            data_payload = body
            break
        pos += 8 + csz + (csz & 1)

    if audio_fmt != 1 or bits_per_sample != 16 or channels <= 0 or sample_rate <= 0 or data_payload is None:
        raise ValueError(
            f"Unsupported WAV format (fmt={audio_fmt}, bits={bits_per_sample}, ch={channels}, sr={sample_rate})"
        )

    n_samples = len(data_payload) // (channels * 2)
    pcm = np.frombuffer(data_payload[: n_samples * channels * 2], dtype="<i2").reshape(n_samples, channels)
    return np.ascontiguousarray(pcm, dtype=np.int16), int(sample_rate), int(channels)


class AwzealStemsEngine:
    """Plane 1 Native CUDA + TensorRT 10.13 4-Stem Separation + 48 kHz Foley/SFX Engine (STEMS_LANE_P2)."""

    def __init__(
        self,
        plan_path: str | Path,
        lib_path: str | Path = DEFAULT_STEMS_LIB,
        *,
        device_id: int = 0,
        on_demand: bool = True,
        idle_unload_s: float = 60.0,
        release_after_run: bool = False,
    ) -> None:
        self.plan_path = str(plan_path)
        self.lib_path = str(lib_path)
        self.device_id = int(device_id)
        self.on_demand = bool(on_demand)
        self.idle_unload_s = max(0.0, float(idle_unload_s))
        self.release_after_run = bool(release_after_run)

        if not Path(self.plan_path).is_file():
            raise FileNotFoundError(f"AWST .plan not found: {self.plan_path}")
        if not Path(self.lib_path).is_file():
            raise FileNotFoundError(f"libawzeal_stems.so not found: {self.lib_path}")

        self._lib = _bind_stems_lib(self.lib_path)
        self._ctx: int | None = None
        self._lock = threading.Lock()
        self._preempt_flag = ctypes.c_int(0)
        self._closed = False

        self.sample_rate = 48000
        self.audio_channels = 2
        self.num_stems = 4
        self.sep_chunk_samples = 48000
        self.sfx_latent_ch = 64
        self.sfx_latent_rate = 25
        self.sfx_max_frames = 250
        self.sfx_cond_dim = 512
        self.sfx_max_cond_len = 64
        self.sfx_default_steps = 8
        self._peek_awst_header()

        self._last_used = 0.0
        self._total_separations = 0
        self._total_sfx = 0
        self._total_preempted = 0
        self._last_sep_ms = 0.0
        self._last_sfx_ms = 0.0

        if not self.on_demand:
            with self._lock:
                self._ensure_loaded_locked()

    def _peek_awst_header(self) -> None:
        with open(self.plan_path, "rb") as fp:
            raw = fp.read(AWST_HEADER_SIZE)
        if len(raw) < AWST_HEADER_SIZE:
            return
        (
            magic,
            version,
            _sep_off,
            _sep_sz,
            _dit_off,
            _dit_sz,
            _vae_off,
            _vae_sz,
            sr,
            ch,
            nst,
            chunk,
            lch,
            lrate,
            max_fr,
            cdim,
            max_clen,
            dsteps,
            _res,
        ) = struct.unpack(AWST_HEADER_FMT, raw)
        if magic == AWST_MAGIC and version == AWST_VERSION:
            self.sample_rate = int(sr)
            self.audio_channels = int(ch)
            self.num_stems = int(nst)
            self.sep_chunk_samples = int(chunk)
            self.sfx_latent_ch = int(lch)
            self.sfx_latent_rate = int(lrate)
            self.sfx_max_frames = int(max_fr)
            self.sfx_cond_dim = int(cdim)
            self.sfx_max_cond_len = int(max_clen)
            self.sfx_default_steps = int(dsteps) if dsteps > 0 else 8

    def _query_info_locked(self) -> None:
        if not self._ctx:
            return
        vals = [ctypes.c_int(0) for _ in range(10)]
        rc = self._lib.awzeal_stems_get_info(self._ctx, *(ctypes.byref(v) for v in vals))
        if rc == 0:
            (
                self.sample_rate,
                self.audio_channels,
                self.num_stems,
                self.sep_chunk_samples,
                self.sfx_latent_ch,
                self.sfx_latent_rate,
                self.sfx_max_frames,
                self.sfx_cond_dim,
                self.sfx_max_cond_len,
                self.sfx_default_steps,
            ) = (int(v.value) for v in vals)

    def _ensure_loaded_locked(self) -> None:
        if self._closed:
            raise RuntimeError("AwzealStemsEngine is closed")
        if self._ctx is None:
            ctx = self._lib.awzeal_stems_load(self.plan_path.encode("utf-8"), self.device_id)
            if not ctx:
                raise RuntimeError(f"awzeal_stems_load failed for {self.plan_path}")
            self._ctx = int(ctx)
            self._query_info_locked()
        elif not self._lib.awzeal_stems_is_loaded(self._ctx):
            rc = self._lib.awzeal_stems_reload(self._ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_stems_reload failed (rc={rc})")
            self._query_info_locked()

    def preempt(self) -> None:
        """Signal P0 preemption to abort an in-flight P2 stem separation or SFX generation."""
        self._preempt_flag.value = 1

    def clear_preempt(self) -> None:
        self._preempt_flag.value = 0

    def is_loaded(self) -> bool:
        return bool(self._ctx and self._lib.awzeal_stems_is_loaded(self._ctx))

    def vram_bytes(self) -> int:
        if not self._ctx:
            return 0
        return int(self._lib.awzeal_stems_vram_bytes(self._ctx))

    def unload(self) -> None:
        """Release all GPU VRAM immediately (0 MiB) while keeping mmap ready for fast reload."""
        with self._lock:
            if self._ctx:
                self._lib.awzeal_stems_unload(self._ctx)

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
                self._lib.awzeal_stems_close(self._ctx)
                self._ctx = None

    def encode_wav(
        self,
        pcm16: np.ndarray,
        *,
        sample_rate: int | None = None,
        channels: int | None = None,
    ) -> bytes:
        """Encode interleaved int16 PCM buffer to 44-byte RIFF/WAVE using libawzeal_stems.so."""
        arr = np.ascontiguousarray(pcm16, dtype=np.int16)
        sr = int(sample_rate or self.sample_rate)
        if arr.ndim == 2:
            num_samples, ch = int(arr.shape[0]), int(arr.shape[1])
        else:
            ch = int(channels or self.audio_channels)
            num_samples = int(arr.size // max(1, ch))
        cap = 44 + num_samples * ch * 2
        out = np.empty((cap,), dtype=np.uint8)
        out_len = ctypes.c_size_t(0)
        rc = self._lib.awzeal_stems_encode_wav(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            ctypes.c_size_t(num_samples),
            sr,
            ch,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(cap),
            ctypes.byref(out_len),
        )
        if rc != 0:
            raise RuntimeError(f"awzeal_stems_encode_wav failed (rc={rc})")
        return bytes(out[: int(out_len.value)].tobytes())

    def separate_pcm16(
        self,
        pcm16: np.ndarray,
        *,
        preempt_flag: ctypes.c_int | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Run native CUDA+TRT 4-stem separation on interleaved int16 stereo PCM."""
        t0 = time.perf_counter()
        arr = np.ascontiguousarray(pcm16, dtype=np.int16)
        if arr.ndim == 1:
            if self.audio_channels == 2:
                arr = np.repeat(arr[:, None], 2, axis=1)
            else:
                arr = arr.reshape(-1, self.audio_channels)
        elif arr.ndim == 2 and arr.shape[1] == 1 and self.audio_channels == 2:
            arr = np.repeat(arr, 2, axis=1)
        if arr.ndim != 2 or arr.shape[1] != self.audio_channels:
            raise ValueError(f"Expected PCM16 shape [N, {self.audio_channels}], got {tuple(arr.shape)}")
        arr = np.ascontiguousarray(arr, dtype=np.int16)
        num_samples = int(arr.shape[0])
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        with self._lock:
            self._ensure_loaded_locked()
            out_bufs = [np.empty((num_samples, self.audio_channels), dtype=np.int16) for _ in range(4)]
            out_n = ctypes.c_size_t(0)
            rc = self._lib.awzeal_stems_separate_pcm16(
                self._ctx,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                ctypes.c_size_t(num_samples),
                ctypes.byref(pflag),
                out_bufs[0].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                out_bufs[1].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                out_bufs[2].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                out_bufs[3].ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                ctypes.byref(out_n),
            )
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_STEMS_ERR_PREEMPTED:
                self._total_preempted += 1
                raise StemsPreemptedError("4-stem separation preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_stems_separate_pcm16 failed (rc={rc})")

            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._total_separations += 1
            self._last_sep_ms = dt_ms

            if self.on_demand and self.release_after_run:
                self._lib.awzeal_stems_unload(self._ctx)

        stems = {name: out_bufs[i] for i, name in enumerate(STEM_NAMES)}
        return stems, {
            "backend": "awzeal_stems_trt",
            "lane": "STEMS_LANE_P2",
            "sample_rate": self.sample_rate,
            "channels": self.audio_channels,
            "num_samples": int(out_n.value),
            "duration_s": round(float(out_n.value) / float(self.sample_rate), 4),
            "stems": list(STEM_NAMES),
            "latency_ms": dt_ms,
            "vram_mb": vram_mb,
        }

    def separate_wav(
        self,
        wav_bytes: bytes,
        *,
        preempt_flag: ctypes.c_int | None = None,
    ) -> tuple[dict[str, bytes], dict[str, Any]]:
        """Separate a RIFF/WAVE buffer into 4 valid RIFF/WAVE buffers (vocals, drums, bass, other)."""
        pcm16, sr, _ch = parse_wav_pcm16(wav_bytes)
        stems_pcm, meta = self.separate_pcm16(pcm16, preempt_flag=preempt_flag)
        out_sr = sr if sr > 0 else self.sample_rate
        stems_wav = {
            name: self.encode_wav(buf, sample_rate=out_sr, channels=self.audio_channels)
            for name, buf in stems_pcm.items()
        }
        return stems_wav, meta

    def separate_audio(
        self,
        wav_bytes: bytes,
        *,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """JSON-friendly 4-stem separation response with base64-encoded RIFF/WAVE stems."""
        stems_wav, meta = self.separate_wav(wav_bytes, preempt_flag=preempt_flag)
        return {
            "created": int(time.time()),
            "stems": {
                name: {
                    "b64_wav": base64.b64encode(blob).decode("ascii"),
                    "bytes": len(blob),
                }
                for name, blob in stems_wav.items()
            },
            "awzeal": meta,
        }

    def generate_sfx_pcm16(
        self,
        prompt: str,
        *,
        duration_s: float = 1.0,
        steps: int | None = None,
        seed: int | None = None,
        cfg: float = 4.5,
        cond_embeddings: np.ndarray | None = None,
        preempt_flag: ctypes.c_int | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Generate 48 kHz stereo Foley/SFX interleaved int16 PCM via native CUDA+TRT."""
        t0 = time.perf_counter()
        eff_seed = int(seed) if seed is not None else secrets.randbits(63)
        eff_steps = max(1, min(64, int(steps if steps is not None else self.sfx_default_steps)))
        req_frames = max(1, min(self.sfx_max_frames, int(round(float(duration_s) * self.sfx_latent_rate))))
        hop = self.sample_rate // self.sfx_latent_rate
        req_samples = req_frames * hop
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        if cond_embeddings is not None:
            cond = np.ascontiguousarray(cond_embeddings, dtype=np.float32)
            if cond.ndim == 3 and cond.shape[0] == 1:
                cond = cond[0]
        else:
            cond = encode_sfx_cond(prompt, self.sfx_max_cond_len, self.sfx_cond_dim)

        if cond.ndim != 2 or cond.shape[1] != self.sfx_cond_dim:
            raise ValueError(f"Expected cond shape [L, {self.sfx_cond_dim}], got {tuple(cond.shape)}")
        cond_len = min(int(cond.shape[0]), self.sfx_max_cond_len)

        with self._lock:
            self._ensure_loaded_locked()
            out_pcm = np.empty((req_samples, self.audio_channels), dtype=np.int16)
            out_n = ctypes.c_size_t(0)
            rc = self._lib.awzeal_stems_generate_sfx(
                self._ctx,
                cond.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(cond_len),
                int(req_frames),
                int(eff_steps),
                ctypes.c_uint64(eff_seed),
                ctypes.c_float(float(cfg)),
                ctypes.byref(pflag),
                out_pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                ctypes.c_size_t(req_samples),
                ctypes.byref(out_n),
            )
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_STEMS_ERR_PREEMPTED:
                self._total_preempted += 1
                raise StemsPreemptedError("48 kHz SFX generation preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_stems_generate_sfx failed (rc={rc})")

            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._total_sfx += 1
            self._last_sfx_ms = dt_ms

            if self.on_demand and self.release_after_run:
                self._lib.awzeal_stems_unload(self._ctx)

        return out_pcm[: int(out_n.value)], {
            "backend": "awzeal_stems_trt",
            "lane": "STEMS_LANE_P2",
            "sample_rate": self.sample_rate,
            "channels": self.audio_channels,
            "num_frames": req_frames,
            "num_samples": int(out_n.value),
            "duration_s": round(float(out_n.value) / float(self.sample_rate), 4),
            "steps": eff_steps,
            "seed": eff_seed,
            "cfg": float(cfg),
            "latency_ms": dt_ms,
            "vram_mb": vram_mb,
        }

    def generate_sfx_wav(
        self,
        prompt: str,
        *,
        duration_s: float = 1.0,
        steps: int | None = None,
        seed: int | None = None,
        cfg: float = 4.5,
        cond_embeddings: np.ndarray | None = None,
        preempt_flag: ctypes.c_int | None = None,
    ) -> tuple[bytes, dict[str, Any]]:
        """Generate 48 kHz stereo Foley/SFX as a pure-C encoded RIFF/WAVE buffer."""
        pcm16, meta = self.generate_sfx_pcm16(
            prompt,
            duration_s=duration_s,
            steps=steps,
            seed=seed,
            cfg=cfg,
            cond_embeddings=cond_embeddings,
            preempt_flag=preempt_flag,
        )
        wav_bytes = self.encode_wav(pcm16, sample_rate=self.sample_rate, channels=self.audio_channels)
        return wav_bytes, meta

    def generate_sfx(
        self,
        prompt: str,
        *,
        duration_s: float = 1.0,
        steps: int | None = None,
        seed: int | None = None,
        cfg: float = 4.5,
        cond_embeddings: np.ndarray | None = None,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """JSON-friendly 48 kHz Foley/SFX response with base64 WAV + telemetry."""
        wav_bytes, meta = self.generate_sfx_wav(
            prompt,
            duration_s=duration_s,
            steps=steps,
            seed=seed,
            cfg=cfg,
            cond_embeddings=cond_embeddings,
            preempt_flag=preempt_flag,
        )
        return {
            "created": int(time.time()),
            "b64_wav": base64.b64encode(wav_bytes).decode("ascii"),
            "bytes": len(wav_bytes),
            "awzeal": meta,
        }

    def status(self) -> dict[str, Any]:
        return {
            "backend": "awzeal_stems_trt",
            "lane": "STEMS_LANE_P2",
            "plan_path": self.plan_path,
            "lib_path": self.lib_path,
            "loaded": self.is_loaded(),
            "on_demand": self.on_demand,
            "vram_bytes": self.vram_bytes(),
            "vram_mb": round(self.vram_bytes() / 1048576.0, 2),
            "sample_rate": self.sample_rate,
            "audio_channels": self.audio_channels,
            "num_stems": self.num_stems,
            "sep_chunk_samples": self.sep_chunk_samples,
            "sfx_max_frames": self.sfx_max_frames,
            "total_separations": self._total_separations,
            "total_sfx": self._total_sfx,
            "total_preempted": self._total_preempted,
            "last_sep_ms": self._last_sep_ms,
            "last_sfx_ms": self._last_sfx_ms,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plane-1 Native CUDA+TRT 4-Stem + 48 kHz SFX Engine CLI")
    parser.add_argument("--plan", default=DEFAULT_STEMS_PLAN)
    parser.add_argument("--lib", default=DEFAULT_STEMS_LIB)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--on-demand", action="store_true", default=True)
    parser.add_argument("--sfx-prompt", default="")
    parser.add_argument("--duration", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-wav", default="")
    args = parser.parse_args(argv)

    eng = AwzealStemsEngine(args.plan, lib_path=args.lib, device_id=args.device, on_demand=args.on_demand)
    try:
        if args.sfx_prompt:
            wav_bytes, meta = eng.generate_sfx_wav(
                args.sfx_prompt, duration_s=args.duration, steps=args.steps, seed=args.seed
            )
            if args.out_wav:
                Path(args.out_wav).write_bytes(wav_bytes)
            print(json.dumps({"ok": True, "wav_bytes": len(wav_bytes), "meta": meta}, indent=2))
        else:
            print(json.dumps(eng.status(), indent=2))
    finally:
        eng.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
