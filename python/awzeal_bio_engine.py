#!/usr/bin/env python3
"""awzeal_bio_engine — Plane 1 Native CUDA + TensorRT 10.13 Biosignal,
Wearables & Ambient Presence Fusion Engine (`BIO_LANE_P2`).

Wraps `/opt/awzeal/out-bonsai/libawzeal_bio.so` (single mmap'd `"AWBI"` v1 `.plan`
bundle: optional temporal `encoder` + 1D-CNN/Transformer `fusion` engine +
in-VRAM CUDA linear detrend/bandpass, Hann-windowed radix-2 FFT power spectrum,
parabolic cardiac BPM & peak-IBI HRV RMSSD, and multi-modal output fusion).

Target streams:
  - `aither-wear` Wear OS PPG / HRV / 6-DoF IMU
  - Webcam rPPG (remote photoplethysmography)
  - Wi-Fi CSI ambient presence & gesture sensing

Features:
  - Zero PyTorch, zero onnxruntime at inference time.
  - `BIO_LANE_P2` priority lane with atomic P0 preemption (`preempt()`).
  - `--on-demand` instant VRAM release (`unload()` -> 0 MiB VRAM when idle).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_BIO_LIB = "/opt/awzeal/out-bonsai/libawzeal_bio.so"
DEFAULT_BIO_PLAN = "/opt/awzeal/out-bonsai/bio-selftest-sm120.plan"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"

AWBI_MAGIC = 0x49425741  # "AWBI" little-endian
AWBI_VERSION = 1
AWBI_HEADER_SIZE = 128
AWBI_HEADER_FMT = "<IIQQQQIIIIIIfffff44s"
assert struct.calcsize(AWBI_HEADER_FMT) == AWBI_HEADER_SIZE

AWBI_MAX_GESTURES = 16

AWBI_MODALITY_PPG_WEAR = 1 << 0
AWBI_MODALITY_IMU_WEAR = 1 << 1
AWBI_MODALITY_RPPG_CAM = 1 << 2
AWBI_MODALITY_WIFI_CSI = 1 << 3
AWBI_MODALITY_ALL = 0x0F

DEFAULT_GESTURE_NAMES: tuple[str, ...] = (
    "none",
    "wave",
    "swipe_left",
    "swipe_right",
    "tap",
    "raise_wrist",
)

BIO_LANE_P2 = 2
AWZEAL_BIO_ERR_PREEMPTED = -100


class BioPreemptedError(RuntimeError):
    """Raised when P0 interactive voice/LLM preempts an in-flight P2 biosignal job."""


class AwzealBioResult(ctypes.Structure):
    _fields_ = [
        ("bpm", ctypes.c_float),
        ("hrv_rmssd_ms", ctypes.c_float),
        ("stress_score", ctypes.c_float),
        ("presence_prob", ctypes.c_float),
        ("gesture_class", ctypes.c_int32),
        ("cardiac_snr", ctypes.c_float),
        ("motion_energy", ctypes.c_float),
        ("csi_energy", ctypes.c_float),
        ("gesture_probs", ctypes.c_float * AWBI_MAX_GESTURES),
    ]


def _preload_trt_libs() -> None:
    """Ensure libnvinfer.so.10 is loaded with RTLD_GLOBAL before loading libawzeal_bio.so."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    lib_p = trt_dir / "libnvinfer.so.10"
    if lib_p.is_file():
        try:
            ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _bind_bio_lib(lib_path: str | Path) -> ctypes.CDLL:
    _preload_trt_libs()
    lib = ctypes.CDLL(str(lib_path))

    lib.awzeal_bio_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_bio_load.restype = ctypes.c_void_p

    lib.awzeal_bio_reload.argtypes = [ctypes.c_void_p]
    lib.awzeal_bio_reload.restype = ctypes.c_int

    lib.awzeal_bio_is_loaded.argtypes = [ctypes.c_void_p]
    lib.awzeal_bio_is_loaded.restype = ctypes.c_int

    lib.awzeal_bio_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.awzeal_bio_vram_bytes.restype = ctypes.c_size_t

    lib.awzeal_bio_get_dims.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_bio_get_dims.restype = ctypes.c_int

    lib.awzeal_bio_fuse.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(AwzealBioResult),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_bio_fuse.restype = ctypes.c_int

    lib.awzeal_bio_extract_fft.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_bio_extract_fft.restype = ctypes.c_int

    lib.awzeal_bio_unload.argtypes = [ctypes.c_void_p]
    lib.awzeal_bio_unload.restype = None

    lib.awzeal_bio_close.argtypes = [ctypes.c_void_p]
    lib.awzeal_bio_close.restype = None

    if hasattr(lib, "awzeal_bio_build_selftest_plan"):
        lib.awzeal_bio_build_selftest_plan.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.awzeal_bio_build_selftest_plan.restype = ctypes.c_int

    return lib


def _coerce_signals_2d(signals: Any) -> np.ndarray:
    """Coerce 1D [W] or 2D [C, W] input into contiguous float32 [C, W]."""
    arr = np.asarray(signals, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D [W] or 2D [C, W] biosignal array, got shape {tuple(arr.shape)}")
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Biosignal array cannot be empty, got shape {tuple(arr.shape)}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def decode_modality_flags(flags: int) -> list[str]:
    names: list[str] = []
    if flags & AWBI_MODALITY_PPG_WEAR:
        names.append("wear_ppg_hrv")
    if flags & AWBI_MODALITY_IMU_WEAR:
        names.append("wear_imu")
    if flags & AWBI_MODALITY_RPPG_CAM:
        names.append("webcam_rppg")
    if flags & AWBI_MODALITY_WIFI_CSI:
        names.append("wifi_csi")
    return names


class AwzealBioEngine:
    """Plane 1 Native CUDA + TensorRT 10.13 Biosignal & Ambient Presence Engine (`BIO_LANE_P2`)."""

    def __init__(
        self,
        plan_path: str | Path,
        lib_path: str | Path = DEFAULT_BIO_LIB,
        *,
        device_id: int = 0,
        on_demand: bool = True,
        idle_unload_s: float = 60.0,
        release_after_fuse: bool = False,
        gesture_names: tuple[str, ...] | list[str] = DEFAULT_GESTURE_NAMES,
    ) -> None:
        self.plan_path = str(plan_path)
        self.lib_path = str(lib_path)
        self.device_id = int(device_id)
        self.on_demand = bool(on_demand)
        self.idle_unload_s = max(0.0, float(idle_unload_s))
        self.release_after_fuse = bool(release_after_fuse)
        self.gesture_names = tuple(gesture_names)

        if not Path(self.plan_path).is_file():
            raise FileNotFoundError(f"AWBI .plan not found: {self.plan_path}")
        if not Path(self.lib_path).is_file():
            raise FileNotFoundError(f"libawzeal_bio.so not found: {self.lib_path}")

        self._lib = _bind_bio_lib(self.lib_path)
        self._ctx: int | None = None
        self._lock = threading.Lock()
        self._preempt_flag = ctypes.c_int(0)

        self.max_channels = 16
        self.window_len = 256
        self.fft_bins = 64
        self.num_gestures = 6
        self.modality_flags = AWBI_MODALITY_ALL
        self.sample_rate_hz = 64.0
        self.bp_low_hz = 0.70
        self.bp_high_hz = 3.50
        self.presence_thresh = 0.50
        self.has_encoder = False
        self._peek_awbi_header()

        self._last_used = 0.0
        self._total_fusions = 0
        self._total_fft_scans = 0
        self._total_preempted = 0
        self._last_latency_ms = 0.0
        self._closed = False

        if not self.on_demand:
            with self._lock:
                self._ensure_loaded_locked()

    def _peek_awbi_header(self) -> None:
        """Read 128-byte AWBI header without touching GPU VRAM."""
        try:
            with open(self.plan_path, "rb") as fp:
                raw = fp.read(AWBI_HEADER_SIZE)
            if len(raw) < AWBI_HEADER_SIZE:
                return
            (
                magic,
                _ver,
                _enc_off,
                enc_sz,
                _fus_off,
                _fus_sz,
                mc,
                wl,
                fb,
                ng,
                mf,
                _flags,
                sr,
                bplo,
                bphi,
                pth,
                _eps,
                _res,
            ) = struct.unpack(AWBI_HEADER_FMT, raw)
            if magic == AWBI_MAGIC:
                if mc > 0:
                    self.max_channels = int(mc)
                if wl > 0:
                    self.window_len = int(wl)
                if fb > 0:
                    self.fft_bins = int(fb)
                if ng > 0:
                    self.num_gestures = int(ng)
                self.modality_flags = int(mf)
                if sr > 1.0:
                    self.sample_rate_hz = float(sr)
                if bplo > 0.0:
                    self.bp_low_hz = float(bplo)
                if bphi > 0.0:
                    self.bp_high_hz = float(bphi)
                if 0.0 < pth < 1.0:
                    self.presence_thresh = float(pth)
                self.has_encoder = bool(enc_sz > 0)
        except Exception:
            pass

    def _query_dims_locked(self) -> None:
        if not self._ctx:
            return
        mc = ctypes.c_int(0)
        wl = ctypes.c_int(0)
        fb = ctypes.c_int(0)
        ng = ctypes.c_int(0)
        mf = ctypes.c_int(0)
        sr = ctypes.c_float(0.0)
        rc = self._lib.awzeal_bio_get_dims(
            self._ctx,
            ctypes.byref(mc),
            ctypes.byref(wl),
            ctypes.byref(fb),
            ctypes.byref(ng),
            ctypes.byref(mf),
            ctypes.byref(sr),
        )
        if rc == 0:
            self.max_channels = int(mc.value)
            self.window_len = int(wl.value)
            self.fft_bins = int(fb.value)
            self.num_gestures = int(ng.value)
            self.modality_flags = int(mf.value)
            if sr.value > 1.0:
                self.sample_rate_hz = float(sr.value)

    def _ensure_loaded_locked(self) -> None:
        if self._closed:
            raise RuntimeError("AwzealBioEngine is closed")
        if self._ctx is None:
            ctx = self._lib.awzeal_bio_load(self.plan_path.encode("utf-8"), self.device_id)
            if not ctx:
                raise RuntimeError(f"awzeal_bio_load failed for {self.plan_path}")
            self._ctx = int(ctx)
            self._query_dims_locked()
        elif not self._lib.awzeal_bio_is_loaded(self._ctx):
            rc = self._lib.awzeal_bio_reload(self._ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_bio_reload failed (rc={rc})")
            self._query_dims_locked()

    @property
    def modalities(self) -> list[str]:
        return decode_modality_flags(self.modality_flags)

    def preempt(self) -> None:
        """Signal atomic P0 preemption to abort an in-flight P2 biosignal job."""
        self._preempt_flag.value = 1

    def clear_preempt(self) -> None:
        self._preempt_flag.value = 0

    def is_loaded(self) -> bool:
        return bool(self._ctx and self._lib.awzeal_bio_is_loaded(self._ctx))

    def vram_bytes(self) -> int:
        if not self._ctx:
            return 0
        return int(self._lib.awzeal_bio_vram_bytes(self._ctx))

    def unload(self) -> None:
        """Release all GPU VRAM immediately (0 MiB idle) while keeping mmap ready."""
        with self._lock:
            if self._ctx:
                self._lib.awzeal_bio_unload(self._ctx)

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
                self._lib.awzeal_bio_close(self._ctx)
                self._ctx = None

    def _gesture_label(self, cls_id: int) -> str:
        if 0 <= cls_id < len(self.gesture_names):
            return self.gesture_names[cls_id]
        return f"gesture_{cls_id}"

    def fuse(
        self,
        signals: Any,
        *,
        sample_rate_hz: float = 0.0,
        ppg_channel: int = 0,
        imu_start: int = 2,
        imu_count: int = 6,
        csi_start: int = 8,
        csi_count: int = 8,
        return_fft: bool = False,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run native CUDA detrend/bandpass + radix-2 FFT + TRT 1D-CNN/Transformer fusion."""
        arr = _coerce_signals_2d(signals)
        channels, seq_len = int(arr.shape[0]), int(arr.shape[1])
        if channels > self.max_channels:
            raise ValueError(f"channels={channels} exceeds bundle max_channels={self.max_channels}")
        if seq_len > self.window_len:
            arr = np.ascontiguousarray(arr[:, -self.window_len :], dtype=np.float32)
            seq_len = self.window_len

        eff_sr = float(sample_rate_hz) if sample_rate_hz > 1.0 else self.sample_rate_hz
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        out_res = AwzealBioResult()
        out_fft = np.empty((channels, self.fft_bins), dtype=np.float32) if return_fft else None
        fft_ptr = (
            out_fft.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if out_fft is not None
            else ctypes.POINTER(ctypes.c_float)()
        )

        t0 = time.perf_counter()
        with self._lock:
            self._ensure_loaded_locked()
            t_exec0 = time.perf_counter()
            rc = self._lib.awzeal_bio_fuse(
                self._ctx,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                channels,
                seq_len,
                ctypes.c_float(eff_sr),
                int(ppg_channel),
                int(imu_start),
                int(imu_count),
                int(csi_start),
                int(csi_count),
                ctypes.byref(pflag),
                ctypes.byref(out_res),
                fft_ptr,
            )
            exec_ms = (time.perf_counter() - t_exec0) * 1000.0
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_BIO_ERR_PREEMPTED:
                self._total_preempted += 1
                raise BioPreemptedError("Biosignal fusion preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_bio_fuse failed (rc={rc})")

            self._total_fusions += 1
            self._last_latency_ms = round(exec_ms, 3)

            if self.on_demand and self.release_after_fuse:
                self._lib.awzeal_bio_unload(self._ctx)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        g_cls = int(out_res.gesture_class)
        g_probs = [round(float(out_res.gesture_probs[i]), 5) for i in range(self.num_gestures)]

        result: dict[str, Any] = {
            "bpm": round(float(out_res.bpm), 2),
            "hrv_rmssd_ms": round(float(out_res.hrv_rmssd_ms), 2),
            "stress_score": round(float(out_res.stress_score), 5),
            "presence_prob": round(float(out_res.presence_prob), 5),
            "presence_detected": bool(out_res.presence_prob >= self.presence_thresh),
            "gesture_class": g_cls,
            "gesture_name": self._gesture_label(g_cls),
            "gesture_probs": g_probs,
            "cardiac_snr": round(float(out_res.cardiac_snr), 3),
            "motion_energy": round(float(out_res.motion_energy), 4),
            "csi_energy": round(float(out_res.csi_energy), 4),
            "awzeal": {
                "backend": "awzeal_bio_trt",
                "lane": "BIO_LANE_P2",
                "modalities": self.modalities,
                "channels": channels,
                "seq_len": seq_len,
                "sample_rate_hz": eff_sr,
                "latency_ms": round(exec_ms, 3),
                "total_ms": total_ms,
                "vram_mb": vram_mb,
            },
        }
        if out_fft is not None:
            result["fft_power"] = out_fft
        return result

    def extract_fft(
        self,
        signals: Any,
        *,
        sample_rate_hz: float = 0.0,
        ppg_channel: int = 0,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run CUDA-only detrend/bandpass + radix-2 FFT + cardiac BPM/HRV extraction."""
        arr = _coerce_signals_2d(signals)
        channels, seq_len = int(arr.shape[0]), int(arr.shape[1])
        if channels > self.max_channels:
            raise ValueError(f"channels={channels} exceeds bundle max_channels={self.max_channels}")
        if seq_len > self.window_len:
            arr = np.ascontiguousarray(arr[:, -self.window_len :], dtype=np.float32)
            seq_len = self.window_len

        eff_sr = float(sample_rate_hz) if sample_rate_hz > 1.0 else self.sample_rate_hz
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        out_fft = np.empty((channels, self.fft_bins), dtype=np.float32)
        out_bpm = ctypes.c_float(0.0)
        out_rmssd = ctypes.c_float(0.0)
        out_snr = ctypes.c_float(0.0)

        with self._lock:
            self._ensure_loaded_locked()
            t0 = time.perf_counter()
            rc = self._lib.awzeal_bio_extract_fft(
                self._ctx,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                channels,
                seq_len,
                ctypes.c_float(eff_sr),
                int(ppg_channel),
                ctypes.byref(pflag),
                out_fft.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(out_bpm),
                ctypes.byref(out_rmssd),
                ctypes.byref(out_snr),
            )
            exec_ms = (time.perf_counter() - t0) * 1000.0
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_BIO_ERR_PREEMPTED:
                self._total_preempted += 1
                raise BioPreemptedError("Biosignal FFT extraction preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_bio_extract_fft failed (rc={rc})")
            self._total_fft_scans += 1
            self._last_latency_ms = round(exec_ms, 3)

        return {
            "bpm": round(float(out_bpm.value), 2),
            "hrv_rmssd_ms": round(float(out_rmssd.value), 2),
            "cardiac_snr": round(float(out_snr.value), 3),
            "fft_power": out_fft,
            "awzeal": {
                "backend": "awzeal_bio_cuda",
                "lane": "BIO_LANE_P2",
                "channels": channels,
                "seq_len": seq_len,
                "sample_rate_hz": eff_sr,
                "latency_ms": round(exec_ms, 3),
                "vram_mb": vram_mb,
            },
        }

    def status(self) -> dict[str, Any]:
        return {
            "plan_path": self.plan_path,
            "lib_path": self.lib_path,
            "device_id": self.device_id,
            "lane": "BIO_LANE_P2",
            "modalities": self.modalities,
            "loaded": self.is_loaded(),
            "on_demand": self.on_demand,
            "vram_bytes": self.vram_bytes(),
            "vram_mb": round(self.vram_bytes() / 1048576.0, 2),
            "max_channels": self.max_channels,
            "window_len": self.window_len,
            "fft_bins": self.fft_bins,
            "num_gestures": self.num_gestures,
            "sample_rate_hz": self.sample_rate_hz,
            "total_fusions": self._total_fusions,
            "total_fft_scans": self._total_fft_scans,
            "total_preempted": self._total_preempted,
            "last_latency_ms": self._last_latency_ms,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="AwzealBioEngine CLI smoke benchmark")
    ap.add_argument("--plan", default=DEFAULT_BIO_PLAN, help="Path to AWBI v1 .plan bundle")
    ap.add_argument("--lib", default=DEFAULT_BIO_LIB, help="Path to libawzeal_bio.so")
    ap.add_argument("--on-demand", action="store_true", default=False, help="Enable on-demand 0 MiB idle VRAM")
    ap.add_argument("--bpm", type=float, default=72.0, help="Synthetic PPG pulse BPM")
    ap.add_argument("--iters", type=int, default=20, help="Benchmark iterations")
    args = ap.parse_args()

    eng = AwzealBioEngine(args.plan, lib_path=args.lib, on_demand=args.on_demand)
    try:
        t = np.arange(eng.window_len, dtype=np.float32) / eng.sample_rate_hz
        sig = np.zeros((eng.max_channels, eng.window_len), dtype=np.float32)
        sig[0] = 1.2 * np.sin(2.0 * np.pi * (args.bpm / 60.0) * t)
        sig[8:16] = 0.6 * np.sin(2.0 * np.pi * 1.5 * t)
        eng.fuse(sig)  # warmup
        lats = []
        for _ in range(max(1, args.iters)):
            res = eng.fuse(sig)
            lats.append(res["awzeal"]["latency_ms"])
        summary = {
            "status": eng.status(),
            "median_latency_ms": round(float(np.median(lats)), 3),
            "min_latency_ms": round(float(np.min(lats)), 3),
            "bpm": res["bpm"],
            "hrv_rmssd_ms": res["hrv_rmssd_ms"],
            "stress_score": res["stress_score"],
            "presence_prob": res["presence_prob"],
            "gesture_class": res["gesture_class"],
            "gesture_name": res["gesture_name"],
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
