#!/usr/bin/env python3
"""awzeal_ts_engine — Plane 1 Native CUDA + TensorRT 10.13 Cyber-Physical
Time-Series Forecasting & Anomaly Detection Engine (`TS_LANE_P2`).

Wraps `/opt/awzeal/out-bonsai/libawzeal_ts.so` (single mmap'd `"AWTS"` v1 `.plan`
bundle: optional temporal `encoder` + probabilistic quantile `forecaster`
`[p10, p50, p90]` + in-VRAM CUDA RevIN z-score normalization, monotonic quantile
denormalization, and sigma-clipped anomaly z-score detection).

Target cyber-physical telemetry streams:
  - host telemetry: GPU/CPU thermal, power draw, VRAM utilization
  - Finance: real-time market ticks, spread, volume, orderbook features
  - Robotics IMU: 6-DoF / 9-DoF accelerometer & gyroscope streams

Features:
  - Zero PyTorch, zero onnxruntime at inference time.
  - `TS_LANE_P2` priority lane with atomic P0 preemption (`preempt()`).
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

DEFAULT_TS_LIB = "/opt/awzeal/out-bonsai/libawzeal_ts.so"
DEFAULT_TS_PLAN = "/opt/awzeal/out-bonsai/ts-selftest-sm120.plan"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"

AWTS_MAGIC = 0x53545741  # "AWTS" little-endian
AWTS_VERSION = 1
AWTS_HEADER_SIZE = 128
AWTS_HEADER_FMT = "<IIQQQQIIIIIIfffff44s"
assert struct.calcsize(AWTS_HEADER_FMT) == AWTS_HEADER_SIZE

AWTS_DOMAIN_GENERIC = 0
AWTS_DOMAIN_TELEMETRY = 1
AWTS_DOMAIN_FINANCE = 2
AWTS_DOMAIN_ROBOTICS_IMU = 3

DOMAIN_NAMES: dict[int, str] = {
    AWTS_DOMAIN_GENERIC: "generic",
    AWTS_DOMAIN_TELEMETRY: "telemetry",
    AWTS_DOMAIN_FINANCE: "finance",
    AWTS_DOMAIN_ROBOTICS_IMU: "robotics_imu",
}

TS_LANE_P2 = 2
AWZEAL_TS_ERR_PREEMPTED = -100


class TsPreemptedError(RuntimeError):
    """Raised when P0 interactive voice/LLM preempts an in-flight P2 time-series task."""


class TsInsufficientVRAMError(RuntimeError):
    """Raised when free GPU VRAM is below the safety floor."""


def _preload_trt_libs() -> None:
    """Ensure libnvinfer.so.10 is loaded with RTLD_GLOBAL before loading libawzeal_ts.so."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    lib_p = trt_dir / "libnvinfer.so.10"
    if lib_p.is_file():
        try:
            ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _bind_ts_lib(lib_path: str | Path) -> ctypes.CDLL:
    _preload_trt_libs()
    lib = ctypes.CDLL(str(lib_path))

    lib.awzeal_ts_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_ts_load.restype = ctypes.c_void_p

    lib.awzeal_ts_reload.argtypes = [ctypes.c_void_p]
    lib.awzeal_ts_reload.restype = ctypes.c_int

    lib.awzeal_ts_is_loaded.argtypes = [ctypes.c_void_p]
    lib.awzeal_ts_is_loaded.restype = ctypes.c_int

    lib.awzeal_ts_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.awzeal_ts_vram_bytes.restype = ctypes.c_size_t

    lib.awzeal_ts_get_dims.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_ts_get_dims.restype = ctypes.c_int

    lib.awzeal_ts_forecast.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_ts_forecast.restype = ctypes.c_int

    lib.awzeal_ts_detect_anomalies.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.awzeal_ts_detect_anomalies.restype = ctypes.c_int

    lib.awzeal_ts_unload.argtypes = [ctypes.c_void_p]
    lib.awzeal_ts_unload.restype = None

    lib.awzeal_ts_close.argtypes = [ctypes.c_void_p]
    lib.awzeal_ts_close.restype = None

    if hasattr(lib, "awzeal_ts_build_selftest_plan"):
        lib.awzeal_ts_build_selftest_plan.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.awzeal_ts_build_selftest_plan.restype = ctypes.c_int

    return lib


def _coerce_series_2d(series: Any) -> np.ndarray:
    """Coerce 1D [L] or 2D [C, L] input into contiguous float32 [C, L]."""
    arr = np.asarray(series, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D [L] or 2D [C, L] time-series, got shape {tuple(arr.shape)}")
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Time-series cannot be empty, got shape {tuple(arr.shape)}")
    return np.ascontiguousarray(arr, dtype=np.float32)


class AwzealTsEngine:
    """Plane 1 Native CUDA + TensorRT 10.13 Time-Series Engine (`TS_LANE_P2`)."""

    def __init__(
        self,
        plan_path: str | Path,
        lib_path: str | Path = DEFAULT_TS_LIB,
        *,
        device_id: int = 0,
        on_demand: bool = True,
        idle_unload_s: float = 60.0,
        release_after_forecast: bool = False,
    ) -> None:
        self.plan_path = str(plan_path)
        self.lib_path = str(lib_path)
        self.device_id = int(device_id)
        self.on_demand = bool(on_demand)
        self.idle_unload_s = max(0.0, float(idle_unload_s))
        self.release_after_forecast = bool(release_after_forecast)

        if not Path(self.plan_path).is_file():
            raise FileNotFoundError(f"AWTS .plan not found: {self.plan_path}")
        if not Path(self.lib_path).is_file():
            raise FileNotFoundError(f"libawzeal_ts.so not found: {self.lib_path}")

        self._lib = _bind_ts_lib(self.lib_path)
        self._ctx: int | None = None
        self._lock = threading.Lock()
        self._preempt_flag = ctypes.c_int(0)

        self.max_channels = 16
        self.context_len = 128
        self.horizon_len = 32
        self.num_quantiles = 3
        self.domain_flags = AWTS_DOMAIN_GENERIC
        self.anomaly_z_thresh = 3.5
        self.has_encoder = False
        self._peek_awts_header()

        self._last_used = 0.0
        self._total_forecasts = 0
        self._total_anomaly_scans = 0
        self._total_preempted = 0
        self._last_latency_ms = 0.0
        self._closed = False

        if not self.on_demand:
            with self._lock:
                self._ensure_loaded_locked()

    def _peek_awts_header(self) -> None:
        """Read 128-byte AWTS header without touching GPU VRAM."""
        try:
            with open(self.plan_path, "rb") as fp:
                raw = fp.read(AWTS_HEADER_SIZE)
            if len(raw) < AWTS_HEADER_SIZE:
                return
            (
                magic,
                _ver,
                _enc_off,
                enc_sz,
                _fc_off,
                _fc_sz,
                mc,
                cl,
                hl,
                nq,
                df,
                _flags,
                _q0,
                _q1,
                _q2,
                zth,
                _eps,
                _res,
            ) = struct.unpack(AWTS_HEADER_FMT, raw)
            if magic == AWTS_MAGIC:
                if mc > 0:
                    self.max_channels = int(mc)
                if cl > 0:
                    self.context_len = int(cl)
                if hl > 0:
                    self.horizon_len = int(hl)
                if nq > 0:
                    self.num_quantiles = int(nq)
                self.domain_flags = int(df)
                if zth > 0.0:
                    self.anomaly_z_thresh = float(zth)
                self.has_encoder = bool(enc_sz > 0)
        except Exception:
            pass

    def _query_dims_locked(self) -> None:
        if not self._ctx:
            return
        mc = ctypes.c_int(0)
        cl = ctypes.c_int(0)
        hl = ctypes.c_int(0)
        nq = ctypes.c_int(0)
        df = ctypes.c_int(0)
        zth = ctypes.c_float(0.0)
        rc = self._lib.awzeal_ts_get_dims(
            self._ctx,
            ctypes.byref(mc),
            ctypes.byref(cl),
            ctypes.byref(hl),
            ctypes.byref(nq),
            ctypes.byref(df),
            ctypes.byref(zth),
        )
        if rc == 0:
            self.max_channels = int(mc.value)
            self.context_len = int(cl.value)
            self.horizon_len = int(hl.value)
            self.num_quantiles = int(nq.value)
            self.domain_flags = int(df.value)
            if zth.value > 0.0:
                self.anomaly_z_thresh = float(zth.value)

    def _ensure_loaded_locked(self) -> None:
        if self._closed:
            raise RuntimeError("AwzealTsEngine is closed")
        if self._ctx is None:
            ctx = self._lib.awzeal_ts_load(self.plan_path.encode("utf-8"), self.device_id)
            if not ctx:
                raise RuntimeError(f"awzeal_ts_load failed for {self.plan_path}")
            self._ctx = int(ctx)
            self._query_dims_locked()
        elif not self._lib.awzeal_ts_is_loaded(self._ctx):
            rc = self._lib.awzeal_ts_reload(self._ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_ts_reload failed (rc={rc})")
            self._query_dims_locked()

    @property
    def domain_name(self) -> str:
        return DOMAIN_NAMES.get(self.domain_flags, f"domain_{self.domain_flags}")

    def preempt(self) -> None:
        """Signal atomic P0 preemption to abort an in-flight P2 time-series job."""
        self._preempt_flag.value = 1

    def clear_preempt(self) -> None:
        self._preempt_flag.value = 0

    def is_loaded(self) -> bool:
        return bool(self._ctx and self._lib.awzeal_ts_is_loaded(self._ctx))

    def vram_bytes(self) -> int:
        if not self._ctx:
            return 0
        return int(self._lib.awzeal_ts_vram_bytes(self._ctx))

    def unload(self) -> None:
        """Release all GPU VRAM immediately (0 MiB idle) while keeping mmap ready."""
        with self._lock:
            if self._ctx:
                self._lib.awzeal_ts_unload(self._ctx)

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
                self._lib.awzeal_ts_close(self._ctx)
                self._ctx = None

    def forecast(
        self,
        series: Any,
        *,
        channel_names: list[str] | None = None,
        anomaly_z_thresh: float = 0.0,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run native CUDA RevIN norm + TRT quantile forecast [p10, p50, p90] + anomaly z-score."""
        arr = _coerce_series_2d(series)
        channels, seq_len = int(arr.shape[0]), int(arr.shape[1])
        if channels > self.max_channels:
            raise ValueError(f"channels={channels} exceeds bundle max_channels={self.max_channels}")
        if seq_len > self.context_len:
            # Slice most recent context_len samples
            arr = np.ascontiguousarray(arr[:, -self.context_len :], dtype=np.float32)
            seq_len = self.context_len

        eff_zth = float(anomaly_z_thresh) if anomaly_z_thresh > 0.0 else self.anomaly_z_thresh
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        out_q = np.empty((channels, self.horizon_len, self.num_quantiles), dtype=np.float32)
        out_z = np.empty((channels, seq_len), dtype=np.float32)
        out_max_z = np.empty((channels,), dtype=np.float32)
        out_anom_cnt = np.empty((channels,), dtype=np.int32)
        out_mean = np.empty((channels,), dtype=np.float32)
        out_std = np.empty((channels,), dtype=np.float32)

        t0 = time.perf_counter()
        with self._lock:
            self._ensure_loaded_locked()
            t_exec0 = time.perf_counter()
            rc = self._lib.awzeal_ts_forecast(
                self._ctx,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                channels,
                seq_len,
                ctypes.c_float(eff_zth),
                ctypes.byref(pflag),
                out_q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_max_z.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_anom_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_mean.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_std.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            exec_ms = (time.perf_counter() - t_exec0) * 1000.0
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_TS_ERR_PREEMPTED:
                self._total_preempted += 1
                raise TsPreemptedError("Time-series forecast preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_ts_forecast failed (rc={rc})")

            self._total_forecasts += 1
            self._last_latency_ms = round(exec_ms, 3)

            if self.on_demand and self.release_after_forecast:
                self._lib.awzeal_ts_unload(self._ctx)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        anomalies: list[dict[str, Any]] = []
        for c in range(channels):
            if int(out_anom_cnt[c]) > 0:
                cname = channel_names[c] if (channel_names and c < len(channel_names)) else f"ch_{c}"
                idxs = np.flatnonzero(np.abs(out_z[c]) >= eff_zth)
                for idx in idxs:
                    t_idx = int(idx)
                    anomalies.append(
                        {
                            "channel": c,
                            "channel_name": cname,
                            "timestep": t_idx,
                            "z_score": round(float(out_z[c, t_idx]), 4),
                            "value": float(arr[c, t_idx]),
                        }
                    )

        return {
            "quantiles": out_q,
            "p10": out_q[:, :, 0],
            "p50": out_q[:, :, 1],
            "p90": out_q[:, :, 2],
            "zscores": out_z,
            "channel_max_abs_z": out_max_z,
            "channel_anomaly_counts": out_anom_cnt,
            "channel_mean": out_mean,
            "channel_std": out_std,
            "anomalies": anomalies,
            "has_anomaly": len(anomalies) > 0,
            "awzeal": {
                "backend": "awzeal_ts_trt",
                "lane": "TS_LANE_P2",
                "domain": self.domain_name,
                "channels": channels,
                "seq_len": seq_len,
                "horizon_len": self.horizon_len,
                "latency_ms": round(exec_ms, 3),
                "total_ms": total_ms,
                "vram_mb": vram_mb,
                "anomaly_z_thresh": eff_zth,
            },
        }

    def detect_anomalies(
        self,
        series: Any,
        *,
        channel_names: list[str] | None = None,
        anomaly_z_thresh: float = 0.0,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run CUDA-only anomaly z-score kernel in VRAM (skips TRT forecaster)."""
        arr = _coerce_series_2d(series)
        channels, seq_len = int(arr.shape[0]), int(arr.shape[1])
        if channels > self.max_channels:
            raise ValueError(f"channels={channels} exceeds bundle max_channels={self.max_channels}")
        if seq_len > self.context_len:
            arr = np.ascontiguousarray(arr[:, -self.context_len :], dtype=np.float32)
            seq_len = self.context_len

        eff_zth = float(anomaly_z_thresh) if anomaly_z_thresh > 0.0 else self.anomaly_z_thresh
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        out_z = np.empty((channels, seq_len), dtype=np.float32)
        out_max_z = np.empty((channels,), dtype=np.float32)
        out_anom_cnt = np.empty((channels,), dtype=np.int32)

        with self._lock:
            self._ensure_loaded_locked()
            t0 = time.perf_counter()
            rc = self._lib.awzeal_ts_detect_anomalies(
                self._ctx,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                channels,
                seq_len,
                ctypes.c_float(eff_zth),
                ctypes.byref(pflag),
                out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_max_z.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_anom_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            exec_ms = (time.perf_counter() - t0) * 1000.0
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_TS_ERR_PREEMPTED:
                self._total_preempted += 1
                raise TsPreemptedError("Anomaly scan preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_ts_detect_anomalies failed (rc={rc})")
            self._total_anomaly_scans += 1
            self._last_latency_ms = round(exec_ms, 3)

        anomalies: list[dict[str, Any]] = []
        for c in range(channels):
            if int(out_anom_cnt[c]) > 0:
                cname = channel_names[c] if (channel_names and c < len(channel_names)) else f"ch_{c}"
                for idx in np.flatnonzero(np.abs(out_z[c]) >= eff_zth):
                    t_idx = int(idx)
                    anomalies.append(
                        {
                            "channel": c,
                            "channel_name": cname,
                            "timestep": t_idx,
                            "z_score": round(float(out_z[c, t_idx]), 4),
                            "value": float(arr[c, t_idx]),
                        }
                    )

        return {
            "zscores": out_z,
            "channel_max_abs_z": out_max_z,
            "channel_anomaly_counts": out_anom_cnt,
            "anomalies": anomalies,
            "has_anomaly": len(anomalies) > 0,
            "awzeal": {
                "backend": "awzeal_ts_cuda",
                "lane": "TS_LANE_P2",
                "domain": self.domain_name,
                "channels": channels,
                "seq_len": seq_len,
                "latency_ms": round(exec_ms, 3),
                "vram_mb": vram_mb,
                "anomaly_z_thresh": eff_zth,
            },
        }

    def status(self) -> dict[str, Any]:
        return {
            "plan_path": self.plan_path,
            "lib_path": self.lib_path,
            "device_id": self.device_id,
            "lane": "TS_LANE_P2",
            "domain": self.domain_name,
            "loaded": self.is_loaded(),
            "on_demand": self.on_demand,
            "vram_bytes": self.vram_bytes(),
            "vram_mb": round(self.vram_bytes() / 1048576.0, 2),
            "max_channels": self.max_channels,
            "context_len": self.context_len,
            "horizon_len": self.horizon_len,
            "num_quantiles": self.num_quantiles,
            "anomaly_z_thresh": self.anomaly_z_thresh,
            "total_forecasts": self._total_forecasts,
            "total_anomaly_scans": self._total_anomaly_scans,
            "total_preempted": self._total_preempted,
            "last_latency_ms": self._last_latency_ms,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="AwzealTsEngine CLI smoke benchmark")
    ap.add_argument("--plan", default=DEFAULT_TS_PLAN, help="Path to AWTS v1 .plan bundle")
    ap.add_argument("--lib", default=DEFAULT_TS_LIB, help="Path to libawzeal_ts.so")
    ap.add_argument("--on-demand", action="store_true", default=False, help="Enable on-demand 0 MiB idle VRAM")
    ap.add_argument("--channels", type=int, default=6, help="Number of telemetry channels")
    ap.add_argument("--iters", type=int, default=10, help="Benchmark iterations")
    args = ap.parse_args()

    eng = AwzealTsEngine(args.plan, lib_path=args.lib, on_demand=args.on_demand)
    try:
        rng = np.random.default_rng(42)
        x = rng.normal(loc=50.0, scale=1.5, size=(args.channels, eng.context_len)).astype(np.float32)
        x[0, -5] += 25.0  # inject thermal spike
        eng.forecast(x)  # warmup
        lats = []
        for _ in range(max(1, args.iters)):
            res = eng.forecast(x)
            lats.append(res["awzeal"]["latency_ms"])
        summary = {
            "status": eng.status(),
            "median_latency_ms": round(float(np.median(lats)), 3),
            "min_latency_ms": round(float(np.min(lats)), 3),
            "has_anomaly": res["has_anomaly"],
            "anomaly_count": len(res["anomalies"]),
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
