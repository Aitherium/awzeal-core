#!/usr/bin/env python3
"""awzeal_flow_engine — Plane 1 Native CUDA + TensorRT 10.13 Optical Flow
+ 60/120 fps Frame Interpolation Engine.

Wraps `/opt/awzeal/out-bonsai/libawzeal_flow.so` (single mmap'd `"AWFL"` v1 `.plan`
bundle: RIFE/RAFT-style bidirectional flow + occlusion mask TRT engine + optional
`refine_net` + CUDA bilinear backward-warp & occlusion-blended intermediate RGB8
synthesis kernel + GPU motion-vector stats + pure-C RGB8 PNG encoder).

Features:
  - Zero PyTorch, zero PIL, zero OpenCV, zero onnxruntime at inference time.
  - `FLOW_LANE_P2` priority lane with atomic P0 preemption flag (`preempt()`)
    checked before upload, after `flow_net`, after `refine_net`, and between
    multi-step frames so interactive voice/LLM never stalls.
  - `--on-demand` instant VRAM release (`unload()` -> 0 MiB VRAM when idle).
  - Single-step arbitrary timestep (`t=0.5`, etc.) and multi-step `2x` / `4x`
    (60/120/240 fps) interpolation with pure-C PNG encoding and motion-vector stats.
"""
from __future__ import annotations

import base64
import ctypes
import os
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_FLOW_LIB = "/opt/awzeal/out-bonsai/libawzeal_flow.so"
DEFAULT_FLOW_PLAN = "/opt/awzeal/out-bonsai/flow-rife-sm120.plan"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"

AWFL_MAGIC = 0x4C465741  # "AWFL" little-endian
AWFL_VERSION = 1
AWFL_HEADER_SIZE = 128
AWFL_HEADER_FMT = "<IIQQQQIIIIffI60s"
assert struct.calcsize(AWFL_HEADER_FMT) == AWFL_HEADER_SIZE

AWFL_FLAG_HAS_REFINE = 1 << 0
AWFL_FLAG_NORMALIZED_FLOW = 1 << 1
AWFL_FLAG_SUPPORTS_TIMESTEP = 1 << 2

FLOW_LANE_P2 = 2
AWZEAL_FLOW_ERR_PREEMPTED = -100


class FlowPreemptedError(RuntimeError):
    """Raised when P0 interactive voice/LLM preempts an in-flight P2 optical flow job."""


class FlowInsufficientVRAMError(RuntimeError):
    """Raised when free GPU VRAM is below the safety floor."""


def _preload_trt_libs() -> None:
    """Ensure libnvinfer.so.10 is loaded with RTLD_GLOBAL before loading libawzeal_flow.so."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    lib_p = trt_dir / "libnvinfer.so.10"
    if lib_p.is_file():
        try:
            ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _bind_flow_lib(lib_path: str | Path) -> ctypes.CDLL:
    _preload_trt_libs()
    lib = ctypes.CDLL(str(lib_path))

    lib.awzeal_flow_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_flow_load.restype = ctypes.c_void_p

    lib.awzeal_flow_reload.argtypes = [ctypes.c_void_p]
    lib.awzeal_flow_reload.restype = ctypes.c_int

    lib.awzeal_flow_is_loaded.argtypes = [ctypes.c_void_p]
    lib.awzeal_flow_is_loaded.restype = ctypes.c_int

    lib.awzeal_flow_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.awzeal_flow_vram_bytes.restype = ctypes.c_size_t

    lib.awzeal_flow_get_dims.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.awzeal_flow_get_dims.restype = ctypes.c_int

    lib.awzeal_flow_interpolate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_flow_interpolate.restype = ctypes.c_int

    lib.awzeal_flow_interpolate_multi.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_flow_interpolate_multi.restype = ctypes.c_int

    lib.awzeal_flow_encode_rgb8_png.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.awzeal_flow_encode_rgb8_png.restype = ctypes.c_int

    lib.awzeal_flow_unload.argtypes = [ctypes.c_void_p]
    lib.awzeal_flow_unload.restype = None

    lib.awzeal_flow_close.argtypes = [ctypes.c_void_p]
    lib.awzeal_flow_close.restype = None

    if hasattr(lib, "awzeal_flow_build_selftest_plan"):
        lib.awzeal_flow_build_selftest_plan.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.awzeal_flow_build_selftest_plan.restype = ctypes.c_int

    return lib


def _stats8_to_dict(arr: np.ndarray) -> dict[str, float]:
    return {
        "mean_mag_px": float(arr[0]),
        "max_mag_px": float(arr[1]),
        "mean_fx0": float(arr[2]),
        "mean_fy0": float(arr[3]),
        "mean_fx1": float(arr[4]),
        "mean_fy1": float(arr[5]),
        "mean_occlusion": float(arr[6]),
        "high_motion_ratio": float(arr[7]),
    }


class AwzealFlowEngine:
    """Plane 1 Native CUDA + TensorRT 10.13 Optical Flow & Frame Interpolation Engine (FLOW_LANE_P2)."""

    def __init__(
        self,
        plan_path: str | Path,
        lib_path: str | Path = DEFAULT_FLOW_LIB,
        *,
        device_id: int = 0,
        on_demand: bool = True,
        idle_unload_s: float = 60.0,
        release_after_infer: bool = False,
    ) -> None:
        self.plan_path = str(plan_path)
        self.lib_path = str(lib_path)
        self.device_id = int(device_id)
        self.on_demand = bool(on_demand)
        self.idle_unload_s = max(0.0, float(idle_unload_s))
        self.release_after_infer = bool(release_after_infer)

        if not Path(self.plan_path).is_file():
            raise FileNotFoundError(f"Flow AWFL .plan not found: {self.plan_path}")
        if not Path(self.lib_path).is_file():
            raise FileNotFoundError(f"libawzeal_flow.so not found: {self.lib_path}")

        self._lib = _bind_flow_lib(self.lib_path)
        self._ctx: int | None = None
        self._lock = threading.Lock()
        self._preempt_flag = ctypes.c_int(0)

        self.frame_w = 256
        self.frame_h = 256
        self.out_channels = 5
        self.default_fps = 120
        self.flow_scale = 8.0
        self.max_flow_px = 32.0
        self.has_refine = False
        self._peek_awfl_header()

        self._last_used = 0.0
        self._total_frames = 0
        self._total_preempted = 0
        self._last_latency_ms = 0.0
        self._closed = False

        if not self.on_demand:
            self._ensure_loaded_locked()

    def _peek_awfl_header(self) -> None:
        """Read the 128-byte AWFL header without loading GPU engines."""
        try:
            with open(self.plan_path, "rb") as fp:
                raw = fp.read(AWFL_HEADER_SIZE)
            if len(raw) < AWFL_HEADER_SIZE:
                return
            (
                magic,
                _ver,
                _f_off,
                _f_sz,
                _r_off,
                r_sz,
                fh,
                fw,
                och,
                fps,
                fscale,
                fmax,
                _flags,
                _res,
            ) = struct.unpack(AWFL_HEADER_FMT, raw)
            if magic == AWFL_MAGIC:
                if fw > 0:
                    self.frame_w = int(fw)
                if fh > 0:
                    self.frame_h = int(fh)
                if och > 0:
                    self.out_channels = int(och)
                if fps > 0:
                    self.default_fps = int(fps)
                if fscale > 0.0:
                    self.flow_scale = float(fscale)
                if fmax > 0.0:
                    self.max_flow_px = float(fmax)
                self.has_refine = bool(r_sz > 0)
        except Exception:
            pass

    def _query_dims_locked(self) -> None:
        if not self._ctx:
            return
        fw = ctypes.c_int(0)
        fh = ctypes.c_int(0)
        och = ctypes.c_int(0)
        fps = ctypes.c_int(0)
        href = ctypes.c_int(0)
        rc = self._lib.awzeal_flow_get_dims(
            self._ctx,
            ctypes.byref(fw),
            ctypes.byref(fh),
            ctypes.byref(och),
            ctypes.byref(fps),
            ctypes.byref(href),
        )
        if rc == 0:
            self.frame_w = int(fw.value)
            self.frame_h = int(fh.value)
            self.out_channels = int(och.value)
            self.default_fps = int(fps.value)
            self.has_refine = bool(href.value)

    def _ensure_loaded_locked(self) -> None:
        if self._closed:
            raise RuntimeError("AwzealFlowEngine is closed")
        if self._ctx is None:
            ctx = self._lib.awzeal_flow_load(self.plan_path.encode("utf-8"), self.device_id)
            if not ctx:
                raise RuntimeError(f"awzeal_flow_load failed for {self.plan_path}")
            self._ctx = int(ctx)
            self._query_dims_locked()
        elif not self._lib.awzeal_flow_is_loaded(self._ctx):
            rc = self._lib.awzeal_flow_reload(self._ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_flow_reload failed (rc={rc})")
            self._query_dims_locked()

    def preempt(self) -> None:
        """Signal P0 preemption to abort an in-flight P2 optical flow job."""
        self._preempt_flag.value = 1

    def clear_preempt(self) -> None:
        self._preempt_flag.value = 0

    def is_loaded(self) -> bool:
        return bool(self._ctx and self._lib.awzeal_flow_is_loaded(self._ctx))

    def vram_bytes(self) -> int:
        if not self._ctx:
            return 0
        return int(self._lib.awzeal_flow_vram_bytes(self._ctx))

    def unload(self) -> None:
        """Release all GPU VRAM immediately (0 MiB idle) while keeping mmap handle ready."""
        with self._lock:
            if self._ctx:
                self._lib.awzeal_flow_unload(self._ctx)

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
                self._lib.awzeal_flow_close(self._ctx)
                self._ctx = None

    def encode_rgb8_png(self, rgb_hwc: np.ndarray) -> bytes:
        """Encode HWC uint8 RGB8 frame to valid PNG using pure-C encoder (zero PIL/zlib)."""
        arr = np.ascontiguousarray(rgb_hwc, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected HWC uint8 RGB array [H, W, 3], got shape {arr.shape}")
        h, w = int(arr.shape[0]), int(arr.shape[1])
        row_bytes = w * 3
        raw_len = h * (1 + row_bytes)
        n_blocks = max(1, (raw_len + 65534) // 65535)
        cap = 8 + 25 + 12 + (2 + raw_len + n_blocks * 5 + 4) + 12 + 64
        out_arr = np.empty((cap,), dtype=np.uint8)
        out_len = ctypes.c_size_t(0)
        rc = self._lib.awzeal_flow_encode_rgb8_png(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w,
            h,
            out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(cap),
            ctypes.byref(out_len),
        )
        if rc != 0:
            raise RuntimeError(f"awzeal_flow_encode_rgb8_png failed (rc={rc})")
        return out_arr[: int(out_len.value)].tobytes()

    def interpolate(
        self,
        frame0_rgb: np.ndarray,
        frame1_rgb: np.ndarray,
        *,
        timestep: float = 0.5,
        return_flow: bool = False,
        return_mask: bool = False,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run native CUDA+TRT bidirectional optical flow + backward-warp synthesis at timestep `t`."""
        f0 = np.ascontiguousarray(frame0_rgb, dtype=np.uint8)
        f1 = np.ascontiguousarray(frame1_rgb, dtype=np.uint8)
        if f0.ndim != 3 or f0.shape[2] != 3:
            raise ValueError(f"Expected frame0 [H, W, 3] uint8, got {f0.shape}")
        if f1.shape != f0.shape:
            raise ValueError(f"frame0 and frame1 shapes must match, got {f0.shape} vs {f1.shape}")
        src_h, src_w = int(f0.shape[0]), int(f0.shape[1])
        t = float(min(max(timestep, 0.0), 1.0))

        t0 = time.perf_counter()
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        with self._lock:
            self._ensure_loaded_locked()
            fh, fw = self.frame_h, self.frame_w

            out_rgb = np.empty((fh, fw, 3), dtype=np.uint8)
            stats_arr = np.empty((8,), dtype=np.float32)

            flow_arr: np.ndarray | None = None
            flow_ptr = ctypes.POINTER(ctypes.c_float)()
            if return_flow:
                flow_arr = np.empty((4, fh, fw), dtype=np.float32)
                flow_ptr = flow_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

            mask_arr: np.ndarray | None = None
            mask_ptr = ctypes.POINTER(ctypes.c_float)()
            if return_mask:
                mask_arr = np.empty((fh, fw), dtype=np.float32)
                mask_ptr = mask_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

            rc = self._lib.awzeal_flow_interpolate(
                self._ctx,
                f0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                f1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                src_w,
                src_h,
                ctypes.c_float(t),
                ctypes.byref(pflag),
                out_rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                flow_ptr,
                mask_ptr,
                stats_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )

            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_FLOW_ERR_PREEMPTED:
                self._total_preempted += 1
                raise FlowPreemptedError("Optical flow interpolation preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_flow_interpolate failed (rc={rc})")

            dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            self._total_frames += 1
            self._last_latency_ms = dt_ms

            if self.on_demand and self.release_after_infer:
                self._lib.awzeal_flow_unload(self._ctx)

        motion_stats = _stats8_to_dict(stats_arr)
        meta: dict[str, Any] = {
            "backend": "awzeal_flow_trt",
            "lane": "FLOW_LANE_P2",
            "frame_width": fw,
            "frame_height": fh,
            "timestep": t,
            "default_fps": self.default_fps,
            "has_refine": self.has_refine,
            "latency_ms": dt_ms,
            "vram_mb": vram_mb,
            "motion_stats": motion_stats,
        }
        return {
            "frame_rgb": out_rgb,
            "flow4": flow_arr,
            "mask": mask_arr,
            "motion_stats": motion_stats,
            "meta": meta,
        }

    def interpolate_multi(
        self,
        frame0_rgb: np.ndarray,
        frame1_rgb: np.ndarray,
        *,
        factor: int = 2,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Multi-step 2x (1 frame @ t=0.5) / 4x (3 frames @ t=0.25,0.5,0.75) interpolation."""
        eff_factor = int(factor)
        if eff_factor < 2:
            raise ValueError(f"factor must be >= 2, got {factor}")

        f0 = np.ascontiguousarray(frame0_rgb, dtype=np.uint8)
        f1 = np.ascontiguousarray(frame1_rgb, dtype=np.uint8)
        if f0.ndim != 3 or f0.shape[2] != 3:
            raise ValueError(f"Expected frame0 [H, W, 3] uint8, got {f0.shape}")
        if f1.shape != f0.shape:
            raise ValueError(f"frame0 and frame1 shapes must match, got {f0.shape} vs {f1.shape}")
        src_h, src_w = int(f0.shape[0]), int(f0.shape[1])

        t0 = time.perf_counter()
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag
        n_mid = eff_factor - 1

        with self._lock:
            self._ensure_loaded_locked()
            fh, fw = self.frame_h, self.frame_w

            out_frames = np.empty((n_mid, fh, fw, 3), dtype=np.uint8)
            stats_arr = np.empty((n_mid, 8), dtype=np.float32)

            rc = self._lib.awzeal_flow_interpolate_multi(
                self._ctx,
                f0.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                f1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                src_w,
                src_h,
                eff_factor,
                ctypes.byref(pflag),
                out_frames.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                stats_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )

            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_FLOW_ERR_PREEMPTED:
                self._total_preempted += 1
                raise FlowPreemptedError("Multi-step optical flow preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_flow_interpolate_multi failed (rc={rc})")

            dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            ms_per_frame = round(dt_ms / float(n_mid), 3)
            self._total_frames += n_mid
            self._last_latency_ms = ms_per_frame

            if self.on_demand and self.release_after_infer:
                self._lib.awzeal_flow_unload(self._ctx)

        timesteps = [k / float(eff_factor) for k in range(1, eff_factor)]
        stats_list = [_stats8_to_dict(stats_arr[i]) for i in range(n_mid)]
        meta: dict[str, Any] = {
            "backend": "awzeal_flow_trt",
            "lane": "FLOW_LANE_P2",
            "factor": eff_factor,
            "num_interpolated": n_mid,
            "timesteps": timesteps,
            "frame_width": fw,
            "frame_height": fh,
            "total_latency_ms": dt_ms,
            "ms_per_frame": ms_per_frame,
            "vram_mb": vram_mb,
        }
        return {
            "frames_rgb": [out_frames[i] for i in range(n_mid)],
            "timesteps": timesteps,
            "motion_stats": stats_list,
            "meta": meta,
        }

    def interpolate_payload(
        self,
        frame0_rgb: np.ndarray,
        frame1_rgb: np.ndarray,
        *,
        factor: int = 2,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """High-level payload with base64 PNG-encoded interpolated frames + motion-vector stats."""
        res = self.interpolate_multi(
            frame0_rgb,
            frame1_rgb,
            factor=factor,
            preempt_flag=preempt_flag,
        )
        pngs_b64: list[str] = []
        png_sizes: list[int] = []
        for fr in res["frames_rgb"]:
            png_bytes = self.encode_rgb8_png(fr)
            png_sizes.append(len(png_bytes))
            pngs_b64.append(base64.b64encode(png_bytes).decode("ascii"))
        meta = dict(res["meta"])
        meta["png_bytes"] = png_sizes
        return {
            "created": int(time.time()),
            "frames_png_b64": pngs_b64,
            "timesteps": res["timesteps"],
            "motion_stats": res["motion_stats"],
            "awzeal": meta,
        }

    def status(self) -> dict[str, Any]:
        return {
            "ready": not self._closed,
            "loaded": self.is_loaded(),
            "on_demand": self.on_demand,
            "plan_path": self.plan_path,
            "lane": "FLOW_LANE_P2",
            "frame_width": self.frame_w,
            "frame_height": self.frame_h,
            "out_channels": self.out_channels,
            "default_fps": self.default_fps,
            "has_refine": self.has_refine,
            "vram_mb": round(self.vram_bytes() / 1048576.0, 2),
            "total_frames": self._total_frames,
            "total_preempted": self._total_preempted,
            "last_latency_ms": self._last_latency_ms,
        }
