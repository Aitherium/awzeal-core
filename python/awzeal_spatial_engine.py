#!/usr/bin/env python3
"""awzeal_spatial_engine — Plane 1 Native CUDA + TensorRT 10.13 Real-Time Depth
+ Single-Image 3D Point-Cloud / Mesh-Out Engine.

Wraps `/opt/awzeal/out-bonsai/libawzeal_spatial.so` (single mmap'd `"AWSP"` v1 `.plan`
bundle: `depth_net` + optional `triplane_net` + CUDA depth-to-XYZ unprojection kernel
+ pure-C 16-bit depth PNG encoder + pure-C binary/ASCII PLY emitter).

Features:
  - Zero PyTorch, zero PIL, zero Open3D, zero onnxruntime at inference time.
  - `SPATIAL_LANE_P2` priority lane with atomic P0 preemption flag (`preempt()`)
    checked between `depth_net`, `triplane_net`, and unprojection stages so
    interactive voice/LLM never stalls.
  - `--on-demand` instant VRAM release (`unload()` -> 0 MiB VRAM when idle).
  - Real-time 16-bit depth PNG + binary/ASCII PLY point-cloud / grid-mesh export.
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

DEFAULT_SPATIAL_LIB = "/opt/awzeal/out-bonsai/libawzeal_spatial.so"
DEFAULT_SPATIAL_PLAN = "/opt/awzeal/out-bonsai/spatial-depth-triplane-sm120.plan"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"

AWSP_MAGIC = 0x50535741  # "AWSP" little-endian
AWSP_VERSION = 1
AWSP_HEADER_SIZE = 128
AWSP_HEADER_FMT = "<IIQQQQIIIIIIffffI44s"
assert struct.calcsize(AWSP_HEADER_FMT) == AWSP_HEADER_SIZE

AWSP_FLAG_DISPARITY = 1 << 0
AWSP_FLAG_TRIPLANE = 1 << 1

SPATIAL_LANE_P2 = 2
AWZEAL_SPATIAL_ERR_PREEMPTED = -100


class SpatialPreemptedError(RuntimeError):
    """Raised when P0 interactive voice/LLM preempts an in-flight P2 spatial inference."""


class SpatialInsufficientVRAMError(RuntimeError):
    """Raised when free GPU VRAM is below the safety floor."""


def _preload_trt_libs() -> None:
    """Ensure libnvinfer.so.10 is loaded with RTLD_GLOBAL before loading libawzeal_spatial.so."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    lib_p = trt_dir / "libnvinfer.so.10"
    if lib_p.is_file():
        try:
            ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _bind_spatial_lib(lib_path: str | Path) -> ctypes.CDLL:
    _preload_trt_libs()
    lib = ctypes.CDLL(str(lib_path))

    lib.awzeal_spatial_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_spatial_load.restype = ctypes.c_void_p

    lib.awzeal_spatial_reload.argtypes = [ctypes.c_void_p]
    lib.awzeal_spatial_reload.restype = ctypes.c_int

    lib.awzeal_spatial_is_loaded.argtypes = [ctypes.c_void_p]
    lib.awzeal_spatial_is_loaded.restype = ctypes.c_int

    lib.awzeal_spatial_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.awzeal_spatial_vram_bytes.restype = ctypes.c_size_t

    lib.awzeal_spatial_get_dims.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.awzeal_spatial_get_dims.restype = ctypes.c_int

    lib.awzeal_spatial_infer.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_spatial_infer.restype = ctypes.c_int

    lib.awzeal_spatial_encode_depth_png16.argtypes = [
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.awzeal_spatial_encode_depth_png16.restype = ctypes.c_int

    lib.awzeal_spatial_emit_ply.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.awzeal_spatial_emit_ply.restype = ctypes.c_int

    lib.awzeal_spatial_unload.argtypes = [ctypes.c_void_p]
    lib.awzeal_spatial_unload.restype = None

    lib.awzeal_spatial_close.argtypes = [ctypes.c_void_p]
    lib.awzeal_spatial_close.restype = None

    if hasattr(lib, "awzeal_spatial_build_selftest_plan"):
        lib.awzeal_spatial_build_selftest_plan.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.awzeal_spatial_build_selftest_plan.restype = ctypes.c_int

    return lib


class AwzealSpatialEngine:
    """Plane 1 Native CUDA + TensorRT 10.13 Depth + 3D Point-Cloud / Mesh Engine (SPATIAL_LANE_P2)."""

    def __init__(
        self,
        plan_path: str | Path,
        lib_path: str | Path = DEFAULT_SPATIAL_LIB,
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
            raise FileNotFoundError(f"Spatial AWSP .plan not found: {self.plan_path}")
        if not Path(self.lib_path).is_file():
            raise FileNotFoundError(f"libawzeal_spatial.so not found: {self.lib_path}")

        self._lib = _bind_spatial_lib(self.lib_path)
        self._ctx: int | None = None
        self._lock = threading.Lock()
        self._preempt_flag = ctypes.c_int(0)

        self.input_w = 256
        self.input_h = 256
        self.depth_w = 256
        self.depth_h = 256
        self.triplane_res = 0
        self.triplane_channels = 0
        self.has_triplane = False
        self.default_fov_deg = 60.0
        self.depth_min = 0.2
        self.depth_max = 8.0
        self._peek_awsp_header()

        self._last_used = 0.0
        self._total_inferred = 0
        self._total_preempted = 0
        self._last_latency_ms = 0.0
        self._closed = False

        if not self.on_demand:
            self._ensure_loaded_locked()

    def _peek_awsp_header(self) -> None:
        """Read the 128-byte AWSP header without loading GPU engines."""
        try:
            with open(self.plan_path, "rb") as fp:
                raw = fp.read(AWSP_HEADER_SIZE)
            if len(raw) < AWSP_HEADER_SIZE:
                return
            (
                magic,
                _ver,
                _d_off,
                _d_sz,
                _t_off,
                t_sz,
                in_h,
                in_w,
                dh,
                dw,
                tres,
                tch,
                fov,
                dmin,
                dmax,
                _dscale,
                _flags,
                _res,
            ) = struct.unpack(AWSP_HEADER_FMT, raw)
            if magic == AWSP_MAGIC:
                if in_w > 0:
                    self.input_w = int(in_w)
                if in_h > 0:
                    self.input_h = int(in_h)
                if dw > 0:
                    self.depth_w = int(dw)
                if dh > 0:
                    self.depth_h = int(dh)
                self.triplane_res = int(tres)
                self.triplane_channels = int(tch)
                self.has_triplane = bool(t_sz > 0 and tres > 0 and tch > 0)
                if fov > 5.0:
                    self.default_fov_deg = float(fov)
                if dmin > 0.0:
                    self.depth_min = float(dmin)
                if dmax > self.depth_min:
                    self.depth_max = float(dmax)
        except Exception:
            pass

    def _query_dims_locked(self) -> None:
        if not self._ctx:
            return
        in_w = ctypes.c_int(0)
        in_h = ctypes.c_int(0)
        dw = ctypes.c_int(0)
        dh = ctypes.c_int(0)
        tres = ctypes.c_int(0)
        tch = ctypes.c_int(0)
        ht = ctypes.c_int(0)
        rc = self._lib.awzeal_spatial_get_dims(
            self._ctx,
            ctypes.byref(in_w),
            ctypes.byref(in_h),
            ctypes.byref(dw),
            ctypes.byref(dh),
            ctypes.byref(tres),
            ctypes.byref(tch),
            ctypes.byref(ht),
        )
        if rc == 0:
            self.input_w = int(in_w.value)
            self.input_h = int(in_h.value)
            self.depth_w = int(dw.value)
            self.depth_h = int(dh.value)
            self.triplane_res = int(tres.value)
            self.triplane_channels = int(tch.value)
            self.has_triplane = bool(ht.value)

    def _ensure_loaded_locked(self) -> None:
        if self._closed:
            raise RuntimeError("AwzealSpatialEngine is closed")
        if self._ctx is None:
            ctx = self._lib.awzeal_spatial_load(self.plan_path.encode("utf-8"), self.device_id)
            if not ctx:
                raise RuntimeError(f"awzeal_spatial_load failed for {self.plan_path}")
            self._ctx = int(ctx)
            self._query_dims_locked()
        elif not self._lib.awzeal_spatial_is_loaded(self._ctx):
            rc = self._lib.awzeal_spatial_reload(self._ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_spatial_reload failed (rc={rc})")
            self._query_dims_locked()

    def preempt(self) -> None:
        """Signal P0 preemption to abort an in-flight P2 spatial inference."""
        self._preempt_flag.value = 1

    def clear_preempt(self) -> None:
        self._preempt_flag.value = 0

    def is_loaded(self) -> bool:
        return bool(self._ctx and self._lib.awzeal_spatial_is_loaded(self._ctx))

    def vram_bytes(self) -> int:
        if not self._ctx:
            return 0
        return int(self._lib.awzeal_spatial_vram_bytes(self._ctx))

    def unload(self) -> None:
        """Release all GPU VRAM immediately (0 MiB idle) while keeping mmap handle ready."""
        with self._lock:
            if self._ctx:
                self._lib.awzeal_spatial_unload(self._ctx)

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
                self._lib.awzeal_spatial_close(self._ctx)
                self._ctx = None

    def encode_depth_png16(self, depth_u16: np.ndarray) -> bytes:
        """Encode 2D uint16 depth map to 16-bit grayscale PNG using pure-C encoder."""
        arr = np.ascontiguousarray(depth_u16, dtype=np.uint16)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D uint16 depth array, got shape {arr.shape}")
        h, w = int(arr.shape[0]), int(arr.shape[1])
        row_bytes = w * 2
        raw_len = h * (1 + row_bytes)
        n_blocks = max(1, (raw_len + 65534) // 65535)
        cap = 8 + 25 + 12 + (2 + raw_len + n_blocks * 5 + 4) + 12 + 64
        out_arr = np.empty((cap,), dtype=np.uint8)
        out_len = ctypes.c_size_t(0)
        rc = self._lib.awzeal_spatial_encode_depth_png16(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            w,
            h,
            out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(cap),
            ctypes.byref(out_len),
        )
        if rc != 0:
            raise RuntimeError(f"awzeal_spatial_encode_depth_png16 failed (rc={rc})")
        return out_arr[: int(out_len.value)].tobytes()

    def emit_ply(
        self,
        xyz: np.ndarray,
        rgb: np.ndarray | None = None,
        *,
        stride: int = 1,
        binary: bool = True,
        emit_mesh: bool = False,
        max_edge_jump: float = 0.5,
    ) -> tuple[bytes, int, int]:
        """Emit binary or ASCII PLY point-cloud / grid-mesh via pure-C emitter."""
        xyz_c = np.ascontiguousarray(xyz, dtype=np.float32)
        if xyz_c.ndim != 3 or xyz_c.shape[2] != 3:
            raise ValueError(f"Expected xyz shape [H, W, 3], got {xyz_c.shape}")
        h, w = int(xyz_c.shape[0]), int(xyz_c.shape[1])
        eff_stride = max(1, int(stride))
        gw = (w + eff_stride - 1) // eff_stride
        gh = (h + eff_stride - 1) // eff_stride
        n_verts_est = gw * gh
        n_faces_est = 2 * max(0, gw - 1) * max(0, gh - 1) if emit_mesh else 0

        if binary:
            cap = 1024 + n_verts_est * 16 + n_faces_est * 16
        else:
            cap = 1024 + n_verts_est * 64 + n_faces_est * 36

        rgb_ptr = ctypes.POINTER(ctypes.c_uint8)()
        rgb_c: np.ndarray | None = None
        if rgb is not None:
            rgb_c = np.ascontiguousarray(rgb, dtype=np.uint8)
            if rgb_c.shape != (h, w, 3):
                raise ValueError(f"Expected rgb shape {(h, w, 3)}, got {rgb_c.shape}")
            rgb_ptr = rgb_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        out_arr = np.empty((cap,), dtype=np.uint8)
        out_len = ctypes.c_size_t(0)
        num_verts = ctypes.c_uint32(0)
        num_faces = ctypes.c_uint32(0)

        rc = self._lib.awzeal_spatial_emit_ply(
            xyz_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            rgb_ptr,
            w,
            h,
            eff_stride,
            1 if binary else 0,
            1 if emit_mesh else 0,
            ctypes.c_float(float(max_edge_jump)),
            out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(cap),
            ctypes.byref(out_len),
            ctypes.byref(num_verts),
            ctypes.byref(num_faces),
        )
        if rc != 0:
            raise RuntimeError(f"awzeal_spatial_emit_ply failed (rc={rc})")
        return (
            out_arr[: int(out_len.value)].tobytes(),
            int(num_verts.value),
            int(num_faces.value),
        )

    def infer(
        self,
        rgb_hwc: np.ndarray,
        *,
        fov_deg: float | None = None,
        depth_min: float | None = None,
        depth_max: float | None = None,
        run_triplane: bool = True,
        return_triplane: bool = False,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run native CUDA+TRT depth + optional triplane + XYZ unprojection."""
        rgb = np.ascontiguousarray(rgb_hwc, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected HWC uint8 RGB image [H, W, 3], got {rgb.shape}")
        src_h, src_w = int(rgb.shape[0]), int(rgb.shape[1])

        t0 = time.perf_counter()
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        with self._lock:
            self._ensure_loaded_locked()

            dh, dw = self.depth_h, self.depth_w
            eff_fov = float(fov_deg) if fov_deg is not None else self.default_fov_deg
            eff_dmin = float(depth_min) if depth_min is not None else self.depth_min
            eff_dmax = float(depth_max) if depth_max is not None else self.depth_max
            eff_tri = bool(run_triplane and self.has_triplane)

            depth_f32 = np.empty((dh, dw), dtype=np.float32)
            depth_u16 = np.empty((dh, dw), dtype=np.uint16)
            xyz_f32 = np.empty((dh, dw, 3), dtype=np.float32)
            depth_rgb8 = np.empty((dh, dw, 3), dtype=np.uint8)

            tri_arr: np.ndarray | None = None
            tri_ptr = ctypes.POINTER(ctypes.c_float)()
            if return_triplane and eff_tri and self.triplane_res > 0 and self.triplane_channels > 0:
                tri_arr = np.empty((3 * self.triplane_channels, self.triplane_res, self.triplane_res), dtype=np.float32)
                tri_ptr = tri_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

            rc = self._lib.awzeal_spatial_infer(
                self._ctx,
                rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                src_w,
                src_h,
                ctypes.c_float(eff_fov),
                ctypes.c_float(eff_dmin),
                ctypes.c_float(eff_dmax),
                1 if eff_tri else 0,
                ctypes.byref(pflag),
                depth_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                depth_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                xyz_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                depth_rgb8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                tri_ptr,
            )

            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_SPATIAL_ERR_PREEMPTED:
                self._total_preempted += 1
                raise SpatialPreemptedError("Spatial inference preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_spatial_infer failed (rc={rc})")

            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._total_inferred += 1
            self._last_latency_ms = dt_ms

            if self.on_demand and self.release_after_infer:
                self._lib.awzeal_spatial_unload(self._ctx)

        meta: dict[str, Any] = {
            "backend": "awzeal_spatial_trt",
            "lane": "SPATIAL_LANE_P2",
            "input_width": self.input_w,
            "input_height": self.input_h,
            "depth_width": dw,
            "depth_height": dh,
            "has_triplane": self.has_triplane,
            "triplane_ran": eff_tri,
            "fov_deg": eff_fov,
            "depth_min": eff_dmin,
            "depth_max": eff_dmax,
            "latency_ms": dt_ms,
            "vram_mb": vram_mb,
        }
        return {
            "depth_f32": depth_f32,
            "depth_u16": depth_u16,
            "xyz": xyz_f32,
            "rgb": depth_rgb8,
            "triplanes": tri_arr,
            "meta": meta,
        }

    def infer_spatial_payload(
        self,
        rgb_hwc: np.ndarray,
        *,
        fov_deg: float | None = None,
        depth_min: float | None = None,
        depth_max: float | None = None,
        run_triplane: bool = True,
        ply_stride: int = 1,
        ply_binary: bool = True,
        emit_mesh: bool = True,
        max_edge_jump: float = 0.5,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """High-level spatial response with base64 16-bit depth PNG + PLY point-cloud/mesh."""
        res = self.infer(
            rgb_hwc,
            fov_deg=fov_deg,
            depth_min=depth_min,
            depth_max=depth_max,
            run_triplane=run_triplane,
            preempt_flag=preempt_flag,
        )
        png16 = self.encode_depth_png16(res["depth_u16"])
        ply_bytes, num_verts, num_faces = self.emit_ply(
            res["xyz"],
            res["rgb"],
            stride=ply_stride,
            binary=ply_binary,
            emit_mesh=emit_mesh,
            max_edge_jump=max_edge_jump,
        )
        meta = dict(res["meta"])
        meta["depth_png16_bytes"] = len(png16)
        meta["ply_bytes"] = len(ply_bytes)
        meta["ply_format"] = "binary_little_endian" if ply_binary else "ascii"
        meta["num_vertices"] = num_verts
        meta["num_faces"] = num_faces
        return {
            "created": int(time.time()),
            "depth_png16_b64": base64.b64encode(png16).decode("ascii"),
            "ply_b64": base64.b64encode(ply_bytes).decode("ascii"),
            "awzeal": meta,
        }

    def status(self) -> dict[str, Any]:
        return {
            "ready": not self._closed,
            "loaded": self.is_loaded(),
            "on_demand": self.on_demand,
            "plan_path": self.plan_path,
            "lane": "SPATIAL_LANE_P2",
            "input_width": self.input_w,
            "input_height": self.input_h,
            "depth_width": self.depth_w,
            "depth_height": self.depth_h,
            "triplane_res": self.triplane_res,
            "triplane_channels": self.triplane_channels,
            "has_triplane": self.has_triplane,
            "vram_mb": round(self.vram_bytes() / 1048576.0, 2),
            "total_inferred": self._total_inferred,
            "total_preempted": self._total_preempted,
            "last_latency_ms": self._last_latency_ms,
        }
