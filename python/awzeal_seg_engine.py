#!/usr/bin/env python3
"""awzeal_seg_engine — Plane 1 Native CUDA + TensorRT 10.13 Promptable Segmentation
& Live Alpha Matting Engine (SAM-2 / BiRefNet-class).

Wraps `/opt/awzeal/out-bonsai/libawzeal_seg.so` (single mmap'd `"AWSG"` v1 `.plan`
bundle: `img_enc` + optional `mask_dec` TRT engines + CUDA GPU prompt rasterizer
+ CUDA RGBA foreground composite/matting kernel + pure-C RGBA PNG encoder).

Features:
  - Zero PyTorch, zero PIL, zero OpenCV, zero onnxruntime at inference time.
  - `SEG_LANE_P2` priority lane with atomic P0 preemption flag (`preempt()`)
    checked between `img_enc`, `mask_dec`, and alpha matting stages so
    interactive voice/LLM never stalls.
  - `--on-demand` instant VRAM release (`unload()` -> 0 MiB VRAM when idle).
  - Promptable positive/negative click points + bounding boxes + green-screen-less
    background removal with RGBA cutout / solid-background composite + pure-C RGBA PNG.
"""
from __future__ import annotations

import base64
import ctypes
import os
import struct
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

DEFAULT_SEG_LIB = "/opt/awzeal/out-bonsai/libawzeal_seg.so"
DEFAULT_SEG_PLAN = "/opt/awzeal/out-bonsai/seg-matting-sm120.plan"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"

AWSG_MAGIC = 0x47535741  # "AWSG" little-endian
AWSG_VERSION = 1
AWSG_HEADER_SIZE = 128
AWSG_HEADER_FMT = "<IIQQQQIIIIIIIIIffI40s"
assert struct.calcsize(AWSG_HEADER_FMT) == AWSG_HEADER_SIZE

AWSG_FLAG_MASK_DEC = 1 << 0
AWSG_FLAG_LOGITS = 1 << 1
AWSG_FLAG_MATTING = 1 << 2

SEG_LANE_P2 = 2
AWZEAL_SEG_ERR_PREEMPTED = -100

COMPOSITE_STRAIGHT_RGBA = 0
COMPOSITE_SOLID_BG = 1
COMPOSITE_PREMUL_RGBA = 2


class SegPreemptedError(RuntimeError):
    """Raised when P0 interactive voice/LLM preempts an in-flight P2 segmentation inference."""


class SegInsufficientVRAMError(RuntimeError):
    """Raised when free GPU VRAM is below the safety floor."""


def _preload_trt_libs() -> None:
    """Ensure libnvinfer.so.10 is loaded with RTLD_GLOBAL before loading libawzeal_seg.so."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    lib_p = trt_dir / "libnvinfer.so.10"
    if lib_p.is_file():
        try:
            ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _bind_seg_lib(lib_path: str | Path) -> ctypes.CDLL:
    _preload_trt_libs()
    lib = ctypes.CDLL(str(lib_path))

    lib.awzeal_seg_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_seg_load.restype = ctypes.c_void_p

    lib.awzeal_seg_reload.argtypes = [ctypes.c_void_p]
    lib.awzeal_seg_reload.restype = ctypes.c_int

    lib.awzeal_seg_is_loaded.argtypes = [ctypes.c_void_p]
    lib.awzeal_seg_is_loaded.restype = ctypes.c_int

    lib.awzeal_seg_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.awzeal_seg_vram_bytes.restype = ctypes.c_size_t

    lib.awzeal_seg_get_dims.argtypes = [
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
    ]
    lib.awzeal_seg_get_dims.restype = ctypes.c_int

    lib.awzeal_seg_infer.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.awzeal_seg_infer.restype = ctypes.c_int

    lib.awzeal_seg_encode_rgba_png.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.awzeal_seg_encode_rgba_png.restype = ctypes.c_int

    lib.awzeal_seg_unload.argtypes = [ctypes.c_void_p]
    lib.awzeal_seg_unload.restype = None

    lib.awzeal_seg_close.argtypes = [ctypes.c_void_p]
    lib.awzeal_seg_close.restype = None

    if hasattr(lib, "awzeal_seg_build_selftest_plan"):
        lib.awzeal_seg_build_selftest_plan.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.awzeal_seg_build_selftest_plan.restype = ctypes.c_int

    return lib


class AwzealSegEngine:
    """Plane 1 Native CUDA + TensorRT 10.13 Promptable Segmentation & Live Alpha Matting (SEG_LANE_P2)."""

    def __init__(
        self,
        plan_path: str | Path,
        lib_path: str | Path = DEFAULT_SEG_LIB,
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
            raise FileNotFoundError(f"Seg AWSG .plan not found: {self.plan_path}")
        if not Path(self.lib_path).is_file():
            raise FileNotFoundError(f"libawzeal_seg.so not found: {self.lib_path}")

        self._lib = _bind_seg_lib(self.lib_path)
        self._ctx: int | None = None
        self._lock = threading.Lock()
        self._preempt_flag = ctypes.c_int(0)

        self.input_w = 256
        self.input_h = 256
        self.feat_w = 64
        self.feat_h = 64
        self.embed_dim = 16
        self.prompt_channels = 3
        self.mask_w = 256
        self.mask_h = 256
        self.num_masks = 1
        self.has_mask_dec = False
        self.mask_threshold = 0.5
        self.edge_feather = 0.08
        self._peek_awsg_header()

        self._last_used = 0.0
        self._total_inferred = 0
        self._total_preempted = 0
        self._last_latency_ms = 0.0
        self._closed = False

        if not self.on_demand:
            self._ensure_loaded_locked()

    def _peek_awsg_header(self) -> None:
        """Read the 128-byte AWSG header without loading GPU engines."""
        try:
            with open(self.plan_path, "rb") as fp:
                raw = fp.read(AWSG_HEADER_SIZE)
            if len(raw) < AWSG_HEADER_SIZE:
                return
            (
                magic,
                _ver,
                _e_off,
                _e_sz,
                _d_off,
                d_sz,
                in_h,
                in_w,
                fh,
                fw,
                edim,
                pch,
                mh,
                mw,
                nmasks,
                thresh,
                feather,
                _flags,
                _res,
            ) = struct.unpack(AWSG_HEADER_FMT, raw)
            if magic == AWSG_MAGIC:
                if in_w > 0:
                    self.input_w = int(in_w)
                if in_h > 0:
                    self.input_h = int(in_h)
                if fw > 0:
                    self.feat_w = int(fw)
                if fh > 0:
                    self.feat_h = int(fh)
                if edim > 0:
                    self.embed_dim = int(edim)
                if pch > 0:
                    self.prompt_channels = int(pch)
                if mw > 0:
                    self.mask_w = int(mw)
                if mh > 0:
                    self.mask_h = int(mh)
                if nmasks > 0:
                    self.num_masks = int(nmasks)
                self.has_mask_dec = bool(d_sz > 0)
                if 0.0 < thresh < 1.0:
                    self.mask_threshold = float(thresh)
                if feather >= 0.0:
                    self.edge_feather = float(feather)
        except Exception:
            pass

    def _query_dims_locked(self) -> None:
        if not self._ctx:
            return
        in_w = ctypes.c_int(0)
        in_h = ctypes.c_int(0)
        fw = ctypes.c_int(0)
        fh = ctypes.c_int(0)
        edim = ctypes.c_int(0)
        mw = ctypes.c_int(0)
        mh = ctypes.c_int(0)
        nm = ctypes.c_int(0)
        hmd = ctypes.c_int(0)
        rc = self._lib.awzeal_seg_get_dims(
            self._ctx,
            ctypes.byref(in_w),
            ctypes.byref(in_h),
            ctypes.byref(fw),
            ctypes.byref(fh),
            ctypes.byref(edim),
            ctypes.byref(mw),
            ctypes.byref(mh),
            ctypes.byref(nm),
            ctypes.byref(hmd),
        )
        if rc == 0:
            self.input_w = int(in_w.value)
            self.input_h = int(in_h.value)
            self.feat_w = int(fw.value)
            self.feat_h = int(fh.value)
            self.embed_dim = int(edim.value)
            self.mask_w = int(mw.value)
            self.mask_h = int(mh.value)
            self.num_masks = int(nm.value)
            self.has_mask_dec = bool(hmd.value)

    def _ensure_loaded_locked(self) -> None:
        if self._closed:
            raise RuntimeError("AwzealSegEngine is closed")
        if self._ctx is None:
            ctx = self._lib.awzeal_seg_load(self.plan_path.encode("utf-8"), self.device_id)
            if not ctx:
                raise RuntimeError(f"awzeal_seg_load failed for {self.plan_path}")
            self._ctx = int(ctx)
            self._query_dims_locked()
        elif not self._lib.awzeal_seg_is_loaded(self._ctx):
            rc = self._lib.awzeal_seg_reload(self._ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_seg_reload failed (rc={rc})")
            self._query_dims_locked()

    def preempt(self) -> None:
        """Signal P0 preemption to abort an in-flight P2 segmentation inference."""
        self._preempt_flag.value = 1

    def clear_preempt(self) -> None:
        self._preempt_flag.value = 0

    def is_loaded(self) -> bool:
        return bool(self._ctx and self._lib.awzeal_seg_is_loaded(self._ctx))

    def vram_bytes(self) -> int:
        if not self._ctx:
            return 0
        return int(self._lib.awzeal_seg_vram_bytes(self._ctx))

    def unload(self) -> None:
        """Release all GPU VRAM immediately (0 MiB idle) while keeping mmap handle ready."""
        with self._lock:
            if self._ctx:
                self._lib.awzeal_seg_unload(self._ctx)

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
                self._lib.awzeal_seg_close(self._ctx)
                self._ctx = None

    def encode_rgba_png(self, rgba8: np.ndarray) -> bytes:
        """Encode HWC uint8 RGBA image [H, W, 4] to 8-bit RGBA PNG using pure-C encoder."""
        arr = np.ascontiguousarray(rgba8, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 4:
            raise ValueError(f"Expected HWC uint8 RGBA array [H, W, 4], got shape {arr.shape}")
        h, w = int(arr.shape[0]), int(arr.shape[1])
        row_bytes = w * 4
        raw_len = h * (1 + row_bytes)
        n_blocks = max(1, (raw_len + 65534) // 65535)
        cap = 8 + 25 + 12 + (2 + raw_len + n_blocks * 5 + 4) + 12 + 64
        out_arr = np.empty((cap,), dtype=np.uint8)
        out_len = ctypes.c_size_t(0)
        rc = self._lib.awzeal_seg_encode_rgba_png(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w,
            h,
            out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(cap),
            ctypes.byref(out_len),
        )
        if rc != 0:
            raise RuntimeError(f"awzeal_seg_encode_rgba_png failed (rc={rc})")
        return out_arr[: int(out_len.value)].tobytes()

    @staticmethod
    def _normalize_points(
        points: Sequence[Sequence[float]] | None,
        labels: Sequence[int] | None,
        src_w: int,
        src_h: int,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        if not points:
            return np.empty((0, 2), dtype=np.float32), np.empty((0,), dtype=np.int32), 0
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
        n = int(pts.shape[0])
        pts_norm = pts.copy()
        # Accept either normalized [0,1] or pixel coordinates (>1.0)
        if np.any(pts_norm > 1.0):
            pts_norm[:, 0] = np.clip(pts_norm[:, 0] / max(1.0, float(src_w)), 0.0, 1.0)
            pts_norm[:, 1] = np.clip(pts_norm[:, 1] / max(1.0, float(src_h)), 0.0, 1.0)
        if labels is None:
            lbls = np.ones((n,), dtype=np.int32)
        else:
            lbls = np.asarray(labels, dtype=np.int32).reshape(-1)
            if lbls.shape[0] != n:
                raise ValueError(f"labels length ({lbls.shape[0]}) must match points length ({n})")
        return np.ascontiguousarray(pts_norm, dtype=np.float32), np.ascontiguousarray(lbls, dtype=np.int32), n

    @staticmethod
    def _normalize_boxes(
        boxes: Sequence[Sequence[float]] | None,
        src_w: int,
        src_h: int,
    ) -> tuple[np.ndarray, int]:
        if not boxes:
            return np.empty((0, 4), dtype=np.float32), 0
        bxs = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        n = int(bxs.shape[0])
        bxs_norm = bxs.copy()
        if np.any(bxs_norm > 1.0):
            bxs_norm[:, [0, 2]] = np.clip(bxs_norm[:, [0, 2]] / max(1.0, float(src_w)), 0.0, 1.0)
            bxs_norm[:, [1, 3]] = np.clip(bxs_norm[:, [1, 3]] / max(1.0, float(src_h)), 0.0, 1.0)
        return np.ascontiguousarray(bxs_norm, dtype=np.float32), n

    def infer(
        self,
        rgb_hwc: np.ndarray,
        *,
        points: Sequence[Sequence[float]] | None = None,
        point_labels: Sequence[int] | None = None,
        boxes: Sequence[Sequence[float]] | None = None,
        threshold: float = -1.0,
        feather: float = -1.0,
        despill_strength: float = 0.0,
        composite_mode: int = COMPOSITE_STRAIGHT_RGBA,
        bg_rgb: tuple[int, int, int] = (0, 0, 0),
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run native CUDA+TRT promptable segmentation + RGBA alpha matting."""
        rgb = np.ascontiguousarray(rgb_hwc, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected HWC uint8 RGB image [H, W, 3], got {rgb.shape}")
        src_h, src_w = int(rgb.shape[0]), int(rgb.shape[1])

        pts_arr, lbl_arr, n_pts = self._normalize_points(points, point_labels, src_w, src_h)
        box_arr, n_boxes = self._normalize_boxes(boxes, src_w, src_h)

        pts_ptr = pts_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if n_pts > 0 else ctypes.POINTER(ctypes.c_float)()
        lbl_ptr = lbl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if n_pts > 0 else ctypes.POINTER(ctypes.c_int32)()
        box_ptr = box_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if n_boxes > 0 else ctypes.POINTER(ctypes.c_float)()

        t0 = time.perf_counter()
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        with self._lock:
            self._ensure_loaded_locked()

            mh, mw = self.mask_h, self.mask_w
            alpha_f32 = np.empty((mh, mw), dtype=np.float32)
            alpha_u8 = np.empty((mh, mw), dtype=np.uint8)
            rgba8 = np.empty((mh, mw, 4), dtype=np.uint8)

            bg_r = int(np.clip(bg_rgb[0], 0, 255))
            bg_g = int(np.clip(bg_rgb[1], 0, 255))
            bg_b = int(np.clip(bg_rgb[2], 0, 255))

            rc = self._lib.awzeal_seg_infer(
                self._ctx,
                rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                src_w,
                src_h,
                pts_ptr,
                lbl_ptr,
                n_pts,
                box_ptr,
                n_boxes,
                ctypes.c_float(float(threshold)),
                ctypes.c_float(float(feather)),
                ctypes.c_float(float(despill_strength)),
                int(composite_mode),
                ctypes.c_uint8(bg_r),
                ctypes.c_uint8(bg_g),
                ctypes.c_uint8(bg_b),
                ctypes.byref(pflag),
                alpha_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                alpha_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                rgba8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )

            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_SEG_ERR_PREEMPTED:
                self._total_preempted += 1
                raise SegPreemptedError("Segmentation inference preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_seg_infer failed (rc={rc})")

            dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            self._total_inferred += 1
            self._last_latency_ms = dt_ms

            if self.on_demand and self.release_after_infer:
                self._lib.awzeal_seg_unload(self._ctx)

        meta: dict[str, Any] = {
            "backend": "awzeal_seg_trt",
            "lane": "SEG_LANE_P2",
            "input_width": self.input_w,
            "input_height": self.input_h,
            "feat_width": self.feat_w,
            "feat_height": self.feat_h,
            "mask_width": mw,
            "mask_height": mh,
            "has_mask_dec": self.has_mask_dec,
            "num_points": n_pts,
            "num_boxes": n_boxes,
            "composite_mode": int(composite_mode),
            "latency_ms": dt_ms,
            "vram_mb": vram_mb,
        }
        return {
            "alpha_f32": alpha_f32,
            "alpha_u8": alpha_u8,
            "rgba8": rgba8,
            "meta": meta,
        }

    def infer_matting_payload(
        self,
        rgb_hwc: np.ndarray,
        *,
        points: Sequence[Sequence[float]] | None = None,
        point_labels: Sequence[int] | None = None,
        boxes: Sequence[Sequence[float]] | None = None,
        threshold: float = -1.0,
        feather: float = -1.0,
        despill_strength: float = 0.25,
        composite_mode: int = COMPOSITE_STRAIGHT_RGBA,
        bg_rgb: tuple[int, int, int] = (0, 0, 0),
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """High-level matting response with base64 RGBA PNG foreground cutout."""
        res = self.infer(
            rgb_hwc,
            points=points,
            point_labels=point_labels,
            boxes=boxes,
            threshold=threshold,
            feather=feather,
            despill_strength=despill_strength,
            composite_mode=composite_mode,
            bg_rgb=bg_rgb,
            preempt_flag=preempt_flag,
        )
        rgba_png = self.encode_rgba_png(res["rgba8"])
        meta = dict(res["meta"])
        meta["rgba_png_bytes"] = len(rgba_png)
        meta["foreground_ratio"] = round(float(np.mean(res["alpha_f32"] >= 0.5)), 4)
        return {
            "created": int(time.time()),
            "rgba_png_b64": base64.b64encode(rgba_png).decode("ascii"),
            "awzeal": meta,
        }

    def status(self) -> dict[str, Any]:
        return {
            "ready": not self._closed,
            "loaded": self.is_loaded(),
            "on_demand": self.on_demand,
            "plan_path": self.plan_path,
            "lane": "SEG_LANE_P2",
            "input_width": self.input_w,
            "input_height": self.input_h,
            "feat_width": self.feat_w,
            "feat_height": self.feat_h,
            "embed_dim": self.embed_dim,
            "mask_width": self.mask_w,
            "mask_height": self.mask_h,
            "has_mask_dec": self.has_mask_dec,
            "vram_mb": round(self.vram_bytes() / 1048576.0, 2),
            "total_inferred": self._total_inferred,
            "total_preempted": self._total_preempted,
            "last_latency_ms": self._last_latency_ms,
        }
