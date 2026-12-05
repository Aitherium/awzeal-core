#!/usr/bin/env python3
"""awzeal_act_engine — Plane 1 Native CUDA + TensorRT 10.13 Motor / Control
Policy-Out Engine (`ACT_LANE_P2`).

Wraps `/opt/awzeal/out-bonsai/libawzeal_act.so` (single mmap'd `"AWAT"` v1 `.plan`
bundle: optional vision/obs `encoder` + Action-Chunking / Diffusion Policy VLA
motor `decoder` + in-VRAM CUDA proprioception+vision feature fusion + causal
safety position/velocity/torque clamp emitting `[chunk_len, action_dim]`
continuous trajectories + `hz` rate).

Target control domains (50-100 Hz real-time loops):
  - MuJoCo / sim2real robotics manipulation & locomotion (`mujoco`)
  - `ps5-bridge` continuous game control (`ps5_bridge`)
  - Whole-body humanoid / dexterous hand control (`humanoid`)

Features:
  - Zero PyTorch, zero onnxruntime at inference time.
  - `ACT_LANE_P2` priority lane with atomic P0 preemption (`preempt()`).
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

DEFAULT_ACT_LIB = "/opt/awzeal/out-bonsai/libawzeal_act.so"
DEFAULT_ACT_PLAN = "/opt/awzeal/out-bonsai/act-selftest-sm120.plan"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"

AWAT_MAGIC = 0x54415741  # "AWAT" little-endian ("AWAC" is reserved by ACE-Step)
AWAT_VERSION = 1
AWAT_HEADER_SIZE = 128
AWAT_HEADER_FMT = "<IIQQQQIIIIIIIffff44s"
assert struct.calcsize(AWAT_HEADER_FMT) == AWAT_HEADER_SIZE

AWAT_DOMAIN_GENERIC = 0
AWAT_DOMAIN_MUJOCO = 1
AWAT_DOMAIN_PS5_BRIDGE = 2
AWAT_DOMAIN_HUMANOID = 3

DOMAIN_NAMES: dict[int, str] = {
    AWAT_DOMAIN_GENERIC: "generic",
    AWAT_DOMAIN_MUJOCO: "mujoco",
    AWAT_DOMAIN_PS5_BRIDGE: "ps5_bridge",
    AWAT_DOMAIN_HUMANOID: "humanoid",
}

ACT_LANE_P2 = 2
AWZEAL_ACT_ERR_PREEMPTED = -100


class ActPreemptedError(RuntimeError):
    """Raised when P0 interactive voice/LLM preempts an in-flight P2 motor policy task."""


class ActInsufficientVRAMError(RuntimeError):
    """Raised when free GPU VRAM is below the safety floor."""


def _preload_trt_libs() -> None:
    """Ensure libnvinfer.so.10 is loaded with RTLD_GLOBAL before loading libawzeal_act.so."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    lib_p = trt_dir / "libnvinfer.so.10"
    if lib_p.is_file():
        try:
            ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _bind_act_lib(lib_path: str | Path) -> ctypes.CDLL:
    _preload_trt_libs()
    lib = ctypes.CDLL(str(lib_path))

    lib.awzeal_act_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_act_load.restype = ctypes.c_void_p

    lib.awzeal_act_reload.argtypes = [ctypes.c_void_p]
    lib.awzeal_act_reload.restype = ctypes.c_int

    lib.awzeal_act_is_loaded.argtypes = [ctypes.c_void_p]
    lib.awzeal_act_is_loaded.restype = ctypes.c_int

    lib.awzeal_act_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.awzeal_act_vram_bytes.restype = ctypes.c_size_t

    lib.awzeal_act_get_dims.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_act_get_dims.restype = ctypes.c_int

    lib.awzeal_act_predict.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),  # proprio
        ctypes.c_int,                    # proprio_dim
        ctypes.POINTER(ctypes.c_float),  # vision
        ctypes.c_int,                    # vision_dim
        ctypes.POINTER(ctypes.c_float),  # prev_action
        ctypes.POINTER(ctypes.c_float),  # prev_vel
        ctypes.POINTER(ctypes.c_float),  # action_min
        ctypes.POINTER(ctypes.c_float),  # action_max
        ctypes.POINTER(ctypes.c_float),  # max_vel_lim
        ctypes.POINTER(ctypes.c_float),  # max_torque_lim
        ctypes.c_float,                  # control_hz
        ctypes.c_float,                  # max_action
        ctypes.c_float,                  # max_velocity
        ctypes.c_float,                  # max_torque
        ctypes.POINTER(ctypes.c_int),    # preempt_flag
        ctypes.POINTER(ctypes.c_float),  # out_actions
        ctypes.POINTER(ctypes.c_int32),  # out_clamp_counts
        ctypes.POINTER(ctypes.c_float),  # out_max_vel
        ctypes.POINTER(ctypes.c_float),  # out_max_torque
    ]
    lib.awzeal_act_predict.restype = ctypes.c_int

    lib.awzeal_act_clamp_trajectory.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),  # raw_actions
        ctypes.c_int,                    # chunk_len
        ctypes.c_int,                    # action_dim
        ctypes.POINTER(ctypes.c_float),  # prev_action
        ctypes.POINTER(ctypes.c_float),  # prev_vel
        ctypes.POINTER(ctypes.c_float),  # action_min
        ctypes.POINTER(ctypes.c_float),  # action_max
        ctypes.POINTER(ctypes.c_float),  # max_vel_lim
        ctypes.POINTER(ctypes.c_float),  # max_torque_lim
        ctypes.c_float,                  # control_hz
        ctypes.c_float,                  # max_action
        ctypes.c_float,                  # max_velocity
        ctypes.c_float,                  # max_torque
        ctypes.POINTER(ctypes.c_int),    # preempt_flag
        ctypes.POINTER(ctypes.c_float),  # out_actions
        ctypes.POINTER(ctypes.c_int32),  # out_clamp_counts
        ctypes.POINTER(ctypes.c_float),  # out_max_vel
        ctypes.POINTER(ctypes.c_float),  # out_max_torque
    ]
    lib.awzeal_act_clamp_trajectory.restype = ctypes.c_int

    lib.awzeal_act_unload.argtypes = [ctypes.c_void_p]
    lib.awzeal_act_unload.restype = None

    lib.awzeal_act_close.argtypes = [ctypes.c_void_p]
    lib.awzeal_act_close.restype = None

    if hasattr(lib, "awzeal_act_build_selftest_plan"):
        lib.awzeal_act_build_selftest_plan.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_int,
        ]
        lib.awzeal_act_build_selftest_plan.restype = ctypes.c_int

    return lib


def _coerce_vec1d(vec: Any, name: str, expected_len: int | None = None) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} cannot be empty")
    if expected_len is not None and arr.size != expected_len:
        raise ValueError(f"{name} expected length {expected_len}, got {arr.size}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _opt_float_ptr(arr: np.ndarray | None) -> Any:
    if arr is None:
        return ctypes.POINTER(ctypes.c_float)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


class AwzealActEngine:
    """Plane 1 Native CUDA + TensorRT 10.13 Motor / Control Policy Engine (`ACT_LANE_P2`)."""

    def __init__(
        self,
        plan_path: str | Path,
        lib_path: str | Path = DEFAULT_ACT_LIB,
        *,
        device_id: int = 0,
        on_demand: bool = True,
        idle_unload_s: float = 60.0,
        release_after_predict: bool = False,
    ) -> None:
        self.plan_path = str(plan_path)
        self.lib_path = str(lib_path)
        self.device_id = int(device_id)
        self.on_demand = bool(on_demand)
        self.idle_unload_s = max(0.0, float(idle_unload_s))
        self.release_after_predict = bool(release_after_predict)

        if not Path(self.plan_path).is_file():
            raise FileNotFoundError(f"AWAT .plan not found: {self.plan_path}")
        if not Path(self.lib_path).is_file():
            raise FileNotFoundError(f"libawzeal_act.so not found: {self.lib_path}")

        self._lib = _bind_act_lib(self.lib_path)
        self._ctx: int | None = None
        self._lock = threading.Lock()
        self._preempt_flag = ctypes.c_int(0)

        self.proprio_dim = 14
        self.vision_dim = 128
        self.fused_dim = 128
        self.chunk_len = 16
        self.action_dim = 7
        self.domain_flags = AWAT_DOMAIN_MUJOCO
        self.control_hz = 50.0
        self.max_action = 1.0
        self.max_velocity = 2.5
        self.max_torque = 10.0
        self.has_encoder = False
        self._peek_awat_header()

        self._last_used = 0.0
        self._total_chunks = 0
        self._total_clamps = 0
        self._total_preempted = 0
        self._last_latency_ms = 0.0
        self._closed = False

        if not self.on_demand:
            with self._lock:
                self._ensure_loaded_locked()

    def _peek_awat_header(self) -> None:
        """Read 128-byte AWAT header without touching GPU VRAM."""
        try:
            with open(self.plan_path, "rb") as fp:
                raw = fp.read(AWAT_HEADER_SIZE)
            if len(raw) < AWAT_HEADER_SIZE:
                return
            (
                magic,
                _ver,
                _enc_off,
                enc_sz,
                _dec_off,
                _dec_sz,
                pd,
                vd,
                fd,
                kl,
                ad,
                df,
                _flags,
                hz,
                ma,
                mv,
                mt,
                _res,
            ) = struct.unpack(AWAT_HEADER_FMT, raw)
            if magic == AWAT_MAGIC:
                self.proprio_dim = int(pd)
                self.vision_dim = int(vd)
                if fd > 0:
                    self.fused_dim = int(fd)
                if kl > 0:
                    self.chunk_len = int(kl)
                if ad > 0:
                    self.action_dim = int(ad)
                self.domain_flags = int(df)
                if hz > 0.0:
                    self.control_hz = float(hz)
                if ma > 0.0:
                    self.max_action = float(ma)
                if mv > 0.0:
                    self.max_velocity = float(mv)
                if mt > 0.0:
                    self.max_torque = float(mt)
                self.has_encoder = bool(enc_sz > 0)
        except Exception:
            pass

    def _query_dims_locked(self) -> None:
        if not self._ctx:
            return
        pd = ctypes.c_int(0)
        vd = ctypes.c_int(0)
        fd = ctypes.c_int(0)
        kl = ctypes.c_int(0)
        ad = ctypes.c_int(0)
        df = ctypes.c_int(0)
        hz = ctypes.c_float(0.0)
        ma = ctypes.c_float(0.0)
        mv = ctypes.c_float(0.0)
        mt = ctypes.c_float(0.0)
        rc = self._lib.awzeal_act_get_dims(
            self._ctx,
            ctypes.byref(pd),
            ctypes.byref(vd),
            ctypes.byref(fd),
            ctypes.byref(kl),
            ctypes.byref(ad),
            ctypes.byref(df),
            ctypes.byref(hz),
            ctypes.byref(ma),
            ctypes.byref(mv),
            ctypes.byref(mt),
        )
        if rc == 0:
            self.proprio_dim = int(pd.value)
            self.vision_dim = int(vd.value)
            self.fused_dim = int(fd.value)
            self.chunk_len = int(kl.value)
            self.action_dim = int(ad.value)
            self.domain_flags = int(df.value)
            if hz.value > 0.0:
                self.control_hz = float(hz.value)
            if ma.value > 0.0:
                self.max_action = float(ma.value)
            if mv.value > 0.0:
                self.max_velocity = float(mv.value)
            if mt.value > 0.0:
                self.max_torque = float(mt.value)

    def _ensure_loaded_locked(self) -> None:
        if self._closed:
            raise RuntimeError("AwzealActEngine is closed")
        if self._ctx is None:
            ctx = self._lib.awzeal_act_load(self.plan_path.encode("utf-8"), self.device_id)
            if not ctx:
                raise RuntimeError(f"awzeal_act_load failed for {self.plan_path}")
            self._ctx = int(ctx)
            self._query_dims_locked()
        elif not self._lib.awzeal_act_is_loaded(self._ctx):
            rc = self._lib.awzeal_act_reload(self._ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_act_reload failed (rc={rc})")
            self._query_dims_locked()

    @property
    def domain_name(self) -> str:
        return DOMAIN_NAMES.get(self.domain_flags, f"domain_{self.domain_flags}")

    def preempt(self) -> None:
        """Signal atomic P0 preemption to abort an in-flight P2 motor policy call."""
        self._preempt_flag.value = 1

    def clear_preempt(self) -> None:
        self._preempt_flag.value = 0

    def is_loaded(self) -> bool:
        return bool(self._ctx and self._lib.awzeal_act_is_loaded(self._ctx))

    def vram_bytes(self) -> int:
        if not self._ctx:
            return 0
        return int(self._lib.awzeal_act_vram_bytes(self._ctx))

    def unload(self) -> None:
        """Release all GPU VRAM immediately (0 MiB idle) while keeping mmap ready."""
        with self._lock:
            if self._ctx:
                self._lib.awzeal_act_unload(self._ctx)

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
                self._lib.awzeal_act_close(self._ctx)
                self._ctx = None

    def predict(
        self,
        proprio: Any | None = None,
        vision: Any | None = None,
        *,
        prev_action: Any | None = None,
        prev_vel: Any | None = None,
        action_min: Any | None = None,
        action_max: Any | None = None,
        max_vel_lim: Any | None = None,
        max_torque_lim: Any | None = None,
        hz: float = 0.0,
        max_action: float = 0.0,
        max_velocity: float = 0.0,
        max_torque: float = 0.0,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run CUDA proprio+vision fuse -> TRT action-chunk decoder -> safety clamp."""
        p_arr = _coerce_vec1d(proprio, "proprio") if proprio is not None else None
        v_arr = _coerce_vec1d(vision, "vision") if vision is not None else None
        p_dim = int(p_arr.size) if p_arr is not None else 0
        v_dim = int(v_arr.size) if v_arr is not None else 0
        if p_dim == 0 and v_dim == 0:
            raise ValueError("At least one of proprio or vision must be provided")
        if p_dim > self.proprio_dim:
            raise ValueError(f"proprio_dim={p_dim} exceeds bundle proprio_dim={self.proprio_dim}")
        if v_dim > self.vision_dim:
            raise ValueError(f"vision_dim={v_dim} exceeds bundle vision_dim={self.vision_dim}")

        pa_arr = _coerce_vec1d(prev_action, "prev_action", self.action_dim) if prev_action is not None else None
        pv_arr = _coerce_vec1d(prev_vel, "prev_vel", self.action_dim) if prev_vel is not None else None
        amin_arr = _coerce_vec1d(action_min, "action_min", self.action_dim) if action_min is not None else None
        amax_arr = _coerce_vec1d(action_max, "action_max", self.action_dim) if action_max is not None else None
        vlim_arr = _coerce_vec1d(max_vel_lim, "max_vel_lim", self.action_dim) if max_vel_lim is not None else None
        tlim_arr = _coerce_vec1d(max_torque_lim, "max_torque_lim", self.action_dim) if max_torque_lim is not None else None

        eff_hz = float(hz) if hz > 0.0 else self.control_hz
        eff_ma = float(max_action) if max_action > 0.0 else self.max_action
        eff_mv = float(max_velocity) if max_velocity > 0.0 else self.max_velocity
        eff_mt = float(max_torque) if max_torque > 0.0 else self.max_torque
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        out_actions = np.empty((self.chunk_len, self.action_dim), dtype=np.float32)
        out_clamps = np.empty((self.action_dim,), dtype=np.int32)
        out_max_vel = np.empty((self.action_dim,), dtype=np.float32)
        out_max_torque = np.empty((self.action_dim,), dtype=np.float32)

        t0 = time.perf_counter()
        with self._lock:
            self._ensure_loaded_locked()
            t_exec0 = time.perf_counter()
            rc = self._lib.awzeal_act_predict(
                self._ctx,
                _opt_float_ptr(p_arr),
                p_dim,
                _opt_float_ptr(v_arr),
                v_dim,
                _opt_float_ptr(pa_arr),
                _opt_float_ptr(pv_arr),
                _opt_float_ptr(amin_arr),
                _opt_float_ptr(amax_arr),
                _opt_float_ptr(vlim_arr),
                _opt_float_ptr(tlim_arr),
                ctypes.c_float(eff_hz),
                ctypes.c_float(eff_ma),
                ctypes.c_float(eff_mv),
                ctypes.c_float(eff_mt),
                ctypes.byref(pflag),
                out_actions.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_clamps.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_max_vel.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_max_torque.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            exec_ms = (time.perf_counter() - t_exec0) * 1000.0
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_ACT_ERR_PREEMPTED:
                self._total_preempted += 1
                raise ActPreemptedError("Motor policy prediction preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_act_predict failed (rc={rc})")

            self._total_chunks += 1
            self._last_latency_ms = round(exec_ms, 3)

            if self.on_demand and self.release_after_predict:
                self._lib.awzeal_act_unload(self._ctx)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        max_loop_hz = round(1000.0 / max(exec_ms, 1e-4), 1)
        return {
            "actions": out_actions,
            "hz": eff_hz,
            "dt": 1.0 / eff_hz,
            "chunk_len": self.chunk_len,
            "action_dim": self.action_dim,
            "clamp_counts": out_clamps,
            "clamped_steps": int(np.sum(out_clamps)),
            "max_velocity_observed": out_max_vel,
            "max_torque_observed": out_max_torque,
            "awzeal": {
                "backend": "awzeal_act_trt",
                "lane": "ACT_LANE_P2",
                "domain": self.domain_name,
                "hz": eff_hz,
                "max_loop_hz": max_loop_hz,
                "chunk_len": self.chunk_len,
                "action_dim": self.action_dim,
                "latency_ms": round(exec_ms, 3),
                "total_ms": total_ms,
                "vram_mb": vram_mb,
            },
        }

    def clamp_trajectory(
        self,
        raw_actions: Any,
        *,
        prev_action: Any | None = None,
        prev_vel: Any | None = None,
        action_min: Any | None = None,
        action_max: Any | None = None,
        max_vel_lim: Any | None = None,
        max_torque_lim: Any | None = None,
        hz: float = 0.0,
        max_action: float = 0.0,
        max_velocity: float = 0.0,
        max_torque: float = 0.0,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run CUDA-only safety position/velocity/torque clamp on an existing [K, D] chunk."""
        arr = np.ascontiguousarray(np.asarray(raw_actions, dtype=np.float32))
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D [chunk_len, action_dim] actions, got shape {tuple(arr.shape)}")
        chunk_len, action_dim = int(arr.shape[0]), int(arr.shape[1])
        if chunk_len <= 0 or chunk_len > self.chunk_len or action_dim <= 0 or action_dim > self.action_dim:
            raise ValueError(
                f"raw_actions shape {(chunk_len, action_dim)} exceeds bundle {(self.chunk_len, self.action_dim)}"
            )

        pa_arr = _coerce_vec1d(prev_action, "prev_action", action_dim) if prev_action is not None else None
        pv_arr = _coerce_vec1d(prev_vel, "prev_vel", action_dim) if prev_vel is not None else None
        amin_arr = _coerce_vec1d(action_min, "action_min", action_dim) if action_min is not None else None
        amax_arr = _coerce_vec1d(action_max, "action_max", action_dim) if action_max is not None else None
        vlim_arr = _coerce_vec1d(max_vel_lim, "max_vel_lim", action_dim) if max_vel_lim is not None else None
        tlim_arr = _coerce_vec1d(max_torque_lim, "max_torque_lim", action_dim) if max_torque_lim is not None else None

        eff_hz = float(hz) if hz > 0.0 else self.control_hz
        eff_ma = float(max_action) if max_action > 0.0 else self.max_action
        eff_mv = float(max_velocity) if max_velocity > 0.0 else self.max_velocity
        eff_mt = float(max_torque) if max_torque > 0.0 else self.max_torque
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        out_actions = np.empty((chunk_len, action_dim), dtype=np.float32)
        out_clamps = np.empty((action_dim,), dtype=np.int32)
        out_max_vel = np.empty((action_dim,), dtype=np.float32)
        out_max_torque = np.empty((action_dim,), dtype=np.float32)

        with self._lock:
            self._ensure_loaded_locked()
            t0 = time.perf_counter()
            rc = self._lib.awzeal_act_clamp_trajectory(
                self._ctx,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                chunk_len,
                action_dim,
                _opt_float_ptr(pa_arr),
                _opt_float_ptr(pv_arr),
                _opt_float_ptr(amin_arr),
                _opt_float_ptr(amax_arr),
                _opt_float_ptr(vlim_arr),
                _opt_float_ptr(tlim_arr),
                ctypes.c_float(eff_hz),
                ctypes.c_float(eff_ma),
                ctypes.c_float(eff_mv),
                ctypes.c_float(eff_mt),
                ctypes.byref(pflag),
                out_actions.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_clamps.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_max_vel.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_max_torque.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            exec_ms = (time.perf_counter() - t0) * 1000.0
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_ACT_ERR_PREEMPTED:
                self._total_preempted += 1
                raise ActPreemptedError("Safety clamp preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_act_clamp_trajectory failed (rc={rc})")
            self._total_clamps += 1
            self._last_latency_ms = round(exec_ms, 3)

        return {
            "actions": out_actions,
            "hz": eff_hz,
            "dt": 1.0 / eff_hz,
            "clamp_counts": out_clamps,
            "clamped_steps": int(np.sum(out_clamps)),
            "max_velocity_observed": out_max_vel,
            "max_torque_observed": out_max_torque,
            "awzeal": {
                "backend": "awzeal_act_cuda",
                "lane": "ACT_LANE_P2",
                "domain": self.domain_name,
                "hz": eff_hz,
                "chunk_len": chunk_len,
                "action_dim": action_dim,
                "latency_ms": round(exec_ms, 3),
                "vram_mb": vram_mb,
            },
        }

    def status(self) -> dict[str, Any]:
        return {
            "plan_path": self.plan_path,
            "lib_path": self.lib_path,
            "device_id": self.device_id,
            "lane": "ACT_LANE_P2",
            "domain": self.domain_name,
            "loaded": self.is_loaded(),
            "on_demand": self.on_demand,
            "vram_bytes": self.vram_bytes(),
            "vram_mb": round(self.vram_bytes() / 1048576.0, 2),
            "proprio_dim": self.proprio_dim,
            "vision_dim": self.vision_dim,
            "fused_dim": self.fused_dim,
            "chunk_len": self.chunk_len,
            "action_dim": self.action_dim,
            "control_hz": self.control_hz,
            "max_action": self.max_action,
            "max_velocity": self.max_velocity,
            "max_torque": self.max_torque,
            "total_chunks": self._total_chunks,
            "total_clamps": self._total_clamps,
            "total_preempted": self._total_preempted,
            "last_latency_ms": self._last_latency_ms,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="AwzealActEngine CLI smoke benchmark")
    ap.add_argument("--plan", default=DEFAULT_ACT_PLAN, help="Path to AWAT v1 .plan bundle")
    ap.add_argument("--lib", default=DEFAULT_ACT_LIB, help="Path to libawzeal_act.so")
    ap.add_argument("--on-demand", action="store_true", default=False, help="Enable on-demand 0 MiB idle VRAM")
    ap.add_argument("--hz", type=float, default=100.0, help="Control loop rate in Hz (50-100)")
    ap.add_argument("--iters", type=int, default=20, help="Benchmark iterations")
    args = ap.parse_args()

    eng = AwzealActEngine(args.plan, lib_path=args.lib, on_demand=args.on_demand)
    try:
        rng = np.random.default_rng(42)
        proprio = rng.normal(0.0, 0.5, size=(eng.proprio_dim,)).astype(np.float32)
        vision = rng.normal(0.0, 1.0, size=(eng.vision_dim,)).astype(np.float32)
        prev_action = np.zeros((eng.action_dim,), dtype=np.float32)
        eng.predict(proprio, vision, prev_action=prev_action, hz=args.hz)  # warmup
        lats = []
        for _ in range(max(1, args.iters)):
            res = eng.predict(proprio, vision, prev_action=prev_action, hz=args.hz)
            lats.append(res["awzeal"]["latency_ms"])
        med = float(np.median(lats))
        summary = {
            "status": eng.status(),
            "hz": res["hz"],
            "median_latency_ms": round(med, 3),
            "min_latency_ms": round(float(np.min(lats)), 3),
            "achieved_ceiling_hz": round(1000.0 / max(med, 1e-4), 1),
            "chunk_shape": list(res["actions"].shape),
            "clamped_steps": res["clamped_steps"],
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
