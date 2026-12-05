#!/usr/bin/env python3
"""awzeal_worldengine_engine — Plane 1 Native CUDA + TensorRT 10.13 Batched
Physics / World Engine (`WE_LANE_P2`).

Wraps `/opt/awzeal/out-bonsai/libawzeal_worldengine.so` (single mmap'd `"AWWE"` v1
128-byte `.plan` bundle combining a pure-CUDA 256-1,024 parallel rigid-body /
3-capsule collision + ground-contact integrator kernel with a TensorRT 10.13
residual dynamics corrector head).

Target applications:
  - DarkMatter 3D anatomical 3-capsule collision & character physics
  - Robotics sim2real batched policy screening (256-1,024 parallel envs)

Features:
  - Zero PyTorch, zero onnxruntime at inference time.
  - `WE_LANE_P2` priority lane with atomic P0 preemption (`preempt()`).
  - `--on-demand` instant VRAM release (`unload()` -> 0 MiB VRAM when idle).
  - `<1 ms/step` 512-env parallel rigid-body + 3-capsule collision + TRT residual.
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

DEFAULT_WE_LIB = "/opt/awzeal/out-bonsai/libawzeal_worldengine.so"
DEFAULT_WE_PLAN = "/opt/awzeal/out-bonsai/worldengine-selftest-sm120.plan"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"

AWWE_MAGIC = 0x45575741  # "AWWE" little-endian
AWWE_VERSION = 1
AWWE_HEADER_SIZE = 128
AWWE_HEADER_FMT = "<IIQQQQIIIIIIffffffff32s"
assert struct.calcsize(AWWE_HEADER_FMT) == AWWE_HEADER_SIZE

WE_LANE_P2 = 2
AWZEAL_WE_ERR_PREEMPTED = -100

WE_COLL_GROUND = 1 << 0
WE_COLL_CAPSULE = 1 << 1


class WePreemptedError(RuntimeError):
    """Raised when P0 interactive voice/LLM preempts an in-flight P2 physics step."""


class WeInsufficientVRAMError(RuntimeError):
    """Raised when free GPU VRAM is below the safety floor."""


def _preload_trt_libs() -> None:
    """Ensure libnvinfer.so.10 is loaded with RTLD_GLOBAL before loading libawzeal_worldengine.so."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    lib_p = trt_dir / "libnvinfer.so.10"
    if lib_p.is_file():
        try:
            ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _bind_we_lib(lib_path: str | Path) -> ctypes.CDLL:
    _preload_trt_libs()
    lib = ctypes.CDLL(str(lib_path))

    lib.awzeal_we_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_we_load.restype = ctypes.c_void_p

    lib.awzeal_we_reload.argtypes = [ctypes.c_void_p]
    lib.awzeal_we_reload.restype = ctypes.c_int

    lib.awzeal_we_is_loaded.argtypes = [ctypes.c_void_p]
    lib.awzeal_we_is_loaded.restype = ctypes.c_int

    lib.awzeal_we_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.awzeal_we_vram_bytes.restype = ctypes.c_size_t

    lib.awzeal_we_get_dims.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_we_get_dims.restype = ctypes.c_int

    lib.awzeal_we_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),   # poses [E, B, 7]
        ctypes.POINTER(ctypes.c_float),   # vels [E, B, 6]
        ctypes.POINTER(ctypes.c_float),   # actions [E, B, 6] or NULL
        ctypes.POINTER(ctypes.c_float),   # capsule_params [B, 4] or NULL
        ctypes.c_int,                     # num_envs
        ctypes.c_float,                   # dt
        ctypes.c_float,                   # residual_scale
        ctypes.POINTER(ctypes.c_int),     # preempt_flag
        ctypes.POINTER(ctypes.c_float),   # out_next_poses
        ctypes.POINTER(ctypes.c_float),   # out_next_vels
        ctypes.POINTER(ctypes.c_uint32),  # out_collision_flags
        ctypes.POINTER(ctypes.c_float),   # out_contact_forces
    ]
    lib.awzeal_we_step.restype = ctypes.c_int

    lib.awzeal_we_rollout.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,                     # num_envs
        ctypes.c_int,                     # num_steps
        ctypes.c_float,                   # dt
        ctypes.c_float,                   # residual_scale
        ctypes.POINTER(ctypes.c_int),     # preempt_flag
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_we_rollout.restype = ctypes.c_int

    lib.awzeal_we_unload.argtypes = [ctypes.c_void_p]
    lib.awzeal_we_unload.restype = None

    lib.awzeal_we_close.argtypes = [ctypes.c_void_p]
    lib.awzeal_we_close.restype = None

    if hasattr(lib, "awzeal_we_build_selftest_plan"):
        lib.awzeal_we_build_selftest_plan.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.awzeal_we_build_selftest_plan.restype = ctypes.c_int

    return lib


def _coerce_3d(arr: Any, last_dim: int, bodies_per_env: int, name: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 2 and a.shape == (bodies_per_env, last_dim):
        a = a.reshape(1, bodies_per_env, last_dim)
    if a.ndim != 3 or a.shape[1] != bodies_per_env or a.shape[2] != last_dim:
        raise ValueError(
            f"Expected {name} shape [E, {bodies_per_env}, {last_dim}], got {tuple(a.shape)}"
        )
    if a.shape[0] <= 0:
        raise ValueError(f"{name} num_envs must be positive")
    return np.ascontiguousarray(a, dtype=np.float32)


class AwzealWorldEngine:
    """Plane 1 Native CUDA + TensorRT 10.13 Batched Physics / World Engine (`WE_LANE_P2`)."""

    def __init__(
        self,
        plan_path: str | Path,
        lib_path: str | Path = DEFAULT_WE_LIB,
        *,
        device_id: int = 0,
        on_demand: bool = True,
        idle_unload_s: float = 60.0,
        release_after_step: bool = False,
    ) -> None:
        self.plan_path = str(plan_path)
        self.lib_path = str(lib_path)
        self.device_id = int(device_id)
        self.on_demand = bool(on_demand)
        self.idle_unload_s = max(0.0, float(idle_unload_s))
        self.release_after_step = bool(release_after_step)

        if not Path(self.plan_path).is_file():
            raise FileNotFoundError(f"AWWE .plan not found: {self.plan_path}")
        if not Path(self.lib_path).is_file():
            raise FileNotFoundError(f"libawzeal_worldengine.so not found: {self.lib_path}")

        self._lib = _bind_we_lib(self.lib_path)
        self._ctx: int | None = None
        self._lock = threading.Lock()
        self._preempt_flag = ctypes.c_int(0)

        self.max_envs = 1024
        self.bodies_per_env = 3
        self.state_dim = 39
        self.residual_dim = 18
        self.default_dt = 1.0 / 60.0
        self.gravity_y = -9.81
        self.ground_y = 0.0
        self.residual_scale = 0.02
        self.has_encoder = False
        self._peek_awwe_header()

        self._last_used = 0.0
        self._total_steps = 0
        self._total_preempted = 0
        self._last_latency_ms = 0.0
        self._closed = False

        if not self.on_demand:
            with self._lock:
                self._ensure_loaded_locked()

    def _peek_awwe_header(self) -> None:
        """Read 128-byte AWWE header without touching GPU VRAM."""
        try:
            with open(self.plan_path, "rb") as fp:
                raw = fp.read(AWWE_HEADER_SIZE)
            if len(raw) < AWWE_HEADER_SIZE:
                return
            (
                magic,
                _ver,
                _enc_off,
                enc_sz,
                _corr_off,
                _corr_sz,
                max_envs,
                bodies,
                state_dim,
                res_dim,
                _flags,
                _substeps,
                def_dt,
                grav_y,
                gnd_y,
                _rad,
                _hh,
                _restit,
                _fric,
                res_scale,
                _res,
            ) = struct.unpack(AWWE_HEADER_FMT, raw)
            if magic == AWWE_MAGIC:
                if max_envs > 0:
                    self.max_envs = int(max_envs)
                if bodies > 0:
                    self.bodies_per_env = int(bodies)
                if state_dim > 0:
                    self.state_dim = int(state_dim)
                if res_dim > 0:
                    self.residual_dim = int(res_dim)
                if def_dt > 0.0:
                    self.default_dt = float(def_dt)
                self.gravity_y = float(grav_y)
                self.ground_y = float(gnd_y)
                self.residual_scale = float(res_scale)
                self.has_encoder = bool(enc_sz > 0)
        except Exception:
            pass

    def _query_dims_locked(self) -> None:
        if not self._ctx:
            return
        me = ctypes.c_int(0)
        bpe = ctypes.c_int(0)
        sd = ctypes.c_int(0)
        rd = ctypes.c_int(0)
        dt = ctypes.c_float(0.0)
        gy = ctypes.c_float(0.0)
        gnd = ctypes.c_float(0.0)
        rc = self._lib.awzeal_we_get_dims(
            self._ctx,
            ctypes.byref(me),
            ctypes.byref(bpe),
            ctypes.byref(sd),
            ctypes.byref(rd),
            ctypes.byref(dt),
            ctypes.byref(gy),
            ctypes.byref(gnd),
        )
        if rc == 0:
            self.max_envs = int(me.value)
            self.bodies_per_env = int(bpe.value)
            self.state_dim = int(sd.value)
            self.residual_dim = int(rd.value)
            if dt.value > 0.0:
                self.default_dt = float(dt.value)
            self.gravity_y = float(gy.value)
            self.ground_y = float(gnd.value)

    def _ensure_loaded_locked(self) -> None:
        if self._closed:
            raise RuntimeError("AwzealWorldEngine is closed")
        if self._ctx is None:
            ctx = self._lib.awzeal_we_load(self.plan_path.encode("utf-8"), self.device_id)
            if not ctx:
                raise RuntimeError(f"awzeal_we_load failed for {self.plan_path}")
            self._ctx = int(ctx)
            self._query_dims_locked()
        elif not self._lib.awzeal_we_is_loaded(self._ctx):
            rc = self._lib.awzeal_we_reload(self._ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_we_reload failed (rc={rc})")
            self._query_dims_locked()

    def preempt(self) -> None:
        """Signal atomic P0 preemption to abort an in-flight P2 physics job."""
        self._preempt_flag.value = 1

    def clear_preempt(self) -> None:
        self._preempt_flag.value = 0

    def is_loaded(self) -> bool:
        return bool(self._ctx and self._lib.awzeal_we_is_loaded(self._ctx))

    def vram_bytes(self) -> int:
        if not self._ctx:
            return 0
        return int(self._lib.awzeal_we_vram_bytes(self._ctx))

    def unload(self) -> None:
        """Release all GPU VRAM immediately (0 MiB idle) while keeping mmap ready."""
        with self._lock:
            if self._ctx:
                self._lib.awzeal_we_unload(self._ctx)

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
                self._lib.awzeal_we_close(self._ctx)
                self._ctx = None

    def step(
        self,
        poses: Any,
        vels: Any,
        *,
        actions: Any = None,
        capsule_params: Any = None,
        dt: float = 0.0,
        residual_scale: float = -1.0,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run one batched CUDA rigid-body / 3-capsule physics + TRT residual step."""
        p_arr = _coerce_3d(poses, 7, self.bodies_per_env, "poses")
        v_arr = _coerce_3d(vels, 6, self.bodies_per_env, "vels")
        num_envs = int(p_arr.shape[0])
        if int(v_arr.shape[0]) != num_envs:
            raise ValueError(f"poses num_envs={num_envs} != vels num_envs={v_arr.shape[0]}")
        if num_envs > self.max_envs:
            raise ValueError(f"num_envs={num_envs} exceeds bundle max_envs={self.max_envs}")

        a_ptr = ctypes.POINTER(ctypes.c_float)()
        if actions is not None:
            a_arr = _coerce_3d(actions, 6, self.bodies_per_env, "actions")
            if int(a_arr.shape[0]) != num_envs:
                raise ValueError(f"actions num_envs={a_arr.shape[0]} != {num_envs}")
            a_ptr = a_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        c_ptr = ctypes.POINTER(ctypes.c_float)()
        if capsule_params is not None:
            c_arr = np.ascontiguousarray(np.asarray(capsule_params, dtype=np.float32))
            if c_arr.shape != (self.bodies_per_env, 4):
                raise ValueError(
                    f"Expected capsule_params shape ({self.bodies_per_env}, 4), got {tuple(c_arr.shape)}"
                )
            c_ptr = c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        out_poses = np.empty((num_envs, self.bodies_per_env, 7), dtype=np.float32)
        out_vels = np.empty((num_envs, self.bodies_per_env, 6), dtype=np.float32)
        out_coll = np.empty((num_envs, self.bodies_per_env), dtype=np.uint32)
        out_cf = np.empty((num_envs, self.bodies_per_env, 3), dtype=np.float32)

        t0 = time.perf_counter()
        with self._lock:
            self._ensure_loaded_locked()
            t_exec0 = time.perf_counter()
            rc = self._lib.awzeal_we_step(
                self._ctx,
                p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                v_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                a_ptr,
                c_ptr,
                num_envs,
                ctypes.c_float(float(dt)),
                ctypes.c_float(float(residual_scale)),
                ctypes.byref(pflag),
                out_poses.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_vels.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_coll.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_cf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            exec_ms = (time.perf_counter() - t_exec0) * 1000.0
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_WE_ERR_PREEMPTED:
                self._total_preempted += 1
                raise WePreemptedError("WorldEngine physics step preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_we_step failed (rc={rc})")

            self._total_steps += 1
            self._last_latency_ms = round(exec_ms, 3)

            if self.on_demand and self.release_after_step:
                self._lib.awzeal_we_unload(self._ctx)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        ground_hits = int(np.count_nonzero(out_coll & WE_COLL_GROUND))
        capsule_hits = int(np.count_nonzero(out_coll & WE_COLL_CAPSULE))

        return {
            "next_poses": out_poses,
            "next_vels": out_vels,
            "collision_flags": out_coll,
            "contact_forces": out_cf,
            "ground_contacts": ground_hits,
            "capsule_collisions": capsule_hits,
            "awzeal": {
                "backend": "awzeal_worldengine_trt",
                "lane": "WE_LANE_P2",
                "num_envs": num_envs,
                "bodies_per_env": self.bodies_per_env,
                "latency_ms": round(exec_ms, 3),
                "total_ms": total_ms,
                "vram_mb": vram_mb,
            },
        }

    def rollout(
        self,
        poses: Any,
        vels: Any,
        num_steps: int,
        *,
        actions: Any = None,
        capsule_params: Any = None,
        dt: float = 0.0,
        residual_scale: float = -1.0,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run multi-step in-VRAM rollout with zero host round-trips between steps."""
        if num_steps <= 0:
            raise ValueError(f"num_steps must be positive, got {num_steps}")
        p_arr = _coerce_3d(poses, 7, self.bodies_per_env, "poses")
        v_arr = _coerce_3d(vels, 6, self.bodies_per_env, "vels")
        num_envs = int(p_arr.shape[0])
        if int(v_arr.shape[0]) != num_envs:
            raise ValueError(f"poses num_envs={num_envs} != vels num_envs={v_arr.shape[0]}")
        if num_envs > self.max_envs:
            raise ValueError(f"num_envs={num_envs} exceeds bundle max_envs={self.max_envs}")

        a_ptr = ctypes.POINTER(ctypes.c_float)()
        if actions is not None:
            a_arr = _coerce_3d(actions, 6, self.bodies_per_env, "actions")
            a_ptr = a_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        c_ptr = ctypes.POINTER(ctypes.c_float)()
        if capsule_params is not None:
            c_arr = np.ascontiguousarray(np.asarray(capsule_params, dtype=np.float32))
            if c_arr.shape != (self.bodies_per_env, 4):
                raise ValueError(
                    f"Expected capsule_params shape ({self.bodies_per_env}, 4), got {tuple(c_arr.shape)}"
                )
            c_ptr = c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        out_poses = np.empty((num_envs, self.bodies_per_env, 7), dtype=np.float32)
        out_vels = np.empty((num_envs, self.bodies_per_env, 6), dtype=np.float32)
        out_coll = np.empty((num_envs, self.bodies_per_env), dtype=np.uint32)
        out_cf = np.empty((num_envs, self.bodies_per_env, 3), dtype=np.float32)

        with self._lock:
            self._ensure_loaded_locked()
            t0 = time.perf_counter()
            rc = self._lib.awzeal_we_rollout(
                self._ctx,
                p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                v_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                a_ptr,
                c_ptr,
                num_envs,
                int(num_steps),
                ctypes.c_float(float(dt)),
                ctypes.c_float(float(residual_scale)),
                ctypes.byref(pflag),
                out_poses.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_vels.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_coll.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                out_cf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            exec_ms = (time.perf_counter() - t0) * 1000.0
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_WE_ERR_PREEMPTED:
                self._total_preempted += 1
                raise WePreemptedError("WorldEngine rollout preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_we_rollout failed (rc={rc})")

            self._total_steps += int(num_steps)
            self._last_latency_ms = round(exec_ms / float(num_steps), 3)

        return {
            "next_poses": out_poses,
            "next_vels": out_vels,
            "collision_flags": out_coll,
            "contact_forces": out_cf,
            "ground_contacts": int(np.count_nonzero(out_coll & WE_COLL_GROUND)),
            "capsule_collisions": int(np.count_nonzero(out_coll & WE_COLL_CAPSULE)),
            "awzeal": {
                "backend": "awzeal_worldengine_trt",
                "lane": "WE_LANE_P2",
                "num_envs": num_envs,
                "num_steps": int(num_steps),
                "total_ms": round(exec_ms, 3),
                "ms_per_step": round(exec_ms / float(num_steps), 4),
                "vram_mb": vram_mb,
            },
        }

    def status(self) -> dict[str, Any]:
        return {
            "plan_path": self.plan_path,
            "lib_path": self.lib_path,
            "device_id": self.device_id,
            "lane": "WE_LANE_P2",
            "loaded": self.is_loaded(),
            "on_demand": self.on_demand,
            "vram_bytes": self.vram_bytes(),
            "vram_mb": round(self.vram_bytes() / 1048576.0, 2),
            "max_envs": self.max_envs,
            "bodies_per_env": self.bodies_per_env,
            "state_dim": self.state_dim,
            "residual_dim": self.residual_dim,
            "default_dt": round(self.default_dt, 6),
            "gravity_y": self.gravity_y,
            "ground_y": self.ground_y,
            "total_steps": self._total_steps,
            "total_preempted": self._total_preempted,
            "last_latency_ms": self._last_latency_ms,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="AwzealWorldEngine CLI smoke benchmark")
    ap.add_argument("--plan", default=DEFAULT_WE_PLAN, help="Path to AWWE v1 .plan bundle")
    ap.add_argument("--lib", default=DEFAULT_WE_LIB, help="Path to libawzeal_worldengine.so")
    ap.add_argument("--on-demand", action="store_true", default=False, help="Enable on-demand 0 MiB idle VRAM")
    ap.add_argument("--envs", type=int, default=512, help="Number of parallel environments")
    ap.add_argument("--iters", type=int, default=20, help="Benchmark iterations")
    args = ap.parse_args()

    eng = AwzealWorldEngine(args.plan, lib_path=args.lib, on_demand=args.on_demand)
    try:
        B = eng.bodies_per_env
        poses = np.zeros((args.envs, B, 7), dtype=np.float32)
        poses[:, :, 6] = 1.0  # identity quaternion
        for b in range(B):
            poses[:, b, 0] = float(b) * 0.5
            poses[:, b, 1] = 1.2 + float(b) * 0.1
        vels = np.zeros((args.envs, B, 6), dtype=np.float32)

        eng.step(poses, vels)  # warmup
        lats = []
        for _ in range(max(1, args.iters)):
            res = eng.step(poses, vels)
            lats.append(res["awzeal"]["latency_ms"])
        summary = {
            "status": eng.status(),
            "median_latency_ms": round(float(np.median(lats)), 3),
            "min_latency_ms": round(float(np.min(lats)), 3),
            "ground_contacts": res["ground_contacts"],
            "capsule_collisions": res["capsule_collisions"],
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
