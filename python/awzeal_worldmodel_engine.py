#!/usr/bin/env python3
"""awzeal_worldmodel_engine — Plane 1 Native CUDA + TensorRT 10.13 Batched
Latent World Model Engine (`WM_LANE_P2`).

Wraps `/opt/awzeal/out-bonsai/libawzeal_worldmodel.so` (single mmap'd `"AWWM"` v1
128-byte `.plan` bundle for JEPA/Dreamer/RSSM transitions
`(z_t, a_t) -> (z_{t+1}, reward, uncertainty_sigma, done_prob)` across
256-1,024 parallel imagined futures in `<1 ms` in VRAM).

Features:
  - Zero PyTorch, zero onnxruntime at inference time.
  - Multi-step `horizon` rollout kernel entirely in VRAM (zero host round-trips).
  - Strict physical invariants in VRAM: `uncertainty_sigma >= 0` (softplus),
    `done_prob in [0, 1]` (sigmoid), discounted cumulative return accumulation.
  - `WM_LANE_P2` priority lane with atomic P0 preemption (`preempt()`).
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

DEFAULT_WM_LIB = "/opt/awzeal/out-bonsai/libawzeal_worldmodel.so"
DEFAULT_WM_PLAN = "/opt/awzeal/out-bonsai/wm-selftest-sm120.plan"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"

AWWM_MAGIC = 0x4D575741  # "AWWM" little-endian
AWWM_VERSION = 1
AWWM_HEADER_SIZE = 128
AWWM_HEADER_FMT = "<IIQQQQIIIIIIffff48s"
assert struct.calcsize(AWWM_HEADER_FMT) == AWWM_HEADER_SIZE

AWWM_ARCH_GENERIC = 0
AWWM_ARCH_JEPA = 1
AWWM_ARCH_DREAMER = 2
AWWM_ARCH_RSSM = 3

AWWM_FLAG_FP16 = 1 << 0
AWWM_FLAG_RESIDUAL_Z = 1 << 1

ARCH_NAMES: dict[int, str] = {
    AWWM_ARCH_GENERIC: "generic",
    AWWM_ARCH_JEPA: "jepa",
    AWWM_ARCH_DREAMER: "dreamer",
    AWWM_ARCH_RSSM: "rssm",
}

WM_LANE_P2 = 2
AWZEAL_WM_ERR_PREEMPTED = -100


class WmPreemptedError(RuntimeError):
    """Raised when P0 interactive voice/LLM preempts an in-flight P2 world-model rollout."""


class WmInsufficientVRAMError(RuntimeError):
    """Raised when free GPU VRAM is below the safety floor."""


def _preload_trt_libs() -> None:
    """Ensure libnvinfer.so.10 is loaded with RTLD_GLOBAL before loading libawzeal_worldmodel.so."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    lib_p = trt_dir / "libnvinfer.so.10"
    if lib_p.is_file():
        try:
            ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _bind_wm_lib(lib_path: str | Path) -> ctypes.CDLL:
    _preload_trt_libs()
    lib = ctypes.CDLL(str(lib_path))

    lib.awzeal_wm_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_wm_load.restype = ctypes.c_void_p

    lib.awzeal_wm_reload.argtypes = [ctypes.c_void_p]
    lib.awzeal_wm_reload.restype = ctypes.c_int

    lib.awzeal_wm_is_loaded.argtypes = [ctypes.c_void_p]
    lib.awzeal_wm_is_loaded.restype = ctypes.c_int

    lib.awzeal_wm_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.awzeal_wm_vram_bytes.restype = ctypes.c_size_t

    lib.awzeal_wm_get_dims.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_wm_get_dims.restype = ctypes.c_int

    lib.awzeal_wm_step.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_wm_step.restype = ctypes.c_int

    lib.awzeal_wm_rollout.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_wm_rollout.restype = ctypes.c_int

    lib.awzeal_wm_unload.argtypes = [ctypes.c_void_p]
    lib.awzeal_wm_unload.restype = None

    lib.awzeal_wm_close.argtypes = [ctypes.c_void_p]
    lib.awzeal_wm_close.restype = None

    if hasattr(lib, "awzeal_wm_build_selftest_plan"):
        lib.awzeal_wm_build_selftest_plan.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.awzeal_wm_build_selftest_plan.restype = ctypes.c_int

    return lib


def _coerce_z_2d(z: Any, latent_dim: int) -> np.ndarray:
    """Coerce 1D [D] or 2D [B, D] latent tensor into contiguous float32 [B, D]."""
    arr = np.asarray(z, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D [D] or 2D [B, D] latent state, got shape {tuple(arr.shape)}")
    if arr.shape[0] <= 0 or arr.shape[1] != latent_dim:
        raise ValueError(f"Expected latent_dim={latent_dim}, got shape {tuple(arr.shape)}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _coerce_actions_3d(actions: Any, batch_size: int, action_dim: int) -> np.ndarray:
    """Coerce [A], [B, A], or [B, H, A] action tensor into contiguous float32 [B, H, A]."""
    arr = np.asarray(actions, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, 1, -1)
    elif arr.ndim == 2:
        arr = arr.reshape(arr.shape[0], 1, arr.shape[1])
    if arr.ndim != 3:
        raise ValueError(f"Expected 1D/2D/3D actions, got shape {tuple(arr.shape)}")
    if arr.shape[0] == 1 and batch_size > 1:
        arr = np.broadcast_to(arr, (batch_size, arr.shape[1], arr.shape[2])).copy()
    if arr.shape[0] != batch_size or arr.shape[2] != action_dim or arr.shape[1] <= 0:
        raise ValueError(
            f"Expected actions shape ({batch_size}, H>=1, {action_dim}), got {tuple(arr.shape)}"
        )
    return np.ascontiguousarray(arr, dtype=np.float32)


class AwzealWorldModelEngine:
    """Plane 1 Native CUDA + TensorRT 10.13 Batched Latent World Model (`WM_LANE_P2`)."""

    def __init__(
        self,
        plan_path: str | Path,
        lib_path: str | Path = DEFAULT_WM_LIB,
        *,
        device_id: int = 0,
        on_demand: bool = True,
        idle_unload_s: float = 60.0,
        release_after_rollout: bool = False,
    ) -> None:
        self.plan_path = str(plan_path)
        self.lib_path = str(lib_path)
        self.device_id = int(device_id)
        self.on_demand = bool(on_demand)
        self.idle_unload_s = max(0.0, float(idle_unload_s))
        self.release_after_rollout = bool(release_after_rollout)

        if not Path(self.plan_path).is_file():
            raise FileNotFoundError(f"AWWM .plan not found: {self.plan_path}")
        if not Path(self.lib_path).is_file():
            raise FileNotFoundError(f"libawzeal_worldmodel.so not found: {self.lib_path}")

        self._lib = _bind_wm_lib(self.lib_path)
        self._ctx: int | None = None
        self._lock = threading.Lock()
        self._preempt_flag = ctypes.c_int(0)

        self.max_batch = 1024
        self.latent_dim = 64
        self.action_dim = 16
        self.max_horizon = 32
        self.arch_flags = AWWM_ARCH_JEPA
        self.flags = AWWM_FLAG_RESIDUAL_Z
        self.gamma = 0.99
        self.sigma_min = 1e-4
        self.sigma_max = 10.0
        self.latent_clip = 10.0
        self.has_encoder = False
        self._peek_awwm_header()

        self._last_used = 0.0
        self._total_steps = 0
        self._total_rollouts = 0
        self._total_futures_simulated = 0
        self._total_preempted = 0
        self._last_latency_ms = 0.0
        self._closed = False
        self._out_cache: dict[tuple[int, int, bool], tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

        if not self.on_demand:
            with self._lock:
                self._ensure_loaded_locked()

    def _peek_awwm_header(self) -> None:
        """Read 128-byte AWWM header without touching GPU VRAM."""
        try:
            with open(self.plan_path, "rb") as fp:
                raw = fp.read(AWWM_HEADER_SIZE)
            if len(raw) < AWWM_HEADER_SIZE:
                return
            (
                magic,
                _ver,
                _enc_off,
                enc_sz,
                _tr_off,
                _tr_sz,
                mb,
                ld,
                ad,
                mh,
                af,
                fl,
                gamma,
                smin,
                smax,
                lclip,
                _res,
            ) = struct.unpack(AWWM_HEADER_FMT, raw)
            if magic == AWWM_MAGIC:
                if mb > 0:
                    self.max_batch = int(mb)
                if ld > 0:
                    self.latent_dim = int(ld)
                if ad > 0:
                    self.action_dim = int(ad)
                if mh > 0:
                    self.max_horizon = int(mh)
                self.arch_flags = int(af)
                self.flags = int(fl)
                if 0.0 < gamma <= 1.0:
                    self.gamma = float(gamma)
                if smin >= 0.0:
                    self.sigma_min = float(smin)
                if smax > self.sigma_min:
                    self.sigma_max = float(smax)
                self.latent_clip = float(lclip)
                self.has_encoder = bool(enc_sz > 0)
        except Exception:
            pass

    def _query_dims_locked(self) -> None:
        if not self._ctx:
            return
        mb = ctypes.c_int(0)
        ld = ctypes.c_int(0)
        ad = ctypes.c_int(0)
        mh = ctypes.c_int(0)
        af = ctypes.c_int(0)
        gm = ctypes.c_float(0.0)
        rc = self._lib.awzeal_wm_get_dims(
            self._ctx,
            ctypes.byref(mb),
            ctypes.byref(ld),
            ctypes.byref(ad),
            ctypes.byref(mh),
            ctypes.byref(af),
            ctypes.byref(gm),
        )
        if rc == 0:
            self.max_batch = int(mb.value)
            self.latent_dim = int(ld.value)
            self.action_dim = int(ad.value)
            self.max_horizon = int(mh.value)
            self.arch_flags = int(af.value)
            if 0.0 < gm.value <= 1.0:
                self.gamma = float(gm.value)

    def _ensure_loaded_locked(self) -> None:
        if self._closed:
            raise RuntimeError("AwzealWorldModelEngine is closed")
        if self._ctx is None:
            ctx = self._lib.awzeal_wm_load(self.plan_path.encode("utf-8"), self.device_id)
            if not ctx:
                raise RuntimeError(f"awzeal_wm_load failed for {self.plan_path}")
            self._ctx = int(ctx)
            self._query_dims_locked()
        elif not self._lib.awzeal_wm_is_loaded(self._ctx):
            rc = self._lib.awzeal_wm_reload(self._ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_wm_reload failed (rc={rc})")
            self._query_dims_locked()

    @property
    def arch_name(self) -> str:
        return ARCH_NAMES.get(self.arch_flags, f"arch_{self.arch_flags}")

    def preempt(self) -> None:
        """Signal atomic P0 preemption to abort an in-flight P2 world-model rollout."""
        self._preempt_flag.value = 1

    def clear_preempt(self) -> None:
        self._preempt_flag.value = 0

    def is_loaded(self) -> bool:
        return bool(self._ctx and self._lib.awzeal_wm_is_loaded(self._ctx))

    def vram_bytes(self) -> int:
        if not self._ctx:
            return 0
        return int(self._lib.awzeal_wm_vram_bytes(self._ctx))

    def unload(self) -> None:
        """Release all GPU VRAM immediately (0 MiB idle) while keeping mmap ready."""
        with self._lock:
            if self._ctx:
                self._lib.awzeal_wm_unload(self._ctx)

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
                self._lib.awzeal_wm_close(self._ctx)
                self._ctx = None

    def step(
        self,
        z_t: Any,
        a_t: Any,
        *,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run single-step batched latent transition `(z_t, a_t) -> (z_{t+1}, reward, sigma, done_prob)`."""
        z_arr = _coerce_z_2d(z_t, self.latent_dim)
        batch_size = int(z_arr.shape[0])
        if batch_size > self.max_batch:
            raise ValueError(f"batch_size={batch_size} exceeds bundle max_batch={self.max_batch}")

        a_arr = _coerce_actions_3d(a_t, batch_size, self.action_dim)
        if a_arr.shape[1] != 1:
            raise ValueError(f"step() expects single-step actions [B, A], got {tuple(a_arr.shape)}")
        a_flat = np.ascontiguousarray(a_arr[:, 0, :], dtype=np.float32)

        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag
        out_z = np.empty((batch_size, self.latent_dim), dtype=np.float32)
        out_r = np.empty((batch_size,), dtype=np.float32)
        out_s = np.empty((batch_size,), dtype=np.float32)
        out_d = np.empty((batch_size,), dtype=np.float32)

        t0 = time.perf_counter()
        with self._lock:
            self._ensure_loaded_locked()
            t_exec0 = time.perf_counter()
            rc = self._lib.awzeal_wm_step(
                self._ctx,
                z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                a_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                batch_size,
                ctypes.byref(pflag),
                out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_r.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_d.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            exec_ms = (time.perf_counter() - t_exec0) * 1000.0
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_WM_ERR_PREEMPTED:
                self._total_preempted += 1
                raise WmPreemptedError("World model step preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_wm_step failed (rc={rc})")

            self._total_steps += 1
            self._total_futures_simulated += batch_size
            self._last_latency_ms = round(exec_ms, 3)

            if self.on_demand and self.release_after_rollout:
                self._lib.awzeal_wm_unload(self._ctx)

        return {
            "z_next": out_z,
            "reward": out_r,
            "uncertainty_sigma": out_s,
            "done_prob": out_d,
            "awzeal": {
                "backend": "awzeal_wm_trt",
                "lane": "WM_LANE_P2",
                "arch": self.arch_name,
                "batch_size": batch_size,
                "horizon": 1,
                "latent_dim": self.latent_dim,
                "action_dim": self.action_dim,
                "latency_ms": round(exec_ms, 3),
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "vram_mb": vram_mb,
            },
        }

    def rollout(
        self,
        z_init: Any,
        actions: Any,
        *,
        horizon: int | None = None,
        gamma: float = 0.0,
        return_trajectory: bool = True,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run multi-step batched latent rollout in VRAM with zero host round-trips."""
        z_arr = _coerce_z_2d(z_init, self.latent_dim)
        batch_size = int(z_arr.shape[0])
        if batch_size > self.max_batch:
            raise ValueError(f"batch_size={batch_size} exceeds bundle max_batch={self.max_batch}")

        a_arr = _coerce_actions_3d(actions, batch_size, self.action_dim)
        eff_horizon = int(horizon) if horizon is not None else int(a_arr.shape[1])
        if eff_horizon <= 0 or eff_horizon > self.max_horizon:
            raise ValueError(f"horizon={eff_horizon} outside [1, {self.max_horizon}]")
        if a_arr.shape[1] < eff_horizon:
            raise ValueError(f"actions horizon {a_arr.shape[1]} < requested horizon {eff_horizon}")
        if a_arr.shape[1] > eff_horizon:
            a_arr = np.ascontiguousarray(a_arr[:, :eff_horizon, :], dtype=np.float32)

        eff_gamma = float(gamma) if 0.0 < gamma <= 1.0 else self.gamma
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        t0 = time.perf_counter()
        cache_key = (batch_size, eff_horizon, bool(return_trajectory))
        with self._lock:
            self._ensure_loaded_locked()
            cached = self._out_cache.get(cache_key)
            if cached is None:
                if len(self._out_cache) >= 32:
                    self._out_cache.clear()
                buf_z_final = np.zeros((batch_size, self.latent_dim), dtype=np.float32)
                buf_z_traj = (
                    np.zeros((batch_size, eff_horizon, self.latent_dim), dtype=np.float32)
                    if return_trajectory
                    else None
                )
                buf_rewards = np.zeros((batch_size, eff_horizon), dtype=np.float32)
                buf_sigmas = np.zeros((batch_size, eff_horizon), dtype=np.float32)
                buf_dones = np.zeros((batch_size, eff_horizon), dtype=np.float32)
                buf_cum_reward = np.zeros((batch_size,), dtype=np.float32)
                cached = (
                    buf_z_final,
                    buf_z_traj,
                    buf_rewards,
                    buf_sigmas,
                    buf_dones,
                    buf_cum_reward,
                )
                self._out_cache[cache_key] = cached
            else:
                buf_z_final, buf_z_traj, buf_rewards, buf_sigmas, buf_dones, buf_cum_reward = cached

            traj_ptr = (
                buf_z_traj.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                if buf_z_traj is not None
                else ctypes.POINTER(ctypes.c_float)()
            )

            t_exec0 = time.perf_counter()
            rc = self._lib.awzeal_wm_rollout(
                self._ctx,
                z_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                a_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                batch_size,
                eff_horizon,
                ctypes.c_float(eff_gamma),
                ctypes.byref(pflag),
                buf_z_final.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                traj_ptr,
                buf_rewards.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                buf_sigmas.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                buf_dones.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                buf_cum_reward.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            exec_ms = (time.perf_counter() - t_exec0) * 1000.0
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_WM_ERR_PREEMPTED:
                self._total_preempted += 1
                raise WmPreemptedError("World model rollout preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_wm_rollout failed (rc={rc})")

            self._total_rollouts += 1
            self._total_futures_simulated += batch_size * eff_horizon
            self._last_latency_ms = round(exec_ms, 3)

            if self.on_demand and self.release_after_rollout:
                self._lib.awzeal_wm_unload(self._ctx)

            out_z_final = buf_z_final.copy()
            out_z_traj = buf_z_traj.copy() if buf_z_traj is not None else None
            out_rewards = buf_rewards.copy()
            out_sigmas = buf_sigmas.copy()
            out_dones = buf_dones.copy()
            out_cum_reward = buf_cum_reward.copy()

        result: dict[str, Any] = {
            "z_final": out_z_final,
            "rewards": out_rewards,
            "uncertainty_sigma": out_sigmas,
            "done_prob": out_dones,
            "cumulative_reward": out_cum_reward,
            "best_future_idx": int(np.argmax(out_cum_reward)),
            "awzeal": {
                "backend": "awzeal_wm_trt",
                "lane": "WM_LANE_P2",
                "arch": self.arch_name,
                "batch_size": batch_size,
                "horizon": eff_horizon,
                "gamma": eff_gamma,
                "latent_dim": self.latent_dim,
                "action_dim": self.action_dim,
                "latency_ms": round(exec_ms, 3),
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "vram_mb": vram_mb,
            },
        }
        if out_z_traj is not None:
            result["z_trajectory"] = out_z_traj
        return result

    def status(self) -> dict[str, Any]:
        return {
            "plan_path": self.plan_path,
            "lib_path": self.lib_path,
            "device_id": self.device_id,
            "lane": "WM_LANE_P2",
            "arch": self.arch_name,
            "loaded": self.is_loaded(),
            "on_demand": self.on_demand,
            "vram_bytes": self.vram_bytes(),
            "vram_mb": round(self.vram_bytes() / 1048576.0, 2),
            "max_batch": self.max_batch,
            "latent_dim": self.latent_dim,
            "action_dim": self.action_dim,
            "max_horizon": self.max_horizon,
            "gamma": self.gamma,
            "total_steps": self._total_steps,
            "total_rollouts": self._total_rollouts,
            "total_futures_simulated": self._total_futures_simulated,
            "total_preempted": self._total_preempted,
            "last_latency_ms": self._last_latency_ms,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="AwzealWorldModelEngine CLI smoke benchmark")
    ap.add_argument("--plan", default=DEFAULT_WM_PLAN, help="Path to AWWM v1 .plan bundle")
    ap.add_argument("--lib", default=DEFAULT_WM_LIB, help="Path to libawzeal_worldmodel.so")
    ap.add_argument("--on-demand", action="store_true", default=False, help="Enable on-demand 0 MiB idle VRAM")
    ap.add_argument("--batch", type=int, default=256, help="Parallel imagined futures (256-1024)")
    ap.add_argument("--horizon", type=int, default=4, help="Rollout horizon steps")
    ap.add_argument("--iters", type=int, default=20, help="Benchmark iterations")
    args = ap.parse_args()

    eng = AwzealWorldModelEngine(args.plan, lib_path=args.lib, on_demand=args.on_demand)
    try:
        rng = np.random.default_rng(42)
        z0 = rng.normal(0.0, 0.5, size=(args.batch, eng.latent_dim)).astype(np.float32)
        act = rng.normal(0.0, 0.3, size=(args.batch, args.horizon, eng.action_dim)).astype(np.float32)
        eng.rollout(z0, act, return_trajectory=True)  # warmup
        lats = []
        for _ in range(max(1, args.iters)):
            res = eng.rollout(z0, act, return_trajectory=True)
            lats.append(res["awzeal"]["latency_ms"])
        summary = {
            "status": eng.status(),
            "median_latency_ms": round(float(np.median(lats)), 3),
            "min_latency_ms": round(float(np.min(lats)), 3),
            "mean_sigma": round(float(np.mean(res["uncertainty_sigma"])), 4),
            "mean_done_prob": round(float(np.mean(res["done_prob"])), 4),
            "best_future_idx": res["best_future_idx"],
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
