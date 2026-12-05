#!/usr/bin/env python3
"""awzeal_mcts_engine — Plane 1 Native CUDA + TensorRT 10.13 GPU-Parallel
MCTS / PUCT Planner Engine (`MCTS_LANE_P2`) for Six Pillars P3 MCTS Planning.

Wraps `/opt/awzeal/out-bonsai/libawzeal_mcts.so` (single mmap'd `"AWMC"` v1
128-byte `.plan` bundle: TensorRT 10.13 Policy+Value head + pure-CUDA parallel
UCB1/PUCT tree selection with virtual loss, lock-free expansion, discounted
rollout, backpropagation, and UCB dominance branch pruning entirely in VRAM).

Features:
  - Zero PyTorch, zero onnxruntime at inference time.
  - 1,024+ PUCT rollouts in <2 ms entirely in VRAM.
  - `MCTS_LANE_P2` priority lane with atomic P0 preemption (`preempt()`).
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

DEFAULT_MCTS_LIB = "/opt/awzeal/out-bonsai/libawzeal_mcts.so"
DEFAULT_MCTS_PLAN = "/opt/awzeal/out-bonsai/mcts-selftest-sm120.plan"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"

AWMC_MAGIC = 0x434D5741  # "AWMC" little-endian
AWMC_VERSION = 1
AWMC_HEADER_SIZE = 128
AWMC_HEADER_FMT = "<IIQQQQIIIIIIffff48s"
assert struct.calcsize(AWMC_HEADER_FMT) == AWMC_HEADER_SIZE

MCTS_LANE_P2 = 2
AWZEAL_MCTS_ERR_PREEMPTED = -100


class MctsPreemptedError(RuntimeError):
    """Raised when P0 interactive voice/LLM preempts an in-flight P2 MCTS plan."""


class MctsInsufficientVRAMError(RuntimeError):
    """Raised when free GPU VRAM is below the safety floor."""


def _preload_trt_libs() -> None:
    """Ensure libnvinfer.so.10 is loaded with RTLD_GLOBAL before loading libawzeal_mcts.so."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    lib_p = trt_dir / "libnvinfer.so.10"
    if lib_p.is_file():
        try:
            ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _bind_mcts_lib(lib_path: str | Path) -> ctypes.CDLL:
    _preload_trt_libs()
    lib = ctypes.CDLL(str(lib_path))

    lib.awzeal_mcts_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_mcts_load.restype = ctypes.c_void_p

    lib.awzeal_mcts_reload.argtypes = [ctypes.c_void_p]
    lib.awzeal_mcts_reload.restype = ctypes.c_int

    lib.awzeal_mcts_is_loaded.argtypes = [ctypes.c_void_p]
    lib.awzeal_mcts_is_loaded.restype = ctypes.c_int

    lib.awzeal_mcts_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.awzeal_mcts_vram_bytes.restype = ctypes.c_size_t

    lib.awzeal_mcts_get_dims.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_mcts_get_dims.restype = ctypes.c_int

    lib.awzeal_mcts_search.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.awzeal_mcts_search.restype = ctypes.c_int

    lib.awzeal_mcts_unload.argtypes = [ctypes.c_void_p]
    lib.awzeal_mcts_unload.restype = None

    lib.awzeal_mcts_close.argtypes = [ctypes.c_void_p]
    lib.awzeal_mcts_close.restype = None

    if hasattr(lib, "awzeal_mcts_build_selftest_plan"):
        lib.awzeal_mcts_build_selftest_plan.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.awzeal_mcts_build_selftest_plan.restype = ctypes.c_int

    return lib


class AwzealMctsEngine:
    """Plane 1 Native CUDA + TensorRT 10.13 GPU-Parallel MCTS / PUCT Engine (`MCTS_LANE_P2`)."""

    def __init__(
        self,
        plan_path: str | Path,
        lib_path: str | Path = DEFAULT_MCTS_LIB,
        *,
        device_id: int = 0,
        on_demand: bool = True,
        idle_unload_s: float = 60.0,
        release_after_search: bool = False,
    ) -> None:
        self.plan_path = str(plan_path)
        self.lib_path = str(lib_path)
        self.device_id = int(device_id)
        self.on_demand = bool(on_demand)
        self.idle_unload_s = max(0.0, float(idle_unload_s))
        self.release_after_search = bool(release_after_search)

        if not Path(self.plan_path).is_file():
            raise FileNotFoundError(f"AWMC .plan not found: {self.plan_path}")
        if not Path(self.lib_path).is_file():
            raise FileNotFoundError(f"libawzeal_mcts.so not found: {self.lib_path}")

        self._lib = _bind_mcts_lib(self.lib_path)
        self._ctx: int | None = None
        self._lock = threading.Lock()
        self._preempt_flag = ctypes.c_int(0)

        self.state_dim = 64
        self.max_actions = 16
        self.max_depth = 8
        self.max_nodes = 16384
        self.max_batch_eval = 32
        self.default_c_puct = 1.5
        self.default_gamma = 0.95
        self.default_prune_eps = 1e-3
        self.default_vl_penalty = 0.5
        self.has_dynamics = False
        self._peek_awmc_header()

        self._last_used = 0.0
        self._total_searches = 0
        self._total_rollouts = 0
        self._total_preempted = 0
        self._last_latency_ms = 0.0
        self._closed = False

        if not self.on_demand:
            with self._lock:
                self._ensure_loaded_locked()

    def _peek_awmc_header(self) -> None:
        """Read 128-byte AWMC header without touching GPU VRAM."""
        try:
            with open(self.plan_path, "rb") as fp:
                raw = fp.read(AWMC_HEADER_SIZE)
            if len(raw) < AWMC_HEADER_SIZE:
                return
            (
                magic,
                _ver,
                _pv_off,
                _pv_sz,
                _dyn_off,
                dyn_sz,
                sd,
                ma,
                md,
                mn,
                mb,
                _flags,
                cp,
                gm,
                pe,
                vl,
                _res,
            ) = struct.unpack(AWMC_HEADER_FMT, raw)
            if magic == AWMC_MAGIC:
                if sd > 0:
                    self.state_dim = int(sd)
                if ma > 0:
                    self.max_actions = int(ma)
                if md > 0:
                    self.max_depth = int(md)
                if mn > 0:
                    self.max_nodes = int(mn)
                if mb > 0:
                    self.max_batch_eval = int(mb)
                if cp > 0.0:
                    self.default_c_puct = float(cp)
                if gm > 0.0:
                    self.default_gamma = float(gm)
                if pe >= 0.0:
                    self.default_prune_eps = float(pe)
                if vl > 0.0:
                    self.default_vl_penalty = float(vl)
                self.has_dynamics = bool(dyn_sz > 0)
        except Exception:
            pass

    def _query_dims_locked(self) -> None:
        if not self._ctx:
            return
        sd = ctypes.c_int(0)
        ma = ctypes.c_int(0)
        md = ctypes.c_int(0)
        mn = ctypes.c_int(0)
        cp = ctypes.c_float(0.0)
        gm = ctypes.c_float(0.0)
        rc = self._lib.awzeal_mcts_get_dims(
            self._ctx,
            ctypes.byref(sd),
            ctypes.byref(ma),
            ctypes.byref(md),
            ctypes.byref(mn),
            ctypes.byref(cp),
            ctypes.byref(gm),
        )
        if rc == 0:
            self.state_dim = int(sd.value)
            self.max_actions = int(ma.value)
            self.max_depth = int(md.value)
            self.max_nodes = int(mn.value)
            if cp.value > 0.0:
                self.default_c_puct = float(cp.value)
            if gm.value > 0.0:
                self.default_gamma = float(gm.value)

    def _ensure_loaded_locked(self) -> None:
        if self._closed:
            raise RuntimeError("AwzealMctsEngine is closed")
        if self._ctx is None:
            ctx = self._lib.awzeal_mcts_load(self.plan_path.encode("utf-8"), self.device_id)
            if not ctx:
                raise RuntimeError(f"awzeal_mcts_load failed for {self.plan_path}")
            self._ctx = int(ctx)
            self._query_dims_locked()
        elif not self._lib.awzeal_mcts_is_loaded(self._ctx):
            rc = self._lib.awzeal_mcts_reload(self._ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_mcts_reload failed (rc={rc})")
            self._query_dims_locked()

    def preempt(self) -> None:
        """Signal atomic P0 preemption to abort an in-flight P2 MCTS search."""
        self._preempt_flag.value = 1

    def clear_preempt(self) -> None:
        self._preempt_flag.value = 0

    def is_loaded(self) -> bool:
        return bool(self._ctx and self._lib.awzeal_mcts_is_loaded(self._ctx))

    def vram_bytes(self) -> int:
        if not self._ctx:
            return 0
        return int(self._lib.awzeal_mcts_vram_bytes(self._ctx))

    def unload(self) -> None:
        """Release all GPU VRAM immediately (0 MiB idle) while keeping mmap ready."""
        with self._lock:
            if self._ctx:
                self._lib.awzeal_mcts_unload(self._ctx)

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
                self._lib.awzeal_mcts_close(self._ctx)
                self._ctx = None

    def search(
        self,
        root_state: Any,
        *,
        num_actions: int | None = None,
        num_rollouts: int = 1024,
        max_depth: int = 0,
        action_rewards: Any = None,
        action_mask: Any = None,
        action_names: list[str] | None = None,
        c_puct: float = 0.0,
        gamma: float = 0.0,
        prune_threshold: float = -1.0,
        seed: int = 0,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run native TRT Policy+Value + GPU-parallel CUDA PUCT/UCB1 MCTS search in VRAM."""
        state_arr = np.ascontiguousarray(np.asarray(root_state, dtype=np.float32).reshape(-1))
        if state_arr.size < self.state_dim:
            padded = np.zeros((self.state_dim,), dtype=np.float32)
            padded[: state_arr.size] = state_arr
            state_arr = padded
        elif state_arr.size > self.state_dim:
            state_arr = np.ascontiguousarray(state_arr[: self.state_dim], dtype=np.float32)

        rewards_arr: np.ndarray | None = None
        if action_rewards is not None:
            rewards_arr = np.ascontiguousarray(np.asarray(action_rewards, dtype=np.float32).reshape(-1))

        mask_arr: np.ndarray | None = None
        if action_mask is not None:
            mask_arr = np.ascontiguousarray((np.asarray(action_mask).reshape(-1) != 0).astype(np.uint8))

        if num_actions is None:
            if rewards_arr is not None:
                eff_actions = int(rewards_arr.size)
            elif mask_arr is not None:
                eff_actions = int(mask_arr.size)
            else:
                eff_actions = self.max_actions
        else:
            eff_actions = int(num_actions)

        if eff_actions <= 0 or eff_actions > self.max_actions:
            raise ValueError(f"num_actions={eff_actions} out of bounds [1, {self.max_actions}]")
        if rewards_arr is not None and rewards_arr.size != eff_actions:
            raise ValueError(f"action_rewards length {rewards_arr.size} != num_actions {eff_actions}")
        if mask_arr is not None and mask_arr.size != eff_actions:
            raise ValueError(f"action_mask length {mask_arr.size} != num_actions {eff_actions}")
        if num_rollouts <= 0:
            raise ValueError(f"num_rollouts must be positive, got {num_rollouts}")

        eff_depth = int(max_depth) if max_depth > 0 else self.max_depth
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        out_best = ctypes.c_int32(0)
        out_visits = np.empty((eff_actions,), dtype=np.int32)
        out_root_q = np.empty((eff_actions,), dtype=np.float32)
        out_root_priors = np.empty((eff_actions,), dtype=np.float32)
        out_root_val = ctypes.c_float(0.0)
        out_pruned = ctypes.c_int32(0)
        out_nodes = ctypes.c_int32(0)

        rewards_ptr = (
            rewards_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            if rewards_arr is not None
            else ctypes.POINTER(ctypes.c_float)()
        )
        mask_ptr = (
            mask_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
            if mask_arr is not None
            else ctypes.POINTER(ctypes.c_uint8)()
        )

        t0 = time.perf_counter()
        with self._lock:
            self._ensure_loaded_locked()
            t_exec0 = time.perf_counter()
            rc = self._lib.awzeal_mcts_search(
                self._ctx,
                state_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                rewards_ptr,
                mask_ptr,
                eff_actions,
                int(num_rollouts),
                eff_depth,
                ctypes.c_float(float(c_puct)),
                ctypes.c_float(float(gamma)),
                ctypes.c_float(float(prune_threshold)),
                ctypes.c_uint64(int(seed) & 0xFFFFFFFFFFFFFFFF),
                ctypes.byref(pflag),
                ctypes.byref(out_best),
                out_visits.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_root_q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_root_priors.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(out_root_val),
                ctypes.byref(out_pruned),
                ctypes.byref(out_nodes),
            )
            exec_ms = (time.perf_counter() - t_exec0) * 1000.0
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_MCTS_ERR_PREEMPTED:
                self._total_preempted += 1
                raise MctsPreemptedError("MCTS search preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_mcts_search failed (rc={rc})")

            self._total_searches += 1
            self._total_rollouts += int(num_rollouts)
            self._last_latency_ms = round(exec_ms, 3)

            if self.on_demand and self.release_after_search:
                self._lib.awzeal_mcts_unload(self._ctx)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        best_idx = int(out_best.value)
        best_name = (
            action_names[best_idx]
            if (action_names and 0 <= best_idx < len(action_names))
            else f"action_{best_idx}"
        )
        v_sum = int(np.sum(out_visits))
        visit_probs = (
            (out_visits.astype(np.float32) / float(v_sum))
            if v_sum > 0
            else np.zeros((eff_actions,), dtype=np.float32)
        )

        return {
            "best_action": best_idx,
            "best_action_name": best_name,
            "visit_counts": out_visits,
            "visit_probs": visit_probs,
            "root_q_values": out_root_q,
            "root_priors": out_root_priors,
            "root_value": float(out_root_val.value),
            "pruned_branches": int(out_pruned.value),
            "nodes_expanded": int(out_nodes.value),
            "awzeal": {
                "backend": "awzeal_mcts_trt",
                "lane": "MCTS_LANE_P2",
                "pillar": "P3_MCTS_PLANNING",
                "num_actions": eff_actions,
                "num_rollouts": int(num_rollouts),
                "max_depth": eff_depth,
                "latency_ms": round(exec_ms, 3),
                "total_ms": total_ms,
                "rollouts_per_ms": round(float(num_rollouts) / max(exec_ms, 1e-4), 1),
                "vram_mb": vram_mb,
            },
        }

    def status(self) -> dict[str, Any]:
        return {
            "plan_path": self.plan_path,
            "lib_path": self.lib_path,
            "device_id": self.device_id,
            "lane": "MCTS_LANE_P2",
            "pillar": "P3_MCTS_PLANNING",
            "loaded": self.is_loaded(),
            "on_demand": self.on_demand,
            "vram_bytes": self.vram_bytes(),
            "vram_mb": round(self.vram_bytes() / 1048576.0, 2),
            "state_dim": self.state_dim,
            "max_actions": self.max_actions,
            "max_depth": self.max_depth,
            "max_nodes": self.max_nodes,
            "default_c_puct": self.default_c_puct,
            "default_gamma": self.default_gamma,
            "total_searches": self._total_searches,
            "total_rollouts": self._total_rollouts,
            "total_preempted": self._total_preempted,
            "last_latency_ms": self._last_latency_ms,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="AwzealMctsEngine CLI smoke benchmark")
    ap.add_argument("--plan", default=DEFAULT_MCTS_PLAN, help="Path to AWMC v1 .plan bundle")
    ap.add_argument("--lib", default=DEFAULT_MCTS_LIB, help="Path to libawzeal_mcts.so")
    ap.add_argument("--on-demand", action="store_true", default=False, help="Enable on-demand 0 MiB idle VRAM")
    ap.add_argument("--actions", type=int, default=8, help="Number of candidate actions")
    ap.add_argument("--rollouts", type=int, default=1024, help="Parallel PUCT rollouts per search")
    ap.add_argument("--iters", type=int, default=10, help="Benchmark iterations")
    args = ap.parse_args()

    eng = AwzealMctsEngine(args.plan, lib_path=args.lib, on_demand=args.on_demand)
    try:
        rng = np.random.default_rng(42)
        state = rng.normal(0.0, 0.5, size=(eng.state_dim,)).astype(np.float32)
        rewards = np.full((args.actions,), 0.15, dtype=np.float32)
        target_a = min(3, args.actions - 1)
        rewards[target_a] = 0.95
        eng.search(state, num_actions=args.actions, num_rollouts=args.rollouts, action_rewards=rewards)
        lats = []
        res: dict[str, Any] = {}
        for i in range(max(1, args.iters)):
            res = eng.search(
                state,
                num_actions=args.actions,
                num_rollouts=args.rollouts,
                action_rewards=rewards,
                seed=100 + i,
            )
            lats.append(res["awzeal"]["latency_ms"])
        summary = {
            "status": eng.status(),
            "median_latency_ms": round(float(np.median(lats)), 3),
            "min_latency_ms": round(float(np.min(lats)), 3),
            "best_action": res["best_action"],
            "expected_best_action": target_a,
            "visit_counts": res["visit_counts"].tolist(),
            "root_q_values": [round(float(x), 4) for x in res["root_q_values"]],
            "pruned_branches": res["pruned_branches"],
            "nodes_expanded": res["nodes_expanded"],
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
