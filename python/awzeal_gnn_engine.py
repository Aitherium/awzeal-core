#!/usr/bin/env python3
"""awzeal_gnn_engine — Plane 1 Native CUDA + TensorRT 10.13 Graph / Network-Flow
& Code-Topology GNN Engine (`GNN_LANE_P2`).

Wraps `/opt/awzeal/out-bonsai/libawzeal_gnn.so` (single mmap'd `"AWGN"` v1 `.plan`
bundle: required TRT `node_head` + optional TRT `edge_head` + in-VRAM CUDA CSR
sparse edge symmetric degree-normalized message passing, 2.5-sigma-clipped
structural baseline normalization, `[0, 1]` anomaly scoring, and 2-hop CSR
blast-radius impact propagation).

Target graph / topology domains:
  - AitherFirewall: packet-flow intrusion detection & lateral-movement hubs
  - aither-codegraph: code-topology blast-radius scoring & hotspot ranking
  - knowledge-graph: knowledge-graph anomaly & structural-mismatch detection

Features:
  - Zero PyTorch, zero onnxruntime at inference time.
  - `GNN_LANE_P2` priority lane with atomic P0 preemption (`preempt()`).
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

DEFAULT_GNN_LIB = "/opt/awzeal/out-bonsai/libawzeal_gnn.so"
DEFAULT_GNN_PLAN = "/opt/awzeal/out-bonsai/gnn-selftest-sm120.plan"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"

AWGN_MAGIC = 0x4E475741  # "AWGN" little-endian
AWGN_VERSION = 1
AWGN_HEADER_SIZE = 128
AWGN_HEADER_FMT = "<IIQQQQIIIIIIIffff44s"
assert struct.calcsize(AWGN_HEADER_FMT) == AWGN_HEADER_SIZE

AWGN_DOMAIN_GENERIC = 0
AWGN_DOMAIN_FIREWALL = 1
AWGN_DOMAIN_CODEGRAPH = 2
AWGN_DOMAIN_KNOWLEDGE_GRAPH = 3

DOMAIN_NAMES: dict[int, str] = {
    AWGN_DOMAIN_GENERIC: "generic",
    AWGN_DOMAIN_FIREWALL: "firewall",
    AWGN_DOMAIN_CODEGRAPH: "codegraph",
    AWGN_DOMAIN_KNOWLEDGE_GRAPH: "knowledge_graph",
}

GNN_LANE_P2 = 2
AWZEAL_GNN_ERR_PREEMPTED = -100


class GnnPreemptedError(RuntimeError):
    """Raised when P0 interactive voice/LLM preempts an in-flight P2 GNN task."""


class GnnInsufficientVRAMError(RuntimeError):
    """Raised when free GPU VRAM is below the safety floor."""


def _preload_trt_libs() -> None:
    """Ensure libnvinfer.so.10 is loaded with RTLD_GLOBAL before loading libawzeal_gnn.so."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    lib_p = trt_dir / "libnvinfer.so.10"
    if lib_p.is_file():
        try:
            ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _bind_gnn_lib(lib_path: str | Path) -> ctypes.CDLL:
    _preload_trt_libs()
    lib = ctypes.CDLL(str(lib_path))

    lib.awzeal_gnn_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_gnn_load.restype = ctypes.c_void_p

    lib.awzeal_gnn_reload.argtypes = [ctypes.c_void_p]
    lib.awzeal_gnn_reload.restype = ctypes.c_int

    lib.awzeal_gnn_is_loaded.argtypes = [ctypes.c_void_p]
    lib.awzeal_gnn_is_loaded.restype = ctypes.c_int

    lib.awzeal_gnn_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.awzeal_gnn_vram_bytes.restype = ctypes.c_size_t

    lib.awzeal_gnn_get_dims.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_gnn_get_dims.restype = ctypes.c_int

    lib.awzeal_gnn_infer.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_gnn_infer.restype = ctypes.c_int

    lib.awzeal_gnn_csr_message_pass.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_gnn_csr_message_pass.restype = ctypes.c_int

    lib.awzeal_gnn_unload.argtypes = [ctypes.c_void_p]
    lib.awzeal_gnn_unload.restype = None

    lib.awzeal_gnn_close.argtypes = [ctypes.c_void_p]
    lib.awzeal_gnn_close.restype = None

    if hasattr(lib, "awzeal_gnn_build_selftest_plan"):
        lib.awzeal_gnn_build_selftest_plan.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.awzeal_gnn_build_selftest_plan.restype = ctypes.c_int

    return lib


def edge_list_to_csr(
    num_nodes: int,
    edges: list[tuple[int, int]] | np.ndarray,
    edge_weights: list[float] | np.ndarray | None = None,
    *,
    undirected: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Convert an edge list [(u, v), ...] into CSR (row_ptr, col_idx, edge_weights)."""
    n = int(num_nodes)
    if n <= 0:
        raise ValueError(f"num_nodes must be positive, got {num_nodes}")

    if len(edges) == 0:
        row_ptr = np.zeros((n + 1,), dtype=np.int32)
        col_idx = np.zeros((0,), dtype=np.int32)
        ew_out = np.zeros((0,), dtype=np.float32) if edge_weights is not None else None
        return row_ptr, col_idx, ew_out

    e_arr = np.asarray(edges, dtype=np.int32)
    if e_arr.ndim != 2 or e_arr.shape[1] != 2:
        raise ValueError(f"edges must have shape [E, 2], got {tuple(e_arr.shape)}")
    src = e_arr[:, 0]
    dst = e_arr[:, 1]
    w_arr: np.ndarray | None = None
    if edge_weights is not None:
        w_arr = np.asarray(edge_weights, dtype=np.float32).reshape(-1)
        if w_arr.shape[0] != e_arr.shape[0]:
            raise ValueError("edge_weights length must match edges length")

    if undirected:
        src = np.concatenate([src, dst])
        dst = np.concatenate([e_arr[:, 1], e_arr[:, 0]])
        if w_arr is not None:
            w_arr = np.concatenate([w_arr, w_arr])

    order = np.argsort(src, kind="stable")
    src = src[order]
    dst = np.ascontiguousarray(dst[order], dtype=np.int32)
    if w_arr is not None:
        w_arr = np.ascontiguousarray(w_arr[order], dtype=np.float32)

    counts = np.bincount(src, minlength=n).astype(np.int32)
    row_ptr = np.zeros((n + 1,), dtype=np.int32)
    row_ptr[1:] = np.cumsum(counts, dtype=np.int32)
    return row_ptr, dst, w_arr


def _coerce_graph_inputs(
    node_feats: Any,
    row_ptr: Any,
    col_idx: Any,
    edge_weights: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    x = np.ascontiguousarray(np.asarray(node_feats, dtype=np.float32))
    if x.ndim != 2 or x.shape[0] <= 0 or x.shape[1] <= 0:
        raise ValueError(f"Expected 2D [N, F] node_feats, got shape {tuple(x.shape)}")
    n = int(x.shape[0])

    rp = np.ascontiguousarray(np.asarray(row_ptr, dtype=np.int32).reshape(-1))
    if rp.shape[0] != n + 1:
        raise ValueError(f"Expected row_ptr length N+1={n + 1}, got {rp.shape[0]}")

    ci = np.ascontiguousarray(np.asarray(col_idx, dtype=np.int32).reshape(-1))
    ew: np.ndarray | None = None
    if edge_weights is not None:
        ew = np.ascontiguousarray(np.asarray(edge_weights, dtype=np.float32).reshape(-1))
        if ew.shape[0] != ci.shape[0]:
            raise ValueError(f"edge_weights length {ew.shape[0]} != num_edges {ci.shape[0]}")
    return x, rp, ci, ew


class AwzealGnnEngine:
    """Plane 1 Native CUDA + TensorRT 10.13 Graph / Topology GNN Engine (`GNN_LANE_P2`)."""

    def __init__(
        self,
        plan_path: str | Path,
        lib_path: str | Path = DEFAULT_GNN_LIB,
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
            raise FileNotFoundError(f"AWGN .plan not found: {self.plan_path}")
        if not Path(self.lib_path).is_file():
            raise FileNotFoundError(f"libawzeal_gnn.so not found: {self.lib_path}")

        self._lib = _bind_gnn_lib(self.lib_path)
        self._ctx: int | None = None
        self._lock = threading.Lock()
        self._preempt_flag = ctypes.c_int(0)

        self.max_nodes = 4096
        self.max_edges = 32768
        self.feat_dim = 16
        self.embed_dim = 32
        self.num_hops = 2
        self.domain_flags = AWGN_DOMAIN_GENERIC
        self.anomaly_thresh = 0.5
        self.has_edge_head = False
        self._peek_awgn_header()

        self._last_used = 0.0
        self._total_infers = 0
        self._total_mp_calls = 0
        self._total_preempted = 0
        self._last_latency_ms = 0.0
        self._closed = False

        if not self.on_demand:
            with self._lock:
                self._ensure_loaded_locked()

    def _peek_awgn_header(self) -> None:
        """Read 128-byte AWGN header without touching GPU VRAM."""
        try:
            with open(self.plan_path, "rb") as fp:
                raw = fp.read(AWGN_HEADER_SIZE)
            if len(raw) < AWGN_HEADER_SIZE:
                return
            (
                magic,
                _ver,
                _nh_off,
                _nh_sz,
                _eh_off,
                eh_sz,
                mn,
                me,
                fd,
                ed,
                nh,
                df,
                _flags,
                ath,
                _alpha,
                _beta,
                _eps,
                _res,
            ) = struct.unpack(AWGN_HEADER_FMT, raw)
            if magic == AWGN_MAGIC:
                if mn > 0:
                    self.max_nodes = int(mn)
                if me > 0:
                    self.max_edges = int(me)
                if fd > 0:
                    self.feat_dim = int(fd)
                if ed > 0:
                    self.embed_dim = int(ed)
                if nh > 0:
                    self.num_hops = int(nh)
                self.domain_flags = int(df)
                if ath > 0.0:
                    self.anomaly_thresh = float(ath)
                self.has_edge_head = bool(eh_sz > 0)
        except Exception:
            pass

    def _query_dims_locked(self) -> None:
        if not self._ctx:
            return
        mn = ctypes.c_int(0)
        me = ctypes.c_int(0)
        fd = ctypes.c_int(0)
        ed = ctypes.c_int(0)
        nh = ctypes.c_int(0)
        df = ctypes.c_int(0)
        ath = ctypes.c_float(0.0)
        rc = self._lib.awzeal_gnn_get_dims(
            self._ctx,
            ctypes.byref(mn),
            ctypes.byref(me),
            ctypes.byref(fd),
            ctypes.byref(ed),
            ctypes.byref(nh),
            ctypes.byref(df),
            ctypes.byref(ath),
        )
        if rc == 0:
            self.max_nodes = int(mn.value)
            self.max_edges = int(me.value)
            self.feat_dim = int(fd.value)
            self.embed_dim = int(ed.value)
            self.num_hops = int(nh.value)
            self.domain_flags = int(df.value)
            if ath.value > 0.0:
                self.anomaly_thresh = float(ath.value)

    def _ensure_loaded_locked(self) -> None:
        if self._closed:
            raise RuntimeError("AwzealGnnEngine is closed")
        if self._ctx is None:
            ctx = self._lib.awzeal_gnn_load(self.plan_path.encode("utf-8"), self.device_id)
            if not ctx:
                raise RuntimeError(f"awzeal_gnn_load failed for {self.plan_path}")
            self._ctx = int(ctx)
            self._query_dims_locked()
        elif not self._lib.awzeal_gnn_is_loaded(self._ctx):
            rc = self._lib.awzeal_gnn_reload(self._ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_gnn_reload failed (rc={rc})")
            self._query_dims_locked()

    @property
    def domain_name(self) -> str:
        return DOMAIN_NAMES.get(self.domain_flags, f"domain_{self.domain_flags}")

    def preempt(self) -> None:
        """Signal atomic P0 preemption to abort an in-flight P2 GNN job."""
        self._preempt_flag.value = 1

    def clear_preempt(self) -> None:
        self._preempt_flag.value = 0

    def is_loaded(self) -> bool:
        return bool(self._ctx and self._lib.awzeal_gnn_is_loaded(self._ctx))

    def vram_bytes(self) -> int:
        if not self._ctx:
            return 0
        return int(self._lib.awzeal_gnn_vram_bytes(self._ctx))

    def unload(self) -> None:
        """Release all GPU VRAM immediately (0 MiB idle) while keeping mmap ready."""
        with self._lock:
            if self._ctx:
                self._lib.awzeal_gnn_unload(self._ctx)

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
                self._lib.awzeal_gnn_close(self._ctx)
                self._ctx = None

    def infer(
        self,
        node_feats: Any,
        row_ptr: Any,
        col_idx: Any,
        *,
        edge_weights: Any = None,
        node_names: list[str] | None = None,
        top_k: int = 5,
        anomaly_thresh: float = 0.0,
        return_edge_scores: bool = False,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run CSR degree-normalized message passing + TRT node/edge scoring + blast-radius ranking."""
        x, rp, ci, ew = _coerce_graph_inputs(node_feats, row_ptr, col_idx, edge_weights)
        num_nodes, feat_dim = int(x.shape[0]), int(x.shape[1])
        num_edges = int(ci.shape[0])

        if num_nodes > self.max_nodes:
            raise ValueError(f"num_nodes={num_nodes} exceeds bundle max_nodes={self.max_nodes}")
        if num_edges > self.max_edges:
            raise ValueError(f"num_edges={num_edges} exceeds bundle max_edges={self.max_edges}")
        if feat_dim != self.feat_dim:
            raise ValueError(f"feat_dim={feat_dim} does not match bundle feat_dim={self.feat_dim}")

        eff_k = max(0, min(int(top_k), num_nodes))
        eff_thresh = float(anomaly_thresh) if anomaly_thresh > 0.0 else self.anomaly_thresh
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        out_emb = np.empty((num_nodes, self.embed_dim), dtype=np.float32)
        out_anom = np.empty((num_nodes,), dtype=np.float32)
        out_blast = np.empty((num_nodes,), dtype=np.float32)
        out_topk_nodes = np.empty((eff_k,), dtype=np.int32) if eff_k > 0 else None
        out_topk_scores = np.empty((eff_k,), dtype=np.float32) if eff_k > 0 else None
        out_edges = np.empty((num_edges,), dtype=np.float32) if (return_edge_scores and num_edges > 0) else None

        col_ptr = ci.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if num_edges > 0 else None
        ew_ptr = ew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if (ew is not None and num_edges > 0) else None
        topk_n_ptr = out_topk_nodes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if out_topk_nodes is not None else None
        topk_s_ptr = out_topk_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if out_topk_scores is not None else None
        edge_s_ptr = out_edges.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if out_edges is not None else None

        t0 = time.perf_counter()
        with self._lock:
            self._ensure_loaded_locked()
            t_exec0 = time.perf_counter()
            rc = self._lib.awzeal_gnn_infer(
                self._ctx,
                x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                rp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                col_ptr,
                ew_ptr,
                num_nodes,
                num_edges,
                eff_k,
                ctypes.byref(pflag),
                out_emb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_anom.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_blast.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                topk_n_ptr,
                topk_s_ptr,
                edge_s_ptr,
            )
            exec_ms = (time.perf_counter() - t_exec0) * 1000.0
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_GNN_ERR_PREEMPTED:
                self._total_preempted += 1
                raise GnnPreemptedError("GNN inference preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_gnn_infer failed (rc={rc})")

            self._total_infers += 1
            self._last_latency_ms = round(exec_ms, 3)

            if self.on_demand and self.release_after_infer:
                self._lib.awzeal_gnn_unload(self._ctx)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        top_k_list: list[dict[str, Any]] = []
        if out_topk_nodes is not None and out_topk_scores is not None:
            for rank in range(eff_k):
                nid = int(out_topk_nodes[rank])
                nname = node_names[nid] if (node_names and nid < len(node_names)) else f"node_{nid}"
                top_k_list.append(
                    {
                        "rank": rank + 1,
                        "node_id": nid,
                        "node_name": nname,
                        "blast_radius_score": round(float(out_topk_scores[rank]), 5),
                        "anomaly_score": round(float(out_anom[nid]), 5),
                    }
                )

        anomalous_nodes: list[dict[str, Any]] = []
        for idx in np.flatnonzero(out_anom >= eff_thresh):
            nid = int(idx)
            nname = node_names[nid] if (node_names and nid < len(node_names)) else f"node_{nid}"
            anomalous_nodes.append(
                {
                    "node_id": nid,
                    "node_name": nname,
                    "anomaly_score": round(float(out_anom[nid]), 5),
                    "blast_radius_score": round(float(out_blast[nid]), 5),
                }
            )
        anomalous_nodes.sort(key=lambda d: d["anomaly_score"], reverse=True)

        return {
            "embeddings": out_emb,
            "anomaly_scores": out_anom,
            "blast_radius_scores": out_blast,
            "top_k_nodes": top_k_list,
            "top_k_node_ids": out_topk_nodes if out_topk_nodes is not None else np.zeros((0,), dtype=np.int32),
            "top_k_scores": out_topk_scores if out_topk_scores is not None else np.zeros((0,), dtype=np.float32),
            "anomalous_nodes": anomalous_nodes,
            "has_anomaly": len(anomalous_nodes) > 0,
            "edge_scores": out_edges,
            "awzeal": {
                "backend": "awzeal_gnn_trt",
                "lane": "GNN_LANE_P2",
                "domain": self.domain_name,
                "num_nodes": num_nodes,
                "num_edges": num_edges,
                "feat_dim": feat_dim,
                "embed_dim": self.embed_dim,
                "num_hops": self.num_hops,
                "latency_ms": round(exec_ms, 3),
                "total_ms": total_ms,
                "vram_mb": vram_mb,
                "anomaly_thresh": eff_thresh,
            },
        }

    def csr_message_pass(
        self,
        node_feats: Any,
        row_ptr: Any,
        col_idx: Any,
        *,
        edge_weights: Any = None,
        num_hops: int = 1,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run CUDA-only CSR degree-normalized sparse message passing (skips TRT)."""
        x, rp, ci, ew = _coerce_graph_inputs(node_feats, row_ptr, col_idx, edge_weights)
        num_nodes, feat_dim = int(x.shape[0]), int(x.shape[1])
        num_edges = int(ci.shape[0])
        if num_nodes > self.max_nodes or num_edges > self.max_edges or feat_dim != self.feat_dim:
            raise ValueError("Graph dimensions exceed bundle limits or feat_dim mismatch")

        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag
        out_aggr = np.empty((num_nodes, feat_dim), dtype=np.float32)
        col_ptr = ci.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if num_edges > 0 else None
        ew_ptr = ew.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if (ew is not None and num_edges > 0) else None

        with self._lock:
            self._ensure_loaded_locked()
            t0 = time.perf_counter()
            rc = self._lib.awzeal_gnn_csr_message_pass(
                self._ctx,
                x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                rp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                col_ptr,
                ew_ptr,
                num_nodes,
                num_edges,
                int(num_hops),
                ctypes.byref(pflag),
                out_aggr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            exec_ms = (time.perf_counter() - t0) * 1000.0
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_GNN_ERR_PREEMPTED:
                self._total_preempted += 1
                raise GnnPreemptedError("CSR message passing preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_gnn_csr_message_pass failed (rc={rc})")
            self._total_mp_calls += 1
            self._last_latency_ms = round(exec_ms, 3)

        return {
            "aggr_feats": out_aggr,
            "awzeal": {
                "backend": "awzeal_gnn_cuda_csr",
                "lane": "GNN_LANE_P2",
                "domain": self.domain_name,
                "num_nodes": num_nodes,
                "num_edges": num_edges,
                "num_hops": int(num_hops),
                "latency_ms": round(exec_ms, 3),
                "vram_mb": vram_mb,
            },
        }

    def status(self) -> dict[str, Any]:
        return {
            "plan_path": self.plan_path,
            "lib_path": self.lib_path,
            "device_id": self.device_id,
            "lane": "GNN_LANE_P2",
            "domain": self.domain_name,
            "loaded": self.is_loaded(),
            "on_demand": self.on_demand,
            "vram_bytes": self.vram_bytes(),
            "vram_mb": round(self.vram_bytes() / 1048576.0, 2),
            "max_nodes": self.max_nodes,
            "max_edges": self.max_edges,
            "feat_dim": self.feat_dim,
            "embed_dim": self.embed_dim,
            "num_hops": self.num_hops,
            "anomaly_thresh": self.anomaly_thresh,
            "has_edge_head": self.has_edge_head,
            "total_infers": self._total_infers,
            "total_mp_calls": self._total_mp_calls,
            "total_preempted": self._total_preempted,
            "last_latency_ms": self._last_latency_ms,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="AwzealGnnEngine CLI smoke benchmark")
    ap.add_argument("--plan", default=DEFAULT_GNN_PLAN, help="Path to AWGN v1 .plan bundle")
    ap.add_argument("--lib", default=DEFAULT_GNN_LIB, help="Path to libawzeal_gnn.so")
    ap.add_argument("--on-demand", action="store_true", default=False, help="Enable on-demand 0 MiB idle VRAM")
    ap.add_argument("--nodes", type=int, default=256, help="Number of synthetic graph nodes")
    ap.add_argument("--iters", type=int, default=15, help="Benchmark iterations")
    args = ap.parse_args()

    eng = AwzealGnnEngine(args.plan, lib_path=args.lib, on_demand=args.on_demand)
    try:
        rng = np.random.default_rng(42)
        n = min(args.nodes, eng.max_nodes)
        x = rng.normal(loc=0.0, scale=0.35, size=(n, eng.feat_dim)).astype(np.float32)
        edges = [(i, (i + 1) % n) for i in range(n)] + [(i, (i + 3) % n) for i in range(n)]
        hub = 7
        for target in range(0, min(n, 48)):
            if target != hub:
                edges.append((hub, target))
        x[hub] += 6.0
        rp, ci, _ = edge_list_to_csr(n, edges, undirected=True)

        eng.infer(x, rp, ci, top_k=5)  # warmup
        lats = []
        for _ in range(max(1, args.iters)):
            res = eng.infer(x, rp, ci, top_k=5)
            lats.append(res["awzeal"]["latency_ms"])
        summary = {
            "status": eng.status(),
            "median_latency_ms": round(float(np.median(lats)), 3),
            "min_latency_ms": round(float(np.min(lats)), 3),
            "top_k_nodes": res["top_k_nodes"],
            "has_anomaly": res["has_anomaly"],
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
