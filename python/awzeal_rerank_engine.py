#!/usr/bin/env python3
"""awzeal_rerank_engine — Plane 1 Native CUDA + TensorRT 10.13 Cross-Encoder
Neural Reranker Engine (`RERANK_LANE_P2`).

Wraps `/opt/awzeal/out-bonsai/libawzeal_rerank.so` (single mmap'd `"AWRR"` v1
`.plan` bundle for BGE/Qwen3-class cross-encoder reranking over `.awslab` /
`AitherRetrieval` top-k hits in `<2 ms`, with in-VRAM CUDA sigmoid calibration
and bitonic top-k descending sort returning ranked `(doc_index, score)` pairs).

Features:
  - Zero PyTorch, zero onnxruntime at inference time.
  - `RERANK_LANE_P2` priority lane with atomic P0 preemption (`preempt()`).
  - `--on-demand` instant VRAM release (`unload()` -> 0 MiB VRAM when idle).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_RERANK_LIB = "/opt/awzeal/out-bonsai/libawzeal_rerank.so"
DEFAULT_RERANK_PLAN = "/opt/awzeal/out-bonsai/rerank-selftest-sm120.plan"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"

AWRR_MAGIC = 0x52525741  # "AWRR" little-endian
AWRR_VERSION = 1
AWRR_HEADER_SIZE = 128
AWRR_HEADER_FMT = "<IIQQQQIIIIIIIIff48s"
assert struct.calcsize(AWRR_HEADER_FMT) == AWRR_HEADER_SIZE

AWRR_ARCH_GENERIC = 0
AWRR_ARCH_BGE_M3 = 1
AWRR_ARCH_QWEN3_RERANK = 2
AWRR_ARCH_MINILM = 3

ARCH_NAMES: dict[int, str] = {
    AWRR_ARCH_GENERIC: "generic",
    AWRR_ARCH_BGE_M3: "bge_m3",
    AWRR_ARCH_QWEN3_RERANK: "qwen3_rerank",
    AWRR_ARCH_MINILM: "minilm",
}

RERANK_LANE_P2 = 2
AWZEAL_RERANK_ERR_PREEMPTED = -100

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class RerankPreemptedError(RuntimeError):
    """Raised when P0 interactive voice/LLM preempts an in-flight P2 rerank job."""


class RerankInsufficientVRAMError(RuntimeError):
    """Raised when free GPU VRAM is below the safety floor."""


def _preload_trt_libs() -> None:
    """Ensure libnvinfer.so.10 is loaded with RTLD_GLOBAL before loading libawzeal_rerank.so."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    lib_p = trt_dir / "libnvinfer.so.10"
    if lib_p.is_file():
        try:
            ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _bind_rerank_lib(lib_path: str | Path) -> ctypes.CDLL:
    _preload_trt_libs()
    lib = ctypes.CDLL(str(lib_path))

    lib.awzeal_rerank_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_rerank_load.restype = ctypes.c_void_p

    lib.awzeal_rerank_reload.argtypes = [ctypes.c_void_p]
    lib.awzeal_rerank_reload.restype = ctypes.c_int

    lib.awzeal_rerank_is_loaded.argtypes = [ctypes.c_void_p]
    lib.awzeal_rerank_is_loaded.restype = ctypes.c_int

    lib.awzeal_rerank_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.awzeal_rerank_vram_bytes.restype = ctypes.c_size_t

    lib.awzeal_rerank_get_dims.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_rerank_get_dims.restype = ctypes.c_int

    lib.awzeal_rerank_score_topk.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_rerank_score_topk.restype = ctypes.c_int

    lib.awzeal_rerank_unload.argtypes = [ctypes.c_void_p]
    lib.awzeal_rerank_unload.restype = None

    lib.awzeal_rerank_close.argtypes = [ctypes.c_void_p]
    lib.awzeal_rerank_close.restype = None

    if hasattr(lib, "awzeal_rerank_build_selftest_plan"):
        lib.awzeal_rerank_build_selftest_plan.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.awzeal_rerank_build_selftest_plan.restype = ctypes.c_int

    return lib


def _fnv1a_token_id(tok: str, vocab_size: int) -> int:
    """Deterministic zero-dep FNV-1a token ID in [8, vocab_size - 1]."""
    h = 2166136261
    for b in tok.encode("utf-8"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    usable = max(1, vocab_size - 8)
    return 8 + (h % usable)


def encode_query_doc_pairs(
    query: str,
    documents: list[str],
    *,
    max_seq_len: int = 128,
    vocab_size: int = 4096,
    pad_token_id: int = 0,
    cls_token_id: int = 1,
    sep_token_id: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack `(query, doc)` pairs into `[N, L]` INT32 `(input_ids, attention_mask, token_type_ids)`."""
    if not documents:
        raise ValueError("documents must be non-empty")
    n = len(documents)
    L = int(max_seq_len)

    ids = np.full((n, L), pad_token_id, dtype=np.int32)
    mask = np.zeros((n, L), dtype=np.int32)
    ttype = np.zeros((n, L), dtype=np.int32)

    q_toks = [_fnv1a_token_id(w, vocab_size) for w in _TOKEN_RE.findall(query.lower())]
    q_cap = max(1, min(len(q_toks), (L // 2) - 2))
    q_toks = q_toks[:q_cap]

    for i, doc in enumerate(documents):
        d_toks = [_fnv1a_token_id(w, vocab_size) for w in _TOKEN_RE.findall(doc.lower())]
        pos = 0
        if pos < L:
            ids[i, pos] = cls_token_id
            mask[i, pos] = 1
            ttype[i, pos] = 0
            pos += 1
        for tid in q_toks:
            if pos >= L - 2:
                break
            ids[i, pos] = tid
            mask[i, pos] = 1
            ttype[i, pos] = 0
            pos += 1
        if pos < L:
            ids[i, pos] = sep_token_id
            mask[i, pos] = 1
            ttype[i, pos] = 0
            pos += 1
        for tid in d_toks:
            if pos >= L - 1:
                break
            ids[i, pos] = tid
            mask[i, pos] = 1
            ttype[i, pos] = 1
            pos += 1
        if pos < L:
            ids[i, pos] = sep_token_id
            mask[i, pos] = 1
            ttype[i, pos] = 1
            pos += 1

    return ids, mask, ttype


def _coerce_int32_2d(arr_in: Any, name: str) -> np.ndarray:
    arr = np.asarray(arr_in, dtype=np.int32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Expected non-empty 2D [N, L] int32 array for {name}, got {tuple(arr.shape)}")
    return np.ascontiguousarray(arr, dtype=np.int32)


class AwzealRerankEngine:
    """Plane 1 Native CUDA + TensorRT 10.13 Cross-Encoder Reranker (`RERANK_LANE_P2`)."""

    def __init__(
        self,
        plan_path: str | Path,
        lib_path: str | Path = DEFAULT_RERANK_LIB,
        *,
        device_id: int = 0,
        on_demand: bool = True,
        idle_unload_s: float = 60.0,
        release_after_rerank: bool = False,
    ) -> None:
        self.plan_path = str(plan_path)
        self.lib_path = str(lib_path)
        self.device_id = int(device_id)
        self.on_demand = bool(on_demand)
        self.idle_unload_s = max(0.0, float(idle_unload_s))
        self.release_after_rerank = bool(release_after_rerank)

        if not Path(self.plan_path).is_file():
            raise FileNotFoundError(f"AWRR .plan not found: {self.plan_path}")
        if not Path(self.lib_path).is_file():
            raise FileNotFoundError(f"libawzeal_rerank.so not found: {self.lib_path}")

        self._lib = _bind_rerank_lib(self.lib_path)
        self._ctx: int | None = None
        self._lock = threading.Lock()
        self._preempt_flag = ctypes.c_int(0)

        self.max_batch = 64
        self.max_seq_len = 128
        self.vocab_size = 4096
        self.arch_flags = AWRR_ARCH_GENERIC
        self.pad_token_id = 0
        self.cls_token_id = 1
        self.sep_token_id = 2
        self.temperature = 1.0
        self.score_bias = 0.0
        self._peek_awrr_header()

        self._last_used = 0.0
        self._total_reranks = 0
        self._total_docs_scored = 0
        self._total_preempted = 0
        self._last_latency_ms = 0.0
        self._closed = False

        if not self.on_demand:
            with self._lock:
                self._ensure_loaded_locked()

    def _peek_awrr_header(self) -> None:
        """Read 128-byte AWRR header without touching GPU VRAM."""
        try:
            with open(self.plan_path, "rb") as fp:
                raw = fp.read(AWRR_HEADER_SIZE)
            if len(raw) < AWRR_HEADER_SIZE:
                return
            (
                magic,
                _ver,
                _sc_off,
                _sc_sz,
                _aux_off,
                _aux_sz,
                mb,
                msl,
                vs,
                af,
                _flags,
                pad_id,
                cls_id,
                sep_id,
                temp,
                bias,
                _res,
            ) = struct.unpack(AWRR_HEADER_FMT, raw)
            if magic == AWRR_MAGIC:
                if mb > 0:
                    self.max_batch = int(mb)
                if msl > 0:
                    self.max_seq_len = int(msl)
                if vs > 0:
                    self.vocab_size = int(vs)
                self.arch_flags = int(af)
                self.pad_token_id = int(pad_id)
                self.cls_token_id = int(cls_id)
                self.sep_token_id = int(sep_id)
                if temp > 0.0:
                    self.temperature = float(temp)
                self.score_bias = float(bias)
        except Exception:
            pass

    def _query_dims_locked(self) -> None:
        if not self._ctx:
            return
        mb = ctypes.c_int(0)
        msl = ctypes.c_int(0)
        vs = ctypes.c_int(0)
        af = ctypes.c_int(0)
        temp = ctypes.c_float(1.0)
        bias = ctypes.c_float(0.0)
        rc = self._lib.awzeal_rerank_get_dims(
            self._ctx,
            ctypes.byref(mb),
            ctypes.byref(msl),
            ctypes.byref(vs),
            ctypes.byref(af),
            ctypes.byref(temp),
            ctypes.byref(bias),
        )
        if rc == 0:
            self.max_batch = int(mb.value)
            self.max_seq_len = int(msl.value)
            self.vocab_size = int(vs.value)
            self.arch_flags = int(af.value)
            if temp.value > 0.0:
                self.temperature = float(temp.value)
            self.score_bias = float(bias.value)

    def _ensure_loaded_locked(self) -> None:
        if self._closed:
            raise RuntimeError("AwzealRerankEngine is closed")
        if self._ctx is None:
            ctx = self._lib.awzeal_rerank_load(self.plan_path.encode("utf-8"), self.device_id)
            if not ctx:
                raise RuntimeError(f"awzeal_rerank_load failed for {self.plan_path}")
            self._ctx = int(ctx)
            self._query_dims_locked()
        elif not self._lib.awzeal_rerank_is_loaded(self._ctx):
            rc = self._lib.awzeal_rerank_reload(self._ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_rerank_reload failed (rc={rc})")
            self._query_dims_locked()

    @property
    def arch_name(self) -> str:
        return ARCH_NAMES.get(self.arch_flags, f"arch_{self.arch_flags}")

    def preempt(self) -> None:
        """Signal atomic P0 preemption to abort an in-flight P2 rerank job."""
        self._preempt_flag.value = 1

    def clear_preempt(self) -> None:
        self._preempt_flag.value = 0

    def is_loaded(self) -> bool:
        return bool(self._ctx and self._lib.awzeal_rerank_is_loaded(self._ctx))

    def vram_bytes(self) -> int:
        if not self._ctx:
            return 0
        return int(self._lib.awzeal_rerank_vram_bytes(self._ctx))

    def unload(self) -> None:
        """Release all GPU VRAM immediately (0 MiB idle) while keeping mmap ready."""
        with self._lock:
            if self._ctx:
                self._lib.awzeal_rerank_unload(self._ctx)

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
                self._lib.awzeal_rerank_close(self._ctx)
                self._ctx = None

    def score_tokens(
        self,
        input_ids: Any,
        *,
        attention_mask: Any = None,
        token_type_ids: Any = None,
        top_k: int | None = None,
        temperature: float = 0.0,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run native TRT cross-encoder scorer + CUDA sigmoid + GPU top-k descending sort."""
        ids = _coerce_int32_2d(input_ids, "input_ids")
        num_docs, seq_len = int(ids.shape[0]), int(ids.shape[1])
        if seq_len > self.max_seq_len:
            ids = np.ascontiguousarray(ids[:, : self.max_seq_len], dtype=np.int32)
            seq_len = self.max_seq_len

        mask_ptr = ctypes.POINTER(ctypes.c_int32)()
        mask_arr: np.ndarray | None = None
        if attention_mask is not None:
            mask_arr = _coerce_int32_2d(attention_mask, "attention_mask")
            if mask_arr.shape[0] != num_docs:
                raise ValueError(f"attention_mask batch {mask_arr.shape[0]} != input_ids batch {num_docs}")
            if mask_arr.shape[1] > seq_len:
                mask_arr = np.ascontiguousarray(mask_arr[:, :seq_len], dtype=np.int32)
            mask_ptr = mask_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

        ttype_ptr = ctypes.POINTER(ctypes.c_int32)()
        ttype_arr: np.ndarray | None = None
        if token_type_ids is not None:
            ttype_arr = _coerce_int32_2d(token_type_ids, "token_type_ids")
            if ttype_arr.shape[0] != num_docs:
                raise ValueError(f"token_type_ids batch {ttype_arr.shape[0]} != input_ids batch {num_docs}")
            if ttype_arr.shape[1] > seq_len:
                ttype_arr = np.ascontiguousarray(ttype_arr[:, :seq_len], dtype=np.int32)
            ttype_ptr = ttype_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))

        k = num_docs if (top_k is None or top_k <= 0 or top_k > num_docs) else int(top_k)
        eff_temp = float(temperature) if temperature > 0.0 else self.temperature
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        out_idx = np.empty((k,), dtype=np.int32)
        out_top = np.empty((k,), dtype=np.float32)
        out_all = np.empty((num_docs,), dtype=np.float32)

        t0 = time.perf_counter()
        with self._lock:
            self._ensure_loaded_locked()
            t_exec0 = time.perf_counter()
            rc = self._lib.awzeal_rerank_score_topk(
                self._ctx,
                ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                mask_ptr,
                ttype_ptr,
                num_docs,
                seq_len,
                k,
                ctypes.c_float(eff_temp),
                ctypes.byref(pflag),
                out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_top.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_all.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            exec_ms = (time.perf_counter() - t_exec0) * 1000.0
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_RERANK_ERR_PREEMPTED:
                self._total_preempted += 1
                raise RerankPreemptedError("Cross-encoder rerank preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_rerank_score_topk failed (rc={rc})")

            self._total_reranks += 1
            self._total_docs_scored += num_docs
            self._last_latency_ms = round(exec_ms, 3)

            if self.on_demand and self.release_after_rerank:
                self._lib.awzeal_rerank_unload(self._ctx)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        ranked = [(int(out_idx[i]), float(out_top[i])) for i in range(k)]
        results = [{"index": idx, "score": sc} for idx, sc in ranked]

        return {
            "ranked": ranked,
            "results": results,
            "doc_indices": out_idx,
            "top_scores": out_top,
            "all_scores": out_all,
            "awzeal": {
                "backend": "awzeal_rerank_trt",
                "lane": "RERANK_LANE_P2",
                "arch": self.arch_name,
                "num_docs": num_docs,
                "top_k": k,
                "seq_len": seq_len,
                "latency_ms": round(exec_ms, 3),
                "total_ms": total_ms,
                "vram_mb": vram_mb,
                "temperature": eff_temp,
            },
        }

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_k: int | None = None,
        temperature: float = 0.0,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Encode `(query, documents)` and run GPU TRT cross-encoder reranking."""
        ids, mask, ttype = encode_query_doc_pairs(
            query,
            documents,
            max_seq_len=self.max_seq_len,
            vocab_size=self.vocab_size,
            pad_token_id=self.pad_token_id,
            cls_token_id=self.cls_token_id,
            sep_token_id=self.sep_token_id,
        )
        res = self.score_tokens(
            ids,
            attention_mask=mask,
            token_type_ids=ttype,
            top_k=top_k,
            temperature=temperature,
            preempt_flag=preempt_flag,
        )
        for item in res["results"]:
            item["text"] = documents[item["index"]]
        return res

    def status(self) -> dict[str, Any]:
        return {
            "plan_path": self.plan_path,
            "lib_path": self.lib_path,
            "device_id": self.device_id,
            "lane": "RERANK_LANE_P2",
            "arch": self.arch_name,
            "loaded": self.is_loaded(),
            "on_demand": self.on_demand,
            "vram_bytes": self.vram_bytes(),
            "vram_mb": round(self.vram_bytes() / 1048576.0, 2),
            "max_batch": self.max_batch,
            "max_seq_len": self.max_seq_len,
            "vocab_size": self.vocab_size,
            "temperature": self.temperature,
            "total_reranks": self._total_reranks,
            "total_docs_scored": self._total_docs_scored,
            "total_preempted": self._total_preempted,
            "last_latency_ms": self._last_latency_ms,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="AwzealRerankEngine CLI smoke benchmark")
    ap.add_argument("--plan", default=DEFAULT_RERANK_PLAN, help="Path to AWRR v1 .plan bundle")
    ap.add_argument("--lib", default=DEFAULT_RERANK_LIB, help="Path to libawzeal_rerank.so")
    ap.add_argument("--on-demand", action="store_true", default=False, help="Enable on-demand 0 MiB idle VRAM")
    ap.add_argument("--batch", type=int, default=32, help="Number of candidate documents")
    ap.add_argument("--top-k", type=int, default=5, help="Top-k ranked results to return")
    ap.add_argument("--iters", type=int, default=20, help="Benchmark iterations")
    args = ap.parse_args()

    eng = AwzealRerankEngine(args.plan, lib_path=args.lib, on_demand=args.on_demand)
    try:
        query = "blackwell sm120 tensorrt cross encoder neural reranker latency"
        docs = [f"candidate document {i} unrelated background text alpha beta gamma" for i in range(args.batch)]
        docs[args.batch // 2] = "blackwell sm120 tensorrt cross encoder neural reranker sub-2ms latency"
        eng.rerank(query, docs, top_k=args.top_k)  # warmup
        lats = []
        for _ in range(max(1, args.iters)):
            res = eng.rerank(query, docs, top_k=args.top_k)
            lats.append(res["awzeal"]["latency_ms"])
        summary = {
            "status": eng.status(),
            "median_latency_ms": round(float(np.median(lats)), 3),
            "min_latency_ms": round(float(np.min(lats)), 3),
            "top_hit": res["ranked"][0],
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
