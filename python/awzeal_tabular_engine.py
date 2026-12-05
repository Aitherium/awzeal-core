#!/usr/bin/env python3
"""awzeal_tabular_engine — Plane 1 Native CUDA + TensorRT 10.13 Tabular
Foundation In-Context Learning Engine (`TABULAR_LANE_P2`).

Wraps `/opt/awzeal/out-bonsai/libawzeal_tabular.so` (single mmap'd `"AWTB"` v1
`.plan` bundle: optional tabular feature `encoder` + in-context cross-attention
`transformer` head + in-VRAM CUDA column-wise NaN-safe z-score normalization,
calibrated softmax classification, and monotonic quantile regression
`[p10, p50, p90]`).

Target domains (zero-training in-context over raw CSV / SQL / Parquet tables):
  - Finance: financial factor / risk / credit / market regime tables
  - CRM: lead scoring, churn probability, deal-size quantile forecasting
  - tax filing: deduction classification, audit risk, liability estimation
  - Auto Ontology: entity/relation type inference over structured ontology tables

Features:
  - Zero PyTorch, zero onnxruntime at inference time.
  - `TABULAR_LANE_P2` priority lane with atomic P0 preemption (`preempt()`).
  - `--on-demand` instant VRAM release (`unload()` -> 0 MiB VRAM when idle).
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import io
import json
import math
import os
import sqlite3
import struct
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

DEFAULT_TABULAR_LIB = "/opt/awzeal/out-bonsai/libawzeal_tabular.so"
DEFAULT_TABULAR_PLAN = "/opt/awzeal/out-bonsai/tabular-selftest-sm120.plan"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"

AWTB_MAGIC = 0x42545741  # "AWTB" little-endian
AWTB_VERSION = 1
AWTB_HEADER_SIZE = 128
AWTB_HEADER_FMT = "<IIQQQQIIIIIIIIfffff36s"
assert struct.calcsize(AWTB_HEADER_FMT) == AWTB_HEADER_SIZE

AWTB_DOMAIN_GENERIC = 0
AWTB_DOMAIN_FINANCE = 1
AWTB_DOMAIN_CRM = 2
AWTB_DOMAIN_TAX = 3
AWTB_DOMAIN_AUTO_ONTOLOGY = 4

AWTB_TASK_CLASSIFICATION = 0
AWTB_TASK_REGRESSION = 1
AWTB_TASK_DUAL = 2

DOMAIN_NAMES: dict[int, str] = {
    AWTB_DOMAIN_GENERIC: "generic",
    AWTB_DOMAIN_FINANCE: "finance",
    AWTB_DOMAIN_CRM: "crm",
    AWTB_DOMAIN_TAX: "tax",
    AWTB_DOMAIN_AUTO_ONTOLOGY: "auto_ontology",
}

TABULAR_LANE_P2 = 2
AWZEAL_TABULAR_ERR_PREEMPTED = -100

_MISSING_TOKENS = {"", "na", "n/a", "nan", "none", "null", "nil", "-"}


class TabularPreemptedError(RuntimeError):
    """Raised when P0 interactive voice/LLM preempts an in-flight P2 tabular job."""


class TabularInsufficientVRAMError(RuntimeError):
    """Raised when free GPU VRAM is below the safety floor."""


def _preload_trt_libs() -> None:
    """Ensure libnvinfer.so.10 is loaded with RTLD_GLOBAL before loading libawzeal_tabular.so."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    lib_p = trt_dir / "libnvinfer.so.10"
    if lib_p.is_file():
        try:
            ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _bind_tabular_lib(lib_path: str | Path) -> ctypes.CDLL:
    _preload_trt_libs()
    lib = ctypes.CDLL(str(lib_path))

    lib.awzeal_tabular_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_tabular_load.restype = ctypes.c_void_p

    lib.awzeal_tabular_reload.argtypes = [ctypes.c_void_p]
    lib.awzeal_tabular_reload.restype = ctypes.c_int

    lib.awzeal_tabular_is_loaded.argtypes = [ctypes.c_void_p]
    lib.awzeal_tabular_is_loaded.restype = ctypes.c_int

    lib.awzeal_tabular_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.awzeal_tabular_vram_bytes.restype = ctypes.c_size_t

    lib.awzeal_tabular_get_dims.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_tabular_get_dims.restype = ctypes.c_int

    lib.awzeal_tabular_classify.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.awzeal_tabular_classify.restype = ctypes.c_int

    lib.awzeal_tabular_regress.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.awzeal_tabular_regress.restype = ctypes.c_int

    lib.awzeal_tabular_unload.argtypes = [ctypes.c_void_p]
    lib.awzeal_tabular_unload.restype = None

    lib.awzeal_tabular_close.argtypes = [ctypes.c_void_p]
    lib.awzeal_tabular_close.restype = None

    if hasattr(lib, "awzeal_tabular_build_selftest_plan"):
        lib.awzeal_tabular_build_selftest_plan.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.awzeal_tabular_build_selftest_plan.restype = ctypes.c_int

    return lib


def _coerce_matrix_2d(mat: Any, name: str) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D [N, F], got shape {tuple(arr.shape)}")
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"{name} cannot be empty, got shape {tuple(arr.shape)}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _try_parse_float(val: Any) -> float | None:
    if val is None:
        return math.nan
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float, np.number)):
        f = float(val)
        return f
    s = str(val).strip()
    if s.lower() in _MISSING_TOKENS:
        return math.nan
    try:
        return float(s)
    except ValueError:
        return None


def encode_table_records(
    ctx_rows: Sequence[dict[str, Any]],
    qry_rows: Sequence[dict[str, Any]],
    target_col: str,
    *,
    feature_cols: Sequence[str] | None = None,
    task: str = "classification",
) -> dict[str, Any]:
    """Encode raw table rows (from CSV / SQL / Parquet / dicts) into float32
    context & query matrices with NaN preservation and deterministic categorical
    encoding. Zero external ML library dependencies.
    """
    if not ctx_rows:
        raise ValueError("ctx_rows cannot be empty")
    if not qry_rows:
        raise ValueError("qry_rows cannot be empty")

    if feature_cols is None:
        cols = [k for k in ctx_rows[0].keys() if k != target_col]
    else:
        cols = list(feature_cols)
    if not cols:
        raise ValueError("No feature columns found")

    n_ctx = len(ctx_rows)
    n_qry = len(qry_rows)
    n_feat = len(cols)

    x_ctx = np.full((n_ctx, n_feat), np.nan, dtype=np.float32)
    x_qry = np.full((n_qry, n_feat), np.nan, dtype=np.float32)
    cat_maps: dict[str, dict[str, float]] = {}

    for j, col in enumerate(cols):
        # Determine whether column is numeric or categorical using context values
        is_cat = False
        parsed_ctx: list[float | None] = []
        for row in ctx_rows:
            p = _try_parse_float(row.get(col))
            if p is None:
                is_cat = True
            parsed_ctx.append(p)

        if not is_cat:
            for i, p in enumerate(parsed_ctx):
                x_ctx[i, j] = np.float32(p if p is not None else np.nan)
            for i, row in enumerate(qry_rows):
                p = _try_parse_float(row.get(col))
                x_qry[i, j] = np.float32(p if p is not None else np.nan)
        else:
            cmap: dict[str, float] = {}
            for i, row in enumerate(ctx_rows):
                v = row.get(col)
                if v is None:
                    x_ctx[i, j] = np.nan
                    continue
                s = str(v).strip()
                if s.lower() in _MISSING_TOKENS:
                    x_ctx[i, j] = np.nan
                    continue
                if s not in cmap:
                    cmap[s] = float(len(cmap))
                x_ctx[i, j] = np.float32(cmap[s])
            for i, row in enumerate(qry_rows):
                v = row.get(col)
                if v is None:
                    x_qry[i, j] = np.nan
                    continue
                s = str(v).strip()
                if s.lower() in _MISSING_TOKENS:
                    x_qry[i, j] = np.nan
                    continue
                x_qry[i, j] = np.float32(cmap.get(s, np.nan))
            cat_maps[col] = cmap

    class_labels: list[Any] = []
    if task == "classification":
        raw_y = [r.get(target_col) for r in ctx_rows]
        uniq: list[Any] = []
        seen: dict[str, int] = {}
        y_ids = np.zeros((n_ctx,), dtype=np.int32)
        for i, val in enumerate(raw_y):
            key = str(val)
            if key not in seen:
                seen[key] = len(uniq)
                uniq.append(val)
            y_ids[i] = seen[key]
        class_labels = uniq
        y_ctx: np.ndarray = y_ids
    else:
        y_vals = np.full((n_ctx,), np.nan, dtype=np.float32)
        for i, r in enumerate(ctx_rows):
            p = _try_parse_float(r.get(target_col))
            y_vals[i] = np.float32(p if p is not None else np.nan)
        y_ctx = y_vals

    return {
        "x_ctx": np.ascontiguousarray(x_ctx, dtype=np.float32),
        "y_ctx": y_ctx,
        "x_qry": np.ascontiguousarray(x_qry, dtype=np.float32),
        "feature_cols": cols,
        "cat_maps": cat_maps,
        "class_labels": class_labels,
    }


def _read_csv_rows(src: str | Path) -> list[dict[str, Any]]:
    if isinstance(src, Path) or (isinstance(src, str) and "\n" not in src and Path(src).is_file()):
        with open(src, "r", encoding="utf-8", newline="") as fp:
            return list(csv.DictReader(fp))
    return list(csv.DictReader(io.StringIO(str(src))))


def _read_parquet_rows(path: str | Path) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq  # type: ignore

        return pq.read_table(str(path)).to_pylist()
    except ImportError:
        try:
            import pandas as pd  # type: ignore

            return pd.read_parquet(str(path)).to_dict(orient="records")
        except ImportError as exc:
            raise RuntimeError("Parquet ingestion requires pyarrow or pandas") from exc


class AwzealTabularEngine:
    """Plane 1 Native CUDA + TensorRT 10.13 Tabular Foundation Engine (`TABULAR_LANE_P2`)."""

    def __init__(
        self,
        plan_path: str | Path,
        lib_path: str | Path = DEFAULT_TABULAR_LIB,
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
            raise FileNotFoundError(f"AWTB .plan not found: {self.plan_path}")
        if not Path(self.lib_path).is_file():
            raise FileNotFoundError(f"libawzeal_tabular.so not found: {self.lib_path}")

        self._lib = _bind_tabular_lib(self.lib_path)
        self._ctx: int | None = None
        self._lock = threading.Lock()
        self._preempt_flag = ctypes.c_int(0)

        self.max_context_rows = 512
        self.max_query_rows = 256
        self.max_features = 64
        self.max_classes = 10
        self.num_quantiles = 3
        self.domain_flags = AWTB_DOMAIN_GENERIC
        self.temperature = 1.0
        self.has_encoder = False
        self._peek_awtb_header()

        self._last_used = 0.0
        self._total_classifications = 0
        self._total_regressions = 0
        self._total_preempted = 0
        self._last_latency_ms = 0.0
        self._closed = False

        if not self.on_demand:
            with self._lock:
                self._ensure_loaded_locked()

    def _peek_awtb_header(self) -> None:
        """Read 128-byte AWTB header without touching GPU VRAM."""
        try:
            with open(self.plan_path, "rb") as fp:
                raw = fp.read(AWTB_HEADER_SIZE)
            if len(raw) < AWTB_HEADER_SIZE:
                return
            (
                magic,
                _ver,
                _enc_off,
                enc_sz,
                _tr_off,
                _tr_sz,
                mctx,
                mqry,
                mfeat,
                mcls,
                nq,
                df,
                _tf,
                _flags,
                _q0,
                _q1,
                _q2,
                temp,
                _eps,
                _res,
            ) = struct.unpack(AWTB_HEADER_FMT, raw)
            if magic == AWTB_MAGIC:
                if mctx > 0:
                    self.max_context_rows = int(mctx)
                if mqry > 0:
                    self.max_query_rows = int(mqry)
                if mfeat > 0:
                    self.max_features = int(mfeat)
                if mcls > 0:
                    self.max_classes = int(mcls)
                if nq > 0:
                    self.num_quantiles = int(nq)
                self.domain_flags = int(df)
                if temp > 0.0:
                    self.temperature = float(temp)
                self.has_encoder = bool(enc_sz > 0)
        except Exception:
            pass

    def _query_dims_locked(self) -> None:
        if not self._ctx:
            return
        mctx = ctypes.c_int(0)
        mqry = ctypes.c_int(0)
        mfeat = ctypes.c_int(0)
        mcls = ctypes.c_int(0)
        nq = ctypes.c_int(0)
        df = ctypes.c_int(0)
        temp = ctypes.c_float(0.0)
        rc = self._lib.awzeal_tabular_get_dims(
            self._ctx,
            ctypes.byref(mctx),
            ctypes.byref(mqry),
            ctypes.byref(mfeat),
            ctypes.byref(mcls),
            ctypes.byref(nq),
            ctypes.byref(df),
            ctypes.byref(temp),
        )
        if rc == 0:
            self.max_context_rows = int(mctx.value)
            self.max_query_rows = int(mqry.value)
            self.max_features = int(mfeat.value)
            self.max_classes = int(mcls.value)
            self.num_quantiles = int(nq.value)
            self.domain_flags = int(df.value)
            if temp.value > 0.0:
                self.temperature = float(temp.value)

    def _ensure_loaded_locked(self) -> None:
        if self._closed:
            raise RuntimeError("AwzealTabularEngine is closed")
        if self._ctx is None:
            ctx = self._lib.awzeal_tabular_load(self.plan_path.encode("utf-8"), self.device_id)
            if not ctx:
                raise RuntimeError(f"awzeal_tabular_load failed for {self.plan_path}")
            self._ctx = int(ctx)
            self._query_dims_locked()
        elif not self._lib.awzeal_tabular_is_loaded(self._ctx):
            rc = self._lib.awzeal_tabular_reload(self._ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_tabular_reload failed (rc={rc})")
            self._query_dims_locked()

    @property
    def domain_name(self) -> str:
        return DOMAIN_NAMES.get(self.domain_flags, f"domain_{self.domain_flags}")

    def preempt(self) -> None:
        """Signal atomic P0 preemption to abort an in-flight P2 tabular job."""
        self._preempt_flag.value = 1

    def clear_preempt(self) -> None:
        self._preempt_flag.value = 0

    def is_loaded(self) -> bool:
        return bool(self._ctx and self._lib.awzeal_tabular_is_loaded(self._ctx))

    def vram_bytes(self) -> int:
        if not self._ctx:
            return 0
        return int(self._lib.awzeal_tabular_vram_bytes(self._ctx))

    def unload(self) -> None:
        """Release all GPU VRAM immediately (0 MiB idle) while keeping mmap ready."""
        with self._lock:
            if self._ctx:
                self._lib.awzeal_tabular_unload(self._ctx)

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
                self._lib.awzeal_tabular_close(self._ctx)
                self._ctx = None

    def classify(
        self,
        x_ctx: Any,
        y_ctx: Any,
        x_qry: Any,
        *,
        num_classes: int | None = None,
        temperature: float = 0.0,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run zero-training in-context classification in VRAM."""
        xc = _coerce_matrix_2d(x_ctx, "x_ctx")
        xq = _coerce_matrix_2d(x_qry, "x_qry")
        yc = np.ascontiguousarray(np.asarray(y_ctx, dtype=np.int32).reshape(-1), dtype=np.int32)

        n_ctx, n_feat = int(xc.shape[0]), int(xc.shape[1])
        n_qry, q_feat = int(xq.shape[0]), int(xq.shape[1])
        if q_feat != n_feat:
            raise ValueError(f"Feature mismatch: x_ctx has {n_feat}, x_qry has {q_feat}")
        if yc.shape[0] != n_ctx:
            raise ValueError(f"Row mismatch: x_ctx has {n_ctx}, y_ctx has {yc.shape[0]}")
        if n_ctx > self.max_context_rows:
            raise ValueError(f"n_ctx={n_ctx} exceeds max_context_rows={self.max_context_rows}")
        if n_qry > self.max_query_rows:
            raise ValueError(f"n_qry={n_qry} exceeds max_query_rows={self.max_query_rows}")
        if n_feat > self.max_features:
            raise ValueError(f"n_features={n_feat} exceeds max_features={self.max_features}")

        if num_classes is None:
            inferred = int(np.max(yc)) + 1 if yc.size > 0 else 2
            n_cls = max(2, inferred)
        else:
            n_cls = int(num_classes)
        if n_cls < 2 or n_cls > self.max_classes:
            raise ValueError(f"num_classes={n_cls} out of range [2, {self.max_classes}]")

        eff_temp = float(temperature) if temperature > 0.0 else self.temperature
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        out_probs = np.empty((n_qry, n_cls), dtype=np.float32)
        out_preds = np.empty((n_qry,), dtype=np.int32)
        out_conf = np.empty((n_qry,), dtype=np.float32)
        out_cmean = np.empty((n_feat,), dtype=np.float32)
        out_cstd = np.empty((n_feat,), dtype=np.float32)
        out_cnan = np.empty((n_feat,), dtype=np.int32)

        t0 = time.perf_counter()
        with self._lock:
            self._ensure_loaded_locked()
            t_exec0 = time.perf_counter()
            rc = self._lib.awzeal_tabular_classify(
                self._ctx,
                xc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                yc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                n_ctx,
                xq.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_qry,
                n_feat,
                n_cls,
                ctypes.c_float(eff_temp),
                ctypes.byref(pflag),
                out_probs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_preds.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_conf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_cmean.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_cstd.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_cnan.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            exec_ms = (time.perf_counter() - t_exec0) * 1000.0
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_TABULAR_ERR_PREEMPTED:
                self._total_preempted += 1
                raise TabularPreemptedError("Tabular classification preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_tabular_classify failed (rc={rc})")

            self._total_classifications += 1
            self._last_latency_ms = round(exec_ms, 3)

            if self.on_demand and self.release_after_predict:
                self._lib.awzeal_tabular_unload(self._ctx)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "probs": out_probs,
            "predictions": out_preds,
            "confidence": out_conf,
            "col_mean": out_cmean,
            "col_std": out_cstd,
            "col_nan_count": out_cnan,
            "awzeal": {
                "backend": "awzeal_tabular_trt",
                "lane": "TABULAR_LANE_P2",
                "task": "classification",
                "domain": self.domain_name,
                "n_ctx": n_ctx,
                "n_qry": n_qry,
                "n_features": n_feat,
                "num_classes": n_cls,
                "latency_ms": round(exec_ms, 3),
                "total_ms": total_ms,
                "vram_mb": vram_mb,
                "temperature": eff_temp,
            },
        }

    def regress(
        self,
        x_ctx: Any,
        y_ctx: Any,
        x_qry: Any,
        *,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run zero-training in-context quantile regression [p10, p50, p90] in VRAM."""
        xc = _coerce_matrix_2d(x_ctx, "x_ctx")
        xq = _coerce_matrix_2d(x_qry, "x_qry")
        yc = np.ascontiguousarray(np.asarray(y_ctx, dtype=np.float32).reshape(-1), dtype=np.float32)

        n_ctx, n_feat = int(xc.shape[0]), int(xc.shape[1])
        n_qry, q_feat = int(xq.shape[0]), int(xq.shape[1])
        if q_feat != n_feat:
            raise ValueError(f"Feature mismatch: x_ctx has {n_feat}, x_qry has {q_feat}")
        if yc.shape[0] != n_ctx:
            raise ValueError(f"Row mismatch: x_ctx has {n_ctx}, y_ctx has {yc.shape[0]}")
        if n_ctx > self.max_context_rows:
            raise ValueError(f"n_ctx={n_ctx} exceeds max_context_rows={self.max_context_rows}")
        if n_qry > self.max_query_rows:
            raise ValueError(f"n_qry={n_qry} exceeds max_query_rows={self.max_query_rows}")
        if n_feat > self.max_features:
            raise ValueError(f"n_features={n_feat} exceeds max_features={self.max_features}")

        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        out_pred = np.empty((n_qry,), dtype=np.float32)
        out_q = np.empty((n_qry, self.num_quantiles), dtype=np.float32)
        out_ymean = ctypes.c_float(0.0)
        out_ystd = ctypes.c_float(0.0)
        out_cmean = np.empty((n_feat,), dtype=np.float32)
        out_cstd = np.empty((n_feat,), dtype=np.float32)
        out_cnan = np.empty((n_feat,), dtype=np.int32)

        t0 = time.perf_counter()
        with self._lock:
            self._ensure_loaded_locked()
            t_exec0 = time.perf_counter()
            rc = self._lib.awzeal_tabular_regress(
                self._ctx,
                xc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                yc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_ctx,
                xq.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_qry,
                n_feat,
                ctypes.byref(pflag),
                out_pred.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(out_ymean),
                ctypes.byref(out_ystd),
                out_cmean.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_cstd.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_cnan.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            )
            exec_ms = (time.perf_counter() - t_exec0) * 1000.0
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_TABULAR_ERR_PREEMPTED:
                self._total_preempted += 1
                raise TabularPreemptedError("Tabular regression preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_tabular_regress failed (rc={rc})")

            self._total_regressions += 1
            self._last_latency_ms = round(exec_ms, 3)

            if self.on_demand and self.release_after_predict:
                self._lib.awzeal_tabular_unload(self._ctx)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "predictions": out_pred,
            "quantiles": out_q,
            "p10": out_q[:, 0],
            "p50": out_q[:, 1],
            "p90": out_q[:, 2],
            "y_mean": float(out_ymean.value),
            "y_std": float(out_ystd.value),
            "col_mean": out_cmean,
            "col_std": out_cstd,
            "col_nan_count": out_cnan,
            "awzeal": {
                "backend": "awzeal_tabular_trt",
                "lane": "TABULAR_LANE_P2",
                "task": "regression",
                "domain": self.domain_name,
                "n_ctx": n_ctx,
                "n_qry": n_qry,
                "n_features": n_feat,
                "latency_ms": round(exec_ms, 3),
                "total_ms": total_ms,
                "vram_mb": vram_mb,
            },
        }

    def predict_records(
        self,
        ctx_rows: Sequence[dict[str, Any]],
        qry_rows: Sequence[dict[str, Any]],
        target_col: str,
        *,
        task: str = "classification",
        feature_cols: Sequence[str] | None = None,
        temperature: float = 0.0,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run zero-training in-context inference directly over dict rows."""
        enc = encode_table_records(
            ctx_rows,
            qry_rows,
            target_col,
            feature_cols=feature_cols,
            task=task,
        )
        if task == "classification":
            res = self.classify(
                enc["x_ctx"],
                enc["y_ctx"],
                enc["x_qry"],
                num_classes=max(2, len(enc["class_labels"])),
                temperature=temperature,
                preempt_flag=preempt_flag,
            )
            labels = enc["class_labels"]
            res["class_labels"] = labels
            res["predicted_labels"] = [
                labels[int(idx)] if 0 <= int(idx) < len(labels) else int(idx)
                for idx in res["predictions"]
            ]
        elif task == "regression":
            res = self.regress(
                enc["x_ctx"],
                enc["y_ctx"],
                enc["x_qry"],
                preempt_flag=preempt_flag,
            )
        else:
            raise ValueError(f"Unsupported task: {task!r} (expected 'classification' or 'regression')")
        res["feature_cols"] = enc["feature_cols"]
        return res

    def predict_csv(
        self,
        ctx_csv: str | Path,
        qry_csv: str | Path,
        target_col: str,
        *,
        task: str = "classification",
        feature_cols: Sequence[str] | None = None,
        temperature: float = 0.0,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run in-context inference over raw CSV strings or file paths."""
        return self.predict_records(
            _read_csv_rows(ctx_csv),
            _read_csv_rows(qry_csv),
            target_col,
            task=task,
            feature_cols=feature_cols,
            temperature=temperature,
            preempt_flag=preempt_flag,
        )

    def predict_sql(
        self,
        conn: sqlite3.Connection,
        ctx_query: str,
        qry_query: str,
        target_col: str,
        *,
        task: str = "classification",
        feature_cols: Sequence[str] | None = None,
        temperature: float = 0.0,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run in-context inference directly over SQL query results."""
        cur = conn.cursor()
        cur.execute(ctx_query)
        ctx_cols = [d[0] for d in cur.description]
        ctx_rows = [dict(zip(ctx_cols, r)) for r in cur.fetchall()]

        cur.execute(qry_query)
        qry_cols = [d[0] for d in cur.description]
        qry_rows = [dict(zip(qry_cols, r)) for r in cur.fetchall()]
        return self.predict_records(
            ctx_rows,
            qry_rows,
            target_col,
            task=task,
            feature_cols=feature_cols,
            temperature=temperature,
            preempt_flag=preempt_flag,
        )

    def predict_parquet(
        self,
        ctx_path: str | Path,
        qry_path: str | Path,
        target_col: str,
        *,
        task: str = "classification",
        feature_cols: Sequence[str] | None = None,
        temperature: float = 0.0,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run in-context inference over Parquet files."""
        return self.predict_records(
            _read_parquet_rows(ctx_path),
            _read_parquet_rows(qry_path),
            target_col,
            task=task,
            feature_cols=feature_cols,
            temperature=temperature,
            preempt_flag=preempt_flag,
        )

    def status(self) -> dict[str, Any]:
        return {
            "plan_path": self.plan_path,
            "lib_path": self.lib_path,
            "device_id": self.device_id,
            "lane": "TABULAR_LANE_P2",
            "domain": self.domain_name,
            "loaded": self.is_loaded(),
            "on_demand": self.on_demand,
            "vram_bytes": self.vram_bytes(),
            "vram_mb": round(self.vram_bytes() / 1048576.0, 2),
            "max_context_rows": self.max_context_rows,
            "max_query_rows": self.max_query_rows,
            "max_features": self.max_features,
            "max_classes": self.max_classes,
            "num_quantiles": self.num_quantiles,
            "temperature": self.temperature,
            "total_classifications": self._total_classifications,
            "total_regressions": self._total_regressions,
            "total_preempted": self._total_preempted,
            "last_latency_ms": self._last_latency_ms,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="AwzealTabularEngine CLI smoke benchmark")
    ap.add_argument("--plan", default=DEFAULT_TABULAR_PLAN, help="Path to AWTB v1 .plan bundle")
    ap.add_argument("--lib", default=DEFAULT_TABULAR_LIB, help="Path to libawzeal_tabular.so")
    ap.add_argument("--on-demand", action="store_true", default=False, help="Enable on-demand 0 MiB idle VRAM")
    ap.add_argument("--n-ctx", type=int, default=128, help="Context rows")
    ap.add_argument("--n-qry", type=int, default=32, help="Query rows")
    ap.add_argument("--n-features", type=int, default=16, help="Feature columns")
    ap.add_argument("--n-classes", type=int, default=4, help="Number of classes")
    ap.add_argument("--iters", type=int, default=10, help="Benchmark iterations")
    args = ap.parse_args()

    eng = AwzealTabularEngine(args.plan, lib_path=args.lib, on_demand=args.on_demand)
    try:
        rng = np.random.default_rng(42)
        x_ctx = rng.normal(0.0, 1.0, size=(args.n_ctx, args.n_features)).astype(np.float32)
        y_ctx = rng.integers(0, args.n_classes, size=(args.n_ctx,), dtype=np.int32)
        x_qry = rng.normal(0.0, 1.0, size=(args.n_qry, args.n_features)).astype(np.float32)
        x_ctx[0, 0] = np.nan
        x_qry[0, 1] = np.nan

        eng.classify(x_ctx, y_ctx, x_qry, num_classes=args.n_classes)  # warmup
        cls_lats = []
        for _ in range(max(1, args.iters)):
            r = eng.classify(x_ctx, y_ctx, x_qry, num_classes=args.n_classes)
            cls_lats.append(r["awzeal"]["latency_ms"])

        y_reg = (x_ctx[:, 0:4].sum(axis=1) * 10.0 + 100.0).astype(np.float32)
        y_reg[0] = np.nan
        eng.regress(x_ctx, y_reg, x_qry)  # warmup
        reg_lats = []
        for _ in range(max(1, args.iters)):
            rr = eng.regress(x_ctx, y_reg, x_qry)
            reg_lats.append(rr["awzeal"]["latency_ms"])

        summary = {
            "status": eng.status(),
            "classify_median_ms": round(float(np.median(cls_lats)), 3),
            "regress_median_ms": round(float(np.median(reg_lats)), 3),
            "prob_row_sum_max_err": float(np.max(np.abs(r["probs"].sum(axis=1) - 1.0))),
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
