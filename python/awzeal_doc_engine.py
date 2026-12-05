#!/usr/bin/env python3
"""awzeal_doc_engine — Plane 1 Native CUDA + TensorRT 10.13 Document Layout + Table + Formula OCR-In Engine.

Wraps `/opt/awzeal/out-bonsai/libawzeal_doc.so` (single mmap'd `"AWDC"` v1 `.plan`
bundle: `layout_det` + `text_rec` TRT 10.13 engines + fused CUDA RGB8-to-NCHW
crop/resize/normalize kernel + pure C CTC greedy decoder + pure C JSON serializer).

Features:
  - Zero PyTorch, zero onnxruntime, zero PIL at inference time.
  - `DOC_LANE_P2` priority lane with atomic P0 preemption flag (`preempt()`)
    checked before layout detection and between every region crop recognition.
  - `--on-demand` instant VRAM release (`unload()` -> 0 MiB VRAM when idle).
  - Returns structured JSON regions `[{kind, bbox, confidence, text}]` plus
    Markdown document + GFM table + LaTeX formula output.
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

DEFAULT_DOC_LIB = "/opt/awzeal/out-bonsai/libawzeal_doc.so"
DEFAULT_DOC_PLAN = "/opt/awzeal/out-bonsai/doc-ocr-sm120.plan"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"

AWDC_MAGIC = 0x43445741  # "AWDC" little-endian
AWDC_VERSION = 1
AWDC_HEADER_SIZE = 128
AWDC_HEADER_FMT = "<IIQQQQQQIIIIIIIIffffff16s"

DOC_LANE_P2 = 2
AWZEAL_DOC_ERR_PREEMPTED = -100

KIND_NAMES: dict[int, str] = {
    0: "text",
    1: "title",
    2: "table",
    3: "table_cell",
    4: "formula",
    5: "figure",
}


class AwdcRegionStruct(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("x1", ctypes.c_float),
        ("y1", ctypes.c_float),
        ("x2", ctypes.c_float),
        ("y2", ctypes.c_float),
        ("confidence", ctypes.c_float),
        ("text", ctypes.c_char * 512),
    ]


class DocPreemptedError(RuntimeError):
    """Raised when P0 interactive voice/LLM preempts an in-flight P2 document OCR pass."""


def _preload_trt_libs() -> None:
    """Ensure libnvinfer.so.10 is loaded with RTLD_GLOBAL before loading libawzeal_doc.so."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    lib_p = trt_dir / "libnvinfer.so.10"
    if lib_p.is_file():
        try:
            ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _bind_doc_lib(lib_path: str | Path) -> ctypes.CDLL:
    _preload_trt_libs()
    lib = ctypes.CDLL(str(lib_path))

    lib.awzeal_doc_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_doc_load.restype = ctypes.c_void_p

    lib.awzeal_doc_reload.argtypes = [ctypes.c_void_p]
    lib.awzeal_doc_reload.restype = ctypes.c_int

    lib.awzeal_doc_is_loaded.argtypes = [ctypes.c_void_p]
    lib.awzeal_doc_is_loaded.restype = ctypes.c_int

    lib.awzeal_doc_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.awzeal_doc_vram_bytes.restype = ctypes.c_size_t

    lib.awzeal_doc_get_info.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.awzeal_doc_get_info.restype = ctypes.c_int

    lib.awzeal_doc_infer.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(AwdcRegionStruct),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.awzeal_doc_infer.restype = ctypes.c_int

    lib.awzeal_doc_ctc_greedy_decode.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_doc_ctc_greedy_decode.restype = ctypes.c_int

    lib.awzeal_doc_regions_to_json.argtypes = [
        ctypes.POINTER(AwdcRegionStruct),
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.awzeal_doc_regions_to_json.restype = ctypes.c_int

    lib.awzeal_doc_unload.argtypes = [ctypes.c_void_p]
    lib.awzeal_doc_unload.restype = None

    lib.awzeal_doc_close.argtypes = [ctypes.c_void_p]
    lib.awzeal_doc_close.restype = None

    if hasattr(lib, "awzeal_doc_build_selftest_plan"):
        lib.awzeal_doc_build_selftest_plan.argtypes = [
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
        lib.awzeal_doc_build_selftest_plan.restype = ctypes.c_int

    return lib


def _bbox_inside(inner: list[float], outer: list[float], tol: float = 6.0) -> bool:
    cx = 0.5 * (inner[0] + inner[2])
    cy = 0.5 * (inner[1] + inner[3])
    return (
        (outer[0] - tol) <= cx <= (outer[2] + tol)
        and (outer[1] - tol) <= cy <= (outer[3] + tol)
    )


def _format_table_markdown(cells: list[dict[str, Any]]) -> str:
    """Cluster table_cell regions into rows by y-center and sort columns by x-center."""
    if not cells:
        return ""
    sorted_cells = sorted(
        cells,
        key=lambda c: (0.5 * (c["bbox"][1] + c["bbox"][3]), 0.5 * (c["bbox"][0] + c["bbox"][2])),
    )
    rows: list[list[dict[str, Any]]] = []
    row_ys: list[float] = []
    for cell in sorted_cells:
        b = cell["bbox"]
        cy = 0.5 * (b[1] + b[3])
        ch = max(4.0, b[3] - b[1])
        placed = False
        for ridx, ry in enumerate(row_ys):
            if abs(cy - ry) <= 0.5 * ch:
                rows[ridx].append(cell)
                row_ys[ridx] = sum(0.5 * (x["bbox"][1] + x["bbox"][3]) for x in rows[ridx]) / len(rows[ridx])
                placed = True
                break
        if not placed:
            rows.append([cell])
            row_ys.append(cy)

    for row in rows:
        row.sort(key=lambda c: 0.5 * (c["bbox"][0] + c["bbox"][2]))

    ncols = max(len(r) for r in rows)
    lines: list[str] = []
    for ridx, row in enumerate(rows):
        vals = [str(c.get("text", "")).replace("|", "\\|").strip() for c in row]
        while len(vals) < ncols:
            vals.append("")
        lines.append("| " + " | ".join(vals) + " |")
        if ridx == 0:
            lines.append("| " + " | ".join(["---"] * ncols) + " |")
    return "\n".join(lines)


def regions_to_markdown(regions: list[dict[str, Any]]) -> str:
    """Convert structured layout regions into clean Markdown with GFM tables and LaTeX formulas."""
    if not regions:
        return ""

    table_cells = [r for r in regions if r.get("kind") == "table_cell"]
    consumed_cells: set[int] = set()
    blocks: list[str] = []

    for r in regions:
        kind = str(r.get("kind", "text"))
        text = str(r.get("text", "")).strip()
        bbox = r.get("bbox", [0.0, 0.0, 0.0, 0.0])

        if kind == "table_cell":
            # Rendered as part of enclosing table (or fallback below if orphaned)
            continue
        if kind == "title":
            if text:
                blocks.append(f"# {text}")
        elif kind == "text":
            if text:
                blocks.append(text)
        elif kind == "formula":
            if text:
                blocks.append(f"$$\n{text}\n$$")
        elif kind == "table":
            matched = []
            for idx, cell in enumerate(table_cells):
                if idx not in consumed_cells and _bbox_inside(cell["bbox"], bbox):
                    matched.append(cell)
                    consumed_cells.add(idx)
            if matched:
                md_tbl = _format_table_markdown(matched)
                if md_tbl:
                    blocks.append(md_tbl)
            elif text:
                blocks.append(f"| {text} |\n| --- |")
        elif kind == "figure":
            x1, y1, x2, y2 = [round(float(v), 1) for v in bbox]
            blocks.append(f"![figure](bbox:{x1},{y1},{x2},{y2})")

    # Any orphaned table_cells not inside an explicit table bbox
    orphans = [c for idx, c in enumerate(table_cells) if idx not in consumed_cells]
    if orphans:
        md_tbl = _format_table_markdown(orphans)
        if md_tbl:
            blocks.append(md_tbl)

    return "\n\n".join(blocks)


class AwzealDocEngine:
    """Plane 1 Native CUDA + TensorRT 10.13 Document Layout + Table + Formula OCR Engine (DOC_LANE_P2)."""

    def __init__(
        self,
        plan_path: str | Path,
        lib_path: str | Path = DEFAULT_DOC_LIB,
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
            raise FileNotFoundError(f"DOC AWDC .plan not found: {self.plan_path}")
        if not Path(self.lib_path).is_file():
            raise FileNotFoundError(f"libawzeal_doc.so not found: {self.lib_path}")

        self._lib = _bind_doc_lib(self.lib_path)
        self._ctx: int | None = None
        self._lock = threading.Lock()
        self._preempt_flag = ctypes.c_int(0)

        self.det_w = 256
        self.det_h = 256
        self.rec_w = 128
        self.rec_h = 32
        self.num_classes = 6
        self.max_boxes = 64
        self.rec_seq_len = 32
        self.rec_vocab_size = 96
        self._peek_awdc_header()

        self._last_used = 0.0
        self._total_parsed = 0
        self._total_preempted = 0
        self._last_latency_ms = 0.0
        self._closed = False

        if not self.on_demand:
            self._ensure_loaded_locked()

    def _peek_awdc_header(self) -> None:
        """Read 128-byte AWDC header without loading GPU engines (0 MiB idle VRAM)."""
        try:
            with open(self.plan_path, "rb") as fp:
                raw = fp.read(AWDC_HEADER_SIZE)
            if len(raw) < AWDC_HEADER_SIZE:
                return
            vals = struct.unpack(AWDC_HEADER_FMT, raw)
            magic = vals[0]
            if magic == AWDC_MAGIC:
                self.det_h = int(vals[8])
                self.det_w = int(vals[9])
                self.rec_h = int(vals[10])
                self.rec_w = int(vals[11])
                self.num_classes = int(vals[12])
                self.max_boxes = int(vals[13])
                self.rec_seq_len = int(vals[14])
                self.rec_vocab_size = int(vals[15])
        except Exception:
            pass

    def _query_info_locked(self) -> None:
        if not self._ctx:
            return
        dw, dh, rw, rh, nc, mb, sl, vs = [ctypes.c_int(0) for _ in range(8)]
        rc = self._lib.awzeal_doc_get_info(
            self._ctx,
            ctypes.byref(dw),
            ctypes.byref(dh),
            ctypes.byref(rw),
            ctypes.byref(rh),
            ctypes.byref(nc),
            ctypes.byref(mb),
            ctypes.byref(sl),
            ctypes.byref(vs),
        )
        if rc == 0:
            self.det_w = int(dw.value)
            self.det_h = int(dh.value)
            self.rec_w = int(rw.value)
            self.rec_h = int(rh.value)
            self.num_classes = int(nc.value)
            self.max_boxes = int(mb.value)
            self.rec_seq_len = int(sl.value)
            self.rec_vocab_size = int(vs.value)

    def _ensure_loaded_locked(self) -> None:
        if self._closed:
            raise RuntimeError("AwzealDocEngine is closed")
        if self._ctx is None:
            ctx = self._lib.awzeal_doc_load(self.plan_path.encode("utf-8"), self.device_id)
            if not ctx:
                raise RuntimeError(f"awzeal_doc_load failed for {self.plan_path}")
            self._ctx = int(ctx)
            self._query_info_locked()
        elif not self._lib.awzeal_doc_is_loaded(self._ctx):
            rc = self._lib.awzeal_doc_reload(self._ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_doc_reload failed (rc={rc})")
            self._query_info_locked()

    def preempt(self) -> None:
        """Signal P0 preemption to abort an in-flight P2 document OCR pass."""
        self._preempt_flag.value = 1

    def clear_preempt(self) -> None:
        self._preempt_flag.value = 0

    def is_loaded(self) -> bool:
        return bool(self._ctx and self._lib.awzeal_doc_is_loaded(self._ctx))

    def vram_bytes(self) -> int:
        if not self._ctx:
            return 0
        return int(self._lib.awzeal_doc_vram_bytes(self._ctx))

    def unload(self) -> None:
        """Release all GPU VRAM immediately while keeping mmap handle ready for fast reload."""
        with self._lock:
            if self._ctx:
                self._lib.awzeal_doc_unload(self._ctx)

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
                self._lib.awzeal_doc_close(self._ctx)
                self._ctx = None

    def ctc_greedy_decode(
        self,
        logits: np.ndarray,
        *,
        blank_id: int = 0,
        charset: str | None = None,
    ) -> tuple[str, float]:
        """Run libawzeal_doc.so's pure C CTC greedy decoder on [T, V] float32 logits."""
        arr = np.ascontiguousarray(logits, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D logits [T, V], got {tuple(arr.shape)}")
        seq_len, vocab_size = int(arr.shape[0]), int(arr.shape[1])
        out_buf = ctypes.create_string_buffer(max(64, seq_len + 16))
        mean_conf = ctypes.c_float(0.0)
        cs_bytes = charset.encode("utf-8") if charset is not None else None
        cs_len = len(cs_bytes) if cs_bytes is not None else 0
        rc = self._lib.awzeal_doc_ctc_greedy_decode(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            seq_len,
            vocab_size,
            int(blank_id),
            cs_bytes,
            cs_len,
            out_buf,
            ctypes.c_size_t(len(out_buf)),
            ctypes.byref(mean_conf),
        )
        if rc < 0:
            raise RuntimeError(f"awzeal_doc_ctc_greedy_decode failed (rc={rc})")
        return out_buf.value.decode("utf-8", errors="replace"), float(mean_conf.value)

    def parse_document(
        self,
        rgb: np.ndarray,
        *,
        conf_thresh: float = 0.5,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run native CUDA+TRT layout detection + per-region CTC OCR and return JSON regions + Markdown."""
        arr = np.ascontiguousarray(rgb, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected HWC uint8 RGB image [H, W, 3], got {tuple(arr.shape)}")
        img_h, img_w = int(arr.shape[0]), int(arr.shape[1])

        t0 = time.perf_counter()
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        with self._lock:
            self._ensure_loaded_locked()
            max_reg = max(1, self.max_boxes)
            regions_arr = (AwdcRegionStruct * max_reg)()
            num_regions = ctypes.c_int(0)

            rc = self._lib.awzeal_doc_infer(
                self._ctx,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                img_w,
                img_h,
                ctypes.c_float(float(conf_thresh)),
                ctypes.byref(pflag),
                regions_arr,
                max_reg,
                ctypes.byref(num_regions),
            )

            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_DOC_ERR_PREEMPTED:
                self._total_preempted += 1
                raise DocPreemptedError("Document OCR preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_doc_infer failed (rc={rc})")

            n_out = int(num_regions.value)
            # Also exercise C JSON serializer for Plane-1 parity
            json_cap = max(4096, n_out * 768 + 64)
            json_buf = ctypes.create_string_buffer(json_cap)
            json_len = ctypes.c_size_t(0)
            jrc = self._lib.awzeal_doc_regions_to_json(
                regions_arr, n_out, json_buf, ctypes.c_size_t(json_cap), ctypes.byref(json_len)
            )
            if jrc == 0:
                regions_json_str = json_buf.raw[: int(json_len.value)].decode("utf-8", errors="replace")
                regions = json.loads(regions_json_str)
            else:
                regions = []
                for i in range(n_out):
                    r = regions_arr[i]
                    regions.append({
                        "kind": KIND_NAMES.get(int(r.kind), "text"),
                        "bbox": [round(float(r.x1), 2), round(float(r.y1), 2), round(float(r.x2), 2), round(float(r.y2), 2)],
                        "confidence": round(float(r.confidence), 4),
                        "text": r.text.decode("utf-8", errors="replace"),
                    })
                regions_json_str = json.dumps(regions)

            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._total_parsed += 1
            self._last_latency_ms = dt_ms

            if self.on_demand and self.release_after_infer:
                self._lib.awzeal_doc_unload(self._ctx)

        md = regions_to_markdown(regions)
        return {
            "regions": regions,
            "regions_json": regions_json_str,
            "markdown": md,
            "awzeal": {
                "backend": "awzeal_doc_trt",
                "lane": "DOC_LANE_P2",
                "width": img_w,
                "height": img_h,
                "num_regions": len(regions),
                "latency_ms": dt_ms,
                "vram_mb": vram_mb,
            },
        }

    def status(self) -> dict[str, Any]:
        return {
            "ready": not self._closed,
            "loaded": self.is_loaded(),
            "on_demand": self.on_demand,
            "plan_path": self.plan_path,
            "lane": "DOC_LANE_P2",
            "det_size": [self.det_w, self.det_h],
            "rec_size": [self.rec_w, self.rec_h],
            "max_boxes": self.max_boxes,
            "rec_seq_len": self.rec_seq_len,
            "rec_vocab_size": self.rec_vocab_size,
            "vram_mb": round(self.vram_bytes() / 1048576.0, 2),
            "total_parsed": self._total_parsed,
            "total_preempted": self._total_preempted,
            "last_latency_ms": self._last_latency_ms,
        }


def _main() -> int:
    ap = argparse.ArgumentParser(description="Plane-1 Native CUDA+TRT Document Layout + OCR Engine")
    ap.add_argument("--plan", default=DEFAULT_DOC_PLAN, help="Path to AWDC v1 .plan bundle")
    ap.add_argument("--lib", default=DEFAULT_DOC_LIB, help="Path to libawzeal_doc.so")
    ap.add_argument("--device", type=int, default=0, help="CUDA device ID")
    ap.add_argument("--on-demand", action="store_true", default=True, help="Keep 0 MiB VRAM when idle")
    ap.add_argument("--no-on-demand", dest="on_demand", action="store_false")
    ap.add_argument("--conf-thresh", type=float, default=0.5)
    ap.add_argument("--selftest-rgb", action="store_true", help="Run a synthetic 640x480 document pass")
    args = ap.parse_args()

    eng = AwzealDocEngine(
        args.plan,
        lib_path=args.lib,
        device_id=args.device,
        on_demand=args.on_demand,
        release_after_infer=args.on_demand,
    )
    try:
        if args.selftest_rgb:
            img = np.full((480, 640, 3), 245, dtype=np.uint8)
            img[20:60, 50:590] = 20
            img[180:320, 50:590] = 220
            res = eng.parse_document(img, conf_thresh=args.conf_thresh)
            print(json.dumps({"awzeal": res["awzeal"], "regions": res["regions"], "markdown": res["markdown"]}, indent=2))
        else:
            print(json.dumps(eng.status(), indent=2))
    finally:
        eng.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
