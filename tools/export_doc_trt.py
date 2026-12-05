#!/usr/bin/env python3
"""export_doc_trt.py — Export Document Layout + CTC OCR TensorRT 10.13 engines
or build a real GPU-compiled `sm_120` self-test bundle into a single
128-byte-aligned `"AWDC"` v1 `.plan` bundle loaded via POSIX mmap by `libawzeal_doc.so`.

AWDC v1 Header (128 bytes, little-endian):
    uint32 magic              = 0x43445741 ("AWDC")
    uint32 version            = 1
    uint64 layout_det_offset, layout_det_size   (Engine 0: layout/region detector)
    uint64 text_rec_offset,   text_rec_size     (Engine 1: CTC text/formula recognizer)
    uint64 charset_offset,    charset_size      (Optional raw UTF-8 charset table)
    uint32 det_h              (e.g. 640 or 256)
    uint32 det_w              (e.g. 640 or 256)
    uint32 rec_h              (e.g. 48 or 32)
    uint32 rec_w              (e.g. 320 or 128)
    uint32 num_det_classes    (default 6: text, title, table, table_cell, formula, figure)
    uint32 max_det_boxes      (e.g. 64)
    uint32 rec_seq_len        (CTC timesteps T, e.g. 32 or 80)
    uint32 rec_vocab_size     (CTC vocab V incl. blank=0, e.g. 96)
    float  norm_mean[3]       (default 0.485, 0.456, 0.406)
    float  norm_std[3]        (default 0.229, 0.224, 0.225)
    uint8  reserved[16]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

AWDC_MAGIC = 0x43445741  # "AWDC" little-endian
AWDC_VERSION = 1
AWDC_HEADER_SIZE = 128
AWDC_HEADER_FMT = "<IIQQQQQQIIIIIIIIffffff16s"
assert struct.calcsize(AWDC_HEADER_FMT) == AWDC_HEADER_SIZE

DEFAULT_DOC_LIB = "/opt/awzeal/out-bonsai/libawzeal_doc.so"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def pack_awdc_bundle(
    out_path: str | Path,
    *,
    layout_det_bytes: bytes,
    text_rec_bytes: bytes,
    charset_bytes: bytes = b"",
    det_h: int = 256,
    det_w: int = 256,
    rec_h: int = 32,
    rec_w: int = 128,
    num_det_classes: int = 6,
    max_det_boxes: int = 64,
    rec_seq_len: int = 32,
    rec_vocab_size: int = 96,
    norm_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    norm_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> dict[str, Any]:
    """Pack serialized TRT engine blobs into a 128-byte-aligned AWDC v1 bundle."""
    if not layout_det_bytes or not text_rec_bytes:
        raise ValueError("Both layout_det_bytes and text_rec_bytes must be non-empty")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cur = AWDC_HEADER_SIZE
    det_off = _align128(cur)
    cur = det_off + len(layout_det_bytes)
    rec_off = _align128(cur)
    cur = rec_off + len(text_rec_bytes)
    if charset_bytes:
        cs_off = _align128(cur)
        cs_sz = len(charset_bytes)
        total_sz = cs_off + cs_sz
    else:
        cs_off = 0
        cs_sz = 0
        total_sz = cur

    hdr = struct.pack(
        AWDC_HEADER_FMT,
        AWDC_MAGIC,
        AWDC_VERSION,
        det_off,
        len(layout_det_bytes),
        rec_off,
        len(text_rec_bytes),
        cs_off,
        cs_sz,
        int(det_h),
        int(det_w),
        int(rec_h),
        int(rec_w),
        int(num_det_classes),
        int(max_det_boxes),
        int(rec_seq_len),
        int(rec_vocab_size),
        float(norm_mean[0]),
        float(norm_mean[1]),
        float(norm_mean[2]),
        float(norm_std[0]),
        float(norm_std[1]),
        float(norm_std[2]),
        b"\x00" * 16,
    )
    assert len(hdr) == AWDC_HEADER_SIZE

    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWDC_HEADER_SIZE

        def _write_seg(off: int, blob: bytes) -> None:
            nonlocal pos
            if off > pos:
                fp.write(b"\x00" * (off - pos))
                pos = off
            fp.write(blob)
            pos += len(blob)

        _write_seg(det_off, layout_det_bytes)
        _write_seg(rec_off, text_rec_bytes)
        if charset_bytes:
            _write_seg(cs_off, charset_bytes)
        assert pos == total_sz

    os.replace(tmp, out_p)
    return {
        "ok": True,
        "path": str(out_p),
        "total_bytes": total_sz,
        "layout_det_offset": det_off,
        "layout_det_size": len(layout_det_bytes),
        "text_rec_offset": rec_off,
        "text_rec_size": len(text_rec_bytes),
        "charset_offset": cs_off,
        "charset_size": cs_sz,
    }


def read_awdc_header(path: str | Path) -> dict[str, Any]:
    """Read and validate a 128-byte AWDC v1 bundle header."""
    p = Path(path)
    raw = p.read_bytes()[:AWDC_HEADER_SIZE]
    if len(raw) < AWDC_HEADER_SIZE:
        raise ValueError(f"AWDC file too short: {len(raw)} bytes")
    vals = struct.unpack(AWDC_HEADER_FMT, raw)
    magic, version = vals[0], vals[1]
    if magic != AWDC_MAGIC:
        raise ValueError(f"Invalid AWDC magic: 0x{magic:08x}")
    if version != AWDC_VERSION:
        raise ValueError(f"Unsupported AWDC version: {version}")
    return {
        "magic": magic,
        "version": version,
        "layout_det_offset": vals[2],
        "layout_det_size": vals[3],
        "text_rec_offset": vals[4],
        "text_rec_size": vals[5],
        "charset_offset": vals[6],
        "charset_size": vals[7],
        "det_h": vals[8],
        "det_w": vals[9],
        "rec_h": vals[10],
        "rec_w": vals[11],
        "num_det_classes": vals[12],
        "max_det_boxes": vals[13],
        "rec_seq_len": vals[14],
        "rec_vocab_size": vals[15],
        "norm_mean": [vals[16], vals[17], vals[18]],
        "norm_std": [vals[19], vals[20], vals[21]],
    }


def build_selftest_plan(
    out_path: str | Path,
    *,
    lib_path: str | Path = DEFAULT_DOC_LIB,
    det_h: int = 256,
    det_w: int = 256,
    rec_h: int = 32,
    rec_w: int = 128,
    max_det_boxes: int = 32,
    rec_seq_len: int = 32,
    rec_vocab_size: int = 96,
    fp16: bool = True,
) -> dict[str, Any]:
    """Build a real GPU-compiled sm_120 TensorRT 10.13 AWDC v1 self-test bundle via libawzeal_doc.so."""
    trt_lib = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR)) / "libnvinfer.so.10"
    if trt_lib.is_file():
        try:
            ctypes.CDLL(str(trt_lib), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass
    lib = ctypes.CDLL(str(lib_path))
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

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rc = lib.awzeal_doc_build_selftest_plan(
        str(out_p).encode("utf-8"),
        int(det_h),
        int(det_w),
        int(rec_h),
        int(rec_w),
        int(max_det_boxes),
        int(rec_seq_len),
        int(rec_vocab_size),
        1 if fp16 else 0,
    )
    if rc != 0:
        raise RuntimeError(f"awzeal_doc_build_selftest_plan failed (rc={rc})")
    hdr = read_awdc_header(out_p)
    return {
        "ok": True,
        "path": str(out_p),
        "total_bytes": out_p.stat().st_size,
        "header": hdr,
    }


def _compile_onnx_trtexec(onnx_path: Path, plan_path: Path, fp16: bool = True) -> None:
    cmd = ["trtexec", f"--onnx={onnx_path}", f"--saveEngine={plan_path}"]
    if fp16:
        cmd.append("--fp16")
    subprocess.run(cmd, check=True)


def export_onnx_to_awdc(
    layout_onnx: str | Path,
    rec_onnx: str | Path,
    out_path: str | Path,
    *,
    charset_path: str | Path | None = None,
    det_h: int = 640,
    det_w: int = 640,
    rec_h: int = 48,
    rec_w: int = 320,
    num_det_classes: int = 6,
    max_det_boxes: int = 64,
    rec_seq_len: int = 80,
    rec_vocab_size: int = 96,
    fp16: bool = True,
) -> dict[str, Any]:
    """Compile ONNX layout_det + text_rec models via trtexec and pack into an AWDC v1 bundle."""
    with tempfile.TemporaryDirectory(prefix="awdc_export_") as td:
        td_p = Path(td)
        det_plan = td_p / "layout_det.plan"
        rec_plan = td_p / "text_rec.plan"
        _compile_onnx_trtexec(Path(layout_onnx), det_plan, fp16=fp16)
        _compile_onnx_trtexec(Path(rec_onnx), rec_plan, fp16=fp16)
        cs_bytes = Path(charset_path).read_bytes() if charset_path else b""
        return pack_awdc_bundle(
            out_path,
            layout_det_bytes=det_plan.read_bytes(),
            text_rec_bytes=rec_plan.read_bytes(),
            charset_bytes=cs_bytes,
            det_h=det_h,
            det_w=det_w,
            rec_h=rec_h,
            rec_w=rec_w,
            num_det_classes=num_det_classes,
            max_det_boxes=max_det_boxes,
            rec_seq_len=rec_seq_len,
            rec_vocab_size=rec_vocab_size,
        )


def _main() -> int:
    ap = argparse.ArgumentParser(description="Build or pack AWDC v1 Document OCR TensorRT 10.13 bundle")
    ap.add_argument("--selftest", action="store_true", help="Build real sm_120 TRT 10.13 self-test bundle")
    ap.add_argument("--layout-onnx", default="", help="Path to layout_det ONNX model")
    ap.add_argument("--rec-onnx", default="", help="Path to text_rec ONNX model")
    ap.add_argument("--charset", default="", help="Optional raw UTF-8 charset file")
    ap.add_argument("--out", required=True, help="Output AWDC .plan bundle path")
    ap.add_argument("--lib", default=DEFAULT_DOC_LIB, help="Path to libawzeal_doc.so")
    ap.add_argument("--det-h", type=int, default=256)
    ap.add_argument("--det-w", type=int, default=256)
    ap.add_argument("--rec-h", type=int, default=32)
    ap.add_argument("--rec-w", type=int, default=128)
    ap.add_argument("--max-det-boxes", type=int, default=32)
    ap.add_argument("--rec-seq-len", type=int, default=32)
    ap.add_argument("--rec-vocab-size", type=int, default=96)
    ap.add_argument("--no-fp16", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        res = build_selftest_plan(
            args.out,
            lib_path=args.lib,
            det_h=args.det_h,
            det_w=args.det_w,
            rec_h=args.rec_h,
            rec_w=args.rec_w,
            max_det_boxes=args.max_det_boxes,
            rec_seq_len=args.rec_seq_len,
            rec_vocab_size=args.rec_vocab_size,
            fp16=not args.no_fp16,
        )
    else:
        if not args.layout_onnx or not args.rec_onnx:
            ap.error("Provide --selftest or both --layout-onnx and --rec-onnx")
        res = export_onnx_to_awdc(
            args.layout_onnx,
            args.rec_onnx,
            args.out,
            charset_path=args.charset or None,
            det_h=args.det_h,
            det_w=args.det_w,
            rec_h=args.rec_h,
            rec_w=args.rec_w,
            max_det_boxes=args.max_det_boxes,
            rec_seq_len=args.rec_seq_len,
            rec_vocab_size=args.rec_vocab_size,
            fp16=not args.no_fp16,
        )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
