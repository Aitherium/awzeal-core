#!/usr/bin/env python3
"""export_seg_trt.py — Pack or compile TensorRT 10.13 `img_enc` + `mask_dec`
engines into a single 128-byte aligned `"AWSG"` v1 `.plan` bundle loaded via POSIX mmap
by `libawzeal_seg.so`.

AWSG v1 Header (128 bytes, little-endian):
    uint32 magic             = 0x47535741 ("AWSG")
    uint32 version           = 1
    uint64 img_enc_offset,   img_enc_size    (Engine 0: required img_enc)
    uint64 mask_dec_offset,  mask_dec_size   (Engine 1: optional mask_dec; 0 if single-stage BiRefNet)
    uint32 input_h, input_w                  (RGB input spatial resolution)
    uint32 feat_h, feat_w                    (Image embedding spatial resolution)
    uint32 embed_dim                         (Image embedding channel count)
    uint32 prompt_channels                   (Prompt map channels, default 3: pos_pts, neg_pts, box)
    uint32 mask_h, mask_w                    (Output mask/alpha spatial resolution)
    uint32 num_masks                         (Output mask channel count, default 1)
    float  mask_threshold                    (Default foreground threshold, e.g. 0.5)
    float  edge_feather                      (Default smoothstep feathering, e.g. 0.08)
    uint32 flags                             (bit 0: has_mask_dec, bit 1: logits_output, bit 2: matting_mode)
    uint8  reserved[40]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path
from typing import Any

AWSG_MAGIC = 0x47535741  # "AWSG" little-endian
AWSG_VERSION = 1
AWSG_HEADER_SIZE = 128
AWSG_HEADER_FMT = "<IIQQQQIIIIIIIIIffI40s"
assert struct.calcsize(AWSG_HEADER_FMT) == AWSG_HEADER_SIZE

AWSG_FLAG_MASK_DEC = 1 << 0
AWSG_FLAG_LOGITS = 1 << 1
AWSG_FLAG_MATTING = 1 << 2

DEFAULT_SEG_LIB = "/opt/awzeal/out-bonsai/libawzeal_seg.so"


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def pack_awsg_bundle(
    out_path: Path | str,
    img_enc_bytes: bytes,
    mask_dec_bytes: bytes | None = None,
    *,
    input_h: int = 256,
    input_w: int = 256,
    feat_h: int = 64,
    feat_w: int = 64,
    embed_dim: int = 16,
    prompt_channels: int = 3,
    mask_h: int = 256,
    mask_w: int = 256,
    num_masks: int = 1,
    mask_threshold: float = 0.5,
    edge_feather: float = 0.08,
    logits_output: bool = True,
    matting_mode: bool = True,
) -> dict[str, Any]:
    """Pack serialized TensorRT `img_enc` (+ optional `mask_dec`) into an AWSG v1 bundle."""
    if not img_enc_bytes:
        raise ValueError("img_enc_bytes must be non-empty")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    has_dec = bool(mask_dec_bytes)
    cur = AWSG_HEADER_SIZE
    enc_off = _align128(cur)
    cur = enc_off + len(img_enc_bytes)

    if has_dec:
        dec_off = _align128(cur)
        dec_sz = len(mask_dec_bytes)  # type: ignore[arg-type]
        cur = dec_off + dec_sz
    else:
        dec_off = 0
        dec_sz = 0

    flags = (
        (AWSG_FLAG_MASK_DEC if has_dec else 0)
        | (AWSG_FLAG_LOGITS if logits_output else 0)
        | (AWSG_FLAG_MATTING if matting_mode else 0)
    )

    hdr = struct.pack(
        AWSG_HEADER_FMT,
        AWSG_MAGIC,
        AWSG_VERSION,
        enc_off,
        len(img_enc_bytes),
        dec_off,
        dec_sz,
        int(input_h),
        int(input_w),
        int(feat_h),
        int(feat_w),
        int(embed_dim),
        int(prompt_channels),
        int(mask_h),
        int(mask_w),
        int(num_masks),
        float(mask_threshold),
        float(edge_feather),
        int(flags),
        b"\x00" * 40,
    )
    assert len(hdr) == AWSG_HEADER_SIZE

    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWSG_HEADER_SIZE
        if enc_off > pos:
            fp.write(b"\x00" * (enc_off - pos))
            pos = enc_off
        fp.write(img_enc_bytes)
        pos += len(img_enc_bytes)
        if has_dec and mask_dec_bytes:
            if dec_off > pos:
                fp.write(b"\x00" * (dec_off - pos))
                pos = dec_off
            fp.write(mask_dec_bytes)
            pos += len(mask_dec_bytes)
    os.replace(tmp, out_p)

    return {
        "ok": True,
        "path": str(out_p),
        "total_bytes": out_p.stat().st_size,
        "img_enc_offset": enc_off,
        "img_enc_size": len(img_enc_bytes),
        "mask_dec_offset": dec_off,
        "mask_dec_size": dec_sz,
        "input_h": int(input_h),
        "input_w": int(input_w),
        "feat_h": int(feat_h),
        "feat_w": int(feat_w),
        "embed_dim": int(embed_dim),
        "prompt_channels": int(prompt_channels),
        "mask_h": int(mask_h),
        "mask_w": int(mask_w),
        "num_masks": int(num_masks),
        "flags": int(flags),
    }


def read_awsg_header(path: Path | str) -> dict[str, Any]:
    """Read and validate a 128-byte AWSG v1 bundle header."""
    p = Path(path)
    raw = p.read_bytes()[:AWSG_HEADER_SIZE]
    if len(raw) < AWSG_HEADER_SIZE:
        raise ValueError(f"AWSG file too short ({len(raw)} bytes): {p}")
    (
        magic,
        version,
        enc_off,
        enc_sz,
        dec_off,
        dec_sz,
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
        flags,
        _res,
    ) = struct.unpack(AWSG_HEADER_FMT, raw)
    if magic != AWSG_MAGIC:
        raise ValueError(f"Invalid AWSG magic: 0x{magic:08x}")
    if version != AWSG_VERSION:
        raise ValueError(f"Unsupported AWSG version: {version}")
    return {
        "magic": magic,
        "version": version,
        "img_enc_offset": enc_off,
        "img_enc_size": enc_sz,
        "mask_dec_offset": dec_off,
        "mask_dec_size": dec_sz,
        "input_h": in_h,
        "input_w": in_w,
        "feat_h": fh,
        "feat_w": fw,
        "embed_dim": edim,
        "prompt_channels": pch,
        "mask_h": mh,
        "mask_w": mw,
        "num_masks": nmasks,
        "mask_threshold": thresh,
        "edge_feather": feather,
        "flags": flags,
        "has_mask_dec": bool(dec_sz > 0),
        "logits_output": bool(flags & AWSG_FLAG_LOGITS),
        "matting_mode": bool(flags & AWSG_FLAG_MATTING),
        "size_bytes": p.stat().st_size,
    }


def build_selftest_plan_native(
    out_path: Path | str,
    *,
    lib_path: Path | str = DEFAULT_SEG_LIB,
    input_h: int = 256,
    input_w: int = 256,
    feat_h: int = 64,
    feat_w: int = 64,
    embed_dim: int = 16,
    mask_h: int = 256,
    mask_w: int = 256,
    fp16: bool = True,
) -> dict[str, Any]:
    """Compile a real GPU TensorRT 10.13 `sm_120` AWSG self-test bundle via `libawzeal_seg.so`."""
    from awzeal_seg_engine import _bind_seg_lib

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lib = _bind_seg_lib(lib_path)
    rc = lib.awzeal_seg_build_selftest_plan(
        str(out_p).encode("utf-8"),
        int(input_h),
        int(input_w),
        int(feat_h),
        int(feat_w),
        int(embed_dim),
        int(mask_h),
        int(mask_w),
        1 if fp16 else 0,
    )
    if rc != 0:
        raise RuntimeError(f"awzeal_seg_build_selftest_plan failed (rc={rc})")
    hdr = read_awsg_header(out_p)
    hdr["ok"] = True
    hdr["path"] = str(out_p)
    return hdr


def _onnx_to_trt_plan(onnx_path: Path, fp16: bool = True) -> bytes:
    """Compile an ONNX model to a serialized TensorRT 10.13 engine (requires Python tensorrt)."""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as fp:
        if not parser.parse(fp.read()):
            errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError(f"ONNX parse failed for {onnx_path}: {errs}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TRT build failed for {onnx_path}")
    return bytes(plan)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export or pack TensorRT 10.13 Seg/Matting AWSG v1 .plan bundle")
    ap.add_argument("--out", required=True, help="Output AWSG .plan path")
    ap.add_argument("--self-test-bundle", action="store_true", help="Compile real GPU TRT 10.13 2-engine AWSG bundle")
    ap.add_argument("--img-enc-onnx", default="", help="Path to img_enc ONNX model")
    ap.add_argument("--mask-dec-onnx", default="", help="Optional path to mask_dec ONNX model")
    ap.add_argument("--img-enc-plan", default="", help="Pre-built img_enc .plan file to pack")
    ap.add_argument("--mask-dec-plan", default="", help="Optional pre-built mask_dec .plan file to pack")
    ap.add_argument("--lib", default=DEFAULT_SEG_LIB, help="Path to libawzeal_seg.so")
    ap.add_argument("--input-h", type=int, default=256)
    ap.add_argument("--input-w", type=int, default=256)
    ap.add_argument("--feat-h", type=int, default=64)
    ap.add_argument("--feat-w", type=int, default=64)
    ap.add_argument("--embed-dim", type=int, default=16)
    ap.add_argument("--prompt-channels", type=int, default=3)
    ap.add_argument("--mask-h", type=int, default=256)
    ap.add_argument("--mask-w", type=int, default=256)
    ap.add_argument("--num-masks", type=int, default=1)
    ap.add_argument("--mask-threshold", type=float, default=0.5)
    ap.add_argument("--edge-feather", type=float, default=0.08)
    ap.add_argument("--no-logits", action="store_true")
    ap.add_argument("--no-matting", action="store_true")
    ap.add_argument("--no-fp16", action="store_true")
    args = ap.parse_args()

    out_plan = Path(args.out)
    if args.self_test_bundle:
        res = build_selftest_plan_native(
            out_plan,
            lib_path=args.lib,
            input_h=args.input_h,
            input_w=args.input_w,
            feat_h=args.feat_h,
            feat_w=args.feat_w,
            embed_dim=args.embed_dim,
            mask_h=args.mask_h,
            mask_w=args.mask_w,
            fp16=not args.no_fp16,
        )
    elif args.img_enc_plan:
        enc_b = Path(args.img_enc_plan).read_bytes()
        dec_b = Path(args.mask_dec_plan).read_bytes() if args.mask_dec_plan else None
        res = pack_awsg_bundle(
            out_plan,
            enc_b,
            dec_b,
            input_h=args.input_h,
            input_w=args.input_w,
            feat_h=args.feat_h,
            feat_w=args.feat_w,
            embed_dim=args.embed_dim,
            prompt_channels=args.prompt_channels,
            mask_h=args.mask_h,
            mask_w=args.mask_w,
            num_masks=args.num_masks,
            mask_threshold=args.mask_threshold,
            edge_feather=args.edge_feather,
            logits_output=not args.no_logits,
            matting_mode=not args.no_matting,
        )
    elif args.img_enc_onnx:
        enc_b = _onnx_to_trt_plan(Path(args.img_enc_onnx), fp16=not args.no_fp16)
        dec_b = _onnx_to_trt_plan(Path(args.mask_dec_onnx), fp16=not args.no_fp16) if args.mask_dec_onnx else None
        res = pack_awsg_bundle(
            out_plan,
            enc_b,
            dec_b,
            input_h=args.input_h,
            input_w=args.input_w,
            feat_h=args.feat_h,
            feat_w=args.feat_w,
            embed_dim=args.embed_dim,
            prompt_channels=args.prompt_channels,
            mask_h=args.mask_h,
            mask_w=args.mask_w,
            num_masks=args.num_masks,
            mask_threshold=args.mask_threshold,
            edge_feather=args.edge_feather,
            logits_output=not args.no_logits,
            matting_mode=not args.no_matting,
        )
    else:
        ap.error("Specify one of --self-test-bundle, --img-enc-plan, or --img-enc-onnx")
        return

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
