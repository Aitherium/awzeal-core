#!/usr/bin/env python3
"""export_flow_trt.py — Pack or compile TensorRT 10.13 RIFE/RAFT-style bidirectional
optical flow + occlusion mask (`flow_net`) and optional `refine_net` engines into a
single 128-byte aligned `"AWFL"` v1 `.plan` bundle loaded via POSIX mmap by
`libawzeal_flow.so`.

AWFL v1 Header (128 bytes, little-endian):
    uint32 magic             = 0x4C465741 ("AWFL")
    uint32 version           = 1
    uint64 flow_offset,      flow_size       (Engine 0: required flow_net)
    uint64 refine_offset,    refine_size     (Engine 1: optional refine_net; 0 if absent)
    uint32 frame_h, frame_w                  (Flow network height / width)
    uint32 out_channels                      (5: fx0,fy0,fx1,fy1,mask_logit or 4: fx0,fy0,fx1,fy1)
    uint32 default_fps                       (Target output FPS metadata, e.g. 60 or 120)
    float  flow_scale                        (Multiplier from raw flow output to pixels)
    float  max_flow_px                       (Clamp bound for optical flow components in pixels)
    uint32 flags                             (bit 0: has_refine, bit 1: normalized_flow, bit 2: supports_timestep)
    uint8  reserved[60]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path
from typing import Any

AWFL_MAGIC = 0x4C465741  # "AWFL" little-endian
AWFL_VERSION = 1
AWFL_HEADER_SIZE = 128
AWFL_HEADER_FMT = "<IIQQQQIIIIffI60s"
assert struct.calcsize(AWFL_HEADER_FMT) == AWFL_HEADER_SIZE

AWFL_FLAG_HAS_REFINE = 1 << 0
AWFL_FLAG_NORMALIZED_FLOW = 1 << 1
AWFL_FLAG_SUPPORTS_TIMESTEP = 1 << 2

DEFAULT_FLOW_LIB = "/opt/awzeal/out-bonsai/libawzeal_flow.so"


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def pack_awfl_bundle(
    out_path: Path | str,
    flow_bytes: bytes,
    refine_bytes: bytes | None = None,
    *,
    frame_h: int = 256,
    frame_w: int = 256,
    out_channels: int = 5,
    default_fps: int = 120,
    flow_scale: float = 8.0,
    max_flow_px: float = 32.0,
    normalized_flow: bool = True,
    supports_timestep: bool = True,
) -> dict[str, Any]:
    """Pack serialized TensorRT `flow_net` (+ optional `refine_net`) into an AWFL v1 bundle."""
    if not flow_bytes:
        raise ValueError("flow_bytes must be non-empty")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    has_refine = bool(refine_bytes)
    cur = AWFL_HEADER_SIZE
    flow_off = _align128(cur)
    cur = flow_off + len(flow_bytes)

    if has_refine and refine_bytes is not None:
        refine_off = _align128(cur)
        refine_sz = len(refine_bytes)
        cur = refine_off + refine_sz
    else:
        refine_off = 0
        refine_sz = 0

    flags = (
        (AWFL_FLAG_HAS_REFINE if has_refine else 0)
        | (AWFL_FLAG_NORMALIZED_FLOW if normalized_flow else 0)
        | (AWFL_FLAG_SUPPORTS_TIMESTEP if supports_timestep else 0)
    )

    hdr = struct.pack(
        AWFL_HEADER_FMT,
        AWFL_MAGIC,
        AWFL_VERSION,
        flow_off,
        len(flow_bytes),
        refine_off,
        refine_sz,
        int(frame_h),
        int(frame_w),
        int(out_channels),
        int(default_fps),
        float(flow_scale),
        float(max_flow_px),
        int(flags),
        b"\x00" * 60,
    )
    assert len(hdr) == AWFL_HEADER_SIZE

    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWFL_HEADER_SIZE
        if flow_off > pos:
            fp.write(b"\x00" * (flow_off - pos))
            pos = flow_off
        fp.write(flow_bytes)
        pos += len(flow_bytes)
        if has_refine and refine_bytes:
            if refine_off > pos:
                fp.write(b"\x00" * (refine_off - pos))
                pos = refine_off
            fp.write(refine_bytes)
            pos += len(refine_bytes)
    os.replace(tmp, out_p)

    return {
        "ok": True,
        "path": str(out_p),
        "total_bytes": out_p.stat().st_size,
        "flow_offset": flow_off,
        "flow_size": len(flow_bytes),
        "refine_offset": refine_off,
        "refine_size": refine_sz,
        "frame_h": int(frame_h),
        "frame_w": int(frame_w),
        "out_channels": int(out_channels),
        "default_fps": int(default_fps),
        "flow_scale": float(flow_scale),
        "max_flow_px": float(max_flow_px),
        "flags": int(flags),
        "has_refine": has_refine,
    }


def read_awfl_header(path: Path | str) -> dict[str, Any]:
    """Read and validate a 128-byte AWFL v1 bundle header."""
    p = Path(path)
    raw = p.read_bytes()[:AWFL_HEADER_SIZE]
    if len(raw) < AWFL_HEADER_SIZE:
        raise ValueError(f"AWFL file too short ({len(raw)} bytes): {p}")
    (
        magic,
        version,
        flow_off,
        flow_sz,
        refine_off,
        refine_sz,
        fh,
        fw,
        out_ch,
        fps,
        flow_scale,
        max_flow_px,
        flags,
        _res,
    ) = struct.unpack(AWFL_HEADER_FMT, raw)
    if magic != AWFL_MAGIC:
        raise ValueError(f"Invalid AWFL magic: 0x{magic:08x}")
    if version != AWFL_VERSION:
        raise ValueError(f"Unsupported AWFL version: {version}")
    return {
        "magic": magic,
        "version": version,
        "flow_offset": flow_off,
        "flow_size": flow_sz,
        "refine_offset": refine_off,
        "refine_size": refine_sz,
        "frame_h": fh,
        "frame_w": fw,
        "out_channels": out_ch,
        "default_fps": fps,
        "flow_scale": flow_scale,
        "max_flow_px": max_flow_px,
        "flags": flags,
        "has_refine": bool(refine_sz > 0),
        "normalized_flow": bool(flags & AWFL_FLAG_NORMALIZED_FLOW),
        "supports_timestep": bool(flags & AWFL_FLAG_SUPPORTS_TIMESTEP),
        "size_bytes": p.stat().st_size,
    }


def build_selftest_plan_native(
    out_path: Path | str,
    *,
    lib_path: Path | str = DEFAULT_FLOW_LIB,
    frame_h: int = 256,
    frame_w: int = 256,
    fp16: bool = True,
) -> dict[str, Any]:
    """Compile a real GPU TensorRT 10.13 `sm_120` AWFL self-test bundle via `libawzeal_flow.so`."""
    from awzeal_flow_engine import _bind_flow_lib

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lib = _bind_flow_lib(lib_path)
    rc = lib.awzeal_flow_build_selftest_plan(
        str(out_p).encode("utf-8"),
        int(frame_h),
        int(frame_w),
        1 if fp16 else 0,
    )
    if rc != 0:
        raise RuntimeError(f"awzeal_flow_build_selftest_plan failed (rc={rc})")
    hdr = read_awfl_header(out_p)
    hdr["ok"] = True
    hdr["path"] = str(out_p)
    return hdr


def _onnx_to_trt_plan(onnx_path: Path, fp16: bool = True) -> bytes:
    """Compile an ONNX optical flow / RIFE model to a serialized TensorRT 10.13 engine."""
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
    ap = argparse.ArgumentParser(description="Export or pack TensorRT 10.13 Flow AWFL v1 .plan bundle")
    ap.add_argument("--out", required=True, help="Output AWFL .plan path")
    ap.add_argument("--self-test-bundle", action="store_true", help="Compile real GPU TRT 10.13 AWFL bundle")
    ap.add_argument("--flow-onnx", default="", help="Path to RIFE/RAFT flow_net ONNX model")
    ap.add_argument("--refine-onnx", default="", help="Optional path to refine_net ONNX model")
    ap.add_argument("--flow-plan", default="", help="Pre-built flow_net .plan file to pack")
    ap.add_argument("--refine-plan", default="", help="Optional pre-built refine_net .plan file to pack")
    ap.add_argument("--lib", default=DEFAULT_FLOW_LIB, help="Path to libawzeal_flow.so")
    ap.add_argument("--frame-h", type=int, default=256)
    ap.add_argument("--frame-w", type=int, default=256)
    ap.add_argument("--out-channels", type=int, default=5)
    ap.add_argument("--default-fps", type=int, default=120)
    ap.add_argument("--flow-scale", type=float, default=8.0)
    ap.add_argument("--max-flow-px", type=float, default=32.0)
    ap.add_argument("--no-fp16", action="store_true")
    args = ap.parse_args()

    out_plan = Path(args.out)
    if args.self_test_bundle:
        res = build_selftest_plan_native(
            out_plan,
            lib_path=args.lib,
            frame_h=args.frame_h,
            frame_w=args.frame_w,
            fp16=not args.no_fp16,
        )
    elif args.flow_plan:
        flow_b = Path(args.flow_plan).read_bytes()
        ref_b = Path(args.refine_plan).read_bytes() if args.refine_plan else None
        res = pack_awfl_bundle(
            out_plan,
            flow_b,
            ref_b,
            frame_h=args.frame_h,
            frame_w=args.frame_w,
            out_channels=args.out_channels,
            default_fps=args.default_fps,
            flow_scale=args.flow_scale,
            max_flow_px=args.max_flow_px,
        )
    elif args.flow_onnx:
        flow_b = _onnx_to_trt_plan(Path(args.flow_onnx), fp16=not args.no_fp16)
        ref_b = _onnx_to_trt_plan(Path(args.refine_onnx), fp16=not args.no_fp16) if args.refine_onnx else None
        res = pack_awfl_bundle(
            out_plan,
            flow_b,
            ref_b,
            frame_h=args.frame_h,
            frame_w=args.frame_w,
            out_channels=args.out_channels,
            default_fps=args.default_fps,
            flow_scale=args.flow_scale,
            max_flow_px=args.max_flow_px,
        )
    else:
        ap.error("Specify one of --self-test-bundle, --flow-plan, or --flow-onnx")
        return

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
