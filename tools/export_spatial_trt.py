#!/usr/bin/env python3
"""export_spatial_trt.py — Pack or compile TensorRT 10.13 `depth_net` + `triplane_net`
engines into a single 128-byte aligned `"AWSP"` v1 `.plan` bundle loaded via POSIX mmap
by `libawzeal_spatial.so`.

AWSP v1 Header (128 bytes, little-endian):
    uint32 magic             = 0x50535741 ("AWSP")
    uint32 version           = 1
    uint64 depth_offset,     depth_size      (Engine 0: required depth_net)
    uint64 triplane_offset,  triplane_size   (Engine 1: optional triplane_net; 0 if absent)
    uint32 input_h, input_w                  (RGB input spatial resolution)
    uint32 depth_h, depth_w                  (Depth map spatial resolution)
    uint32 triplane_res                      (Triplane plane resolution R)
    uint32 triplane_channels                 (Triplane channels per plane C -> 3*C total)
    float  default_fov_deg                   (Default horizontal FoV in degrees, e.g. 60.0)
    float  depth_min                         (Minimum metric depth in meters, e.g. 0.2)
    float  depth_max                         (Maximum metric depth in meters, e.g. 8.0)
    float  depth_scale                       (Multiplier from network output to meters, e.g. 1.0)
    uint32 flags                             (bit 0: disparity output, bit 1: has_triplane)
    uint8  reserved[44]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
from pathlib import Path
from typing import Any

AWSP_MAGIC = 0x50535741  # "AWSP" little-endian
AWSP_VERSION = 1
AWSP_HEADER_SIZE = 128
AWSP_HEADER_FMT = "<IIQQQQIIIIIIffffI44s"
assert struct.calcsize(AWSP_HEADER_FMT) == AWSP_HEADER_SIZE

AWSP_FLAG_DISPARITY = 1 << 0
AWSP_FLAG_TRIPLANE = 1 << 1

DEFAULT_SPATIAL_LIB = "/opt/awzeal/out-bonsai/libawzeal_spatial.so"


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def pack_awsp_bundle(
    out_path: Path | str,
    depth_bytes: bytes,
    triplane_bytes: bytes | None = None,
    *,
    input_h: int = 256,
    input_w: int = 256,
    depth_h: int = 256,
    depth_w: int = 256,
    triplane_res: int = 64,
    triplane_channels: int = 16,
    default_fov_deg: float = 60.0,
    depth_min: float = 0.2,
    depth_max: float = 8.0,
    depth_scale: float = 1.0,
    is_disparity: bool = False,
) -> dict[str, Any]:
    """Pack serialized TensorRT `depth_net` (+ optional `triplane_net`) into an AWSP v1 bundle."""
    if not depth_bytes:
        raise ValueError("depth_bytes must be non-empty")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    has_tri = bool(triplane_bytes)
    cur = AWSP_HEADER_SIZE
    depth_off = _align128(cur)
    cur = depth_off + len(depth_bytes)

    if has_tri:
        tri_off = _align128(cur)
        tri_sz = len(triplane_bytes)  # type: ignore[arg-type]
        cur = tri_off + tri_sz
    else:
        tri_off = 0
        tri_sz = 0
        triplane_res = 0
        triplane_channels = 0

    flags = (AWSP_FLAG_DISPARITY if is_disparity else 0) | (AWSP_FLAG_TRIPLANE if has_tri else 0)

    hdr = struct.pack(
        AWSP_HEADER_FMT,
        AWSP_MAGIC,
        AWSP_VERSION,
        depth_off,
        len(depth_bytes),
        tri_off,
        tri_sz,
        int(input_h),
        int(input_w),
        int(depth_h),
        int(depth_w),
        int(triplane_res),
        int(triplane_channels),
        float(default_fov_deg),
        float(depth_min),
        float(depth_max),
        float(depth_scale),
        int(flags),
        b"\x00" * 44,
    )
    assert len(hdr) == AWSP_HEADER_SIZE

    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWSP_HEADER_SIZE
        if depth_off > pos:
            fp.write(b"\x00" * (depth_off - pos))
            pos = depth_off
        fp.write(depth_bytes)
        pos += len(depth_bytes)
        if has_tri and triplane_bytes:
            if tri_off > pos:
                fp.write(b"\x00" * (tri_off - pos))
                pos = tri_off
            fp.write(triplane_bytes)
            pos += len(triplane_bytes)
    os.replace(tmp, out_p)

    return {
        "ok": True,
        "path": str(out_p),
        "total_bytes": out_p.stat().st_size,
        "depth_offset": depth_off,
        "depth_size": len(depth_bytes),
        "triplane_offset": tri_off,
        "triplane_size": tri_sz,
        "input_h": int(input_h),
        "input_w": int(input_w),
        "depth_h": int(depth_h),
        "depth_w": int(depth_w),
        "triplane_res": int(triplane_res),
        "triplane_channels": int(triplane_channels),
        "flags": int(flags),
    }


def read_awsp_header(path: Path | str) -> dict[str, Any]:
    """Read and validate a 128-byte AWSP v1 bundle header."""
    p = Path(path)
    raw = p.read_bytes()[:AWSP_HEADER_SIZE]
    if len(raw) < AWSP_HEADER_SIZE:
        raise ValueError(f"AWSP file too short ({len(raw)} bytes): {p}")
    (
        magic,
        version,
        depth_off,
        depth_sz,
        tri_off,
        tri_sz,
        in_h,
        in_w,
        dh,
        dw,
        tres,
        tch,
        fov,
        dmin,
        dmax,
        dscale,
        flags,
        _res,
    ) = struct.unpack(AWSP_HEADER_FMT, raw)
    if magic != AWSP_MAGIC:
        raise ValueError(f"Invalid AWSP magic: 0x{magic:08x}")
    if version != AWSP_VERSION:
        raise ValueError(f"Unsupported AWSP version: {version}")
    return {
        "magic": magic,
        "version": version,
        "depth_offset": depth_off,
        "depth_size": depth_sz,
        "triplane_offset": tri_off,
        "triplane_size": tri_sz,
        "input_h": in_h,
        "input_w": in_w,
        "depth_h": dh,
        "depth_w": dw,
        "triplane_res": tres,
        "triplane_channels": tch,
        "default_fov_deg": fov,
        "depth_min": dmin,
        "depth_max": dmax,
        "depth_scale": dscale,
        "flags": flags,
        "has_triplane": bool(tri_sz > 0),
        "is_disparity": bool(flags & AWSP_FLAG_DISPARITY),
        "size_bytes": p.stat().st_size,
    }


def build_selftest_plan_native(
    out_path: Path | str,
    *,
    lib_path: Path | str = DEFAULT_SPATIAL_LIB,
    input_h: int = 256,
    input_w: int = 256,
    depth_h: int = 256,
    depth_w: int = 256,
    triplane_res: int = 64,
    triplane_channels: int = 16,
    fp16: bool = True,
) -> dict[str, Any]:
    """Compile a real GPU TensorRT 10.13 `sm_120` AWSP self-test bundle via `libawzeal_spatial.so`."""
    from awzeal_spatial_engine import _bind_spatial_lib

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lib = _bind_spatial_lib(lib_path)
    rc = lib.awzeal_spatial_build_selftest_plan(
        str(out_p).encode("utf-8"),
        int(input_h),
        int(input_w),
        int(depth_h),
        int(depth_w),
        int(triplane_res),
        int(triplane_channels),
        1 if fp16 else 0,
    )
    if rc != 0:
        raise RuntimeError(f"awzeal_spatial_build_selftest_plan failed (rc={rc})")
    hdr = read_awsp_header(out_p)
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
    ap = argparse.ArgumentParser(description="Export or pack TensorRT 10.13 Spatial AWSP v1 .plan bundle")
    ap.add_argument("--out", required=True, help="Output AWSP .plan path")
    ap.add_argument("--self-test-bundle", action="store_true", help="Compile real GPU TRT 10.13 2-engine AWSP bundle")
    ap.add_argument("--depth-onnx", default="", help="Path to depth_net ONNX model")
    ap.add_argument("--triplane-onnx", default="", help="Optional path to triplane_net ONNX model")
    ap.add_argument("--depth-plan", default="", help="Pre-built depth_net .plan file to pack")
    ap.add_argument("--triplane-plan", default="", help="Optional pre-built triplane_net .plan file to pack")
    ap.add_argument("--lib", default=DEFAULT_SPATIAL_LIB, help="Path to libawzeal_spatial.so")
    ap.add_argument("--input-h", type=int, default=256)
    ap.add_argument("--input-w", type=int, default=256)
    ap.add_argument("--depth-h", type=int, default=256)
    ap.add_argument("--depth-w", type=int, default=256)
    ap.add_argument("--triplane-res", type=int, default=64)
    ap.add_argument("--triplane-channels", type=int, default=16)
    ap.add_argument("--fov-deg", type=float, default=60.0)
    ap.add_argument("--depth-min", type=float, default=0.2)
    ap.add_argument("--depth-max", type=float, default=8.0)
    ap.add_argument("--depth-scale", type=float, default=1.0)
    ap.add_argument("--disparity", action="store_true")
    ap.add_argument("--no-fp16", action="store_true")
    args = ap.parse_args()

    out_plan = Path(args.out)
    if args.self_test_bundle:
        res = build_selftest_plan_native(
            out_plan,
            lib_path=args.lib,
            input_h=args.input_h,
            input_w=args.input_w,
            depth_h=args.depth_h,
            depth_w=args.depth_w,
            triplane_res=args.triplane_res,
            triplane_channels=args.triplane_channels,
            fp16=not args.no_fp16,
        )
    elif args.depth_plan:
        depth_b = Path(args.depth_plan).read_bytes()
        tri_b = Path(args.triplane_plan).read_bytes() if args.triplane_plan else None
        res = pack_awsp_bundle(
            out_plan,
            depth_b,
            tri_b,
            input_h=args.input_h,
            input_w=args.input_w,
            depth_h=args.depth_h,
            depth_w=args.depth_w,
            triplane_res=args.triplane_res,
            triplane_channels=args.triplane_channels,
            default_fov_deg=args.fov_deg,
            depth_min=args.depth_min,
            depth_max=args.depth_max,
            depth_scale=args.depth_scale,
            is_disparity=args.disparity,
        )
    elif args.depth_onnx:
        depth_b = _onnx_to_trt_plan(Path(args.depth_onnx), fp16=not args.no_fp16)
        tri_b = _onnx_to_trt_plan(Path(args.triplane_onnx), fp16=not args.no_fp16) if args.triplane_onnx else None
        res = pack_awsp_bundle(
            out_plan,
            depth_b,
            tri_b,
            input_h=args.input_h,
            input_w=args.input_w,
            depth_h=args.depth_h,
            depth_w=args.depth_w,
            triplane_res=args.triplane_res,
            triplane_channels=args.triplane_channels,
            default_fov_deg=args.fov_deg,
            depth_min=args.depth_min,
            depth_max=args.depth_max,
            depth_scale=args.depth_scale,
            is_disparity=args.disparity,
        )
    else:
        ap.error("Specify one of --self-test-bundle, --depth-plan, or --depth-onnx")
        return

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
