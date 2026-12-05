#!/usr/bin/env python3
"""export_worldengine_trt.py — Pack or build TensorRT 10.13 `"AWWE"` v1 128-byte
mmap bundles for `libawzeal_worldengine.so` (DarkMatter 3D 3-capsule collision &
robotics sim2real batched physics + TRT residual dynamics corrector).

AWWE v1 Header (128 bytes, little-endian):
    uint32 magic            = 0x45575741 ("AWWE")
    uint32 version          = 1
    uint64 encoder_offset,   encoder_size   (Engine 0: optional; 0 if unused)
    uint64 corrector_offset, corrector_size (Engine 1: residual dynamics corrector)
    uint32 max_envs         (e.g. 1024)
    uint32 bodies_per_env   (e.g. 3 for 3-capsule rig)
    uint32 state_dim        (bodies_per_env * 13)
    uint32 residual_dim     (bodies_per_env * 6)
    uint32 flags            (bit 0: fp16)
    uint32 substeps         (default 1)
    float  default_dt       (1/60)
    float  gravity_y        (-9.81)
    float  ground_y         (0.0)
    float  default_radius   (0.15)
    float  default_half_h   (0.25)
    float  default_restit   (0.50)
    float  default_friction (0.60)
    float  residual_scale   (0.02)
    uint8  reserved[32]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path
from typing import Any

from awzeal_worldengine_engine import (
    AWWE_HEADER_FMT,
    AWWE_HEADER_SIZE,
    AWWE_MAGIC,
    AWWE_VERSION,
    DEFAULT_WE_LIB,
    DEFAULT_WE_PLAN,
    _bind_we_lib,
)


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def pack_awwe_bundle(
    out_path: Path | str,
    *,
    corrector_bytes: bytes,
    encoder_bytes: bytes = b"",
    max_envs: int = 1024,
    bodies_per_env: int = 3,
    flags: int = 0,
    substeps: int = 1,
    default_dt: float = 1.0 / 60.0,
    gravity_y: float = -9.81,
    ground_y: float = 0.0,
    default_radius: float = 0.15,
    default_half_h: float = 0.25,
    default_restit: float = 0.50,
    default_friction: float = 0.60,
    residual_scale: float = 0.02,
) -> dict[str, Any]:
    """Pack serialized TensorRT engine blob(s) into an alignment-128 AWWE v1 bundle."""
    if not corrector_bytes:
        raise ValueError("corrector_bytes must be non-empty")
    if max_envs <= 0 or bodies_per_env <= 0 or bodies_per_env > 16:
        raise ValueError("max_envs must be > 0 and bodies_per_env in [1, 16]")

    state_dim = int(bodies_per_env) * 13
    residual_dim = int(bodies_per_env) * 6

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cur = AWWE_HEADER_SIZE
    enc_off = 0
    enc_sz = len(encoder_bytes)
    if enc_sz > 0:
        enc_off = _align128(cur)
        cur = enc_off + enc_sz

    corr_off = _align128(cur)
    corr_sz = len(corrector_bytes)
    total_sz = corr_off + corr_sz

    hdr = struct.pack(
        AWWE_HEADER_FMT,
        AWWE_MAGIC,
        AWWE_VERSION,
        enc_off,
        enc_sz,
        corr_off,
        corr_sz,
        int(max_envs),
        int(bodies_per_env),
        state_dim,
        residual_dim,
        int(flags),
        max(1, int(substeps)),
        float(default_dt),
        float(gravity_y),
        float(ground_y),
        float(default_radius),
        float(default_half_h),
        float(default_restit),
        float(default_friction),
        float(residual_scale),
        b"\x00" * 32,
    )
    assert len(hdr) == AWWE_HEADER_SIZE

    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWWE_HEADER_SIZE
        if enc_sz > 0:
            if enc_off > pos:
                fp.write(b"\x00" * (enc_off - pos))
                pos = enc_off
            fp.write(encoder_bytes)
            pos += enc_sz
        if corr_off > pos:
            fp.write(b"\x00" * (corr_off - pos))
            pos = corr_off
        fp.write(corrector_bytes)
        pos += corr_sz
        assert pos == total_sz
    os.replace(tmp, out_p)

    return {
        "ok": True,
        "path": str(out_p),
        "total_bytes": out_p.stat().st_size,
        "encoder_offset": enc_off,
        "encoder_size": enc_sz,
        "corrector_offset": corr_off,
        "corrector_size": corr_sz,
        "max_envs": int(max_envs),
        "bodies_per_env": int(bodies_per_env),
        "state_dim": state_dim,
        "residual_dim": residual_dim,
    }


def read_awwe_header(path: Path | str) -> dict[str, Any]:
    """Read and validate a 128-byte AWWE v1 bundle header."""
    p = Path(path)
    with open(p, "rb") as fp:
        raw = fp.read(AWWE_HEADER_SIZE)
    if len(raw) < AWWE_HEADER_SIZE:
        raise ValueError(f"AWWE file too short ({len(raw)} bytes): {p}")
    (
        magic,
        version,
        enc_off,
        enc_sz,
        corr_off,
        corr_sz,
        max_envs,
        bodies_per_env,
        state_dim,
        residual_dim,
        flags,
        substeps,
        default_dt,
        gravity_y,
        ground_y,
        default_radius,
        default_half_h,
        default_restit,
        default_friction,
        residual_scale,
        _res,
    ) = struct.unpack(AWWE_HEADER_FMT, raw)
    if magic != AWWE_MAGIC:
        raise ValueError(f"Invalid AWWE magic: 0x{magic:08x}")
    if version != AWWE_VERSION:
        raise ValueError(f"Unsupported AWWE version: {version}")
    return {
        "magic": magic,
        "version": version,
        "encoder_offset": enc_off,
        "encoder_size": enc_sz,
        "corrector_offset": corr_off,
        "corrector_size": corr_sz,
        "max_envs": max_envs,
        "bodies_per_env": bodies_per_env,
        "state_dim": state_dim,
        "residual_dim": residual_dim,
        "flags": flags,
        "fp16": bool(flags & 1),
        "substeps": substeps,
        "default_dt": round(default_dt, 6),
        "gravity_y": round(gravity_y, 4),
        "ground_y": round(ground_y, 4),
        "default_radius": round(default_radius, 4),
        "default_half_h": round(default_half_h, 4),
        "default_restit": round(default_restit, 4),
        "default_friction": round(default_friction, 4),
        "residual_scale": round(residual_scale, 4),
        "file_size": p.stat().st_size,
    }


def build_selftest_plan(
    out_path: Path | str,
    *,
    lib_path: Path | str = DEFAULT_WE_LIB,
    max_envs: int = 1024,
    bodies_per_env: int = 3,
    fp16: bool = False,
) -> dict[str, Any]:
    """Build a real GPU-compiled TensorRT 10.13 sm_120 AWWE v1 selftest bundle."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lib = _bind_we_lib(lib_path)
    rc = lib.awzeal_we_build_selftest_plan(
        str(out_p).encode("utf-8"),
        int(max_envs),
        int(bodies_per_env),
        1 if fp16 else 0,
    )
    if rc != 0:
        raise RuntimeError(f"awzeal_we_build_selftest_plan failed (rc={rc})")
    hdr = read_awwe_header(out_p)
    return {"ok": True, "path": str(out_p), "header": hdr}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build, pack, or inspect AWWE v1 TensorRT 10.13 World Engine bundles"
    )
    ap.add_argument("--selftest", action="store_true", help="Build native TRT 10.13 self-test AWWE bundle")
    ap.add_argument("--inspect", default="", help="Inspect an existing AWWE .plan header")
    ap.add_argument("--corrector-engine", default="", help="Path to serialized TRT corrector .engine to pack")
    ap.add_argument("--encoder-engine", default="", help="Optional path to serialized TRT encoder .engine to pack")
    ap.add_argument("--out", default=DEFAULT_WE_PLAN, help="Output AWWE .plan path")
    ap.add_argument("--lib", default=DEFAULT_WE_LIB, help="Path to libawzeal_worldengine.so")
    ap.add_argument("--max-envs", type=int, default=1024)
    ap.add_argument("--bodies-per-env", type=int, default=3)
    ap.add_argument("--fp16", action="store_true", default=False)
    args = ap.parse_args()

    if args.inspect:
        print(json.dumps(read_awwe_header(args.inspect), indent=2))
        return 0

    if args.selftest:
        res = build_selftest_plan(
            args.out,
            lib_path=args.lib,
            max_envs=args.max_envs,
            bodies_per_env=args.bodies_per_env,
            fp16=args.fp16,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.corrector_engine:
        corr_bytes = Path(args.corrector_engine).read_bytes()
        enc_bytes = Path(args.encoder_engine).read_bytes() if args.encoder_engine else b""
        res = pack_awwe_bundle(
            args.out,
            corrector_bytes=corr_bytes,
            encoder_bytes=enc_bytes,
            max_envs=args.max_envs,
            bodies_per_env=args.bodies_per_env,
            flags=1 if args.fp16 else 0,
        )
        print(json.dumps(res, indent=2))
        return 0

    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
