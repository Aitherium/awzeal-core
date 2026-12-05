#!/usr/bin/env python3
"""export_act_trt.py — Pack or build TensorRT 10.13 `"AWAT"` v1 128-byte mmap
bundles for `libawzeal_act.so` (Action-Chunking / Diffusion Policy VLA motor head
at 50-100 Hz for MuJoCo/sim2real robotics and `ps5-bridge` game control).

AWAT v1 Header (128 bytes, little-endian; "AWAC" is reserved by ACE-Step):
    uint32 magic           = 0x54415741 ("AWAT")
    uint32 version         = 1
    uint64 encoder_offset, encoder_size  (Engine 0: optional; 0 if fused)
    uint64 decoder_offset, decoder_size  (Engine 1: action-chunk policy decoder)
    uint32 proprio_dim     (e.g. 14)
    uint32 vision_dim      (e.g. 128)
    uint32 fused_dim       (e.g. 128)
    uint32 chunk_len       (e.g. 16)
    uint32 action_dim      (e.g. 7 or 12)
    uint32 domain_flags    (0=generic, 1=mujoco, 2=ps5_bridge, 3=humanoid)
    uint32 flags           (bit 0: fp16)
    float  control_hz      (50.0 - 100.0 Hz)
    float  max_action      (default symmetric position/action bound)
    float  max_velocity    (default max |da/dt| units/sec)
    float  max_torque      (default max |dv/dt| torque/accel units/sec^2)
    uint8  reserved[44]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path
from typing import Any

from awzeal_act_engine import (
    AWAT_DOMAIN_GENERIC,
    AWAT_DOMAIN_HUMANOID,
    AWAT_DOMAIN_MUJOCO,
    AWAT_DOMAIN_PS5_BRIDGE,
    AWAT_HEADER_FMT,
    AWAT_HEADER_SIZE,
    AWAT_MAGIC,
    AWAT_VERSION,
    DEFAULT_ACT_LIB,
    DOMAIN_NAMES,
    _bind_act_lib,
)

DOMAIN_NAME_TO_ID: dict[str, int] = {v: k for k, v in DOMAIN_NAMES.items()}


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def pack_awat_bundle(
    out_path: Path | str,
    *,
    decoder_bytes: bytes,
    encoder_bytes: bytes = b"",
    proprio_dim: int = 14,
    vision_dim: int = 128,
    fused_dim: int = 128,
    chunk_len: int = 16,
    action_dim: int = 7,
    domain_flags: int = AWAT_DOMAIN_MUJOCO,
    flags: int = 0,
    control_hz: float = 50.0,
    max_action: float = 1.0,
    max_velocity: float = 2.5,
    max_torque: float = 10.0,
) -> dict[str, Any]:
    """Pack serialized TensorRT engine blob(s) into an alignment-128 AWAT v1 bundle."""
    if not decoder_bytes:
        raise ValueError("decoder_bytes must be non-empty")
    if fused_dim <= 0 or chunk_len <= 0 or action_dim <= 0:
        raise ValueError("fused_dim, chunk_len, action_dim must be positive")
    if proprio_dim <= 0 and vision_dim <= 0:
        raise ValueError("At least one of proprio_dim or vision_dim must be positive")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cur = AWAT_HEADER_SIZE
    enc_off = 0
    enc_sz = len(encoder_bytes)
    if enc_sz > 0:
        enc_off = _align128(cur)
        cur = enc_off + enc_sz

    dec_off = _align128(cur)
    dec_sz = len(decoder_bytes)
    total_sz = dec_off + dec_sz

    hdr = struct.pack(
        AWAT_HEADER_FMT,
        AWAT_MAGIC,
        AWAT_VERSION,
        enc_off,
        enc_sz,
        dec_off,
        dec_sz,
        int(proprio_dim),
        int(vision_dim),
        int(fused_dim),
        int(chunk_len),
        int(action_dim),
        int(domain_flags),
        int(flags),
        float(control_hz),
        float(max_action),
        float(max_velocity),
        float(max_torque),
        b"\x00" * 44,
    )
    assert len(hdr) == AWAT_HEADER_SIZE

    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWAT_HEADER_SIZE
        if enc_sz > 0:
            if enc_off > pos:
                fp.write(b"\x00" * (enc_off - pos))
                pos = enc_off
            fp.write(encoder_bytes)
            pos += enc_sz
        if dec_off > pos:
            fp.write(b"\x00" * (dec_off - pos))
            pos = dec_off
        fp.write(decoder_bytes)
        pos += dec_sz
        assert pos == total_sz
    os.replace(tmp, out_p)

    return {
        "ok": True,
        "path": str(out_p),
        "total_bytes": out_p.stat().st_size,
        "encoder_offset": enc_off,
        "encoder_size": enc_sz,
        "decoder_offset": dec_off,
        "decoder_size": dec_sz,
        "proprio_dim": int(proprio_dim),
        "vision_dim": int(vision_dim),
        "fused_dim": int(fused_dim),
        "chunk_len": int(chunk_len),
        "action_dim": int(action_dim),
        "control_hz": float(control_hz),
        "domain": DOMAIN_NAMES.get(int(domain_flags), f"domain_{domain_flags}"),
    }


def read_awat_header(path: Path | str) -> dict[str, Any]:
    """Read and validate a 128-byte AWAT v1 bundle header."""
    p = Path(path)
    with open(p, "rb") as fp:
        raw = fp.read(AWAT_HEADER_SIZE)
    if len(raw) < AWAT_HEADER_SIZE:
        raise ValueError(f"AWAT file too short ({len(raw)} bytes): {p}")
    (
        magic,
        version,
        enc_off,
        enc_sz,
        dec_off,
        dec_sz,
        proprio_dim,
        vision_dim,
        fused_dim,
        chunk_len,
        action_dim,
        domain_flags,
        flags,
        control_hz,
        max_action,
        max_velocity,
        max_torque,
        _res,
    ) = struct.unpack(AWAT_HEADER_FMT, raw)
    if magic != AWAT_MAGIC:
        raise ValueError(f"Invalid AWAT magic: 0x{magic:08x}")
    if version != AWAT_VERSION:
        raise ValueError(f"Unsupported AWAT version: {version}")
    return {
        "magic": magic,
        "version": version,
        "encoder_offset": enc_off,
        "encoder_size": enc_sz,
        "decoder_offset": dec_off,
        "decoder_size": dec_sz,
        "proprio_dim": proprio_dim,
        "vision_dim": vision_dim,
        "fused_dim": fused_dim,
        "chunk_len": chunk_len,
        "action_dim": action_dim,
        "domain_flags": domain_flags,
        "domain": DOMAIN_NAMES.get(domain_flags, f"domain_{domain_flags}"),
        "flags": flags,
        "fp16": bool(flags & 1),
        "control_hz": round(control_hz, 3),
        "max_action": round(max_action, 4),
        "max_velocity": round(max_velocity, 4),
        "max_torque": round(max_torque, 4),
        "file_size": p.stat().st_size,
    }


def build_selftest_plan(
    out_path: Path | str,
    *,
    lib_path: Path | str = DEFAULT_ACT_LIB,
    proprio_dim: int = 14,
    vision_dim: int = 128,
    fused_dim: int = 128,
    chunk_len: int = 16,
    action_dim: int = 7,
    domain_flags: int = AWAT_DOMAIN_MUJOCO,
    control_hz: float = 100.0,
    fp16: bool = False,
) -> dict[str, Any]:
    """Build a real GPU-compiled TensorRT 10.13 sm_120 AWAT v1 self-test bundle via libawzeal_act.so."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lib = _bind_act_lib(lib_path)
    rc = lib.awzeal_act_build_selftest_plan(
        str(out_p).encode("utf-8"),
        int(proprio_dim),
        int(vision_dim),
        int(fused_dim),
        int(chunk_len),
        int(action_dim),
        int(domain_flags),
        float(control_hz),
        1 if fp16 else 0,
    )
    if rc != 0:
        raise RuntimeError(f"awzeal_act_build_selftest_plan failed (rc={rc})")
    hdr = read_awat_header(out_p)
    return {"ok": True, "path": str(out_p), "header": hdr}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build, pack, or inspect AWAT v1 TensorRT 10.13 motor policy bundles")
    ap.add_argument("--selftest", action="store_true", help="Build native TRT 10.13 self-test AWAT bundle")
    ap.add_argument("--inspect", default="", help="Inspect an existing AWAT .plan header")
    ap.add_argument("--decoder-engine", default="", help="Path to serialized TRT action-chunk decoder .engine to pack")
    ap.add_argument("--encoder-engine", default="", help="Optional path to serialized TRT obs encoder .engine to pack")
    ap.add_argument("--out", default="/opt/awzeal/out-bonsai/act-selftest-sm120.plan", help="Output AWAT .plan path")
    ap.add_argument("--lib", default=DEFAULT_ACT_LIB, help="Path to libawzeal_act.so")
    ap.add_argument("--proprio-dim", type=int, default=14)
    ap.add_argument("--vision-dim", type=int, default=128)
    ap.add_argument("--fused-dim", type=int, default=128)
    ap.add_argument("--chunk-len", type=int, default=16)
    ap.add_argument("--action-dim", type=int, default=7)
    ap.add_argument(
        "--domain",
        choices=sorted(DOMAIN_NAME_TO_ID.keys()),
        default="mujoco",
        help="Control domain profile",
    )
    ap.add_argument("--hz", type=float, default=100.0, help="Nominal control loop rate (50-100 Hz)")
    ap.add_argument("--max-action", type=float, default=1.0)
    ap.add_argument("--max-velocity", type=float, default=2.5)
    ap.add_argument("--max-torque", type=float, default=10.0)
    ap.add_argument("--fp16", action="store_true", default=False)
    args = ap.parse_args()

    if args.inspect:
        print(json.dumps(read_awat_header(args.inspect), indent=2))
        return 0

    domain_id = DOMAIN_NAME_TO_ID[args.domain]

    if args.selftest:
        res = build_selftest_plan(
            args.out,
            lib_path=args.lib,
            proprio_dim=args.proprio_dim,
            vision_dim=args.vision_dim,
            fused_dim=args.fused_dim,
            chunk_len=args.chunk_len,
            action_dim=args.action_dim,
            domain_flags=domain_id,
            control_hz=args.hz,
            fp16=args.fp16,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.decoder_engine:
        dec_bytes = Path(args.decoder_engine).read_bytes()
        enc_bytes = Path(args.encoder_engine).read_bytes() if args.encoder_engine else b""
        res = pack_awat_bundle(
            args.out,
            decoder_bytes=dec_bytes,
            encoder_bytes=enc_bytes,
            proprio_dim=args.proprio_dim,
            vision_dim=args.vision_dim,
            fused_dim=args.fused_dim,
            chunk_len=args.chunk_len,
            action_dim=args.action_dim,
            domain_flags=domain_id,
            flags=1 if args.fp16 else 0,
            control_hz=args.hz,
            max_action=args.max_action,
            max_velocity=args.max_velocity,
            max_torque=args.max_torque,
        )
        print(json.dumps(res, indent=2))
        return 0

    ap.error("Specify one of --selftest, --decoder-engine, or --inspect")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
