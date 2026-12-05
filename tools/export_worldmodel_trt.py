#!/usr/bin/env python3
"""export_worldmodel_trt.py — Pack or build TensorRT 10.13 `"AWWM"` v1 128-byte
mmap bundles for `libawzeal_worldmodel.so` (JEPA / Dreamer / RSSM batched
latent world model transitions).

AWWM v1 Header (128 bytes, little-endian):
    uint32 magic             = 0x4D575741 ("AWWM")
    uint32 version           = 1
    uint64 encoder_offset,    encoder_size    (Engine 0: optional obs encoder)
    uint64 transition_offset, transition_size (Engine 1: batched dynamics engine)
    uint32 max_batch         (e.g. 1024 parallel imagined futures)
    uint32 latent_dim        (e.g. 64)
    uint32 action_dim        (e.g. 16)
    uint32 max_horizon       (e.g. 32)
    uint32 arch_flags        (0=generic, 1=jepa, 2=dreamer, 3=rssm)
    uint32 flags             (bit 0: fp16, bit 1: residual_z)
    float  gamma             (0.99)
    float  sigma_min         (1e-4)
    float  sigma_max         (10.0)
    float  latent_clip       (10.0)
    uint8  reserved[48]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path
from typing import Any

from awzeal_worldmodel_engine import (
    ARCH_NAMES,
    AWWM_ARCH_DREAMER,
    AWWM_ARCH_GENERIC,
    AWWM_ARCH_JEPA,
    AWWM_ARCH_RSSM,
    AWWM_FLAG_FP16,
    AWWM_FLAG_RESIDUAL_Z,
    AWWM_HEADER_FMT,
    AWWM_HEADER_SIZE,
    AWWM_MAGIC,
    AWWM_VERSION,
    DEFAULT_WM_LIB,
    _bind_wm_lib,
)

ARCH_NAME_TO_ID: dict[str, int] = {v: k for k, v in ARCH_NAMES.items()}


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def pack_awwm_bundle(
    out_path: Path | str,
    *,
    transition_bytes: bytes,
    encoder_bytes: bytes = b"",
    max_batch: int = 1024,
    latent_dim: int = 64,
    action_dim: int = 16,
    max_horizon: int = 32,
    arch_flags: int = AWWM_ARCH_JEPA,
    flags: int = AWWM_FLAG_RESIDUAL_Z,
    gamma: float = 0.99,
    sigma_min: float = 1e-4,
    sigma_max: float = 10.0,
    latent_clip: float = 10.0,
) -> dict[str, Any]:
    """Pack serialized TensorRT engine blob(s) into an alignment-128 AWWM v1 bundle."""
    if not transition_bytes:
        raise ValueError("transition_bytes must be non-empty")
    if max_batch <= 0 or latent_dim <= 0 or action_dim <= 0 or max_horizon <= 0:
        raise ValueError("max_batch, latent_dim, action_dim, max_horizon must be positive")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cur = AWWM_HEADER_SIZE
    enc_off = 0
    enc_sz = len(encoder_bytes)
    if enc_sz > 0:
        enc_off = _align128(cur)
        cur = enc_off + enc_sz

    tr_off = _align128(cur)
    tr_sz = len(transition_bytes)
    total_sz = tr_off + tr_sz

    hdr = struct.pack(
        AWWM_HEADER_FMT,
        AWWM_MAGIC,
        AWWM_VERSION,
        enc_off,
        enc_sz,
        tr_off,
        tr_sz,
        int(max_batch),
        int(latent_dim),
        int(action_dim),
        int(max_horizon),
        int(arch_flags),
        int(flags),
        float(gamma),
        float(sigma_min),
        float(sigma_max),
        float(latent_clip),
        b"\x00" * 48,
    )
    assert len(hdr) == AWWM_HEADER_SIZE

    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWWM_HEADER_SIZE
        if enc_sz > 0:
            if enc_off > pos:
                fp.write(b"\x00" * (enc_off - pos))
                pos = enc_off
            fp.write(encoder_bytes)
            pos += enc_sz
        if tr_off > pos:
            fp.write(b"\x00" * (tr_off - pos))
            pos = tr_off
        fp.write(transition_bytes)
        pos += tr_sz
        assert pos == total_sz
    os.replace(tmp, out_p)

    return {
        "ok": True,
        "path": str(out_p),
        "total_bytes": out_p.stat().st_size,
        "encoder_offset": enc_off,
        "encoder_size": enc_sz,
        "transition_offset": tr_off,
        "transition_size": tr_sz,
        "max_batch": int(max_batch),
        "latent_dim": int(latent_dim),
        "action_dim": int(action_dim),
        "max_horizon": int(max_horizon),
        "arch": ARCH_NAMES.get(int(arch_flags), f"arch_{arch_flags}"),
    }


def read_awwm_header(path: Path | str) -> dict[str, Any]:
    """Read and validate a 128-byte AWWM v1 bundle header."""
    p = Path(path)
    with open(p, "rb") as fp:
        raw = fp.read(AWWM_HEADER_SIZE)
    if len(raw) < AWWM_HEADER_SIZE:
        raise ValueError(f"AWWM file too short ({len(raw)} bytes): {p}")
    (
        magic,
        version,
        enc_off,
        enc_sz,
        tr_off,
        tr_sz,
        max_batch,
        latent_dim,
        action_dim,
        max_horizon,
        arch_flags,
        flags,
        gamma,
        sigma_min,
        sigma_max,
        latent_clip,
        _res,
    ) = struct.unpack(AWWM_HEADER_FMT, raw)
    if magic != AWWM_MAGIC:
        raise ValueError(f"Invalid AWWM magic: 0x{magic:08x}")
    if version != AWWM_VERSION:
        raise ValueError(f"Unsupported AWWM version: {version}")
    return {
        "magic": magic,
        "version": version,
        "encoder_offset": enc_off,
        "encoder_size": enc_sz,
        "transition_offset": tr_off,
        "transition_size": tr_sz,
        "max_batch": max_batch,
        "latent_dim": latent_dim,
        "action_dim": action_dim,
        "max_horizon": max_horizon,
        "arch_flags": arch_flags,
        "arch": ARCH_NAMES.get(arch_flags, f"arch_{arch_flags}"),
        "flags": flags,
        "fp16": bool(flags & AWWM_FLAG_FP16),
        "residual_z": bool(flags & AWWM_FLAG_RESIDUAL_Z),
        "gamma": round(gamma, 4),
        "sigma_min": sigma_min,
        "sigma_max": sigma_max,
        "latent_clip": latent_clip,
        "file_size": p.stat().st_size,
    }


def build_selftest_plan(
    out_path: Path | str,
    *,
    lib_path: Path | str = DEFAULT_WM_LIB,
    max_batch: int = 1024,
    latent_dim: int = 64,
    action_dim: int = 16,
    max_horizon: int = 32,
    arch_flags: int = AWWM_ARCH_JEPA,
    fp16: bool = False,
) -> dict[str, Any]:
    """Build a real GPU-compiled TensorRT 10.13 sm_120 AWWM v1 self-test bundle via libawzeal_worldmodel.so."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lib = _bind_wm_lib(lib_path)
    rc = lib.awzeal_wm_build_selftest_plan(
        str(out_p).encode("utf-8"),
        int(max_batch),
        int(latent_dim),
        int(action_dim),
        int(max_horizon),
        int(arch_flags),
        1 if fp16 else 0,
    )
    if rc != 0:
        raise RuntimeError(f"awzeal_wm_build_selftest_plan failed (rc={rc})")
    hdr = read_awwm_header(out_p)
    return {"ok": True, "path": str(out_p), "header": hdr}


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build, pack, or inspect AWWM v1 TensorRT 10.13 batched latent world model bundles"
    )
    ap.add_argument("--selftest", action="store_true", help="Build native TRT 10.13 self-test AWWM bundle")
    ap.add_argument("--inspect", default="", help="Inspect an existing AWWM .plan header")
    ap.add_argument("--transition-engine", default="", help="Path to serialized TRT transition .engine to pack")
    ap.add_argument("--encoder-engine", default="", help="Optional path to serialized TRT encoder .engine to pack")
    ap.add_argument("--out", default="/opt/awzeal/out-bonsai/wm-selftest-sm120.plan", help="Output AWWM .plan path")
    ap.add_argument("--lib", default=DEFAULT_WM_LIB, help="Path to libawzeal_worldmodel.so")
    ap.add_argument("--max-batch", type=int, default=1024)
    ap.add_argument("--latent-dim", type=int, default=64)
    ap.add_argument("--action-dim", type=int, default=16)
    ap.add_argument("--max-horizon", type=int, default=32)
    ap.add_argument(
        "--arch",
        choices=sorted(ARCH_NAME_TO_ID.keys()),
        default="jepa",
        help="World model architecture family",
    )
    ap.add_argument("--fp16", action="store_true", default=False)
    ap.add_argument("--gamma", type=float, default=0.99)
    args = ap.parse_args()

    if args.inspect:
        print(json.dumps(read_awwm_header(args.inspect), indent=2))
        return 0

    arch_id = ARCH_NAME_TO_ID[args.arch]

    if args.selftest:
        res = build_selftest_plan(
            args.out,
            lib_path=args.lib,
            max_batch=args.max_batch,
            latent_dim=args.latent_dim,
            action_dim=args.action_dim,
            max_horizon=args.max_horizon,
            arch_flags=arch_id,
            fp16=args.fp16,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.transition_engine:
        tr_bytes = Path(args.transition_engine).read_bytes()
        enc_bytes = Path(args.encoder_engine).read_bytes() if args.encoder_engine else b""
        flags = AWWM_FLAG_RESIDUAL_Z | (AWWM_FLAG_FP16 if args.fp16 else 0)
        res = pack_awwm_bundle(
            args.out,
            transition_bytes=tr_bytes,
            encoder_bytes=enc_bytes,
            max_batch=args.max_batch,
            latent_dim=args.latent_dim,
            action_dim=args.action_dim,
            max_horizon=args.max_horizon,
            arch_flags=arch_id,
            flags=flags,
            gamma=args.gamma,
        )
        print(json.dumps(res, indent=2))
        return 0

    ap.error("Specify one of --selftest, --transition-engine, or --inspect")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
