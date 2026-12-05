#!/usr/bin/env python3
"""export_ts_trt.py — Pack or build TensorRT 10.13 `"AWTS"` v1 128-byte mmap
bundles for `libawzeal_ts.so` (host telemetry thermal/power/VRAM, Finance market
ticks, and robotics IMU streams).

AWTS v1 Header (128 bytes, little-endian):
    uint32 magic             = 0x53545741 ("AWTS")
    uint32 version           = 1
    uint64 encoder_offset,    encoder_size    (Engine 0: optional; 0 if fused)
    uint64 forecaster_offset, forecaster_size (Engine 1: quantile forecaster)
    uint32 max_channels      (e.g. 16)
    uint32 context_len       (e.g. 128)
    uint32 horizon_len       (e.g. 32)
    uint32 num_quantiles     (3: [p10, p50, p90])
    uint32 domain_flags      (0=generic, 1=telemetry, 2=finance, 3=robotics_imu)
    uint32 flags             (bit 0: fp16)
    float  q_levels[3]       ({0.10, 0.50, 0.90})
    float  anomaly_z_thresh  (3.5)
    float  norm_eps          (1e-5)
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

from awzeal_ts_engine import (
    AWTS_DOMAIN_TELEMETRY,
    AWTS_DOMAIN_GENERIC,
    AWTS_DOMAIN_FINANCE,
    AWTS_DOMAIN_ROBOTICS_IMU,
    AWTS_HEADER_FMT,
    AWTS_HEADER_SIZE,
    AWTS_MAGIC,
    AWTS_VERSION,
    DEFAULT_TS_LIB,
    DOMAIN_NAMES,
    _bind_ts_lib,
)

DOMAIN_NAME_TO_ID: dict[str, int] = {v: k for k, v in DOMAIN_NAMES.items()}


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def pack_awts_bundle(
    out_path: Path | str,
    *,
    forecaster_bytes: bytes,
    encoder_bytes: bytes = b"",
    max_channels: int = 16,
    context_len: int = 128,
    horizon_len: int = 32,
    num_quantiles: int = 3,
    domain_flags: int = AWTS_DOMAIN_GENERIC,
    flags: int = 0,
    q_levels: tuple[float, float, float] = (0.10, 0.50, 0.90),
    anomaly_z_thresh: float = 3.5,
    norm_eps: float = 1e-5,
) -> dict[str, Any]:
    """Pack serialized TensorRT engine blob(s) into an alignment-128 AWTS v1 bundle."""
    if not forecaster_bytes:
        raise ValueError("forecaster_bytes must be non-empty")
    if num_quantiles != 3:
        raise ValueError(f"AWTS v1 requires num_quantiles=3 ([p10, p50, p90]), got {num_quantiles}")
    if max_channels <= 0 or context_len <= 0 or horizon_len <= 0:
        raise ValueError("max_channels, context_len, horizon_len must be positive")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cur = AWTS_HEADER_SIZE
    enc_off = 0
    enc_sz = len(encoder_bytes)
    if enc_sz > 0:
        enc_off = _align128(cur)
        cur = enc_off + enc_sz

    fc_off = _align128(cur)
    fc_sz = len(forecaster_bytes)
    total_sz = fc_off + fc_sz

    hdr = struct.pack(
        AWTS_HEADER_FMT,
        AWTS_MAGIC,
        AWTS_VERSION,
        enc_off,
        enc_sz,
        fc_off,
        fc_sz,
        int(max_channels),
        int(context_len),
        int(horizon_len),
        int(num_quantiles),
        int(domain_flags),
        int(flags),
        float(q_levels[0]),
        float(q_levels[1]),
        float(q_levels[2]),
        float(anomaly_z_thresh),
        float(norm_eps),
        b"\x00" * 44,
    )
    assert len(hdr) == AWTS_HEADER_SIZE

    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWTS_HEADER_SIZE
        if enc_sz > 0:
            if enc_off > pos:
                fp.write(b"\x00" * (enc_off - pos))
                pos = enc_off
            fp.write(encoder_bytes)
            pos += enc_sz
        if fc_off > pos:
            fp.write(b"\x00" * (fc_off - pos))
            pos = fc_off
        fp.write(forecaster_bytes)
        pos += fc_sz
        assert pos == total_sz
    os.replace(tmp, out_p)

    return {
        "ok": True,
        "path": str(out_p),
        "total_bytes": out_p.stat().st_size,
        "encoder_offset": enc_off,
        "encoder_size": enc_sz,
        "forecaster_offset": fc_off,
        "forecaster_size": fc_sz,
        "max_channels": int(max_channels),
        "context_len": int(context_len),
        "horizon_len": int(horizon_len),
        "domain": DOMAIN_NAMES.get(int(domain_flags), f"domain_{domain_flags}"),
    }


def read_awts_header(path: Path | str) -> dict[str, Any]:
    """Read and validate a 128-byte AWTS v1 bundle header."""
    p = Path(path)
    with open(p, "rb") as fp:
        raw = fp.read(AWTS_HEADER_SIZE)
    if len(raw) < AWTS_HEADER_SIZE:
        raise ValueError(f"AWTS file too short ({len(raw)} bytes): {p}")
    (
        magic,
        version,
        enc_off,
        enc_sz,
        fc_off,
        fc_sz,
        max_channels,
        context_len,
        horizon_len,
        num_quantiles,
        domain_flags,
        flags,
        q0,
        q1,
        q2,
        anomaly_z_thresh,
        norm_eps,
        _res,
    ) = struct.unpack(AWTS_HEADER_FMT, raw)
    if magic != AWTS_MAGIC:
        raise ValueError(f"Invalid AWTS magic: 0x{magic:08x}")
    if version != AWTS_VERSION:
        raise ValueError(f"Unsupported AWTS version: {version}")
    return {
        "magic": magic,
        "version": version,
        "encoder_offset": enc_off,
        "encoder_size": enc_sz,
        "forecaster_offset": fc_off,
        "forecaster_size": fc_sz,
        "max_channels": max_channels,
        "context_len": context_len,
        "horizon_len": horizon_len,
        "num_quantiles": num_quantiles,
        "domain_flags": domain_flags,
        "domain": DOMAIN_NAMES.get(domain_flags, f"domain_{domain_flags}"),
        "flags": flags,
        "fp16": bool(flags & 1),
        "q_levels": [round(q0, 4), round(q1, 4), round(q2, 4)],
        "anomaly_z_thresh": round(anomaly_z_thresh, 4),
        "norm_eps": norm_eps,
        "file_size": p.stat().st_size,
    }


def build_selftest_plan(
    out_path: Path | str,
    *,
    lib_path: Path | str = DEFAULT_TS_LIB,
    max_channels: int = 16,
    context_len: int = 128,
    horizon_len: int = 32,
    domain_flags: int = AWTS_DOMAIN_TELEMETRY,
    fp16: bool = False,
) -> dict[str, Any]:
    """Build a real GPU-compiled TensorRT 10.13 sm_120 AWTS v1 self-test bundle via libawzeal_ts.so."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lib = _bind_ts_lib(lib_path)
    rc = lib.awzeal_ts_build_selftest_plan(
        str(out_p).encode("utf-8"),
        int(max_channels),
        int(context_len),
        int(horizon_len),
        int(domain_flags),
        1 if fp16 else 0,
    )
    if rc != 0:
        raise RuntimeError(f"awzeal_ts_build_selftest_plan failed (rc={rc})")
    hdr = read_awts_header(out_p)
    return {"ok": True, "path": str(out_p), "header": hdr}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build, pack, or inspect AWTS v1 TensorRT 10.13 time-series bundles")
    ap.add_argument("--selftest", action="store_true", help="Build native TRT 10.13 self-test AWTS bundle")
    ap.add_argument("--inspect", default="", help="Inspect an existing AWTS .plan header")
    ap.add_argument("--forecaster-engine", default="", help="Path to serialized TRT forecaster .engine to pack")
    ap.add_argument("--encoder-engine", default="", help="Optional path to serialized TRT encoder .engine to pack")
    ap.add_argument("--out", default="/opt/awzeal/out-bonsai/ts-selftest-sm120.plan", help="Output AWTS .plan path")
    ap.add_argument("--lib", default=DEFAULT_TS_LIB, help="Path to libawzeal_ts.so")
    ap.add_argument("--max-channels", type=int, default=16)
    ap.add_argument("--context-len", type=int, default=128)
    ap.add_argument("--horizon-len", type=int, default=32)
    ap.add_argument(
        "--domain",
        choices=sorted(DOMAIN_NAME_TO_ID.keys()),
        default="telemetry",
        help="Cyber-physical domain profile",
    )
    ap.add_argument("--fp16", action="store_true", default=False)
    ap.add_argument("--anomaly-z-thresh", type=float, default=3.5)
    args = ap.parse_args()

    if args.inspect:
        print(json.dumps(read_awts_header(args.inspect), indent=2))
        return 0

    domain_id = DOMAIN_NAME_TO_ID[args.domain]

    if args.selftest:
        res = build_selftest_plan(
            args.out,
            lib_path=args.lib,
            max_channels=args.max_channels,
            context_len=args.context_len,
            horizon_len=args.horizon_len,
            domain_flags=domain_id,
            fp16=args.fp16,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.forecaster_engine:
        fc_bytes = Path(args.forecaster_engine).read_bytes()
        enc_bytes = Path(args.encoder_engine).read_bytes() if args.encoder_engine else b""
        res = pack_awts_bundle(
            args.out,
            forecaster_bytes=fc_bytes,
            encoder_bytes=enc_bytes,
            max_channels=args.max_channels,
            context_len=args.context_len,
            horizon_len=args.horizon_len,
            domain_flags=domain_id,
            flags=1 if args.fp16 else 0,
            anomaly_z_thresh=args.anomaly_z_thresh,
        )
        print(json.dumps(res, indent=2))
        return 0

    ap.error("Specify one of --selftest, --forecaster-engine, or --inspect")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
