#!/usr/bin/env python3
"""export_bio_trt.py — Pack, build, or inspect TensorRT 10.13 `"AWBI"` v1
128-byte mmap bundles for `libawzeal_bio.so` (`aither-wear` Wear OS PPG/HRV/IMU,
webcam rPPG, and Wi-Fi CSI ambient presence & gesture sensing).

AWBI v1 Header (128 bytes, little-endian):
    uint32 magic           = 0x49425741 ("AWBI")
    uint32 version         = 1
    uint64 encoder_offset, encoder_size (Engine 0: optional; 0 if fused)
    uint64 fusion_offset,  fusion_size  (Engine 1: 1D-CNN/Transformer fusion)
    uint32 max_channels    (default 16: 2 PPG/rPPG + 6 IMU + 8 Wi-Fi CSI)
    uint32 window_len      (default 256 samples = 4s @ 64 Hz)
    uint32 fft_bins        (default 64)
    uint32 num_gestures    (default 6)
    uint32 modality_flags  (bitmask: 1=wear_ppg, 2=wear_imu, 4=rppg, 8=wifi_csi)
    uint32 flags           (bit 0: fp16)
    float  sample_rate_hz  (64.0)
    float  bp_low_hz       (0.70)
    float  bp_high_hz      (3.50)
    float  presence_thresh (0.50)
    float  norm_eps        (1e-4)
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

from awzeal_bio_engine import (
    AWBI_HEADER_FMT,
    AWBI_HEADER_SIZE,
    AWBI_MAGIC,
    AWBI_MAX_GESTURES,
    AWBI_MODALITY_ALL,
    AWBI_VERSION,
    DEFAULT_BIO_LIB,
    DEFAULT_BIO_PLAN,
    _bind_bio_lib,
    decode_modality_flags,
)


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def pack_awbi_bundle(
    out_path: Path | str,
    *,
    fusion_bytes: bytes,
    encoder_bytes: bytes = b"",
    max_channels: int = 16,
    window_len: int = 256,
    fft_bins: int = 64,
    num_gestures: int = 6,
    modality_flags: int = AWBI_MODALITY_ALL,
    flags: int = 0,
    sample_rate_hz: float = 64.0,
    bp_low_hz: float = 0.70,
    bp_high_hz: float = 3.50,
    presence_thresh: float = 0.50,
    norm_eps: float = 1e-4,
) -> dict[str, Any]:
    """Pack serialized TensorRT engine blob(s) into an alignment-128 AWBI v1 bundle."""
    if not fusion_bytes:
        raise ValueError("fusion_bytes must be non-empty")
    if max_channels <= 0 or window_len <= 0 or fft_bins <= 0:
        raise ValueError("max_channels, window_len, fft_bins must be positive")
    if num_gestures <= 0 or num_gestures > AWBI_MAX_GESTURES:
        raise ValueError(f"num_gestures must be in [1, {AWBI_MAX_GESTURES}], got {num_gestures}")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cur = AWBI_HEADER_SIZE
    enc_off = 0
    enc_sz = len(encoder_bytes)
    if enc_sz > 0:
        enc_off = _align128(cur)
        cur = enc_off + enc_sz

    fus_off = _align128(cur)
    fus_sz = len(fusion_bytes)
    total_sz = fus_off + fus_sz

    hdr = struct.pack(
        AWBI_HEADER_FMT,
        AWBI_MAGIC,
        AWBI_VERSION,
        enc_off,
        enc_sz,
        fus_off,
        fus_sz,
        int(max_channels),
        int(window_len),
        int(fft_bins),
        int(num_gestures),
        int(modality_flags),
        int(flags),
        float(sample_rate_hz),
        float(bp_low_hz),
        float(bp_high_hz),
        float(presence_thresh),
        float(norm_eps),
        b"\x00" * 44,
    )
    assert len(hdr) == AWBI_HEADER_SIZE

    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWBI_HEADER_SIZE
        if enc_sz > 0:
            if enc_off > pos:
                fp.write(b"\x00" * (enc_off - pos))
                pos = enc_off
            fp.write(encoder_bytes)
            pos += enc_sz
        if fus_off > pos:
            fp.write(b"\x00" * (fus_off - pos))
            pos = fus_off
        fp.write(fusion_bytes)
        pos += fus_sz
        assert pos == total_sz
    os.replace(tmp, out_p)

    return {
        "ok": True,
        "path": str(out_p),
        "total_bytes": out_p.stat().st_size,
        "encoder_offset": enc_off,
        "encoder_size": enc_sz,
        "fusion_offset": fus_off,
        "fusion_size": fus_sz,
        "max_channels": int(max_channels),
        "window_len": int(window_len),
        "fft_bins": int(fft_bins),
        "num_gestures": int(num_gestures),
        "modalities": decode_modality_flags(int(modality_flags)),
    }


def read_awbi_header(path: Path | str) -> dict[str, Any]:
    """Read and validate a 128-byte AWBI v1 bundle header."""
    p = Path(path)
    with open(p, "rb") as fp:
        raw = fp.read(AWBI_HEADER_SIZE)
    if len(raw) < AWBI_HEADER_SIZE:
        raise ValueError(f"AWBI file too short ({len(raw)} bytes): {p}")
    (
        magic,
        version,
        enc_off,
        enc_sz,
        fus_off,
        fus_sz,
        max_channels,
        window_len,
        fft_bins,
        num_gestures,
        modality_flags,
        flags,
        sample_rate_hz,
        bp_low_hz,
        bp_high_hz,
        presence_thresh,
        norm_eps,
        _res,
    ) = struct.unpack(AWBI_HEADER_FMT, raw)
    if magic != AWBI_MAGIC:
        raise ValueError(f"Invalid AWBI magic: 0x{magic:08x}")
    if version != AWBI_VERSION:
        raise ValueError(f"Unsupported AWBI version: {version}")
    return {
        "magic": magic,
        "version": version,
        "encoder_offset": enc_off,
        "encoder_size": enc_sz,
        "fusion_offset": fus_off,
        "fusion_size": fus_sz,
        "max_channels": max_channels,
        "window_len": window_len,
        "fft_bins": fft_bins,
        "num_gestures": num_gestures,
        "modality_flags": modality_flags,
        "modalities": decode_modality_flags(modality_flags),
        "flags": flags,
        "fp16": bool(flags & 1),
        "sample_rate_hz": round(sample_rate_hz, 3),
        "bp_low_hz": round(bp_low_hz, 3),
        "bp_high_hz": round(bp_high_hz, 3),
        "presence_thresh": round(presence_thresh, 3),
        "norm_eps": norm_eps,
        "file_size": p.stat().st_size,
    }


def build_selftest_plan(
    out_path: Path | str,
    *,
    lib_path: Path | str = DEFAULT_BIO_LIB,
    max_channels: int = 16,
    window_len: int = 256,
    fft_bins: int = 64,
    num_gestures: int = 6,
    sample_rate_hz: float = 64.0,
    modality_flags: int = AWBI_MODALITY_ALL,
    fp16: bool = False,
) -> dict[str, Any]:
    """Build a real GPU-compiled TensorRT 10.13 sm_120 AWBI v1 self-test bundle via libawzeal_bio.so."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lib = _bind_bio_lib(lib_path)
    rc = lib.awzeal_bio_build_selftest_plan(
        str(out_p).encode("utf-8"),
        int(max_channels),
        int(window_len),
        int(fft_bins),
        int(num_gestures),
        ctypes.c_float(sample_rate_hz),
        int(modality_flags),
        1 if fp16 else 0,
    )
    if rc != 0:
        raise RuntimeError(f"awzeal_bio_build_selftest_plan failed (rc={rc})")
    hdr = read_awbi_header(out_p)
    return {"ok": True, "path": str(out_p), "header": hdr}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build, pack, or inspect AWBI v1 TensorRT 10.13 biosignal bundles")
    ap.add_argument("--selftest", action="store_true", help="Build native TRT 10.13 self-test AWBI bundle")
    ap.add_argument("--inspect", default="", help="Inspect an existing AWBI .plan header")
    ap.add_argument("--fusion-engine", default="", help="Path to serialized TRT fusion .engine to pack")
    ap.add_argument("--encoder-engine", default="", help="Optional path to serialized TRT encoder .engine to pack")
    ap.add_argument("--out", default=DEFAULT_BIO_PLAN, help="Output AWBI .plan path")
    ap.add_argument("--lib", default=DEFAULT_BIO_LIB, help="Path to libawzeal_bio.so")
    ap.add_argument("--max-channels", type=int, default=16)
    ap.add_argument("--window-len", type=int, default=256)
    ap.add_argument("--fft-bins", type=int, default=64)
    ap.add_argument("--num-gestures", type=int, default=6)
    ap.add_argument("--sample-rate-hz", type=float, default=64.0)
    ap.add_argument("--modality-flags", type=int, default=AWBI_MODALITY_ALL)
    ap.add_argument("--fp16", action="store_true", default=False)
    args = ap.parse_args()

    if args.inspect:
        print(json.dumps(read_awbi_header(args.inspect), indent=2))
        return 0

    if args.selftest:
        res = build_selftest_plan(
            args.out,
            lib_path=args.lib,
            max_channels=args.max_channels,
            window_len=args.window_len,
            fft_bins=args.fft_bins,
            num_gestures=args.num_gestures,
            sample_rate_hz=args.sample_rate_hz,
            modality_flags=args.modality_flags,
            fp16=args.fp16,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.fusion_engine:
        fus_bytes = Path(args.fusion_engine).read_bytes()
        enc_bytes = Path(args.encoder_engine).read_bytes() if args.encoder_engine else b""
        res = pack_awbi_bundle(
            args.out,
            fusion_bytes=fus_bytes,
            encoder_bytes=enc_bytes,
            max_channels=args.max_channels,
            window_len=args.window_len,
            fft_bins=args.fft_bins,
            num_gestures=args.num_gestures,
            modality_flags=args.modality_flags,
            flags=1 if args.fp16 else 0,
            sample_rate_hz=args.sample_rate_hz,
        )
        print(json.dumps(res, indent=2))
        return 0

    ap.error("Specify one of --selftest, --fusion-engine, or --inspect")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
