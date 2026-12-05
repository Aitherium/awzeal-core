#!/usr/bin/env python3
"""export_a2f_trt.py — Pack or build TensorRT 10.13 `"AWAF"` v1 128-byte mmap
bundles for `libawzeal_a2f.so` (Audio-to-52-ARKit Blendshapes + 2-Axis Gaze +
6-Emotion facial animation).

AWAF v1 Header (128 bytes, little-endian):
    uint32 magic           = 0x46415741 ("AWAF")
    uint32 version         = 1
    uint64 encoder_offset,  encoder_size  (Engine 0: optional; 0 if fused)
    uint64 decoder_offset,  decoder_size  (Engine 1: 52-ARKit+2-gaze+6-emotion decoder)
    uint32 sample_rate     (e.g. 16000)
    uint32 fps             (e.g. 30 or 60)
    uint32 n_mels          (e.g. 64)
    uint32 n_features      (e.g. 68 = n_mels + 4)
    uint32 max_frames      (e.g. 600)
    uint32 num_blendshapes (52 ARKit)
    uint32 num_gaze        (2: yaw, pitch)
    uint32 num_emotions    (6)
    uint32 flags           (bit 0: fp16)
    float  ema_alpha       (default 0.35)
    float  noise_floor_db  (default -60.0)
    uint8  reserved[44]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path
from typing import Any

from awzeal_a2f_engine import (
    A2F_NUM_ARKIT,
    A2F_NUM_EMOTION,
    A2F_NUM_GAZE,
    AWAF_HEADER_FMT,
    AWAF_HEADER_SIZE,
    AWAF_MAGIC,
    AWAF_VERSION,
    DEFAULT_A2F_LIB,
    _bind_a2f_lib,
)


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def pack_awaf_bundle(
    out_path: Path | str,
    *,
    decoder_bytes: bytes,
    encoder_bytes: bytes = b"",
    sample_rate: int = 16000,
    fps: int = 30,
    n_mels: int = 64,
    n_features: int = 68,
    max_frames: int = 600,
    num_blendshapes: int = A2F_NUM_ARKIT,
    num_gaze: int = A2F_NUM_GAZE,
    num_emotions: int = A2F_NUM_EMOTION,
    flags: int = 0,
    ema_alpha: float = 0.35,
    noise_floor_db: float = -60.0,
) -> dict[str, Any]:
    """Pack serialized TensorRT engine blob(s) into an alignment-128 AWAF v1 bundle."""
    if not decoder_bytes:
        raise ValueError("decoder_bytes must be non-empty")
    if num_blendshapes != A2F_NUM_ARKIT or num_gaze != A2F_NUM_GAZE or num_emotions != A2F_NUM_EMOTION:
        raise ValueError("AWAF v1 requires 52 ARKit blendshapes, 2 gaze axes, and 6 emotions")
    if sample_rate <= 0 or fps <= 0 or n_mels <= 0 or n_features < n_mels or max_frames <= 0:
        raise ValueError("Invalid audio/feature geometry parameters")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cur = AWAF_HEADER_SIZE
    enc_off = 0
    enc_sz = len(encoder_bytes)
    if enc_sz > 0:
        enc_off = _align128(cur)
        cur = enc_off + enc_sz

    dec_off = _align128(cur)
    dec_sz = len(decoder_bytes)
    total_sz = dec_off + dec_sz

    hdr = struct.pack(
        AWAF_HEADER_FMT,
        AWAF_MAGIC,
        AWAF_VERSION,
        enc_off,
        enc_sz,
        dec_off,
        dec_sz,
        int(sample_rate),
        int(fps),
        int(n_mels),
        int(n_features),
        int(max_frames),
        int(num_blendshapes),
        int(num_gaze),
        int(num_emotions),
        int(flags),
        float(ema_alpha),
        float(noise_floor_db),
        b"\x00" * 44,
    )
    assert len(hdr) == AWAF_HEADER_SIZE

    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWAF_HEADER_SIZE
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
        "sample_rate": int(sample_rate),
        "fps": int(fps),
        "n_mels": int(n_mels),
        "n_features": int(n_features),
        "max_frames": int(max_frames),
    }


def read_awaf_header(path: Path | str) -> dict[str, Any]:
    """Read and validate a 128-byte AWAF v1 bundle header."""
    p = Path(path)
    with open(p, "rb") as fp:
        raw = fp.read(AWAF_HEADER_SIZE)
    if len(raw) < AWAF_HEADER_SIZE:
        raise ValueError(f"AWAF file too short ({len(raw)} bytes): {p}")
    (
        magic,
        version,
        enc_off,
        enc_sz,
        dec_off,
        dec_sz,
        sample_rate,
        fps,
        n_mels,
        n_features,
        max_frames,
        num_blendshapes,
        num_gaze,
        num_emotions,
        flags,
        ema_alpha,
        noise_floor_db,
        _res,
    ) = struct.unpack(AWAF_HEADER_FMT, raw)
    if magic != AWAF_MAGIC:
        raise ValueError(f"Invalid AWAF magic: 0x{magic:08x}")
    if version != AWAF_VERSION:
        raise ValueError(f"Unsupported AWAF version: {version}")
    return {
        "magic": magic,
        "version": version,
        "encoder_offset": enc_off,
        "encoder_size": enc_sz,
        "decoder_offset": dec_off,
        "decoder_size": dec_sz,
        "sample_rate": sample_rate,
        "fps": fps,
        "n_mels": n_mels,
        "n_features": n_features,
        "max_frames": max_frames,
        "num_blendshapes": num_blendshapes,
        "num_gaze": num_gaze,
        "num_emotions": num_emotions,
        "flags": flags,
        "fp16": bool(flags & 1),
        "ema_alpha": round(ema_alpha, 4),
        "noise_floor_db": round(noise_floor_db, 2),
        "file_size": p.stat().st_size,
    }


def build_selftest_plan(
    out_path: Path | str,
    *,
    lib_path: Path | str = DEFAULT_A2F_LIB,
    sample_rate: int = 16000,
    fps: int = 30,
    n_mels: int = 64,
    max_frames: int = 600,
    fp16: bool = False,
) -> dict[str, Any]:
    """Build a real GPU-compiled TensorRT 10.13 sm_120 AWAF v1 self-test bundle via libawzeal_a2f.so."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lib = _bind_a2f_lib(lib_path)
    rc = lib.awzeal_a2f_build_selftest_plan(
        str(out_p).encode("utf-8"),
        int(sample_rate),
        int(fps),
        int(n_mels),
        int(max_frames),
        1 if fp16 else 0,
    )
    if rc != 0:
        raise RuntimeError(f"awzeal_a2f_build_selftest_plan failed (rc={rc})")
    hdr = read_awaf_header(out_p)
    return {"ok": True, "path": str(out_p), "header": hdr}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build, pack, or inspect AWAF v1 TensorRT 10.13 A2F bundles")
    ap.add_argument("--selftest", action="store_true", help="Build native TRT 10.13 self-test AWAF bundle")
    ap.add_argument("--inspect", default="", help="Inspect an existing AWAF .plan header")
    ap.add_argument("--decoder-engine", default="", help="Path to serialized TRT decoder .engine to pack")
    ap.add_argument("--encoder-engine", default="", help="Optional path to serialized TRT encoder .engine to pack")
    ap.add_argument("--out", default="/opt/awzeal/out-bonsai/a2f-selftest-sm120.plan", help="Output AWAF .plan path")
    ap.add_argument("--lib", default=DEFAULT_A2F_LIB, help="Path to libawzeal_a2f.so")
    ap.add_argument("--sample-rate", type=int, default=16000)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--n-mels", type=int, default=64)
    ap.add_argument("--max-frames", type=int, default=600)
    ap.add_argument("--fp16", action="store_true", default=False)
    ap.add_argument("--ema-alpha", type=float, default=0.35)
    args = ap.parse_args()

    if args.inspect:
        print(json.dumps(read_awaf_header(args.inspect), indent=2))
        return 0

    if args.selftest:
        res = build_selftest_plan(
            args.out,
            lib_path=args.lib,
            sample_rate=args.sample_rate,
            fps=args.fps,
            n_mels=args.n_mels,
            max_frames=args.max_frames,
            fp16=args.fp16,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.decoder_engine:
        dec_bytes = Path(args.decoder_engine).read_bytes()
        enc_bytes = Path(args.encoder_engine).read_bytes() if args.encoder_engine else b""
        res = pack_awaf_bundle(
            args.out,
            decoder_bytes=dec_bytes,
            encoder_bytes=enc_bytes,
            sample_rate=args.sample_rate,
            fps=args.fps,
            n_mels=args.n_mels,
            n_features=args.n_mels + 4,
            max_frames=args.max_frames,
            flags=1 if args.fp16 else 0,
            ema_alpha=args.ema_alpha,
        )
        print(json.dumps(res, indent=2))
        return 0

    ap.error("Specify one of --selftest, --decoder-engine, or --inspect")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
