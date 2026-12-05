#!/usr/bin/env python3
"""export_codec_trt.py — Pack or build TensorRT 10.13 `"AWCD"` v1 128-byte mmap
bundles for `libawzeal_codec.so` (Mimi/EnCodec-class neural audio/video codec
with RVQ codebooks for 10-50x compression over Tailscale/`a30.link`).

AWCD v1 Header (128 bytes, little-endian):
    uint32 magic         = 0x44435741 ("AWCD")
    uint32 version       = 1
    uint64 enc_offset,   enc_size   (Engine 0: enc_net TRT 10.13 engine)
    uint64 dec_offset,   dec_size   (Engine 1: dec_net TRT 10.13 engine)
    uint64 cb_offset,    cb_size    (Section 2: RVQ codebooks float32[K, V, D])
    uint32 modality      (0=audio, 1=video, 2=av_hybrid)
    uint32 in_channels   (e.g. 1 mono audio, 3 RGB video)
    uint32 sample_rate   (e.g. 24000 Hz)
    uint32 frame_samples (max_frames * hop_size)
    uint32 hop_size      (stride S / T, e.g. 64)
    uint32 latent_dim    (D, e.g. 32)
    uint32 max_frames    (T_max, e.g. 32)
    uint32 n_codebooks   (K, e.g. 4 or 8)
    uint32 codebook_size (V, e.g. 256 or 1024)
    uint32 bits_per_code (ceil(log2(V)), e.g. 8 or 10)
    uint32 flags         (bit 0: fp16)
    float  input_scale   (default 1.0)
    uint8  reserved[24]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np

from awzeal_codec_engine import (
    AWCD_HEADER_FMT,
    AWCD_HEADER_SIZE,
    AWCD_MAGIC,
    AWCD_MODALITY_AUDIO,
    AWCD_VERSION,
    DEFAULT_CODEC_LIB,
    MODALITY_NAMES,
    _bind_codec_lib,
)

MODALITY_NAME_TO_ID: dict[str, int] = {v: k for k, v in MODALITY_NAMES.items()}


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def _bits_for_vocab(vocab_size: int) -> int:
    if vocab_size <= 1:
        return 1
    return int(math.ceil(math.log2(vocab_size)))


def pack_awcd_bundle(
    out_path: Path | str,
    *,
    enc_bytes: bytes,
    dec_bytes: bytes,
    codebooks: np.ndarray | bytes,
    modality: int = AWCD_MODALITY_AUDIO,
    in_channels: int = 1,
    sample_rate: int = 24000,
    hop_size: int = 64,
    latent_dim: int = 32,
    max_frames: int = 32,
    n_codebooks: int = 4,
    codebook_size: int = 256,
    flags: int = 0,
    input_scale: float = 1.0,
) -> dict[str, Any]:
    """Pack serialized TensorRT enc_net + dec_net + RVQ codebooks into an AWCD v1 bundle."""
    if not enc_bytes or not dec_bytes:
        raise ValueError("enc_bytes and dec_bytes must both be non-empty")
    if in_channels <= 0 or hop_size <= 0 or latent_dim <= 0 or max_frames <= 0:
        raise ValueError("in_channels, hop_size, latent_dim, max_frames must be positive")
    if n_codebooks <= 0 or codebook_size <= 1 or codebook_size > 65535:
        raise ValueError("Invalid RVQ codebook dimensions")

    if isinstance(codebooks, (bytes, bytearray)):
        cb_bytes = bytes(codebooks)
    else:
        cb_arr = np.ascontiguousarray(codebooks, dtype=np.float32)
        expected_shape = (int(n_codebooks), int(codebook_size), int(latent_dim))
        if cb_arr.shape != expected_shape:
            raise ValueError(f"Expected codebooks shape {expected_shape}, got {cb_arr.shape}")
        cb_bytes = cb_arr.tobytes()

    expected_cb_bytes = int(n_codebooks) * int(codebook_size) * int(latent_dim) * 4
    if len(cb_bytes) != expected_cb_bytes:
        raise ValueError(f"Expected {expected_cb_bytes} codebook bytes, got {len(cb_bytes)}")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    enc_off = _align128(AWCD_HEADER_SIZE)
    enc_sz = len(enc_bytes)
    dec_off = _align128(enc_off + enc_sz)
    dec_sz = len(dec_bytes)
    cb_off = _align128(dec_off + dec_sz)
    cb_sz = len(cb_bytes)
    total_sz = cb_off + cb_sz

    frame_samples = int(max_frames) * int(hop_size)
    bits_per_code = _bits_for_vocab(int(codebook_size))

    hdr = struct.pack(
        AWCD_HEADER_FMT,
        AWCD_MAGIC,
        AWCD_VERSION,
        enc_off,
        enc_sz,
        dec_off,
        dec_sz,
        cb_off,
        cb_sz,
        int(modality),
        int(in_channels),
        int(sample_rate),
        frame_samples,
        int(hop_size),
        int(latent_dim),
        int(max_frames),
        int(n_codebooks),
        int(codebook_size),
        bits_per_code,
        int(flags),
        float(input_scale),
        b"\x00" * 24,
    )
    assert len(hdr) == AWCD_HEADER_SIZE

    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWCD_HEADER_SIZE
        if enc_off > pos:
            fp.write(b"\x00" * (enc_off - pos))
            pos = enc_off
        fp.write(enc_bytes)
        pos += enc_sz
        if dec_off > pos:
            fp.write(b"\x00" * (dec_off - pos))
            pos = dec_off
        fp.write(dec_bytes)
        pos += dec_sz
        if cb_off > pos:
            fp.write(b"\x00" * (cb_off - pos))
            pos = cb_off
        fp.write(cb_bytes)
        pos += cb_sz
        assert pos == total_sz
    os.replace(tmp, out_p)

    return {
        "ok": True,
        "path": str(out_p),
        "total_bytes": out_p.stat().st_size,
        "enc_offset": enc_off,
        "enc_size": enc_sz,
        "dec_offset": dec_off,
        "dec_size": dec_sz,
        "cb_offset": cb_off,
        "cb_size": cb_sz,
        "modality": MODALITY_NAMES.get(int(modality), f"modality_{modality}"),
        "frame_samples": frame_samples,
        "bits_per_code": bits_per_code,
    }


def read_awcd_header(path: Path | str) -> dict[str, Any]:
    """Read and validate a 128-byte AWCD v1 bundle header."""
    p = Path(path)
    with open(p, "rb") as fp:
        raw = fp.read(AWCD_HEADER_SIZE)
    if len(raw) < AWCD_HEADER_SIZE:
        raise ValueError(f"AWCD file too short ({len(raw)} bytes): {p}")
    (
        magic,
        version,
        enc_off,
        enc_sz,
        dec_off,
        dec_sz,
        cb_off,
        cb_sz,
        modality,
        in_channels,
        sample_rate,
        frame_samples,
        hop_size,
        latent_dim,
        max_frames,
        n_codebooks,
        codebook_size,
        bits_per_code,
        flags,
        input_scale,
        _res,
    ) = struct.unpack(AWCD_HEADER_FMT, raw)
    if magic != AWCD_MAGIC:
        raise ValueError(f"Invalid AWCD magic: 0x{magic:08x}")
    if version != AWCD_VERSION:
        raise ValueError(f"Unsupported AWCD version: {version}")
    return {
        "magic": magic,
        "version": version,
        "enc_offset": enc_off,
        "enc_size": enc_sz,
        "dec_offset": dec_off,
        "dec_size": dec_sz,
        "cb_offset": cb_off,
        "cb_size": cb_sz,
        "modality_id": modality,
        "modality": MODALITY_NAMES.get(modality, f"modality_{modality}"),
        "in_channels": in_channels,
        "sample_rate": sample_rate,
        "frame_samples": frame_samples,
        "hop_size": hop_size,
        "latent_dim": latent_dim,
        "max_frames": max_frames,
        "n_codebooks": n_codebooks,
        "codebook_size": codebook_size,
        "bits_per_code": bits_per_code,
        "flags": flags,
        "fp16": bool(flags & 1),
        "input_scale": input_scale,
        "file_size": p.stat().st_size,
    }


def build_selftest_plan(
    out_path: Path | str,
    *,
    lib_path: Path | str = DEFAULT_CODEC_LIB,
    modality: int = AWCD_MODALITY_AUDIO,
    in_channels: int = 1,
    sample_rate: int = 24000,
    hop_size: int = 64,
    latent_dim: int = 32,
    max_frames: int = 32,
    n_codebooks: int = 4,
    codebook_size: int = 256,
    fp16: bool = False,
) -> dict[str, Any]:
    """Build a real GPU-compiled TensorRT 10.13 sm_120 AWCD v1 self-test bundle via libawzeal_codec.so."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lib = _bind_codec_lib(lib_path)
    rc = lib.awzeal_codec_build_selftest_plan(
        str(out_p).encode("utf-8"),
        int(modality),
        int(in_channels),
        int(sample_rate),
        int(hop_size),
        int(latent_dim),
        int(max_frames),
        int(n_codebooks),
        int(codebook_size),
        1 if fp16 else 0,
    )
    if rc != 0:
        raise RuntimeError(f"awzeal_codec_build_selftest_plan failed (rc={rc})")
    hdr = read_awcd_header(out_p)
    return {"ok": True, "path": str(out_p), "header": hdr}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build, pack, or inspect AWCD v1 TensorRT 10.13 neural codec bundles")
    ap.add_argument("--selftest", action="store_true", help="Build native TRT 10.13 self-test AWCD bundle")
    ap.add_argument("--inspect", default="", help="Inspect an existing AWCD .plan header")
    ap.add_argument("--enc-engine", default="", help="Path to serialized TRT enc_net .engine")
    ap.add_argument("--dec-engine", default="", help="Path to serialized TRT dec_net .engine")
    ap.add_argument("--codebooks-npy", default="", help="Path to float32[K, V, D] .npy RVQ codebooks")
    ap.add_argument("--out", default="/opt/awzeal/out-bonsai/codec-selftest-sm120.plan", help="Output AWCD .plan path")
    ap.add_argument("--lib", default=DEFAULT_CODEC_LIB, help="Path to libawzeal_codec.so")
    ap.add_argument("--modality", choices=sorted(MODALITY_NAME_TO_ID.keys()), default="audio")
    ap.add_argument("--in-channels", type=int, default=1)
    ap.add_argument("--sample-rate", type=int, default=24000)
    ap.add_argument("--hop-size", type=int, default=64)
    ap.add_argument("--latent-dim", type=int, default=32)
    ap.add_argument("--max-frames", type=int, default=32)
    ap.add_argument("--n-codebooks", type=int, default=4)
    ap.add_argument("--codebook-size", type=int, default=256)
    ap.add_argument("--fp16", action="store_true", default=False)
    args = ap.parse_args()

    if args.inspect:
        print(json.dumps(read_awcd_header(args.inspect), indent=2))
        return 0

    mod_id = MODALITY_NAME_TO_ID[args.modality]

    if args.selftest:
        res = build_selftest_plan(
            args.out,
            lib_path=args.lib,
            modality=mod_id,
            in_channels=args.in_channels,
            sample_rate=args.sample_rate,
            hop_size=args.hop_size,
            latent_dim=args.latent_dim,
            max_frames=args.max_frames,
            n_codebooks=args.n_codebooks,
            codebook_size=args.codebook_size,
            fp16=args.fp16,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.enc_engine and args.dec_engine and args.codebooks_npy:
        enc_bytes = Path(args.enc_engine).read_bytes()
        dec_bytes = Path(args.dec_engine).read_bytes()
        cb = np.load(args.codebooks_npy).astype(np.float32)
        res = pack_awcd_bundle(
            args.out,
            enc_bytes=enc_bytes,
            dec_bytes=dec_bytes,
            codebooks=cb,
            modality=mod_id,
            in_channels=args.in_channels,
            sample_rate=args.sample_rate,
            hop_size=args.hop_size,
            latent_dim=args.latent_dim,
            max_frames=args.max_frames,
            n_codebooks=int(cb.shape[0]),
            codebook_size=int(cb.shape[1]),
            flags=1 if args.fp16 else 0,
        )
        print(json.dumps(res, indent=2))
        return 0

    ap.error("Specify --selftest, --inspect, or (--enc-engine, --dec-engine, --codebooks-npy)")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
