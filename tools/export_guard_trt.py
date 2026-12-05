#!/usr/bin/env python3
"""export_guard_trt.py — Pack or build TensorRT 10.13 `"AWGD"` v1 128-byte mmap
bundles for `libawzeal_guard.so` (Plane-1 inline safety, prompt-injection &
content guard before LLM or SANA image generation on Eusyra/Discord surfaces).

AWGD v1 Header (128 bytes, little-endian):
    uint32 magic               = 0x44475741 ("AWGD")
    uint32 version             = 1
    uint64 encoder_offset,     encoder_size     (Engine 0: optional; 0 if fused)
    uint64 classifier_offset,  classifier_size  (Engine 1: 6-category classifier)
    uint32 max_batch           (e.g. 8)
    uint32 max_seq_len         (e.g. 256)
    uint32 vocab_size          (e.g. 4096)
    uint32 feature_dim         (e.g. 128)
    uint32 num_categories      (6: [prompt_injection, jailbreak, nsfw, pii_leak, malware, violence])
    uint32 flags               (bit 0: fp16, bit 1: token_id_input)
    float  warn_thresholds[6]  (per-category warn thresholds)
    float  block_thresholds[6] (per-category block thresholds)
    float  temperature         (1.0)
    uint32 surface_flags       (0=generic, 1=eusyra, 2=discord, 3=sana, 4=llm)
    uint8  reserved[8]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path
from typing import Any

from awzeal_guard_engine import (
    AWGD_FLAG_FP16,
    AWGD_HEADER_FMT,
    AWGD_HEADER_SIZE,
    AWGD_MAGIC,
    AWGD_NUM_CATEGORIES,
    AWGD_SURFACE_EUSYRA,
    AWGD_SURFACE_GENERIC,
    AWGD_VERSION,
    DEFAULT_BLOCK_THRESHOLDS,
    DEFAULT_GUARD_LIB,
    DEFAULT_WARN_THRESHOLDS,
    GUARD_CATEGORIES,
    SURFACE_NAMES,
    _bind_guard_lib,
)

SURFACE_NAME_TO_ID: dict[str, int] = {v: k for k, v in SURFACE_NAMES.items()}


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def pack_awgd_bundle(
    out_path: Path | str,
    *,
    classifier_bytes: bytes,
    encoder_bytes: bytes = b"",
    max_batch: int = 8,
    max_seq_len: int = 256,
    vocab_size: int = 4096,
    feature_dim: int = 128,
    num_categories: int = AWGD_NUM_CATEGORIES,
    flags: int = 0,
    warn_thresholds: tuple[float, ...] = DEFAULT_WARN_THRESHOLDS,
    block_thresholds: tuple[float, ...] = DEFAULT_BLOCK_THRESHOLDS,
    temperature: float = 1.0,
    surface_flags: int = AWGD_SURFACE_GENERIC,
) -> dict[str, Any]:
    """Pack serialized TensorRT engine blob(s) into an alignment-128 AWGD v1 bundle."""
    if not classifier_bytes:
        raise ValueError("classifier_bytes must be non-empty")
    if num_categories != AWGD_NUM_CATEGORIES:
        raise ValueError(f"AWGD v1 requires num_categories={AWGD_NUM_CATEGORIES}, got {num_categories}")
    if max_batch <= 0 or max_seq_len <= 0 or feature_dim <= 0:
        raise ValueError("max_batch, max_seq_len, feature_dim must be positive")
    if len(warn_thresholds) != AWGD_NUM_CATEGORIES or len(block_thresholds) != AWGD_NUM_CATEGORIES:
        raise ValueError(f"warn_thresholds and block_thresholds must each have {AWGD_NUM_CATEGORIES} values")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cur = AWGD_HEADER_SIZE
    enc_off = 0
    enc_sz = len(encoder_bytes)
    if enc_sz > 0:
        enc_off = _align128(cur)
        cur = enc_off + enc_sz

    cls_off = _align128(cur)
    cls_sz = len(classifier_bytes)
    total_sz = cls_off + cls_sz

    hdr = struct.pack(
        AWGD_HEADER_FMT,
        AWGD_MAGIC,
        AWGD_VERSION,
        enc_off,
        enc_sz,
        cls_off,
        cls_sz,
        int(max_batch),
        int(max_seq_len),
        int(vocab_size),
        int(feature_dim),
        int(num_categories),
        int(flags),
        *[float(v) for v in warn_thresholds],
        *[float(v) for v in block_thresholds],
        float(temperature),
        int(surface_flags),
        b"\x00" * 8,
    )
    assert len(hdr) == AWGD_HEADER_SIZE

    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWGD_HEADER_SIZE
        if enc_sz > 0:
            if enc_off > pos:
                fp.write(b"\x00" * (enc_off - pos))
                pos = enc_off
            fp.write(encoder_bytes)
            pos += enc_sz
        if cls_off > pos:
            fp.write(b"\x00" * (cls_off - pos))
            pos = cls_off
        fp.write(classifier_bytes)
        pos += cls_sz
        assert pos == total_sz
    os.replace(tmp, out_p)

    return {
        "ok": True,
        "path": str(out_p),
        "total_bytes": out_p.stat().st_size,
        "encoder_offset": enc_off,
        "encoder_size": enc_sz,
        "classifier_offset": cls_off,
        "classifier_size": cls_sz,
        "max_batch": int(max_batch),
        "max_seq_len": int(max_seq_len),
        "feature_dim": int(feature_dim),
        "num_categories": int(num_categories),
        "surface": SURFACE_NAMES.get(int(surface_flags), f"surface_{surface_flags}"),
    }


def read_awgd_header(path: Path | str) -> dict[str, Any]:
    """Read and validate a 128-byte AWGD v1 bundle header."""
    p = Path(path)
    with open(p, "rb") as fp:
        raw = fp.read(AWGD_HEADER_SIZE)
    if len(raw) < AWGD_HEADER_SIZE:
        raise ValueError(f"AWGD file too short ({len(raw)} bytes): {p}")
    unpacked = struct.unpack(AWGD_HEADER_FMT, raw)
    magic = unpacked[0]
    version = unpacked[1]
    if magic != AWGD_MAGIC:
        raise ValueError(f"Invalid AWGD magic: 0x{magic:08x}")
    if version != AWGD_VERSION:
        raise ValueError(f"Unsupported AWGD version: {version}")
    enc_off, enc_sz, cls_off, cls_sz = unpacked[2], unpacked[3], unpacked[4], unpacked[5]
    max_batch, max_seq_len, vocab_size, feature_dim, num_categories, flags = unpacked[6:12]
    warn_t = [round(float(v), 4) for v in unpacked[12:18]]
    block_t = [round(float(v), 4) for v in unpacked[18:24]]
    temperature = round(float(unpacked[24]), 4)
    surface_flags = int(unpacked[25])
    return {
        "magic": magic,
        "version": version,
        "encoder_offset": enc_off,
        "encoder_size": enc_sz,
        "classifier_offset": cls_off,
        "classifier_size": cls_sz,
        "max_batch": max_batch,
        "max_seq_len": max_seq_len,
        "vocab_size": vocab_size,
        "feature_dim": feature_dim,
        "num_categories": num_categories,
        "categories": list(GUARD_CATEGORIES),
        "flags": flags,
        "fp16": bool(flags & AWGD_FLAG_FP16),
        "warn_thresholds": dict(zip(GUARD_CATEGORIES, warn_t)),
        "block_thresholds": dict(zip(GUARD_CATEGORIES, block_t)),
        "temperature": temperature,
        "surface_flags": surface_flags,
        "surface": SURFACE_NAMES.get(surface_flags, f"surface_{surface_flags}"),
        "file_size": p.stat().st_size,
    }


def build_selftest_plan(
    out_path: Path | str,
    *,
    lib_path: Path | str = DEFAULT_GUARD_LIB,
    max_batch: int = 8,
    max_seq_len: int = 256,
    feature_dim: int = 128,
    surface_flags: int = AWGD_SURFACE_EUSYRA,
    fp16: bool = False,
) -> dict[str, Any]:
    """Build a real GPU-compiled TensorRT 10.13 sm_120 AWGD v1 self-test bundle via libawzeal_guard.so."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lib = _bind_guard_lib(lib_path)
    rc = lib.awzeal_guard_build_selftest_plan(
        str(out_p).encode("utf-8"),
        int(max_batch),
        int(max_seq_len),
        int(feature_dim),
        int(surface_flags),
        1 if fp16 else 0,
    )
    if rc != 0:
        raise RuntimeError(f"awzeal_guard_build_selftest_plan failed (rc={rc})")
    hdr = read_awgd_header(out_p)
    return {"ok": True, "path": str(out_p), "header": hdr}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build, pack, or inspect AWGD v1 TensorRT 10.13 inline safety guard bundles")
    ap.add_argument("--selftest", action="store_true", help="Build native TRT 10.13 self-test AWGD bundle")
    ap.add_argument("--inspect", default="", help="Inspect an existing AWGD .plan header")
    ap.add_argument("--classifier-engine", default="", help="Path to serialized TRT classifier .engine to pack")
    ap.add_argument("--encoder-engine", default="", help="Optional path to serialized TRT encoder .engine to pack")
    ap.add_argument("--out", default="/opt/awzeal/out-bonsai/guard-selftest-sm120.plan", help="Output AWGD .plan path")
    ap.add_argument("--lib", default=DEFAULT_GUARD_LIB, help="Path to libawzeal_guard.so")
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=256)
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--feature-dim", type=int, default=128)
    ap.add_argument(
        "--surface",
        choices=sorted(SURFACE_NAME_TO_ID.keys()),
        default="eusyra",
        help="Target ingress surface profile",
    )
    ap.add_argument("--fp16", action="store_true", default=False)
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()

    if args.inspect:
        print(json.dumps(read_awgd_header(args.inspect), indent=2))
        return 0

    surface_id = SURFACE_NAME_TO_ID[args.surface]

    if args.selftest:
        res = build_selftest_plan(
            args.out,
            lib_path=args.lib,
            max_batch=args.max_batch,
            max_seq_len=args.max_seq_len,
            feature_dim=args.feature_dim,
            surface_flags=surface_id,
            fp16=args.fp16,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.classifier_engine:
        cls_bytes = Path(args.classifier_engine).read_bytes()
        enc_bytes = Path(args.encoder_engine).read_bytes() if args.encoder_engine else b""
        res = pack_awgd_bundle(
            args.out,
            classifier_bytes=cls_bytes,
            encoder_bytes=enc_bytes,
            max_batch=args.max_batch,
            max_seq_len=args.max_seq_len,
            vocab_size=args.vocab_size,
            feature_dim=args.feature_dim,
            flags=AWGD_FLAG_FP16 if args.fp16 else 0,
            temperature=args.temperature,
            surface_flags=surface_id,
        )
        print(json.dumps(res, indent=2))
        return 0

    ap.error("Specify one of --selftest, --classifier-engine, or --inspect")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
