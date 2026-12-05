#!/usr/bin/env python3
"""export_rerank_trt.py — Pack or build TensorRT 10.13 `"AWRR"` v1 128-byte mmap
bundles for `libawzeal_rerank.so` (BGE-M3 / Qwen3-Reranker / MiniLM cross-encoder
reranking over `.awslab` / `AitherRetrieval` top-k hits).

AWRR v1 Header (128 bytes, little-endian):
    uint32 magic          = 0x52525741 ("AWRR")
    uint32 version        = 1
    uint64 scorer_offset,   scorer_size (Engine 0: required cross-encoder scorer)
    uint64 aux_offset,      aux_size    (Engine 1: optional aux head; 0 if fused)
    uint32 max_batch      (e.g. 64)
    uint32 max_seq_len    (e.g. 128 / 512)
    uint32 vocab_size     (e.g. 4096 / 250002 / 151936)
    uint32 arch_flags     (0=generic, 1=bge_m3, 2=qwen3_rerank, 3=minilm)
    uint32 flags          (bit 0: fp16, bit 1: has_mask, bit 2: has_token_type)
    uint32 pad_token_id   (default 0)
    uint32 cls_token_id   (default 1)
    uint32 sep_token_id   (default 2)
    float  temperature    (default 1.0)
    float  score_bias     (default 0.0)
    uint8  reserved[48]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path
from typing import Any

from awzeal_rerank_engine import (
    ARCH_NAMES,
    AWRR_ARCH_BGE_M3,
    AWRR_ARCH_GENERIC,
    AWRR_HEADER_FMT,
    AWRR_HEADER_SIZE,
    AWRR_MAGIC,
    AWRR_VERSION,
    DEFAULT_RERANK_LIB,
    _bind_rerank_lib,
)

ARCH_NAME_TO_ID: dict[str, int] = {v: k for k, v in ARCH_NAMES.items()}


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def pack_awrr_bundle(
    out_path: Path | str,
    *,
    scorer_bytes: bytes,
    aux_bytes: bytes = b"",
    max_batch: int = 64,
    max_seq_len: int = 128,
    vocab_size: int = 4096,
    arch_flags: int = AWRR_ARCH_BGE_M3,
    flags: int = 0,
    pad_token_id: int = 0,
    cls_token_id: int = 1,
    sep_token_id: int = 2,
    temperature: float = 1.0,
    score_bias: float = 0.0,
) -> dict[str, Any]:
    """Pack serialized TensorRT cross-encoder engine blob(s) into an alignment-128 AWRR v1 bundle."""
    if not scorer_bytes:
        raise ValueError("scorer_bytes must be non-empty")
    if max_batch <= 0 or max_seq_len <= 0 or vocab_size <= 0:
        raise ValueError("max_batch, max_seq_len, vocab_size must be positive")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cur = AWRR_HEADER_SIZE
    scorer_off = _align128(cur)
    scorer_sz = len(scorer_bytes)
    cur = scorer_off + scorer_sz

    aux_off = 0
    aux_sz = len(aux_bytes)
    if aux_sz > 0:
        aux_off = _align128(cur)
        cur = aux_off + aux_sz

    total_sz = cur

    hdr = struct.pack(
        AWRR_HEADER_FMT,
        AWRR_MAGIC,
        AWRR_VERSION,
        scorer_off,
        scorer_sz,
        aux_off,
        aux_sz,
        int(max_batch),
        int(max_seq_len),
        int(vocab_size),
        int(arch_flags),
        int(flags),
        int(pad_token_id),
        int(cls_token_id),
        int(sep_token_id),
        float(temperature),
        float(score_bias),
        b"\x00" * 48,
    )
    assert len(hdr) == AWRR_HEADER_SIZE

    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWRR_HEADER_SIZE
        if scorer_off > pos:
            fp.write(b"\x00" * (scorer_off - pos))
            pos = scorer_off
        fp.write(scorer_bytes)
        pos += scorer_sz
        if aux_sz > 0:
            if aux_off > pos:
                fp.write(b"\x00" * (aux_off - pos))
                pos = aux_off
            fp.write(aux_bytes)
            pos += aux_sz
        assert pos == total_sz
    os.replace(tmp, out_p)

    return {
        "ok": True,
        "path": str(out_p),
        "total_bytes": out_p.stat().st_size,
        "scorer_offset": scorer_off,
        "scorer_size": scorer_sz,
        "aux_offset": aux_off,
        "aux_size": aux_sz,
        "max_batch": int(max_batch),
        "max_seq_len": int(max_seq_len),
        "vocab_size": int(vocab_size),
        "arch": ARCH_NAMES.get(int(arch_flags), f"arch_{arch_flags}"),
    }


def read_awrr_header(path: Path | str) -> dict[str, Any]:
    """Read and validate a 128-byte AWRR v1 bundle header."""
    p = Path(path)
    with open(p, "rb") as fp:
        raw = fp.read(AWRR_HEADER_SIZE)
    if len(raw) < AWRR_HEADER_SIZE:
        raise ValueError(f"AWRR file too short ({len(raw)} bytes): {p}")
    (
        magic,
        version,
        scorer_off,
        scorer_sz,
        aux_off,
        aux_sz,
        max_batch,
        max_seq_len,
        vocab_size,
        arch_flags,
        flags,
        pad_token_id,
        cls_token_id,
        sep_token_id,
        temperature,
        score_bias,
        _res,
    ) = struct.unpack(AWRR_HEADER_FMT, raw)
    if magic != AWRR_MAGIC:
        raise ValueError(f"Invalid AWRR magic: 0x{magic:08x}")
    if version != AWRR_VERSION:
        raise ValueError(f"Unsupported AWRR version: {version}")
    return {
        "magic": magic,
        "version": version,
        "scorer_offset": scorer_off,
        "scorer_size": scorer_sz,
        "aux_offset": aux_off,
        "aux_size": aux_sz,
        "max_batch": max_batch,
        "max_seq_len": max_seq_len,
        "vocab_size": vocab_size,
        "arch_flags": arch_flags,
        "arch": ARCH_NAMES.get(arch_flags, f"arch_{arch_flags}"),
        "flags": flags,
        "fp16": bool(flags & 1),
        "pad_token_id": pad_token_id,
        "cls_token_id": cls_token_id,
        "sep_token_id": sep_token_id,
        "temperature": round(temperature, 4),
        "score_bias": round(score_bias, 4),
        "file_size": p.stat().st_size,
    }


def build_selftest_plan(
    out_path: Path | str,
    *,
    lib_path: Path | str = DEFAULT_RERANK_LIB,
    max_batch: int = 64,
    max_seq_len: int = 128,
    vocab_size: int = 4096,
    arch_flags: int = AWRR_ARCH_BGE_M3,
    fp16: bool = False,
) -> dict[str, Any]:
    """Build a real GPU-compiled TensorRT 10.13 sm_120 AWRR v1 self-test bundle via libawzeal_rerank.so."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lib = _bind_rerank_lib(lib_path)
    rc = lib.awzeal_rerank_build_selftest_plan(
        str(out_p).encode("utf-8"),
        int(max_batch),
        int(max_seq_len),
        int(vocab_size),
        int(arch_flags),
        1 if fp16 else 0,
    )
    if rc != 0:
        raise RuntimeError(f"awzeal_rerank_build_selftest_plan failed (rc={rc})")
    hdr = read_awrr_header(out_p)
    return {"ok": True, "path": str(out_p), "header": hdr}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build, pack, or inspect AWRR v1 TensorRT 10.13 reranker bundles")
    ap.add_argument("--selftest", action="store_true", help="Build native TRT 10.13 self-test AWRR bundle")
    ap.add_argument("--inspect", default="", help="Inspect an existing AWRR .plan header")
    ap.add_argument("--scorer-engine", default="", help="Path to serialized TRT scorer .engine to pack")
    ap.add_argument("--aux-engine", default="", help="Optional path to serialized TRT aux .engine to pack")
    ap.add_argument("--out", default="/opt/awzeal/out-bonsai/rerank-selftest-sm120.plan", help="Output AWRR .plan path")
    ap.add_argument("--lib", default=DEFAULT_RERANK_LIB, help="Path to libawzeal_rerank.so")
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--max-seq-len", type=int, default=128)
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument(
        "--arch",
        choices=sorted(ARCH_NAME_TO_ID.keys()),
        default="bge_m3",
        help="Cross-encoder architecture profile",
    )
    ap.add_argument("--fp16", action="store_true", default=False)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--score-bias", type=float, default=0.0)
    args = ap.parse_args()

    if args.inspect:
        print(json.dumps(read_awrr_header(args.inspect), indent=2))
        return 0

    arch_id = ARCH_NAME_TO_ID[args.arch]

    if args.selftest:
        res = build_selftest_plan(
            args.out,
            lib_path=args.lib,
            max_batch=args.max_batch,
            max_seq_len=args.max_seq_len,
            vocab_size=args.vocab_size,
            arch_flags=arch_id,
            fp16=args.fp16,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.scorer_engine:
        sc_bytes = Path(args.scorer_engine).read_bytes()
        aux_bytes = Path(args.aux_engine).read_bytes() if args.aux_engine else b""
        res = pack_awrr_bundle(
            args.out,
            scorer_bytes=sc_bytes,
            aux_bytes=aux_bytes,
            max_batch=args.max_batch,
            max_seq_len=args.max_seq_len,
            vocab_size=args.vocab_size,
            arch_flags=arch_id,
            flags=1 if args.fp16 else 0,
            temperature=args.temperature,
            score_bias=args.score_bias,
        )
        print(json.dumps(res, indent=2))
        return 0

    ap.error("Specify one of --selftest, --scorer-engine, or --inspect")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
