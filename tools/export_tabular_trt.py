#!/usr/bin/env python3
"""export_tabular_trt.py — Pack or build TensorRT 10.13 `"AWTB"` v1 128-byte
mmap bundles for `libawzeal_tabular.so` (TabPFN-class zero-training in-context
classification & quantile regression for Finance, CRM, tax filing, and
Auto Ontology).

AWTB v1 Header (128 bytes, little-endian):
    uint32 magic              = 0x42545741 ("AWTB")
    uint32 version            = 1
    uint64 encoder_offset,     encoder_size     (Engine 0: optional; 0 if fused)
    uint64 transformer_offset, transformer_size (Engine 1: in-context transformer head)
    uint32 max_context_rows   (e.g. 512)
    uint32 max_query_rows     (e.g. 256)
    uint32 max_features       (e.g. 64)
    uint32 max_classes        (e.g. 10)
    uint32 num_quantiles      (3: [p10, p50, p90])
    uint32 domain_flags       (0=generic, 1=finance, 2=crm, 3=tax, 4=auto_ontology)
    uint32 task_flags         (0=classification, 1=regression, 2=dual)
    uint32 flags              (bit 0: fp16)
    float  q_levels[3]        ({0.10, 0.50, 0.90})
    float  temperature        (1.0)
    float  norm_eps           (1e-5)
    uint8  reserved[36]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path
from typing import Any

from awzeal_tabular_engine import (
    AWTB_DOMAIN_CRM,
    AWTB_DOMAIN_AUTO_ONTOLOGY,
    AWTB_DOMAIN_TAX,
    AWTB_DOMAIN_GENERIC,
    AWTB_DOMAIN_FINANCE,
    AWTB_HEADER_FMT,
    AWTB_HEADER_SIZE,
    AWTB_MAGIC,
    AWTB_TASK_DUAL,
    AWTB_VERSION,
    DEFAULT_TABULAR_LIB,
    DOMAIN_NAMES,
    _bind_tabular_lib,
)

DOMAIN_NAME_TO_ID: dict[str, int] = {v: k for k, v in DOMAIN_NAMES.items()}


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def pack_awtb_bundle(
    out_path: Path | str,
    *,
    transformer_bytes: bytes,
    encoder_bytes: bytes = b"",
    max_context_rows: int = 512,
    max_query_rows: int = 256,
    max_features: int = 64,
    max_classes: int = 10,
    num_quantiles: int = 3,
    domain_flags: int = AWTB_DOMAIN_GENERIC,
    task_flags: int = AWTB_TASK_DUAL,
    flags: int = 0,
    q_levels: tuple[float, float, float] = (0.10, 0.50, 0.90),
    temperature: float = 1.0,
    norm_eps: float = 1e-5,
) -> dict[str, Any]:
    """Pack serialized TensorRT engine blob(s) into an alignment-128 AWTB v1 bundle."""
    if not transformer_bytes:
        raise ValueError("transformer_bytes must be non-empty")
    if num_quantiles != 3:
        raise ValueError(f"AWTB v1 requires num_quantiles=3 ([p10, p50, p90]), got {num_quantiles}")
    if max_context_rows <= 0 or max_query_rows <= 0 or max_features <= 0 or max_classes < 2:
        raise ValueError("max_context_rows, max_query_rows, max_features must be > 0 and max_classes >= 2")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cur = AWTB_HEADER_SIZE
    enc_off = 0
    enc_sz = len(encoder_bytes)
    if enc_sz > 0:
        enc_off = _align128(cur)
        cur = enc_off + enc_sz

    tr_off = _align128(cur)
    tr_sz = len(transformer_bytes)
    total_sz = tr_off + tr_sz

    hdr = struct.pack(
        AWTB_HEADER_FMT,
        AWTB_MAGIC,
        AWTB_VERSION,
        enc_off,
        enc_sz,
        tr_off,
        tr_sz,
        int(max_context_rows),
        int(max_query_rows),
        int(max_features),
        int(max_classes),
        int(num_quantiles),
        int(domain_flags),
        int(task_flags),
        int(flags),
        float(q_levels[0]),
        float(q_levels[1]),
        float(q_levels[2]),
        float(temperature),
        float(norm_eps),
        b"\x00" * 36,
    )
    assert len(hdr) == AWTB_HEADER_SIZE

    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWTB_HEADER_SIZE
        if enc_sz > 0:
            if enc_off > pos:
                fp.write(b"\x00" * (enc_off - pos))
                pos = enc_off
            fp.write(encoder_bytes)
            pos += enc_sz
        if tr_off > pos:
            fp.write(b"\x00" * (tr_off - pos))
            pos = tr_off
        fp.write(transformer_bytes)
        pos += tr_sz
        assert pos == total_sz
    os.replace(tmp, out_p)

    return {
        "ok": True,
        "path": str(out_p),
        "total_bytes": out_p.stat().st_size,
        "encoder_offset": enc_off,
        "encoder_size": enc_sz,
        "transformer_offset": tr_off,
        "transformer_size": tr_sz,
        "max_context_rows": int(max_context_rows),
        "max_query_rows": int(max_query_rows),
        "max_features": int(max_features),
        "max_classes": int(max_classes),
        "domain": DOMAIN_NAMES.get(int(domain_flags), f"domain_{domain_flags}"),
    }


def read_awtb_header(path: Path | str) -> dict[str, Any]:
    """Read and validate a 128-byte AWTB v1 bundle header."""
    p = Path(path)
    with open(p, "rb") as fp:
        raw = fp.read(AWTB_HEADER_SIZE)
    if len(raw) < AWTB_HEADER_SIZE:
        raise ValueError(f"AWTB file too short ({len(raw)} bytes): {p}")
    (
        magic,
        version,
        enc_off,
        enc_sz,
        tr_off,
        tr_sz,
        max_context_rows,
        max_query_rows,
        max_features,
        max_classes,
        num_quantiles,
        domain_flags,
        task_flags,
        flags,
        q0,
        q1,
        q2,
        temperature,
        norm_eps,
        _res,
    ) = struct.unpack(AWTB_HEADER_FMT, raw)
    if magic != AWTB_MAGIC:
        raise ValueError(f"Invalid AWTB magic: 0x{magic:08x}")
    if version != AWTB_VERSION:
        raise ValueError(f"Unsupported AWTB version: {version}")
    return {
        "magic": magic,
        "version": version,
        "encoder_offset": enc_off,
        "encoder_size": enc_sz,
        "transformer_offset": tr_off,
        "transformer_size": tr_sz,
        "max_context_rows": max_context_rows,
        "max_query_rows": max_query_rows,
        "max_features": max_features,
        "max_classes": max_classes,
        "num_quantiles": num_quantiles,
        "domain_flags": domain_flags,
        "domain": DOMAIN_NAMES.get(domain_flags, f"domain_{domain_flags}"),
        "task_flags": task_flags,
        "flags": flags,
        "fp16": bool(flags & 1),
        "q_levels": [round(q0, 4), round(q1, 4), round(q2, 4)],
        "temperature": round(temperature, 4),
        "norm_eps": norm_eps,
        "file_size": p.stat().st_size,
    }


def build_selftest_plan(
    out_path: Path | str,
    *,
    lib_path: Path | str = DEFAULT_TABULAR_LIB,
    max_context_rows: int = 512,
    max_query_rows: int = 256,
    max_features: int = 64,
    max_classes: int = 10,
    domain_flags: int = AWTB_DOMAIN_FINANCE,
    fp16: bool = False,
) -> dict[str, Any]:
    """Build a real GPU-compiled TensorRT 10.13 sm_120 AWTB v1 self-test bundle via libawzeal_tabular.so."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lib = _bind_tabular_lib(lib_path)
    rc = lib.awzeal_tabular_build_selftest_plan(
        str(out_p).encode("utf-8"),
        int(max_context_rows),
        int(max_query_rows),
        int(max_features),
        int(max_classes),
        int(domain_flags),
        1 if fp16 else 0,
    )
    if rc != 0:
        raise RuntimeError(f"awzeal_tabular_build_selftest_plan failed (rc={rc})")
    hdr = read_awtb_header(out_p)
    return {"ok": True, "path": str(out_p), "header": hdr}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build, pack, or inspect AWTB v1 TensorRT 10.13 tabular bundles")
    ap.add_argument("--selftest", action="store_true", help="Build native TRT 10.13 self-test AWTB bundle")
    ap.add_argument("--inspect", default="", help="Inspect an existing AWTB .plan header")
    ap.add_argument("--transformer-engine", default="", help="Path to serialized TRT transformer .engine to pack")
    ap.add_argument("--encoder-engine", default="", help="Optional path to serialized TRT encoder .engine to pack")
    ap.add_argument("--out", default="/opt/awzeal/out-bonsai/tabular-selftest-sm120.plan", help="Output AWTB .plan path")
    ap.add_argument("--lib", default=DEFAULT_TABULAR_LIB, help="Path to libawzeal_tabular.so")
    ap.add_argument("--max-context-rows", type=int, default=512)
    ap.add_argument("--max-query-rows", type=int, default=256)
    ap.add_argument("--max-features", type=int, default=64)
    ap.add_argument("--max-classes", type=int, default=10)
    ap.add_argument(
        "--domain",
        choices=sorted(DOMAIN_NAME_TO_ID.keys()),
        default="finance",
        help="Tabular domain profile",
    )
    ap.add_argument("--fp16", action="store_true", default=False)
    ap.add_argument("--temperature", type=float, default=1.0)
    args = ap.parse_args()

    if args.inspect:
        print(json.dumps(read_awtb_header(args.inspect), indent=2))
        return 0

    domain_id = DOMAIN_NAME_TO_ID[args.domain]

    if args.selftest:
        res = build_selftest_plan(
            args.out,
            lib_path=args.lib,
            max_context_rows=args.max_context_rows,
            max_query_rows=args.max_query_rows,
            max_features=args.max_features,
            max_classes=args.max_classes,
            domain_flags=domain_id,
            fp16=args.fp16,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.transformer_engine:
        tr_bytes = Path(args.transformer_engine).read_bytes()
        enc_bytes = Path(args.encoder_engine).read_bytes() if args.encoder_engine else b""
        res = pack_awtb_bundle(
            args.out,
            transformer_bytes=tr_bytes,
            encoder_bytes=enc_bytes,
            max_context_rows=args.max_context_rows,
            max_query_rows=args.max_query_rows,
            max_features=args.max_features,
            max_classes=args.max_classes,
            domain_flags=domain_id,
            flags=1 if args.fp16 else 0,
            temperature=args.temperature,
        )
        print(json.dumps(res, indent=2))
        return 0

    ap.error("Specify one of --selftest, --transformer-engine, or --inspect")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
