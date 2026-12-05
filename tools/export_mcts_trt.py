#!/usr/bin/env python3
"""export_mcts_trt.py — Pack or build TensorRT 10.13 `"AWMC"` v1 128-byte mmap
bundles for `libawzeal_mcts.so` (Six Pillars P3 GPU-Parallel MCTS / PUCT Planner).

AWMC v1 Header (128 bytes, little-endian):
    uint32 magic              = 0x434D5741 ("AWMC")
    uint32 version            = 1
    uint64 pv_engine_offset,  pv_engine_size   (Engine 0: required Policy+Value TRT engine)
    uint64 dynamics_offset,   dynamics_size    (Engine 1: optional dynamics TRT engine)
    uint32 state_dim          (e.g. 64)
    uint32 max_actions        (e.g. 16)
    uint32 max_depth          (e.g. 8)
    uint32 max_nodes          (e.g. 16384)
    uint32 max_batch_eval     (e.g. 32)
    uint32 flags              (bit 0: fp16)
    float  default_c_puct     (1.5)
    float  default_gamma      (0.95)
    float  default_prune_eps  (1e-3)
    float  default_vl_penalty (0.5)
    uint8  reserved[48]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path
from typing import Any

from awzeal_mcts_engine import (
    AWMC_HEADER_FMT,
    AWMC_HEADER_SIZE,
    AWMC_MAGIC,
    AWMC_VERSION,
    DEFAULT_MCTS_LIB,
    _bind_mcts_lib,
)


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def pack_awmc_bundle(
    out_path: Path | str,
    *,
    pv_engine_bytes: bytes,
    dynamics_bytes: bytes = b"",
    state_dim: int = 64,
    max_actions: int = 16,
    max_depth: int = 8,
    max_nodes: int = 16384,
    max_batch_eval: int = 32,
    flags: int = 0,
    default_c_puct: float = 1.5,
    default_gamma: float = 0.95,
    default_prune_eps: float = 1e-3,
    default_vl_penalty: float = 0.5,
) -> dict[str, Any]:
    """Pack serialized TensorRT Policy+Value (and optional dynamics) engine blob(s)
    into an alignment-128 AWMC v1 bundle.
    """
    if not pv_engine_bytes:
        raise ValueError("pv_engine_bytes must be non-empty")
    if state_dim <= 0 or max_actions <= 0 or max_depth <= 0:
        raise ValueError("state_dim, max_actions, max_depth must be positive")
    if max_nodes < max_actions + 1:
        raise ValueError(f"max_nodes ({max_nodes}) must be >= max_actions + 1 ({max_actions + 1})")
    if max_batch_eval < max_actions + 1:
        raise ValueError(f"max_batch_eval ({max_batch_eval}) must be >= max_actions + 1 ({max_actions + 1})")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cur = AWMC_HEADER_SIZE
    pv_off = _align128(cur)
    pv_sz = len(pv_engine_bytes)
    cur = pv_off + pv_sz

    dyn_off = 0
    dyn_sz = len(dynamics_bytes)
    if dyn_sz > 0:
        dyn_off = _align128(cur)
        cur = dyn_off + dyn_sz

    total_sz = cur

    hdr = struct.pack(
        AWMC_HEADER_FMT,
        AWMC_MAGIC,
        AWMC_VERSION,
        pv_off,
        pv_sz,
        dyn_off,
        dyn_sz,
        int(state_dim),
        int(max_actions),
        int(max_depth),
        int(max_nodes),
        int(max_batch_eval),
        int(flags),
        float(default_c_puct),
        float(default_gamma),
        float(default_prune_eps),
        float(default_vl_penalty),
        b"\x00" * 48,
    )
    assert len(hdr) == AWMC_HEADER_SIZE

    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWMC_HEADER_SIZE
        if pv_off > pos:
            fp.write(b"\x00" * (pv_off - pos))
            pos = pv_off
        fp.write(pv_engine_bytes)
        pos += pv_sz
        if dyn_sz > 0:
            if dyn_off > pos:
                fp.write(b"\x00" * (dyn_off - pos))
                pos = dyn_off
            fp.write(dynamics_bytes)
            pos += dyn_sz
        assert pos == total_sz
    os.replace(tmp, out_p)

    return {
        "ok": True,
        "path": str(out_p),
        "total_bytes": out_p.stat().st_size,
        "pv_engine_offset": pv_off,
        "pv_engine_size": pv_sz,
        "dynamics_offset": dyn_off,
        "dynamics_size": dyn_sz,
        "state_dim": int(state_dim),
        "max_actions": int(max_actions),
        "max_depth": int(max_depth),
        "max_nodes": int(max_nodes),
        "max_batch_eval": int(max_batch_eval),
    }


def read_awmc_header(path: Path | str) -> dict[str, Any]:
    """Read and validate a 128-byte AWMC v1 bundle header."""
    p = Path(path)
    with open(p, "rb") as fp:
        raw = fp.read(AWMC_HEADER_SIZE)
    if len(raw) < AWMC_HEADER_SIZE:
        raise ValueError(f"AWMC file too short ({len(raw)} bytes): {p}")
    (
        magic,
        version,
        pv_off,
        pv_sz,
        dyn_off,
        dyn_sz,
        state_dim,
        max_actions,
        max_depth,
        max_nodes,
        max_batch_eval,
        flags,
        default_c_puct,
        default_gamma,
        default_prune_eps,
        default_vl_penalty,
        _res,
    ) = struct.unpack(AWMC_HEADER_FMT, raw)
    if magic != AWMC_MAGIC:
        raise ValueError(f"Invalid AWMC magic: 0x{magic:08x}")
    if version != AWMC_VERSION:
        raise ValueError(f"Unsupported AWMC version: {version}")
    return {
        "magic": magic,
        "version": version,
        "pv_engine_offset": pv_off,
        "pv_engine_size": pv_sz,
        "dynamics_offset": dyn_off,
        "dynamics_size": dyn_sz,
        "state_dim": state_dim,
        "max_actions": max_actions,
        "max_depth": max_depth,
        "max_nodes": max_nodes,
        "max_batch_eval": max_batch_eval,
        "flags": flags,
        "fp16": bool(flags & 1),
        "default_c_puct": round(default_c_puct, 4),
        "default_gamma": round(default_gamma, 4),
        "default_prune_eps": default_prune_eps,
        "default_vl_penalty": round(default_vl_penalty, 4),
        "file_size": p.stat().st_size,
    }


def build_selftest_plan(
    out_path: Path | str,
    *,
    lib_path: Path | str = DEFAULT_MCTS_LIB,
    state_dim: int = 64,
    max_actions: int = 16,
    max_depth: int = 8,
    max_nodes: int = 16384,
    fp16: bool = False,
) -> dict[str, Any]:
    """Build a real GPU-compiled TensorRT 10.13 sm_120 AWMC v1 self-test bundle via libawzeal_mcts.so."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lib = _bind_mcts_lib(lib_path)
    rc = lib.awzeal_mcts_build_selftest_plan(
        str(out_p).encode("utf-8"),
        int(state_dim),
        int(max_actions),
        int(max_depth),
        int(max_nodes),
        1 if fp16 else 0,
    )
    if rc != 0:
        raise RuntimeError(f"awzeal_mcts_build_selftest_plan failed (rc={rc})")
    hdr = read_awmc_header(out_p)
    return {"ok": True, "path": str(out_p), "header": hdr}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build, pack, or inspect AWMC v1 TensorRT 10.13 MCTS bundles")
    ap.add_argument("--selftest", action="store_true", help="Build native TRT 10.13 self-test AWMC bundle")
    ap.add_argument("--inspect", default="", help="Inspect an existing AWMC .plan header")
    ap.add_argument("--pv-engine", default="", help="Path to serialized TRT Policy+Value .engine to pack")
    ap.add_argument("--dynamics-engine", default="", help="Optional path to serialized TRT dynamics .engine to pack")
    ap.add_argument("--out", default="/opt/awzeal/out-bonsai/mcts-selftest-sm120.plan", help="Output AWMC .plan path")
    ap.add_argument("--lib", default=DEFAULT_MCTS_LIB, help="Path to libawzeal_mcts.so")
    ap.add_argument("--state-dim", type=int, default=64)
    ap.add_argument("--max-actions", type=int, default=16)
    ap.add_argument("--max-depth", type=int, default=8)
    ap.add_argument("--max-nodes", type=int, default=16384)
    ap.add_argument("--fp16", action="store_true", default=False)
    args = ap.parse_args()

    if args.inspect:
        print(json.dumps(read_awmc_header(args.inspect), indent=2))
        return 0

    if args.selftest:
        res = build_selftest_plan(
            args.out,
            lib_path=args.lib,
            state_dim=args.state_dim,
            max_actions=args.max_actions,
            max_depth=args.max_depth,
            max_nodes=args.max_nodes,
            fp16=args.fp16,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.pv_engine:
        pv_bytes = Path(args.pv_engine).read_bytes()
        dyn_bytes = Path(args.dynamics_engine).read_bytes() if args.dynamics_engine else b""
        res = pack_awmc_bundle(
            args.out,
            pv_engine_bytes=pv_bytes,
            dynamics_bytes=dyn_bytes,
            state_dim=args.state_dim,
            max_actions=args.max_actions,
            max_depth=args.max_depth,
            max_nodes=args.max_nodes,
            max_batch_eval=max(16, args.max_actions + 1),
            flags=1 if args.fp16 else 0,
        )
        print(json.dumps(res, indent=2))
        return 0

    ap.error("Specify one of --selftest, --pv-engine, or --inspect")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
