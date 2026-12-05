#!/usr/bin/env python3
"""export_gnn_trt.py — Pack or build TensorRT 10.13 `"AWGN"` v1 128-byte mmap
bundles for `libawzeal_gnn.so` (AitherFirewall packet-flow intrusion detection,
aither-codegraph blast-radius scoring, and knowledge-graph knowledge-graph anomalies).

AWGN v1 Header (128 bytes, little-endian):
    uint32 magic             = 0x4E475741 ("AWGN")
    uint32 version           = 1
    uint64 node_head_offset, node_head_size (Engine 0: required node GNN head)
    uint64 edge_head_offset, edge_head_size (Engine 1: optional edge head; 0 if none)
    uint32 max_nodes         (e.g. 4096)
    uint32 max_edges         (e.g. 32768)
    uint32 feat_dim          (e.g. 16)
    uint32 embed_dim         (e.g. 32)
    uint32 num_hops          (e.g. 2)
    uint32 domain_flags      (0=generic, 1=firewall, 2=codegraph, 3=knowledge_graph)
    uint32 flags             (bit 0: fp16)
    float  anomaly_thresh    (0.5)
    float  blast_alpha       (0.5)
    float  blast_beta        (0.25)
    float  norm_eps          (1e-5)
    uint8  reserved[44]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path
from typing import Any

from awzeal_gnn_engine import (
    AWGN_DOMAIN_KNOWLEDGE_GRAPH,
    AWGN_DOMAIN_CODEGRAPH,
    AWGN_DOMAIN_FIREWALL,
    AWGN_DOMAIN_GENERIC,
    AWGN_HEADER_FMT,
    AWGN_HEADER_SIZE,
    AWGN_MAGIC,
    AWGN_VERSION,
    DEFAULT_GNN_LIB,
    DOMAIN_NAMES,
    _bind_gnn_lib,
)

DOMAIN_NAME_TO_ID: dict[str, int] = {v: k for k, v in DOMAIN_NAMES.items()}


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def pack_awgn_bundle(
    out_path: Path | str,
    *,
    node_head_bytes: bytes,
    edge_head_bytes: bytes = b"",
    max_nodes: int = 4096,
    max_edges: int = 32768,
    feat_dim: int = 16,
    embed_dim: int = 32,
    num_hops: int = 2,
    domain_flags: int = AWGN_DOMAIN_GENERIC,
    flags: int = 0,
    anomaly_thresh: float = 0.5,
    blast_alpha: float = 0.5,
    blast_beta: float = 0.25,
    norm_eps: float = 1e-5,
) -> dict[str, Any]:
    """Pack serialized TensorRT engine blob(s) into an alignment-128 AWGN v1 bundle."""
    if not node_head_bytes:
        raise ValueError("node_head_bytes must be non-empty")
    if max_nodes <= 0 or max_edges <= 0 or feat_dim <= 0 or embed_dim <= 0:
        raise ValueError("max_nodes, max_edges, feat_dim, embed_dim must be positive")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cur = AWGN_HEADER_SIZE
    nh_off = _align128(cur)
    nh_sz = len(node_head_bytes)
    cur = nh_off + nh_sz

    eh_off = 0
    eh_sz = len(edge_head_bytes)
    if eh_sz > 0:
        eh_off = _align128(cur)
        cur = eh_off + eh_sz
    total_sz = cur

    hdr = struct.pack(
        AWGN_HEADER_FMT,
        AWGN_MAGIC,
        AWGN_VERSION,
        nh_off,
        nh_sz,
        eh_off,
        eh_sz,
        int(max_nodes),
        int(max_edges),
        int(feat_dim),
        int(embed_dim),
        int(max(1, num_hops)),
        int(domain_flags),
        int(flags),
        float(anomaly_thresh),
        float(blast_alpha),
        float(blast_beta),
        float(norm_eps),
        b"\x00" * 44,
    )
    assert len(hdr) == AWGN_HEADER_SIZE

    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWGN_HEADER_SIZE
        if nh_off > pos:
            fp.write(b"\x00" * (nh_off - pos))
            pos = nh_off
        fp.write(node_head_bytes)
        pos += nh_sz
        if eh_sz > 0:
            if eh_off > pos:
                fp.write(b"\x00" * (eh_off - pos))
                pos = eh_off
            fp.write(edge_head_bytes)
            pos += eh_sz
        assert pos == total_sz
    os.replace(tmp, out_p)

    return {
        "ok": True,
        "path": str(out_p),
        "total_bytes": out_p.stat().st_size,
        "node_head_offset": nh_off,
        "node_head_size": nh_sz,
        "edge_head_offset": eh_off,
        "edge_head_size": eh_sz,
        "max_nodes": int(max_nodes),
        "max_edges": int(max_edges),
        "feat_dim": int(feat_dim),
        "embed_dim": int(embed_dim),
        "num_hops": int(max(1, num_hops)),
        "domain": DOMAIN_NAMES.get(int(domain_flags), f"domain_{domain_flags}"),
    }


def read_awgn_header(path: Path | str) -> dict[str, Any]:
    """Read and validate a 128-byte AWGN v1 bundle header."""
    p = Path(path)
    with open(p, "rb") as fp:
        raw = fp.read(AWGN_HEADER_SIZE)
    if len(raw) < AWGN_HEADER_SIZE:
        raise ValueError(f"AWGN file too short ({len(raw)} bytes): {p}")
    (
        magic,
        version,
        nh_off,
        nh_sz,
        eh_off,
        eh_sz,
        max_nodes,
        max_edges,
        feat_dim,
        embed_dim,
        num_hops,
        domain_flags,
        flags,
        anomaly_thresh,
        blast_alpha,
        blast_beta,
        norm_eps,
        _res,
    ) = struct.unpack(AWGN_HEADER_FMT, raw)
    if magic != AWGN_MAGIC:
        raise ValueError(f"Invalid AWGN magic: 0x{magic:08x}")
    if version != AWGN_VERSION:
        raise ValueError(f"Unsupported AWGN version: {version}")
    return {
        "magic": magic,
        "version": version,
        "node_head_offset": nh_off,
        "node_head_size": nh_sz,
        "edge_head_offset": eh_off,
        "edge_head_size": eh_sz,
        "max_nodes": max_nodes,
        "max_edges": max_edges,
        "feat_dim": feat_dim,
        "embed_dim": embed_dim,
        "num_hops": num_hops,
        "domain_flags": domain_flags,
        "domain": DOMAIN_NAMES.get(domain_flags, f"domain_{domain_flags}"),
        "flags": flags,
        "fp16": bool(flags & 1),
        "anomaly_thresh": round(anomaly_thresh, 4),
        "blast_alpha": round(blast_alpha, 4),
        "blast_beta": round(blast_beta, 4),
        "norm_eps": norm_eps,
        "file_size": p.stat().st_size,
    }


def build_selftest_plan(
    out_path: Path | str,
    *,
    lib_path: Path | str = DEFAULT_GNN_LIB,
    max_nodes: int = 4096,
    max_edges: int = 32768,
    feat_dim: int = 16,
    embed_dim: int = 32,
    domain_flags: int = AWGN_DOMAIN_FIREWALL,
    fp16: bool = False,
) -> dict[str, Any]:
    """Build a real GPU-compiled TensorRT 10.13 sm_120 AWGN v1 self-test bundle via libawzeal_gnn.so."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lib = _bind_gnn_lib(lib_path)
    rc = lib.awzeal_gnn_build_selftest_plan(
        str(out_p).encode("utf-8"),
        int(max_nodes),
        int(max_edges),
        int(feat_dim),
        int(embed_dim),
        int(domain_flags),
        1 if fp16 else 0,
    )
    if rc != 0:
        raise RuntimeError(f"awzeal_gnn_build_selftest_plan failed (rc={rc})")
    hdr = read_awgn_header(out_p)
    return {"ok": True, "path": str(out_p), "header": hdr}


def main() -> int:
    ap = argparse.ArgumentParser(description="Build, pack, or inspect AWGN v1 TensorRT 10.13 GNN bundles")
    ap.add_argument("--selftest", action="store_true", help="Build native TRT 10.13 self-test AWGN bundle")
    ap.add_argument("--inspect", default="", help="Inspect an existing AWGN .plan header")
    ap.add_argument("--node-head-engine", default="", help="Path to serialized TRT node_head .engine to pack")
    ap.add_argument("--edge-head-engine", default="", help="Optional path to serialized TRT edge_head .engine to pack")
    ap.add_argument("--out", default="/opt/awzeal/out-bonsai/gnn-selftest-sm120.plan", help="Output AWGN .plan path")
    ap.add_argument("--lib", default=DEFAULT_GNN_LIB, help="Path to libawzeal_gnn.so")
    ap.add_argument("--max-nodes", type=int, default=4096)
    ap.add_argument("--max-edges", type=int, default=32768)
    ap.add_argument("--feat-dim", type=int, default=16)
    ap.add_argument("--embed-dim", type=int, default=32)
    ap.add_argument("--num-hops", type=int, default=2)
    ap.add_argument(
        "--domain",
        choices=sorted(DOMAIN_NAME_TO_ID.keys()),
        default="firewall",
        help="Graph topology domain profile",
    )
    ap.add_argument("--fp16", action="store_true", default=False)
    ap.add_argument("--anomaly-thresh", type=float, default=0.5)
    args = ap.parse_args()

    if args.inspect:
        print(json.dumps(read_awgn_header(args.inspect), indent=2))
        return 0

    domain_id = DOMAIN_NAME_TO_ID[args.domain]

    if args.selftest:
        res = build_selftest_plan(
            args.out,
            lib_path=args.lib,
            max_nodes=args.max_nodes,
            max_edges=args.max_edges,
            feat_dim=args.feat_dim,
            embed_dim=args.embed_dim,
            domain_flags=domain_id,
            fp16=args.fp16,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.node_head_engine:
        nh_bytes = Path(args.node_head_engine).read_bytes()
        eh_bytes = Path(args.edge_head_engine).read_bytes() if args.edge_head_engine else b""
        res = pack_awgn_bundle(
            args.out,
            node_head_bytes=nh_bytes,
            edge_head_bytes=eh_bytes,
            max_nodes=args.max_nodes,
            max_edges=args.max_edges,
            feat_dim=args.feat_dim,
            embed_dim=args.embed_dim,
            num_hops=args.num_hops,
            domain_flags=domain_id,
            flags=1 if args.fp16 else 0,
            anomaly_thresh=args.anomaly_thresh,
        )
        print(json.dumps(res, indent=2))
        return 0

    ap.error("Specify one of --selftest, --node-head-engine, or --inspect")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
