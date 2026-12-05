#!/usr/bin/env python3
"""pack_chatterbox_s3gen_plan.py — Packs the 4 TensorRT 10.13 FP16 engines
(s3gen_enc, s3gen_est, s3gen_f0, s3gen_hift) + `s3gen_msource.json` into a
single alignment-128 `"AWCB"` v2 bundle (`/srv/aither-models/chatterbox-turbo/s3gen-meanflow-sm120.plan`)
loaded via POSIX mmap by `libawzeal_chatterbox_s3gen.so`.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path

AWCB_MAGIC = 0x42435741  # "AWCB" little-endian
AWCB_VERSION = 2
HEADER_SIZE = 128


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def pack_bundle(
    enc_plan: Path,
    est_plan: Path,
    f0_plan: Path,
    hift_plan: Path,
    msource_json: Path,
    out_plan: Path,
) -> dict:
    meta = json.loads(msource_json.read_text(encoding="utf-8"))
    w = [float(x) for x in meta["l_linear_weight"]]
    b = float(meta["l_linear_bias"])
    if len(w) != 9:
        raise ValueError(f"Expected 9 m_source weights, got {len(w)}")

    blobs = [
        enc_plan.read_bytes(),
        est_plan.read_bytes(),
        f0_plan.read_bytes(),
        hift_plan.read_bytes(),
    ]
    offsets: list[int] = []
    sizes: list[int] = []
    cur = HEADER_SIZE
    for blob in blobs:
        cur = _align128(cur)
        offsets.append(cur)
        sizes.append(len(blob))
        cur += len(blob)

    # 4+4 + 8*8 + 40 + 16 = 128 bytes
    hdr = struct.pack(
        "<IIQQQQQQQQ9ff16s",
        AWCB_MAGIC,
        AWCB_VERSION,
        offsets[0], sizes[0],
        offsets[1], sizes[1],
        offsets[2], sizes[2],
        offsets[3], sizes[3],
        *w,
        b,
        b"\x00" * 16,
    )
    assert len(hdr) == HEADER_SIZE

    out_plan.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_plan.with_suffix(out_plan.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = HEADER_SIZE
        for blob, off in zip(blobs, offsets):
            if off > pos:
                fp.write(b"\x00" * (off - pos))
                pos = off
            fp.write(blob)
            pos += len(blob)
    os.replace(tmp, out_plan)

    return {
        "ok": True,
        "out_plan": str(out_plan),
        "enc_mb": round(sizes[0] / 1048576, 2),
        "est_mb": round(sizes[1] / 1048576, 2),
        "f0_mb": round(sizes[2] / 1048576, 2),
        "hift_mb": round(sizes[3] / 1048576, 2),
        "total_mb": round(out_plan.stat().st_size / 1048576, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--enc-plan", required=True)
    ap.add_argument("--est-plan", required=True)
    ap.add_argument("--f0-plan", required=True)
    ap.add_argument("--hift-plan", required=True)
    ap.add_argument("--msource-json", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = pack_bundle(
        Path(args.enc_plan),
        Path(args.est_plan),
        Path(args.f0_plan),
        Path(args.hift_plan),
        Path(args.msource_json),
        Path(args.out),
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
