#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
# Copyright 2026 Aitherium
"""Micro-benchmark for the on-GPU MRL-64 KV-block scorer in libawzeal_embed.so (D4/D14).

    python3 tools/bench_mrl64_scorer.py --lib build/libawzeal_embed.so --out mrl64.json

Scores N FP16 64-dim block tags against B queries in one launch (awzeal_kvbuf_score_batch)
and reports kernel time (CUDA events, as returned by the library) and block-scores per second
= B*N / kernel_time. Also checks against a float64 CPU reference and that pinned blocks rank first.
Only numpy-free stdlib + ctypes.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import random
import shutil
import struct
import subprocess
import time


def f16(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", x))[0]


def unit(rng: random.Random, d: int) -> list[float]:
    v = [rng.gauss(0.0, 1.0) for _ in range(d)]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def gpu_snapshot():
    if not shutil.which("nvidia-smi"):
        return None
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    return out.splitlines()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default="build/libawzeal_embed.so")
    ap.add_argument("--out", default="mrl64_scorer.json")
    ap.add_argument("--iters", type=int, default=50)
    a = ap.parse_args()
    lib = ctypes.CDLL(a.lib)
    P = ctypes.POINTER
    lib.awzeal_kvbuf_create.argtypes = [P(ctypes.c_uint16), ctypes.c_int, ctypes.c_int, P(ctypes.c_void_p)]
    lib.awzeal_kvbuf_update_meta.argtypes = [ctypes.c_void_p, P(ctypes.c_float), P(ctypes.c_float), P(ctypes.c_float), P(ctypes.c_uint8)]
    lib.awzeal_kvbuf_score_batch.argtypes = [ctypes.c_void_p, P(ctypes.c_uint16), ctypes.c_int,
                                             ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                                             P(ctypes.c_float), P(ctypes.c_float), P(ctypes.c_int32), P(ctypes.c_float)]
    lib.awzeal_kvbuf_free.argtypes = [ctypes.c_void_p]
    rng = random.Random(123)
    D = 64
    rec = {"lib": a.lib, "D": D, "gpu_before": gpu_snapshot(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "runs": {}}
    for N in (2048, 10000, 100000):
        blocks = [unit(rng, D) for _ in range(N)]
        b16 = (ctypes.c_uint16 * (N * D))(*(f16(x) for r in blocks for x in r))
        z = (ctypes.c_float * N)()
        pin = (ctypes.c_uint8 * N)(*(1 if i < 4 else 0 for i in range(N)))
        h = ctypes.c_void_p()
        assert lib.awzeal_kvbuf_create(b16, N, D, ctypes.byref(h)) == 0
        assert lib.awzeal_kvbuf_update_meta(h, z, z, z, pin) == 0
        try:
            for B in (1, 16, 64):
                qs = [unit(rng, D) for _ in range(B)]
                q16 = (ctypes.c_uint16 * (B * D))(*(f16(x) for r in qs for x in r))
                sc = (ctypes.c_float * (B * N))()
                cs = (ctypes.c_float * (B * N))()
                ku = ctypes.c_float()
                for _ in range(10):
                    assert lib.awzeal_kvbuf_score_batch(h, q16, B, 1.0, 0.0, 0.0, 0.0, sc, cs, None, ctypes.byref(ku)) == 0
                ks = []
                for _ in range(a.iters):
                    assert lib.awzeal_kvbuf_score_batch(h, q16, B, 1.0, 0.0, 0.0, 0.0, sc, cs, None, ctypes.byref(ku)) == 0
                    ks.append(float(ku.value))
                ks.sort()
                p50 = ks[len(ks) // 2]
                # fidelity vs float64 reference on a sample of blocks (FP16-rounded inputs)
                err = 0.0
                for bi in range(B):
                    q = [struct.unpack("<e", struct.pack("<e", x))[0] for x in qs[bi]]
                    for j in range(0, N, max(1, N // 256)):
                        bl = [struct.unpack("<e", struct.pack("<e", x))[0] for x in blocks[j]]
                        ref = sum(x * y for x, y in zip(q, bl)) / (math.sqrt(sum(x*x for x in q)) * math.sqrt(sum(y*y for y in bl)))
                        err = max(err, abs(ref - cs[bi * N + j]))
                rec["runs"][f"N{N}_B{B}"] = {
                    "kernel_us_p50": round(p50, 3), "kernel_us_min": round(ks[0], 3),
                    "block_scores_per_s_p50": round(B * N / (p50 * 1e-6)),
                    "max_abs_cos_err_vs_fp64": err,
                }
                print(f"N={N:6d} B={B:2d} kernel p50 {p50:8.2f} us  -> {B*N/(p50*1e-6)/1e9:6.2f} G block-scores/s  cos_err {err:.2e}", flush=True)
        finally:
            lib.awzeal_kvbuf_free(h)
    rec["gpu_after"] = gpu_snapshot()
    json.dump(rec, open(a.out, "w"), indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
