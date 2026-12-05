#!/usr/bin/env python3
"""test_awzeal_qwen4_moe.py — Exact GPU numerical parity + 40-layer silicon benchmark for libawzeal_qwen4_moe.so."""
from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import awzeal_quant as aq


class AwzealQwen4BenchResult(ctypes.Structure):
    _fields_ = [
        ("ok", ctypes.c_int),
        ("vram_allocated_gb", ctypes.c_double),
        ("eager_ms_per_tok", ctypes.c_double),
        ("eager_tok_s", ctypes.c_double),
        ("graph_ms_per_tok", ctypes.c_double),
        ("graph_tok_s", ctypes.c_double),
        ("graph_with_ple_overlap_ms", ctypes.c_double),
        ("graph_with_ple_overlap_tok_s", ctypes.c_double),
        ("lm_head_ms", ctypes.c_double),
        ("effective_bw_gbs", ctypes.c_double),
    ]


def load_lib(so_path: str | Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    lib.awzeal_qwen4_test_moe_layer.argtypes = [
        ctypes.c_void_p,  # x
        ctypes.c_void_p,  # w_router
        ctypes.c_void_p,  # w_sh_gate
        ctypes.c_void_p,  # gate_ptq
        ctypes.c_void_p,  # up_ptq
        ctypes.c_void_p,  # down_ptq
        ctypes.c_void_p,  # sh_gate_q8
        ctypes.c_void_p,  # sh_up_q8
        ctypes.c_void_p,  # sh_down_q8
        ctypes.c_void_p,  # topk_ids_out
        ctypes.c_void_p,  # topk_w_out
        ctypes.c_void_p,  # y_out
    ]
    lib.awzeal_qwen4_test_moe_layer.restype = ctypes.c_int
    lib.awzeal_qwen4_bench_40layer.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(AwzealQwen4BenchResult),
    ]
    lib.awzeal_qwen4_bench_40layer.restype = ctypes.c_int
    return lib


def run_parity_test(lib: ctypes.CDLL) -> dict:
    """Prove exact GPU parity: awzeal_quant PTQ1_0 + Q8_0 weights -> fused CUDA top-8 MoE kernel vs NumPy oracle."""
    rng = np.random.default_rng(2026)
    H, I, E = 2048, 512, 256

    x = (rng.standard_normal(H) * 0.5).astype(np.float32)
    w_router = (rng.standard_normal((E, H)) * 0.03).astype(np.float32)
    w_sh_gate = (rng.standard_normal(H) * 0.03).astype(np.float32)

    # Reference top-8 router
    logits = w_router @ x
    ref_ids = np.argsort(-logits)[:8].astype(np.int32)
    lv = logits[ref_ids]
    lv = np.exp(lv - np.max(lv))
    ref_w = (lv / np.sum(lv)).astype(np.float32)
    ref_sh_g = float(1.0 / (1.0 + np.exp(-float(np.dot(w_sh_gate, x)))))

    # Allocate full 256-expert PTQ1_0 buffers, populate the 8 active experts with real quantized weights
    sz_gu_1e = I * (H // 128) * 28
    sz_dn_1e = H * (I // 128) * 28
    gate_buf = np.zeros(E * sz_gu_1e, dtype=np.uint8)
    up_buf = np.zeros(E * sz_gu_1e, dtype=np.uint8)
    down_buf = np.zeros(E * sz_dn_1e, dtype=np.uint8)

    # Quantize x into the exact same Q8_0 activation grid for exact kernel parity
    def sim_q8_act(v: np.ndarray) -> np.ndarray:
        b = v.reshape(-1, 32)
        d = np.max(np.abs(b), axis=1, keepdims=True) / 127.0
        inv = np.where(d > 0, 1.0 / d, 0.0)
        q = np.clip(np.rint(b * inv), -127, 127)
        return (q * d).reshape(-1).astype(np.float32)

    x_q = sim_q8_act(x)
    y_ref = np.zeros(H, dtype=np.float32)

    for s, eid in enumerate(ref_ids):
        wg = (rng.standard_normal((I, H)) * 0.04).astype(np.float32)
        wu = (rng.standard_normal((I, H)) * 0.04).astype(np.float32)
        wd = (rng.standard_normal((H, I)) * 0.04).astype(np.float32)

        tg, sg = aq.quantize_ternary_opt(wg, iters=6)
        tu, su = aq.quantize_ternary_opt(wu, iters=6)
        td, sd = aq.quantize_ternary_opt(wd, iters=6)

        bg = aq.pack_ptq1_0(tg, sg)
        bu = aq.pack_ptq1_0(tu, su)
        bd = aq.pack_ptq1_0(td, sd)
        gate_buf[eid * sz_gu_1e : (eid + 1) * sz_gu_1e] = np.frombuffer(bg, dtype=np.uint8)
        up_buf[eid * sz_gu_1e : (eid + 1) * sz_gu_1e] = np.frombuffer(bu, dtype=np.uint8)
        down_buf[eid * sz_dn_1e : (eid + 1) * sz_dn_1e] = np.frombuffer(bd, dtype=np.uint8)

        wg_dq = aq.unpack_ptq1_0(bg, (I, H))
        wu_dq = aq.unpack_ptq1_0(bu, (I, H))
        wd_dq = aq.unpack_ptq1_0(bd, (H, I))
        g_out = wg_dq @ x_q
        u_out = wu_dq @ x_q
        h_mid = (g_out / (1.0 + np.exp(-g_out))) * u_out
        y_ref += ref_w[s] * (wd_dq @ sim_q8_act(h_mid))

    # Shared expert in Q8_0
    def unpack_q8(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
        m, k = shape
        buf = np.frombuffer(raw, dtype=np.uint8).reshape(m, k // 32, 34)
        sc = buf[:, :, :2].copy().view(np.float16).astype(np.float32)
        qs = buf[:, :, 2:].view(np.int8).astype(np.float32)
        return (qs * sc).reshape(m, k)

    wsg = (rng.standard_normal((I, H)) * 0.04).astype(np.float32)
    wsu = (rng.standard_normal((I, H)) * 0.04).astype(np.float32)
    wsd = (rng.standard_normal((H, I)) * 0.04).astype(np.float32)
    bsg, bsu, bsd = aq.pack_q8_0(wsg), aq.pack_q8_0(wsu), aq.pack_q8_0(wsd)
    sg_arr = np.frombuffer(bsg, dtype=np.uint8).copy()
    su_arr = np.frombuffer(bsu, dtype=np.uint8).copy()
    sd_arr = np.frombuffer(bsd, dtype=np.uint8).copy()

    g_sh = unpack_q8(bsg, (I, H)) @ x_q
    u_sh = unpack_q8(bsu, (I, H)) @ x_q
    h_sh = (g_sh / (1.0 + np.exp(-g_sh))) * u_sh
    y_ref += ref_sh_g * (unpack_q8(bsd, (H, I)) @ sim_q8_act(h_sh))

    gpu_ids = np.zeros(8, dtype=np.int32)
    gpu_w = np.zeros(9, dtype=np.float32)
    gpu_y = np.zeros(H, dtype=np.float32)

    rc = lib.awzeal_qwen4_test_moe_layer(
        x.ctypes.data,
        w_router.ctypes.data,
        w_sh_gate.ctypes.data,
        gate_buf.ctypes.data,
        up_buf.ctypes.data,
        down_buf.ctypes.data,
        sg_arr.ctypes.data,
        su_arr.ctypes.data,
        sd_arr.ctypes.data,
        gpu_ids.ctypes.data,
        gpu_w.ctypes.data,
        gpu_y.ctypes.data,
    )
    assert rc == 0, f"CUDA test_moe_layer rc={rc}"
    assert np.array_equal(gpu_ids, ref_ids), f"router top-8 mismatch: {gpu_ids} != {ref_ids}"

    max_w_err = float(np.max(np.abs(gpu_w[:8] - ref_w)))
    sh_w_err = abs(float(gpu_w[8]) - ref_sh_g)
    rel_y_err = float(np.linalg.norm(gpu_y - y_ref) / max(np.linalg.norm(y_ref), 1e-12))
    max_y_err = float(np.max(np.abs(gpu_y - y_ref)))
    assert max_w_err < 1e-5, f"router weights err={max_w_err}"
    assert sh_w_err < 1e-5, f"shared gate err={sh_w_err}"
    assert rel_y_err < 2e-3, f"MoE output rel_err={rel_y_err} max_err={max_y_err}"

    return {
        "parity_ok": True,
        "topk_ids_exact_match": True,
        "router_max_abs_err": round(max_w_err, 8),
        "moe_output_rel_err": round(rel_y_err, 6),
        "moe_output_max_abs_err": round(max_y_err, 6),
    }


def main() -> int:
    so = sys.argv[1] if len(sys.argv) > 1 else "/opt/awzeal/out-bonsai/libawzeal_qwen4_moe.so"
    run_bench = "--bench" in sys.argv
    attend = 2048
    for a in sys.argv:
        if a.startswith("--attend="):
            attend = int(a.split("=", 1)[1])

    lib = load_lib(so)
    report = {"so": so, "parity": run_parity_test(lib)}
    if run_bench:
        res = AwzealQwen4BenchResult()
        rc = lib.awzeal_qwen4_bench_40layer(10, 100, attend, ctypes.byref(res))
        assert rc == 0 and res.ok == 1, f"bench failed rc={rc}"
        report["bench_40layer"] = {
            "qsa_attend_tokens": attend,
            "vram_allocated_gb": round(res.vram_allocated_gb, 2),
            "eager_ms_per_tok": round(res.eager_ms_per_tok, 3),
            "eager_tok_s": round(res.eager_tok_s, 2),
            "cuda_graph_ms_per_tok": round(res.graph_ms_per_tok, 3),
            "cuda_graph_tok_s": round(res.graph_tok_s, 2),
            "cuda_graph_ple_overlap_ms": round(res.graph_with_ple_overlap_ms, 3),
            "cuda_graph_ple_overlap_tok_s": round(res.graph_with_ple_overlap_tok_s, 2),
            "lm_head_ms": round(res.lm_head_ms, 3),
            "effective_bw_gbs": round(res.effective_bw_gbs, 1),
        }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
