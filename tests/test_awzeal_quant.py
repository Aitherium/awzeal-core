#!/usr/bin/env python3
"""test_awzeal_quant.py — Bit-exact C/GGUF parity & solver verification for awzeal_quant.py."""
from __future__ import annotations

import ctypes
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

import awzeal_quant as aq

# Exact verbatim scalar decode + FWHT oracle lifted from src/portable/bonsai.c
_C_ORACLE_SRC = r"""
#include <stdint.h>
#include <math.h>

#define TYPE_Q1_0   41
#define TYPE_PQ2_0  142
#define TYPE_PTQ1_0 143

static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 31;
    uint32_t m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 1;
            while (!(m & 1024)) { m <<= 1; e--; }
            m &= 1023;
            u = s | ((e + 112) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | (255u << 23) | (m << 13);
    } else {
        u = s | ((e + 112) << 23) | (m << 13);
    }
    union { uint32_t i; float f; } v;
    v.i = u;
    return v.f;
}

static float blk_d(const uint8_t *b, uint32_t type) {
    const uint8_t *p = type == TYPE_PTQ1_0 ? b + 26 : b;
    return f16_to_f32((uint16_t)(p[0] | (p[1] << 8)));
}

static int blk_code(const uint8_t *b, uint32_t type, int e) {
    if (type == TYPE_PTQ1_0) {
        int byte, n;
        if (e < 80) { byte = b[e & 15]; n = e >> 4; }
        else if (e < 120) { byte = b[16 + ((e - 80) & 7)]; n = (e - 80) >> 3; }
        else { byte = b[24 + ((e - 120) & 1)]; n = (e - 120) >> 1; }
        int m = 1;
        for (int i = 0; i < n; i++) m *= 3;
        return ((((byte * m) & 0xFF)) * 3 >> 8) - 1;
    }
    if (type == TYPE_Q1_0) return (b[2 + (e >> 3)] >> (e & 7)) & 1 ? 1 : -1;
    return ((b[2 + e / 4] >> ((e % 4) * 2)) & 3) - 1;
}

void oracle_dequant(const uint8_t *raw, uint32_t type, int64_t n_elem, float *out) {
    int64_t bs = (type == TYPE_PTQ1_0) ? 28 : (type == TYPE_PQ2_0 ? 34 : 18);
    int64_t nb = n_elem / 128;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t *wb = raw + b * bs;
        float d = blk_d(wb, type);
        for (int j = 0; j < 128; j++) {
            out[b * 128 + j] = (float)blk_code(wb, type, j) * d;
        }
    }
}

void oracle_fwht(float *x, int64_t n) {
    float sc = (float)(1.0 / sqrt((double)n));
    for (int64_t i = 0; i < n; i++) x[i] *= sc;
    for (int64_t len = 1; len < n; len <<= 1) {
        for (int64_t i = 0; i < n; i += 2 * len) {
            for (int64_t j = 0; j < len; j++) {
                float u = x[i + j], v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
}
"""


@pytest.fixture(scope="module")
def c_oracle(tmp_path_factory: pytest.TempPathFactory) -> ctypes.CDLL:
    d = tmp_path_factory.mktemp("bonsai_c_oracle")
    c_path = d / "oracle.c"
    so_path = d / "liboracle.so"
    c_path.write_text(_C_ORACLE_SRC, encoding="utf-8")
    subprocess.run(
        ["gcc", "-O2", "-shared", "-fPIC", str(c_path), "-lm", "-o", str(so_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.oracle_dequant.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int64, ctypes.c_void_p]
    lib.oracle_fwht.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    return lib


@pytest.mark.parametrize("gtype", [aq.TYPE_PTQ1_0, aq.TYPE_PQ2_0, aq.TYPE_Q1_0])
def test_bit_exact_against_bonsai_c_oracle(c_oracle: ctypes.CDLL, gtype: int) -> None:
    rng = np.random.default_rng(100 + gtype)
    rows, cols = 12, 512
    w = rng.standard_normal((rows, cols)).astype(np.float32) * 0.05
    if gtype == aq.TYPE_Q1_0:
        trits = np.where(w >= 0, 1, -1).astype(np.int8)
        scales = np.mean(np.abs(w.reshape(rows, cols // 128, 128)), axis=2).astype(np.float16)
        raw = aq.pack_q1_0(trits, scales)
        py_rec = aq.unpack_q1_0(raw, (rows, cols))
    else:
        trits, scales = aq.quantize_ternary_opt(w, iters=8)
        raw = aq.pack_ptq1_0(trits, scales) if gtype == aq.TYPE_PTQ1_0 else aq.pack_pq2_0(trits, scales)
        py_rec = aq.unpack_ptq1_0(raw, (rows, cols)) if gtype == aq.TYPE_PTQ1_0 else aq.unpack_pq2_0(raw, (rows, cols))

    c_out = np.empty((rows, cols), dtype=np.float32)
    raw_buf = np.frombuffer(raw, dtype=np.uint8)
    c_oracle.oracle_dequant(raw_buf.ctypes.data, gtype, rows * cols, c_out.ctypes.data)

    assert np.array_equal(c_out, py_rec), f"type={gtype} C oracle != Python unpack max_diff={np.max(np.abs(c_out - py_rec))}"


def test_fwht_matches_bonsai_c_oracle(c_oracle: ctypes.CDLL) -> None:
    rng = np.random.default_rng(77)
    for bsize in (128, 512, 1024):
        x = rng.standard_normal(bsize).astype(np.float32)
        y_py = aq.fwht_block(x, bsize)
        y_c = x.copy()
        c_oracle.oracle_fwht(y_c.ctypes.data, bsize)
        assert float(np.max(np.abs(y_py - y_c))) < 1e-6


def test_qwen4_mote_policy_classification() -> None:
    pol = aq.POLICIES["qwen4-mote"]
    cases = [
        ("model.layers.0.mlp.experts.42.gate_proj.weight", (512, 2048), aq.TYPE_PTQ1_0, True),
        ("model.layers.3.mlp.experts.255.down_proj.weight", (2048, 512), aq.TYPE_PTQ1_0, True),
        ("model.layers.0.mlp.shared_expert.up_proj.weight", (512, 2048), aq.TYPE_Q8_0, False),
        ("model.layers.3.self_attn.q_proj.weight", (4096, 2048), aq.TYPE_Q8_0, False),
        ("model.layers.0.mlp.gate.weight", (256, 2048), aq.TYPE_F32, False),
        ("model.layers.0.hc_alpha.weight", (4, 256), aq.TYPE_F32, False),
        ("model.layers.0.linear_attn.ssm_alpha.weight", (32, 2048), aq.TYPE_F32, False),
        ("model.layers.2.ple_conv1d.weight", (2048, 4), aq.TYPE_F32, False),
        ("model.layers.3.self_attn.indexer_q.weight", (512, 2048), aq.TYPE_F32, False),
        ("model.layers.2.per_layer_token_embd.weight", (1024, 2048), aq.TYPE_Q8_0, False),
        ("model.embed_tokens.weight", (1024, 2048), aq.TYPE_Q8_0, False),
        ("lm_head.weight", (1024, 2048), aq.TYPE_Q8_0, False),
    ]
    for name, shape, exp_type, exp_had in cases:
        got_type, got_had = pol.classify(name, shape)
        assert (got_type, got_had) == (exp_type, exp_had), f"{name}: got {(got_type, got_had)} != {(exp_type, exp_had)}"


def test_end_to_end_safetensors_to_awzeal_gguf(tmp_path: Path) -> None:
    rng = np.random.default_rng(999)
    # Write a minimal BF16 SafeTensors shard simulating Qwen4 MoE layers
    tensors = {
        "model.layers.0.mlp.experts.0.gate_proj.weight": rng.standard_normal((64, 512)).astype(np.float32) * 0.03,
        "model.layers.0.mlp.gate.weight": rng.standard_normal((16, 512)).astype(np.float32) * 0.02,
        "model.layers.0.self_attn.q_proj.weight": rng.standard_normal((64, 512)).astype(np.float32) * 0.03,
        "model.layers.0.input_layernorm.weight": np.ones((512,), dtype=np.float32),
    }
    shard = tmp_path / "model.safetensors"
    hdr = {}
    body = bytearray()
    for name, arr in tensors.items():
        # Encode as BF16
        u32 = arr.view(np.uint32)
        bf16 = (u32 >> 16).astype(np.uint16).tobytes()
        s = len(body)
        body += bf16
        hdr[name] = {"dtype": "BF16", "shape": list(arr.shape), "data_offsets": [s, len(body)]}
    hbytes = json.dumps(hdr).encode("utf-8")
    with open(shard, "wb") as fp:
        fp.write(struct.pack("<Q", len(hbytes)) + hbytes + body)

    out_gguf = tmp_path / "qwen4_tiny_mote.gguf"
    rc = aq.main(["quantize", str(tmp_path), "-o", str(out_gguf), "--policy", "qwen4-mote", "--hadamard-block", "512"])
    assert rc == 0
    assert out_gguf.exists()

    data = out_gguf.read_bytes()
    magic, ver, n_tensors, n_kv = struct.unpack_from("<IIQQ", data, 0)
    assert magic == aq.GGUF_MAGIC
    assert ver == 3
    assert n_tensors == 4
    assert n_kv >= 10
    assert b"prism.hadamard.block_size" in data
    assert b"prism.hadamard.weight_names" in data
    assert b"model.layers.0.mlp.experts.0.gate_proj.weight" in data
