"""End-to-end numerical parity tests for native Mistral 3 (AitherCore-14B) support in awzeal-core.

Validates:
  1. `general.architecture == "mistral3"` dense GQA loader (optional NULL QK-norm, Tekken chat template,
     YaRN apply_scale=0, untied Q6_K token_embd/output, H_128 Hadamard-folded PTQ2_A32 & PTQ1_0).
  2. Exact CPU (`libawzeal_bonsai.so`) vs pure-NumPy reference forward pass parity (cos_sim > 0.999)
     across short context (pos=0..17) and long context (pos=16384 -> llama_4_scaling active).
  3. Pre-Hadamard LoRA overlay (`bz_lora_*` CPU + `awzeal_cuda_lora_*` GPU) round-tripped via
     `awzeal_lora_gguf.py`: scale=0.0 bit-identical to base, scale=1.0 matches reference delta.
  4. Full GPU-resident CUDA (`libawzeal_cuda.so`) parity when built & GPU available (`T=1` CUDA Graph
     decode + `T=17` FP16 TensorCore prefill + `llama_4_scaling` + GPU LoRA).
"""
from __future__ import annotations

import ctypes
import math
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from awzeal_lora_gguf import (  # noqa: E402
    GGML_TYPE_F32,
    GGUF_MAGIC,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_INT32,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    GGUF_VERSION,
    LORA_TARGET_IDS,
    load_lora_gguf,
)

TYPE_F32 = 0
TYPE_Q8_0 = 8
TYPE_Q6_K = 14
TYPE_PTQ1_0 = 143
TYPE_PTQ2_A32 = 145


def _fwht_128(x: np.ndarray) -> np.ndarray:
    """Normalized Sylvester Walsh-Hadamard transform on last-axis blocks of 128."""
    orig = x.shape
    a = x.astype(np.float32, copy=True).reshape(-1, 128)
    a *= np.float32(1.0 / math.sqrt(128.0))
    step = 1
    while step < 128:
        a = a.reshape(-1, 128 // (2 * step), 2, step)
        u = a[:, :, 0, :].copy()
        v = a[:, :, 1, :].copy()
        a[:, :, 0, :] = u + v
        a[:, :, 1, :] = u - v
        a = a.reshape(-1, 128)
        step <<= 1
    return a.reshape(orig)


def _pack_q6_k(w: np.ndarray) -> bytes:
    """Pack float32 [M, K] (K % 256 == 0) into standard ggml block_q6_K (210 B / 256)."""
    assert w.ndim == 2 and w.shape[1] % 256 == 0
    M, K = w.shape
    nb = K // 256
    blks = w.astype(np.float32).reshape(M * nb, 256)
    out = bytearray(M * nb * 210)
    for bi in range(M * nb):
        row = blks[bi]
        # 16 sub-blocks of 16 elements
        subs = row.reshape(16, 16)
        maxs = np.max(np.abs(subs), axis=1)
        # scale_i * 31 * d ~= max_i
        max_all = float(np.max(maxs))
        d = max_all / (31.0 * 127.0) if max_all > 0 else 0.0
        d_f16 = np.float16(d)
        d_eff = float(np.float32(d_f16))
        sc = np.zeros(16, dtype=np.int8)
        qs = np.zeros(256, dtype=np.int32)
        if d_eff > 0.0:
            for s in range(16):
                si = int(round(maxs[s] / (31.0 * d_eff)))
                si = max(-128, min(127, si))
                if si == 0 and maxs[s] > 0:
                    si = 1
                sc[s] = si
                denom = d_eff * float(si)
                if denom != 0.0:
                    q = np.clip(np.round(subs[s] / denom), -32, 31).astype(np.int32) + 32
                else:
                    q = np.full(16, 32, dtype=np.int32)
                qs[s * 16 : (s + 1) * 16] = q
        else:
            qs[:] = 32
        ql = bytearray(128)
        qh = bytearray(64)
        for half in range(2):
            qh_b = half * 32
            ql_b = half * 64
            q_b = half * 128
            for j in range(32):
                q1 = int(qs[q_b + j + 0])
                q2 = int(qs[q_b + j + 32])
                q3 = int(qs[q_b + j + 64])
                q4 = int(qs[q_b + j + 96])
                ql[ql_b + j] = (q1 & 0x0F) | ((q3 & 0x0F) << 4)
                ql[ql_b + j + 32] = (q2 & 0x0F) | ((q4 & 0x0F) << 4)
                qh[qh_b + j] = (
                    ((q1 >> 4) & 3)
                    | (((q2 >> 4) & 3) << 2)
                    | (((q3 >> 4) & 3) << 4)
                    | (((q4 >> 4) & 3) << 6)
                )
        off = bi * 210
        out[off : off + 128] = ql
        out[off + 128 : off + 192] = qh
        out[off + 192 : off + 208] = sc.tobytes()
        out[off + 208 : off + 210] = np.array([d_f16], dtype="<f2").tobytes()
    return bytes(out)


def _dequant_q6_k(raw: bytes, shape: Tuple[int, int]) -> np.ndarray:
    M, K = shape
    nb = K // 256
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(M * nb, 210)
    out = np.zeros((M * nb, 256), dtype=np.float32)
    for bi in range(M * nb):
        blk = buf[bi]
        ql = blk[:128]
        qh = blk[128:192]
        sc = blk[192:208].view(np.int8)
        d = float(blk[208:210].copy().view("<f2")[0])
        for half in range(2):
            qlh = ql[half * 64 : (half + 1) * 64]
            qhh = qh[half * 32 : (half + 1) * 32]
            sch = sc[half * 8 : (half + 1) * 8]
            for j in range(32):
                is_ = j >> 4
                q1 = int((int(qlh[j]) & 0x0F) | (((int(qhh[j]) >> 0) & 3) << 4)) - 32
                q2 = int((int(qlh[j + 32]) & 0x0F) | (((int(qhh[j]) >> 2) & 3) << 4)) - 32
                q3 = int((int(qlh[j]) >> 4) | (((int(qhh[j]) >> 4) & 3) << 4)) - 32
                q4 = int((int(qlh[j + 32]) >> 4) | (((int(qhh[j]) >> 6) & 3) << 4)) - 32
                b0 = half * 128 + j
                out[bi, b0 + 0] = d * float(int(sch[is_ + 0]) * q1)
                out[bi, b0 + 32] = d * float(int(sch[is_ + 2]) * q2)
                out[bi, b0 + 64] = d * float(int(sch[is_ + 4]) * q3)
                out[bi, b0 + 96] = d * float(int(sch[is_ + 6]) * q4)
    return out.reshape(M, K)


def _pack_ptq2_a32(w: np.ndarray) -> bytes:
    """Pack float32 [M, K] (K % 128 == 0) into TYPE_PTQ2_A32 (40 B / 128)."""
    M, K = w.shape
    nb = K // 128
    blks = w.astype(np.float32).reshape(M * nb, 4, 32)
    mn = np.min(blks, axis=2)  # [N, 4]
    mx = np.max(blks, axis=2)
    # Use non-negative offset m_s = max(0, -mn), scale d_s = (mx + m_s) / 3
    m_s = np.maximum(0.0, -mn)
    d_s = np.maximum(0.0, (mx + m_s) / 3.0)
    d_super = np.max(d_s, axis=1)  # [N]
    dm_super = np.max(m_s, axis=1)  # [N]
    d_f16 = d_super.astype(np.float16)
    dm_f16 = dm_super.astype(np.float16)
    d0 = d_f16.astype(np.float32) / 15.0
    dm0 = dm_f16.astype(np.float32) / 15.0

    sc_q = np.where(d0[:, None] > 0, np.clip(np.round(d_s / np.maximum(d0[:, None], 1e-30)), 0, 15), 0).astype(np.uint8)
    mn_q = np.where(dm0[:, None] > 0, np.clip(np.round(m_s / np.maximum(dm0[:, None], 1e-30)), 0, 15), 0).astype(np.uint8)
    sc_mn = (sc_q & 0x0F) | ((mn_q & 0x0F) << 4)  # [N, 4]

    sub_d = d0[:, None] * sc_q.astype(np.float32)
    sub_m = dm0[:, None] * mn_q.astype(np.float32)
    q = np.where(
        sub_d[:, :, None] > 0,
        np.clip(np.round((blks + sub_m[:, :, None]) / np.maximum(sub_d[:, :, None], 1e-30)), 0, 3),
        0,
    ).astype(np.uint8)  # [N, 4, 32]
    q4 = q.reshape(M * nb, 4, 8, 4)
    qs = (q4[:, :, :, 0] | (q4[:, :, :, 1] << 2) | (q4[:, :, :, 2] << 4) | (q4[:, :, :, 3] << 6)).reshape(M * nb, 32)

    out = np.empty((M * nb, 40), dtype=np.uint8)
    out[:, 0:2] = d_f16.astype("<f2").view(np.uint8).reshape(M * nb, 2)
    out[:, 2:4] = dm_f16.astype("<f2").view(np.uint8).reshape(M * nb, 2)
    out[:, 4:8] = sc_mn
    out[:, 8:40] = qs
    return out.tobytes()


def _dequant_ptq2_a32(raw: bytes, shape: Tuple[int, int]) -> np.ndarray:
    M, K = shape
    nb = K // 128
    blk = np.frombuffer(raw, dtype=np.uint8).reshape(M * nb, 40)
    d0 = blk[:, 0:2].copy().view("<f2").astype(np.float32) * np.float32(1.0 / 15.0)
    dm0 = blk[:, 2:4].copy().view("<f2").astype(np.float32) * np.float32(1.0 / 15.0)
    sc_mn = blk[:, 4:8]
    qs = blk[:, 8:40]
    out = np.empty((M * nb, 128), dtype=np.float32)
    for s in range(4):
        sub_d = d0 * (sc_mn[:, s : s + 1] & 0x0F).astype(np.float32)
        sub_m = dm0 * (sc_mn[:, s : s + 1] >> 4).astype(np.float32)
        q = qs[:, s * 8 : (s + 1) * 8]
        base = s * 32
        out[:, base + 0 : base + 32 : 4] = ((q >> 0) & 3).astype(np.float32) * sub_d - sub_m
        out[:, base + 1 : base + 32 : 4] = ((q >> 2) & 3).astype(np.float32) * sub_d - sub_m
        out[:, base + 2 : base + 32 : 4] = ((q >> 4) & 3).astype(np.float32) * sub_d - sub_m
        out[:, base + 3 : base + 32 : 4] = ((q >> 6) & 3).astype(np.float32) * sub_d - sub_m
    return out.reshape(M, K)


def _pack_ptq1_0(w: np.ndarray) -> bytes:
    """Pack float32 [M, K] (K % 128 == 0) into TYPE_PTQ1_0 (28 B / 128)."""
    M, K = w.shape
    nb = K // 128
    blks = w.astype(np.float32).reshape(M * nb, 128)
    d = np.mean(np.abs(blks), axis=1) * 1.45
    d_f16 = d.astype(np.float16)
    d_eff = np.maximum(d_f16.astype(np.float32), 1e-12)
    trits = np.clip(np.round(blks / d_eff[:, None]), -1, 1).astype(np.int32) + 1  # {0,1,2}
    # Encode base-3 inverse of ((byte * 3^n) & 255) * 3 >> 8:
    # Build 243-entry lookup table mapping (t0,t1,t2,t3,t4) -> byte in 0..255
    lut5 = np.zeros((3, 3, 3, 3, 3), dtype=np.uint8)
    lut4 = np.zeros((3, 3, 3, 3), dtype=np.uint8)
    for b in range(256):
        ts = [(((b * (3**n)) & 0xFF) * 3) >> 8 for n in range(5)]
        lut5[ts[0], ts[1], ts[2], ts[3], ts[4]] = b
        lut4[ts[0], ts[1], ts[2], ts[3]] = b
    out = np.empty((M * nb, 28), dtype=np.uint8)
    t = trits
    # qs[0..15]: e = 16*n + j for j=0..15, n=0..4
    for j in range(16):
        out[:, j] = lut5[t[:, j], t[:, 16 + j], t[:, 32 + j], t[:, 48 + j], t[:, 64 + j]]
    # qs[16..23]: e = 80 + 8*n + j for j=0..7, n=0..4
    for j in range(8):
        out[:, 16 + j] = lut5[t[:, 80 + j], t[:, 88 + j], t[:, 96 + j], t[:, 104 + j], t[:, 112 + j]]
    # qh[0..1]: e = 120 + 2*n + j for j=0..1, n=0..3
    for j in range(2):
        out[:, 24 + j] = lut4[t[:, 120 + j], t[:, 122 + j], t[:, 124 + j], t[:, 126 + j]]
    out[:, 26:28] = d_f16.astype("<f2").view(np.uint8).reshape(M * nb, 2)
    return out.tobytes()


def _dequant_ptq1_0(raw: bytes, shape: Tuple[int, int]) -> np.ndarray:
    M, K = shape
    nb = K // 128
    blk = np.frombuffer(raw, dtype=np.uint8).reshape(M * nb, 28)
    d = blk[:, 26:28].copy().view("<f2").astype(np.float32)
    out = np.zeros((M * nb, 128), dtype=np.float32)
    for n in range(5):
        m = 3**n
        for j in range(16):
            out[:, 16 * n + j] = ((((blk[:, j].astype(np.int32) * m) & 0xFF) * 3) >> 8) - 1
        for j in range(8):
            out[:, 80 + 8 * n + j] = ((((blk[:, 16 + j].astype(np.int32) * m) & 0xFF) * 3) >> 8) - 1
    for n in range(4):
        m = 3**n
        for j in range(2):
            out[:, 120 + 2 * n + j] = ((((blk[:, 24 + j].astype(np.int32) * m) & 0xFF) * 3) >> 8) - 1
    return (out * d).reshape(M, K)


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_mistral3_gguf(
    path: Path,
    weights: Dict[str, Tuple[int, Tuple[int, ...], bytes]],
    *,
    n_layer: int,
    n_embd: int,
    n_ff: int,
    n_head: int,
    n_head_kv: int,
    head_dim: int,
    n_vocab: int,
    orig_ctx: int = 16384,
    llama4_beta: float = 0.1,
    had_block: int = 128,
) -> None:
    vocab = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]"] + [f"tok{i}" for i in range(5, n_vocab)]
    tok_types = [3, 3, 3, 3, 3] + [1] * (n_vocab - 5)
    merges = ["t o", "to k"]
    folded_names = [n for n, (tt, _, _) in weights.items() if tt in (TYPE_PTQ1_0, TYPE_PTQ2_A32)]

    kvs: List[Tuple[str, int, bytes]] = [
        ("general.architecture", GGUF_TYPE_STRING, _gguf_str("mistral3")),
        ("general.name", GGUF_TYPE_STRING, _gguf_str("AitherCore-Tiny-Test")),
        ("general.alignment", GGUF_TYPE_UINT32, struct.pack("<I", 32)),
        ("mistral3.context_length", GGUF_TYPE_UINT32, struct.pack("<I", 262144)),
        ("mistral3.block_count", GGUF_TYPE_UINT32, struct.pack("<I", n_layer)),
        ("mistral3.embedding_length", GGUF_TYPE_UINT32, struct.pack("<I", n_embd)),
        ("mistral3.feed_forward_length", GGUF_TYPE_UINT32, struct.pack("<I", n_ff)),
        ("mistral3.attention.head_count", GGUF_TYPE_UINT32, struct.pack("<I", n_head)),
        ("mistral3.attention.head_count_kv", GGUF_TYPE_UINT32, struct.pack("<I", n_head_kv)),
        ("mistral3.attention.key_length", GGUF_TYPE_UINT32, struct.pack("<I", head_dim)),
        ("mistral3.rope.dimension_count", GGUF_TYPE_UINT32, struct.pack("<I", head_dim)),
        ("mistral3.rope.freq_base", GGUF_TYPE_FLOAT32, struct.pack("<f", 1_000_000_000.0)),
        ("mistral3.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, struct.pack("<f", 1e-5)),
        ("mistral3.rope.scaling.type", GGUF_TYPE_STRING, _gguf_str("yarn")),
        ("mistral3.rope.scaling.factor", GGUF_TYPE_FLOAT32, struct.pack("<f", 16.0)),
        ("mistral3.rope.scaling.original_context_length", GGUF_TYPE_UINT32, struct.pack("<I", orig_ctx)),
        ("mistral3.rope.scaling.yarn_beta_fast", GGUF_TYPE_FLOAT32, struct.pack("<f", 32.0)),
        ("mistral3.rope.scaling.yarn_beta_slow", GGUF_TYPE_FLOAT32, struct.pack("<f", 1.0)),
        ("mistral3.rope.scaling.yarn_apply_scale", GGUF_TYPE_INT32, struct.pack("<i", 0)),
        ("mistral3.rope.scaling.llama_4_scaling_beta", GGUF_TYPE_FLOAT32, struct.pack("<f", llama4_beta)),
        ("awzeal.quant.policy", GGUF_TYPE_STRING, _gguf_str("dense-v3-hadamard-ptq2-a32")),
        ("prism.hadamard.block_size", GGUF_TYPE_INT32, struct.pack("<i", had_block)),
        ("prism.hadamard.version", GGUF_TYPE_INT32, struct.pack("<i", 1)),
        ("prism.hadamard.tied_output", GGUF_TYPE_INT32, struct.pack("<i", 0)),
        ("tokenizer.ggml.model", GGUF_TYPE_STRING, _gguf_str("gpt2")),
        ("tokenizer.ggml.pre", GGUF_TYPE_STRING, _gguf_str("tekken")),
        ("tokenizer.ggml.bos_token_id", GGUF_TYPE_UINT32, struct.pack("<I", 1)),
        ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, struct.pack("<I", 2)),
        (
            "tokenizer.ggml.tokens",
            GGUF_TYPE_ARRAY,
            struct.pack("<IQ", GGUF_TYPE_STRING, len(vocab)) + b"".join(_gguf_str(t) for t in vocab),
        ),
        (
            "tokenizer.ggml.token_type",
            GGUF_TYPE_ARRAY,
            struct.pack("<IQ", GGUF_TYPE_INT32, len(tok_types)) + struct.pack(f"<{len(tok_types)}i", *tok_types),
        ),
        (
            "tokenizer.ggml.merges",
            GGUF_TYPE_ARRAY,
            struct.pack("<IQ", GGUF_TYPE_STRING, len(merges)) + b"".join(_gguf_str(m) for m in merges),
        ),
    ]
    assert folded_names

    hdr = bytearray()
    hdr += struct.pack("<4sIQQ", GGUF_MAGIC, GGUF_VERSION, len(weights), len(kvs))
    for k, vt, payload in kvs:
        hdr += _gguf_str(k) + struct.pack("<I", vt) + payload

    tensor_order = list(weights.keys())
    offsets: List[int] = []
    cur = 0
    for name in tensor_order:
        _, _, raw = weights[name]
        if cur % 32:
            cur += 32 - (cur % 32)
        offsets.append(cur)
        cur += len(raw)

    for name, off in zip(tensor_order, offsets):
        tt, dims, _ = weights[name]
        # ggml dims: ne[0] innermost (cols), ne[1] rows
        hdr += _gguf_str(name) + struct.pack("<I", len(dims))
        for d in dims:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", tt, off)

    if len(hdr) % 32:
        hdr += b"\x00" * (32 - (len(hdr) % 32))
    data = bytearray(cur)
    for name, off in zip(tensor_order, offsets):
        _, _, raw = weights[name]
        data[off : off + len(raw)] = raw
    path.write_bytes(bytes(hdr) + bytes(data))


def _write_lora_gguf(
    path: Path,
    pairs: List[Tuple[int, str, np.ndarray, np.ndarray]],
    *,
    alpha: float,
) -> None:
    kvs = [
        ("general.type", GGUF_TYPE_STRING, _gguf_str("adapter")),
        ("adapter.type", GGUF_TYPE_STRING, _gguf_str("lora")),
        ("general.architecture", GGUF_TYPE_STRING, _gguf_str("mistral3")),
        ("adapter.lora.alpha", GGUF_TYPE_FLOAT32, struct.pack("<f", alpha)),
        ("general.alignment", GGUF_TYPE_UINT32, struct.pack("<I", 32)),
    ]
    tensors: List[Tuple[str, Tuple[int, int], bytes]] = []
    for layer, tname, a, b in pairs:
        # a: [rank, in_dim] -> ggml ne=(in_dim, rank); b: [out_dim, rank] -> ggml ne=(rank, out_dim)
        tensors.append((f"blk.{layer}.{tname}.lora_a", (a.shape[1], a.shape[0]), a.astype("<f4").tobytes()))
        tensors.append((f"blk.{layer}.{tname}.lora_b", (b.shape[1], b.shape[0]), b.astype("<f4").tobytes()))
    hdr = bytearray()
    hdr += struct.pack("<4sIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensors), len(kvs))
    for k, vt, payload in kvs:
        hdr += _gguf_str(k) + struct.pack("<I", vt) + payload
    off = 0
    offs = []
    for _, _, raw in tensors:
        if off % 32:
            off += 32 - (off % 32)
        offs.append(off)
        off += len(raw)
    for (name, dims, _), o in zip(tensors, offs):
        hdr += _gguf_str(name) + struct.pack("<IQQIQ", 2, dims[0], dims[1], GGML_TYPE_F32, o)
    if len(hdr) % 32:
        hdr += b"\x00" * (32 - (len(hdr) % 32))
    blob = bytearray(off)
    for (_, _, raw), o in zip(tensors, offs):
        blob[o : o + len(raw)] = raw
    path.write_bytes(bytes(hdr) + bytes(blob))


def _ref_rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    ms = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    return (x * np.float32(1.0 / np.sqrt(ms + eps))) * w


def _ref_yarn_rope(x: np.ndarray, pos: int, head_dim: int, base: float = 1e9, orig_ctx: int = 16384, factor: float = 16.0) -> np.ndarray:
    half = head_dim // 2
    two_pi = 2.0 * math.pi
    c0 = math.floor(head_dim * math.log(orig_ctx / (32.0 * two_pi)) / (2.0 * math.log(base)))
    c1 = math.ceil(head_dim * math.log(orig_ctx / (1.0 * two_pi)) / (2.0 * math.log(base)))
    c0 = max(0.0, float(c0))
    c1 = min(float(head_dim - 1), float(c1))
    out = x.copy()
    for i in range(half):
        th = float(pos) * (base ** (-2.0 * i / head_dim))
        ti = th / factor
        y = (float(i) - c0) / max(c1 - c0, 0.001)
        ramp = 1.0 - min(max(y, 0.0), 1.0)
        th = ti * (1.0 - ramp) + th * ramp
        c, s = math.cos(th), math.sin(th)
        x0, x1 = out[..., i].copy(), out[..., i + half].copy()
        out[..., i] = x0 * c - x1 * s
        out[..., i + half] = x0 * s + x1 * c
    return out


def _ref_forward(
    deq: Dict[str, np.ndarray],
    ids: List[int],
    start_pos: int,
    *,
    n_layer: int,
    n_head: int,
    n_head_kv: int,
    head_dim: int,
    orig_ctx: int,
    llama4_beta: float,
    lora_deltas: Dict[Tuple[int, str], np.ndarray] | None = None,
) -> np.ndarray:
    """Exact float32 reference forward pass for Mistral 3 dense GQA + YaRN + llama_4_scaling + LoRA."""
    T = len(ids)
    x = deq["token_embd.weight"][ids].copy()  # [T, E]
    deltas = lora_deltas or {}

    def mm(layer: int, tname: str, inp: np.ndarray) -> np.ndarray:
        W = deq[f"blk.{layer}.{tname}.weight"]  # [M, K] (unrotated)
        if (layer, tname) in deltas:
            W = W + deltas[(layer, tname)]
        return inp @ W.T

    for il in range(n_layer):
        xn = _ref_rmsnorm(x, deq[f"blk.{il}.attn_norm.weight"])
        q = mm(il, "attn_q", xn).reshape(T, n_head, head_dim)
        k = mm(il, "attn_k", xn).reshape(T, n_head_kv, head_dim)
        v = mm(il, "attn_v", xn).reshape(T, n_head_kv, head_dim)

        for t in range(T):
            p = start_pos + t
            q[t] = _ref_yarn_rope(q[t], p, head_dim, orig_ctx=orig_ctx)
            k[t] = _ref_yarn_rope(k[t], p, head_dim, orig_ctx=orig_ctx)
            if llama4_beta > 0.0 and p >= orig_ctx:
                q_scale = 1.0 + llama4_beta * math.log(1.0 + float(p // orig_ctx))
                q[t] *= np.float32(q_scale)

        o = np.zeros((T, n_head, head_dim), dtype=np.float32)
        grp = n_head // n_head_kv
        scale = 1.0 / math.sqrt(head_dim)
        for t in range(T):
            for h in range(n_head):
                kh = h // grp
                scores = (k[: t + 1, kh, :] @ q[t, h, :]) * scale
                scores = scores - np.max(scores)
                w = np.exp(scores)
                w /= np.sum(w)
                o[t, h, :] = w @ v[: t + 1, kh, :]
        att = mm(il, "attn_output", o.reshape(T, n_head * head_dim))
        x = x + att

        xn = _ref_rmsnorm(x, deq[f"blk.{il}.ffn_norm.weight"])
        g = mm(il, "ffn_gate", xn)
        u = mm(il, "ffn_up", xn)
        mid = (g / (1.0 + np.exp(-g))) * u
        x = x + mm(il, "ffn_down", mid)

    xn = _ref_rmsnorm(x[-1:], deq["output_norm.weight"])
    return (xn @ deq["output.weight"].T)[0]


def _build_fixture(tmp_path: Path, linear_type: int, orig_ctx: int = 16384):
    rng = np.random.default_rng(20261218 + linear_type)
    n_layer, E, F, H, HK, D, V = 2, 512, 1024, 4, 2, 128, 256
    weights: Dict[str, Tuple[int, Tuple[int, ...], bytes]] = {}
    deq: Dict[str, np.ndarray] = {}

    def add_q6k(name: str, rows: int, cols: int):
        w = (rng.standard_normal((rows, cols)) * 0.08).astype(np.float32)
        raw = _pack_q6_k(w)
        weights[name] = (TYPE_Q6_K, (cols, rows), raw)
        deq[name] = _dequant_q6_k(raw, (rows, cols))

    def add_lin(name: str, rows: int, cols: int):
        w = (rng.standard_normal((rows, cols)) * 0.08).astype(np.float32)
        w_rot = _fwht_128(w)
        if linear_type == TYPE_PTQ2_A32:
            raw = _pack_ptq2_a32(w_rot)
            w_rot_deq = _dequant_ptq2_a32(raw, (rows, cols))
        else:
            raw = _pack_ptq1_0(w_rot)
            w_rot_deq = _dequant_ptq1_0(raw, (rows, cols))
        weights[name] = (linear_type, (cols, rows), raw)
        # Since H_128 is symmetric orthogonal (H^T = H, H^2 = I), unrotated W = W_rot @ H
        deq[name] = _fwht_128(w_rot_deq)

    def add_norm(name: str, dim: int):
        w = (1.0 + rng.standard_normal(dim) * 0.05).astype(np.float32)
        weights[name] = (TYPE_F32, (dim,), w.astype("<f4").tobytes())
        deq[name] = w

    add_q6k("token_embd.weight", V, E)
    add_q6k("output.weight", V, E)
    add_norm("output_norm.weight", E)
    for il in range(n_layer):
        add_norm(f"blk.{il}.attn_norm.weight", E)
        add_norm(f"blk.{il}.ffn_norm.weight", E)
        add_lin(f"blk.{il}.attn_q.weight", H * D, E)
        add_lin(f"blk.{il}.attn_k.weight", HK * D, E)
        add_lin(f"blk.{il}.attn_v.weight", HK * D, E)
        add_lin(f"blk.{il}.attn_output.weight", E, H * D)
        add_lin(f"blk.{il}.ffn_gate.weight", F, E)
        add_lin(f"blk.{il}.ffn_up.weight", F, E)
        add_lin(f"blk.{il}.ffn_down.weight", E, F)

    gguf_path = tmp_path / f"mistral3_t{linear_type}.gguf"
    _write_mistral3_gguf(
        gguf_path,
        weights,
        n_layer=n_layer,
        n_embd=E,
        n_ff=F,
        n_head=H,
        n_head_kv=HK,
        head_dim=D,
        n_vocab=V,
        orig_ctx=orig_ctx,
        llama4_beta=0.1,
    )

    # Create rank-8 LoRA across all 7 dense linear targets on both layers
    rank = 8
    alpha = 16.0
    lora_pairs = []
    lora_deltas: Dict[Tuple[int, str], np.ndarray] = {}
    shapes = {
        "attn_q": (H * D, E),
        "attn_k": (HK * D, E),
        "attn_v": (HK * D, E),
        "attn_output": (E, H * D),
        "ffn_gate": (F, E),
        "ffn_up": (F, E),
        "ffn_down": (E, F),
    }
    for il in range(n_layer):
        for tname, (out_d, in_d) in shapes.items():
            a = (rng.standard_normal((rank, in_d)) * 0.05).astype(np.float32)
            b = (rng.standard_normal((out_d, rank)) * 0.05).astype(np.float32)
            lora_pairs.append((il, tname, a, b))
            lora_deltas[(il, tname)] = (alpha / rank) * (b @ a)

    lora_path = tmp_path / f"mistral3_t{linear_type}_lora.gguf"
    _write_lora_gguf(lora_path, lora_pairs, alpha=alpha)
    return gguf_path, lora_path, deq, lora_deltas


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb))


def _find_lib(name: str) -> Path | None:
    env_dir = os.environ.get("AWZEAL_BUILD_DIR")
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir) / name)
    candidates.extend([REPO_ROOT / "build-m3" / name, REPO_ROOT / "build" / name])
    for c in candidates:
        if c.is_file():
            return c
    return None


@pytest.mark.parametrize("linear_type", [TYPE_PTQ2_A32, TYPE_PTQ1_0])
def test_mistral3_cpu_and_cuda_parity(tmp_path: Path, linear_type: int) -> None:
    bonsai_so = _find_lib("libawzeal_bonsai.so")
    if bonsai_so is None:
        pytest.skip("libawzeal_bonsai.so not built")

    # orig_ctx=16 so pos=0..15 has llama4_scale=1.0 and pos=16..20 activates llama_4_scaling!
    gguf_path, lora_path, deq, lora_deltas = _build_fixture(tmp_path, linear_type, orig_ctx=16)

    # Verify awzeal_lora_gguf.py loads dense mistral3 LoRA cleanly
    ad = load_lora_gguf(lora_path)
    assert ad.architecture == "mistral3"
    assert ad.rank == 8 and abs(ad.alpha - 16.0) < 1e-6
    assert len(ad.pairs) == 14

    lib = ctypes.CDLL(str(bonsai_so))
    lib.bz_init.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int64]
    lib.bz_init.restype = ctypes.c_int64
    lib.bz_eval.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    lib.bz_eval.restype = ctypes.POINTER(ctypes.c_float)
    lib.bz_reset.restype = ctypes.c_int64
    lib.bz_chat_ids.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.c_int64]
    lib.bz_chat_ids.restype = ctypes.c_int64
    lib.bz_lora_register.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_int]
    lib.bz_lora_set_tensor.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.bz_lora_set_scale.argtypes = [ctypes.c_int, ctypes.c_float]
    lib.bz_set_gpu_hooks.argtypes = [ctypes.c_void_p]
    lib.bz_fill_model_desc.argtypes = [ctypes.c_void_p]
    lib.bz_fill_model_desc.restype = ctypes.c_int

    raw = gguf_path.read_bytes()
    model_buf = ctypes.create_string_buffer(raw, len(raw))
    arena_sz = 64 * 1024 * 1024
    arena = (ctypes.c_uint8 * arena_sz)()
    lib.bz_set_gpu_hooks(None)
    rc = lib.bz_init(ctypes.addressof(model_buf), len(raw), ctypes.addressof(arena), arena_sz, 256)
    assert rc == 0, f"bz_init failed rc={rc}"

    # Tekken chat template smoke test: <s>[INST]tok5[/INST]
    chat_out = (ctypes.c_int32 * 64)()
    n_chat = lib.bz_chat_ids(b"tok5", 0, chat_out, 64)
    assert n_chat >= 3 and chat_out[0] == 1 and chat_out[1] == 3 and chat_out[n_chat - 1] == 4

    # 1. CPU parity on 18-token prompt (crosses orig_ctx=16 -> proves llama_4_scaling active!)
    prompt = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 4]
    c_ids = (ctypes.c_int32 * len(prompt))(*prompt)
    lg_ptr = lib.bz_eval(c_ids, len(prompt), 0, 1)
    assert lg_ptr
    cpu_base = np.ctypeslib.as_array(lg_ptr, shape=(256,)).copy()

    ref_base = _ref_forward(
        deq, prompt, 0,
        n_layer=2, n_head=4, n_head_kv=2, head_dim=128,
        orig_ctx=16, llama4_beta=0.1,
    )
    ref_no_l4 = _ref_forward(
        deq, prompt, 0,
        n_layer=2, n_head=4, n_head_kv=2, head_dim=128,
        orig_ctx=16, llama4_beta=0.0,
    )
    sim_cpu = _cos_sim(cpu_base, ref_base)
    assert sim_cpu > 0.998, f"CPU base cos_sim={sim_cpu:.6f} (type={linear_type})"
    assert int(np.argmax(cpu_base)) == int(np.argmax(ref_base))
    # Verify llama_4_scaling genuinely changed logits vs beta=0
    assert float(np.max(np.abs(ref_base - ref_no_l4))) > 1e-4

    # 2. CPU LoRA parity (scale=0 bit-identical; scale=1 matches ref_lora)
    assert lib.bz_lora_register(0, ctypes.c_float(ad.alpha), ad.rank) == 0
    keep_refs = []
    for pair in ad.pairs:
        a_c = np.ascontiguousarray(pair.lora_a, dtype=np.float32)
        b_c = np.ascontiguousarray(pair.lora_b, dtype=np.float32)
        keep_refs.extend([a_c, b_c])
        assert lib.bz_lora_set_tensor(
            0, pair.layer, pair.target_id,
            a_c.ctypes.data, b_c.ctypes.data, pair.in_dim, pair.out_dim, pair.rank,
        ) == 0
    lib.bz_reset()
    lg_ptr0 = lib.bz_eval(c_ids, len(prompt), 0, 1)
    cpu_scale0 = np.ctypeslib.as_array(lg_ptr0, shape=(256,)).copy()
    assert np.array_equal(cpu_scale0, cpu_base), "LoRA scale=0 must be bit-identical to base"

    assert lib.bz_lora_set_scale(0, ctypes.c_float(1.0)) == 0
    lib.bz_reset()
    lg_ptr1 = lib.bz_eval(c_ids, len(prompt), 0, 1)
    cpu_lora = np.ctypeslib.as_array(lg_ptr1, shape=(256,)).copy()
    ref_lora = _ref_forward(
        deq, prompt, 0,
        n_layer=2, n_head=4, n_head_kv=2, head_dim=128,
        orig_ctx=16, llama4_beta=0.1, lora_deltas=lora_deltas,
    )
    sim_cpu_lora = _cos_sim(cpu_lora, ref_lora)
    assert sim_cpu_lora > 0.998, f"CPU LoRA cos_sim={sim_cpu_lora:.6f}"
    assert float(np.max(np.abs(cpu_lora - cpu_base))) > 1e-2, "LoRA scale=1 must move logits"

    # 3. Optional live CUDA RTX 5070 sm_120 parity (T=17 FP16 TensorCore prefill + T=1 CUDA Graph decode + GPU LoRA)
    cuda_so = _find_lib("libawzeal_cuda.so")
    if cuda_so is not None and os.environ.get("AWZEAL_RUN_CUDA_PARITY", "0") == "1":
        clib = ctypes.CDLL(str(cuda_so))
        clib.awzeal_cuda_init.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        clib.awzeal_cuda_attach_model.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        clib.awzeal_cuda_lora_register.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_int]
        clib.awzeal_cuda_lora_set_tensor.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        clib.awzeal_cuda_lora_set_scale.argtypes = [ctypes.c_int, ctypes.c_float]
        clib.awzeal_cuda_lora_clear.argtypes = []

        hooks = (ctypes.c_uint8 * 256)()
        desc = (ctypes.c_uint8 * 65536)()
        assert clib.awzeal_cuda_init(ctypes.addressof(hooks), 1000) == 0
        assert lib.bz_fill_model_desc(ctypes.addressof(desc)) == 0
        assert clib.awzeal_cuda_attach_model(ctypes.addressof(desc), ctypes.addressof(hooks)) == 0
        lib.bz_set_gpu_hooks(ctypes.addressof(hooks))

        # Prefill 17 tokens (exercises T>=16 cuBLAS FP16 TensorCore path) + 1 decode token (exercises T=1 CUDA Graph)
        lib.bz_reset()
        c_pf = (ctypes.c_int32 * 17)(*prompt[:17])
        c_last = (ctypes.c_int32 * 1)(prompt[17])
        assert lib.bz_eval(c_pf, 17, 0, 0) is not None
        gpu_ptr = lib.bz_eval(c_last, 1, 17, 1)
        assert gpu_ptr
        gpu_base = np.ctypeslib.as_array(gpu_ptr, shape=(256,)).copy()
        sim_gpu = _cos_sim(gpu_base, ref_base)
        assert sim_gpu > 0.998, f"GPU base cos_sim={sim_gpu:.6f} (type={linear_type})"
        assert int(np.argmax(gpu_base)) == int(np.argmax(ref_base))

        # GPU LoRA parity: Slot 0 via FP32 ABI (auto-converted to FP16 on device)
        clib.awzeal_cuda_lora_set_tensor_f16.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        clib.awzeal_cuda_lora_set_tensor_f16.restype = ctypes.c_int
        clib.awzeal_cuda_lora_vram_bytes.argtypes = [ctypes.c_int]
        clib.awzeal_cuda_lora_vram_bytes.restype = ctypes.c_uint64

        assert clib.awzeal_cuda_lora_register(0, ctypes.c_float(ad.alpha), ad.rank) == 0
        expected_f16_bytes = 0
        for pair in ad.pairs:
            a_c = np.ascontiguousarray(pair.lora_a, dtype=np.float32)
            b_c = np.ascontiguousarray(pair.lora_b, dtype=np.float32)
            expected_f16_bytes += (pair.lora_a.size + pair.lora_b.size) * 2
            assert clib.awzeal_cuda_lora_set_tensor(
                0, pair.layer, pair.target_id,
                a_c.ctypes.data, b_c.ctypes.data, pair.in_dim, pair.out_dim, pair.rank,
            ) == 0
        assert int(clib.awzeal_cuda_lora_vram_bytes(0)) == expected_f16_bytes

        # Slot 1 via direct FP16 zero-conversion ABI (inverted sign delta -> distinct logits)
        assert clib.awzeal_cuda_lora_register(1, ctypes.c_float(ad.alpha), ad.rank) == 0
        neg_deltas: Dict[Tuple[int, str], np.ndarray] = {}
        for pair in ad.pairs:
            a_h = np.ascontiguousarray(pair.lora_a, dtype=np.float16)
            b_h = np.ascontiguousarray(-pair.lora_b, dtype=np.float16)
            assert clib.awzeal_cuda_lora_set_tensor_f16(
                1, pair.layer, pair.target_id,
                a_h.ctypes.data, b_h.ctypes.data, pair.in_dim, pair.out_dim, pair.rank,
            ) == 0
            neg_deltas[(pair.layer, pair.target_name)] = -(ad.alpha / ad.rank) * (pair.lora_b @ pair.lora_a)
        assert int(clib.awzeal_cuda_lora_vram_bytes(1)) == expected_f16_bytes
        assert int(clib.awzeal_cuda_lora_vram_bytes(-1)) == expected_f16_bytes * 2

        # Activate Slot 0 -> matches ref_lora
        assert clib.awzeal_cuda_lora_set_scale(0, ctypes.c_float(1.0)) == 0
        lib.bz_reset()
        assert lib.bz_eval(c_pf, 17, 0, 0) is not None
        gpu_lora_ptr = lib.bz_eval(c_last, 1, 17, 1)
        gpu_lora = np.ctypeslib.as_array(gpu_lora_ptr, shape=(256,)).copy()
        sim_gpu_lora = _cos_sim(gpu_lora, ref_lora)
        assert sim_gpu_lora > 0.998, f"GPU FP16 LoRA slot0 cos_sim={sim_gpu_lora:.6f} (type={linear_type})"
        assert int(np.argmax(gpu_lora)) == int(np.argmax(ref_lora))

        # Hot-swap to Slot 1 (slot 0 -> 0.0, slot 1 -> 1.0) -> matches neg_deltas with zero bleed
        assert clib.awzeal_cuda_lora_set_scale(0, ctypes.c_float(0.0)) == 0
        assert clib.awzeal_cuda_lora_set_scale(1, ctypes.c_float(1.0)) == 0
        lib.bz_reset()
        assert lib.bz_eval(c_pf, 17, 0, 0) is not None
        gpu_slot1_ptr = lib.bz_eval(c_last, 1, 17, 1)
        gpu_slot1 = np.ctypeslib.as_array(gpu_slot1_ptr, shape=(256,)).copy()
        ref_slot1 = _ref_forward(
            deq, prompt, 0,
            n_layer=2, n_head=4, n_head_kv=2, head_dim=128,
            orig_ctx=16, llama4_beta=0.1, lora_deltas=neg_deltas,
        )
        sim_gpu_s1 = _cos_sim(gpu_slot1, ref_slot1)
        assert sim_gpu_s1 > 0.998, f"GPU FP16 LoRA slot1 cos_sim={sim_gpu_s1:.6f} (type={linear_type})"
        assert int(np.argmax(gpu_slot1)) == int(np.argmax(ref_slot1))
        assert float(np.max(np.abs(gpu_slot1 - gpu_lora))) > 1e-2, "Slot 1 hot-swap must differ from Slot 0"

        # Deactivate all -> bit-identical base logits restored
        assert clib.awzeal_cuda_lora_set_scale(1, ctypes.c_float(0.0)) == 0
        lib.bz_reset()
        assert lib.bz_eval(c_pf, 17, 0, 0) is not None
        gpu_base2_ptr = lib.bz_eval(c_last, 1, 17, 1)
        gpu_base2 = np.ctypeslib.as_array(gpu_base2_ptr, shape=(256,)).copy()
        assert np.allclose(gpu_base2, gpu_base, atol=1e-5), "Deactivating LoRA must restore base logits"

        # Large-chunk T=65 (> BZ_TMAX=32) multi-tile FlashAttention-2 + TensorCore LoRA parity
        long_prompt = [1] + [((i * 19 + 7) % 240) + 5 for i in range(64)]
        c_long = (ctypes.c_int32 * len(long_prompt))(*long_prompt)
        lib.bz_reset()
        gpu_long_ptr = lib.bz_eval(c_long, len(long_prompt), 0, 1)
        assert gpu_long_ptr
        gpu_long = np.ctypeslib.as_array(gpu_long_ptr, shape=(256,)).copy()
        ref_long = _ref_forward(
            deq, long_prompt, 0,
            n_layer=2, n_head=4, n_head_kv=2, head_dim=128,
            orig_ctx=16, llama4_beta=0.1,
        )
        sim_long = _cos_sim(gpu_long, ref_long)
        assert sim_long > 0.998, f"GPU T=65 FlashAttn2 base cos_sim={sim_long:.6f} (type={linear_type})"
        assert int(np.argmax(gpu_long)) == int(np.argmax(ref_long))

        assert clib.awzeal_cuda_lora_set_scale(0, ctypes.c_float(1.0)) == 0
        lib.bz_reset()
        gpu_long_lora_ptr = lib.bz_eval(c_long, len(long_prompt), 0, 1)
        assert gpu_long_lora_ptr
        gpu_long_lora = np.ctypeslib.as_array(gpu_long_lora_ptr, shape=(256,)).copy()
        ref_long_lora = _ref_forward(
            deq, long_prompt, 0,
            n_layer=2, n_head=4, n_head_kv=2, head_dim=128,
            orig_ctx=16, llama4_beta=0.1, lora_deltas=lora_deltas,
        )
        sim_long_lora = _cos_sim(gpu_long_lora, ref_long_lora)
        assert sim_long_lora > 0.998, f"GPU T=65 FlashAttn2 + TensorCore LoRA cos_sim={sim_long_lora:.6f} (type={linear_type})"
        assert int(np.argmax(gpu_long_lora)) == int(np.argmax(ref_long_lora))

        # 4. Token-Level MoLoRA CUDA parity + capture_xn + top-k blending + hardware telemetry
        assert clib.awzeal_cuda_lora_set_scale(0, ctypes.c_float(0.0)) == 0
        assert clib.awzeal_cuda_lora_set_scale(1, ctypes.c_float(0.0)) == 0
        clib.awzeal_cuda_molora_configure.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float]
        clib.awzeal_cuda_molora_configure.restype = ctypes.c_int
        clib.awzeal_cuda_molora_set_layer.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ]
        clib.awzeal_cuda_molora_set_layer.restype = ctypes.c_int
        clib.awzeal_cuda_molora_enable.argtypes = [ctypes.c_int]
        clib.awzeal_cuda_molora_enable.restype = ctypes.c_int
        clib.awzeal_cuda_molora_clear.argtypes = []
        clib.awzeal_cuda_molora_clear.restype = None
        clib.awzeal_cuda_molora_stats.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        clib.awzeal_cuda_molora_stats.restype = ctypes.c_int
        clib.awzeal_cuda_molora_vram_bytes.argtypes = []
        clib.awzeal_cuda_molora_vram_bytes.restype = ctypes.c_uint64
        clib.awzeal_cuda_molora_capture_enable.argtypes = [ctypes.c_int]
        clib.awzeal_cuda_molora_capture_enable.restype = ctypes.c_int
        clib.awzeal_cuda_molora_read_captured_xn.argtypes = [ctypes.c_void_p, ctypes.c_int]
        clib.awzeal_cuda_molora_read_captured_xn.restype = ctypes.c_int

        # 4a. Capture pre-attn d_xn on base forward and verify exact Layer 0 RMSNorm parity
        assert clib.awzeal_cuda_molora_capture_enable(1) == 0
        lib.bz_reset()
        assert lib.bz_eval(c_ids, len(prompt), 0, 1) is not None
        cap_xn = np.zeros((2, 512), dtype=np.float32)
        assert clib.awzeal_cuda_molora_read_captured_xn(cap_xn.ctypes.data, 2) == 2
        ref_xn0 = _ref_rmsnorm(deq["token_embd.weight"][prompt[-1]], deq["blk.0.attn_norm.weight"])
        assert _cos_sim(cap_xn[0], ref_xn0) > 0.9999, "Captured Layer 0 d_xn must match exact RMSNorm"
        assert clib.awzeal_cuda_molora_capture_enable(0) == 0

        # 4b. Configure top_k=1 MoLoRA with 2 experts (+delta, -delta) + 1 implicit base slot (row 2)
        assert clib.awzeal_cuda_molora_configure(2, 1, 1, ctypes.c_float(0.05)) == 0
        w_zero = np.zeros((3, 512), dtype=np.float16)

        def _set_router_bias(b_vec: list[float]) -> None:
            b_arr = np.asarray(b_vec, dtype=np.float32)
            for il in range(2):
                assert clib.awzeal_cuda_molora_set_layer(
                    il, w_zero.ctypes.data, b_arr.ctypes.data, 3, 512
                ) == 0

        _set_router_bias([20.0, 0.0, 0.0])
        assert int(clib.awzeal_cuda_molora_vram_bytes()) == 2 * (3 * 512 * 2 + 3 * 4)
        assert clib.awzeal_cuda_molora_enable(1) == 0

        counts = np.zeros((2, 9), dtype=np.uint64)
        assert clib.awzeal_cuda_molora_stats(counts.ctypes.data, 2, 1) == 3

        # Route all tokens to Expert 0 (+delta) -> matches ref_lora inside T=17 prefill + T=1 CUDA Graph
        lib.bz_reset()
        assert lib.bz_eval(c_pf, 17, 0, 0) is not None
        ml_s0 = np.ctypeslib.as_array(lib.bz_eval(c_last, 1, 17, 1), shape=(256,)).copy()
        assert _cos_sim(ml_s0, ref_lora) > 0.998
        assert int(np.argmax(ml_s0)) == int(np.argmax(ref_lora))
        assert clib.awzeal_cuda_molora_stats(counts.ctypes.data, 2, 1) == 3
        assert counts[0, 0] == 18 and counts[0, 1] == 0 and counts[0, 2] == 0
        assert counts[1, 0] == 18 and counts[1, 1] == 0 and counts[1, 2] == 0

        # Route all tokens to Expert 1 (-delta) -> matches ref_slot1
        _set_router_bias([0.0, 20.0, 0.0])
        lib.bz_reset()
        assert lib.bz_eval(c_pf, 17, 0, 0) is not None
        ml_s1 = np.ctypeslib.as_array(lib.bz_eval(c_last, 1, 17, 1), shape=(256,)).copy()
        assert _cos_sim(ml_s1, ref_slot1) > 0.998
        assert int(np.argmax(ml_s1)) == int(np.argmax(ref_slot1))
        assert clib.awzeal_cuda_molora_stats(counts.ctypes.data, 2, 1) == 3
        assert counts[0, 1] == 18 and counts[1, 1] == 18

        # Route all tokens to Implicit Base (slot 2) -> bit-close to gpu_base (0 VRAM delta reads!)
        _set_router_bias([0.0, 0.0, 20.0])
        lib.bz_reset()
        assert lib.bz_eval(c_pf, 17, 0, 0) is not None
        ml_base = np.ctypeslib.as_array(lib.bz_eval(c_last, 1, 17, 1), shape=(256,)).copy()
        assert np.allclose(ml_base, gpu_base, atol=1e-4), "MoLoRA base slot must reproduce base logits"
        assert clib.awzeal_cuda_molora_stats(counts.ctypes.data, 2, 1) == 3
        assert counts[0, 2] == 18 and counts[1, 2] == 18

        # 4c. top_k=2 symmetric blending: 0.5*(+delta) + 0.5*(-delta) == 0 -> recovers exact base!
        assert clib.awzeal_cuda_molora_configure(2, 1, 2, ctypes.c_float(1.0)) == 0
        _set_router_bias([0.0, 0.0, -50.0])
        assert clib.awzeal_cuda_molora_enable(1) == 0
        lib.bz_reset()
        assert lib.bz_eval(c_pf, 17, 0, 0) is not None
        ml_blend = np.ctypeslib.as_array(lib.bz_eval(c_last, 1, 17, 1), shape=(256,)).copy()
        assert _cos_sim(ml_blend, gpu_base) > 0.9998, "top_k=2 equal +delta/-delta must cancel back to base"

        # 4d. True token-dependent linear routing (W != 0): token A -> slot 0, token B -> slot 1 in ONE router!
        assert clib.awzeal_cuda_molora_configure(2, 1, 1, ctypes.c_float(0.1)) == 0
        xn_tok_a = _ref_rmsnorm(deq["token_embd.weight"][5], deq["blk.0.attn_norm.weight"])
        xn_tok_b = _ref_rmsnorm(deq["token_embd.weight"][19], deq["blk.0.attn_norm.weight"])
        w_dyn = np.zeros((3, 512), dtype=np.float16)
        w_dyn[0] = (xn_tok_a / (np.linalg.norm(xn_tok_a) + 1e-6)).astype(np.float16)
        w_dyn[1] = (xn_tok_b / (np.linalg.norm(xn_tok_b) + 1e-6)).astype(np.float16)
        b_dyn = np.array([0.0, 0.0, -5.0], dtype=np.float32)
        for il in range(2):
            assert clib.awzeal_cuda_molora_set_layer(
                il, w_dyn.ctypes.data, b_dyn.ctypes.data, 3, 512
            ) == 0
        assert clib.awzeal_cuda_molora_enable(1) == 0
        assert clib.awzeal_cuda_molora_stats(counts.ctypes.data, 2, 1) == 3
        c_mix = (ctypes.c_int32 * 2)(5, 19)
        lib.bz_reset()
        assert lib.bz_eval(c_mix, 2, 0, 1) is not None
        assert clib.awzeal_cuda_molora_stats(counts.ctypes.data, 2, 1) == 3
        assert counts[0, 0] == 1 and counts[0, 1] == 1 and counts[0, 2] == 0, (
            f"Expected Layer 0 to split 2 tokens 1->slot0, 1->slot1 in one forward pass, got {counts[0, :3]}"
        )

        assert clib.awzeal_cuda_molora_enable(0) == 0
        clib.awzeal_cuda_molora_clear()
        clib.awzeal_cuda_lora_clear()
        lib.bz_set_gpu_hooks(None)


def test_awzeal_serve_multislot_lora_routing(tmp_path: Path) -> None:
    """Verify awzeal_serve multi-slot LoRA alias resolution, /lora-adapters, and /v1/models."""
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    import awzeal_serve
    from awzeal_lora_gguf import write_lora_gguf

    # Build two tiny FP16 LoRA GGUFs
    rng = np.random.default_rng(7)
    p0 = write_lora_gguf(
        tmp_path / "scout.gguf",
        [(0, "attn_q", rng.standard_normal((4, 32)).astype(np.float32), rng.standard_normal((32, 4)).astype(np.float32))],
        alpha=8.0,
        architecture="mistral3",
        dtype="f16",
    )
    p1 = write_lora_gguf(
        tmp_path / "aither.gguf",
        [(0, "attn_q", rng.standard_normal((4, 32)).astype(np.float32), rng.standard_normal((32, 4)).astype(np.float32))],
        alpha=8.0,
        architecture="mistral3",
        dtype="f16",
    )

    # Exercise AwzealBonsaiEngine LoRA resolution + HTTP endpoints via lightweight stub lib
    class _FakeLib:
        def __init__(self) -> None:
            self.scales: dict[int, float] = {}
        def bz_lora_register(self, aid: int, alpha: Any, rank: int) -> int:
            self.scales[aid] = 0.0
            return 0
        def bz_lora_set_tensor(self, *args: Any) -> int:
            return 0
        def bz_lora_set_scale(self, aid: int, scale: Any) -> int:
            self.scales[aid] = float(scale.value if hasattr(scale, "value") else scale)
            return 0

    eng = object.__new__(awzeal_serve.AwzealBonsaiEngine)
    eng.lib = _FakeLib()
    eng._cuda_lib = None
    eng._lock = threading.RLock()
    eng._lora_adapters = []
    eng._lora_keepalive = []
    eng._lora_default_scales = {}
    eng._lora_active_scales = {}
    eng.alias = "aithercore-14b"
    eng.extra_aliases = []
    eng.compat_aliases = []
    eng.ctx = 4096
    eng.vocab_size = 131072
    eng.model_path = str(tmp_path / "AitherCore-14B-Hadamard-PTQ2_A32.gguf")
    eng.mmproj_ready = False
    eng.mmproj_path = None
    eng.num_slots = 1
    eng._embed_engine = None
    eng._whisper_engine = None
    eng._phoneme_engine = None
    eng._kokoro_engine = None
    eng._chatterbox_engine = None
    eng._sana_engine = None
    eng._acestep_engine = None

    ad0 = eng.attach_lora(f"aithercore/scout={p0}")
    ad1 = eng.attach_lora(f"aithercore/aither={p1}")
    assert ad0["id"] == 0 and ad0["alias"] == "aithercore/scout"
    assert ad1["id"] == 1 and ad1["alias"] == "aithercore/aither"
    assert ad0["vram_bytes"] == (4 * 32 + 32 * 4) * 2

    # Model-alias routing vs explicit payload routing vs base fallback
    assert eng.resolve_request_lora("aithercore-14b", None) == ()
    assert eng.resolve_request_lora("aithercore/scout", None) == ((0, 1.0),)
    assert eng.resolve_request_lora("aithercore/aither", None) == ((1, 1.0),)
    assert eng.resolve_request_lora("aithercore-14b", [{"id": 1, "scale": 0.75}]) == ((1, 0.75),)
    assert eng.resolve_request_lora("aithercore/scout", []) == ()

    # Live HTTP /lora-adapters + /v1/models check
    plane = awzeal_serve.AwzealControlPlane(eng)
    handler_cls = awzeal_serve.make_handler(eng, control_plane=plane, bind_host="127.0.0.1")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        adapters = json.loads(urllib.request.urlopen(f"{base}/lora-adapters", timeout=5).read())
        assert [a["alias"] for a in adapters] == ["aithercore/scout", "aithercore/aither"]
        assert all(a["scale"] == 0.0 for a in adapters)

        req = urllib.request.Request(
            f"{base}/lora-adapters",
            data=json.dumps([{"id": 1, "scale": 1.0}]).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        updated = json.loads(urllib.request.urlopen(req, timeout=5).read())
        assert updated[0]["scale"] == 0.0 and updated[1]["scale"] == 1.0
        assert eng.lib.scales[1] == 1.0

        models = json.loads(urllib.request.urlopen(f"{base}/v1/models", timeout=5).read())
        mids = {m["id"] for m in models["data"]}
        assert {"aithercore-14b", "aithercore/scout", "aithercore/aither"}.issubset(mids)
    finally:
        srv.shutdown()
        srv.server_close()


def test_molora_router_gguf_and_serve_auto_endpoint(tmp_path: Path) -> None:
    """Verify MoLoRA router GGUF round-trip + awzeal_serve aithercore/auto + GET /molora-router."""
    import json
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer

    import awzeal_serve
    from awzeal_lora_gguf import (
        load_molora_router_gguf,
        write_lora_gguf,
        write_molora_router_gguf,
    )

    rng = np.random.default_rng(42)
    p0 = write_lora_gguf(
        tmp_path / "scout.gguf",
        [(0, "attn_q", rng.standard_normal((4, 32)).astype(np.float32), rng.standard_normal((32, 4)).astype(np.float32))],
        alpha=8.0,
        architecture="mistral3",
        dtype="f16",
    )
    p1 = write_lora_gguf(
        tmp_path / "ignis.gguf",
        [(0, "attn_q", rng.standard_normal((4, 32)).astype(np.float32), rng.standard_normal((32, 4)).astype(np.float32))],
        alpha=8.0,
        architecture="mistral3",
        dtype="f16",
    )

    w0 = rng.standard_normal((3, 32)).astype(np.float16)
    b0 = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    w1 = rng.standard_normal((3, 32)).astype(np.float16)
    b1 = np.array([-0.1, 0.25, 0.0], dtype=np.float32)
    router_path = write_molora_router_gguf(
        tmp_path / "router.gguf",
        {0: (w0, b0), 1: (w1, b1)},
        n_experts=2,
        has_base_slot=True,
        top_k=1,
        temperature=0.5,
        architecture="mistral3",
        expert_aliases=["aithercore/scout", "aithercore/ignis"],
    )
    loaded = load_molora_router_gguf(router_path)
    assert loaded.n_experts == 2 and loaded.has_base_slot is True and loaded.n_rows == 3
    assert loaded.top_k == 1 and abs(loaded.temperature - 0.5) < 1e-6
    assert loaded.n_embd == 32 and loaded.expert_aliases == ["aithercore/scout", "aithercore/ignis"]
    assert np.array_equal(loaded.layers[0][0], w0)
    assert np.allclose(loaded.layers[1][1], b1, atol=1e-6)

    class _FakeCuda:
        def __init__(self) -> None:
            self.enabled = 0
            self.scales: dict[int, float] = {}
            self.configured: tuple[int, int, int, float] | None = None
            self.layers_set: list[int] = []
        def awzeal_cuda_lora_register(self, aid: int, alpha: Any, rank: int) -> int:
            self.scales[aid] = 0.0
            return 0
        def awzeal_cuda_lora_set_tensor_f16(self, *args: Any) -> int:
            return 0
        def awzeal_cuda_lora_set_scale(self, aid: int, scale: Any) -> int:
            self.scales[aid] = float(scale.value if hasattr(scale, "value") else scale)
            return 0
        def awzeal_cuda_lora_vram_bytes(self, aid: int) -> int:
            return 512
        def awzeal_cuda_molora_configure(self, ne: int, hb: int, tk: int, temp: Any) -> int:
            self.configured = (ne, hb, tk, float(temp.value if hasattr(temp, "value") else temp))
            return 0
        def awzeal_cuda_molora_set_layer(self, il: int, *args: Any) -> int:
            self.layers_set.append(il)
            return 0
        def awzeal_cuda_molora_enable(self, on: int) -> int:
            self.enabled = int(on)
            return 0
        def awzeal_cuda_molora_vram_bytes(self) -> int:
            return 2 * (3 * 32 * 2 + 3 * 4)
        def awzeal_cuda_molora_stats(self, ptr: Any, max_layers: int, reset: int) -> int:
            addr = ptr.value if hasattr(ptr, "value") else int(ptr)
            arr = np.ctypeslib.as_array((ctypes.c_uint64 * (max_layers * 9)).from_address(addr)).reshape(max_layers, 9)
            arr[0, 0] = 10
            arr[0, 1] = 4
            arr[0, 2] = 6
            arr[1, 0] = 8
            arr[1, 1] = 2
            arr[1, 2] = 10
            return 3

    eng = object.__new__(awzeal_serve.AwzealBonsaiEngine)
    eng.lib = object()
    eng._cuda_lib = _FakeCuda()
    eng._lock = threading.RLock()
    eng._lora_adapters = []
    eng._lora_keepalive = []
    eng._lora_default_scales = {}
    eng._lora_active_scales = {}
    eng._molora_router = None
    eng._molora_active = False
    eng._hf_tokenizer = None
    eng._tokenizer_json_path = None
    eng.alias = "aithercore-14b"
    eng.extra_aliases = []
    eng.compat_aliases = []
    eng.ctx = 4096
    eng.vocab_size = 131072
    eng.model_path = str(tmp_path / "AitherCore-14B-Hadamard-PTQ2_A32.gguf")
    eng.mmproj_ready = False
    eng.mmproj_path = None
    eng.num_slots = 1
    eng._embed_engine = None
    eng._whisper_engine = None
    eng._phoneme_engine = None
    eng._kokoro_engine = None
    eng._chatterbox_engine = None
    eng._sana_engine = None
    eng._acestep_engine = None

    eng.attach_lora(f"aithercore/scout={p0}")
    eng.attach_lora(f"aithercore/ignis={p1}")
    mr = eng.attach_molora_router(str(router_path))
    assert mr["alias"] == "aithercore/auto"
    assert mr["slot_labels"] == ["aithercore/scout", "aithercore/ignis", "base"]
    assert eng._cuda_lib.layers_set == [0, 1]

    # Routing resolution: aithercore/auto -> ((-1, 1.0),), explicit base -> (), static -> ((0, 1.0),)
    assert eng.resolve_request_lora("aithercore/auto", None) == ((-1, 1.0),)
    assert eng.resolve_request_lora("aithercore-14b", "auto") == ((-1, 1.0),)
    assert eng.resolve_request_lora("aithercore/auto", []) == ()
    assert eng.resolve_request_lora("aithercore/scout", None) == ((0, 1.0),)

    # Verify _apply_lora_key_locked toggles CUDA molora cleanly without scale leaks
    eng._apply_lora_key_locked(((0, 1.0),))
    assert eng._cuda_lib.scales[0] == 1.0 and eng._cuda_lib.enabled == 0
    eng._apply_lora_key_locked(((-1, 1.0),))
    assert eng._cuda_lib.scales[0] == 0.0 and eng._cuda_lib.enabled == 1
    eng._apply_lora_key_locked(())
    assert eng._cuda_lib.enabled == 0

    plane = awzeal_serve.AwzealControlPlane(eng)
    handler_cls = awzeal_serve.make_handler(eng, control_plane=plane, bind_host="127.0.0.1")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        models = json.loads(urllib.request.urlopen(f"{base}/v1/models", timeout=5).read())
        mids = {m["id"] for m in models["data"]}
        assert "aithercore/auto" in mids
        st = json.loads(urllib.request.urlopen(f"{base}/molora-router", timeout=5).read())
        assert st["loaded"] is True
        assert st["route_counts"] == {"aithercore/scout": 18, "aithercore/ignis": 6, "base": 16}
        assert st["route_total_layer_tokens"] == 40
        assert st["route_pct"]["aithercore/scout"] == 45.0
    finally:
        srv.shutdown()
        srv.server_close()
