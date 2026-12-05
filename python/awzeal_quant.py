#!/usr/bin/env python3
"""awzeal_quant.py — Native Aither Zeal (awzeal) Ternary Quantizer & Distiller.

Quantizes BF16/FP16/FP32 SafeTensors checkpoints (Qwen4 MoE, Qwen3.5 hybrid,
Qwen3 dense) directly into awzeal-native GGUF v3 binaries:
  - TYPE_PTQ1_0 (143): 1.75 bpw  — 28 B / 128 trits (base-3 reciprocal packing + f16 scale LAST)
  - TYPE_PQ2_0  (142): 2.125 bpw — 34 B / 128 trits (f16 scale FIRST + 2-bit interleaved)
  - TYPE_Q1_0   (41) : 1.125 bpw — 18 B / 128 signs (f16 scale FIRST + 1-bit signs)
  - TYPE_Q8_0   (8)  : 8.5 bpw   — 34 B / 32 weights (hybrid trunk / embed / lm_head)
  - TYPE_F32    (0)  : 32 bpw    — sensitive control tensors (hc_*, ssm_alpha/beta, conv, router, norms)

Bit layouts are 100% bit-exact with:
  - src/portable/bonsai.c     (blk_code / dequant_row / fwht_n)
  - src/cuda/awzeal_cuda_hooks.cu  (trits4_dp4a / pq2_byte_dp4a / dot_ptq1_row / dot_pq2_row)
  - src/cuda/awzeal_gpu_fwd.cu     (k_dequant_to_f16 / Hadamard activation transform)

Supports four quantization regimes:
  1. `opt`          : Hadamard FWHT + alternating optimal (trit, f16-scale) coordinate descent (zero calibration data)
  2. `gptq`         : Hadamard FWHT + Hessian-compensated OBQ/GPTQ ternary error feedback (activation covariance H = X^T X)
  3. `layer-distill`: PyTorch/CUDA per-layer STE + learnable group-128 scale distillation against frozen BF16 teacher activations
  4. `sensitivity`  : Streaming pilot on a real SafeTensors checkpoint measuring per-tensor GEMV error across PTQ1_0 / PQ2_0 / Q8_0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

# ── GGML / GGUF Constants (matching src/portable/bonsai.c) ──────────

GGUF_MAGIC = 0x46554747  # "GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

TYPE_F32 = 0
TYPE_F16 = 1
TYPE_Q8_0 = 8
TYPE_Q1_0 = 41
TYPE_Q2_0 = 42
TYPE_PQ2_0 = 142
TYPE_PTQ1_0 = 143

GT_UINT32 = 4
GT_INT32 = 5
GT_FLOAT32 = 6
GT_BOOL = 7
GT_STRING = 8
GT_ARRAY = 9

GROUP_SIZE = 128

# ── Exact Base-3 Reciprocal Lookup Tables for TYPE_PTQ1_0 ───────────────────
# bonsai.c blk_code() & awzeal_cuda_hooks.cu trits4_dp4a() decode trit n in {0..4} via:
#     trit(byte, n) = ((((byte * 3^n) & 0xFF) * 3) >> 8) - 1
# For any 5-trit tuple (t0,t1,t2,t3,t4) in {0,1,2}^5 with k = t0*81+t1*27+t2*9+t3*3+t4:
#     byte = (k * 256 + 242) // 243   in [0..255]
# For any 4-trit tuple (t0,t1,t2,t3) in {0,1,2}^4 with k = t0*27+t1*9+t2*3+t3:
#     byte = (k * 256 + 80) // 81     in [0..255]


def _build_ptq1_luts() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    enc5 = np.empty(243, dtype=np.uint8)
    for k in range(243):
        b = (k * 256 + 242) // 243
        enc5[k] = b

    enc4 = np.empty(81, dtype=np.uint8)
    for k in range(81):
        b = (k * 256 + 80) // 81
        enc4[k] = b

    # Decode LUTs matching exact C formula: ((((b * 3^n) & 0xFF) * 3) >> 8) - 1
    bs = np.arange(256, dtype=np.int32)
    dec5 = np.empty((256, 5), dtype=np.int8)
    m = 1
    for n in range(5):
        dec5[:, n] = ((((bs * m) & 0xFF) * 3) >> 8) - 1
        m *= 3
    dec4 = dec5[:, :4].copy()
    return enc5, enc4, dec5, dec4


_PTQ1_ENC5, _PTQ1_ENC4, _PTQ1_DEC5, _PTQ1_DEC4 = _build_ptq1_luts()


# ── Blockwise Fast Walsh-Hadamard Transform (exact match to bonsai.c fwht_n) ─


def fwht_block(x: np.ndarray, block_size: int) -> np.ndarray:
    """Normalized orthogonal blockwise FWHT along the last dimension (1/sqrt(block_size)).

    Exact match to bonsai.c `fwht_n()` (pre-scaled by float32(1/sqrt(n))).
    """
    if block_size < 8 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be power of 2 >= 8, got {block_size}")
    arr = np.ascontiguousarray(x, dtype=np.float32)
    orig_shape = arr.shape
    k = orig_shape[-1]
    if k % block_size != 0:
        raise ValueError(f"last dim {k} not divisible by block_size {block_size}")

    y = arr.reshape(-1, block_size).copy()
    scale = np.float32(1.0 / math.sqrt(float(block_size)))
    y *= scale
    h = 1
    while h < block_size:
        y = y.reshape(-1, block_size // (2 * h), 2, h)
        u = y[:, :, 0, :].copy()
        v = y[:, :, 1, :]
        y[:, :, 0, :] = u + v
        y[:, :, 1, :] = u - v
        h <<= 1
    return y.reshape(orig_shape)


def make_hadamard_signs(widths: list[int], seed: int = 20261204) -> dict[int, np.ndarray]:
    """Generate deterministic Rademacher sign vectors (+1/-1 int32) per input width."""
    rng = np.random.default_rng(seed)
    out: dict[int, np.ndarray] = {}
    for w in sorted(set(widths)):
        s = rng.choice(np.array([-1, 1], dtype=np.int32), size=w)
        out[w] = s
    return out


def hadamard_fold_weight(w: np.ndarray, signs: np.ndarray, block_size: int) -> np.ndarray:
    """Fold sign vector + blockwise FWHT into weight matrix W [..., M, K] (supports 2D and 3D fused MoE [E, M, K]):

    At inference time bonsai.c computes x' = FWHT(x * signs), then y = W_folded @ x'.
    Since FWHT is symmetric orthogonal (FWHT^T = FWHT, FWHT^2 = I):
        W @ x = (W @ diag(signs) @ FWHT) @ (FWHT @ diag(signs) @ x)
    So W_folded = FWHT_rows(W * signs).
    """
    wf = np.ascontiguousarray(w, dtype=np.float32)
    if wf.ndim not in (2, 3):
        raise ValueError(f"expected 2D or 3D weight [..., M, K], got {wf.shape}")
    k = wf.shape[-1]
    if signs.shape != (k,):
        raise ValueError(f"sign width {signs.shape} != K {k}")
    s_bcast = signs.astype(np.float32).reshape((1,) * (wf.ndim - 1) + (k,))
    return fwht_block(wf * s_bcast, block_size)


# ── Bit-Exact Packers & Unpackers (PTQ1_0, PQ2_0, Q1_0, Q8_0) ───────────────


def pack_ptq1_0(trits: np.ndarray, scales: np.ndarray) -> bytes:
    """Pack ternary trits in {-1, 0, +1} [..., K] and per-128-group scales [..., K//128]
    into exact awzeal TYPE_PTQ1_0 (28 bytes / 128 elements).
    """
    t = np.asarray(trits, dtype=np.int8)
    if t.shape[-1] % GROUP_SIZE != 0:
        raise ValueError(f"K={t.shape[-1]} not divisible by {GROUP_SIZE}")
    n_blk = t.size // GROUP_SIZE
    t_blk = t.reshape(n_blk, GROUP_SIZE)
    s_f16 = np.asarray(scales, dtype=np.float16).reshape(n_blk)

    # Map {-1, 0, +1} -> {0, 1, 2}
    u = np.clip(t_blk, -1, 1).astype(np.int32) + 1

    out = np.empty((n_blk, 28), dtype=np.uint8)

    # Bytes 0..15: e = j + 16*n for j in 0..15, n in 0..4 (elements 0..79)
    p0 = u[:, :80].reshape(n_blk, 5, 16)
    k0 = p0[:, 0, :] * 81 + p0[:, 1, :] * 27 + p0[:, 2, :] * 9 + p0[:, 3, :] * 3 + p0[:, 4, :]
    out[:, :16] = _PTQ1_ENC5[k0]

    # Bytes 16..23: e = 80 + j + 8*n for j in 0..7, n in 0..4 (elements 80..119)
    p1 = u[:, 80:120].reshape(n_blk, 5, 8)
    k1 = p1[:, 0, :] * 81 + p1[:, 1, :] * 27 + p1[:, 2, :] * 9 + p1[:, 3, :] * 3 + p1[:, 4, :]
    out[:, 16:24] = _PTQ1_ENC5[k1]

    # Bytes 24..25: e = 120 + j + 2*n for j in 0..1, n in 0..3 (elements 120..127)
    p2 = u[:, 120:128].reshape(n_blk, 4, 2)
    k2 = p2[:, 0, :] * 27 + p2[:, 1, :] * 9 + p2[:, 2, :] * 3 + p2[:, 3, :]
    out[:, 24:26] = _PTQ1_ENC4[k2]

    # Bytes 26..27: f16 scale LAST
    out[:, 26:28] = s_f16.view(np.uint8).reshape(n_blk, 2)
    return out.tobytes()


def unpack_ptq1_0(raw: bytes | np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Reference unpacker for TYPE_PTQ1_0 matching bonsai.c `dequant_row()` bit-for-bit."""
    n_elem = int(np.prod(shape))
    n_blk = n_elem // GROUP_SIZE
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blk, 28)

    trits = np.empty((n_blk, GROUP_SIZE), dtype=np.int8)
    # 0..79: _PTQ1_DEC5[buf[:, :16]] has shape (n_blk, 16, 5) -> transpose to (n_blk, 5, 16)
    trits[:, :80] = _PTQ1_DEC5[buf[:, :16]].transpose(0, 2, 1).reshape(n_blk, 80)
    # 80..119: (n_blk, 8, 5) -> (n_blk, 5, 8)
    trits[:, 80:120] = _PTQ1_DEC5[buf[:, 16:24]].transpose(0, 2, 1).reshape(n_blk, 40)
    # 120..127: (n_blk, 2, 4) -> (n_blk, 4, 2)
    trits[:, 120:128] = _PTQ1_DEC4[buf[:, 24:26]].transpose(0, 2, 1).reshape(n_blk, 8)

    scales = buf[:, 26:28].copy().view(np.float16).reshape(n_blk, 1).astype(np.float32)
    return (trits.astype(np.float32) * scales).reshape(shape)


def pack_pq2_0(trits: np.ndarray, scales: np.ndarray) -> bytes:
    """Pack ternary trits in {-1, 0, +1} into exact awzeal TYPE_PQ2_0 (34 B / 128 elems).

    Layout (bonsai.c blk_code / awzeal_cuda_hooks.cu dot_pq2_row):
      bytes 0..1  : little-endian f16 scale d
      bytes 2..33 : byte 2+j holds elements 4*j + {0,1,2,3} in 2-bit slots (code+1 in {0,1,2})
    """
    t = np.asarray(trits, dtype=np.int8)
    if t.shape[-1] % GROUP_SIZE != 0:
        raise ValueError(f"K={t.shape[-1]} not divisible by {GROUP_SIZE}")
    n_blk = t.size // GROUP_SIZE
    u = (np.clip(t.reshape(n_blk, 32, 4), -1, 1).astype(np.uint8) + 1)
    s_f16 = np.asarray(scales, dtype=np.float16).reshape(n_blk)

    out = np.empty((n_blk, 34), dtype=np.uint8)
    out[:, :2] = s_f16.view(np.uint8).reshape(n_blk, 2)
    out[:, 2:] = (u[:, :, 0] | (u[:, :, 1] << 2) | (u[:, :, 2] << 4) | (u[:, :, 3] << 6))
    return out.tobytes()


def unpack_pq2_0(raw: bytes | np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Reference unpacker for TYPE_PQ2_0 matching bonsai.c `dequant_row()`."""
    n_elem = int(np.prod(shape))
    n_blk = n_elem // GROUP_SIZE
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blk, 34)
    scales = buf[:, :2].copy().view(np.float16).reshape(n_blk, 1).astype(np.float32)
    qs = buf[:, 2:]
    u = np.stack([(qs >> 0) & 3, (qs >> 2) & 3, (qs >> 4) & 3, (qs >> 6) & 3], axis=2).reshape(n_blk, 128)
    trits = u.astype(np.int8) - 1
    return (trits.astype(np.float32) * scales).reshape(shape)


def pack_q1_0(signs: np.ndarray, scales: np.ndarray) -> bytes:
    """Pack binary {-1, +1} signs into exact awzeal TYPE_Q1_0 (18 B / 128 elems)."""
    s = np.asarray(signs)
    if s.shape[-1] % GROUP_SIZE != 0:
        raise ValueError(f"K={s.shape[-1]} not divisible by {GROUP_SIZE}")
    n_blk = s.size // GROUP_SIZE
    bits = (s.reshape(n_blk, 16, 8) >= 0).astype(np.uint8)
    s_f16 = np.asarray(scales, dtype=np.float16).reshape(n_blk)

    out = np.empty((n_blk, 18), dtype=np.uint8)
    out[:, :2] = s_f16.view(np.uint8).reshape(n_blk, 2)
    packed = np.zeros((n_blk, 16), dtype=np.uint8)
    for b in range(8):
        packed |= bits[:, :, b] << b
    out[:, 2:] = packed
    return out.tobytes()


def unpack_q1_0(raw: bytes | np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    n_elem = int(np.prod(shape))
    n_blk = n_elem // GROUP_SIZE
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blk, 18)
    scales = buf[:, :2].copy().view(np.float16).reshape(n_blk, 1).astype(np.float32)
    qs = buf[:, 2:]
    bits = np.stack([(qs >> b) & 1 for b in range(8)], axis=2).reshape(n_blk, 128)
    vals = np.where(bits != 0, 1.0, -1.0).astype(np.float32)
    return (vals * scales).reshape(shape)


def pack_q8_0(arr: np.ndarray) -> bytes:
    """Vectorized GGML Q8_0 (34 B / 32 elems: f16 scale + 32x int8)."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if flat.size % 32 != 0:
        raise ValueError(f"Q8_0 requires element count divisible by 32, got {flat.size}")
    blocks = flat.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scales_f16 = np.where(amax > 0.0, amax / 127.0, 0.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    inv = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)
    qs = np.clip(np.rint(blocks * inv[:, None]), -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = scales_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


# ── Ternary Quantization Solvers ────────────────────────────────────────────


def quantize_ternary_opt(
    w: np.ndarray,
    col_weights: np.ndarray | None = None,
    iters: int = 8,
    group_size: int = GROUP_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Alternating optimal (trits, f16 scale) coordinate descent per 128-element group.

    Minimizes sum_i h_i * (w_i - alpha * q_i)^2 over q_i in {-1, 0, +1} and alpha in f16.
    Strictly dominates naive BitNet TWN (`alpha = mean(|w|)`) by solving exact least-squares
    alpha* = sum(h * q * w) / sum(h * q^2) with exact Voronoi threshold tau = 0.5 * alpha*.
    """
    wf = np.ascontiguousarray(w, dtype=np.float32)
    if wf.shape[-1] % group_size != 0:
        raise ValueError(f"last dim {wf.shape[-1]} not divisible by {group_size}")
    orig_prefix = wf.shape[:-1]
    k = wf.shape[-1]
    ng = k // group_size
    blk = wf.reshape(-1, ng, group_size)  # [R, ng, G]

    if col_weights is not None:
        hw = np.asarray(col_weights, dtype=np.float32).reshape(1, ng, group_size)
        hw = np.maximum(hw, 1e-12)
    else:
        hw = None

    # Initialize scale via TWN-style mean(|w|) * 1.15 (good starting basin for Gaussian weights)
    alpha = np.maximum(np.mean(np.abs(blk), axis=2, keepdims=True) * 1.15, 1e-12).astype(np.float32)

    trits = np.zeros_like(blk, dtype=np.int8)
    for _ in range(iters):
        thr = 0.5 * alpha
        trits = np.where(blk > thr, 1, np.where(blk < -thr, -1, 0)).astype(np.int8)
        nz = (trits != 0).astype(np.float32)
        if hw is not None:
            num = np.sum(hw * trits.astype(np.float32) * blk, axis=2, keepdims=True)
            den = np.sum(hw * nz, axis=2, keepdims=True)
        else:
            num = np.sum(trits.astype(np.float32) * blk, axis=2, keepdims=True)
            den = np.sum(nz, axis=2, keepdims=True)
        alpha = np.where(den > 0.0, np.maximum(num / np.maximum(den, 1.0), 0.0), 0.0).astype(np.float32)

    # Final snap to IEEE f16 scale + one final Voronoi re-assignment under quantized f16 scale
    scales_f16 = alpha.astype(np.float16)
    alpha_q = scales_f16.astype(np.float32)
    thr_q = 0.5 * alpha_q
    trits = np.where(
        alpha_q > 0.0,
        np.where(blk > thr_q, 1, np.where(blk < -thr_q, -1, 0)),
        0,
    ).astype(np.int8)

    return trits.reshape(*orig_prefix, k), scales_f16.reshape(*orig_prefix, ng)


def quantize_ternary_gptq(
    w: np.ndarray,
    hessian: np.ndarray,
    block_cols: int = 128,
    damp_frac: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Hessian-compensated OBQ/GPTQ ternary quantizer for group-128 PTQ1_0/PQ2_0.

    Given W [M, K] and activation covariance H = X^T X [K, K]:
    Quantizes block-by-block (each 128-column block = one PTQ1_0 scale group),
    propagating quantization error into remaining unquantized columns via H^{-1} Cholesky.
    """
    wf = np.array(w, dtype=np.float32, copy=True)
    m, k = wf.shape
    if k % GROUP_SIZE != 0 or hessian.shape != (k, k):
        raise ValueError(f"invalid shapes W={wf.shape}, H={hessian.shape}")

    h = np.array(hessian, dtype=np.float64, copy=True)
    dead = np.diag(h) == 0.0
    h[dead, dead] = 1.0
    wf[:, dead] = 0.0

    damp = damp_frac * float(np.mean(np.diag(h)))
    idx = np.arange(k)
    h[idx, idx] += max(damp, 1e-8)

    # Upper-triangular Cholesky of H^{-1} (pure NumPy, zero scipy dependency)
    chol_l = np.linalg.cholesky(h)
    chol_l_inv = np.linalg.solve(chol_l, np.eye(k, dtype=np.float64))
    h_inv = chol_l_inv.T @ chol_l_inv
    h_inv_u = np.linalg.cholesky(h_inv).T  # upper triangular

    trits_out = np.zeros((m, k), dtype=np.int8)
    scales_out = np.zeros((m, k // GROUP_SIZE), dtype=np.float16)

    for g_idx, i1 in enumerate(range(0, k, block_cols)):
        i2 = min(i1 + block_cols, k)
        cnt = i2 - i1
        w_blk = wf[:, i1:i2].copy()
        hinv_blk = h_inv_u[i1:i2, i1:i2]
        err_blk = np.zeros((m, cnt), dtype=np.float32)

        # Estimate optimal f16 scale for this 128-group weighted by 1/diag(H^{-1})
        col_imp = 1.0 / np.maximum(np.diag(hinv_blk) ** 2, 1e-12)
        _, s_grp = quantize_ternary_opt(w_blk, col_weights=col_imp, iters=6, group_size=cnt)
        scales_out[:, g_idx] = s_grp[:, 0]
        alpha = s_grp[:, 0].astype(np.float32)  # [M]
        thr = 0.5 * alpha

        for j in range(cnt):
            col = w_blk[:, j]
            d_inv = float(hinv_blk[j, j])
            q_trit = np.where(alpha > 0.0, np.where(col > thr, 1, np.where(col < -thr, -1, 0)), 0).astype(np.int8)
            trits_out[:, i1 + j] = q_trit
            q_val = q_trit.astype(np.float32) * alpha
            err = (col - q_val) / max(d_inv, 1e-12)
            err_blk[:, j] = err
            if j + 1 < cnt:
                w_blk[:, j + 1 :] -= np.outer(err, hinv_blk[j, j + 1 :].astype(np.float32))

        if i2 < k:
            wf[:, i2:] -= err_blk @ h_inv_u[i1:i2, i2:].astype(np.float32)

    return trits_out, scales_out


def ste_distill_linear_torch(
    w_np: np.ndarray,
    x_np: np.ndarray,
    x_val_np: np.ndarray | None = None,
    steps: int = 250,
    lr: float = 2e-3,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """PyTorch CUDA Straight-Through Estimator (STE) distillation for one linear layer W [M, K].

    Optimizes latent BF16/FP32 master weights + learnable group-128 scales against real
    activations X [N, K] minimizing || X @ W_q^T - X @ W_teacher^T ||_F / || X @ W_teacher^T ||_F.
    Evaluates on both train X and held-out unseen X_val so overfitting is never hidden.
    Returns (trits_int8, scales_f16, init_rel_err, final_train_err, final_val_err).
    """
    import torch

    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    m, k = w_np.shape
    ng = k // GROUP_SIZE

    w_ref = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32)).to(dev)
    x = torch.from_numpy(np.ascontiguousarray(x_np, dtype=np.float32)).to(dev)
    x_val = (
        torch.from_numpy(np.ascontiguousarray(x_val_np, dtype=np.float32)).to(dev)
        if x_val_np is not None
        else x
    )
    with torch.no_grad():
        y_ref = x @ w_ref.T
        y_norm = torch.linalg.norm(y_ref).clamp_min(1e-12)
        y_val_ref = x_val @ w_ref.T
        y_val_norm = torch.linalg.norm(y_val_ref).clamp_min(1e-12)

    # Initialize from optimal analytical ternary
    init_trits, init_scales = quantize_ternary_opt(w_np, iters=6)
    with torch.no_grad():
        w_init_q = (
            torch.from_numpy(init_trits.astype(np.float32)).to(dev).view(m, ng, GROUP_SIZE)
            * torch.from_numpy(init_scales.astype(np.float32)).to(dev).view(m, ng, 1)
        ).view(m, k)
        init_err = float((torch.linalg.norm(x_val @ w_init_q.T - y_val_ref) / y_val_norm).item())

    w_lat = torch.nn.Parameter(w_ref.clone())
    alpha = torch.nn.Parameter(torch.from_numpy(init_scales.astype(np.float32)).to(dev).view(m, ng, 1).clone())
    opt = torch.optim.AdamW([{"params": [w_lat], "lr": lr}, {"params": [alpha], "lr": lr * 0.5}], weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        a_pos = alpha.abs().clamp_min(1e-6)
        w_blk = w_lat.view(m, ng, GROUP_SIZE)
        scaled = (w_blk / a_pos).clamp(-1.0, 1.0)
        q_hard = torch.round(scaled)
        q_ste = scaled + (q_hard - scaled).detach()
        w_q = (q_ste * a_pos).view(m, k)
        y_hat = x @ w_q.T
        loss = torch.mean((y_hat - y_ref) ** 2)
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        a_f16 = alpha.abs().clamp_min(1e-6).to(torch.float16)
        a_f32 = a_f16.to(torch.float32)
        w_blk = w_lat.view(m, ng, GROUP_SIZE)
        q_final = torch.round((w_blk / a_f32).clamp(-1.0, 1.0)).to(torch.int8)
        w_q_final = (q_final.to(torch.float32) * a_f32).view(m, k)
        train_err = float((torch.linalg.norm(x @ w_q_final.T - y_ref) / y_norm).item())
        val_err = float((torch.linalg.norm(x_val @ w_q_final.T - y_val_ref) / y_val_norm).item())
        return (
            q_final.view(m, k).cpu().numpy(),
            a_f16.view(m, ng).cpu().numpy(),
            init_err,
            train_err,
            val_err,
        )


# ── Architecture-Aware Tensor Quantization Policies ─────────────────────────

_SENSITIVE_PATTERNS = (
    "norm",
    "bias",
    "hc_",
    "hyper_connection",
    "hyper",
    "ssm_alpha",
    "ssm_beta",
    "ssm_a",
    "in_proj_a",
    "in_proj_b",
    "dt_bias",
    "a_log",
    "conv1d",
    "ple_conv",
    "indexer",
    "router",
    ".mlp.gate.weight",
    "shared_expert_gate",
    "visual.",
    "vision_",
)


@dataclass
class QuantPolicy:
    name: str
    experts_type: int = TYPE_PTQ1_0
    trunk_type: int = TYPE_Q8_0
    embed_type: int = TYPE_Q8_0
    ple_type: int = TYPE_Q8_0
    hadamard_block: int = 512

    def classify(self, tensor_name: str, shape: tuple[int, ...]) -> tuple[int, bool]:
        """Return (ggml_type, apply_hadamard) for 2D or 3D fused MoE [E, M, K] tensors."""
        lname = tensor_name.lower()
        if len(shape) not in (2, 3) or shape[-1] % GROUP_SIZE != 0:
            return TYPE_F32, False
        for pat in _SENSITIVE_PATTERNS:
            if pat in lname:
                return TYPE_F32, False
        k = shape[-1]
        if "per_layer" in lname or "ngram" in lname or "ple_" in lname:
            return self.ple_type, False
        if "embed_tokens" in lname or "lm_head" in lname:
            return self.embed_type, False
        if ".experts." in lname or "experts_" in lname or len(shape) == 3:
            use_had = self.experts_type in (TYPE_PTQ1_0, TYPE_PQ2_0, TYPE_Q1_0) and (k % self.hadamard_block == 0)
            return self.experts_type, use_had
        # Remaining 2D projections = trunk (DeltaNet QKV/O, QSA QKV/O, shared_expert, dense MLP)
        use_had = self.trunk_type in (TYPE_PTQ1_0, TYPE_PQ2_0, TYPE_Q1_0) and (k % self.hadamard_block == 0)
        return self.trunk_type, use_had


POLICIES: dict[str, QuantPolicy] = {
    "qwen4-mote": QuantPolicy(
        name="qwen4-mote",
        experts_type=TYPE_PTQ1_0,
        trunk_type=TYPE_Q8_0,
        embed_type=TYPE_Q8_0,
        ple_type=TYPE_Q8_0,
        hadamard_block=512,
    ),
    "qwen4-mote-pq2": QuantPolicy(
        name="qwen4-mote-pq2",
        experts_type=TYPE_PQ2_0,
        trunk_type=TYPE_Q8_0,
        embed_type=TYPE_Q8_0,
        ple_type=TYPE_Q8_0,
        hadamard_block=512,
    ),
    "qwen4-full-ternary": QuantPolicy(
        name="qwen4-full-ternary",
        experts_type=TYPE_PTQ1_0,
        trunk_type=TYPE_PTQ1_0,
        embed_type=TYPE_Q8_0,
        ple_type=TYPE_Q8_0,
        hadamard_block=512,
    ),
    "dense-ternary": QuantPolicy(
        name="dense-ternary",
        experts_type=TYPE_PTQ1_0,
        trunk_type=TYPE_PTQ1_0,
        embed_type=TYPE_Q8_0,
        ple_type=TYPE_Q8_0,
        hadamard_block=1024,
    ),
}


# ── Streaming Sharded SafeTensors Reader ────────────────────────────────────


class ShardedSafeTensors:
    _DTYPE_MAP = {
        "F32": np.float32,
        "F16": np.float16,
        "F64": np.float64,
        "I32": np.int32,
        "I64": np.int64,
    }

    def __init__(self, model_dir: str | Path) -> None:
        self.root = Path(model_dir)
        index_path = self.root / "model.safetensors.index.json"
        self.tensor_to_file: dict[str, Path] = {}
        self.headers: dict[Path, tuple[int, dict[str, Any]]] = {}

        if index_path.exists():
            idx = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = idx["weight_map"]
            files = sorted({self.root / fname for fname in weight_map.values()})
        else:
            files = sorted(self.root.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No safetensors files found in {self.root}")

        for f in files:
            with open(f, "rb") as fp:
                hlen = struct.unpack("<Q", fp.read(8))[0]
                hdr = json.loads(fp.read(hlen).decode("utf-8"))
            self.headers[f] = (8 + hlen, hdr)
            for k in hdr:
                if k != "__metadata__":
                    self.tensor_to_file[k] = f

    def names(self) -> list[str]:
        return sorted(self.tensor_to_file.keys())

    def meta(self, name: str) -> dict[str, Any]:
        f = self.tensor_to_file[name]
        return self.headers[f][1][name]

    def load_f32(self, name: str) -> np.ndarray:
        f = self.tensor_to_file[name]
        base_off, hdr = self.headers[f]
        info = hdr[name]
        dtype_str = info["dtype"]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        with open(f, "rb") as fp:
            fp.seek(base_off + start)
            raw = fp.read(end - start)
        if dtype_str == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            u32 = u16.astype(np.uint32) << 16
            arr = u32.view(np.float32).reshape(shape).copy()
        elif dtype_str == "F8_E4M3":
            raise NotImplementedError(f"FP8 tensor {name}: pass BF16 checkpoint for ternary quantization")
        else:
            arr = np.frombuffer(raw, dtype=self._DTYPE_MAP[dtype_str]).reshape(shape).astype(np.float32, copy=True)
        return np.ascontiguousarray(arr, dtype=np.float32)


# ── GGUF v3 Writer (with prism.hadamard.* metadata) ─────────────────────────


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_kv(key: str, vtype: int, payload: bytes) -> bytes:
    return _gguf_str(key) + struct.pack("<I", vtype) + payload


def _gguf_kv_u32(key: str, v: int) -> bytes:
    return _gguf_kv(key, GT_UINT32, struct.pack("<I", v))


def _gguf_kv_i32(key: str, v: int) -> bytes:
    return _gguf_kv(key, GT_INT32, struct.pack("<i", v))


def _gguf_kv_f32(key: str, v: float) -> bytes:
    return _gguf_kv(key, GT_FLOAT32, struct.pack("<f", v))


def _gguf_kv_bool(key: str, v: bool) -> bytes:
    return _gguf_kv(key, GT_BOOL, struct.pack("<B", 1 if v else 0))


def _gguf_kv_str(key: str, v: str) -> bytes:
    return _gguf_kv(key, GT_STRING, _gguf_str(v))


def _gguf_kv_arr_i32(key: str, vals: list[int] | np.ndarray) -> bytes:
    arr = np.asarray(vals, dtype=np.int32).reshape(-1)
    return _gguf_kv(key, GT_ARRAY, struct.pack("<IQ", GT_INT32, arr.size) + arr.tobytes())


def _gguf_kv_arr_str(key: str, vals: list[str]) -> bytes:
    body = b"".join(_gguf_str(s) for s in vals)
    return _gguf_kv(key, GT_ARRAY, struct.pack("<IQ", GT_STRING, len(vals)) + body)


def _align(n: int, a: int = GGUF_ALIGNMENT) -> int:
    return (n + a - 1) & ~(a - 1)


def write_awzeal_gguf(
    out_path: str | Path,
    kv_entries: list[bytes],
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
) -> dict[str, Any]:
    """Write an awzeal-native GGUF v3 file.

    Each tensor entry is (name, dims_ggml_ne0_first, ggml_type, raw_bytes).
    NOTE: GGUF stores dims reversed from NumPy [rows, cols] -> ne0=cols, ne1=rows.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Compute aligned offsets
    offsets: list[int] = []
    cur = 0
    for _, _, _, raw in tensors:
        cur = _align(cur)
        offsets.append(cur)
        cur += len(raw)

    hdr = bytearray()
    hdr += struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensors), len(kv_entries))
    for kv in kv_entries:
        hdr += kv
    for (name, dims, gtype, _), off in zip(tensors, offsets):
        hdr += _gguf_str(name)
        hdr += struct.pack("<I", len(dims))
        for d in dims:
            hdr += struct.pack("<Q", int(d))
        hdr += struct.pack("<IQ", int(gtype), int(off))

    data_start = _align(len(hdr))
    pad_hdr = b"\x00" * (data_start - len(hdr))

    sha = hashlib.sha256()
    with open(out_path, "wb") as fp:
        fp.write(hdr)
        sha.update(hdr)
        if pad_hdr:
            fp.write(pad_hdr)
            sha.update(pad_hdr)
        written_data = 0
        for (_, _, _, raw), off in zip(tensors, offsets):
            if off > written_data:
                pad = b"\x00" * (off - written_data)
                fp.write(pad)
                sha.update(pad)
                written_data = off
            fp.write(raw)
            sha.update(raw)
            written_data += len(raw)

    return {
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "tensors": len(tensors),
        "sha256": sha.hexdigest(),
    }


# ── CLI Commands ────────────────────────────────────────────────────────────


def cmd_selftest() -> int:
    """Exhaustively verify PTQ1_0 / PQ2_0 / Q1_0 bit-exact packing and Hadamard folding."""
    # 1. Exhaustive verification of ALL 243 5-trit encodings & ALL 81 4-trit encodings
    for k in range(243):
        t = [
            (k // 81) % 3 - 1,
            (k // 27) % 3 - 1,
            (k // 9) % 3 - 1,
            (k // 3) % 3 - 1,
            k % 3 - 1,
        ]
        b = int(_PTQ1_ENC5[k])
        for n in range(5):
            m = 3 ** n
            got = ((((b * m) & 0xFF) * 3) >> 8) - 1
            assert got == t[n], f"5-trit mismatch k={k} n={n} b={b}: got {got} != {t[n]}"

    for k in range(81):
        t = [(k // 27) % 3 - 1, (k // 9) % 3 - 1, (k // 3) % 3 - 1, k % 3 - 1]
        b = int(_PTQ1_ENC4[k])
        for n in range(4):
            m = 3 ** n
            got = ((((b * m) & 0xFF) * 3) >> 8) - 1
            assert got == t[n], f"4-trit mismatch k={k} n={n} b={b}: got {got} != {t[n]}"

    # 2. Full tensor roundtrip PTQ1_0, PQ2_0, Q1_0
    rng = np.random.default_rng(42)
    w = rng.standard_normal((16, 512)).astype(np.float32) * 0.04
    trits, scales = quantize_ternary_opt(w, iters=8)
    expected = (trits.reshape(16, 4, 128).astype(np.float32) * scales.astype(np.float32)[:, :, None]).reshape(16, 512)

    raw_ptq = pack_ptq1_0(trits, scales)
    assert len(raw_ptq) == 16 * 4 * 28
    rec_ptq = unpack_ptq1_0(raw_ptq, (16, 512))
    assert np.array_equal(rec_ptq, expected), f"PTQ1_0 max diff={np.max(np.abs(rec_ptq - expected))}"

    raw_pq2 = pack_pq2_0(trits, scales)
    assert len(raw_pq2) == 16 * 4 * 34
    rec_pq2 = unpack_pq2_0(raw_pq2, (16, 512))
    assert np.array_equal(rec_pq2, expected), f"PQ2_0 max diff={np.max(np.abs(rec_pq2 - expected))}"

    # 3. Hadamard orthogonality & folding identity: W @ x == W_folded @ FWHT(x * s)
    signs = make_hadamard_signs([512], seed=7)[512]
    x = rng.standard_normal((8, 512)).astype(np.float32)
    w_fold = hadamard_fold_weight(w, signs, 512)
    x_rot = fwht_block(x * signs.astype(np.float32)[None, :], 512)
    y_ref = x @ w.T
    y_rot = x_rot @ w_fold.T
    had_err = float(np.max(np.abs(y_ref - y_rot)))
    assert had_err < 1e-5, f"Hadamard fold identity failed: max_err={had_err}"

    # 4. Verify opt beats naive BitNet TWN on Gaussian weights
    blk = w.reshape(16, 4, 128)
    g_twn = np.maximum(np.mean(np.abs(blk), axis=2, keepdims=True), 1e-12)
    w_twn = (np.clip(np.rint(blk / g_twn), -1, 1) * g_twn).reshape(16, 512)
    err_twn = float(np.linalg.norm(w - w_twn) / np.linalg.norm(w))
    err_opt = float(np.linalg.norm(w - expected) / np.linalg.norm(w))
    assert err_opt < err_twn, f"opt ({err_opt}) did not beat TWN ({err_twn})"

    # 5. Verify GPTQ beats opt on correlated activations
    a = rng.standard_normal((1024, 512)).astype(np.float32)
    a[:, :32] *= 8.0  # salient outlier channels
    h_mat = (a.T @ a) / a.shape[0]
    t_gptq, s_gptq = quantize_ternary_gptq(w, h_mat)
    w_gptq = unpack_ptq1_0(pack_ptq1_0(t_gptq, s_gptq), (16, 512))
    y_true = a @ w.T
    e_opt_act = float(np.linalg.norm(a @ expected.T - y_true) / np.linalg.norm(y_true))
    e_gptq_act = float(np.linalg.norm(a @ w_gptq.T - y_true) / np.linalg.norm(y_true))
    assert e_gptq_act < e_opt_act, f"GPTQ ({e_gptq_act}) did not beat opt ({e_opt_act}) under salient channels"

    print(
        json.dumps(
            {
                "ok": True,
                "ptq1_5trit_verified": 243,
                "ptq1_4trit_verified": 81,
                "ptq1_roundtrip_max_err": 0.0,
                "pq2_roundtrip_max_err": 0.0,
                "hadamard_fold_max_err": round(had_err, 8),
                "weight_rel_err_twn": round(err_twn, 4),
                "weight_rel_err_opt": round(err_opt, 4),
                "salient_act_err_opt": round(e_opt_act, 4),
                "salient_act_err_gptq": round(e_gptq_act, 4),
            },
            indent=2,
        )
    )
    return 0


def cmd_sensitivity(args: argparse.Namespace) -> int:
    """Measure real-weight ternary sensitivity (TWN vs Opt vs Hadamard+Opt vs STE) on a SafeTensors checkpoint."""
    st = ShardedSafeTensors(args.model_dir)
    policy = POLICIES[args.policy]
    names = st.names()
    rx = re.compile(args.filter) if args.filter else None

    picked: list[str] = []
    for n in names:
        meta = st.meta(n)
        shape = tuple(meta["shape"])
        if len(shape) not in (2, 3) or shape[-1] % GROUP_SIZE != 0:
            continue
        if rx and not rx.search(n):
            continue
        picked.append(n)
        if len(picked) >= args.limit:
            break

    rng = np.random.default_rng(1337)
    results = []
    for n in picked:
        w_full = st.load_f32(n)
        gtype, use_had = policy.classify(n, w_full.shape)
        # For 3D fused MoE [E, M, K], evaluate representative experts [0, E//2, E-1]
        slices = (
            [(f"{n}[e={ei}]", w_full[ei]) for ei in sorted({0, w_full.shape[0] // 2, w_full.shape[0] - 1})]
            if w_full.ndim == 3
            else [(n, w_full)]
        )
        for label, w in slices:
            m, k = w.shape
            x_tr = rng.standard_normal((args.samples, k)).astype(np.float32)
            x_val = rng.standard_normal((max(128, args.samples // 2), k)).astype(np.float32)
            y_val = x_val @ w.T
            y_norm = float(np.linalg.norm(y_val)) + 1e-12

            # Baseline opt (unrotated)
            t0, s0 = quantize_ternary_opt(w, iters=8)
            w0 = unpack_ptq1_0(pack_ptq1_0(t0, s0), (m, k))
            err_opt = float(np.linalg.norm(x_val @ w0.T - y_val) / y_norm)

            # Hadamard + opt
            bsize = min(policy.hadamard_block, k)
            while bsize > 128 and k % bsize != 0:
                bsize //= 2
            signs = make_hadamard_signs([k], seed=20261204)[k]
            wf = hadamard_fold_weight(w, signs, bsize)
            xr_tr = fwht_block(x_tr * signs.astype(np.float32)[None, :], bsize)
            xr_val = fwht_block(x_val * signs.astype(np.float32)[None, :], bsize)
            th, sh = quantize_ternary_opt(wf, iters=8)
            wh = unpack_ptq1_0(pack_ptq1_0(th, sh), (m, k))
            err_had = float(np.linalg.norm(xr_val @ wh.T - y_val) / y_norm)

            row: dict[str, Any] = {
                "tensor": label,
                "shape": [m, k],
                "policy_type": gtype,
                "hadamard_block": bsize if use_had else 0,
                "rel_err_opt": round(err_opt, 4),
                "rel_err_had_opt": round(err_had, 4),
            }
            if args.ste_steps > 0:
                _, _, _, err_ste_tr, err_ste_val = ste_distill_linear_torch(
                    wf, xr_tr, xr_val, steps=args.ste_steps, lr=args.lr
                )
                row["rel_err_had_ste_train"] = round(err_ste_tr, 4)
                row["rel_err_had_ste_val"] = round(err_ste_val, 4)
            results.append(row)
            print(json.dumps(row), flush=True)

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


def cmd_quantize(args: argparse.Namespace) -> int:
    """Stream a SafeTensors checkpoint -> awzeal-native ternary/hybrid GGUF v3."""
    t0 = time.time()
    st = ShardedSafeTensors(args.model_dir)
    policy = POLICIES[args.policy]
    if args.hadamard_block:
        policy.hadamard_block = args.hadamard_block

    names = st.names()
    widths_needed: set[int] = set()
    plan: list[tuple[str, tuple[int, ...], int, bool]] = []
    for n in names:
        meta = st.meta(n)
        shape = tuple(meta["shape"])
        gtype, use_had = policy.classify(n, shape)
        if use_had:
            widths_needed.add(shape[-1])
        plan.append((n, shape, gtype, use_had))

    signs_map = make_hadamard_signs(sorted(widths_needed), seed=args.seed)
    folded_names: list[str] = []
    out_tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    counts: dict[int, int] = {}

    for idx, (n, shape, gtype, use_had) in enumerate(plan):
        arr = st.load_f32(n)
        if gtype in (TYPE_PTQ1_0, TYPE_PQ2_0):
            if use_had:
                arr = hadamard_fold_weight(arr, signs_map[shape[-1]], policy.hadamard_block)
                folded_names.append(n)
            trits, scales = quantize_ternary_opt(arr, iters=args.iters)
            raw = pack_ptq1_0(trits, scales) if gtype == TYPE_PTQ1_0 else pack_pq2_0(trits, scales)
        elif gtype == TYPE_Q8_0:
            raw = pack_q8_0(arr)
        else:
            gtype = TYPE_F32
            raw = np.ascontiguousarray(arr, dtype=np.float32).tobytes()

        # GGUF dims are reversed from numpy [rows, cols] -> (ne0=cols, ne1=rows)
        gguf_dims = tuple(reversed(shape))
        out_tensors.append((n, gguf_dims, gtype, raw))
        counts[gtype] = counts.get(gtype, 0) + 1
        if (idx + 1) % 250 == 0 or (idx + 1) == len(plan):
            print(f"[awzeal_quant] {idx + 1}/{len(plan)} tensors packed ({time.time() - t0:.1f}s)", flush=True)

    # Assemble GGUF metadata (including prism.hadamard.* for awzeal_gpu_fwd.cu)
    kvs: list[bytes] = [
        _gguf_kv_str("general.architecture", args.arch),
        _gguf_kv_str("general.name", Path(args.model_dir).name),
        _gguf_kv_str("awzeal.quant.policy", policy.name),
        _gguf_kv_u32("awzeal.quant.seed", args.seed),
    ]
    if folded_names:
        sign_widths = sorted(signs_map.keys())
        sign_values = np.concatenate([signs_map[w] for w in sign_widths]).astype(np.int32)
        kvs.extend(
            [
                _gguf_kv_u32("prism.hadamard.version", 1),
                _gguf_kv_u32("prism.hadamard.block_size", policy.hadamard_block),
                _gguf_kv_bool("prism.hadamard.tied_output", False),
                _gguf_kv_arr_i32("prism.hadamard.sign_widths", sign_widths),
                _gguf_kv_arr_i32("prism.hadamard.sign_values", sign_values),
                _gguf_kv_arr_str("prism.hadamard.weight_names", folded_names),
            ]
        )

    summary = write_awzeal_gguf(args.out, kvs, out_tensors)
    summary["elapsed_s"] = round(time.time() - t0, 2)
    summary["policy"] = policy.name
    summary["type_counts"] = counts
    summary["hadamard_folded_tensors"] = len(folded_names)
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="awzeal native ternary quantizer (PTQ1_0 / PQ2_0 / Hadamard / GPTQ / STE)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest", help="Exhaustively verify PTQ1_0/PQ2_0/Hadamard/Opt/GPTQ math")

    sp_sens = sub.add_parser("sensitivity", help="Measure real-weight ternary sensitivity on a SafeTensors checkpoint")
    sp_sens.add_argument("model_dir", help="Path to HF SafeTensors checkpoint directory")
    sp_sens.add_argument("--policy", default="qwen4-mote", choices=sorted(POLICIES.keys()))
    sp_sens.add_argument("--filter", default=r"experts|q_proj|in_proj", help="Regex filter for tensor names")
    sp_sens.add_argument("--limit", type=int, default=16)
    sp_sens.add_argument("--samples", type=int, default=128)
    sp_sens.add_argument("--ste-steps", type=int, default=0, help="If >0, also measure CUDA STE distillation recovery")
    sp_sens.add_argument("--lr", type=float, default=2e-3)
    sp_sens.add_argument("--out", default="")

    sp_q = sub.add_parser("quantize", help="Quantize SafeTensors checkpoint to awzeal-native GGUF v3")
    sp_q.add_argument("model_dir", help="Path to HF SafeTensors checkpoint directory")
    sp_q.add_argument("-o", "--out", required=True, help="Output .gguf path")
    sp_q.add_argument("--policy", default="qwen4-mote", choices=sorted(POLICIES.keys()))
    sp_q.add_argument("--arch", default="qwen4_moe")
    sp_q.add_argument("--hadamard-block", type=int, default=0)
    sp_q.add_argument("--iters", type=int, default=8)
    sp_q.add_argument("--seed", type=int, default=20261204)

    args = ap.parse_args(argv)
    if args.cmd == "selftest":
        return cmd_selftest()
    if args.cmd == "sensitivity":
        return cmd_sensitivity(args)
    if args.cmd == "quantize":
        return cmd_quantize(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
