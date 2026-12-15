#!/usr/bin/env python3
"""Parity & long-context (>128 tok) regression test for awzeal_deepseek_v4.cu.

Implements the exact DeepSeek-V4.1-Flash-1214 reference forward pass from
DeepSeek-V4.1-Flash-1214/inference/model.py in pure NumPy (FP32) and verifies
libawzeal_deepseek_v4.so against it across pos = 0..260 (crossing SWA-128,
ratio=2 compression boundaries, ratio=1 compression, top-k > n_vis -> n_vis > top-k,
two-level candidate block filtering, YaRN RoPE, CUDA Graph capture, 2-stage PP split,
and q4_slot_reset).
"""
from __future__ import annotations

import ctypes
import math
import os
import sys
import numpy as np

GGML_F32 = 0


def rmsnorm(x: np.ndarray, w: np.ndarray | None, eps: float) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    inv = 1.0 / math.sqrt(float(np.mean(x * x)) + eps)
    y = x * inv
    return y if w is None else y * w


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def swiglu_clamp(g: np.ndarray, u: np.ndarray, limit: float) -> np.ndarray:
    if limit > 1e-6:
        g = np.minimum(g, limit)
        u = np.clip(u, -limit, limit)
    return (g * sigmoid(g)) * u


def hc_split_sinkhorn(
    mixes: np.ndarray, scale: np.ndarray, base: np.ndarray, hc: int, iters: int, eps: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pre = sigmoid(mixes[:hc] * scale[0] + base[:hc]) + eps
    post = 2.0 * sigmoid(mixes[hc : 2 * hc] * scale[1] + base[hc : 2 * hc])
    c = (mixes[2 * hc :] * scale[2] + base[2 * hc :]).reshape(hc, hc).astype(np.float64)
    c = c - c.max(axis=1, keepdims=True)
    c = np.exp(c)
    c = c / c.sum(axis=1, keepdims=True) + eps
    c = c / (c.sum(axis=0, keepdims=True) + eps)
    for _ in range(iters - 1):
        c = c / (c.sum(axis=1, keepdims=True) + eps)
        c = c / (c.sum(axis=0, keepdims=True) + eps)
    return pre.astype(np.float32), post.astype(np.float32), c.astype(np.float32)


def precompute_rope_cos_sin(
    dim: int, max_pos: int, orig_ctx: int, base: float, factor: float, beta_fast: float, beta_slow: float
) -> tuple[np.ndarray, np.ndarray]:
    """Exact match to DeepSeek-V4.1 inference/model.py precompute_freqs_cis()."""
    pairs = np.arange(dim // 2, dtype=np.float64)
    freqs = 1.0 / (base ** ((2.0 * pairs) / dim))
    if orig_ctx > 0:
        def corr_dim(rot: float) -> float:
            return dim * math.log(orig_ctx / (rot * 2.0 * math.pi)) / (2.0 * math.log(base))

        low = max(math.floor(corr_dim(beta_fast)), 0)
        high = min(math.ceil(corr_dim(beta_slow)), dim - 1)
        ramp = np.clip((pairs - low) / max(high - low, 1e-3), 0.0, 1.0)
        smooth = 1.0 - ramp
        freqs = (freqs / factor) * (1.0 - smooth) + freqs * smooth
    angles = np.outer(np.arange(max_pos, dtype=np.float64), freqs)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def apply_rope_tail(x: np.ndarray, cos_p: np.ndarray, sin_p: np.ndarray, n_rot: int, inverse: bool = False) -> np.ndarray:
    """Interleaved-pair RoPE on trailing n_rot dims of [..., head_dim]."""
    y = x.copy()
    tail = y[..., -n_rot:]
    x0 = tail[..., 0::2].copy()
    x1 = tail[..., 1::2].copy()
    s = -sin_p if inverse else sin_p
    tail[..., 0::2] = x0 * cos_p - x1 * s
    tail[..., 1::2] = x0 * s + x1 * cos_p
    return y


class TinyV41Model:
    """Exact NumPy reference for DeepSeek-V4.1-Flash-1214 (small dims, real head_dim=512 & SWA=128)."""

    def __init__(self, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.n_layer = 6
        self.n_embd = 256
        self.n_vocab = 64
        self.n_head = 8
        self.head_dim = 512
        self.n_rot = 64
        self.q_lora_rank = 128
        self.o_groups = 2
        self.o_lora_rank = 64
        self.n_swa = 128
        self.n_experts = 8
        self.top_k = 2
        self.n_ff = 256
        self.n_shared = 1
        self.w_scale = 1.5
        self.hc_mult = 4
        self.hc_iters = 20
        self.hc_eps = 1e-6
        self.rms_eps = 1e-20
        self.rope_base = 10000.0
        self.comp_rope_base = 160000.0
        self.yarn_factor = 16.0
        self.yarn_orig_ctx = 65536
        self.yarn_beta_fast = 32.0
        self.yarn_beta_slow = 1.0
        self.idx_n_head = 16
        self.idx_head_dim = 128
        self.idx_top_k = 16
        self.swiglu_limit = 10.0

        # Mirrors real 1214 topology:
        # L0, L1: pure SWA-128 (ratio=0)
        # L2: ratio=2 KV source + Index source; L3: shares L2 KV + topk
        # L4: ratio=1 KV source + Index source + Candidate source; L5: shares L4 KV, own Index source using L4 candidates
        self.compress_ratios = [0, 0, 2, 2, 1, 1]
        self.kv_sources = [2, 4]
        self.idx_sources = [2, 4, 5]
        self.cand_source = 4
        self.cand_topk_blocks = 8
        self.cand_block_size = 4
        self.max_ctx = 512

        def W(rows: int, cols: int, scale: float | None = None) -> np.ndarray:
            s = (1.0 / math.sqrt(cols)) if scale is None else scale
            return (rng.standard_normal((rows, cols)) * s).astype(np.float32)

        def V(n: int, lo: float = 0.8, hi: float = 1.2) -> np.ndarray:
            return rng.uniform(lo, hi, size=(n,)).astype(np.float32)

        self.tok_embd = W(self.n_vocab, self.n_embd, 0.5)
        self.output_norm = V(self.n_embd)
        self.output = W(self.n_vocab, self.n_embd)

        hc_dim = self.hc_mult * self.n_embd
        mix_dim = (2 + self.hc_mult) * self.hc_mult
        o_group_dim = (self.n_head // self.o_groups) * self.head_dim

        self.layers = []
        for il in range(self.n_layer):
            L = {
                "attn_norm.weight": V(self.n_embd),
                "attn_sinks.weight": rng.uniform(-1.0, 1.0, size=(self.n_head,)).astype(np.float32),
                "attn_q_a.weight": W(self.q_lora_rank, self.n_embd),
                "attn_q_a_norm.weight": V(self.q_lora_rank),
                "attn_q_b.weight": W(self.n_head * self.head_dim, self.q_lora_rank),
                "attn_kv.weight": W(self.head_dim, self.n_embd),
                "attn_kv_a_norm.weight": V(self.head_dim),
                "attn_output_a.weight": W(self.o_groups * self.o_lora_rank, o_group_dim),
                "attn_output_b.weight": W(self.n_embd, self.o_groups * self.o_lora_rank),
                "hc_attn_fn.weight": W(mix_dim, hc_dim, 0.05),
                "hc_attn_base.weight": rng.uniform(-0.2, 0.2, size=(mix_dim,)).astype(np.float32),
                "hc_attn_scale.weight": np.array([0.2, 0.2, 0.2], dtype=np.float32),
                "hc_ffn_fn.weight": W(mix_dim, hc_dim, 0.05),
                "hc_ffn_base.weight": rng.uniform(-0.2, 0.2, size=(mix_dim,)).astype(np.float32),
                "hc_ffn_scale.weight": np.array([0.2, 0.2, 0.2], dtype=np.float32),
                "ffn_norm.weight": V(self.n_embd),
                "ffn_gate_inp.weight": W(self.n_experts, self.n_embd),
                "exp_probs_b.bias": rng.uniform(-0.1, 0.1, size=(self.n_experts,)).astype(np.float32),
                "ffn_gate_exps.weight": rng.standard_normal((self.n_experts, self.n_ff, self.n_embd)).astype(np.float32) / math.sqrt(self.n_embd),
                "ffn_up_exps.weight": rng.standard_normal((self.n_experts, self.n_ff, self.n_embd)).astype(np.float32) / math.sqrt(self.n_embd),
                "ffn_down_exps.weight": rng.standard_normal((self.n_experts, self.n_embd, self.n_ff)).astype(np.float32) / math.sqrt(self.n_ff),
                "ffn_gate_shexp.weight": W(self.n_ff, self.n_embd),
                "ffn_up_shexp.weight": W(self.n_ff, self.n_embd),
                "ffn_down_shexp.weight": W(self.n_embd, self.n_ff),
            }
            if il in self.kv_sources:
                L["attn_compressor_kv.weight"] = W(self.head_dim, self.n_embd)
                L["attn_compressor_norm.weight"] = V(self.head_dim)
                if self.compress_ratios[il] > 1:
                    L["attn_compressor_gate.weight"] = W(self.head_dim, self.n_embd)
                L["indexer.attn_k.weight"] = W(self.idx_head_dim, self.head_dim)
                L["indexer.k_norm.weight"] = V(self.idx_head_dim)
            if il in self.idx_sources:
                L["indexer.attn_q_b.weight"] = W(self.idx_n_head * self.idx_head_dim, self.q_lora_rank)
                L["indexer.proj.weight"] = W(self.idx_n_head, self.n_embd)
            self.layers.append(L)

        self.cos_base, self.sin_base = precompute_rope_cos_sin(
            self.n_rot, self.max_ctx, 0, self.rope_base, self.yarn_factor, self.yarn_beta_fast, self.yarn_beta_slow
        )
        self.cos_comp, self.sin_comp = precompute_rope_cos_sin(
            self.n_rot, self.max_ctx, self.yarn_orig_ctx, self.comp_rope_base, self.yarn_factor, self.yarn_beta_fast, self.yarn_beta_slow
        )
        self.reset()

    def reset(self):
        self.win_kv = [np.zeros((self.n_swa, self.head_dim), dtype=np.float32) for _ in range(self.n_layer)]
        self.comp_kv = {il: np.zeros((self.max_ctx // self.compress_ratios[il], self.head_dim), dtype=np.float32) for il in self.kv_sources}
        self.idx_k = {il: np.zeros((self.max_ctx // self.compress_ratios[il], self.idx_head_dim), dtype=np.float32) for il in self.kv_sources}
        self.st_kv = {il: np.zeros((self.compress_ratios[il], self.head_dim), dtype=np.float32) for il in self.kv_sources if self.compress_ratios[il] > 1}
        self.st_sc = {il: np.zeros((self.compress_ratios[il], self.head_dim), dtype=np.float32) for il in self.kv_sources if self.compress_ratios[il] > 1}

    def step(self, tok_id: int, pos: int) -> np.ndarray:
        H = np.repeat(self.tok_embd[tok_id][None, :], self.hc_mult, axis=0)
        pre_mix = np.zeros(self.hc_mult, dtype=np.float32)
        pre_mix[0] = 1.0

        shared_comp_kv = None
        shared_idx_k = None
        shared_topk = None
        shared_cand = None

        for il in range(self.n_layer):
            L = self.layers[il]
            ratio = self.compress_ratios[il]
            cos_t, sin_t = (self.cos_comp, self.sin_comp) if ratio > 0 else (self.cos_base, self.sin_base)

            # A. Attn HC pre
            flat_n = rmsnorm(H.reshape(-1), None, self.rms_eps)
            mixes = L["hc_attn_fn.weight"] @ flat_n
            attn_pre, attn_post, attn_comb = hc_split_sinkhorn(
                mixes, L["hc_attn_scale.weight"], L["hc_attn_base.weight"], self.hc_mult, self.hc_iters, self.hc_eps
            )
            cur = (pre_mix[:, None] * H).sum(axis=0)
            x = rmsnorm(cur, L["attn_norm.weight"], self.rms_eps)

            # C. Q & Window KV
            qr = rmsnorm(L["attn_q_a.weight"] @ x, L["attn_q_a_norm.weight"], self.rms_eps)
            q = (L["attn_q_b.weight"] @ qr).reshape(self.n_head, self.head_dim)
            q = apply_rope_tail(q, cos_t[pos], sin_t[pos], self.n_rot, False)

            kv = rmsnorm(L["attn_kv.weight"] @ x, L["attn_kv_a_norm.weight"], self.rms_eps)
            kv = apply_rope_tail(kv, cos_t[pos], sin_t[pos], self.n_rot, False)
            self.win_kv[il][pos % self.n_swa] = kv

            # D. V4.1 Compressor + Indexer
            if ratio > 0:
                compress_len = (pos + 1) // ratio
                latent = None
                if il in self.kv_sources:
                    if ratio == 1:
                        latent = rmsnorm(L["attn_compressor_kv.weight"] @ x, L["attn_compressor_norm.weight"], self.rms_eps)
                    else:
                        slot_r = pos % ratio
                        self.st_kv[il][slot_r] = L["attn_compressor_kv.weight"] @ x
                        self.st_sc[il][slot_r] = L["attn_compressor_gate.weight"] @ x
                        if (pos + 1) % ratio == 0:
                            sc = self.st_sc[il] - self.st_sc[il].max(axis=0, keepdims=True)
                            w = np.exp(sc)
                            w /= w.sum(axis=0, keepdims=True)
                            pooled = (w * self.st_kv[il]).sum(axis=0)
                            latent = rmsnorm(pooled, L["attn_compressor_norm.weight"], self.rms_eps)
                    shared_comp_kv = self.comp_kv[il]

                    if latent is not None:
                        comp_pos = pos + 1 - ratio
                        bidx = pos // ratio
                        ik = rmsnorm(L["indexer.attn_k.weight"] @ latent, L["indexer.k_norm.weight"], self.rms_eps)
                        ik = apply_rope_tail(ik, cos_t[comp_pos], sin_t[comp_pos], self.n_rot, False)
                        self.idx_k[il][bidx] = ik
                        ck = apply_rope_tail(latent, cos_t[comp_pos], sin_t[comp_pos], self.n_rot, False)
                        self.comp_kv[il][bidx] = ck
                    shared_idx_k = self.idx_k[il]

                if il in self.idx_sources:
                    if compress_len == 0:
                        shared_topk = np.empty((0,), dtype=np.int32)
                    else:
                        iq = (L["indexer.attn_q_b.weight"] @ qr).reshape(self.idx_n_head, self.idx_head_dim)
                        iq = apply_rope_tail(iq, cos_t[pos], sin_t[pos], self.n_rot, False)
                        iw = (L["indexer.proj.weight"] @ x) / math.sqrt(self.idx_n_head * self.idx_head_dim)
                        dots = iq @ shared_idx_k[:compress_len].T  # [idx_h, compress_len]
                        scores = (np.maximum(dots, 0.0) * iw[:, None]).sum(axis=0)

                        if il == self.cand_source:
                            bs = self.cand_block_size
                            n_blk = (compress_len + bs - 1) // bs
                            pad = (-compress_len) % bs
                            s_pad = np.pad(scores, (0, pad), constant_values=-np.inf).reshape(n_blk, bs)
                            blk_max = s_pad.max(axis=1)
                            last = (compress_len - 1) // bs
                            blk_max[last] = np.inf
                            k_blk = min(self.cand_topk_blocks, n_blk)
                            top_b = np.argsort(-blk_max, kind="stable")[:k_blk]
                            keep_blk = np.zeros(n_blk, dtype=bool)
                            for tb in top_b:
                                if blk_max[tb] > -np.inf:
                                    keep_blk[tb] = True
                            shared_cand = np.repeat(keep_blk, bs)[:compress_len]
                        elif il > self.cand_source and self.compress_ratios[il] == self.compress_ratios[self.cand_source]:
                            scores = np.where(shared_cand, scores, -np.inf)

                        k_use = min(self.idx_top_k, compress_len)
                        order = np.argsort(-scores, kind="stable")[:k_use]
                        shared_topk = np.array([i if np.isfinite(scores[i]) else -1 for i in order], dtype=np.int32)

            # E. Attention (SWA-128 + optional shared compressed KV + sinks)
            raw_start = max(0, pos - self.n_swa + 1)
            raw_idxs = [j % self.n_swa for j in range(raw_start, pos + 1)]
            kvs = [self.win_kv[il][raw_idxs]]
            if ratio > 0 and shared_topk is not None and len(shared_topk) > 0:
                valid = shared_topk[shared_topk >= 0]
                if len(valid) > 0:
                    kvs.append(shared_comp_kv[valid])
            kv_all = np.concatenate(kvs, axis=0)  # [N, hd]
            logits_a = (q @ kv_all.T) / math.sqrt(self.head_dim)  # [H, N]
            sinks = L["attn_sinks.weight"][:, None]  # [H, 1]
            m = np.maximum(logits_a.max(axis=1, keepdims=True), sinks)
            ex = np.exp(logits_a - m)
            l_sum = ex.sum(axis=1, keepdims=True) + np.exp(sinks - m)
            o = (ex @ kv_all) / l_sum  # [H, hd]

            # F. De-RoPE + grouped output proj
            o = apply_rope_tail(o, cos_t[pos], sin_t[pos], self.n_rot, True)
            o_grp = o.reshape(self.o_groups, -1)
            wo_a = L["attn_output_a.weight"].reshape(self.o_groups, self.o_lora_rank, -1)
            oa = np.einsum("gd,grd->gr", o_grp, wo_a).reshape(-1)
            attn_out = L["attn_output_b.weight"] @ oa

            # G. Attn HC post
            H = attn_post[:, None] * attn_out[None, :] + (attn_comb.T @ H)

            # H. FFN HC pre
            flat_n = rmsnorm(H.reshape(-1), None, self.rms_eps)
            mixes = L["hc_ffn_fn.weight"] @ flat_n
            ffn_pre, ffn_post, ffn_comb = hc_split_sinkhorn(
                mixes, L["hc_ffn_scale.weight"], L["hc_ffn_base.weight"], self.hc_mult, self.hc_iters, self.hc_eps
            )
            cur = (attn_pre[:, None] * H).sum(axis=0)
            x = rmsnorm(cur, L["ffn_norm.weight"], self.rms_eps)

            # I. MoE + Shared
            rlog = L["ffn_gate_inp.weight"] @ x
            probs = np.sqrt(softplus(rlog))
            sel = probs + L["exp_probs_b.bias"]
            eids = np.argsort(-sel, kind="stable")[: self.top_k]
            ew = probs[eids]
            ew = (ew / (ew.sum() + 1e-20)) * self.w_scale
            moe_out = np.zeros(self.n_embd, dtype=np.float32)
            for k in range(self.top_k):
                e = eids[k]
                g = L["ffn_gate_exps.weight"][e] @ x
                u = L["ffn_up_exps.weight"][e] @ x
                act = swiglu_clamp(g, u, self.swiglu_limit)
                moe_out += ew[k] * (L["ffn_down_exps.weight"][e] @ act)
            sg = L["ffn_gate_shexp.weight"] @ x
            su = L["ffn_up_shexp.weight"] @ x
            moe_out += L["ffn_down_shexp.weight"] @ swiglu_clamp(sg, su, self.swiglu_limit)

            # J. FFN HC post
            H = ffn_post[:, None] * moe_out[None, :] + (ffn_comb.T @ H)
            pre_mix = ffn_pre

        final_cur = (pre_mix[:, None] * H).sum(axis=0)
        final_n = rmsnorm(final_cur, self.output_norm, self.rms_eps)
        return self.output @ final_n


def bind_lib(so_path: str):
    lib = ctypes.CDLL(so_path)
    lib.q4_create_v2.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.q4_create_v2.restype = ctypes.c_void_p
    lib.dsv4_configure.argtypes = (
        [ctypes.c_void_p] + [ctypes.c_int] * 14
        + [ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
           ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_float,
           ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    )
    lib.dsv4_set_layer_arrays.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.dsv4_set_layer_range.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    if hasattr(lib, "dsv4_configure_v41_sparse"):
        lib.dsv4_configure_v41_sparse.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
    lib.q4_load_global.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.q4_load_layer_tensor.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int]
    lib.q4_capture_graph.argtypes = [ctypes.c_void_p]
    lib.q4_slot_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.q4_get_logits.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.dsv4_pp_step_f32.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.q4_destroy_v2.argtypes = [ctypes.c_void_p]
    return lib


def build_cuda_stage(lib, m: TinyV41Model, l_start: int, l_end: int, has_embed: int, has_head: int, capture: bool, explicit_sparse: bool):
    h = lib.q4_create_v2(m.max_ctx, 1, 16, 0, m.rms_eps, m.rope_base)
    assert h
    lib.dsv4_configure(
        h, m.n_layer, m.n_embd, m.n_vocab, m.n_head, m.head_dim, m.n_rot,
        m.q_lora_rank, m.o_groups, m.o_lora_rank, m.n_swa, m.n_experts, m.top_k, m.n_ff, m.n_shared,
        m.w_scale, 1, m.hc_mult, m.hc_iters, m.hc_eps, 0,
        m.comp_rope_base, m.yarn_factor, m.yarn_orig_ctx, m.yarn_beta_fast, m.yarn_beta_slow,
        m.idx_n_head, m.idx_head_dim, m.idx_top_k, 1,
    )
    ratios = (ctypes.c_int32 * m.n_layer)(*m.compress_ratios)
    clamps = (ctypes.c_float * m.n_layer)(*([m.swiglu_limit] * m.n_layer))
    lib.dsv4_set_layer_arrays(h, ratios, clamps, clamps, m.n_layer)
    if explicit_sparse and hasattr(lib, "dsv4_configure_v41_sparse"):
        kv_arr = (ctypes.c_int32 * len(m.kv_sources))(*m.kv_sources)
        ix_arr = (ctypes.c_int32 * len(m.idx_sources))(*m.idx_sources)
        lib.dsv4_configure_v41_sparse(h, kv_arr, len(m.kv_sources), ix_arr, len(m.idx_sources), m.cand_source, m.cand_topk_blocks, m.cand_block_size)
    lib.dsv4_set_layer_range(h, l_start, l_end, has_embed, has_head)

    if has_embed:
        assert lib.q4_load_global(h, b"token_embd.weight", m.tok_embd.ctypes.data, m.tok_embd.nbytes, GGML_F32) == 0
    if has_head:
        assert lib.q4_load_global(h, b"output_norm.weight", m.output_norm.ctypes.data, m.output_norm.nbytes, GGML_F32) == 0
        assert lib.q4_load_global(h, b"output.weight", m.output.ctypes.data, m.output.nbytes, GGML_F32) == 0
    for il in range(l_start, l_end):
        for suf, arr in m.layers[il].items():
            arr_c = np.ascontiguousarray(arr)
            assert lib.q4_load_layer_tensor(h, il, suf.encode(), arr_c.ctypes.data, arr_c.nbytes, GGML_F32, 0) == 0
    if capture:
        assert lib.q4_capture_graph(h) == 0
    return h


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    return float(np.dot(a, b) / (na * nb + 1e-12))


def run_test(so_path: str) -> None:
    lib = bind_lib(so_path)
    m = TinyV41Model(seed=12345)
    rng = np.random.default_rng(999)
    seq_len = 260
    toks = rng.integers(0, m.n_vocab, size=(seq_len,), dtype=np.int32)

    # Compute exact reference logits at key checkpoints
    checkpoints = [0, 1, 2, 3, 15, 35, 127, 128, 129, 160, 200, 259]
    ref_logits = {}
    for pos in range(seq_len):
        lg = m.step(int(toks[pos]), pos)
        if pos in checkpoints:
            ref_logits[pos] = lg

    # Test 1: Monolithic (explicit sparse metadata) + CUDA Graph
    h_mono = build_cuda_stage(lib, m, 0, m.n_layer, 1, 1, capture=True, explicit_sparse=True)
    lib.q4_slot_reset(h_mono, 0)
    out_tok = ctypes.c_int32(0)
    got_logits = np.empty(m.n_vocab, dtype=np.float32)

    print("=== Test 1: Monolithic V4.1 (SWA-128 + ratio=2/1 shared KV + DSA + candidates + CUDA Graph) ===")
    worst_cos = 1.0
    worst_mae = 0.0
    for pos in range(seq_len):
        want = 1 if pos in checkpoints else 0
        rc = lib.dsv4_pp_step_f32(h_mono, 0, int(toks[pos]), pos, 0, 0, 0, 0, ctypes.byref(out_tok), want)
        assert rc == 0
        if want:
            lib.q4_get_logits(h_mono, got_logits.ctypes.data)
            ref = ref_logits[pos]
            cs = cos_sim(got_logits, ref)
            mae = float(np.mean(np.abs(got_logits - ref)))
            maxe = float(np.max(np.abs(got_logits - ref)))
            worst_cos = min(worst_cos, cs)
            worst_mae = max(worst_mae, mae)
            print(f"  pos={pos:3d}: cos={cs:.6f} mae={mae:.5f} max_err={maxe:.5f} argmax_match={int(np.argmax(got_logits)==np.argmax(ref))}")

    assert worst_cos > 0.999, f"Monolithic V4.1 diverged! worst_cos={worst_cos:.6f}, worst_mae={worst_mae:.5f}"
    assert worst_mae < 0.05, f"Monolithic V4.1 MAE too high! worst_mae={worst_mae:.5f}"

    # Test 2: Slot reset + second request (checks zero stale KV/compressor state!)
    print("=== Test 2: q4_slot_reset + second request parity (pos 0..160) ===")
    lib.q4_slot_reset(h_mono, 0)
    for pos in range(161):
        want = 1 if pos in (0, 1, 127, 128, 160) else 0
        rc = lib.dsv4_pp_step_f32(h_mono, 0, int(toks[pos]), pos, 0, 0, 0, 0, ctypes.byref(out_tok), want)
        assert rc == 0
        if want:
            lib.q4_get_logits(h_mono, got_logits.ctypes.data)
            cs = cos_sim(got_logits, ref_logits[pos])
            print(f"  reset pos={pos:3d}: cos={cs:.6f}")
            assert cs > 0.999, f"Post-reset mismatch at pos={pos}: cos={cs:.6f}"
    lib.q4_destroy_v2(h_mono)

    # Test 3: 2-Stage PP split [0,4) + [4,6) (explicit sparse + 2-level candidate blocks, mirrors 20+20 split!) + CUDA Graph
    print("=== Test 3: 2-Stage PP split [0,4) + [4,6) (explicit sparse + candidate blocks, CUDA Graph) ===")
    h0 = build_cuda_stage(lib, m, 0, 4, 1, 0, capture=True, explicit_sparse=True)
    h1 = build_cuda_stage(lib, m, 4, m.n_layer, 0, 1, capture=True, explicit_sparse=True)
    lib.q4_slot_reset(h0, 0)
    lib.q4_slot_reset(h1, 0)
    mid_H = np.empty(m.hc_mult * m.n_embd, dtype=np.float32)
    mid_pre = np.empty(m.hc_mult, dtype=np.float32)
    for pos in range(seq_len):
        want = 1 if pos in checkpoints else 0
        assert lib.dsv4_pp_step_f32(h0, 0, int(toks[pos]), pos, 0, 0, mid_H.ctypes.data, mid_pre.ctypes.data, 0, 0) == 0
        assert lib.dsv4_pp_step_f32(h1, 0, int(toks[pos]), pos, mid_H.ctypes.data, mid_pre.ctypes.data, 0, 0, ctypes.byref(out_tok), want) == 0
        if want:
            lib.q4_get_logits(h1, got_logits.ctypes.data)
            cs = cos_sim(got_logits, ref_logits[pos])
            mae = float(np.mean(np.abs(got_logits - ref_logits[pos])))
            print(f"  PP pos={pos:3d}: cos={cs:.6f} mae={mae:.5f}")
            assert cs > 0.999, f"PP split diverged at pos={pos}: cos={cs:.6f}"
    lib.q4_destroy_v2(h0)
    lib.q4_destroy_v2(h1)

    # Test 4: Auto-inferred V4.1 sparse layout (NO dsv4_configure_v41_sparse call, default cand_topk=2048/bs=8)
    print("=== Test 4: Auto-inferred V4.1 sparse (no dsv4_configure_v41_sparse call, CUDA Graph) ===")
    m_auto = TinyV41Model(seed=54321)
    m_auto.cand_topk_blocks = 2048
    m_auto.cand_block_size = 8
    ref_auto = {}
    for pos in range(seq_len):
        lg = m_auto.step(int(toks[pos]), pos)
        if pos in (0, 1, 127, 128, 200, 259):
            ref_auto[pos] = lg
    h_auto = build_cuda_stage(lib, m_auto, 0, m_auto.n_layer, 1, 1, capture=True, explicit_sparse=False)
    lib.q4_slot_reset(h_auto, 0)
    for pos in range(seq_len):
        want = 1 if pos in ref_auto else 0
        assert lib.dsv4_pp_step_f32(h_auto, 0, int(toks[pos]), pos, 0, 0, 0, 0, ctypes.byref(out_tok), want) == 0
        if want:
            lib.q4_get_logits(h_auto, got_logits.ctypes.data)
            cs = cos_sim(got_logits, ref_auto[pos])
            mae = float(np.mean(np.abs(got_logits - ref_auto[pos])))
            print(f"  auto pos={pos:3d}: cos={cs:.6f} mae={mae:.5f}")
            assert cs > 0.999, f"Auto-inferred V4.1 diverged at pos={pos}: cos={cs:.6f}"
    lib.q4_destroy_v2(h_auto)

    print("ALL V4.1 LONG-CONTEXT PARITY TESTS PASSED!")


if __name__ == "__main__":
    so = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "libawzeal_deepseek_v4.so"
    )
    run_test(so)
