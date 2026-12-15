#!/usr/bin/env python3
"""
awzeal_qwen4_qat_cluster.py — Multi-GPU Qwen4-35B-A3B KL Self-Distillation Ternary QAT + PTQ1_0 GGUF Packer.

Runs on an 8x A100-80GB / 8x H100 / 4x-8x RTX PRO 6000 cluster:
  1. Loads Qwen/Qwen4-35B-A3B BF16 across all visible GPUs (balanced layer sharding, 0 extra teacher VRAM).
  2. Freezes non-MoE trunk (attn, DeltaNet, QSA, HC, PLE, embed, router, shared expert, lm_head).
  3. Parametrizes all 40 layers of routed MoE experts (gate_up_proj + down_proj) with orthogonal
     block-512 Fast Walsh-Hadamard rotation + group-128 PTQ1_0 ternary STE + learnable scales.
  4. Runs forward+reverse KL self-distillation (teacher=same BF16 weights with quant disabled,
     student=PTQ1_0 STE enabled) over streaming FineWeb-Edu + Python code + Math corpus.
  5. Evaluates fixed held-out validation KL & perplexity + real generation parity ("432", merge_intervals)
     at step 0 (PTQ baseline) and periodically through QAT, saving best expert checkpoints.
  6. Packs trained Hadamard-rotated PTQ1_0 (type 143) MoE experts directly into a real qwen4exp GGUF v3
     (preserving official Q8_0 trunk + Q5_0 PLE + exact metadata) and splits into 1.9 GB aitherkvcache parts.
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize


# =========================== Tensor-Core Block-FWHT (Exact Match to bonsai.c) ===========================

_HADAMARD_CACHE: Dict[Tuple[int, str, torch.dtype], torch.Tensor] = {}


def get_hadamard_matrix(block: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Cached normalized Sylvester Walsh-Hadamard matrix H (H^T = H, H^2 = I) for A100 Tensor Cores."""
    key = (block, str(device), dtype)
    mat = _HADAMARD_CACHE.get(key)
    if mat is None:
        H = torch.tensor([[1.0]], dtype=torch.float32)
        while H.shape[0] < block:
            H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
        H = (H / math.sqrt(float(block))).to(device=device, dtype=dtype).contiguous()
        _HADAMARD_CACHE[key] = H
        mat = H
    return mat


def fwht_last_dim(x: torch.Tensor, block: int = 512) -> torch.Tensor:
    """Normalized involutory Walsh-Hadamard transform (H^T = H, H^2 = I) along last dim via Tensor-Core GEMM."""
    orig_shape = x.shape
    k = orig_shape[-1]
    if k < block or (k % block) != 0:
        b = 1
        while (b << 1) <= k and (k % (b << 1)) == 0:
            b <<= 1
        block = min(block, b)
    if block <= 1:
        return x
    H = get_hadamard_matrix(block, x.device, x.dtype)
    return (x.reshape(-1, block) @ H).reshape(orig_shape)


class _HadamardPTQ1STE(torch.autograd.Function):
    """Fused Tensor-Core Hadamard + group-128 PTQ1_0 STE (0.7 ms fwd / 0.5 ms bwd on A100, zero butterfly graph)."""

    @staticmethod
    def forward(ctx, w: torch.Tensor, scale: torch.Tensor, block: int, group_size: int) -> torch.Tensor:
        orig_shape = w.shape
        H = get_hadamard_matrix(block, w.device, w.dtype)
        w_rot = (w.reshape(-1, block) @ H).reshape(orig_shape)
        wg = w_rot.reshape(*orig_shape[:-1], orig_shape[-1] // group_size, group_size)
        s = scale.to(device=w.device, dtype=w.dtype).abs().clamp(min=1e-5)
        u = wg / s
        q = torch.clamp(torch.round(u), -1.0, 1.0)
        w_q_rot = (q * s).reshape(orig_shape)
        w_q = (w_q_rot.reshape(-1, block) @ H).reshape(orig_shape)
        # Save only int8 trits (1 B/elem) instead of multi-GB float32 butterfly intermediates!
        ctx.save_for_backward(q.to(torch.int8))
        ctx.block = block
        ctx.group_size = group_size
        ctx.scale_dtype = scale.dtype
        return w_q

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (q_i8,) = ctx.saved_tensors
        block = ctx.block
        g = ctx.group_size
        # Since H^T H = I and STE du/dw = 1/s -> d(q_ste * s)/dw = 1, exact STE weight gradient is grad_out!
        grad_w = grad_out
        # Scale gradient in Hadamard domain: dL/ds = sum_group(g_rot * q)
        H = get_hadamard_matrix(block, grad_out.device, grad_out.dtype)
        g_rot = (grad_out.reshape(-1, block) @ H).reshape(grad_out.shape)
        gg = g_rot.reshape(*grad_out.shape[:-1], grad_out.shape[-1] // g, g)
        grad_s = (gg.float() * q_i8.float()).sum(dim=-1, keepdim=True).to(ctx.scale_dtype)
        return grad_w, grad_s, None, None


# =========================== PTQ1_0 Group-128 STE Parametrization ===========================

class AwzealPTQ1ExpertParam(nn.Module):
    """Differentiable Hadamard-domain group-128 ternary PTQ1_0 STE parametrization.

    When `frozen_teacher=True` (default on >=400 GB clusters), keeps a frozen BF16 buffer
    `teacher_w` (~6 GB/GPU across 8x A100 for 24B routed MoE params) so:
      - `.quant_enabled = False` -> exact UNDRIFTING original BF16 teacher forward
      - `.quant_enabled = True`  -> Hadamard-rotated PTQ1_0 ternary STE student forward
    """

    def __init__(
        self,
        init_w: torch.Tensor,
        k_axis: int = -1,
        hadamard_block: int = 512,
        group_size: int = 128,
        frozen_teacher: bool = True,
    ):
        super().__init__()
        self.k_axis = k_axis
        self.hadamard_block = hadamard_block
        self.group_size = group_size
        self.quant_enabled = False
        self.frozen_teacher = frozen_teacher
        if frozen_teacher:
            self.register_buffer("teacher_w", init_w.detach().clone())
        # Compute initial optimal group-128 scale in Hadamard domain (explicitly on init_w.device!)
        with torch.no_grad():
            dev = init_w.device
            g = group_size
            with torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext():
                if init_w.ndim == 3 and init_w.shape[0] >= 32:
                    chunks = []
                    for i in range(0, init_w.shape[0], 32):
                        w = init_w[i:i + 32].detach().float()
                        if k_axis != -1 and k_axis != (w.ndim - 1):
                            w = w.transpose(k_axis, -1).contiguous()
                        w_rot = fwht_last_dim(w, hadamard_block)
                        wg = w_rot.reshape(*w_rot.shape[:-1], w_rot.shape[-1] // g, g)
                        chunks.append((wg.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5) * 1.35).to(torch.float32))
                    s0 = torch.cat(chunks, dim=0)
                else:
                    w = init_w.detach().float()
                    if k_axis != -1 and k_axis != (w.ndim - 1):
                        w = w.transpose(k_axis, -1).contiguous()
                    w_rot = fwht_last_dim(w, hadamard_block)
                    wg = w_rot.reshape(*w_rot.shape[:-1], w_rot.shape[-1] // g, g)
                    s0 = (wg.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5) * 1.35).to(torch.float32)
        self.scale = nn.Parameter(s0.to(init_w.device))

    def _quant_rotated(self, w_rot: torch.Tensor) -> torch.Tensor:
        g = self.group_size
        orig_dtype = w_rot.dtype
        wg = w_rot.float().reshape(*w_rot.shape[:-1], w_rot.shape[-1] // g, g)
        s = self.scale.float().abs().clamp(min=1e-5)
        u = wg / s
        q = torch.clamp(torch.round(u), -1.0, 1.0)
        # Straight-through estimator with unit gradient on [-1.5, 1.5]
        q_ste = u + (q - u).detach()
        out = (q_ste * s).reshape_as(w_rot)
        return out.to(orig_dtype)

    def forward(self, W: torch.Tensor) -> torch.Tensor:
        if not self.quant_enabled:
            if self.frozen_teacher and hasattr(self, "teacher_w"):
                return self.teacher_w.to(device=W.device, dtype=W.dtype)
            return W
        transposed = (self.k_axis != -1 and self.k_axis != (W.ndim - 1))
        w = W.transpose(self.k_axis, -1).contiguous() if transposed else W
        w_q = _HadamardPTQ1STE.apply(w, self.scale, self.hadamard_block, self.group_size)
        return w_q.transpose(self.k_axis, -1).contiguous() if transposed else w_q

    @torch.no_grad()
    def export_rotated_ternary_and_scales(
        self,
        W: torch.Tensor,
        scale_mode: str = "refit",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (trits int8 [-1,0,+1], scales float16) in Hadamard-rotated [..., K] layout."""
        transposed = (self.k_axis != -1 and self.k_axis != (W.ndim - 1))
        w = W.detach().float()
        if transposed:
            w = w.transpose(self.k_axis, -1).contiguous()
        w_rot = fwht_last_dim(w, self.hadamard_block)
        g = self.group_size
        wg = w_rot.reshape(*w_rot.shape[:-1], w_rot.shape[-1] // g, g)
        s = self.scale.detach().float().abs().clamp(min=1e-5)
        q = torch.clamp(torch.round(wg / s), -1.0, 1.0).to(torch.int8)
        if str(scale_mode).lower() == "trained":
            s_out = s.squeeze(-1).clamp(min=1e-6).to(torch.float16)
        else:
            # Refit closed-form optimal scale per block for minimum reconstruction MSE
            num = (wg * q.float()).sum(dim=-1)
            den = (q.float() * q.float()).sum(dim=-1).clamp(min=1.0)
            s_out = (num / den).clamp(min=1e-6).to(torch.float16)
        return q.reshape_as(w_rot).cpu().numpy(), s_out.cpu().numpy()


# =========================== Bit-Exact PTQ1_0 Packer (Matches awzeal_quant.py / bonsai.c) ===========================

def _build_ptq1_luts() -> Tuple[np.ndarray, np.ndarray]:
    enc5 = np.array([(k * 256 + 242) // 243 for k in range(243)], dtype=np.uint8)
    enc4 = np.array([(k * 256 + 80) // 81 for k in range(81)], dtype=np.uint8)
    return enc5, enc4


_PTQ1_ENC5, _PTQ1_ENC4 = _build_ptq1_luts()


def pack_ptq1_0_matrix(trits_2d: np.ndarray, scales_2d: np.ndarray) -> bytes:
    """Pack [M, K] int8 trits {-1,0,+1} + [M, K//128] float16 scales into BIT-EXACT awzeal TYPE_PTQ1_0 (143, 28 B/128).

    Matches awzeal_quant.py / bonsai.c / awzeal_cuda_hooks.cu bit-for-bit:
      - Bytes  0..15: 16 bytes of 5 reciprocal-base-3 trits (e = j + 16*n, elems 0..79)
      - Bytes 16..23:  8 bytes of 5 reciprocal-base-3 trits (e = 80 + j + 8*n, elems 80..119)
      - Bytes 24..25:  2 bytes of 4 reciprocal-base-3 trits (e = 120 + j + 2*n, elems 120..127)
      - Bytes 26..27: float16 scale LAST
    """
    t = np.asarray(trits_2d, dtype=np.int8)
    assert t.shape[-1] % 128 == 0, f"K={t.shape[-1]} not divisible by 128"
    n_blk = t.size // 128
    u = np.clip(t.reshape(n_blk, 128), -1, 1).astype(np.int32) + 1
    s_f16 = np.asarray(scales_2d, dtype=np.float16).reshape(n_blk)

    out = np.empty((n_blk, 28), dtype=np.uint8)
    p0 = u[:, :80].reshape(n_blk, 5, 16)
    k0 = p0[:, 0, :] * 81 + p0[:, 1, :] * 27 + p0[:, 2, :] * 9 + p0[:, 3, :] * 3 + p0[:, 4, :]
    out[:, :16] = _PTQ1_ENC5[k0]

    p1 = u[:, 80:120].reshape(n_blk, 5, 8)
    k1 = p1[:, 0, :] * 81 + p1[:, 1, :] * 27 + p1[:, 2, :] * 9 + p1[:, 3, :] * 3 + p1[:, 4, :]
    out[:, 16:24] = _PTQ1_ENC5[k1]

    p2 = u[:, 120:128].reshape(n_blk, 4, 2)
    k2 = p2[:, 0, :] * 27 + p2[:, 1, :] * 9 + p2[:, 2, :] * 3 + p2[:, 3, :]
    out[:, 24:26] = _PTQ1_ENC4[k2]

    out[:, 26:28] = s_f16.view(np.uint8).reshape(n_blk, 2)
    return out.tobytes()


# =========================== Model Wrapping & Loss ===========================

def wrap_qwen4_moe_experts(
    model: nn.Module,
    hadamard_block: int = 512,
    group_size: int = 128,
    frozen_teacher: bool = True,
) -> Tuple[List[AwzealPTQ1ExpertParam], List[dict]]:
    """Freeze entire model, then attach PTQ1_0 STE parametrization to all routed MoE experts."""
    for p in model.parameters():
        p.requires_grad = False

    params_wrapped: List[AwzealPTQ1ExpertParam] = []
    meta_records: List[dict] = []

    # Snapshot named_modules() BEFORE registering parametrizations so we NEVER recurse into
    # newly-added `mod.parametrizations.*` child modules!
    for mod_name, mod in list(model.named_modules()):
        if "experts" not in mod_name or "shared" in mod_name or "parametrizations" in mod_name:
            continue
        # Case A: 3D fused parameter module (gate_up_proj [256, 1024, 2048] / down_proj [256, 2048, 512])
        # Case B: per-expert 2D Linear (experts.<i>.gate_proj.weight, up_proj.weight, down_proj.weight)
        for pname in list(getattr(mod, "_parameters", {}).keys()):
            p = mod._parameters.get(pname)
            if p is None or p.ndim not in (2, 3):
                continue
            full_name = f"{mod_name}.{pname}"
            if not any(k in full_name for k in ("gate_up", "gate_proj", "up_proj", "down_proj", "w1", "w2", "w3")):
                continue
            shape = tuple(p.shape)
            if p.ndim == 3:
                if "down" in full_name:
                    k_axis = 2 if shape[2] == 512 else (1 if shape[1] == 512 else 2)
                else:
                    k_axis = 2 if shape[2] == 2048 else (1 if shape[1] == 2048 else 2)
            else:
                k_axis = 1
            if shape[k_axis] % group_size != 0:
                continue
            p.requires_grad = True
            hook = AwzealPTQ1ExpertParam(
                p,
                k_axis=k_axis,
                hadamard_block=hadamard_block,
                group_size=group_size,
                frozen_teacher=frozen_teacher,
            )
            parametrize.register_parametrization(mod, pname, hook)
            params_wrapped.append(hook)
            meta_records.append({"module": mod_name, "param": pname, "shape": list(shape), "k_axis": k_axis})
        # CRITICAL 256x speedup: Qwen4MoeTextExperts.forward loops over expert_idx in 0..255
        # indexing self.gate_up_proj[expert_idx] / self.down_proj[expert_idx].
        # Caching inside mod.forward evaluates Hadamard+PTQ1_0 ONCE per layer forward (and once on grad-ckpt backward)
        # instead of 256x per layer!
        if parametrize.is_parametrized(mod) and not getattr(mod, "_awzeal_cached_wrapped", False):
            orig_fwd = mod.forward
            def _cached_fwd(*f_args, _orig=orig_fwd, **f_kwargs):
                with parametrize.cached():
                    return _orig(*f_args, **f_kwargs)
            mod.forward = _cached_fwd
            mod._awzeal_cached_wrapped = True

    print(
        f"[QAT] Wrapped {len(params_wrapped)} routed MoE expert tensors across model "
        f"(frozen_teacher={frozen_teacher}, non-MoE trunk frozen).",
        flush=True,
    )
    if meta_records:
        print(f"[QAT] Sample wrapped tensors: {meta_records[:4]}", flush=True)
    return params_wrapped, meta_records


def wrap_dense_ffn_ptq1(
    model: nn.Module,
    hadamard_block: int = 512,
    group_size: int = 128,
    frozen_teacher: bool = True,
) -> Tuple[List[AwzealPTQ1ExpertParam], List[dict]]:
    """Freeze entire model, then attach PTQ1_0 STE parametrization to all dense FFN projections
    (gate_proj / up_proj / down_proj / w1 / w2 / w3) for Qwen3.5-4B / Qwen3.5-27B / Qwen4-4B."""
    for p in model.parameters():
        p.requires_grad = False

    params_wrapped: List[AwzealPTQ1ExpertParam] = []
    meta_records: List[dict] = []

    for mod_name, mod in list(model.named_modules()):
        if (
            "parametrizations" in mod_name
            or "experts" in mod_name
            or "visual" in mod_name
            or "vision" in mod_name
        ):
            continue
        if not isinstance(mod, nn.Linear):
            continue
        leaf = mod_name.rsplit(".", 1)[-1]
        if leaf not in ("gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"):
            continue
        p = mod._parameters.get("weight")
        if p is None or p.ndim != 2:
            continue
        shape = tuple(p.shape)
        if shape[1] % group_size != 0:
            continue
        p.requires_grad = True
        hook = AwzealPTQ1ExpertParam(
            p,
            k_axis=1,
            hadamard_block=hadamard_block,
            group_size=group_size,
            frozen_teacher=frozen_teacher,
        )
        parametrize.register_parametrization(mod, "weight", hook)
        params_wrapped.append(hook)
        meta_records.append({"module": mod_name, "param": "weight", "shape": list(shape), "k_axis": 1})

    print(
        f"[QAT] Wrapped {len(params_wrapped)} dense FFN linear tensors across model "
        f"(policy=dense-ptq1, hadamard={hadamard_block}, frozen_teacher={frozen_teacher}).",
        flush=True,
    )
    if meta_records:
        print(f"[QAT] Sample dense wrapped tensors: {meta_records[:4]}", flush=True)
    return params_wrapped, meta_records


@torch.no_grad()
def calibrate_and_prune_moe_experts(
    model: nn.Module,
    calib_seqs: List[List[int]],
    device_in: torch.device,
    keep_experts: int = 32,
    max_calib_seqs: int = 128,
    work_dir: Optional[Path] = None,
) -> Dict[int, List[int]]:
    """Calibrate per-layer MoE router top-k expert frequencies over sovereign corpus sequences,
    then structurally prune 256 -> `keep_experts` per layer in-place (router + routed experts)."""
    model.eval()
    router_modules: Dict[int, nn.Module] = {}
    expert_modules: Dict[int, nn.Module] = {}
    for mod_name, mod in model.named_modules():
        parts = mod_name.split(".")
        digits = [int(t) for t in parts if t.isdigit()]
        if not digits:
            continue
        lid = digits[0]
        leaf = parts[-1]
        if leaf == "gate" and ("mlp" in parts or "block_sparse_moe" in parts) and isinstance(mod, nn.Linear):
            router_modules[lid] = mod
        elif leaf == "experts" and ("mlp" in parts or "block_sparse_moe" in parts):
            expert_modules[lid] = mod

    if not router_modules or not expert_modules:
        raise RuntimeError(
            f"Could not locate MoE router/expert modules for pruning "
            f"(routers={len(router_modules)}, experts={len(expert_modules)})"
        )

    top_k = int(getattr(getattr(model.config, "text_config", model.config), "num_experts_per_tok", 8))
    counts: Dict[int, torch.Tensor] = {}
    handles = []

    for lid, rmod in router_modules.items():
        n_exp = int(rmod.weight.shape[0])
        counts[lid] = torch.zeros(n_exp, dtype=torch.long)

        def _make_hook(layer_idx: int, k: int):
            def _hook(_m, _inp, out):
                logits = out[0] if isinstance(out, tuple) else out
                flat = logits.detach().float().reshape(-1, logits.shape[-1])
                kk = min(k, flat.shape[-1])
                top_idx = torch.topk(flat, k=kk, dim=-1).indices.reshape(-1).cpu()
                counts[layer_idx].index_add_(0, top_idx, torch.ones_like(top_idx, dtype=torch.long))
            return _hook

        handles.append(rmod.register_forward_hook(_make_hook(lid, top_k)))

    n_run = min(max_calib_seqs, len(calib_seqs))
    print(f"[PRUNE] Calibrating MoE expert utilization over {n_run} sovereign sequences (keep={keep_experts})...", flush=True)
    try:
        for i in range(n_run):
            inp = torch.tensor([calib_seqs[i]], dtype=torch.long, device=device_in)
            _ = model(inp)
    finally:
        for h in handles:
            h.remove()

    kept_map: Dict[int, List[int]] = {}
    for lid in sorted(router_modules.keys()):
        c = counts[lid]
        n_exp = int(c.numel())
        k_keep = min(keep_experts, n_exp)
        # Keep top-frequency experts, sorted ascending for deterministic tensor ordering
        sel = torch.topk(c, k=k_keep, largest=True).indices.sort().values.tolist()
        kept_map[lid] = [int(x) for x in sel]
        idx_t = torch.tensor(sel, dtype=torch.long)

        # Slice router gate [E, H] -> [k_keep, H]
        rmod = router_modules[lid]
        r_dev = rmod.weight.device
        rmod.weight = nn.Parameter(rmod.weight.data[idx_t.to(r_dev)].contiguous(), requires_grad=False)
        if getattr(rmod, "bias", None) is not None:
            rmod.bias = nn.Parameter(rmod.bias.data[idx_t.to(r_dev)].contiguous(), requires_grad=False)
        if hasattr(rmod, "out_features"):
            rmod.out_features = k_keep

        # Slice routed experts (Case A: fused 3D params, Case B: ModuleList of per-expert MLPs)
        emod = expert_modules.get(lid)
        if emod is not None:
            if isinstance(emod, nn.ModuleList):
                new_list = nn.ModuleList([emod[i] for i in sel])
                parent_name = ""
                for mn, m in model.named_modules():
                    if m is emod:
                        parent_name = mn
                        break
                if parent_name:
                    p_mod = model.get_submodule(parent_name.rsplit(".", 1)[0])
                    setattr(p_mod, "experts", new_list)
            else:
                for pname in list(emod._parameters.keys()):
                    param = emod._parameters[pname]
                    if param is not None and param.ndim == 3 and param.shape[0] == n_exp:
                        pdev = param.device
                        emod._parameters[pname] = nn.Parameter(
                            param.data[idx_t.to(pdev)].contiguous(),
                            requires_grad=param.requires_grad,
                        )
                if hasattr(emod, "num_experts"):
                    emod.num_experts = k_keep

    # Update config expert counts
    for cfg_obj in (model.config, getattr(model.config, "text_config", None)):
        if cfg_obj is not None and hasattr(cfg_obj, "num_experts"):
            cfg_obj.num_experts = keep_experts

    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        out_p = work_dir / "pruned_expert_indices.json"
        out_p.write_text(json.dumps({"keep_experts": keep_experts, "layers": kept_map}, indent=2))
        print(f"[PRUNE] Saved pruned expert map -> {out_p} ({len(kept_map)} layers -> {keep_experts} experts/layer)", flush=True)
    return kept_map


def clip_grad_norm_multigpu(params: List[torch.nn.Parameter], max_norm: float) -> float:
    """Device-safe global L2 gradient clipping across parameters sharded over 4-8 GPUs."""
    sq_sum = 0.0
    grads = []
    for p in params:
        if p.grad is not None:
            g = p.grad.detach()
            sq_sum += float(g.float().pow(2).sum().item())
            grads.append(g)
    total_norm = math.sqrt(sq_sum)
    if total_norm > max_norm and total_norm > 0.0:
        coef = max_norm / (total_norm + 1e-6)
        for g in grads:
            g.mul_(coef)
    return total_norm


def set_quant_mode(hooks: List[AwzealPTQ1ExpertParam], enabled: bool) -> None:
    for h in hooks:
        h.quant_enabled = enabled


def attach_router_dropout(model: nn.Module, dropout_p: float) -> int:
    """Attach training-only dropout hooks to MoE router gates to regularize routing collapse."""
    if dropout_p <= 0.0:
        return 0
    attached = 0
    for mod_name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if (
            (mod_name.endswith(".mlp.gate") or mod_name.endswith(".router"))
            and "shared" not in mod_name
        ):
            def _hook(m, _inp, out, _p=float(dropout_p)):
                if m.training and torch.is_tensor(out):
                    return F.dropout(out, p=_p, training=True)
                return out

            mod.register_forward_hook(_hook)
            attached += 1
    if attached:
        print(f"[QAT] Attached router_dropout={dropout_p} to {attached} MoE router gates.", flush=True)
    return attached


def chunked_kl_ce_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    chunk_tokens: int = 64,
    ce_weight: float = 0.05,
    kl_mode: str = "symmetric",
    loss_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float, float]:
    """Memory-safe chunked Forward/Reverse/Symmetric KL + optional CE over 248,320 vocab."""
    s_flat = student_logits[:, :-1, :].reshape(-1, student_logits.size(-1))
    t_flat = teacher_logits[:, :-1, :].reshape(-1, teacher_logits.size(-1))
    y_flat = labels[:, 1:].reshape(-1)
    m_flat = (
        loss_mask[:, 1:].reshape(-1).to(device=s_flat.device, dtype=torch.float32)
        if loss_mask is not None
        else None
    )
    N = s_flat.size(0)
    denom = (
        float(m_flat.sum().item())
        if m_flat is not None
        else float(N)
    )
    if denom <= 0.0:
        return student_logits.new_zeros((), dtype=torch.float32), 0.0, 0.0

    mode = str(kl_mode or "symmetric").lower()
    total_loss = student_logits.new_zeros((), dtype=torch.float32)
    kl_metric_acc = 0.0
    ce_acc = 0.0
    for i in range(0, N, chunk_tokens):
        sc = s_flat[i:i + chunk_tokens].float()
        tc = t_flat[i:i + chunk_tokens].float()
        yc = y_flat[i:i + chunk_tokens]
        mc = m_flat[i:i + chunk_tokens] if m_flat is not None else None
        if mc is not None and float(mc.sum().item()) <= 0.0:
            continue

        log_ps = F.log_softmax(sc, dim=-1)
        log_pt = F.log_softmax(tc, dim=-1)
        ps = log_ps.exp()
        pt = log_pt.exp()
        kl_fwd_tok = (pt * (log_pt - log_ps)).sum(dim=-1)
        kl_rev_tok = (ps * (log_ps - log_pt)).sum(dim=-1)
        ce_tok = F.cross_entropy(sc, yc, reduction="none")

        if mode == "reverse":
            kl_tok = kl_rev_tok
        elif mode == "forward":
            kl_tok = kl_fwd_tok
        else:
            kl_tok = 0.5 * kl_fwd_tok + 0.5 * kl_rev_tok

        if mc is not None:
            kl_sum = (kl_tok * mc).sum() / denom
            ce_sum = (ce_tok * mc).sum() / denom
            metric_tok = (kl_rev_tok if mode == "reverse" else kl_fwd_tok) * mc
            kl_metric_acc += float(metric_tok.sum().detach()) / denom
            ce_acc += float(ce_sum.detach())
            total_loss = total_loss + kl_sum + ce_weight * ce_sum
        else:
            weight = sc.size(0) / denom
            kl_mean = kl_tok.mean()
            ce_mean = ce_tok.mean()
            metric_mean = kl_rev_tok.mean() if mode == "reverse" else kl_fwd_tok.mean()
            total_loss = total_loss + weight * (kl_mean + ce_weight * ce_mean)
            kl_metric_acc += weight * float(metric_mean.detach())
            ce_acc += weight * float(ce_mean.detach())
    return total_loss, kl_metric_acc, ce_acc


# =========================== Sovereign Local Corpus Loader (Zero HF Dependency) ===========================

def build_token_stream(
    tokenizer,
    seq_len: int = 512,
    val_seqs: int = 24,
    max_train_seqs: int = 6000,
    corpus_jsonl: Optional[str] = None,
):
    """Build mixed token sequences from local sovereign AitherOS JSONL corpus (zero HuggingFace network calls)."""
    texts: List[str] = []
    if corpus_jsonl and Path(corpus_jsonl).exists():
        with open(corpus_jsonl, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                txt = ""
                if isinstance(row.get("messages"), list):
                    parts = []
                    for m in row["messages"]:
                        role = m.get("role", "user")
                        c = m.get("content") or ""
                        if isinstance(c, str) and c.strip():
                            parts.append(f"<|im_start|>{role}\n{c}<|im_end|>")
                    txt = "\n".join(parts)
                elif isinstance(row.get("conversations"), list):
                    parts = []
                    for m in row["conversations"]:
                        role = m.get("from", "user")
                        c = m.get("value") or ""
                        if isinstance(c, str) and c.strip():
                            parts.append(f"<|im_start|>{role}\n{c}<|im_end|>")
                    txt = "\n".join(parts)
                elif row.get("text"):
                    txt = str(row["text"])
                elif row.get("instruction") or row.get("prompt"):
                    q = str(row.get("instruction") or row.get("prompt") or "")
                    inp_s = str(row.get("input") or "")
                    if inp_s:
                        q = f"{q}\n{inp_s}"
                    a = str(row.get("output") or row.get("response") or row.get("completion") or "")
                    txt = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>"
                elif row.get("payload"):
                    src = str(row.get("source") or "aither")
                    pl = row["payload"]
                    pl_s = pl if isinstance(pl, str) else json.dumps(pl, ensure_ascii=False)
                    txt = f"[{src}]\n{pl_s}"
                if len(txt) >= 80:
                    texts.append(txt)
        print(f"[DATA] Loaded {len(texts)} sovereign local samples from {corpus_jsonl} (ZERO HF Hub calls!)", flush=True)
        assert len(texts) > 0, f"No valid text rows parsed from {corpus_jsonl}!"
    else:
        raise FileNotFoundError(f"Local --corpus-jsonl is required in sovereign offline mode (got: {corpus_jsonl!r})")

    rng = np.random.default_rng(42)
    rng.shuffle(texts)

    eos = tokenizer.eos_token_id or 248046
    seqs: List[List[int]] = []
    buf: List[int] = []
    # Repeat epochs if corpus is compact so training stream never runs dry
    passes = 0
    while len(seqs) < val_seqs + max_train_seqs and passes < 12:
        passes += 1
        for txt in texts:
            ids = tokenizer.encode(txt, add_special_tokens=False)
            if not ids:
                continue
            buf.extend(ids)
            buf.append(eos)
            while len(buf) >= seq_len + 1:
                seqs.append(buf[:seq_len + 1])
                buf = buf[seq_len + 1:]
                if len(seqs) >= val_seqs + max_train_seqs:
                    break
            if len(seqs) >= val_seqs + max_train_seqs:
                break
        if passes == 1 and len(seqs) >= val_seqs + 200:
            break

    val_data = seqs[:val_seqs]
    train_data = seqs[val_seqs:]
    print(f"[DATA] Packed {len(val_data)} val + {len(train_data)} train sequences (seq_len={seq_len}, passes={passes})", flush=True)
    return val_data, train_data


@torch.no_grad()
def evaluate_kl_and_ppl(model, hooks, val_data: List[List[int]], device_in) -> dict:
    model.eval()
    t_ce_list, s_ce_list, kl_list = [], [], []
    # Cache quantized weights across the entire eval loop (weights are static in no_grad eval!)
    set_quant_mode(hooks, False)
    with parametrize.cached():
        t_logits_all = []
        for seq in val_data:
            inp = torch.tensor([seq], dtype=torch.long, device=device_in)
            t_logits_all.append(model(inp).logits.cpu())
    set_quant_mode(hooks, True)
    with parametrize.cached():
        for seq, t_logits_cpu in zip(val_data, t_logits_all):
            inp = torch.tensor([seq], dtype=torch.long, device=device_in)
            s_logits = model(inp).logits
            dev = s_logits.device
            t_logits = t_logits_cpu.to(dev)
            labels = inp.to(dev)
            _, kl_fwd, s_ce = chunked_kl_ce_loss(s_logits, t_logits, labels, ce_weight=0.05)
            tl = t_logits[:, :-1, :].reshape(-1, t_logits.size(-1)).float()
            yl = labels[:, 1:].reshape(-1)
            t_ce = float(F.cross_entropy(tl, yl))
            t_ce_list.append(t_ce)
            s_ce_list.append(s_ce)
            kl_list.append(kl_fwd)
            del t_logits, s_logits
    del t_logits_all
    t_ce_m = float(np.mean(t_ce_list))
    s_ce_m = float(np.mean(s_ce_list))
    kl_m = float(np.mean(kl_list))
    return {
        "teacher_ppl": round(math.exp(min(t_ce_m, 20.0)), 4),
        "student_ppl": round(math.exp(min(s_ce_m, 20.0)), 4),
        "val_kl_fwd": round(kl_m, 6),
        "ppl_ratio": round(math.exp(min(s_ce_m - t_ce_m, 20.0)), 4),
    }


@torch.no_grad()
def smoke_generate(model, tokenizer, hooks, device_in) -> dict:
    model.eval()
    set_quant_mode(hooks, True)
    prompts = {
        "math_logic": "What is 17 * 23 + 41? Reply with the single integer only.",
        "code_merge": "Write a concise Python function `merge_intervals(intervals)` that merges overlapping intervals. Output code only.",
    }
    out = {}
    with parametrize.cached():
        for key, p in prompts.items():
            chat = f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            ids = tokenizer.encode(chat, return_tensors="pt").to(device_in)
            gen = model.generate(ids, max_new_tokens=96, do_sample=False, use_cache=True)
            txt = tokenizer.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip()
            out[key] = txt
            print(f"[SMOKE {key}] {txt[:200]}", flush=True)
    return out


# =========================== GGUF MoE Expert Swapper (Produces Bit-Exact PTQ1_0 GGUF!) ===========================

def export_experts_safetensors(
    model,
    hooks,
    meta_records,
    out_dir: Path,
    quant_policy: str = "qwen4-mote-ptq1-kl-qat",
    hadamard_block: int = 512,
    prune_experts: int = 0,
    scale_mode: str = "refit",
) -> Path:
    """Export trained Hadamard-rotated PTQ1_0 packed byte blobs + metadata JSON (MoE 3D or dense 2D)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    blob_path = out_dir / "qwen4_ptq1_experts.bin"
    manifest = {
        "hadamard_block": int(hadamard_block),
        "group_size": 128,
        "ggml_type": 143,
        "quant_policy": quant_policy,
        "prune_experts": int(prune_experts),
        "scale_mode": str(scale_mode),
        "tensors": {},
    }
    offset = 0
    with open(blob_path, "wb") as bf:
        for mod_name, mod in model.named_modules():
            if not parametrize.is_parametrized(mod):
                continue
            for pname, plist in mod.parametrizations.items():
                hook = plist[0]
                if not isinstance(hook, AwzealPTQ1ExpertParam):
                    continue
                orig_w = plist.original
                trits, scales = hook.export_rotated_ternary_and_scales(
                    orig_w,
                    scale_mode=scale_mode,
                )
                digits = [int(tok) for tok in mod_name.split(".") if tok.isdigit()]
                layer_id = digits[0] if digits else 0
                # Case 1: 3D fused MoE experts [E, M, K]
                if trits.ndim == 3 and "gate_up" in pname:
                    # Split fused [E, 2*inter, hidden] into gate [E, inter, hidden] and up [E, inter, hidden]
                    E, M2, K = trits.shape
                    inter = M2 // 2
                    for sub, sl in (("ffn_gate_exps.weight", slice(0, inter)), ("ffn_up_exps.weight", slice(inter, M2))):
                        sub_t = trits[:, sl, :].reshape(E * inter, K)
                        sub_s = scales[:, sl, :].reshape(E * inter, K // 128)
                        raw = pack_ptq1_0_matrix(sub_t, sub_s)
                        gname = f"blk.{layer_id}.{sub}"
                        bf.write(raw)
                        manifest["tensors"][gname] = {
                            "dims": [K, inter, E],
                            "ggml_type": 143,
                            "offset": offset,
                            "nbytes": len(raw),
                        }
                        offset += len(raw)
                elif trits.ndim == 3 and "down" in pname:
                    E, M, K = trits.shape
                    raw = pack_ptq1_0_matrix(trits.reshape(E * M, K), scales.reshape(E * M, K // 128))
                    gname = f"blk.{layer_id}.ffn_down_exps.weight"
                    bf.write(raw)
                    manifest["tensors"][gname] = {
                        "dims": [K, M, E],
                        "ggml_type": 143,
                        "offset": offset,
                        "nbytes": len(raw),
                    }
                    offset += len(raw)
                elif trits.ndim == 2:
                    # Case 2: Dense FFN linear [M, K] (gate_proj / up_proj / down_proj / w1 / w2 / w3)
                    M, K = trits.shape
                    leaf = mod_name.rsplit(".", 1)[-1]
                    if leaf in ("gate_proj", "w1"):
                        sub = "ffn_gate.weight"
                    elif leaf in ("up_proj", "w3"):
                        sub = "ffn_up.weight"
                    elif leaf in ("down_proj", "w2"):
                        sub = "ffn_down.weight"
                    else:
                        sub = f"{leaf}.weight"
                    raw = pack_ptq1_0_matrix(trits, scales)
                    gname = f"blk.{layer_id}.{sub}"
                    bf.write(raw)
                    manifest["tensors"][gname] = {
                        "dims": [K, M],
                        "ggml_type": 143,
                        "offset": offset,
                        "nbytes": len(raw),
                    }
                    offset += len(raw)
    man_path = out_dir / "qwen4_ptq1_experts.json"
    man_path.write_text(json.dumps(manifest, indent=2))
    print(f"[EXPORT] Packed {len(manifest['tensors'])} PTQ1_0 tensors ({quant_policy}) -> {blob_path} ({offset/1e9:.3f} GB)", flush=True)
    return man_path


def patch_base_gguf_with_ptq1(base_gguf: Path, expert_manifest: Path, out_gguf: Path) -> Path:
    """Clone official Qwen4 GGUF v3 (exact metadata, tokenizer, Q5_0 PLE, high-prec trunk),
    replacing blk.N.ffn_{gate,up,down}_exps.weight with trained bit-exact PTQ1_0 (type 143)
    and adding prism.hadamard.block_size = 512 metadata."""
    man = json.loads(expert_manifest.read_text())
    repl = man["tensors"]
    blob_path = expert_manifest.parent / "qwen4_ptq1_experts.bin"

    GGML_BLOCK = {
        0: (1, 4),      # F32
        1: (1, 2),      # F16
        2: (32, 18),    # Q4_0
        3: (32, 20),    # Q4_1
        6: (32, 22),    # Q5_0
        7: (32, 24),    # Q5_1
        8: (32, 34),    # Q8_0
        9: (32, 36),    # Q8_1
        10: (256, 84),  # Q2_K
        11: (256, 110), # Q3_K
        12: (256, 144), # Q4_K
        13: (256, 176), # Q5_K
        14: (256, 210), # Q6_K
        15: (256, 292), # Q8_K
        30: (1, 2),     # BF16
        142: (128, 34), # PQ2_0
        143: (128, 28), # PTQ1_0
    }
    SCALAR_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def copy_str(f):
        raw_n = f.read(8)
        n = struct.unpack("<Q", raw_n)[0]
        s = f.read(n)
        return raw_n + s, s.decode("utf-8", "replace")

    def copy_val(f, t):
        if t == 8:
            b, _ = copy_str(f)
            return b
        if t in SCALAR_SZ:
            return f.read(SCALAR_SZ[t])
        if t == 9:
            hdr = f.read(12)
            et, ln = struct.unpack("<IQ", hdr)
            parts = [hdr]
            if et == 8:
                for _ in range(ln):
                    b, _ = copy_str(f)
                    parts.append(b)
            elif et in SCALAR_SZ:
                parts.append(f.read(SCALAR_SZ[et] * ln))
            else:
                for _ in range(ln):
                    parts.append(copy_val(f, et))
            return b"".join(parts)
        raise ValueError(f"Unsupported GGUF kv type {t}")

    with open(base_gguf, "rb") as src, open(blob_path, "rb") as ebf, open(out_gguf, "wb") as dst:
        magic = src.read(4)
        assert magic == b"GGUF"
        ver, nt, nkv = struct.unpack("<IQQ", src.read(20))
        assert ver == 3
        kv_raw_chunks = []
        align = 32
        for _ in range(nkv):
            kb, kstr = copy_str(src)
            tb = src.read(4)
            t = struct.unpack("<I", tb)[0]
            vb = copy_val(src, t)
            if kstr == "general.alignment" and t == 4:
                align = struct.unpack("<I", vb)[0]
            kv_raw_chunks.append(kb + tb + vb)
        # Add prism.hadamard.block_size = 512 (uint32) and awzeal.quant.policy = "qwen4-mote-ptq1"
        def kv_u32(k: str, v: int) -> bytes:
            kb = k.encode()
            return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, v)
        def kv_str(k: str, v: str) -> bytes:
            kb, vb = k.encode(), v.encode()
            return struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb
        extra_kvs = [
            kv_u32("prism.hadamard.block_size", int(man["hadamard_block"])),
            kv_u32("awzeal.ptq1.group_size", int(man["group_size"])),
            kv_str("awzeal.quant.policy", str(man.get("quant_policy") or "qwen4-mote-ptq1-kl-qat")),
        ]
        tensors = []
        for _ in range(nt):
            _, name = copy_str(src)
            nd = struct.unpack("<I", src.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", src.read(8 * nd))
            tt, off = struct.unpack("<IQ", src.read(12))
            ne = 1
            for d in dims:
                ne *= d
            bs, tb = GGML_BLOCK[tt]
            nbytes = (ne // bs) * tb
            tensors.append((name, dims, tt, off, nbytes))
        pos = src.tell()
        src_data_off = ((pos + align - 1) // align) * align

        # Write new header + KVs + updated tensor table
        dst.write(b"GGUF")
        dst.write(struct.pack("<IQQ", 3, nt, nkv + len(extra_kvs)))
        for c in kv_raw_chunks:
            dst.write(c)
        for c in extra_kvs:
            dst.write(c)

        new_off = 0
        plan = []
        swapped = 0
        for name, dims, tt, off, nbytes in tensors:
            if name in repl:
                r = repl[name]
                new_tt = int(r["ggml_type"])
                new_nb = int(r["nbytes"])
                new_dims = tuple(int(d) for d in r.get("dims", dims))
                plan.append(("repl", name, r["offset"], new_nb, new_off))
                swapped += 1
            else:
                new_tt = tt
                new_nb = nbytes
                new_dims = dims
                plan.append(("orig", name, src_data_off + off, new_nb, new_off))
            nb_enc = name.encode()
            dst.write(struct.pack("<Q", len(nb_enc)) + nb_enc)
            dst.write(struct.pack("<I", len(new_dims)))
            dst.write(struct.pack(f"<{len(new_dims)}Q", *new_dims))
            dst.write(struct.pack("<IQ", new_tt, new_off))
            new_off = ((new_off + new_nb + align - 1) // align) * align

        # Pad to data alignment
        cur_p = dst.tell()
        pad = ((cur_p + align - 1) // align) * align - cur_p
        if pad:
            dst.write(b"\x00" * pad)
        dst_data_start = dst.tell()

        # Stream tensor payloads in 32 MB chunks
        CHUNK = 32 * 1024 * 1024
        for kind, name, s_off, nbytes, d_off in plan:
            target_pos = dst_data_start + d_off
            if dst.tell() < target_pos:
                dst.write(b"\x00" * (target_pos - dst.tell()))
            rf = ebf if kind == "repl" else src
            rf.seek(s_off)
            rem = nbytes
            while rem > 0:
                buf = rf.read(min(CHUNK, rem))
                assert buf, f"Unexpected EOF copying {name}"
                dst.write(buf)
                rem -= len(buf)

    print(f"[GGUF] Wrote {out_gguf} ({out_gguf.stat().st_size / 1e9:.2f} GB, swapped {swapped} MoE tensors -> PTQ1_0)", flush=True)
    return out_gguf


# =========================== On-Policy GKD Phase (v2.2) ===========================

def _import_gkd_rollout():
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import awzeal_gkd_rollout as gkd_mod
    return gkd_mod


def run_on_policy_gkd_phase(
    model,
    tokenizer,
    hooks: List[AwzealPTQ1ExpertParam],
    w_params: List[torch.nn.Parameter],
    s_params: List[torch.nn.Parameter],
    opt,
    args,
    *,
    device_in,
    t_start: float,
    log_path: Path,
) -> dict:
    """Run post-QAT on-policy student-rollout reverse-KL GKD (single-turn >=2048 + multi-turn).

    When `--gkd-rollout-backend awzeal_d`, queries `awzeal-d` (`loop_steer=False`, >100 tok/s)
    and FAILS CLOSED if `/health` is unreachable instead of silently burning eager PyTorch time.
    """
    gkd_mod = _import_gkd_rollout()
    backend = str(args.gkd_rollout_backend).lower()
    harvest_path = Path(args.gkd_harvest_log) if str(args.gkd_harvest_log or "").strip() else None
    seq_cap = max(int(args.seq_len), int(args.gkd_rollout_max_tokens))

    transcripts: List[List[dict]] = []
    rollout_stats: dict = {"backend": backend}

    if backend == "awzeal_d":
        client = gkd_mod.AwzealDRolloutClient(
            args.gkd_awzeal_url,
            args.gkd_awzeal_model,
            timeout=300,
        )
        ok, detail = client.check_health()
        if not ok:
            raise RuntimeError(
                f"--gkd-rollout-backend=awzeal_d health check failed at "
                f"{args.gkd_awzeal_url}: {detail}. Start awzeal-d or pass "
                "--gkd-rollout-backend pytorch explicitly."
            )
        print(
            f"[GKD] Collecting fast awzeal-d rollouts from {args.gkd_awzeal_url} "
            f"(max_tokens={args.gkd_rollout_max_tokens}, multi_turn={args.gkd_multi_turn}, "
            f"max_turns={args.gkd_max_turns}, loop_steer=False)...",
            flush=True,
        )
        transcripts, rstats = gkd_mod.collect_awzeal_d_rollout_transcripts(
            client,
            prompt_suite=args.gkd_prompt_suite,
            rollout_max_tokens=int(args.gkd_rollout_max_tokens),
            multi_turn_enabled=bool(args.gkd_multi_turn),
            max_turns=int(args.gkd_max_turns),
            harvest_log_path=harvest_path,
        )
        rollout_stats.update(rstats)
    else:
        single_prompts, _agent_tasks = gkd_mod.select_gkd_prompts(args.gkd_prompt_suite)
        model.eval()
        set_quant_mode(hooks, True)
        with torch.no_grad(), parametrize.cached():
            for item in single_prompts:
                if (time.monotonic() - t_start) / 60.0 >= args.max_minutes:
                    break
                chat = f"<|im_start|>user\n{item['prompt']}<|im_end|>\n<|im_start|>assistant\n"
                ids = tokenizer.encode(chat, return_tensors="pt").to(device_in)
                gen = model.generate(
                    ids,
                    max_new_tokens=int(args.gkd_rollout_max_tokens),
                    do_sample=True,
                    temperature=0.6,
                    top_p=0.95,
                    use_cache=True,
                )
                comp = tokenizer.decode(gen[0, ids.shape[1]:], skip_special_tokens=False)
                transcripts.append(
                    [
                        {"role": "user", "content": item["prompt"]},
                        {"role": "assistant", "content": comp},
                    ]
                )
        rollout_stats["single_turn_rollouts"] = len(transcripts)
        if harvest_path is not None:
            harvested = gkd_mod.load_loop_steer_harvest(harvest_path)
            for rec in harvested:
                transcripts.append(rec["messages"])
            rollout_stats["harvest_records"] = len(harvested)

    encoded: List[Tuple[List[int], List[int]]] = []
    for msgs in transcripts:
        ids, mask = gkd_mod.tokenize_messages_with_assistant_mask(
            tokenizer,
            msgs,
            max_seq_len=seq_cap,
        )
        if len(ids) >= 8 and sum(mask[1:]) > 0:
            encoded.append((ids, mask))

    if not encoded:
        raise RuntimeError("[GKD] No valid assistant-masked rollout sequences produced for GKD!")

    # Scale optimizer LR gently for GKD polish so AitherBench stays intact while loops collapse.
    lr_scale = max(0.05, float(args.gkd_lr_scale))
    for pg in opt.param_groups:
        pg["lr"] = float(pg["lr"]) * lr_scale

    model.train()
    opt.zero_grad(set_to_none=True)
    steps_done = 0
    kl_history: List[float] = []

    for g_step in range(1, int(args.gkd_steps) + 1):
        if (time.monotonic() - t_start) / 60.0 >= args.max_minutes:
            print(
                f"[GKD] Reached --max-minutes={args.max_minutes:.1f} at gkd_step={g_step}; stopping cleanly.",
                flush=True,
            )
            break

        step_t0 = time.monotonic()
        seq_ids, seq_mask = encoded[(g_step - 1) % len(encoded)]
        inp = torch.tensor([seq_ids], dtype=torch.long, device=device_in)
        lmask = torch.tensor([seq_mask], dtype=torch.float32, device=device_in)

        with torch.no_grad():
            set_quant_mode(hooks, False)
            t_logits = model(inp).logits.detach()
        set_quant_mode(hooks, True)
        s_logits = model(inp).logits
        dev = s_logits.device
        loss, kl_val, _ = chunked_kl_ce_loss(
            s_logits,
            t_logits.to(dev),
            inp.to(dev),
            chunk_tokens=64,
            ce_weight=0.0,
            kl_mode=args.gkd_kl_mode,
            loss_mask=lmask.to(dev),
        )
        loss.backward()
        gnorm = clip_grad_norm_multigpu(w_params + s_params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        steps_done += 1
        kl_history.append(kl_val)
        dt = time.monotonic() - step_t0
        del t_logits, s_logits, loss

        if g_step <= 5 or g_step % 10 == 0 or g_step == int(args.gkd_steps):
            print(
                f"[GKD {g_step:4d}/{args.gkd_steps}] kl_{args.gkd_kl_mode}={kl_val:.5f} "
                f"seq_toks={len(seq_ids)} asst_toks={int(sum(seq_mask))} "
                f"gnorm={gnorm:.2f} dt={dt:.2f}s elapsed={(time.monotonic()-t_start)/60:.1f}m",
                flush=True,
            )
            with open(log_path, "a") as lf:
                lf.write(
                    json.dumps(
                        {
                            "phase": "on_policy_gkd",
                            "gkd_step": g_step,
                            "kl_mode": args.gkd_kl_mode,
                            "gkd_kl": round(kl_val, 6),
                            "seq_toks": len(seq_ids),
                            "asst_toks": int(sum(seq_mask)),
                            "elapsed_min": round((time.monotonic() - t_start) / 60.0, 2),
                        }
                    )
                    + "\n"
                )

    return {
        "enabled": True,
        "backend": backend,
        "kl_mode": args.gkd_kl_mode,
        "prompt_suite": args.gkd_prompt_suite,
        "multi_turn": bool(args.gkd_multi_turn),
        "max_turns": int(args.gkd_max_turns),
        "rollout_max_tokens": int(args.gkd_rollout_max_tokens),
        "rollout_stats": rollout_stats,
        "sequences_loaded": len(encoded),
        "steps_completed": steps_done,
        "kl_first": round(kl_history[0], 6) if kl_history else None,
        "kl_last": round(kl_history[-1], 6) if kl_history else None,
    }


# =========================== Main QAT Loop ===========================

def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Local snapshot dir (from aitherkvcache / local SSD cache)")
    ap.add_argument("--corpus-jsonl", required=True, help="Local sovereign AitherOS JSONL training corpus")
    ap.add_argument("--work-dir", default="/workspace/qwen4_qat")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--micro-batch", type=int, default=4, help="Sequences per forward pass (cuts 256-expert loop 4x)")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr-weights", type=float, default=6e-5)
    ap.add_argument("--lr-scales", type=float, default=5e-4)
    ap.add_argument("--ce-weight", type=float, default=0.0, help="0.0 = pure frozen-teacher KL distillation (prevents trace overfitting)")
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--max-minutes", type=float, default=240.0, help="Hard wall-clock stop before budget cap")
    ap.add_argument("--quant-policy", default="qwen4-mote-ptq1", choices=("qwen4-mote-ptq1", "qwen4-mote-ptq1-pruned", "dense-ptq1", "qwen4-mote-pq2", "deepseek-mote-ptq1"))
    ap.add_argument("--hadamard-block", type=int, default=512)
    ap.add_argument("--prune-experts", type=int, default=0, help="If >0, calibrate router frequencies on corpus and prune MoE experts to N/layer before KL QAT")
    ap.add_argument("--prune-calibration-seqs", type=int, default=128)
    ap.add_argument("--local-base-gguf", default="", help="Optional local GGUF path to patch directly (zero HF calls)")
    ap.add_argument("--out-gguf-name", default="", help="Optional output GGUF filename inside --work-dir")
    ap.add_argument("--chunked-h2d-mb", type=int, default=16, help="Chunk size in MiB for single-GPU H2D copy (prevents GB10 co-resident copy starvation)")
    ap.add_argument("--no-frozen-teacher", action="store_true", help="Disable frozen BF16 teacher buffer on smaller VRAM boxes")
    ap.add_argument("--dry-inspect", action="store_true", help="Inspect wrapped expert modules and exit")
    _import_gkd_rollout().add_gkd_cli_args(ap)
    return ap


def main() -> int:
    args = build_arg_parser().parse_args()

    # Enforce 100% sovereign offline mode — ZERO HuggingFace Hub HTTP calls or 429 stalls during training!
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t_start = time.monotonic()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    log_path = work / "qat_metrics.jsonl"

    n_gpus = torch.cuda.device_count()
    print(f"[QAT] Starting OFFLINE sovereign Qwen4-35B-A3B KL Ternary QAT on {n_gpus} GPUs (micro_batch={args.micro_batch}, grad_accum={args.grad_accum})", flush=True)

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    try:
        from transformers import AutoModelForImageTextToText
    except ImportError:
        AutoModelForImageTextToText = None

    def _load_model(**kwargs):
        try:
            return AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
        except ValueError as exc:
            if AutoModelForImageTextToText is not None:
                print(f"[QAT] AutoModelForCausalLM unsupported ({exc}); using AutoModelForImageTextToText", flush=True)
                return AutoModelForImageTextToText.from_pretrained(args.model, **kwargs)
            raise

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    val_data, train_data = build_token_stream(
        tok,
        seq_len=args.seq_len,
        val_seqs=24,
        max_train_seqs=max(args.steps * args.micro_batch * args.grad_accum + 100, 3000),
        corpus_jsonl=args.corpus_jsonl,
    )

    print(f"[QAT] Loading {args.model} in BF16 across {n_gpus} GPUs (local_files_only=True, use_kernels=False)...", flush=True)
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    tcfg = getattr(cfg, "text_config", cfg)
    n_layers = int(getattr(tcfg, "num_hidden_layers", 40))
    if n_gpus >= 4:
        # Keep model.layers.1 WHOLE on GPU 0 (41 GB frozen PLE + 1.6 GB experts = ~47 GB peak / 80 GB!)
        # and spread layers 0 and 2..39 evenly across GPUs 1..n_gpus-1 (~10 GB base / ~25 GB peak per GPU!).
        dmap: Dict[str, int] = {
            "model.embed_tokens": 0,
            "model.rotary_emb": 0,
            "model.layers.0": 0,
            "model.layers.1": 0,
            "model.norm": n_gpus - 1,
            "model.hyper_connection_mixer": n_gpus - 1,
            "lm_head": n_gpus - 1,
        }
        worker_gpus = list(range(1, n_gpus))
        rem_layers = list(range(2, n_layers))
        # Slightly fewer layers on last GPU so lm_head + 248k-vocab logits have massive headroom
        weights = [1.0] * (len(worker_gpus) - 1) + [0.65]
        total_w = sum(weights)
        cum = 0.0
        boundaries = []
        for w_i in weights:
            cum += w_i / total_w
            boundaries.append(int(round(cum * len(rem_layers))))
        boundaries[-1] = len(rem_layers)
        prev = 0
        for g_id, end_i in zip(worker_gpus, boundaries):
            for li in rem_layers[prev:end_i]:
                dmap[f"model.layers.{li}"] = g_id
            prev = end_i
        print(f"[QAT] Explicit {n_gpus}-GPU shard map: GPU0=embed+layers[0,1](42.7GB PLE), GPUs 1..{n_gpus-1}=layers[2..{n_layers-1}]", flush=True)
        model = _load_model(
            dtype=torch.bfloat16,
            device_map=dmap,
            trust_remote_code=True,
            local_files_only=True,
            use_kernels=False,
        )
        print("[QAT] Post-load VRAM (GiB):", [round(torch.cuda.memory_allocated(i) / 1024**3, 2) for i in range(n_gpus)], flush=True)
    elif n_gpus == 1:
        # Load onto CPU single-threaded (avoids transformers 5.x multi-thread CUDA copy
        # deadlock on GB10 unified memory), then move parameters to cuda:0 in <=16 MB
        # chunks so co-resident live inference (the serving process) never starves H2D copies.
        os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
        model = _load_model(
            dtype=torch.bfloat16,
            device_map=None,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            local_files_only=True,
            use_kernels=False,
        )
        t_mv = time.monotonic()
        chunk_bytes = max(1, int(args.chunked_h2d_mb)) * 1024 * 1024
        with torch.no_grad():
            for _pname, _p in model.named_parameters():
                if _p.device.type == "cuda":
                    continue
                if _p.nbytes <= chunk_bytes or _p.ndim == 0:
                    _p.data = _p.data.to("cuda:0")
                else:
                    dst = torch.empty(_p.shape, dtype=_p.dtype, device="cuda:0")
                    row_bytes = max(1, _p.nbytes // max(1, _p.shape[0]))
                    step_rows = max(1, chunk_bytes // row_bytes)
                    for s in range(0, _p.shape[0], step_rows):
                        e = min(s + step_rows, _p.shape[0])
                        dst[s:e].copy_(_p.data[s:e])
                    _p.data = dst
            for _bname, _b in model.named_buffers():
                if _b.device.type != "cuda":
                    _b.data = _b.data.to("cuda:0")
        torch.cuda.synchronize()
        print(
            f"[QAT] Moved single-GPU model to cuda:0 in {time.monotonic()-t_mv:.1f}s "
            f"(chunked 16MB H2D, VRAM={round(torch.cuda.memory_allocated(0) / 1024**3, 2)} GiB)",
            flush=True,
        )
    else:
        max_mem = {i: f"{int(torch.cuda.get_device_properties(i).total_memory * 0.78 / 1024**3)}GiB" for i in range(n_gpus)}
        max_mem["cpu"] = "400GiB"
        model = _load_model(
            dtype=torch.bfloat16,
            device_map="balanced",
            max_memory=max_mem,
            trust_remote_code=True,
            local_files_only=True,
            use_kernels=False,
        )
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    if args.prune_experts > 0:
        device_cal = next(model.parameters()).device
        calibrate_and_prune_moe_experts(
            model,
            train_data,
            device_cal,
            keep_experts=args.prune_experts,
            max_calib_seqs=args.prune_calibration_seqs,
            work_dir=work,
        )

    if args.quant_policy == "dense-ptq1":
        hooks, meta_records = wrap_dense_ffn_ptq1(
            model,
            hadamard_block=args.hadamard_block,
            group_size=128,
            frozen_teacher=(not args.no_frozen_teacher),
        )
    else:
        hooks, meta_records = wrap_qwen4_moe_experts(
            model,
            hadamard_block=args.hadamard_block,
            group_size=128,
            frozen_teacher=(not args.no_frozen_teacher),
        )
    assert len(hooks) > 0, f"No tensors were wrapped for policy={args.quant_policy}! Inspect model.named_modules()."
    if args.router_dropout > 0.0:
        attach_router_dropout(model, args.router_dropout)
    if args.dry_inspect:
        print(
            f"[DRY-INSPECT] OK — wrapped {len(hooks)} expert tensors "
            f"(scale_mode={args.scale_mode}, router_dropout={args.router_dropout}, "
            f"on_policy_gkd={args.on_policy_gkd}, gkd_backend={args.gkd_rollout_backend}). "
            f"Sample: {meta_records[:6]}",
            flush=True,
        )
        return 0

    # Find input device
    device_in = next(model.parameters()).device

    # Step 0 baseline evaluation (BF16 teacher vs un-trained Hadamard PTQ1_0 student)
    m0 = evaluate_kl_and_ppl(model, hooks, val_data, device_in)
    smoke0 = smoke_generate(model, tok, hooks, device_in)
    rec0 = {"step": 0, "elapsed_s": round(time.monotonic() - t_start, 1), **m0, "smoke": smoke0}
    print(f"[STEP 0 BASELINE] {json.dumps(m0)}", flush=True)
    with open(log_path, "a") as lf:
        lf.write(json.dumps(rec0) + "\n")

    # Separate weight params vs scale params for AdamW8bit
    w_params = []
    s_params = []
    for mod in model.modules():
        if parametrize.is_parametrized(mod):
            for pname, plist in mod.parametrizations.items():
                if isinstance(plist[0], AwzealPTQ1ExpertParam):
                    w_params.append(plist.original)
                    s_params.append(plist[0].scale)

    try:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(
            [{"params": w_params, "lr": args.lr_weights}, {"params": s_params, "lr": args.lr_scales}],
            weight_decay=0.0,
        )
        print(f"[QAT] Using bitsandbytes AdamW8bit ({len(w_params)} expert tensors, {len(s_params)} scale tensors)", flush=True)
    except Exception as exc:
        print(f"[QAT] AdamW8bit unavailable ({exc}), falling back to AdamW", flush=True)
        opt = torch.optim.AdamW(
            [{"params": w_params, "lr": args.lr_weights}, {"params": s_params, "lr": args.lr_scales}],
            weight_decay=0.0,
        )

    warmup = min(40, max(5, args.steps // 12))

    def lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_mult)

    best_kl = m0["val_kl_fwd"]
    idx = 0
    model.train()
    opt.zero_grad(set_to_none=True)

    for step in range(1, args.steps + 1):
        if (time.monotonic() - t_start) / 60.0 >= args.max_minutes:
            print(f"[QAT] Reached --max-minutes={args.max_minutes:.1f}; stopping cleanly for export!", flush=True)
            break

        step_t0 = time.monotonic()
        acc_loss = 0.0
        acc_kl = 0.0
        for micro in range(args.grad_accum):
            batch_seqs = [train_data[(idx + b) % len(train_data)] for b in range(args.micro_batch)]
            idx += args.micro_batch
            inp = torch.tensor(batch_seqs, dtype=torch.long, device=device_in)
            with torch.no_grad():
                set_quant_mode(hooks, False)
                t_logits = model(inp).logits.detach()
            set_quant_mode(hooks, True)
            s_logits = model(inp).logits
            dev = s_logits.device
            loss, kl_fwd, _ = chunked_kl_ce_loss(s_logits, t_logits.to(dev), inp.to(dev), chunk_tokens=64, ce_weight=args.ce_weight)
            (loss / args.grad_accum).backward()
            acc_loss += float(loss.detach()) / args.grad_accum
            acc_kl += kl_fwd / args.grad_accum
            del t_logits, s_logits, loss

        gnorm = clip_grad_norm_multigpu(w_params + s_params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)

        dt = time.monotonic() - step_t0
        toks_per_s = (args.micro_batch * args.grad_accum * args.seq_len) / max(dt, 1e-6)
        if step <= 5 or step % 5 == 0:
            print(
                f"[STEP {step:4d}/{args.steps}] loss={acc_loss:.5f} kl_fwd={acc_kl:.5f} "
                f"gnorm={gnorm:.2f} lr={sched.get_last_lr()[0]:.2e} dt={dt:.2f}s ({toks_per_s:.0f} tok/s) "
                f"elapsed={(time.monotonic()-t_start)/60:.1f}m",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            ev = evaluate_kl_and_ppl(model, hooks, val_data, device_in)
            rec = {
                "step": step,
                "train_loss": round(acc_loss, 6),
                "train_kl_fwd": round(acc_kl, 6),
                "elapsed_min": round((time.monotonic() - t_start) / 60.0, 2),
                **ev,
            }
            if step % (args.eval_every * 2) == 0 or step == args.steps:
                rec["smoke"] = smoke_generate(model, tok, hooks, device_in)
            print(f"[EVAL step={step}] {json.dumps(ev)} (vs step0 kl={m0['val_kl_fwd']})", flush=True)
            with open(log_path, "a") as lf:
                lf.write(json.dumps(rec) + "\n")
            if ev["val_kl_fwd"] < best_kl:
                best_kl = ev["val_kl_fwd"]
                print(f"[BEST KL] New best val_kl_fwd={best_kl:.6f} at step={step} — exporting export_best!", flush=True)
                export_experts_safetensors(
                    model, hooks, meta_records, work / "export_best",
                    quant_policy=f"{args.quant_policy}-kl-qat",
                    hadamard_block=args.hadamard_block,
                    prune_experts=args.prune_experts,
                    scale_mode=args.scale_mode,
                )
            model.train()

    gkd_summary: dict = {"enabled": False}
    if args.on_policy_gkd and int(args.gkd_steps) > 0:
        if (time.monotonic() - t_start) / 60.0 < args.max_minutes:
            gkd_summary = run_on_policy_gkd_phase(
                model,
                tok,
                hooks,
                w_params,
                s_params,
                opt,
                args,
                device_in=device_in,
                t_start=t_start,
                log_path=log_path,
            )
        else:
            gkd_summary = {"enabled": True, "skipped": "max_minutes_reached"}

    # Final export + GGUF packing
    print("[QAT] Training loop complete — exporting final PTQ1_0 tensors...", flush=True)
    man_path = export_experts_safetensors(
        model, hooks, meta_records, work / "export_final",
        quant_policy=f"{args.quant_policy}-kl-qat",
        hadamard_block=args.hadamard_block,
        prune_experts=args.prune_experts,
        scale_mode=args.scale_mode,
    )
    final_eval = evaluate_kl_and_ppl(model, hooks, val_data, device_in)
    final_smoke = smoke_generate(model, tok, hooks, device_in)

    # Free GPU memory before optional local GGUF disk streaming (ZERO HF downloads!)
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()

    out_gguf_str = ""
    out_gguf_bytes = 0
    if args.local_base_gguf and Path(args.local_base_gguf).exists():
        default_gguf_name = (
            "AitherBits-4B-Qwen35-PTQ1_0.gguf"
            if args.quant_policy == "dense-ptq1"
            else "Qwen4-35B-A3B-PTQ1_0-MoTE.gguf"
        )
        out_gguf = work / (args.out_gguf_name or default_gguf_name)
        patch_base_gguf_with_ptq1(Path(args.local_base_gguf), man_path, out_gguf)
        out_gguf_str = str(out_gguf)
        out_gguf_bytes = out_gguf.stat().st_size

    # Write final summary JSON
    summary = {
        "model": args.model,
        "corpus_jsonl": args.corpus_jsonl,
        "elapsed_min": round((time.monotonic() - t_start) / 60.0, 2),
        "scale_mode": args.scale_mode,
        "router_dropout": args.router_dropout,
        "on_policy_gkd": gkd_summary,
        "step0_eval": m0,
        "final_eval": final_eval,
        "kl_reduction_x": round(m0["val_kl_fwd"] / max(final_eval["val_kl_fwd"], 1e-9), 2),
        "step0_smoke": smoke0,
        "final_smoke": final_smoke,
        "experts_manifest": str(man_path),
        "experts_bin_bytes": (man_path.parent / "qwen4_ptq1_experts.bin").stat().st_size,
        "out_gguf": out_gguf_str,
        "out_gguf_bytes": out_gguf_bytes,
    }
    (work / "qat_final_summary.json").write_text(json.dumps(summary, indent=2))
    (work / "QAT_COMPLETE").write_text(json.dumps({"status": "ok", "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
    print("[QAT DONE] " + json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
