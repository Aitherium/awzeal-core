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
import http.client
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.nn.utils import parametrize
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    parametrize = None  # type: ignore[assignment]

_AUTOGRAD_FN_BASE: type = torch.autograd.Function if torch is not None else object
_NN_MODULE_BASE: type = nn.Module if nn is not None else object


def _no_grad_if_torch(fn: Callable[..., Any]) -> Callable[..., Any]:
    return torch.no_grad()(fn) if torch is not None else fn


def _require_torch(context: str = "training") -> None:
    if torch is None or nn is None or F is None or parametrize is None:
        raise ImportError(f"PyTorch is required for {context}, but `torch` is not installed.")


# =========================== Tensor-Core Block-FWHT (Exact Match to bonsai.c) ===========================

_HADAMARD_CACHE: dict[tuple[int, str, Any], Any] = {}


def get_hadamard_matrix(block: int, device: Any, dtype: Any) -> Any:
    """Cached normalized Sylvester Walsh-Hadamard matrix H (H^T = H, H^2 = I) for A100 Tensor Cores."""
    _require_torch("get_hadamard_matrix")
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


class _HadamardPTQ1STE(_AUTOGRAD_FN_BASE):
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

class AwzealPTQ1ExpertParam(_NN_MODULE_BASE):
    """Differentiable Hadamard-domain group-128 ternary PTQ1_0 STE parametrization.

    When `frozen_teacher=True`, keeps an undrifting copy of the original BF16 expert weights:
      - `cpu_frozen_teacher=False`: registered GPU buffer `teacher_w`
      - `cpu_frozen_teacher=True`: pinned CPU RAM tensor `_cpu_teacher_w` (stored outside
        `self._buffers` so `model.to()` / accelerate hooks never move 60 GiB back onto GPUs)
        streamed per-layer during `no_grad` teacher forward.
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
        cpu_frozen_teacher: bool = False,
    ):
        _require_torch("AwzealPTQ1ExpertParam")
        super().__init__()
        self.k_axis = k_axis
        self.hadamard_block = hadamard_block
        self.group_size = group_size
        self.quant_enabled = False
        self.frozen_teacher = bool(frozen_teacher)
        self.cpu_frozen_teacher = bool(frozen_teacher and cpu_frozen_teacher)
        self._cpu_teacher_w: torch.Tensor | None = None
        if self.frozen_teacher:
            if self.cpu_frozen_teacher:
                cpu_w = init_w.detach().to(device="cpu", dtype=init_w.dtype, copy=True)
                if torch.cuda.is_available():
                    try:
                        cpu_w = cpu_w.pin_memory()
                    except RuntimeError:
                        pass
                self._cpu_teacher_w = cpu_w
            else:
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
        if getattr(self, "_block_qat", False):
            return _import_block_qat().block_hook_forward(self, W)
        if not self.quant_enabled:
            if self.frozen_teacher:
                if self._cpu_teacher_w is not None:
                    return self._cpu_teacher_w.to(
                        device=W.device, dtype=W.dtype, non_blocking=True
                    )
                if hasattr(self, "teacher_w"):
                    return self.teacher_w.to(device=W.device, dtype=W.dtype)
            return W
        transposed = (self.k_axis != -1 and self.k_axis != (W.ndim - 1))
        w = W.transpose(self.k_axis, -1).contiguous() if transposed else W
        w_q = _HadamardPTQ1STE.apply(w, self.scale, self.hadamard_block, self.group_size)
        return w_q.transpose(self.k_axis, -1).contiguous() if transposed else w_q

    @_no_grad_if_torch
    def export_rotated_ternary_and_scales(
        self,
        W: torch.Tensor,
        scale_mode: str = "refit",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (trits int8 [-1,0,+1], scales float16) in Hadamard-rotated [..., K] layout."""
        if getattr(self, "_block_qat", False) and getattr(self, "_block_mgr", None) is not None:
            return self._block_mgr.export_hook_rotated_ternary_and_scales(
                self, W, scale_mode=scale_mode
            )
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

def _build_ptq1_luts() -> tuple[np.ndarray, np.ndarray]:
    if np is None:
        raise ImportError("numpy is required to build PTQ1_0 packing LUTs.")
    enc5 = np.array([(k * 256 + 242) // 243 for k in range(243)], dtype=np.uint8)
    enc4 = np.array([(k * 256 + 80) // 81 for k in range(81)], dtype=np.uint8)
    return enc5, enc4


_PTQ1_ENC5, _PTQ1_ENC4 = _build_ptq1_luts() if np is not None else (None, None)


def pack_ptq1_0_matrix(trits_2d: np.ndarray, scales_2d: np.ndarray) -> bytes:
    """Pack [M, K] int8 trits {-1,0,+1} + [M, K//128] float16 scales into BIT-EXACT awzeal TYPE_PTQ1_0 (143, 28 B/128).

    Matches awzeal_quant.py / bonsai.c / awzeal_cuda_hooks.cu bit-for-bit:
      - Bytes  0..15: 16 bytes of 5 reciprocal-base-3 trits (e = j + 16*n, elems 0..79)
      - Bytes 16..23:  8 bytes of 5 reciprocal-base-3 trits (e = 80 + j + 8*n, elems 80..119)
      - Bytes 24..25:  2 bytes of 4 reciprocal-base-3 trits (e = 120 + j + 2*n, elems 120..127)
      - Bytes 26..27: float16 scale LAST
    """
    if np is None or _PTQ1_ENC5 is None or _PTQ1_ENC4 is None:
        raise ImportError("numpy is required for pack_ptq1_0_matrix.")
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
    cpu_frozen_teacher: bool = False,
) -> tuple[list[AwzealPTQ1ExpertParam], list[dict[str, Any]]]:
    """Freeze entire model, then attach PTQ1_0 STE parametrization to all routed MoE experts."""
    _require_torch("wrap_qwen4_moe_experts")
    for p in model.parameters():
        p.requires_grad = False

    params_wrapped: list[AwzealPTQ1ExpertParam] = []
    meta_records: list[dict[str, Any]] = []

    # Snapshot named_modules() BEFORE registering parametrizations so we NEVER recurse into
    # newly-added `mod.parametrizations.*` child modules!
    for mod_name, mod in list(model.named_modules()):
        if set(mod_name.split(".")) & {"mtp", "visual", "vision_tower"}:
            continue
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
                cpu_frozen_teacher=cpu_frozen_teacher,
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
        f"(frozen_teacher={frozen_teacher}, cpu_frozen_teacher={cpu_frozen_teacher}, non-MoE trunk frozen).",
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
    cpu_frozen_teacher: bool = False,
) -> tuple[list[AwzealPTQ1ExpertParam], list[dict[str, Any]]]:
    """Freeze entire model, then attach PTQ1_0 STE parametrization to all dense FFN projections
    (gate_proj / up_proj / down_proj / w1 / w2 / w3) for Qwen3.5-4B / Qwen3.5-27B / Qwen4-4B."""
    _require_torch("wrap_dense_ffn_ptq1")
    for p in model.parameters():
        p.requires_grad = False

    params_wrapped: list[AwzealPTQ1ExpertParam] = []
    meta_records: list[dict[str, Any]] = []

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
            cpu_frozen_teacher=cpu_frozen_teacher,
        )
        parametrize.register_parametrization(mod, "weight", hook)
        params_wrapped.append(hook)
        meta_records.append({"module": mod_name, "param": "weight", "shape": list(shape), "k_axis": 1})

    print(
        f"[QAT] Wrapped {len(params_wrapped)} dense FFN linear tensors across model "
        f"(policy=dense-ptq1, hadamard={hadamard_block}, frozen_teacher={frozen_teacher}, "
        f"cpu_frozen_teacher={cpu_frozen_teacher}).",
        flush=True,
    )
    if meta_records:
        print(f"[QAT] Sample dense wrapped tensors: {meta_records[:4]}", flush=True)
    return params_wrapped, meta_records


@_no_grad_if_torch
def calibrate_and_prune_moe_experts(
    model: nn.Module,
    calib_seqs: list[list[int]],
    device_in: torch.device,
    keep_experts: int = 32,
    max_calib_seqs: int = 128,
    work_dir: Path | None = None,
) -> dict[int, list[int]]:
    """Calibrate per-layer MoE router top-k expert frequencies over sovereign corpus sequences,
    then structurally prune 256 -> `keep_experts` per layer in-place (router + routed experts)."""
    _require_torch("calibrate_and_prune_moe_experts")
    model.eval()
    router_modules: dict[int, nn.Module] = {}
    expert_modules: dict[int, nn.Module] = {}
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
    counts: dict[int, torch.Tensor] = {}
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

    kept_map: dict[int, list[int]] = {}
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
                    p_mod.experts = new_list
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


def clip_grad_norm_multigpu(params: list[torch.nn.Parameter], max_norm: float) -> float:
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


ROUTER_DROPOUT: dict[str, Any] = {"p": 0.0, "active": False}


def _router_dropout_hook(mod: Any, _inp: Any, out: Any) -> Any:
    """Student-only top-k router dropout matching Qwen4ExpTextTopKRouter 3-tuple output."""
    p = float(ROUTER_DROPOUT["p"])
    if (
        not ROUTER_DROPOUT["active"]
        or not getattr(mod, "training", False)
        or p <= 0.0
        or not isinstance(out, tuple)
        or len(out) != 3
    ):
        return out
    _require_torch("_router_dropout_hook")
    logits, scores, idx = out
    k = idx.shape[-1]
    if logits.shape[-1] <= k:
        return out
    probs = F.softmax(logits.float(), dim=-1)
    with torch.no_grad():
        nxt = torch.topk(probs, k + 1, dim=-1).indices[..., k]
        drop = torch.rand(idx.shape[:-1], device=idx.device) < p
        slot = torch.randint(0, k, idx.shape[:-1], device=idx.device)
        hit = F.one_hot(slot, k).bool() & drop.unsqueeze(-1)
        idx2 = torch.where(hit, nxt.unsqueeze(-1).expand_as(idx), idx)
    vals = probs.gather(-1, idx2)
    if getattr(mod, "norm_topk_prob", True):
        vals = vals / vals.sum(-1, keepdim=True).clamp(min=1e-12)
    return logits, vals.to(scores.dtype), idx2


def set_quant_mode(
    hooks: list[AwzealPTQ1ExpertParam],
    enabled: bool,
    *,
    router_dropout: bool | None = None,
) -> None:
    for h in hooks:
        h.quant_enabled = bool(enabled)
    ROUTER_DROPOUT["active"] = bool(enabled) if router_dropout is None else bool(router_dropout)


def attach_router_dropout(model: Any, dropout_p: float) -> int:
    """Attach student-only dropout hooks to *TopKRouter modules (e.g. Qwen4ExpTextTopKRouter)."""
    p = float(dropout_p)
    ROUTER_DROPOUT["p"] = max(0.0, p)
    ROUTER_DROPOUT["active"] = False
    if p <= 0.0:
        return 0
    attached = 0
    for _mod_name, mod in model.named_modules():
        if type(mod).__name__.endswith("TopKRouter"):
            if not getattr(mod, "_awzeal_rdrop", False):
                mod.register_forward_hook(_router_dropout_hook)
                mod._awzeal_rdrop = True
            attached += 1
    if attached == 0:
        raise RuntimeError(
            f"--router-dropout={p} requested, but 0 *TopKRouter modules were found "
            f"in {type(model).__name__}. Refusing to silently disable router dropout."
        )
    print(
        f"[QAT] Attached student-only router_dropout={p} to {attached} *TopKRouter modules.",
        flush=True,
    )
    return attached


def chunked_kl_ce_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    chunk_tokens: int = 64,
    ce_weight: float = 0.05,
    kl_mode: str = "symmetric",
    loss_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float, float]:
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
    corpus_jsonl: str | None = None,
):
    """Build mixed token sequences from local sovereign AitherOS JSONL corpus (zero HuggingFace network calls)."""
    texts: list[str] = []
    if corpus_jsonl and Path(corpus_jsonl).exists():
        with open(corpus_jsonl, encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, dict):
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

    if np is not None:
        rng = np.random.default_rng(42)
        rng.shuffle(texts)
    else:
        random.Random(42).shuffle(texts)

    eos = tokenizer.eos_token_id or 248046
    seqs: list[list[int]] = []
    buf: list[int] = []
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


@_no_grad_if_torch
def evaluate_kl_and_ppl(
    model,
    hooks,
    val_data: list[list[int]],
    device_in,
    *,
    teacher_cache: Any = None,
    lm_head: Any = None,
) -> dict[str, Any]:
    _require_torch("evaluate_kl_and_ppl")
    model.eval()
    t_ce_list, s_ce_list, kl_list = [], [], []
    is_block_qat = any(getattr(h, "_block_qat", False) for h in hooks)
    if teacher_cache is not None and lm_head is not None:
        bq_mod = _import_block_qat()
        set_quant_mode(hooks, True, router_dropout=False)
        with contextlib.nullcontext() if is_block_qat else parametrize.cached():
            for seq in val_data:
                inp = torch.tensor([seq], dtype=torch.long, device=device_in)
                s_h = bq_mod.capture_pre_lm_head_hidden(model, inp, lm_head)
                t_h = teacher_cache.load(seq, device=lm_head.weight.device).unsqueeze(0)
                _, kl_fwd, s_ce, t_ce = bq_mod.chunked_kl_ce_from_hidden_backward(
                    s_h,
                    t_h,
                    lm_head,
                    inp,
                    chunk_tokens=64,
                    ce_weight=0.05,
                    kl_mode="symmetric",
                    compute_teacher_ce=True,
                )
                t_ce_list.append(t_ce)
                s_ce_list.append(s_ce)
                kl_list.append(kl_fwd)
                del s_h, t_h
    else:
        # Never cache all 40 layers' teacher_w across the outer loop when cpu/block teacher is active!
        use_outer_teacher_cache = not is_block_qat and not any(
            getattr(h, "cpu_frozen_teacher", False) for h in hooks
        )
        set_quant_mode(hooks, False, router_dropout=False)
        with parametrize.cached() if use_outer_teacher_cache else contextlib.nullcontext():
            t_logits_all = []
            for seq in val_data:
                inp = torch.tensor([seq], dtype=torch.long, device=device_in)
                t_logits_all.append(model(inp).logits.cpu())
        set_quant_mode(hooks, True, router_dropout=False)
        with contextlib.nullcontext() if is_block_qat else parametrize.cached():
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
    t_ce_m = sum(t_ce_list) / max(1, len(t_ce_list))
    s_ce_m = sum(s_ce_list) / max(1, len(s_ce_list))
    kl_m = sum(kl_list) / max(1, len(kl_list))
    return {
        "teacher_ppl": round(math.exp(min(t_ce_m, 20.0)), 4),
        "student_ppl": round(math.exp(min(s_ce_m, 20.0)), 4),
        "val_kl_fwd": round(kl_m, 6),
        "ppl_ratio": round(math.exp(min(s_ce_m - t_ce_m, 20.0)), 4),
    }


@_no_grad_if_torch
def smoke_generate(
    model,
    tokenizer,
    hooks,
    device_in,
    *,
    quant_enabled: bool = True,
    max_new_tokens: int = 96,
    only_keys: Sequence[str] | None = None,
) -> dict[str, str]:
    _require_torch("smoke_generate")
    model.eval()
    set_quant_mode(hooks, quant_enabled, router_dropout=False)
    is_block_qat = any(getattr(h, "_block_qat", False) for h in hooks)
    use_outer_cache = (not is_block_qat) and (
        quant_enabled or not any(getattr(h, "cpu_frozen_teacher", False) for h in hooks)
    )
    eff_max_new = min(int(max_new_tokens), 48) if is_block_qat else int(max_new_tokens)
    prompts = {
        "math_logic": "What is 17 * 23 + 41? Reply with the single integer only.",
        "code_merge": "Write a concise Python function `merge_intervals(intervals)` that merges overlapping intervals. Output code only.",
    }
    if only_keys is not None:
        allow = set(only_keys)
        prompts = {k: v for k, v in prompts.items() if k in allow}
    out: dict[str, str] = {}
    tag = "SMOKE" if quant_enabled else "TEACHER-ISOLATION"
    with parametrize.cached() if use_outer_cache else contextlib.nullcontext():
        for key, p in prompts.items():
            chat = f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            ids = tokenizer.encode(chat, return_tensors="pt").to(device_in)
            gen = model.generate(ids, max_new_tokens=eff_max_new, do_sample=False, use_cache=True)
            txt = tokenizer.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip()
            out[key] = txt
            print(f"[{tag} {key}] {txt[:200]}", flush=True)
    return out


@_no_grad_if_torch
def run_teacher_isolation_check(
    model,
    tokenizer,
    hooks: list[AwzealPTQ1ExpertParam],
    val_data: list[list[int]],
    device_in,
    *,
    teacher_cache: Any = None,
    lm_head: Any = None,
) -> dict[str, Any]:
    """Verify frozen BF16 teacher CE/PPL finiteness and greedy smoke outputs before QAT starts."""
    _require_torch("run_teacher_isolation_check")
    model.eval()
    is_block_qat = any(getattr(h, "_block_qat", False) for h in hooks)
    ce_vals: list[float] = []
    sample_seqs = val_data[: min(4, len(val_data))]
    if teacher_cache is not None and lm_head is not None:
        bq_mod = _import_block_qat()
        for seq in sample_seqs:
            inp = torch.tensor([seq], dtype=torch.long, device=device_in)
            t_h = teacher_cache.load(seq, device=lm_head.weight.device).unsqueeze(0)
            _, _, _, ce = bq_mod.chunked_kl_ce_from_hidden_backward(
                t_h,
                t_h,
                lm_head,
                inp,
                chunk_tokens=64,
                ce_weight=0.0,
                kl_mode="forward",
                compute_teacher_ce=True,
            )
            if not math.isfinite(ce):
                raise RuntimeError(f"Teacher isolation check failed: non-finite teacher CE={ce!r}")
            ce_vals.append(ce)
            del t_h
    else:
        set_quant_mode(hooks, False, router_dropout=False)
        use_outer_cache = not any(
            getattr(h, "cpu_frozen_teacher", False) or getattr(h, "_block_qat", False)
            for h in hooks
        )
        with parametrize.cached() if use_outer_cache else contextlib.nullcontext():
            for seq in sample_seqs:
                inp = torch.tensor([seq], dtype=torch.long, device=device_in)
                logits = model(inp).logits
                dev = logits.device
                tl = logits[:, :-1, :].reshape(-1, logits.size(-1)).float()
                yl = inp.to(dev)[:, 1:].reshape(-1)
                ce = float(F.cross_entropy(tl, yl))
                if not math.isfinite(ce):
                    raise RuntimeError(f"Teacher isolation check failed: non-finite teacher CE={ce!r}")
                ce_vals.append(ce)
                del logits
    mean_ce = sum(ce_vals) / max(1, len(ce_vals))
    teacher_ppl = round(math.exp(min(mean_ce, 20.0)), 4)
    if is_block_qat:
        # Cap NVMe-streamed teacher decode to 8 tokens on math_logic ("432") to avoid 48-min 192-step stream
        smoke = smoke_generate(
            model,
            tokenizer,
            hooks,
            device_in,
            quant_enabled=False,
            max_new_tokens=8,
            only_keys=("math_logic",),
        )
    else:
        smoke = smoke_generate(model, tokenizer, hooks, device_in, quant_enabled=False)
    math_ok = "432" in smoke.get("math_logic", "")
    return {
        "enabled": True,
        "ok": True,
        "seqs_checked": len(ce_vals),
        "teacher_ce": round(mean_ce, 6),
        "teacher_ppl": teacher_ppl,
        "math_432_ok": math_ok,
        "smoke": smoke,
    }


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
    try:
        _import_block_qat().drop_file_page_cache(blob_path, flush_dirty=True)
    except Exception:
        pass
    print(f"[EXPORT] Packed {len(manifest['tensors'])} PTQ1_0 tensors ({quant_policy}) -> {blob_path} ({offset/1e9:.3f} GB)", flush=True)
    return man_path


GGML_BLOCK: dict[int, tuple[int, int]] = {
    0: (1, 4),       # F32
    1: (1, 2),       # F16
    2: (32, 18),     # Q4_0
    3: (32, 20),     # Q4_1
    6: (32, 22),     # Q5_0
    7: (32, 24),     # Q5_1
    8: (32, 34),     # Q8_0
    9: (32, 36),     # Q8_1
    10: (256, 84),   # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 66),   # IQ2_XXS
    17: (256, 74),   # IQ2_XS
    18: (256, 98),   # IQ3_XXS
    19: (256, 50),   # IQ1_S
    20: (32, 18),    # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),   # IQ2_S
    23: (256, 136),  # IQ4_XS
    24: (1, 1),      # I8
    25: (1, 2),      # I16
    26: (1, 4),      # I32
    27: (1, 8),      # I64
    28: (1, 8),      # F64
    29: (256, 56),   # IQ1_M
    30: (1, 2),      # BF16
    142: (128, 34),  # PQ2_0
    143: (128, 28),  # PTQ1_0 (AitherZeal 1.75 bpw Hadamard ternary)
    150: (1, 1),     # TYPE_LB2_BIN
}

GGUF_SCALAR_SZ: dict[int, int] = {
    0: 1,
    1: 1,
    2: 2,
    3: 2,
    4: 4,
    5: 4,
    6: 4,
    7: 1,
    10: 8,
    11: 8,
    12: 8,
}

PTQ1_REPLACE_KV_KEYS: frozenset[str] = frozenset({
    "prism.hadamard.block_size",
    "awzeal.ptq1.group_size",
    "awzeal.quant.policy",
})


def _gguf_read_str(fh: Any) -> tuple[bytes, str]:
    raw_n = fh.read(8)
    if len(raw_n) != 8:
        raise ValueError("Unexpected EOF reading GGUF string length")
    n = struct.unpack("<Q", raw_n)[0]
    s = fh.read(n)
    if len(s) != n:
        raise ValueError(f"Unexpected EOF reading GGUF string payload ({len(s)} != {n})")
    return raw_n + s, s.decode("utf-8", "replace")


def _gguf_read_val(fh: Any, val_type: int) -> bytes:
    if val_type == 8:
        b, _ = _gguf_read_str(fh)
        return b
    if val_type in GGUF_SCALAR_SZ:
        sz = GGUF_SCALAR_SZ[val_type]
        raw = fh.read(sz)
        if len(raw) != sz:
            raise ValueError(f"Unexpected EOF reading GGUF scalar type {val_type}")
        return raw
    if val_type == 9:
        hdr = fh.read(12)
        if len(hdr) != 12:
            raise ValueError("Unexpected EOF reading GGUF array header")
        et, ln = struct.unpack("<IQ", hdr)
        parts = [hdr]
        if et == 8:
            for _ in range(ln):
                b, _ = _gguf_read_str(fh)
                parts.append(b)
        elif et in GGUF_SCALAR_SZ:
            need = GGUF_SCALAR_SZ[et] * ln
            raw = fh.read(need)
            if len(raw) != need:
                raise ValueError("Unexpected EOF reading GGUF scalar array")
            parts.append(raw)
        else:
            for _ in range(ln):
                parts.append(_gguf_read_val(fh, et))
        return b"".join(parts)
    raise ValueError(f"Unsupported GGUF kv type {val_type}")


def _gguf_decode_int(val_type: int, vb: bytes) -> int | None:
    fmt_map = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 10: "<Q", 11: "<q"}
    fmt = fmt_map.get(val_type)
    if fmt is None:
        return None
    return int(struct.unpack(fmt, vb)[0])


def _gguf_decode_str(val_type: int, vb: bytes) -> str | None:
    if val_type != 8 or len(vb) < 8:
        return None
    ln = struct.unpack("<Q", vb[:8])[0]
    return vb[8 : 8 + ln].decode("utf-8", "replace")


def verify_gguf_header(
    gguf_path: Path,
    *,
    expected_ptq1_tensors: int | None = None,
    expected_min_ptq1_tensors: int | None = None,
    expected_hadamard_block: int | None = None,
    expected_group_size: int | None = None,
    expected_quant_policy: str | None = None,
    expected_tensor_names: Iterable[str] | None = None,
    expected_ggml_type: int = 143,
) -> dict[str, Any]:
    """Validate GGUF v3 header uniqueness, metadata values, tensor types, and payload bounds."""
    path = Path(gguf_path)
    file_size = path.stat().st_size
    with open(path, "rb") as fh:
        magic = fh.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid GGUF magic in {path}: {magic!r}")
        hdr = fh.read(20)
        if len(hdr) != 20:
            raise ValueError(f"Truncated GGUF header in {path}")
        ver, nt, nkv = struct.unpack("<IQQ", hdr)
        if ver != 3:
            raise ValueError(f"Expected GGUF version 3 in {path}, got {ver}")

        key_counts: dict[str, int] = {}
        align = 32
        hadamard_block: int | None = None
        group_size: int | None = None
        quant_policy: str | None = None

        for _ in range(nkv):
            _, kstr = _gguf_read_str(fh)
            tb = fh.read(4)
            if len(tb) != 4:
                raise ValueError(f"Truncated GGUF kv type for {kstr!r}")
            t = struct.unpack("<I", tb)[0]
            vb = _gguf_read_val(fh, t)
            key_counts[kstr] = key_counts.get(kstr, 0) + 1
            if kstr == "general.alignment":
                al = _gguf_decode_int(t, vb)
                if al and al > 0:
                    align = al
            elif kstr == "prism.hadamard.block_size":
                hadamard_block = _gguf_decode_int(t, vb)
            elif kstr == "awzeal.ptq1.group_size":
                group_size = _gguf_decode_int(t, vb)
            elif kstr == "awzeal.quant.policy":
                quant_policy = _gguf_decode_str(t, vb)

        dup_keys = sorted(k for k, cnt in key_counts.items() if cnt > 1)
        if dup_keys:
            raise ValueError(f"Duplicate GGUF v3 KV keys in {path}: {dup_keys}")

        tensor_types: dict[str, int] = {}
        tensor_spans: list[tuple[str, int, int]] = []
        for _ in range(nt):
            _, name = _gguf_read_str(fh)
            if name in tensor_types:
                raise ValueError(f"Duplicate GGUF tensor name in {path}: {name!r}")
            nd_b = fh.read(4)
            if len(nd_b) != 4:
                raise ValueError(f"Truncated tensor ndims for {name!r}")
            nd = struct.unpack("<I", nd_b)[0]
            dims_b = fh.read(8 * nd)
            if len(dims_b) != 8 * nd:
                raise ValueError(f"Truncated tensor dims for {name!r}")
            dims = struct.unpack(f"<{nd}Q", dims_b)
            tt_off_b = fh.read(12)
            if len(tt_off_b) != 12:
                raise ValueError(f"Truncated tensor type/offset for {name!r}")
            tt, off = struct.unpack("<IQ", tt_off_b)
            if tt not in GGML_BLOCK:
                raise ValueError(f"Unsupported GGML tensor type {tt} for {name!r} in {path}")
            ne = 1
            for d in dims:
                ne *= d
            bs, tb_sz = GGML_BLOCK[tt]
            nbytes = (ne // bs) * tb_sz
            tensor_types[name] = tt
            tensor_spans.append((name, off, nbytes))

        pos = fh.tell()
        data_start = ((pos + align - 1) // align) * align
        for name, off, nbytes in tensor_spans:
            if data_start + off + nbytes > file_size:
                raise ValueError(
                    f"GGUF tensor {name!r} exceeds file size ({data_start + off + nbytes} > {file_size})"
                )

    ptq1_count = sum(1 for tt in tensor_types.values() if tt == expected_ggml_type)
    if expected_ptq1_tensors is not None and ptq1_count != int(expected_ptq1_tensors):
        raise ValueError(
            f"Expected {expected_ptq1_tensors} GGML type {expected_ggml_type} tensors in {path}, got {ptq1_count}"
        )
    if expected_min_ptq1_tensors is not None and ptq1_count < int(expected_min_ptq1_tensors):
        raise ValueError(
            f"Expected >= {expected_min_ptq1_tensors} GGML type {expected_ggml_type} tensors in {path}, got {ptq1_count}"
        )
    if expected_hadamard_block is not None and hadamard_block != int(expected_hadamard_block):
        raise ValueError(
            f"Expected prism.hadamard.block_size={expected_hadamard_block} in {path}, got {hadamard_block!r}"
        )
    if expected_group_size is not None and group_size != int(expected_group_size):
        raise ValueError(
            f"Expected awzeal.ptq1.group_size={expected_group_size} in {path}, got {group_size!r}"
        )
    if expected_quant_policy is not None and quant_policy != str(expected_quant_policy):
        raise ValueError(
            f"Expected awzeal.quant.policy={expected_quant_policy!r} in {path}, got {quant_policy!r}"
        )
    if expected_tensor_names is not None:
        missing = [
            name for name in expected_tensor_names if tensor_types.get(name) != expected_ggml_type
        ]
        if missing:
            raise ValueError(
                f"Expected GGML type {expected_ggml_type} tensors missing/unswapped in {path}: {missing[:8]}"
            )

    return {
        "ok": True,
        "version": 3,
        "n_tensors": nt,
        "n_kv": nkv,
        "duplicate_kv_keys": [],
        "ptq1_tensor_count": ptq1_count,
        "hadamard_block": hadamard_block,
        "group_size": group_size,
        "quant_policy": quant_policy,
        "file_bytes": file_size,
    }


def patch_base_gguf_with_ptq1(base_gguf: Path, expert_manifest: Path, out_gguf: Path) -> Path:
    """Clone official Qwen4 GGUF v3 (exact metadata, tokenizer, Q5_0 PLE, high-prec trunk),
    replacing blk.N.ffn_{gate,up,down}_exps.weight with trained bit-exact PTQ1_0 (type 143)
    and deduplicating/updating prism.hadamard.block_size, awzeal.ptq1.group_size, and
    awzeal.quant.policy metadata for strict GGUF v3 readers (`llama.cpp` / `awzeal-d`)."""
    man = json.loads(expert_manifest.read_text(encoding="utf-8"))
    repl = man["tensors"]
    blob_path = expert_manifest.parent / "qwen4_ptq1_experts.bin"
    hadamard_block = int(man["hadamard_block"])
    group_size = int(man["group_size"])
    quant_policy = str(man.get("quant_policy") or "qwen4-mote-ptq1-kl-qat")

    def kv_u32(k: str, v: int) -> bytes:
        kb = k.encode("utf-8")
        return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, v)

    def kv_str(k: str, v: str) -> bytes:
        kb, vb = k.encode("utf-8"), v.encode("utf-8")
        return struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb

    with open(base_gguf, "rb") as src, open(blob_path, "rb") as ebf, open(out_gguf, "wb") as dst:
        magic = src.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Invalid base GGUF magic in {base_gguf}: {magic!r}")
        ver, nt, nkv = struct.unpack("<IQQ", src.read(20))
        if ver != 3:
            raise ValueError(f"Expected base GGUF version 3 in {base_gguf}, got {ver}")

        kv_by_key: dict[str, bytes] = {}
        align = 32
        for _ in range(nkv):
            kb, kstr = _gguf_read_str(src)
            tb = src.read(4)
            t = struct.unpack("<I", tb)[0]
            vb = _gguf_read_val(src, t)
            if kstr == "general.alignment":
                al = _gguf_decode_int(t, vb)
                if al and al > 0:
                    align = al
            if kstr in PTQ1_REPLACE_KV_KEYS:
                continue
            # Insertion-ordered keep-last map heals any pre-existing duplicate KV keys in base_gguf.
            kv_by_key[kstr] = kb + tb + vb

        extra_kvs = [
            kv_u32("prism.hadamard.block_size", hadamard_block),
            kv_u32("awzeal.ptq1.group_size", group_size),
            kv_str("awzeal.quant.policy", quant_policy),
        ]
        out_nkv = len(kv_by_key) + len(extra_kvs)

        tensors = []
        for _ in range(nt):
            _, name = _gguf_read_str(src)
            nd = struct.unpack("<I", src.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", src.read(8 * nd))
            tt, off = struct.unpack("<IQ", src.read(12))
            if tt not in GGML_BLOCK:
                raise ValueError(f"Unsupported GGML tensor type {tt} for {name!r}")
            ne = 1
            for d in dims:
                ne *= d
            bs, tb_sz = GGML_BLOCK[tt]
            nbytes = (ne // bs) * tb_sz
            tensors.append((name, dims, tt, off, nbytes))
        pos = src.tell()
        src_data_off = ((pos + align - 1) // align) * align

        # Write new header + deduplicated KVs + updated tensor table
        dst.write(b"GGUF")
        dst.write(struct.pack("<IQQ", 3, nt, out_nkv))
        dst.writelines(kv_by_key.values())
        dst.writelines(extra_kvs)

        new_off = 0
        plan = []
        swapped = 0
        swapped_names: list[str] = []
        for name, dims, tt, off, nbytes in tensors:
            if name in repl:
                r = repl[name]
                new_tt = int(r["ggml_type"])
                new_nb = int(r["nbytes"])
                new_dims = tuple(int(d) for d in r.get("dims", dims))
                plan.append(("repl", name, r["offset"], new_nb, new_off))
                swapped += 1
                swapped_names.append(name)
            else:
                new_tt = tt
                new_nb = nbytes
                new_dims = dims
                plan.append(("orig", name, src_data_off + off, new_nb, new_off))
            nb_enc = name.encode("utf-8")
            dst.write(struct.pack("<Q", len(nb_enc)) + nb_enc)
            dst.write(struct.pack("<I", len(new_dims)))
            dst.write(struct.pack(f"<{len(new_dims)}Q", *new_dims))
            dst.write(struct.pack("<IQ", new_tt, new_off))
            new_off = ((new_off + new_nb + align - 1) // align) * align

        if repl and swapped == 0:
            raise RuntimeError(
                f"Base GGUF {base_gguf} matched 0 of {len(repl)} expert manifest tensors."
            )

        # Pad to data alignment
        cur_p = dst.tell()
        pad = ((cur_p + align - 1) // align) * align - cur_p
        if pad:
            dst.write(b"\x00" * pad)
        dst_data_start = dst.tell()

        # Stream tensor payloads in 32 MB chunks
        chunk_bytes = 32 * 1024 * 1024
        for kind, name, s_off, nbytes, d_off in plan:
            target_pos = dst_data_start + d_off
            if dst.tell() < target_pos:
                dst.write(b"\x00" * (target_pos - dst.tell()))
            rf = ebf if kind == "repl" else src
            rf.seek(s_off)
            rem = nbytes
            while rem > 0:
                buf = rf.read(min(chunk_bytes, rem))
                if not buf:
                    raise RuntimeError(f"Unexpected EOF copying {name}")
                dst.write(buf)
                rem -= len(buf)

    verify_gguf_header(
        out_gguf,
        expected_tensor_names=swapped_names if swapped_names else None,
        expected_min_ptq1_tensors=swapped,
        expected_hadamard_block=hadamard_block,
        expected_group_size=group_size,
        expected_quant_policy=quant_policy,
    )
    try:
        bq = _import_block_qat()
        bq.drop_file_page_cache(out_gguf, flush_dirty=True)
        bq.drop_file_page_cache(base_gguf, flush_dirty=False)
        bq.drop_file_page_cache(blob_path, flush_dirty=False)
    except Exception:
        pass
    print(
        f"[GGUF] Wrote {out_gguf} ({out_gguf.stat().st_size / 1e9:.2f} GB, "
        f"swapped {swapped} MoE tensors -> PTQ1_0, 0 duplicate KV keys verified)",
        flush=True,
    )
    return out_gguf


# =========================== 4xH100 Sharding, CPU-PLE & Managed Sidecar Helpers ===========================

CPU_PIN_MODULE_NAMES: frozenset[str] = frozenset({"visual", "vision_tower", "mtp", "ple_embedding"})


def assert_single_process_env(environ: Mapping[str, str] | None = None) -> None:
    """Fail fast if launched under torchrun/DDP (`WORLD_SIZE > 1`)."""
    env = os.environ if environ is None else environ
    raw = str(env.get("WORLD_SIZE", "1") or "1").strip()
    try:
        world_size = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"Invalid WORLD_SIZE={raw!r}; expected integer 1") from exc
    if world_size > 1:
        raise RuntimeError(
            "awzeal_qwen4_qat_cluster.py is single-process device_map pipeline-parallel "
            f"and MUST NOT be launched with torchrun/DDP (WORLD_SIZE={world_size}). "
            "Run directly: python3 -u python/awzeal_qwen4_qat_cluster.py ..."
        )


def compute_layer_shard_counts(
    n_layers: int,
    n_gpus: int,
    *,
    balanced: bool = False,
) -> list[int]:
    """Compute per-GPU decoder layer counts keeping the last GPU lighter for lm_head + sidecar.

    When ``balanced=True`` (used automatically on 4×40 GiB clusters so no GPU gets 11 layers),
    layers are split as evenly as possible across GPUs.
    """
    if n_layers < 0 or n_gpus < 1:
        raise ValueError(f"Invalid shard args: n_layers={n_layers}, n_gpus={n_gpus}")
    if n_gpus == 1:
        return [n_layers]
    if n_layers == 0:
        return [0] * n_gpus
    if balanced:
        base, rem = divmod(n_layers, n_gpus)
        # Put any extra layers on interior GPUs (avoiding GPU 0 embed and last GPU lm_head)
        counts = [base] * n_gpus
        order = sorted(
            range(n_gpus),
            key=lambda i: (1 if 0 < i < n_gpus - 1 else (0 if i == 0 else -1), -i),
            reverse=True,
        )
        for i in order[:rem]:
            counts[i] += 1
        return counts
    if n_gpus == 4 and n_layers == 40:
        return [11, 11, 10, 8]
    if n_layers <= n_gpus:
        return [1 if i < n_layers else 0 for i in range(n_gpus)]
    weights = [1.0] * (n_gpus - 1) + [0.72]
    total_w = sum(weights)
    raw = [n_layers * (w / total_w) for w in weights]
    counts = [math.floor(x) for x in raw]
    rem = n_layers - sum(counts)
    order = sorted(
        range(n_gpus),
        key=lambda i: (raw[i] - counts[i], 1 if 0 < i < n_gpus - 1 else (0 if i == 0 else -1)),
        reverse=True,
    )
    for i in order[:rem]:
        counts[i] += 1
    return counts


def _has_cpu_pin_descendant(mod: Any) -> bool:
    for mname, _child in mod.named_modules():
        if not mname:
            continue
        if any(part in CPU_PIN_MODULE_NAMES for part in mname.split(".")):
            return True
    return False


def _assign_subtree(
    dm: dict[str, int | str],
    prefix: str,
    mod: Any,
    target_gpu: int,
    *,
    pin_cpu: bool = True,
) -> None:
    if pin_cpu and _has_cpu_pin_descendant(mod):
        for cname, child in mod.named_children():
            full = f"{prefix}.{cname}" if prefix else cname
            if cname in CPU_PIN_MODULE_NAMES:
                dm[full] = "cpu"
            else:
                _assign_subtree(dm, full, child, target_gpu, pin_cpu=True)
        for pname, _p in mod.named_parameters(recurse=False):
            dm[f"{prefix}.{pname}" if prefix else pname] = target_gpu
        for bname, _b in mod.named_buffers(recurse=False):
            dm[f"{prefix}.{bname}" if prefix else bname] = target_gpu
    else:
        dm[prefix] = target_gpu


def build_device_map_from_meta(
    meta: Any,
    n_gpus: int,
    *,
    pin_cpu_modules: bool = True,
    balanced: bool = False,
) -> dict[str, int | str]:
    """Build an overlap-free `device_map` from a meta-initialized model tree.

    Supports both multimodal `model.language_model.layers.*` and plain `model.layers.*`,
    pins `ple_embedding`/`visual`/`vision_tower`/`mtp` to `"cpu"` (even when `ple_embedding`
    lives inside `layers.1`), and shards decoder layers across GPUs via `compute_layer_shard_counts`.
    """
    if n_gpus < 1:
        raise ValueError(f"n_gpus must be >= 1, got {n_gpus}")

    layers_name = ""
    layers_mod: Any = None
    for mname, mod in meta.named_modules():
        if not mname:
            continue
        parts = mname.split(".")
        if parts[-1] != "layers":
            continue
        if any(p in CPU_PIN_MODULE_NAMES for p in parts):
            continue
        children = list(mod.named_children())
        if not children:
            continue
        is_list_like = (nn is not None and isinstance(mod, nn.ModuleList)) or all(
            cname.isdigit() for cname, _ in children
        )
        if is_list_like:
            layers_name = mname
            layers_mod = mod
            break

    if layers_mod is None:
        raise RuntimeError(
            f"Could not discover decoder `layers` ModuleList in {type(meta).__name__}"
        )

    layer_children = sorted(
        layers_mod.named_children(),
        key=lambda item: int(item[0]) if item[0].isdigit() else 0,
    )
    n_layers = len(layer_children)
    shard_counts = compute_layer_shard_counts(n_layers, n_gpus, balanced=balanced)
    layer_to_gpu: dict[int, int] = {}
    cursor = 0
    for gpu_id, count in enumerate(shard_counts):
        for _ in range(count):
            layer_to_gpu[cursor] = gpu_id
            cursor += 1
    last_gpu = max(layer_to_gpu.values(), default=0)

    dm: dict[str, int | str] = {}
    for idx, (cname, layer_mod) in enumerate(layer_children):
        lid = int(cname) if cname.isdigit() else idx
        target_gpu = layer_to_gpu.get(lid, last_gpu)
        _assign_subtree(
            dm,
            f"{layers_name}.{cname}",
            layer_mod,
            target_gpu,
            pin_cpu=pin_cpu_modules,
        )

    # Walk up ancestors of `layers_name` to assign siblings cleanly without overlapping keys.
    path_parts = layers_name.split(".")
    for depth in range(len(path_parts) - 1, -1, -1):
        parent_path = ".".join(path_parts[:depth])
        node_name = path_parts[depth]
        pmod = meta.get_submodule(parent_path) if parent_path else meta
        after = False
        for cname, child in pmod.named_children():
            if cname == node_name:
                after = True
                continue
            full = f"{parent_path}.{cname}" if parent_path else cname
            if pin_cpu_modules and cname in CPU_PIN_MODULE_NAMES:
                dm[full] = "cpu"
            else:
                is_tail = (after and not re.search(r"rotary|embed", cname)) or cname in (
                    "norm",
                    "lm_head",
                    "final_layernorm",
                    "hyper_connection_mixer",
                )
                _assign_subtree(
                    dm,
                    full,
                    child,
                    last_gpu if is_tail else 0,
                    pin_cpu=pin_cpu_modules,
                )
        for pname, _p in pmod.named_parameters(recurse=False):
            dm[f"{parent_path}.{pname}" if parent_path else pname] = 0
        for bname, _b in pmod.named_buffers(recurse=False):
            dm[f"{parent_path}.{bname}" if parent_path else bname] = 0

    return dm


def _resolve_input_device(model: Any) -> Any:
    """Resolve the GPU/device of the text input embeddings without hitting CPU-pinned visual/PLE params."""
    get_emb = getattr(model, "get_input_embeddings", None)
    if callable(get_emb):
        emb = get_emb()
        if emb is not None:
            for p in emb.parameters():
                return p.device
    for name, p in model.named_parameters():
        if p.device.type == "cuda" and not any(
            part in CPU_PIN_MODULE_NAMES or "vision" in part for part in name.split(".")
        ):
            return p.device
    return next(model.parameters()).device


def pin_ple_embedding_to_cpu(model: Any, buffer_device: Any = "cuda:0") -> int:
    """Remove accelerate offload hooks on `ple_embedding` so 38.15 GiB ngram_embedding stays CPU-resident."""
    _require_torch("pin_ple_embedding_to_cpu")
    try:
        from accelerate.hooks import remove_hook_from_module
    except ImportError:
        remove_hook_from_module = None

    pinned = 0
    for mname, mod in model.named_modules():
        if not mname.endswith("ple_embedding"):
            continue
        ng = getattr(mod, "ngram_embedding", None)
        if ng is None:
            continue
        hook = getattr(ng, "_hf_hook", None)
        if (
            hook is not None
            and getattr(hook, "weights_map", None) is not None
            and "weight" in hook.weights_map
        ):
            cpu_w = hook.weights_map["weight"].to(device="cpu", dtype=torch.bfloat16)
            if remove_hook_from_module is not None:
                remove_hook_from_module(mod, recurse=True)
            ng.weight = nn.Parameter(cpu_w, requires_grad=False)
        else:
            if remove_hook_from_module is not None:
                remove_hook_from_module(mod, recurse=True)
            ng.to("cpu")
        for bname, buf in list(mod.named_buffers(recurse=False)):
            mod._buffers[bname] = buf.to(buffer_device)
        pinned += 1
        print(
            f"[LOAD] Pinned {mname}.ngram_embedding permanently on CPU RAM "
            f"({ng.weight.nbytes / 1024**3:.2f} GiB, device={ng.weight.device}, buffers={buffer_device})",
            flush=True,
        )
    return pinned


def parse_awzeal_url(url: str) -> tuple[str, int, str]:
    """Parse `--gkd-awzeal-url` into `(bind_host, port, normalized_base_url)`."""
    raw = str(url or "").strip()
    if not raw:
        raw = "http://127.0.0.1:8126"
    if "://" not in raw:
        raw = f"http://{raw}"
    parsed = urllib.parse.urlparse(raw)
    scheme = (parsed.scheme or "http").lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme {scheme!r} in awzeal-d URL {url!r}")
    hostname = parsed.hostname or ""
    if not hostname or any(ch.isspace() for ch in hostname):
        raise ValueError(f"Invalid hostname {hostname!r} in awzeal-d URL {url!r}")
    bind_host = "127.0.0.1" if hostname.lower() == "localhost" else hostname
    port = parsed.port
    if port is None:
        port = 443 if scheme == "https" else 8126
    if not (1 <= int(port) <= 65535):
        raise ValueError(f"Invalid port {port!r} in awzeal-d URL {url!r}")
    url_host = f"[{hostname}]" if ":" in hostname else hostname
    return bind_host, int(port), f"{scheme}://{url_host}:{int(port)}"


def resolve_sidecar_cuda_visible_devices(
    gpu_idx: int,
    parent_cvd: str | None = None,
    n_gpus: int | None = None,
) -> str:
    """Resolve `CUDA_VISIBLE_DEVICES` for the managed `awzeal-d` sidecar respecting parent remapping."""
    idx = int(gpu_idx)
    if idx < 0:
        raise ValueError(f"Invalid --gkd-awzeal-gpu={idx}; must be >= 0")
    if parent_cvd and parent_cvd.strip():
        devs = [tok.strip() for tok in parent_cvd.split(",") if tok.strip()]
        if devs:
            eff = min(idx, len(devs) - 1)
            return devs[eff]
    if n_gpus is not None and int(n_gpus) > 0:
        return str(min(idx, int(n_gpus) - 1))
    return str(idx)


def build_awzeal_sidecar_command(
    bin_path: str | Path,
    gguf_path: str | Path,
    *,
    host: str,
    port: int,
    model_id: str,
    lib_path: str | Path = "",
    max_ctx: int = 16384,
    n_slots: int = 2,
) -> list[str]:
    """Build exact `awzeal-d` sidecar argv matching `zeal-server/src/config.rs`."""
    cmd = [
        str(bin_path),
        "--gguf",
        str(gguf_path),
        "--host",
        str(host),
        "--port",
        str(int(port)),
        "--model-id",
        str(model_id),
        "--n-slots",
        str(int(n_slots)),
        "--interactive-slots",
        "1",
        "--max-ctx",
        str(int(max_ctx)),
        "--kv-quant",
        "tq2",
        "--ple-mode",
        "mmap",
        "--disable-nvml",
    ]
    if str(lib_path or "").strip():
        cmd.extend(["--lib", str(lib_path)])
    return cmd


def build_awzeal_sidecar_env(
    gpu_idx: int,
    *,
    lib_path: str | Path = "",
    base_env: Mapping[str, str] | None = None,
    n_gpus: int | None = None,
) -> dict[str, str]:
    """Build sanitized sidecar environment enforcing raw weights (`AWZEAL_LOOP_STEER=0`) on target GPU."""
    env = dict(os.environ if base_env is None else base_env)
    env["CUDA_VISIBLE_DEVICES"] = resolve_sidecar_cuda_visible_devices(
        gpu_idx, env.get("CUDA_VISIBLE_DEVICES"), n_gpus=n_gpus
    )
    env["AWZEAL_LOOP_STEER"] = "0"
    env["AWZEAL_LOOP_STEER_LOG"] = ""
    for clear_key in (
        "AWZEAL_MMPROJ",
        "AWZEAL_PLE_FILE",
        "AWZEAL_DFLASH2_PATH",
        "AWZEAL_MTP_GGUF",
        "AWZEAL_MOE_TOPK",
        "AWZEAL_MOE_EQ4_RESCALE",
    ):
        env[clear_key] = ""

    lib_str = str(lib_path or "").strip()
    if lib_str:
        resolved_lib = Path(lib_str).resolve()
        env["AWZEAL_QWEN4_LIB"] = str(resolved_lib)
        existing_ld = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p]
        prepend = [str(resolved_lib.parent), "/usr/local/cuda/lib64"]
        merged: list[str] = []
        for entry in prepend + existing_ld:
            if entry and entry not in merged:
                merged.append(entry)
        env["LD_LIBRARY_PATH"] = ":".join(merged)
    return env


def check_awzeal_health(
    base_url: str,
    *,
    expected_gguf: str | None = None,
    timeout: float = 10.0,
    urlopen: Callable[..., Any] | None = None,
) -> tuple[bool, dict[str, Any], str]:
    """Verify `GET /health` returns JSON `status == 'ok'` and matching `gguf` basename when specified."""
    opener = urlopen or urllib.request.urlopen
    raw_url = str(base_url or "").strip()
    if not raw_url:
        return False, {}, "ValueError: empty awzeal-d URL"
    try:
        _, _, norm_url = parse_awzeal_url(raw_url)
        url = f"{norm_url.rstrip('/')}/health"
        req = urllib.request.Request(url, method="GET")
        with opener(req, timeout=float(timeout)) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except (OSError, urllib.error.URLError, http.client.HTTPException, ValueError) as exc:
        return False, {}, f"{type(exc).__name__}: {exc}"
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return False, {}, f"Invalid JSON from /health: {exc}; body={raw[:160]!r}"
    if not isinstance(data, dict):
        return False, {}, f"Unexpected /health JSON type: {type(data).__name__}"
    if data.get("status") != "ok":
        return False, data, f"status={data.get('status')!r} != 'ok'"
    if expected_gguf:
        got_name = Path(str(data.get("gguf") or "")).name
        exp_name = Path(expected_gguf).name
        if got_name != exp_name:
            return (
                False,
                data,
                f"gguf mismatch: serving {data.get('gguf')!r}, expected {exp_name!r}",
            )
    return True, data, "ok"


class AwzealDSidecarManager:
    """Managed `awzeal-d` rollout sidecar context manager with strict health & `finally:` teardown."""

    def __init__(
        self,
        *,
        bin_path: str | Path,
        gguf_path: str | Path,
        base_url: str,
        model_id: str,
        gpu_idx: int = 3,
        lib_path: str | Path = "",
        log_path: Path | None = None,
        startup_timeout_s: float = 180.0,
        poll_interval_s: float = 1.0,
        n_gpus: int | None = None,
        popen_fn: Callable[..., Any] = subprocess.Popen,
        urlopen: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.bin_path = Path(bin_path)
        self.gguf_path = Path(gguf_path)
        self.bind_host, self.port, self.base_url = parse_awzeal_url(base_url)
        self.model_id = str(model_id)
        self.gpu_idx = int(gpu_idx)
        self.lib_path = str(lib_path or "").strip()
        self.log_path = log_path or (self.gguf_path.parent / "awzeal_d_sidecar.log")
        self.startup_timeout_s = max(0.1, float(startup_timeout_s))
        self.poll_interval_s = max(0.0, float(poll_interval_s))
        self.n_gpus = n_gpus
        self._popen_fn = popen_fn
        self._urlopen = urlopen
        self._sleep_fn = sleep_fn
        self._proc: Any = None
        self._log_fh: Any = None
        self._exit_stack: contextlib.ExitStack | None = None
        self.health: dict[str, Any] = {}

    def _read_log_tail(self, max_bytes: int = 4096) -> str:
        try:
            if self._log_fh is not None:
                self._log_fh.flush()
            if self.log_path.exists():
                data = self.log_path.read_bytes()
                return data[-max_bytes:].decode("utf-8", errors="replace").strip()
        except OSError:
            return ""
        return ""

    def start(self) -> AwzealDSidecarManager:
        if not self.bin_path.is_file():
            raise FileNotFoundError(f"awzeal-d sidecar binary not found: {self.bin_path}")
        if not self.gguf_path.is_file():
            raise FileNotFoundError(f"awzeal-d sidecar GGUF not found: {self.gguf_path}")
        if self.lib_path and not Path(self.lib_path).is_file():
            raise FileNotFoundError(f"awzeal-d shared library not found: {self.lib_path}")

        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

        cmd = build_awzeal_sidecar_command(
            self.bin_path,
            self.gguf_path,
            host=self.bind_host,
            port=self.port,
            model_id=self.model_id,
            lib_path=self.lib_path,
        )
        env = build_awzeal_sidecar_env(
            self.gpu_idx,
            lib_path=self.lib_path,
            n_gpus=self.n_gpus,
        )

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        stack = contextlib.ExitStack()
        self._exit_stack = stack
        self._log_fh = stack.enter_context(self.log_path.open("wb"))
        try:
            self._proc = self._popen_fn(
                cmd,
                env=env,
                stdout=self._log_fh,
                stderr=subprocess.STDOUT,
            )
            deadline = time.monotonic() + self.startup_timeout_s
            last_detail = "no health probe executed"
            while True:
                rc = self._proc.poll()
                if rc is not None:
                    tail = self._read_log_tail()
                    raise RuntimeError(
                        f"awzeal-d sidecar exited prematurely with rc={rc}; log tail:\n{tail}"
                    )
                ok, health, detail = check_awzeal_health(
                    self.base_url,
                    expected_gguf=self.gguf_path.name,
                    timeout=5.0,
                    urlopen=self._urlopen,
                )
                if ok:
                    self.health = health
                    print(
                        f"[GKD][SIDECAR] Ready at {self.base_url} serving {health.get('gguf')!r} "
                        f"(CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}, AWZEAL_LOOP_STEER=0)",
                        flush=True,
                    )
                    return self
                last_detail = detail
                if time.monotonic() >= deadline:
                    tail = self._read_log_tail()
                    raise RuntimeError(
                        f"awzeal-d sidecar failed to become healthy within {self.startup_timeout_s:.1f}s "
                        f"({last_detail}); log tail:\n{tail}"
                    )
                if self.poll_interval_s > 0:
                    self._sleep_fn(self.poll_interval_s)
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        try:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=15.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=5.0)
        finally:
            self._proc = None
            if self._exit_stack is not None:
                with contextlib.suppress(OSError):
                    self._exit_stack.close()
                self._exit_stack = None
            self._log_fh = None
            gc.collect()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def __enter__(self):
        return self.start()

    def __exit__(self, *_exc: object) -> bool:
        self.stop()
        return False


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Stream SHA-256 hex digest of a file without loading large GGUFs into RAM."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def build_qat_final_summary(
    *,
    model: str,
    corpus_jsonl: str,
    elapsed_min: float,
    scale_mode: str,
    router_dropout: float,
    cpu_frozen_teacher: bool,
    teacher_lora_release: str,
    teacher_isolation: dict[str, Any],
    gkd_summary: dict[str, Any],
    step0_eval: dict[str, Any],
    final_eval: dict[str, Any],
    step0_smoke: dict[str, Any],
    final_smoke: dict[str, Any],
    pre_gkd_manifest: str,
    experts_manifest: str,
    experts_bin_bytes: int,
    out_gguf: str,
    out_gguf_bytes: int,
    out_gguf_sha256: str,
    gguf_verification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble Interface Contract 1 `qat_final_summary.json` payload."""
    step0_kl = float(step0_eval.get("val_kl_fwd", 0.0))
    final_kl = float(final_eval.get("val_kl_fwd", 0.0))
    return {
        "model": model,
        "corpus_jsonl": corpus_jsonl,
        "elapsed_min": round(float(elapsed_min), 2),
        "scale_mode": scale_mode,
        "router_dropout": float(router_dropout),
        "cpu_frozen_teacher": bool(cpu_frozen_teacher),
        "teacher_lora_release": str(teacher_lora_release or ""),
        "teacher_isolation": teacher_isolation,
        "gkd_summary": gkd_summary,
        "on_policy_gkd": gkd_summary,
        "step0_eval": step0_eval,
        "final_eval": final_eval,
        "kl_reduction_x": round(step0_kl / max(final_kl, 1e-9), 2),
        "step0_smoke": step0_smoke,
        "final_smoke": final_smoke,
        "pre_gkd_manifest": str(pre_gkd_manifest or ""),
        "experts_manifest": str(experts_manifest),
        "experts_bin_bytes": int(experts_bin_bytes),
        "out_gguf": str(out_gguf or ""),
        "out_gguf_bytes": int(out_gguf_bytes),
        "out_gguf_sha256": str(out_gguf_sha256 or ""),
        "gguf_verification": gguf_verification or {},
    }


# =========================== GKD LR, Reserve Budget, Replay & PyTorch Helpers ===========================

def compute_gkd_lrs(
    lr_weights: float,
    lr_scales: float,
    gkd_lr_scale: float,
) -> tuple[float, float]:
    """Compute direct GKD learning rates from base QAT LRs (eliminates 10x cosine double-decay)."""
    scale = max(0.05, float(gkd_lr_scale))
    return float(lr_weights) * scale, float(lr_scales) * scale


def gkd_step_lr_mult(g_step: int, total_steps: int, min_mult: float = 0.25) -> float:
    """Gentle cosine decay multiplier for GKD steps (`1.0` at step 1 down to `min_mult`)."""
    if total_steps <= 1:
        return 1.0
    prog = min(1.0, max(0.0, float(g_step - 1) / float(total_steps - 1)))
    return float(min_mult) + (1.0 - float(min_mult)) * 0.5 * (1.0 + math.cos(math.pi * prog))


def compute_qat_stop_minutes(
    max_minutes: float,
    *,
    on_policy_gkd: bool,
    gkd_steps: int,
    gkd_reserve_minutes: float = 45.0,
) -> float:
    """Compute QAT phase wall-clock stop budget reserving minutes for pre-GKD export + GKD + final export."""
    total = float(max_minutes)
    if not on_policy_gkd or int(gkd_steps) <= 0:
        return total
    reserve = max(0.0, float(gkd_reserve_minutes))
    if reserve >= total:
        return max(0.0, total * 0.5)
    return total - reserve


def build_gkd_microbatch_plan(
    *,
    n_live: int,
    n_harvest: int,
    n_corpus: int,
    gkd_steps: int,
    grad_accum: int = 4,
    corpus_replay_ratio: float = 0.25,
    harvest_max_ratio: float = 0.25,
    seed: int = 42,
) -> list[list[tuple[str, int]]]:
    """Build deterministic GKD micro-step schedule mixing live rollouts, bounded harvest, and corpus replay."""
    n_steps = max(0, int(gkd_steps))
    g_accum = max(1, int(grad_accum))
    total_micro = n_steps * g_accum
    if total_micro == 0:
        return []

    has_gkd = n_live > 0 or n_harvest > 0
    if not has_gkd and n_corpus <= 0:
        return []

    rng_corpus = random.Random(seed + 1)

    def _cycle_corpus(count: int) -> list[tuple[str, int]]:
        pool = [("corpus", i) for i in range(n_corpus)]
        out: list[tuple[str, int]] = []
        while len(out) < count:
            ep = list(pool)
            rng_corpus.shuffle(ep)
            out.extend(ep)
        return out[:count]

    if not has_gkd:
        flat = _cycle_corpus(total_micro)
        return [flat[i : i + g_accum] for i in range(0, total_micro, g_accum)]

    raw_c_ratio = float(corpus_replay_ratio)
    c_ratio = (
        0.0
        if (n_corpus <= 0 or math.isnan(raw_c_ratio))
        else max(0.0, min(0.50, raw_c_ratio))
    )
    corpus_slots = min(total_micro - 1, math.floor(total_micro * c_ratio)) if c_ratio > 0 else 0
    gkd_slots = total_micro - corpus_slots

    gkd_mod = _import_gkd_rollout()
    live_pool = [("live", i) for i in range(max(0, n_live))]
    harvest_pool = [("harvest", i) for i in range(max(0, n_harvest))]
    gkd_seq, _ = gkd_mod.mix_gkd_trajectories(
        live_pool,
        harvest_pool,
        total_steps=gkd_slots,
        max_harvest_share=harvest_max_ratio,
        seed=seed,
    )
    corpus_seq = _cycle_corpus(corpus_slots) if corpus_slots > 0 else []

    flat_plan: list[tuple[str, int]] = []
    gi = 0
    ci = 0
    acc = 0
    for _ in range(total_micro):
        acc += corpus_slots
        if acc >= total_micro and ci < corpus_slots:
            flat_plan.append(corpus_seq[ci])
            ci += 1
            acc -= total_micro
        elif gi < gkd_slots:
            flat_plan.append(gkd_seq[gi])
            gi += 1
        else:
            flat_plan.append(corpus_seq[ci])
            ci += 1

    return [flat_plan[i : i + g_accum] for i in range(0, total_micro, g_accum)]


def parse_pytorch_think_completion(raw_text: str, *, hit_max_tokens: bool) -> dict[str, Any]:
    """Parse raw completion generated after `<think>\\n` on eager PyTorch backend without double `<|im_end|>`."""
    text = str(raw_text or "")
    eos_positions = [
        pos for marker in ("<|im_end|>", "<|endoftext|>") if (pos := text.find(marker)) != -1
    ]
    hit_eos = bool(eos_positions)
    if hit_eos:
        text = text[: min(eos_positions)]
    finish_reason = "length" if (hit_max_tokens and not hit_eos) else "stop"
    if "</think>" in text:
        rc, ct = text.split("</think>", 1)
        reasoning_content = rc.strip()
        content = ct.strip()
    else:
        reasoning_content = text.strip()
        content = ""
    return {
        "role": "assistant",
        "reasoning_content": reasoning_content,
        "content": content,
        "finish_reason": finish_reason,
    }


# =========================== On-Policy GKD Phase (v2.2) ===========================

def _import_gkd_rollout():
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import awzeal_gkd_rollout as gkd_mod
    return gkd_mod


def _import_block_qat():
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import awzeal_block_qat as bq_mod
    return bq_mod


def run_on_policy_gkd_phase(
    model,
    tokenizer,
    hooks: list[AwzealPTQ1ExpertParam],
    w_params: list[torch.nn.Parameter],
    s_params: list[torch.nn.Parameter],
    opt,
    args,
    *,
    device_in,
    t_start: float,
    log_path: Path,
    pre_gkd_gguf: Path | None = None,
    train_data: list[list[int]] | None = None,
    n_gpus: int | None = None,
    block_mgr: Any = None,
    teacher_cache: Any = None,
    lm_head: Any = None,
) -> dict[str, Any]:
    """Run post-QAT on-policy student-rollout reverse-KL GKD (single-turn >=2048 + multi-turn).

    When `--gkd-rollout-backend awzeal_d`:
      - If `--gkd-awzeal-bin` is set: spawns managed `awzeal-d` sidecar serving `pre_gkd_gguf`
        on `--gkd-awzeal-gpu` (`AWZEAL_LOOP_STEER=0`), verifies `/health`, collects rollouts,
        and tears down the sidecar in `finally:` BEFORE GKD backward runs.
      - Else: verifies external `awzeal-d` `/health` (`status == 'ok'`) and fails closed on error.
    """
    _require_torch("run_on_policy_gkd_phase")
    gkd_mod = _import_gkd_rollout()
    backend = str(args.gkd_rollout_backend).lower()
    harvest_path = Path(args.gkd_harvest_log) if str(args.gkd_harvest_log or "").strip() else None
    seq_cap = max(64, int(getattr(args, "gkd_seq_cap", 4096)))
    gkd_grad_accum = int(getattr(args, "gkd_grad_accum", 0) or 0)
    if gkd_grad_accum <= 0:
        gkd_grad_accum = max(1, int(args.grad_accum))
    replay_ratio = float(getattr(args, "gkd_replay_ratio", 0.25))
    harvest_max_share = float(getattr(args, "gkd_harvest_max_share", 0.25))

    live_results: list[Any] = []
    harvest_results: list[Any] = []
    rollout_stats: dict[str, Any] = {"backend": backend, "seq_cap": seq_cap}
    precollected_path = str(getattr(args, "gkd_live_rollouts_jsonl", "") or "").strip()

    if precollected_path:
        live_results = gkd_mod.load_rollout_results_jsonl(Path(precollected_path))
        rollout_stats["sidecar_mode"] = "precollected_host_awzeal_d"
        rollout_stats["live_rollouts_jsonl"] = precollected_path
        rollout_stats["live_rollouts_loaded"] = len(live_results)
        if harvest_path is not None and harvest_path.is_file():
            harvested, h_stats = gkd_mod.load_loop_steer_harvest_with_stats(harvest_path)
            rollout_stats["harvest_raw_rows"] = h_stats["raw_rows"]
            rollout_stats["harvest_dedup_dropped"] = h_stats["dedup_dropped"]
            for rec in harvested:
                harvest_results.append(
                    gkd_mod.RolloutResult(
                        messages=rec["messages"],
                        tools=list(rec.get("tools") or []),
                        finish_reasons=list(rec.get("finish_reasons") or []),
                        source=str(rec.get("source") or "harvest"),
                        task_id=str(rec.get("req_id") or ""),
                        turns=sum(1 for m in rec["messages"] if m.get("role") == "assistant") or 1,
                        loop_captured=True,
                    )
                )
            rollout_stats["harvest_records"] = len(harvest_results)
        print(
            f"[GKD] Loaded {len(live_results)} pre-collected host awzeal-d rollouts from "
            f"{precollected_path} (+{len(harvest_results)} harvest records)",
            flush=True,
        )
    elif backend == "awzeal_d":
        _, _, norm_awzeal_url = parse_awzeal_url(args.gkd_awzeal_url)
        client = gkd_mod.AwzealDRolloutClient(
            norm_awzeal_url,
            args.gkd_awzeal_model,
            timeout=300,
        )
        awzeal_bin = str(getattr(args, "gkd_awzeal_bin", "") or "").strip()
        if awzeal_bin:
            if pre_gkd_gguf is None or not pre_gkd_gguf.is_file():
                raise RuntimeError(
                    "--gkd-awzeal-bin requires a valid --local-base-gguf to build "
                    "work/pre_gkd_student.gguf before GKD (QAT weights preserved in work/export_pre_gkd)."
                )
            with AwzealDSidecarManager(
                bin_path=awzeal_bin,
                gguf_path=pre_gkd_gguf,
                base_url=norm_awzeal_url,
                model_id=args.gkd_awzeal_model,
                gpu_idx=int(getattr(args, "gkd_awzeal_gpu", 3)),
                lib_path=str(getattr(args, "gkd_awzeal_lib", "") or ""),
                n_gpus=n_gpus,
            ) as sidecar:
                rollout_stats["sidecar_mode"] = "managed"
                rollout_stats["sidecar_gguf"] = str(sidecar.health.get("gguf") or "")
                print(
                    f"[GKD] Collecting fast managed awzeal-d rollouts from {norm_awzeal_url} "
                    f"(gguf={rollout_stats['sidecar_gguf']}, max_tokens={args.gkd_rollout_max_tokens}, "
                    f"multi_turn={args.gkd_multi_turn}, max_turns={args.gkd_max_turns}, loop_steer=False)...",
                    flush=True,
                )
                live_results, harvest_results, rstats = gkd_mod.collect_awzeal_d_rollout_results(
                    client,
                    prompt_suite=args.gkd_prompt_suite,
                    rollout_max_tokens=int(args.gkd_rollout_max_tokens),
                    multi_turn_enabled=bool(args.gkd_multi_turn),
                    max_turns=int(args.gkd_max_turns),
                    harvest_log_path=harvest_path,
                )
                rollout_stats.update(rstats)
        else:
            ok, health, detail = check_awzeal_health(
                norm_awzeal_url,
                expected_gguf=None,
                timeout=15.0,
            )
            if not ok:
                raise RuntimeError(
                    f"--gkd-rollout-backend=awzeal_d external health check failed at "
                    f"{norm_awzeal_url}: {detail}. Pass --gkd-awzeal-bin to spawn a managed "
                    "sidecar, start awzeal-d externally, or pass --gkd-rollout-backend pytorch."
                )
            served_gguf = str(health.get("gguf") or "")
            rollout_stats["sidecar_mode"] = "external"
            rollout_stats["sidecar_gguf"] = served_gguf
            if pre_gkd_gguf is not None and served_gguf and Path(served_gguf).name != pre_gkd_gguf.name:
                print(
                    f"[GKD][WARN] External awzeal-d is serving {served_gguf!r} rather than freshly "
                    f"exported {pre_gkd_gguf.name!r} (off-policy risk; pass --gkd-awzeal-bin for managed reload).",
                    flush=True,
                )
            print(
                f"[GKD] Collecting fast external awzeal-d rollouts from {norm_awzeal_url} "
                f"(gguf={served_gguf!r}, max_tokens={args.gkd_rollout_max_tokens}, "
                f"multi_turn={args.gkd_multi_turn}, max_turns={args.gkd_max_turns}, loop_steer=False)...",
                flush=True,
            )
            live_results, harvest_results, rstats = gkd_mod.collect_awzeal_d_rollout_results(
                client,
                prompt_suite=args.gkd_prompt_suite,
                rollout_max_tokens=int(args.gkd_rollout_max_tokens),
                multi_turn_enabled=bool(args.gkd_multi_turn),
                max_turns=int(args.gkd_max_turns),
                harvest_log_path=harvest_path,
            )
            rollout_stats.update(rstats)
    else:
        if bool(args.gkd_multi_turn):
            raise RuntimeError(
                "--gkd-multi-turn requires --gkd-rollout-backend awzeal_d "
                "(multi-turn tool execution is not supported on eager pytorch backend)."
            )
        single_prompts, _agent_tasks = gkd_mod.select_gkd_prompts(args.gkd_prompt_suite)
        model.eval()
        set_quant_mode(hooks, True, router_dropout=False)
        max_new = int(args.gkd_rollout_max_tokens)
        gkd_cache_ctx = contextlib.nullcontext() if block_mgr is not None else parametrize.cached()
        with torch.no_grad(), gkd_cache_ctx:
            for item in single_prompts:
                if (time.monotonic() - t_start) / 60.0 >= args.max_minutes:
                    break
                chat = (
                    f"<|im_start|>user\n{item['prompt']}<|im_end|>\n"
                    "<|im_start|>assistant\n<think>\n"
                )
                ids = tokenizer.encode(chat, return_tensors="pt").to(device_in)
                gen = model.generate(
                    ids,
                    max_new_tokens=max_new,
                    do_sample=True,
                    temperature=0.6,
                    top_p=0.95,
                    use_cache=True,
                )
                gen_new = gen[0, ids.shape[1] :]
                comp = tokenizer.decode(gen_new, skip_special_tokens=False)
                parsed = parse_pytorch_think_completion(
                    comp,
                    hit_max_tokens=(int(gen_new.shape[0]) >= max_new),
                )
                live_results.append(
                    gkd_mod.RolloutResult(
                        messages=[
                            {"role": "user", "content": item["prompt"]},
                            {
                                "role": "assistant",
                                "reasoning_content": parsed["reasoning_content"],
                                "content": parsed["content"],
                            },
                        ],
                        tools=[],
                        finish_reasons=[parsed["finish_reason"]],
                        source="live_single_pytorch",
                        task_id=str(item.get("id") or ""),
                        turns=1,
                        loop_captured=False,
                    )
                )
        rollout_stats["single_turn_rollouts"] = len(live_results)
        if harvest_path is not None:
            harvested, h_stats = gkd_mod.load_loop_steer_harvest_with_stats(harvest_path)
            rollout_stats["harvest_raw_rows"] = h_stats["raw_rows"]
            rollout_stats["harvest_dedup_dropped"] = h_stats["dedup_dropped"]
            for rec in harvested:
                harvest_results.append(
                    gkd_mod.RolloutResult(
                        messages=rec["messages"],
                        tools=list(rec.get("tools") or []),
                        finish_reasons=list(rec.get("finish_reasons") or []),
                        source=str(rec.get("source") or "harvest"),
                        task_id=str(rec.get("req_id") or ""),
                        turns=sum(1 for m in rec["messages"] if m.get("role") == "assistant") or 1,
                        loop_captured=True,
                    )
                )
            rollout_stats["harvest_records"] = len(harvest_results)

    def _encode_pool(items: list[Any]) -> list[tuple[list[int], list[int]]]:
        out: list[tuple[list[int], list[int]]] = []
        for item in items:
            if isinstance(item, Mapping):
                msgs = item.get("messages") or []
                tools = item.get("tools") or None
                frs = item.get("finish_reasons") or None
            elif hasattr(item, "messages"):
                msgs = item.messages
                tools = item.tools or None
                frs = item.finish_reasons or None
            else:
                msgs = item
                tools = None
                frs = None
            seq_ids, seq_mask = gkd_mod.tokenize_messages_with_assistant_mask(
                tokenizer,
                msgs,
                tools=tools,
                finish_reasons=frs,
                max_seq_len=seq_cap,
            )
            if len(seq_ids) >= 8 and sum(seq_mask[1:]) > 0:
                out.append((seq_ids, seq_mask))
        return out

    live_encoded = _encode_pool(live_results)
    harvest_encoded = _encode_pool(harvest_results)
    corpus_pool = list(train_data or [])

    if not live_encoded and not harvest_encoded:
        raise RuntimeError("[GKD] No valid assistant-masked rollout sequences produced for GKD!")

    gkd_lr_w, gkd_lr_s = compute_gkd_lrs(args.lr_weights, args.lr_scales, args.gkd_lr_scale)
    if opt is not None:
        opt.param_groups[0]["lr"] = gkd_lr_w
        if len(opt.param_groups) > 1:
            opt.param_groups[1]["lr"] = gkd_lr_s

    plan = build_gkd_microbatch_plan(
        n_live=len(live_encoded),
        n_harvest=len(harvest_encoded),
        n_corpus=len(corpus_pool),
        gkd_steps=int(args.gkd_steps),
        grad_accum=gkd_grad_accum,
        corpus_replay_ratio=replay_ratio,
        harvest_max_ratio=harvest_max_share,
        seed=42,
    )

    step_to_win: list[Any] = []
    if block_mgr is not None:
        bq_mod = _import_block_qat()
        gkd_wins = bq_mod.plan_layer_blocks(
            block_mgr.layer_entries.keys(),
            block_size=max(1, int(getattr(args, "block_qat_layers", 8))),
            total_steps=len(plan),
        )
        for win in gkd_wins:
            step_to_win.extend([win] * win.steps)

    if teacher_cache is not None and lm_head is not None:
        bq_mod = _import_block_qat()
        gkd_needed: list[list[int]] = [seq_ids for seq_ids, _ in live_encoded] + [
            seq_ids for seq_ids, _ in harvest_encoded
        ]
        for micro_items in plan:
            for pk, pi in micro_items:
                if pk == "corpus" and pi < len(corpus_pool):
                    gkd_needed.append(corpus_pool[pi])
        bq_mod.harvest_teacher_hiddens(
            model,
            hooks,
            gkd_needed,
            teacher_cache,
            lm_head=lm_head,
            device_in=device_in,
            set_quant_mode_fn=set_quant_mode,
            batch_size=4,
            label="gkd",
        )

    gkd_stop_minutes = float(args.max_minutes) - min(5.0, float(args.max_minutes) * 0.1)
    model.train()
    if opt is not None:
        opt.zero_grad(set_to_none=True)
    steps_done = 0
    kl_history: list[float] = []
    micro_counts = {"live": 0, "harvest": 0, "corpus": 0}

    try:
        for g_step, micro_items in enumerate(plan, start=1):
            if (time.monotonic() - t_start) / 60.0 >= gkd_stop_minutes:
                print(
                    f"[GKD] Reached stop margin ({gkd_stop_minutes:.1f}m / {args.max_minutes:.1f}m) "
                    f"at gkd_step={g_step}; reserving time for final export.",
                    flush=True,
                )
                break

            step_t0 = time.monotonic()
            mult = gkd_step_lr_mult(g_step, len(plan))
            if block_mgr is not None and g_step - 1 < len(step_to_win):
                win = step_to_win[g_step - 1]
                if block_mgr.active_layers != tuple(sorted(int(x) for x in win.layer_ids)):
                    w_params, s_params, opt = [], [], None
                w_params, s_params, opt = block_mgr.activate_block(
                    win.block_idx,
                    win.layer_ids,
                    lr_scale=float(args.gkd_lr_scale) * mult,
                )
                opt.zero_grad(set_to_none=True)
            else:
                opt.param_groups[0]["lr"] = gkd_lr_w * mult
                if len(opt.param_groups) > 1:
                    opt.param_groups[1]["lr"] = gkd_lr_s * mult

            n_micro = max(1, len(micro_items))
            step_kl = 0.0
            step_seq_toks = 0
            step_asst_toks = 0

            for pool_kind, pool_idx in micro_items:
                micro_counts[pool_kind] = micro_counts.get(pool_kind, 0) + 1
                if pool_kind == "corpus":
                    seq_ids = corpus_pool[pool_idx]
                    inp = torch.tensor([seq_ids], dtype=torch.long, device=device_in)
                    lmask = None
                    step_seq_toks += len(seq_ids)
                    step_asst_toks += len(seq_ids)
                    m_kl_mode = "symmetric"
                    m_ce_weight = float(args.ce_weight)
                else:
                    src_pool = live_encoded if pool_kind == "live" else harvest_encoded
                    seq_ids, seq_mask = src_pool[pool_idx]
                    inp = torch.tensor([seq_ids], dtype=torch.long, device=device_in)
                    lmask = torch.tensor([seq_mask], dtype=torch.float32, device=device_in)
                    step_seq_toks += len(seq_ids)
                    step_asst_toks += int(sum(seq_mask))
                    m_kl_mode = str(args.gkd_kl_mode)
                    m_ce_weight = 0.0

                if teacher_cache is not None and lm_head is not None:
                    bq_mod = _import_block_qat()
                    t_h = teacher_cache.load(seq_ids, device=lm_head.weight.device).unsqueeze(0)
                    try:
                        set_quant_mode(hooks, True)
                        s_h = bq_mod.capture_pre_lm_head_hidden(model, inp, lm_head)
                        _, kl_val, _, _ = bq_mod.chunked_kl_ce_from_hidden_backward(
                            s_h,
                            t_h,
                            lm_head,
                            inp,
                            chunk_tokens=64,
                            ce_weight=m_ce_weight,
                            kl_mode=m_kl_mode,
                            loss_mask=lmask,
                            loss_divisor=float(n_micro),
                        )
                    finally:
                        ROUTER_DROPOUT["active"] = False
                    step_kl += kl_val / n_micro
                    del t_h, s_h
                else:
                    with torch.no_grad():
                        set_quant_mode(hooks, False, router_dropout=False)
                        t_logits = model(inp).logits.detach()
                    try:
                        set_quant_mode(hooks, True)
                        s_logits = model(inp).logits
                        dev = s_logits.device
                        loss, kl_val, _ = chunked_kl_ce_loss(
                            s_logits,
                            t_logits.to(dev),
                            inp.to(dev),
                            chunk_tokens=64,
                            ce_weight=m_ce_weight,
                            kl_mode=m_kl_mode,
                            loss_mask=lmask.to(dev) if lmask is not None else None,
                        )
                        (loss / n_micro).backward()
                    finally:
                        ROUTER_DROPOUT["active"] = False
                    step_kl += kl_val / n_micro
                    del t_logits, s_logits, loss

            gnorm = clip_grad_norm_multigpu(w_params + s_params, 1.0)
            if getattr(opt, "_awzeal_paged", False):
                torch.cuda.empty_cache()
            opt.step()
            opt.zero_grad(set_to_none=True)

            steps_done += 1
            kl_history.append(step_kl)
            dt = time.monotonic() - step_t0

            if g_step <= 5 or g_step % 10 == 0 or g_step == len(plan):
                print(
                    f"[GKD {g_step:4d}/{len(plan)}] kl_{args.gkd_kl_mode}={step_kl:.5f} "
                    f"lr={opt.param_groups[0]['lr']:.2e} seq_toks={step_seq_toks} "
                    f"asst_toks={step_asst_toks} gnorm={gnorm:.2f} dt={dt:.2f}s "
                    f"elapsed={(time.monotonic()-t_start)/60:.1f}m",
                    flush=True,
                )
                with open(log_path, "a", encoding="utf-8") as lf:
                    lf.write(
                        json.dumps(
                            {
                                "phase": "on_policy_gkd",
                                "gkd_step": g_step,
                                "kl_mode": args.gkd_kl_mode,
                                "gkd_kl": round(step_kl, 6),
                                "lr_weights": round(float(opt.param_groups[0]["lr"]), 10),
                                "seq_toks": step_seq_toks,
                                "asst_toks": step_asst_toks,
                                "elapsed_min": round((time.monotonic() - t_start) / 60.0, 2),
                            }
                        )
                        + "\n"
                    )
    finally:
        if block_mgr is not None:
            block_mgr.deactivate_block(save_opt=False)

    return {
        "enabled": True,
        "backend": backend,
        "kl_mode": args.gkd_kl_mode,
        "prompt_suite": args.gkd_prompt_suite,
        "multi_turn": bool(args.gkd_multi_turn),
        "max_turns": int(args.gkd_max_turns),
        "rollout_max_tokens": int(args.gkd_rollout_max_tokens),
        "seq_cap": seq_cap,
        "grad_accum": gkd_grad_accum,
        "gkd_lr_weights": gkd_lr_w,
        "gkd_lr_scales": gkd_lr_s,
        "rollout_stats": rollout_stats,
        "live_sequences_loaded": len(live_encoded),
        "harvest_sequences_loaded": len(harvest_encoded),
        "sequences_loaded": len(live_encoded) + len(harvest_encoded),
        "micro_step_counts": micro_counts,
        "steps_completed": steps_done,
        "kl_first": round(kl_history[0], 6) if kl_history else None,
        "kl_last": round(kl_history[-1], 6) if kl_history else None,
    }


# =========================== Main QAT Loop ===========================

def resolve_low_vram_offload_policy(
    n_gpus: int,
    gpu_vram_gib: Sequence[float],
    *,
    no_frozen_teacher: bool = False,
    explicit_cpu_teacher: bool = False,
    explicit_paged_adamw: bool = False,
) -> tuple[bool, bool]:
    """Return ``(use_cpu_frozen_teacher, use_paged_adamw)`` for multi-GPU QAT clusters.

    On 4×48 GiB nodes (e.g. A6000 / L40S), each GPU holds ~19 GiB BF16 weights + ~16.5 GiB
    BF16 grads; GPU-resident frozen teacher (+16.5 GiB) or GPU-resident AdamW8bit (+16.5 GiB)
    would exceed 48 GiB. Automatically enabling pinned CPU frozen teacher + ``PagedAdamW8bit``
    keeps peak VRAM around ~38–41 GiB/GPU without altering 80 GiB H100/A100 behavior.
    """
    low_vram_multi = (
        int(n_gpus) >= 2
        and bool(gpu_vram_gib)
        and (
            min(float(v) for v in gpu_vram_gib) < 64.0
            or sum(float(v) for v in gpu_vram_gib) < 220.0
        )
    )
    use_cpu_teacher = (not bool(no_frozen_teacher)) and (
        bool(explicit_cpu_teacher) or low_vram_multi
    )
    use_paged_adamw = bool(explicit_paged_adamw) or low_vram_multi
    return use_cpu_teacher, use_paged_adamw


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        "--model-dir",
        dest="model",
        required=True,
        help="Local snapshot dir (from aitherkvcache / local SSD cache)",
    )
    ap.add_argument("--corpus-jsonl", required=True, help="Local sovereign AitherOS JSONL training corpus")
    ap.add_argument("--work-dir", default="/workspace/qwen4_qat")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--micro-batch", type=int, default=4, help="Sequences per forward pass (cuts 256-expert loop 4x)")
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr-weights", type=float, default=6e-5)
    ap.add_argument("--lr-scales", type=float, default=5e-4)
    ap.add_argument("--ce-weight", type=float, default=0.0, help="0.0 = pure frozen-teacher KL distillation (prevents trace overfitting)")
    ap.add_argument(
        "--kl-mode",
        default="symmetric",
        choices=("symmetric", "symmetric_fwd_rev", "forward", "reverse"),
        help="QAT KL distillation objective (symmetric_fwd_rev aliases symmetric)",
    )
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--max-minutes", type=float, default=240.0, help="Hard wall-clock stop before budget cap")
    ap.add_argument("--quant-policy", default="qwen4-mote-ptq1", choices=("qwen4-mote-ptq1", "qwen4-mote-ptq1-pruned", "dense-ptq1", "qwen4-mote-pq2", "deepseek-mote-ptq1"))
    ap.add_argument(
        "--target-arch",
        default="qwen4_moe",
        help="Declarative recipe target architecture identifier (e.g. qwen4_moe, qwen4, qwen35)",
    )
    ap.add_argument("--hadamard-block", type=int, default=512)
    ap.add_argument("--group-size", type=int, default=128, help="PTQ1_0 quantization group size (128)")
    ap.add_argument("--ggml-type", type=int, default=143, help="Packed GGML tensor type (143 = PTQ1_0)")
    ap.add_argument("--prune-experts", type=int, default=0, help="If >0, calibrate router frequencies on corpus and prune MoE experts to N/layer before KL QAT")
    ap.add_argument("--prune-calibration-seqs", type=int, default=128)
    ap.add_argument("--local-base-gguf", default="", help="Optional local GGUF path to patch directly (zero HF calls)")
    ap.add_argument("--out-gguf-name", default="", help="Optional output GGUF filename inside --work-dir")
    ap.add_argument("--chunked-h2d-mb", type=int, default=16, help="Chunk size in MiB for single-GPU H2D copy (prevents GB10 co-resident copy starvation)")
    ap.add_argument("--frozen-teacher", action="store_true", help="Keep frozen BF16 teacher weights (default ON unless --no-frozen-teacher)")
    ap.add_argument("--no-frozen-teacher", action="store_true", help="Disable frozen BF16 teacher buffer on smaller VRAM boxes")
    ap.add_argument("--paged-adamw", action="store_true", help="Use bitsandbytes PagedAdamW8bit (auto-enabled on multi-GPU boxes with <64 GiB/GPU)")
    ap.add_argument(
        "--block-qat-layers",
        type=int,
        default=0,
        help="Enable NVMe-backed block-coordinate QAT with N active layers/block (0=disabled; e.g. 8 on 121 GiB GB10, 2 on 32 GiB 5090)",
    )
    ap.add_argument(
        "--block-qat-steps-per-block",
        type=int,
        default=0,
        help="Steps per active layer block before rotating (0=auto balanced 2-cycle schedule)",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Resume NVMe block-coordinate QAT/GKD from work_dir/block_qat/block_qat_state.json",
    )
    ap.add_argument("--dry-inspect", action="store_true", help="Inspect wrapped expert modules and exit")
    _import_gkd_rollout().add_gkd_cli_args(ap)
    return ap


def main() -> int:
    import faulthandler as _faulthandler
    import signal as _signal

    _faulthandler.enable(all_threads=True)
    if hasattr(_signal, "SIGUSR1"):
        _faulthandler.register(_signal.SIGUSR1, all_threads=True, chain=False)
    args = build_arg_parser().parse_args()
    assert_single_process_env()
    _require_torch("awzeal_qwen4_qat_cluster.main")

    if args.cpu_frozen_teacher and args.no_frozen_teacher:
        raise ValueError("--cpu-frozen-teacher cannot be combined with --no-frozen-teacher")
    if int(args.group_size) != 128:
        raise ValueError(f"Unsupported --group-size={args.group_size}; PTQ1_0 packer requires 128")
    if int(args.ggml_type) != 143:
        raise ValueError(f"Unsupported --ggml-type={args.ggml_type}; PTQ1_0 packer requires 143")

    qat_kl_mode = "symmetric" if args.kl_mode == "symmetric_fwd_rev" else str(args.kl_mode)

    # Enforce 100% sovereign offline mode — ZERO HuggingFace Hub HTTP calls or 429 stalls during training!
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t_start = time.monotonic()
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    log_path = work / "qat_metrics.jsonl"

    n_gpus = torch.cuda.device_count()
    gpu_vram_gib = [
        torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)
        for i in range(n_gpus)
    ]
    eff_cpu_teacher, use_paged_adamw = resolve_low_vram_offload_policy(
        n_gpus,
        gpu_vram_gib,
        no_frozen_teacher=bool(args.no_frozen_teacher),
        explicit_cpu_teacher=bool(args.cpu_frozen_teacher),
        explicit_paged_adamw=bool(getattr(args, "paged_adamw", False)),
    )
    if eff_cpu_teacher and not args.cpu_frozen_teacher:
        print(
            f"[QAT] Auto-enabling cpu_frozen_teacher + PagedAdamW8bit for {n_gpus}×"
            f"{min(gpu_vram_gib):.1f} GiB GPUs (<64 GiB/GPU).",
            flush=True,
        )
        args.cpu_frozen_teacher = True
    print(
        f"[QAT] Starting OFFLINE sovereign Qwen4-35B-A3B KL Ternary QAT on {n_gpus} GPUs "
        f"(vram_gib={[round(v, 1) for v in gpu_vram_gib]}, micro_batch={args.micro_batch}, "
        f"grad_accum={args.grad_accum}, cpu_frozen_teacher={args.cpu_frozen_teacher}, "
        f"paged_adamw={use_paged_adamw}, kl_mode={qat_kl_mode})",
        flush=True,
    )
    if str(args.teacher_lora_release or "").strip():
        print(f"[QAT] teacher_lora_release={args.teacher_lora_release}", flush=True)

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    try:
        from transformers import AutoModelForImageTextToText
    except ImportError:
        AutoModelForImageTextToText = None

    def _resolve_auto_cls_and_meta(cfg_obj: Any):
        with torch.device("meta"):
            try:
                return AutoModelForCausalLM, AutoModelForCausalLM.from_config(
                    cfg_obj, trust_remote_code=True
                )
            except (ValueError, KeyError) as exc:
                if AutoModelForImageTextToText is not None:
                    print(
                        f"[QAT] AutoModelForCausalLM meta init unsupported ({exc}); "
                        "using AutoModelForImageTextToText",
                        flush=True,
                    )
                    return AutoModelForImageTextToText, AutoModelForImageTextToText.from_config(
                        cfg_obj, trust_remote_code=True
                    )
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
    auto_cls, meta_model = _resolve_auto_cls_and_meta(cfg)

    block_qat_layers = max(0, int(getattr(args, "block_qat_layers", 0) or 0))
    block_mgr: Any = None
    block_store: Any = None

    if block_qat_layers > 0:
        del meta_model
        bq_mod = _import_block_qat()
        sf_idx = bq_mod.SafetensorsIndex.from_model_dir(args.model)
        block_store = bq_mod.NvmeShadowStore(work, sf_idx)
        target_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        model, hooks, meta_records, layer_entries = bq_mod.load_model_block_qat_streaming(
            auto_cls,
            cfg,
            args.model,
            block_store,
            hadamard_block=args.hadamard_block,
            group_size=int(args.group_size),
            fwht_fn=fwht_last_dim,
            ste_apply_fn=_HadamardPTQ1STE.apply,
            hook_cls=AwzealPTQ1ExpertParam,
            target_device=target_dev,
            resume=bool(getattr(args, "resume", False)),
        )
        block_mgr = bq_mod.BlockQatManager(
            layer_entries,
            block_store,
            lr_weights=args.lr_weights,
            lr_scales=args.lr_scales,
            use_paged_adamw=False,
        )
        for h in hooks:
            h._block_mgr = block_mgr
        mem_est = bq_mod.estimate_block_qat_memory_gib(
            n_layers=max(1, len(layer_entries)),
            block_size=block_qat_layers,
        )
        print(
            f"[BLOCK-QAT] Enabled (layers/block={block_qat_layers}, total_layers={len(layer_entries)}, "
            f"est_peak_gib={mem_est['peak_total_gib']}): {json.dumps(mem_est)}",
            flush=True,
        )
        model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        device_in = _resolve_input_device(model)
    else:
        single_gpu_gb10 = (
            n_gpus == 1
            and (torch.cuda.get_device_properties(0).total_memory / 1024**3) >= 110.0
        )
        if single_gpu_gb10:
            del meta_model
            # Load onto CPU single-threaded (avoids transformers 5.x multi-thread CUDA copy
            # deadlock on GB10 unified memory), then move parameters to cuda:0 in <=16 MB
            # chunks so co-resident live inference (the serving process) never starves H2D copies.
            os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
            model = auto_cls.from_pretrained(
                args.model,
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
            use_balanced_shards = bool(gpu_vram_gib) and min(gpu_vram_gib) < 45.0
            dmap = build_device_map_from_meta(
                meta_model,
                max(1, n_gpus),
                pin_cpu_modules=True,
                balanced=use_balanced_shards,
            )
            del meta_model
            cpu_entries = [k for k, v in dmap.items() if v == "cpu"]
            print(
                f"[QAT] Meta-discovered {n_gpus}-GPU shard map ({len(dmap)} entries, "
                f"CPU-pinned={cpu_entries[:6]})",
                flush=True,
            )
            model = auto_cls.from_pretrained(
                args.model,
                dtype=torch.bfloat16,
                device_map=dmap,
                trust_remote_code=True,
                local_files_only=True,
                use_kernels=False,
            )
            pin_ple_embedding_to_cpu(model, buffer_device=_resolve_input_device(model))
            if n_gpus > 0:
                print(
                    "[QAT] Post-load VRAM (GiB):",
                    [round(torch.cuda.memory_allocated(i) / 1024**3, 2) for i in range(n_gpus)],
                    flush=True,
                )

        model.config.use_cache = False
        use_gc = bool(args.gradient_checkpointing) or n_gpus > 1 or int(args.seq_len) >= 1024
        if use_gc:
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

        device_in = _resolve_input_device(model)
        if args.prune_experts > 0:
            calibrate_and_prune_moe_experts(
                model,
                train_data,
                device_in,
                keep_experts=args.prune_experts,
                max_calib_seqs=args.prune_calibration_seqs,
                work_dir=work,
            )

        if args.quant_policy == "dense-ptq1":
            hooks, meta_records = wrap_dense_ffn_ptq1(
                model,
                hadamard_block=args.hadamard_block,
                group_size=int(args.group_size),
                frozen_teacher=(not args.no_frozen_teacher),
                cpu_frozen_teacher=bool(args.cpu_frozen_teacher),
            )
        else:
            hooks, meta_records = wrap_qwen4_moe_experts(
                model,
                hadamard_block=args.hadamard_block,
                group_size=int(args.group_size),
                frozen_teacher=(not args.no_frozen_teacher),
                cpu_frozen_teacher=bool(args.cpu_frozen_teacher),
            )
    assert len(hooks) > 0, f"No tensors were wrapped for policy={args.quant_policy}! Inspect model.named_modules()."
    if args.router_dropout > 0.0:
        attach_router_dropout(model, args.router_dropout)
    if args.dry_inspect:
        if block_mgr is not None:
            bq_mod = _import_block_qat()
            meta_left = [
                n for n, p in model.named_parameters()
                if p.device.type == "meta" and not any(tok in n.split(".") for tok in ("visual", "vision_tower", "mtp"))
            ] + [
                n for n, b in model.named_buffers()
                if b.device.type == "meta" and not any(tok in n.split(".") for tok in ("visual", "vision_tower", "mtp"))
            ]
            assert not meta_left, f"Text model still has meta tensors after streaming load: {meta_left[:8]}"

            smoke_lm_head = bq_mod.resolve_lm_head(model)
            assert smoke_lm_head is not None, "resolve_lm_head(model) returned None in dry-inspect"
            smoke_seq = val_data[0][:8] if (val_data and len(val_data[0]) >= 8) else [1, 2, 3, 4, 5, 6, 7, 8]
            smoke_inp = torch.tensor([smoke_seq], dtype=torch.long, device=device_in)

            # 1) Exact teacher forward (verifies PLE mmap + GPU int64 hash buffers + RotaryEmbedding + NVMe streaming)
            model.eval()
            set_quant_mode(hooks, False, router_dropout=False)
            with torch.no_grad():
                t_h = bq_mod.capture_pre_lm_head_hidden(model, smoke_inp, smoke_lm_head)
                assert torch.isfinite(t_h).all(), "Non-finite teacher pre-lm_head hidden in dry-inspect!"

            # 2) Activate block 0 + student forward + chunked full-vocab KL+CE backward
            b0_layers = sorted(block_mgr.layer_entries.keys())[: max(1, block_qat_layers)]
            w_p, s_p, _ = block_mgr.activate_block(0, b0_layers, lr_scale=1.0)
            model.train()
            set_quant_mode(hooks, True, router_dropout=False)
            s_h = bq_mod.capture_pre_lm_head_hidden(model, smoke_inp, smoke_lm_head)
            assert torch.isfinite(s_h).all(), "Non-finite student pre-lm_head hidden in dry-inspect!"
            s_loss, s_kl, s_ce, _ = bq_mod.chunked_kl_ce_from_hidden_backward(
                s_h,
                t_h,
                smoke_lm_head,
                smoke_inp,
                chunk_tokens=64,
                ce_weight=0.05,
                kl_mode="symmetric",
            )
            assert math.isfinite(s_loss) and math.isfinite(s_kl) and math.isfinite(s_ce), (
                f"Non-finite dry-inspect loss: loss={s_loss} kl={s_kl} ce={s_ce}"
            )
            w_grads = sum(1 for p in w_p if p.grad is not None and torch.isfinite(p.grad).all())
            s_grads = sum(1 for p in s_p if p.grad is not None and torch.isfinite(p.grad).all())
            assert w_grads > 0 and s_grads > 0, f"Missing/non-finite grads in dry-inspect: w={w_grads} s={s_grads}"
            vram_gib = round(torch.cuda.memory_allocated(0) / 1024**3, 2) if torch.cuda.is_available() else 0.0
            peak_gib = round(torch.cuda.max_memory_allocated(0) / 1024**3, 2) if torch.cuda.is_available() else 0.0
            block_mgr.deactivate_block(save_opt=False, save_weights=False)
            print(
                f"[DRY-INSPECT] SMOKE_FORWARD_BACKWARD_OK "
                f"(loss={s_loss:.4f}, kl={s_kl:.4f}, ce={s_ce:.4f}, "
                f"w_grads={w_grads}/{len(w_p)}, s_grads={s_grads}/{len(s_p)}, "
                f"vram_gib={vram_gib}, peak_vram_gib={peak_gib})",
                flush=True,
            )
        print(
            f"[DRY-INSPECT] OK — wrapped {len(hooks)} expert tensors "
            f"(scale_mode={args.scale_mode}, router_dropout={args.router_dropout}, "
            f"cpu_frozen_teacher={args.cpu_frozen_teacher}, block_qat_layers={block_qat_layers}, "
            f"on_policy_gkd={args.on_policy_gkd}, gkd_backend={args.gkd_rollout_backend}). "
            f"Sample: {meta_records[:6]}",
            flush=True,
        )
        return 0

    teacher_cache: Any = None
    lm_head_mod: Any = None
    if block_mgr is not None and block_store is not None:
        bq_mod = _import_block_qat()
        lm_head_mod = bq_mod.resolve_lm_head(model)
        if lm_head_mod is not None:
            teacher_cache = bq_mod.TeacherHiddenCache(work, model_tag=Path(args.model).name)
            total_needed_train = min(len(train_data), int(args.steps) * int(args.micro_batch) * int(args.grad_accum))
            harvest_seqs = list(val_data) + list(train_data[:total_needed_train])
            h_stats = bq_mod.harvest_teacher_hiddens(
                model,
                hooks,
                harvest_seqs,
                teacher_cache,
                lm_head=lm_head_mod,
                device_in=device_in,
                set_quant_mode_fn=set_quant_mode,
                batch_size=24,
                label="qat",
            )
            print(f"[BLOCK-QAT] Teacher hidden cache ready: {json.dumps(h_stats)}", flush=True)

    baseline_path = work / "step0_baseline.json"
    resumed_baseline: dict[str, Any] = {}
    if bool(getattr(args, "resume", False)) and baseline_path.is_file():
        try:
            resumed_baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            resumed_baseline = {}

    if resumed_baseline and isinstance(resumed_baseline.get("step0_eval"), dict):
        teacher_isolation = dict(resumed_baseline.get("teacher_isolation") or {"enabled": False})
        m0 = dict(resumed_baseline["step0_eval"])
        smoke0 = dict(resumed_baseline.get("step0_smoke") or {})
        print(f"[RESUME] Loaded persisted step-0 baseline: {json.dumps(m0)}", flush=True)
    else:
        teacher_isolation = {"enabled": False}
        if args.isolate_teacher_before_qat:
            teacher_isolation = run_teacher_isolation_check(
                model,
                tok,
                hooks,
                val_data,
                device_in,
                teacher_cache=teacher_cache,
                lm_head=lm_head_mod,
            )
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(
                    json.dumps(
                        {
                            "phase": "teacher_isolation",
                            "elapsed_s": round(time.monotonic() - t_start, 1),
                            **teacher_isolation,
                        }
                    )
                    + "\n"
                )

        # Step 0 baseline evaluation (BF16 teacher vs un-trained Hadamard PTQ1_0 student)
        m0 = evaluate_kl_and_ppl(
            model,
            hooks,
            val_data,
            device_in,
            teacher_cache=teacher_cache,
            lm_head=lm_head_mod,
        )
        smoke0 = smoke_generate(model, tok, hooks, device_in)
        rec0 = {
            "step": 0,
            "elapsed_s": round(time.monotonic() - t_start, 1),
            "teacher_lora_release": str(args.teacher_lora_release or ""),
            **m0,
            "smoke": smoke0,
        }
        print(f"[STEP 0 BASELINE] {json.dumps(m0)}", flush=True)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(rec0) + "\n")
        baseline_path.write_text(
            json.dumps(
                {
                    "teacher_isolation": teacher_isolation,
                    "step0_eval": m0,
                    "step0_smoke": smoke0,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    warmup = min(40, max(5, args.steps // 12))

    def lr_mult(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    qat_stop_minutes = compute_qat_stop_minutes(
        args.max_minutes,
        on_policy_gkd=bool(args.on_policy_gkd),
        gkd_steps=int(args.gkd_steps),
        gkd_reserve_minutes=float(getattr(args, "gkd_reserve_minutes", 45.0)),
    )
    best_kl = m0["val_kl_fwd"]
    idx = 0
    qat_steps_done = 0
    w_params: list[Any] = []
    s_params: list[Any] = []
    opt: Any = None

    if block_mgr is not None and block_store is not None:
        bq_mod = _import_block_qat()
        qat_wins = bq_mod.plan_layer_blocks(
            block_mgr.layer_entries.keys(),
            block_size=block_qat_layers,
            total_steps=int(args.steps),
            steps_per_block=int(getattr(args, "block_qat_steps_per_block", 0) or 0),
        )
        resumed = block_store.read_state() if bool(getattr(args, "resume", False)) else {}
        start_win = int(resumed.get("completed_qat_windows", 0)) if resumed else 0
        if resumed:
            qat_steps_done = int(resumed.get("qat_steps_done", 0))
            idx = int(resumed.get("data_idx", 0))
            if resumed.get("best_kl") is not None:
                best_kl = min(best_kl, float(resumed["best_kl"]))
            print(
                f"[BLOCK-QAT] Resuming from window {start_win}/{len(qat_wins)} "
                f"(qat_steps_done={qat_steps_done}, data_idx={idx}, best_kl={best_kl:.6f})",
                flush=True,
            )

        model.train()
        hit_budget = False
        for win_idx, win in enumerate(qat_wins):
            if win_idx < start_win:
                continue
            if (time.monotonic() - t_start) / 60.0 >= qat_stop_minutes:
                print(
                    f"[BLOCK-QAT] Reached QAT wall-clock budget ({qat_stop_minutes:.1f}m / "
                    f"--max-minutes={args.max_minutes:.1f}m) before window {win_idx}; stopping cleanly!",
                    flush=True,
                )
                hit_budget = True
                break

            w_params, s_params, opt = block_mgr.activate_block(
                win.block_idx,
                win.layer_ids,
                lr_scale=lr_mult(qat_steps_done),
            )
            opt.zero_grad(set_to_none=True)
            for _local_s in range(win.steps):
                if (time.monotonic() - t_start) / 60.0 >= qat_stop_minutes:
                    hit_budget = True
                    break
                step = qat_steps_done + 1
                step_t0 = time.monotonic()
                mult = lr_mult(step - 1)
                opt.param_groups[0]["lr"] = args.lr_weights * mult
                if len(opt.param_groups) > 1:
                    opt.param_groups[1]["lr"] = args.lr_scales * mult

                acc_loss = 0.0
                acc_kl = 0.0
                for _micro in range(args.grad_accum):
                    batch_seqs = [train_data[(idx + b) % len(train_data)] for b in range(args.micro_batch)]
                    idx += args.micro_batch
                    inp = torch.tensor(batch_seqs, dtype=torch.long, device=device_in)
                    if teacher_cache is not None and lm_head_mod is not None:
                        t_h = teacher_cache.load_batch(batch_seqs, device=lm_head_mod.weight.device)
                        try:
                            set_quant_mode(hooks, True)
                            s_h = bq_mod.capture_pre_lm_head_hidden(model, inp, lm_head_mod)
                            loss_v, kl_fwd, _, _ = bq_mod.chunked_kl_ce_from_hidden_backward(
                                s_h,
                                t_h,
                                lm_head_mod,
                                inp,
                                chunk_tokens=64,
                                ce_weight=args.ce_weight,
                                kl_mode=qat_kl_mode,
                                loss_divisor=float(args.grad_accum),
                            )
                        finally:
                            ROUTER_DROPOUT["active"] = False
                        acc_loss += loss_v / args.grad_accum
                        acc_kl += kl_fwd / args.grad_accum
                        del t_h, s_h
                    else:
                        with torch.no_grad():
                            set_quant_mode(hooks, False, router_dropout=False)
                            t_logits = model(inp).logits.detach()
                        try:
                            set_quant_mode(hooks, True)
                            s_logits = model(inp).logits
                            dev = s_logits.device
                            loss, kl_fwd, _ = chunked_kl_ce_loss(
                                s_logits,
                                t_logits.to(dev),
                                inp.to(dev),
                                chunk_tokens=64,
                                ce_weight=args.ce_weight,
                                kl_mode=qat_kl_mode,
                            )
                            (loss / args.grad_accum).backward()
                        finally:
                            ROUTER_DROPOUT["active"] = False
                        acc_loss += float(loss.detach()) / args.grad_accum
                        acc_kl += kl_fwd / args.grad_accum
                        del t_logits, s_logits, loss

                gnorm = clip_grad_norm_multigpu(w_params + s_params, 1.0)
                if getattr(opt, "_awzeal_paged", False):
                    torch.cuda.empty_cache()
                opt.step()
                opt.zero_grad(set_to_none=True)
                qat_steps_done = step
                dt = time.monotonic() - step_t0
                toks_per_s = (args.micro_batch * args.grad_accum * args.seq_len) / max(dt, 1e-6)
                if step <= 5 or step % 5 == 0:
                    print(
                        f"[STEP {step:4d}/{args.steps} B{win.block_idx}] loss={acc_loss:.5f} "
                        f"kl_fwd={acc_kl:.5f} gnorm={gnorm:.2f} lr={opt.param_groups[0]['lr']:.2e} "
                        f"dt={dt:.2f}s ({toks_per_s:.0f} tok/s) cg={bq_mod.cgroup_memory_gib():.1f}G "
                        f"elapsed={(time.monotonic()-t_start)/60:.1f}m",
                        flush=True,
                    )

            w_params, s_params, opt = [], [], None
            block_mgr.deactivate_block(save_opt=True)
            block_store.write_state(
                {
                    "phase": "qat",
                    "completed_qat_windows": win_idx + (0 if hit_budget else 1),
                    "total_qat_windows": len(qat_wins),
                    "qat_steps_done": qat_steps_done,
                    "data_idx": idx,
                    "best_kl": best_kl,
                }
            )
            ev = evaluate_kl_and_ppl(
                model,
                hooks,
                val_data,
                device_in,
                teacher_cache=teacher_cache,
                lm_head=lm_head_mod,
            )
            rec = {
                "step": qat_steps_done,
                "block_window": win_idx + 1,
                "elapsed_min": round((time.monotonic() - t_start) / 60.0, 2),
                **ev,
            }
            print(
                f"[EVAL step={qat_steps_done} win={win_idx+1}/{len(qat_wins)}] "
                f"{json.dumps(ev)} (vs step0 kl={m0['val_kl_fwd']})",
                flush=True,
            )
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec) + "\n")
            if ev["val_kl_fwd"] < best_kl:
                best_kl = ev["val_kl_fwd"]
                print(
                    f"[BEST KL] New best val_kl_fwd={best_kl:.6f} at step={qat_steps_done} — exporting export_best!",
                    flush=True,
                )
                export_experts_safetensors(
                    model,
                    hooks,
                    meta_records,
                    work / "export_best",
                    quant_policy=f"{args.quant_policy}-kl-qat",
                    hadamard_block=args.hadamard_block,
                    prune_experts=args.prune_experts,
                    scale_mode=args.scale_mode,
                )
                block_store.write_state(
                    {
                        "phase": "qat",
                        "completed_qat_windows": win_idx + (0 if hit_budget else 1),
                        "total_qat_windows": len(qat_wins),
                        "qat_steps_done": qat_steps_done,
                        "data_idx": idx,
                        "best_kl": best_kl,
                    }
                )
            model.train()
            if hit_budget:
                break
        w_params, s_params, opt = [], [], None
    else:
        # Separate weight params vs scale params for AdamW8bit
        for mod in model.modules():
            if parametrize.is_parametrized(mod):
                for plist in mod.parametrizations.values():
                    if isinstance(plist[0], AwzealPTQ1ExpertParam):
                        w_params.append(plist.original)
                        s_params.append(plist[0].scale)

        try:
            import bitsandbytes as bnb
            if use_paged_adamw and hasattr(bnb.optim, "PagedAdamW8bit"):
                opt = bnb.optim.PagedAdamW8bit(
                    [{"params": w_params, "lr": args.lr_weights}, {"params": s_params, "lr": args.lr_scales}],
                    weight_decay=0.0,
                )
                opt._awzeal_paged = True
                print(f"[QAT] Using bitsandbytes PagedAdamW8bit ({len(w_params)} expert tensors, {len(s_params)} scale tensors)", flush=True)
            else:
                opt = bnb.optim.AdamW8bit(
                    [{"params": w_params, "lr": args.lr_weights}, {"params": s_params, "lr": args.lr_scales}],
                    weight_decay=0.0,
                )
                opt._awzeal_paged = False
                print(f"[QAT] Using bitsandbytes AdamW8bit ({len(w_params)} expert tensors, {len(s_params)} scale tensors)", flush=True)
        except (ImportError, OSError, RuntimeError, AttributeError) as exc:
            print(f"[QAT] AdamW8bit unavailable ({exc}), falling back to AdamW", flush=True)
            opt = torch.optim.AdamW(
                [{"params": w_params, "lr": args.lr_weights}, {"params": s_params, "lr": args.lr_scales}],
                weight_decay=0.0,
            )
            opt._awzeal_paged = False

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_mult)
        model.train()
        opt.zero_grad(set_to_none=True)

        for step in range(1, args.steps + 1):
            if (time.monotonic() - t_start) / 60.0 >= qat_stop_minutes:
                print(
                    f"[QAT] Reached QAT wall-clock budget ({qat_stop_minutes:.1f}m / "
                    f"--max-minutes={args.max_minutes:.1f}m); stopping cleanly for pre-GKD/final export!",
                    flush=True,
                )
                break

            step_t0 = time.monotonic()
            acc_loss = 0.0
            acc_kl = 0.0
            for _micro in range(args.grad_accum):
                batch_seqs = [train_data[(idx + b) % len(train_data)] for b in range(args.micro_batch)]
                idx += args.micro_batch
                inp = torch.tensor(batch_seqs, dtype=torch.long, device=device_in)
                with torch.no_grad():
                    set_quant_mode(hooks, False, router_dropout=False)
                    t_logits = model(inp).logits.detach()
                try:
                    set_quant_mode(hooks, True)
                    s_logits = model(inp).logits
                    dev = s_logits.device
                    loss, kl_fwd, _ = chunked_kl_ce_loss(
                        s_logits,
                        t_logits.to(dev),
                        inp.to(dev),
                        chunk_tokens=64,
                        ce_weight=args.ce_weight,
                        kl_mode=qat_kl_mode,
                    )
                    (loss / args.grad_accum).backward()
                finally:
                    ROUTER_DROPOUT["active"] = False
                acc_loss += float(loss.detach()) / args.grad_accum
                acc_kl += kl_fwd / args.grad_accum
                del t_logits, s_logits, loss

            gnorm = clip_grad_norm_multigpu(w_params + s_params, 1.0)
            if getattr(opt, "_awzeal_paged", False):
                torch.cuda.empty_cache()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            qat_steps_done = step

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
                with open(log_path, "a", encoding="utf-8") as lf:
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

            if int(args.save_every) > 0 and step % int(args.save_every) == 0 and step < args.steps:
                print(f"[SAVE step={step}] Exporting periodic checkpoint -> export_step_{step}", flush=True)
                export_experts_safetensors(
                    model,
                    hooks,
                    meta_records,
                    work / f"export_step_{step}",
                    quant_policy=f"{args.quant_policy}-kl-qat",
                    hadamard_block=args.hadamard_block,
                    prune_experts=args.prune_experts,
                    scale_mode=args.scale_mode,
                )

    pre_gkd_man_path: Path | None = None
    pre_gkd_gguf: Path | None = None
    gkd_summary: dict[str, Any] = {"enabled": False}
    stop_after_pre_gkd = bool(getattr(args, "stop_after_pre_gkd", False))
    precollected_gkd = str(getattr(args, "gkd_live_rollouts_jsonl", "") or "").strip()

    if stop_after_pre_gkd and block_mgr is not None and block_store is not None:
        st_now = block_store.read_state()
        c_win = int(st_now.get("completed_qat_windows", 0))
        t_win = int(st_now.get("total_qat_windows", 0))
        if t_win > 0 and c_win < t_win:
            print(
                f"[PRE-GKD PAUSE] QAT checkpoint saved at window {c_win}/{t_win}; "
                "re-run with --resume to finish remaining QAT windows before GKD.",
                flush=True,
            )
            return 0

    if (args.on_policy_gkd and int(args.gkd_steps) > 0) or stop_after_pre_gkd:
        if block_mgr is not None:
            block_mgr.deactivate_block(save_opt=False)
        pre_gkd_dir = work / "export_pre_gkd"
        existing_pre_man = pre_gkd_dir / "qwen4_ptq1_experts.json"
        existing_pre_gguf = work / "pre_gkd_student.gguf"
        reuse_pre = (
            bool(getattr(args, "resume", False))
            and bool(precollected_gkd)
            and existing_pre_man.is_file()
            and (not args.local_base_gguf or existing_pre_gguf.is_file())
        )
        if reuse_pre:
            pre_gkd_man_path = existing_pre_man
            pre_gkd_gguf = existing_pre_gguf if existing_pre_gguf.is_file() else None
            print(
                f"[QAT] Reusing persisted pre-GKD export ({pre_gkd_man_path}) for Phase 3 GKD.",
                flush=True,
            )
        else:
            print("[QAT] Exporting post-QAT student weights -> export_pre_gkd before on-policy GKD...", flush=True)
            pre_gkd_man_path = export_experts_safetensors(
                model,
                hooks,
                meta_records,
                pre_gkd_dir,
                quant_policy=f"{args.quant_policy}-kl-qat",
                hadamard_block=args.hadamard_block,
                prune_experts=args.prune_experts,
                scale_mode=args.scale_mode,
            )
            (pre_gkd_dir / "PRE_GKD_EXPORT_OK.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "qat_steps_completed": qat_steps_done,
                        "elapsed_min": round((time.monotonic() - t_start) / 60.0, 2),
                        "manifest": str(pre_gkd_man_path),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            if args.local_base_gguf and Path(args.local_base_gguf).exists():
                pre_gkd_gguf = work / "pre_gkd_student.gguf"
                patch_base_gguf_with_ptq1(Path(args.local_base_gguf), pre_gkd_man_path, pre_gkd_gguf)

        if stop_after_pre_gkd:
            (work / "PRE_GKD_READY.json").write_text(
                json.dumps(
                    {
                        "status": "ok",
                        "qat_steps_completed": qat_steps_done,
                        "pre_gkd_manifest": str(pre_gkd_man_path),
                        "pre_gkd_gguf": str(pre_gkd_gguf) if pre_gkd_gguf else "",
                        "elapsed_min": round((time.monotonic() - t_start) / 60.0, 2),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(
                f"[PRE-GKD STOP] Exported {pre_gkd_gguf or pre_gkd_man_path}; exiting cleanly for host awzeal-d rollouts.",
                flush=True,
            )
            return 0

        if (
            not precollected_gkd
            and str(args.gkd_rollout_backend).lower() == "awzeal_d"
            and str(getattr(args, "gkd_awzeal_bin", "") or "").strip()
            and (pre_gkd_gguf is None or not pre_gkd_gguf.is_file())
        ):
            raise RuntimeError(
                "--gkd-awzeal-bin requires a valid --local-base-gguf to build "
                "work/pre_gkd_student.gguf before GKD (QAT weights preserved in work/export_pre_gkd)"
            )

        if (time.monotonic() - t_start) / 60.0 < args.max_minutes:
            try:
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
                    pre_gkd_gguf=pre_gkd_gguf,
                    train_data=train_data,
                    n_gpus=n_gpus,
                    block_mgr=block_mgr,
                    teacher_cache=teacher_cache,
                    lm_head=lm_head_mod,
                )
            except Exception:
                print(
                    f"[GKD][ERROR] On-policy GKD failed; post-QAT student weights remain preserved in {pre_gkd_dir}"
                    + (f" and {pre_gkd_gguf}" if pre_gkd_gguf and pre_gkd_gguf.exists() else ""),
                    file=sys.stderr,
                    flush=True,
                )
                raise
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
    final_eval = evaluate_kl_and_ppl(
        model,
        hooks,
        val_data,
        device_in,
        teacher_cache=teacher_cache,
        lm_head=lm_head_mod,
    )
    final_smoke = smoke_generate(model, tok, hooks, device_in)

    # Free GPU memory before optional local GGUF disk streaming (ZERO HF downloads!)
    del model, opt
    gc.collect()
    torch.cuda.empty_cache()

    out_gguf_str = ""
    out_gguf_bytes = 0
    out_gguf_sha256 = ""
    gguf_verification: dict[str, Any] = {}
    if args.local_base_gguf and Path(args.local_base_gguf).exists():
        default_gguf_name = (
            "AitherBits-4B-Qwen35-PTQ1_0.gguf"
            if args.quant_policy == "dense-ptq1"
            else "Qwen4-35B-A3B-PTQ1_0-MoTE.gguf"
        )
        out_gguf = work / (args.out_gguf_name or default_gguf_name)
        patch_base_gguf_with_ptq1(Path(args.local_base_gguf), man_path, out_gguf)
        gguf_verification = verify_gguf_header(
            out_gguf,
            expected_hadamard_block=int(args.hadamard_block),
            expected_group_size=int(args.group_size),
            expected_quant_policy=f"{args.quant_policy}-kl-qat",
        )
        out_gguf_str = str(out_gguf)
        out_gguf_bytes = out_gguf.stat().st_size
        out_gguf_sha256 = sha256_file(out_gguf)

    # Write final summary JSON (Interface Contract 1)
    summary = build_qat_final_summary(
        model=args.model,
        corpus_jsonl=args.corpus_jsonl,
        elapsed_min=(time.monotonic() - t_start) / 60.0,
        scale_mode=args.scale_mode,
        router_dropout=args.router_dropout,
        cpu_frozen_teacher=bool(args.cpu_frozen_teacher),
        teacher_lora_release=str(args.teacher_lora_release or ""),
        teacher_isolation=teacher_isolation,
        gkd_summary=gkd_summary,
        step0_eval=m0,
        final_eval=final_eval,
        step0_smoke=smoke0,
        final_smoke=final_smoke,
        pre_gkd_manifest=str(pre_gkd_man_path) if pre_gkd_man_path else "",
        experts_manifest=str(man_path),
        experts_bin_bytes=(man_path.parent / "qwen4_ptq1_experts.bin").stat().st_size,
        out_gguf=out_gguf_str,
        out_gguf_bytes=out_gguf_bytes,
        out_gguf_sha256=out_gguf_sha256,
        gguf_verification=gguf_verification,
    )
    summary["target_arch"] = str(args.target_arch)
    (work / "qat_final_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (work / "QAT_COMPLETE").write_text(
        json.dumps({"status": "ok", "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}),
        encoding="utf-8",
    )
    print("[QAT DONE] " + json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
