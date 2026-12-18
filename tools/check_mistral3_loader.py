#!/usr/bin/env python3
"""check_mistral3_loader.py — Mistral 3 (AitherCore-14B) loader readiness & scaling checker for awzeal-core.

Validates Hugging Face `config.json` / `params.json` geometry for dense Mistral 3 checkpoints
(e.g. `mistralai/Ministral-3-14B-Base-2512`), verifies H_128 alignment, computes `llama_4_scaling`
+ YaRN parameters, estimates `PTQ1_0` / `Hadamard-PTQ2_A32` VRAM footprints, and checks which
`awzeal-core` seams are present vs remaining for full end-to-end `mistral3` GGUF serving.
"""
from __future__ import annotations

import argparse
import json
import math
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent


def llama4_attn_scale(pos: int, orig_max_pos: int = 16384, beta: float = 0.1) -> float:
    if orig_max_pos <= 0 or beta <= 0.0 or pos < orig_max_pos:
        return 1.0
    bucket = pos // orig_max_pos
    return 1.0 + beta * math.log(1.0 + float(bucket))


def yarn_inv_freq(
    pair_idx: int,
    head_dim: int = 128,
    rope_theta: float = 1_000_000_000.0,
    orig_max_pos: int = 16384,
    yarn_factor: float = 16.0,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> float:
    base_inv = 1.0 / (rope_theta ** ((2.0 * pair_idx) / head_dim))
    if yarn_factor <= 1.0:
        return base_inv
    two_pi = 2.0 * math.pi
    low = math.floor((head_dim * math.log(orig_max_pos / (beta_fast * two_pi))) / (2.0 * math.log(rope_theta)))
    high = math.ceil((head_dim * math.log(orig_max_pos / (beta_slow * two_pi))) / (2.0 * math.log(rope_theta)))
    low = max(0.0, float(low))
    high = min(float(head_dim // 2 - 1), float(high))
    if high <= low:
        high = low + 0.001
    linear = min(1.0, max(0.0, (float(pair_idx) - low) / (high - low)))
    extrap_weight = 1.0 - linear
    interp_inv = base_inv / yarn_factor
    return interp_inv * (1.0 - extrap_weight) + base_inv * extrap_weight


def estimate_mistral3_footprints_gib(cfg: dict[str, Any]) -> dict[str, Any]:
    tc = cfg.get("text_config", cfg) if isinstance(cfg, dict) else {}
    dim = int(tc.get("hidden_size") or cfg.get("dim") or 5120)
    inter = int(tc.get("intermediate_size") or cfg.get("hidden_dim") or 16384)
    n_layers = int(tc.get("num_hidden_layers") or cfg.get("n_layers") or 40)
    n_heads = int(tc.get("num_attention_heads") or cfg.get("n_heads") or 32)
    n_kv = int(tc.get("num_key_value_heads") or cfg.get("n_kv_heads") or 8)
    head_dim = int(tc.get("head_dim") or cfg.get("head_dim") or (dim // max(n_heads, 1)))
    vocab = int(tc.get("vocab_size") or cfg.get("vocab_size") or 131072)

    q_params = dim * (n_heads * head_dim)
    kv_params = 2 * dim * (n_kv * head_dim)
    o_params = (n_heads * head_dim) * dim
    mlp_params = 3 * dim * inter
    layer_linear_params = n_layers * (q_params + kv_params + o_params + mlp_params)
    emb_and_head_params = 2 * vocab * dim  # untied embed_tokens + lm_head

    # PTQ1_0: 1.75 bpw on dense linear layers + Q6_K (6.56 bpw) on embed/lm_head
    ptq1_bytes = int(layer_linear_params * (1.75 / 8.0) + emb_and_head_params * (6.5625 / 8.0))
    # Hadamard PTQ2_A32: 2.25 bpw on dense linear layers + Q6_K on embed/lm_head
    ptq2_a32_bytes = int(layer_linear_params * (2.25 / 8.0) + emb_and_head_params * (6.5625 / 8.0))
    bf16_bytes = int((layer_linear_params + emb_and_head_params) * 2)

    return {
        "dim": dim,
        "intermediate_size": inter,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv,
        "head_dim": head_dim,
        "vocab_size": vocab,
        "h128_compatible": (dim % 128 == 0) and (inter % 128 == 0) and (head_dim % 128 == 0),
        "text_params_b": round((layer_linear_params + emb_and_head_params) / 1e9, 3),
        "bf16_gib": round(bf16_bytes / (1024**3), 2),
        "ptq1_0_gib": round(ptq1_bytes / (1024**3), 2),
        "hadamard_ptq2_a32_gib": round(ptq2_a32_bytes / (1024**3), 2),
        "fits_8gb_gpu_ptq1": (ptq1_bytes / (1024**3)) <= 6.5,
        "fits_12gb_laptop_ptq2_a32": (ptq2_a32_bytes / (1024**3)) <= 9.5,
    }


def check_awzeal_core_seams(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    cpu_hdr = repo_root / "src" / "cpu" / "awzeal_mistral3_scaling.h"
    cuda_hdr = repo_root / "src" / "cuda" / "awzeal_mistral3_scaling.cuh"
    bonsai_c = repo_root / "src" / "portable" / "bonsai.c"
    engine_rs = repo_root / "rust" / "awzeal-d" / "crates" / "zeal-ffi" / "src" / "engine.rs"

    bonsai_text = bonsai_c.read_text(encoding="utf-8", errors="ignore") if bonsai_c.is_file() else ""
    bonsai_has_dense_gqa = "qwen3" in bonsai_text
    bonsai_has_mistral3 = '"mistral3"' in bonsai_text and "TYPE_PTQ2_A32" in bonsai_text and "bz_lora_register" in bonsai_text
    cuda_fwd = repo_root / "src" / "cuda" / "awzeal_gpu_fwd.cu"
    cuda_fwd_text = cuda_fwd.read_text(encoding="utf-8", errors="ignore") if cuda_fwd.is_file() else ""
    cuda_has_mistral3 = "awzeal_llama4_attn_scale_dev" in cuda_fwd_text and "awzeal_cuda_lora_register" in cuda_fwd_text
    engine_rs_text = engine_rs.read_text(encoding="utf-8", errors="ignore") if engine_rs.is_file() else ""
    engine_rs_has_mistral3 = '"mistral3"' in engine_rs_text

    remaining: list[str] = []
    if not bonsai_has_mistral3:
        remaining.append(
            'Add general.architecture == "mistral3" dense GQA + PTQ2_A32 + LoRA in src/portable/bonsai.c'
        )
    if not cuda_has_mistral3:
        remaining.append(
            'Wire awzeal_llama4_attn_scale_dev + PTQ2_A32 + Q6_K + GPU LoRA in src/cuda/awzeal_gpu_fwd.cu'
        )

    return {
        "cpu_scaling_header_present": cpu_hdr.is_file(),
        "cuda_scaling_kernel_present": cuda_hdr.is_file(),
        "portable_dense_gqa_base_present": bonsai_has_dense_gqa,
        "bonsai_mistral3_native_present": bonsai_has_mistral3,
        "cuda_mistral3_native_present": cuda_has_mistral3,
        "zeal_ffi_mistral3_dispatch_present": engine_rs_has_mistral3,
        "remaining_loader_steps": remaining,
    }


def inspect_hf_mistral3(repo_id: str) -> dict[str, Any]:
    with urllib.request.urlopen(f"https://huggingface.co/{repo_id}/resolve/main/config.json", timeout=20) as r:
        cfg = json.load(r)
    qcfg = cfg.get("quantization_config")
    return {
        "repo_id": repo_id,
        "model_type": cfg.get("model_type"),
        "architectures": cfg.get("architectures"),
        "clean_bf16_training_base": qcfg is None,
        "quantization_config": qcfg,
        "footprints": estimate_mistral3_footprints_gib(cfg),
        "llama4_scale_samples": {
            "pos_0": round(llama4_attn_scale(0), 6),
            "pos_16383": round(llama4_attn_scale(16383), 6),
            "pos_16384": round(llama4_attn_scale(16384), 6),
            "pos_65536": round(llama4_attn_scale(65536), 6),
            "pos_262144": round(llama4_attn_scale(262144), 6),
        },
        "awzeal_core_seams": check_awzeal_core_seams(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check Mistral 3 (AitherCore-14B) loader readiness in awzeal-core.")
    ap.add_argument("--hf", default="mistralai/Ministral-3-14B-Base-2512", help="HF repo ID to inspect")
    args = ap.parse_args(argv)
    print(json.dumps(inspect_hf_mistral3(args.hf), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
