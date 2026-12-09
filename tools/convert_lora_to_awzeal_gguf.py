#!/usr/bin/env python3
"""convert_lora_to_awzeal_gguf.py — Convert HuggingFace PEFT / PyTorch LoRA adapters to awzeal adapter.gguf.

Resolves Issue #4 (Option B converter): takes a standard PEFT LoRA output directory
(`adapter_config.json` + `adapter_model.safetensors` or `adapter_model.bin` / `.pt`),
maps Qwen4-35B-A3B (and Qwen3) module paths to canonical awzeal `blk.N.<target>.weight.lora_{a,b}`
tensors, rejects routed PTQ1_0 experts, and writes a validated GGUF v3 adapter file.

Usage:
    python3 tools/convert_lora_to_awzeal_gguf.py \\
        --input ./my_peft_lora_dir \\
        --output ./aionyn-qwen4.adapter.gguf \\
        --arch qwen4exp --dtype f16
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from awzeal_lora_gguf import LORA_TARGET_IDS, load_lora_gguf, write_lora_gguf  # noqa: E402

# Map HuggingFace / PyTorch Qwen4-35B-A3B & Qwen3 projection names -> awzeal GGUF targets.
_HF_TO_AWZEAL_TARGET: Dict[str, str] = {
    # Full-attention QSA / Qwen3 attention projections
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    # Gated-DeltaNet linear-attention projections
    "linear_attn.in_proj_qkvz": "ssm_qkv_gate",
    "linear_attn.qkvz_proj": "ssm_qkv_gate",
    "linear_attn.in_proj": "ssm_qkv_gate",
    "linear_attn.out_proj": "ssm_out",
    "ssm.qkv_gate": "ssm_qkv_gate",
    "ssm.out_proj": "ssm_out",
    # Shared expert projections
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp",
    "mlp.shared_expert.up_proj": "ffn_up_shexp",
    "mlp.shared_expert.down_proj": "ffn_down_shexp",
    "mlp.shared_experts.gate_proj": "ffn_gate_shexp",
    "mlp.shared_experts.up_proj": "ffn_up_shexp",
    "mlp.shared_experts.down_proj": "ffn_down_shexp",
}

_LAYER_KEY_RE = re.compile(
    r"(?:^|\.)layers\.(?P<layer>\d+)\.(?P<mod>.+?)\.lora_(?P<side>[AB])(?:\.[^.]+)?\.weight$"
)
_ROUTED_HF_RE = re.compile(r"\.experts\.\d+\.")


def _load_state_dict(input_path: Path) -> Tuple[Dict[str, np.ndarray], float]:
    alpha = 0.0
    if input_path.is_dir():
        cfg_path = input_path / "adapter_config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            alpha = float(cfg.get("lora_alpha", 0.0))
        st_path = input_path / "adapter_model.safetensors"
        bin_path = input_path / "adapter_model.bin"
        if st_path.is_file():
            weight_path = st_path
        elif bin_path.is_file():
            weight_path = bin_path
        else:
            raise FileNotFoundError(f"No adapter_model.safetensors or adapter_model.bin in {input_path}")
    else:
        weight_path = input_path

    if weight_path.suffix == ".safetensors":
        from safetensors.numpy import load_file

        sd = {k: np.asarray(v, dtype=np.float32) for k, v in load_file(str(weight_path)).items()}
        return sd, alpha

    if weight_path.suffix == ".npz":
        z = np.load(str(weight_path))
        return {k: np.asarray(z[k], dtype=np.float32) for k in z.files}, alpha

    import torch

    raw = torch.load(str(weight_path), map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and "state_dict" in raw:
        raw = raw["state_dict"]
    return {k: v.detach().cpu().float().numpy() for k, v in raw.items() if hasattr(v, "numpy")}, alpha


def convert_state_dict(
    sd: Dict[str, np.ndarray],
    *,
    alpha: float,
    out_path: Path,
    architecture: str = "qwen4exp",
    dtype: str = "f16",
    validate_qwen4_dims: bool = False,
) -> Path:
    grouped: Dict[Tuple[int, str], Dict[str, np.ndarray]] = {}
    for key, arr in sd.items():
        if _ROUTED_HF_RE.search(key):
            raise ValueError(
                f"Refusing routed MoE expert LoRA tensor {key!r}: awzeal PTQ1_0 routed experts "
                f"cannot be merged at 1.75 bits. Restrict target_modules to attention, GDN, and shared expert."
            )
        m = _LAYER_KEY_RE.search(key)
        if not m:
            continue
        layer = int(m.group("layer"))
        mod = m.group("mod")
        side = m.group("side").lower()
        target = _HF_TO_AWZEAL_TARGET.get(mod)
        if target is None:
            if mod in LORA_TARGET_IDS:
                target = mod
            else:
                raise ValueError(
                    f"Unsupported module {mod!r} in {key!r}. Supported: {sorted(_HF_TO_AWZEAL_TARGET)}"
                )
        grouped.setdefault((layer, target), {})[side] = np.asarray(arr, dtype=np.float32)

    if not grouped:
        raise ValueError("No LoRA A/B tensor pairs found in checkpoint")

    pairs: List[Tuple[int, str, np.ndarray, np.ndarray]] = []
    inferred_rank = 0
    for (layer, target), ab in sorted(grouped.items()):
        if "a" not in ab or "b" not in ab:
            raise ValueError(f"Incomplete LoRA pair for layer {layer} {target}")
        a_mat, b_mat = ab["a"], ab["b"]
        inferred_rank = inferred_rank or int(a_mat.shape[0])
        pairs.append((layer, target, a_mat, b_mat))

    eff_alpha = alpha if alpha > 0 else float(inferred_rank)
    written = write_lora_gguf(
        out_path,
        pairs,
        alpha=eff_alpha,
        architecture=architecture,
        dtype=dtype,
        extra_metadata={"general.name": out_path.stem},
    )
    # Round-trip self-check
    loaded = load_lora_gguf(written, validate_qwen4_dims=validate_qwen4_dims)
    if len(loaded.pairs) != len(pairs):
        raise RuntimeError(f"Round-trip mismatch: wrote {len(pairs)} pairs, read {len(loaded.pairs)}")
    return written


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Convert PEFT/PyTorch LoRA to awzeal adapter.gguf")
    ap.add_argument("--input", required=True, help="PEFT adapter directory or .safetensors/.pt/.npz file")
    ap.add_argument("--output", required=True, help="Output adapter.gguf path")
    ap.add_argument("--alpha", type=float, default=0.0, help="Override lora_alpha (default: read adapter_config.json)")
    ap.add_argument("--arch", default="qwen4exp", help="GGUF general.architecture (default: qwen4exp)")
    ap.add_argument("--dtype", default="f16", choices=("f16", "f32"), help="Output tensor dtype")
    ap.add_argument("--validate-qwen4-dims", action="store_true", help="Enforce exact Qwen4-35B-A3B dims")
    args = ap.parse_args(argv)

    sd, cfg_alpha = _load_state_dict(Path(args.input))
    alpha = args.alpha if args.alpha > 0 else cfg_alpha
    out = convert_state_dict(
        sd,
        alpha=alpha,
        out_path=Path(args.output),
        architecture=args.arch,
        dtype=args.dtype,
        validate_qwen4_dims=args.validate_qwen4_dims,
    )
    loaded = load_lora_gguf(out)
    print(
        f"[awzeal-lora-convert] wrote {out} ({out.stat().st_size} bytes): "
        f"arch={loaded.architecture} rank={loaded.rank} alpha={loaded.alpha} pairs={len(loaded.pairs)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
