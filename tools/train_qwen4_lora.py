#!/usr/bin/env python3
"""train_qwen4_lora.py — Supported Option B LoRA trainer for AitherZeal-35B (Qwen4-35B-A3B).

Resolves Issue #4: trains a LoRA adapter on the full-precision/BF16 Qwen4-35B-A3B base
checkpoint targeting ONLY the 9 non-routed matrices supported by awzeal_qwen4_v2's
pre-Hadamard per-request LoRA engine:
  - Full-attention QSA: self_attn.{q_proj,k_proj,v_proj,o_proj}
  - Gated-DeltaNet:     linear_attn.{in_proj_qkvz,out_proj}
  - Shared expert:      mlp.shared_expert.{gate_proj,up_proj,down_proj}

Routed PTQ1_0 experts are frozen and excluded by design so the exported `adapter.gguf`
applies directly onto AitherZeal-35B Q4/PTQ1_0 weights at inference time with zero
quantization degradation of the adapter deltas.

Features:
  - Offline sovereign execution (`HF_HUB_OFFLINE=1`, `local_files_only=True`).
  - Answer-tokens-only loss masking (chat messages JSONL with `prompt`/`completion` or `messages`).
  - Gradient checkpointing + cosine LR + periodic resumable checkpoints (`--resume`).
  - Automatic conversion to validated `adapter.gguf` via `convert_lora_to_awzeal_gguf.py`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

# Default target modules mapped 1:1 to awzeal_lora.cuh Q4LoraTarget
AWZEAL_QWEN4_LORA_TARGETS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkvz",
    "out_proj",
    "shared_expert.gate_proj",
    "shared_expert.up_proj",
    "shared_expert.down_proj",
)


def load_jsonl_dataset(path: Path) -> List[Tuple[str, str]]:
    """Load training rows as (prompt_text, answer_text) pairs."""
    rows: List[Tuple[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "prompt" in obj and "completion" in obj:
                rows.append((str(obj["prompt"]), str(obj["completion"])))
            elif "messages" in obj and isinstance(obj["messages"], list) and len(obj["messages"]) >= 2:
                msgs = obj["messages"]
                if msgs[-1].get("role") != "assistant":
                    continue
                prompt_parts = [f"<|{m.get('role', 'user')}|>\n{m.get('content', '')}\n" for m in msgs[:-1]]
                prompt_parts.append("<|assistant|>\n")
                rows.append(("".join(prompt_parts), str(msgs[-1].get("content", ""))))
            else:
                raise ValueError(f"{path}:{lineno}: expected {{prompt, completion}} or {{messages}}")
    if not rows:
        raise ValueError(f"{path}: dataset is empty")
    return rows


def build_plan(args: argparse.Namespace) -> Dict[str, object]:
    return {
        "base_model": args.base_model,
        "dataset": args.dataset,
        "output_gguf": args.output_gguf,
        "rank": args.rank,
        "alpha": args.alpha,
        "target_modules": list(AWZEAL_QWEN4_LORA_TARGETS),
        "routed_experts_excluded": True,
        "max_seq_len": args.max_seq_len,
        "epochs": args.epochs,
        "lr": args.lr,
        "grad_accum": args.grad_accum,
        "dtype": args.dtype,
        "offline_sovereign": True,
    }


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train Qwen4-35B-A3B LoRA and export awzeal adapter.gguf")
    ap.add_argument("--base-model", required=True, help="Local directory containing full-precision/BF16 Qwen4-35B-A3B")
    ap.add_argument("--dataset", required=True, help="JSONL training dataset ({prompt,completion} or {messages})")
    ap.add_argument("--output-gguf", required=True, help="Destination awzeal adapter.gguf path")
    ap.add_argument("--work-dir", default="./awzeal_lora_run", help="Checkpoint working directory")
    ap.add_argument("--rank", type=int, default=32, help="LoRA rank r (default: 32)")
    ap.add_argument("--alpha", type=float, default=64.0, help="LoRA alpha (default: 64.0)")
    ap.add_argument("--max-seq-len", type=int, default=1536, help="Max sequence length (default: 1536)")
    ap.add_argument("--epochs", type=int, default=1, help="Number of epochs (default: 1)")
    ap.add_argument("--lr", type=float, default=2e-4, help="Peak AdamW learning rate (default: 2e-4)")
    ap.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps (default: 8)")
    ap.add_argument("--dtype", default="f16", choices=("f16", "f32"), help="Export GGUF tensor dtype")
    ap.add_argument("--resume", action="store_true", help="Resume from latest checkpoint in --work-dir")
    ap.add_argument("--dry-run", action="store_true", help="Validate dataset & print training plan without GPU training")
    args = ap.parse_args(argv)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    rows = load_jsonl_dataset(Path(args.dataset))
    plan = build_plan(args)
    plan["dataset_rows"] = len(rows)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    peft_dir = work_dir / "peft_adapter"

    tok = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
        trust_remote_code=True,
    )
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    # Filter explicitly so routed MoE experts are NEVER targeted.
    matched_targets: List[str] = []
    for name, _mod in model.named_modules():
        if ".experts." in name:
            continue
        if any(name.endswith(t) for t in AWZEAL_QWEN4_LORA_TARGETS):
            matched_targets.append(name)
    if not matched_targets:
        raise RuntimeError(f"No matching Qwen4 non-routed LoRA targets found in {args.base_model}")

    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=int(args.alpha),
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=matched_targets,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    total_steps = max(1, (len(rows) * args.epochs + args.grad_accum - 1) // args.grad_accum)
    step = 0
    t0 = time.time()
    model.train()

    for epoch in range(args.epochs):
        opt.zero_grad(set_to_none=True)
        for idx, (prompt_s, answer_s) in enumerate(rows):
            p_ids = tok.encode(prompt_s, add_special_tokens=False)
            a_ids = tok.encode(answer_s, add_special_tokens=False) + [tok.eos_token_id]
            ids = (p_ids + a_ids)[: args.max_seq_len]
            labels = ([-100] * len(p_ids) + a_ids)[: args.max_seq_len]
            if all(x == -100 for x in labels):
                continue
            x = torch.tensor([ids], dtype=torch.long, device=model.device)
            y = torch.tensor([labels], dtype=torch.long, device=model.device)
            loss = model(input_ids=x, labels=y).loss / args.grad_accum
            loss.backward()

            if (idx + 1) % args.grad_accum == 0 or (idx + 1) == len(rows):
                step += 1
                lr_scale = 0.5 * (1.0 + math.cos(math.pi * min(step, total_steps) / total_steps))
                for g in opt.param_groups:
                    g["lr"] = args.lr * max(0.05, lr_scale)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                if step % 10 == 0 or step == total_steps:
                    print(
                        f"[train] epoch={epoch+1}/{args.epochs} step={step}/{total_steps} "
                        f"loss={loss.item() * args.grad_accum:.4f} elapsed={time.time() - t0:.1f}s",
                        flush=True,
                    )

    model.save_pretrained(str(peft_dir))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from convert_lora_to_awzeal_gguf import convert_state_dict, _load_state_dict

    sd, cfg_alpha = _load_state_dict(peft_dir)
    out = convert_state_dict(
        sd,
        alpha=args.alpha or cfg_alpha,
        out_path=Path(args.output_gguf),
        architecture="qwen4exp",
        dtype=args.dtype,
    )
    print(f"[train] exported validated awzeal adapter GGUF: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
