# Training & Serving Per-Request LoRA Adapters for AitherZeal-35B (`awzeal-core` v1.2)

`awzeal_qwen4_v2` serves multiple specialized LoRA adapters on **one loaded AitherZeal-35B weight copy** (~9.5 GB VRAM) with zero second-model VRAM overhead and strict `scale=0` default isolation.

## 1. Supported Targets (Pre-Hadamard, Unrotated Input Basis)

All deltas are applied as `y += (alpha / r) * scale * B * (A * x)` directly on the unrotated projection input `x` (before any Hadamard FWHT rotation):

| Target ID | GGUF Tensor Prefix (`blk.N.<target>`) | Layers | Dimensions (`in → out`) |
|---:|---|---|---|
| `0` | `attn_q` | QSA full-attention (10 layers) | `2048 → 8192` |
| `1` | `attn_k` | QSA full-attention (10 layers) | `2048 → 512` |
| `2` | `attn_v` | QSA full-attention (10 layers) | `2048 → 512` |
| `3` | `attn_output` | QSA full-attention (10 layers) | `4096 → 2048` |
| `4` | `ssm_qkv_gate` (alias `attn_qkv_gate`) | Gated-DeltaNet (30 layers) | `2048 → 12288` |
| `5` | `ssm_out` | Gated-DeltaNet (30 layers) | `4096 → 2048` |
| `6` | `ffn_gate_shexp` | Shared expert (40 layers) | `2048 → 512` |
| `7` | `ffn_up_shexp` | Shared expert (40 layers) | `2048 → 512` |
| `8` | `ffn_down_shexp` | Shared expert (40 layers, `d_sh_gate`-scaled) | `512 → 2048` |

> **Routed PTQ1_0 experts (`ffn_{gate,up,down}_exps`) are deliberately excluded.** A low-rank merged delta cannot be retained accurately at 1.75 bits across 256 routed experts, and `awzeal_lora_gguf.py` / `convert_lora_to_awzeal_gguf.py` fail closed if any routed-expert tensor is present.

## 2. Option B Training Path (Full-Precision / BF16 Base → `adapter.gguf`)

Train offline on your local Qwen4-35B-A3B checkpoint with answer-tokens-only loss masking:

```bash
python3 tools/train_qwen4_lora.py \
  --base-model /path/to/Qwen4-35B-A3B-bf16 \
  --dataset ./rows.jsonl \
  --output-gguf ./aionyn-qwen4.adapter.gguf \
  --rank 32 --alpha 64 --max-seq-len 1536 --epochs 1 --dtype f16
```

Or convert an existing HuggingFace PEFT LoRA directory (`adapter_config.json` + `adapter_model.safetensors`):

```bash
python3 tools/convert_lora_to_awzeal_gguf.py \
  --input ./peft_lora_dir \
  --output ./aionyn-qwen4.adapter.gguf \
  --arch qwen4exp --dtype f16 --validate-qwen4-dims
```

## 3. Serving Per-Request Adapters & Parity Probes

Start `awzeal_qwen4_v2_serve.py` with `--lora`:

```bash
python3 python/awzeal_qwen4_v2_serve.py \
  --model AitherZeal-35B-v3-PTQ1_0-MoTE.gguf \
  --lora ./aionyn-qwen4.adapter.gguf \
  --lora-init-without-apply
```

- **Default scale is ALWAYS `0.0`** — requests omitting `"lora"` receive bit-identical base logits (`max_diff == 0.0`).
- **Admin routes:**
  - `GET /lora-adapters` — lists loaded adapters (`id`, `path`, `alpha`, `rank`, `n_tensors`, `default_scale`).
  - `POST /lora-adapters` — updates default scale (`[{"id": 0, "scale": 0.0}]`).
- **Per-request override:** include `"lora": [{"id": 0, "scale": 1.0}]` on `/v1/chat/completions` or `/v1/completions`.
- **Prefix-KV cache safety:** requests with any non-zero LoRA scale bypass the shared base Prefix-KV cache (`AWZEAL_PREFIX_KV=1`) so cached base KV/DeltaNet snapshots are never polluted.
- **Logprob parity probe:** pass `"logprobs": true, "top_logprobs": 5` on `/v1/chat/completions` or `/v1/completions` (supports `"echo": true` for per-position prompt top-k logprobs).
