# awzeal-core

**Zero-PyTorch, zero-`llama.cpp`, minimal-TCB C/CUDA inference core (~516 KB of source, ~5.0 MB compiled across LLM + Vision + Embeddings + Whisper).**

`awzeal-core` is the open-source (Apache-2.0) bare-metal inference kernel underneath **AitherOS / awnix / awdk / awsh** — engineered to eliminate multi-gigabyte container bloat, duplicate CUDA contexts, per-token host logits copies, and long-context serial-barrier attention cliffs on workstation GPUs, unified-memory ARM64 systems, and 3D V-Cache CPUs.

---

## Architecture Highlights

1. **Zero-libc Portable C Core (`src/portable/bonsai.c`, `~111 KB`):** Supports Qwen3.5 / Ternary Bonsai 2 (`PTQ1_0`, `PQ2_0`, `Q2_0`, `Q1_0`) and Qwen3 dense GGUF models with caller-supplied memory arenas and zero external framework dependencies.
2. **1.58-Bit Hadamarized TurboQuant KV Cache + Zero-Inner-`__syncthreads()` Split-K FlashDecoding (`src/cuda/awzeal_batch.cu`, `src/cuda/awzeal_gpu_fwd.cu`):**
   - Applies block-uniform Fast Walsh-Hadamard Transform (`d_fwht_256_safe`) before quantizing K/V to 1.58-bit ternary (`66 B`/head vs `512 B` FP16 = **`7.76×` compression**; `256K` 27B KV fits in `2.06 GiB`).
   - Evaluates long contexts via a `16-split × 8-warp` Split-K FlashDecoding kernel (`k_gqa_attn_split_b` + `k_gqa_attn_merge_b`) with strictly warp-local online softmax and zero inner-loop `__syncthreads()` barriers (`EXACT_PARITY=True` at `temp=0`).
3. **Bucketed 1-Launch Full-Batch CUDA Graphs (`B ∈ {1, 2, 4, 8}`) + On-GPU Sampling:**
   - Captures the entire multi-slot decode pass into bucketed CUDA Graphs (1 `cudaGraphLaunch` per decode step for all `B` concurrent slots).
   - Keeps logits device-resident: 4-byte GPU argmax for greedy decoding and on-GPU `k_apply_penalties` → `k_vocab_max_stage1/2` → `k_collect_cands` for stochastic sampling (**0 per-token D2H logits copies**).
4. **Fused Blackwell FP16 TensorCore Prefill & Register-Resident Gated DeltaNet Chunking:**
   - Coalesced 1-warp-per-128-element ternary-to-FP16 tile dequantization (`k_dequant_to_f16`) feeding `T=128` cuBLAS TensorCore GEMMs paired with register-resident `k_deltanet_chunk` (`128×` fewer launches and DRAM state round-trips).
5. **Zero-Copy Unified Memory (`awzeal_cuda_load_unified`):** Maps weights directly via unified pointers on integrated ARM64 GPUs (e.g. NVIDIA GB10 / DGX Spark) without duplicating host and device weight buffers.
6. **Co-Resident Single-Context Multimodal & On-GPU MRL-64 Semantic KV Scoring:**
   - `src/cuda/awzeal_mmproj.cu`: Q8_0 resident ViT projector (`~595 MiB`) using `O(N)` online-softmax tiled FlashAttention (`k_vit_flash_attn`, `~9 KB` shared memory, `0 B` `N×N` scratch).
   - `src/cuda/awzeal_embed.cu`: Co-resident Q8_0 MRL embedder + on-GPU FP16 MRL-64 KV block scorer (`k_score_mrl64_fp16`, `11.14 µs` `B=1` / `19.97 µs` at `N=10,000, B=16` = `8,012.8M blocks/s`).
   - `src/cuda/awzeal_whisper.cu`: Co-resident Whisper STT sharing the same CUDA context (evicts to `0 MiB` VRAM when idle).

---

## Live-Measured Benchmarks (`batch=1` Paired With Swarm Throughput)

| Workload & Hardware | Exact On-Disk Weights | Baseline (`llama.cpp` / Stock) | **`awzeal-core` (Live)** | Delta |
|---|---|---|---|---|
| **27B @ 256K ctx (`B=1`)** · DGX Spark GB10 (`sm_121`) | `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` (`8,329,709,920 B`) | `11.34 tok/s` · `18.1 GiB` RAM · `~8,000 ms` load | **`20.42 tok/s`** · **`8.54 GiB`** zero-copy · **`39.2 ms`** load | **`1.80×` faster · `-9.56 GiB` RAM** |
| **27B Native CUDA Vision E2E** · RTX 5090 (`sm_120`) | `27B-PQ2_0` + `mmproj-Q8_0.gguf` (`629,246,976 B`) | `22,923 ms` E2E · `10.94 tok/s` `B=1` · ~`21–22 GiB` VRAM | **`433.2 ms`** E2E · **`70.74 tok/s`** `B=1` · **`~595 MiB`** ViT | **`53×` lower latency · `~11–12 GiB` VRAM freed** |
| **27B Split-K FlashDecoding (`4k–8k+` ctx)** · RTX 5090 | `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` | `13.8 tok/s` `B=1` (serial barrier cliff) | **`50–69 tok/s`** `B=1` (`EXACT_PARITY=True` at `temp=0`) | **`3.6×–5.0×` at long context** |
| **27B TensorCore Chunked Prefill (`T=128`)** · 5090 / Spark | `Ternary-Bonsai-2.5-27B-PQ2_0.gguf` | `~22–40 tok/s` sequential | **`492.6 tok/s`** (5090) · **`161.4 tok/s`** (Spark) | **`12.3×` (5090) · `7.3×` (Spark)** |
| **4B 8-Way Swarm (`8 × 65K = 524K` ctx)** · RTX 5090 | `Ternary-Bonsai-2-4B-PTQ1_0.gguf` (`906 MB`) | `~24 GiB` FP16 | **`100.97 tok/s`** `B=1` (`173.55` peak) · **`265.39–344.50 tok/s`** `B=8` in **`3.62 GiB`** | **`6.6×` less VRAM** |
| **On-GPU MRL-64 KV Scorer** · RTX 5090 | `aither-omni-embed` (`0.6B Q8_0`, `639 MB`) | Blind LRU / network hop | **`11.14 µs`** `B=1` · **`19.97 µs`** `N=10,000, B=16` (`8,012.8M blk/s`) | Microsecond semantic scoring |
| **Where `llama.cpp` still leads today** | `Ternary-Bonsai-2-4B-PTQ1_0.gguf` on RTX 5090 (`B=1` peak) | `337.56 tok/s` (`2.60 GiB` VRAM) | `173.55 tok/s` (`1.16 GiB` VRAM) | `llama.cpp` faster on 4B `B=1`; `awzeal` `2.2×` lighter + faster at `256K` / multi-slot / vision |

---

## Build & Verify in 2 Commands

### Requirements
- Linux x86-64 or ARM64, `gcc` (or `clang`), and CUDA Toolkit (`nvcc` + `libcublas`) for GPU kernels.
- Set `CUDA_ARCH` for your GPU (`sm_89` Ada / RTX 40xx, `sm_90` Hopper, `sm_120` Blackwell RTX 5090, `sm_121` DGX Spark GB10).

```bash
# 1. Build CPU core + CUDA kernels + standalone benchmark CLI
make all CUDA_ARCH=sm_120

# 2. Run live batch=1 + B=4 CUDA Graph benchmark on any Bonsai/Qwen3.5 GGUF
./build/awzeal-bench \
  --model /path/to/Ternary-Bonsai-2-4B-PTQ1_0.gguf \
  --ctx 4096 --max-tokens 64 --batch 4
```

CPU-only build (zero CUDA required):
```bash
make cpu
./build/awzeal-bench --cpu --threads 4 --model /path/to/Ternary-Bonsai-2-4B-PTQ1_0.gguf
```

---

## Ecosystem & Licensing (Open Kernel, Commercial Distribution)

- **License:** `awzeal-core` is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)). It was previously published under a copyleft licence with a commercial option; the copyright holder (Aitherium) has relicensed it so anyone may use it, and its techniques are documented as a defensive publication.
- **Full Sovereign Distribution:** `awzeal-core` is the open inference kernel bundled inside **awnix**, **AitherOS**, **awdk**, and **awsh** — which add the 3-Plane Kernel Boundary (slot-reserving GPU-step preemption, `AitherSecrets` Trust Kernel, Ed25519-signed `AWONT001` ontology slabs, `AitherKVCache` fleet orchestration, and multi-node mesh routing).
