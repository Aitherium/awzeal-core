# awzeal

**A zero-PyTorch, zero-llama.cpp-runtime C/CUDA/Vulkan/HIP inference engine for ternary and hybrid (Gated DeltaNet + attention) language models, with co-resident vision, embeddings, speech and other modality kernels in one context.**

From `v1.1` onward, `main` is dual-licensed under **`AGPL-3.0-or-later`** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)) **or** a **commercial license from Aitherium** (see [`docs/LICENSE-COMMERCIAL.md`](docs/LICENSE-COMMERCIAL.md)). The tag **`v1.0.0`** stays available under **Apache-2.0** for good, as the permanent defensive-publication baseline. Every technique in the engine is also written up in [`DEFENSIVE_PUBLICATION.md`](DEFENSIVE_PUBLICATION.md), so it stays free for everyone to use and nobody can patent it.

> **Licensing history.** This repository was first published as GPL-3.0 (2026-12-01/02, `fe91713`, `9848b80`). It was then relicensed to Apache-2.0, and the rest of the engine was added (server, scheduler, modality kernels, export tools and tests) and released as **`v1.0.0`** (`f956fdb`). Work after `v1.0.0` on `main` is licensed **`AGPL-3.0-or-later` OR the Aitherium Commercial License**. The Apache-2.0 grant for `v1.0.0` cannot be revoked, and techniques D1–D18 stay public prior art.

## Quickstart — Run AitherZeal-35B in One Command

Stop hand-rolling CUDA, Docker exports, or Python wrappers. One line sets up clean `awnix` WSL2 (Windows), installs minimal CUDA 12.9 compiler/cuBLAS + Rust, compiles only the 3 required artifacts (`libawzeal_qwen4_v2.so`, `libawzeal_ple_cache.so`, `awzeal-d`) for your exact GPU SM arch, parallel-fetches & SHA-256 verifies the matching AitherZeal-35B GGUF onto native ext4, installs `awsh` v4, and proves `/health` + `batch=1` + clean VRAM unload:

```powershell
# Windows 10/11 (NVIDIA 12 GB+ via clean awnix WSL2 — zero Docker, zero admin):
irm a30.run/zeal | iex
```

```bash
# Linux / WSL2 (NVIDIA 12 GB+):
curl -fsSL a30.sh/zeal | sh
```

- **Auto GPU tiering & 16 GB GPU recommendation:** **`256e`** (`AitherZeal-35B-v2-PTQ1_0-MoTE.gguf`, `8.81 GiB` GPU weights, `~10.5 GB` peak VRAM with lossless `fp16` KV at 32K context, `19/20` accuracy) is recommended for **16 GB+ GPUs** (`RTX 4060 Ti 16GB` / `RTX 4070 Ti Super` / `RTX 4080` / `RTX 4090` / `5090` / `DGX Spark`). Reserve **`128e`** (`5.49 GiB` GPU weights) for **8–12 GB GPUs** (`RTX 5070 Laptop 12GB`, `RTX 4070 12GB`).
- **Default KV cache (`fp16` vs opt-in `tq2`):** Both servers and `awzeal-d` default to exact **`--kv-quant fp16`** for full answer and tool-calling accuracy. Pass **`--kv-quant tq2`** (opt-in low-VRAM mode) to save ~0.5–2.2 GB VRAM (or fit 1M context on smaller GPUs) at the cost of reduced tool-call and answer accuracy on dense/hybrid models.
- **Overrides:** set `ZEAL_MODEL=128e|256e|v3`, `ZEAL_CUDA_ARCHS=89|120|121`, `ZEAL_PORT=8126`, or `ZEAL_DRY_RUN=1` before running.
- **Full `awzeal-d` + WSL2 guide:** [`rust/awzeal-d/README.md`](rust/awzeal-d/README.md) · **Playbook source:** [`Aitherium/AitherZero` `awzeal-wsl.psd1`](https://github.com/Aitherium/AitherZero/blob/main/library/playbooks/awzeal-wsl.psd1).

### Verified AitherZeal-35B Weights (All Ready on Public Mirrors)

All AitherZeal-35B model weights published by Aitherium below (`128e`, `256e`, and `v3`) are distributed under the **[Open Research Reciprocity License (ORRL-1.0)](https://a30.link/orrl)** (see [`Aitherium/aitherkvcache` `LICENSE`](https://github.com/Aitherium/aitherkvcache/blob/main/LICENSE)); upstream `Qwen/Qwen4-35B-A3B` base weights retain their original `Apache-2.0` license per Section 5.

| Preset | File | GPU Weights | Full GGUF Size | License | SHA-256 | Public Download |
|---|---|---|---|---|---|---|
| **`128e`** *(8–12 GB GPUs)* | `AitherZeal-35B-v2-128E-PTQ1_0-MoTE.gguf` | **`5.49 GiB`** | `19,985,674,272` B (`11` parts) | `ORRL-1.0` | `15c9ff240fca1ebaa101db0e1dd1c2770a4a30c1660be2b53095eda1d1391dcd` | [`aitherkvcache` `aitherzeal-35b-v2-128e-ptq1-mote`](https://github.com/Aitherium/aitherkvcache/releases/tag/aitherzeal-35b-v2-128e-ptq1-mote) |
| **`256e`** *(16 GB+ GPUs — recommended, `~10.5 GB` VRAM w/ `fp16` KV, 19/20)* | `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf` | **`8.81 GiB`** | `23,550,832,512` B (`13` parts) | `ORRL-1.0` | `100ba4d5f1bcc919d419416a03ae137d26d902785e11f52207d28cbfbf97c637` | [HuggingFace](https://huggingface.co/Aitherium/AitherZeal-35B-v2-PTQ1_0-MoTE) · [`aitherkvcache`](https://github.com/Aitherium/aitherkvcache/releases/tag/aitherzeal-35b-v2-ptq1-mote) |
| **`v3`** *(16 GB+ GPUs)* | `AitherZeal-35B-v3-PTQ1_0-MoTE.gguf` | **`8.81 GiB`** | `23,550,832,512` B (`13` parts) | `ORRL-1.0` | `11022ceccf08c8683fe437a8c4809d7d927c7fcb1db2dcb1f62c364d2a6c5a9f` | [`aitherkvcache` `aitherzeal-35b-v3-ptq1-mote`](https://github.com/Aitherium/aitherkvcache/releases/tag/aitherzeal-35b-v3-ptq1-mote) |

> **Place GGUFs on native Linux ext4** (e.g., `/var/lib/aither/models/aitherzeal-35b/`), never on Windows `/mnt/c` (9p DrvFS stalls SSD-LRU PLE table reads).

### Verified AitherCore Dense Family (`3B` / `8B` / `14B` — Hadamard `PTQ2_A32`, `Mixed Q8_0-Attn`, FP16 LoRAs & Token-Level MoLoRA)

Forged from clean pure-BF16 Mistral 3 checkpoints (`$0.00` local forge) and served directly by `libawzeal_bonsai.so` + `libawzeal_cuda.so` (`#15` FP16 Pre-Hadamard LoRA, `#16` tiled SRAM FlashAttention-2 + TensorCore LoRA prefill, `#17` Token-Level MoLoRA `aithercore/auto`). Measured live on a 12 GiB RTX 5070 Laptop GPU (`batch=1`, `ctx=4096`):

| Model | File(s) | GGUF Size | VRAM (`ctx=4096`) | Peak Prefill (`pp256`) | Decode (`batch=1` bench / `tg128`) | Public Download |
|---|---|---|---|---|---|---|
| **`AitherCore-3B`** *(`Mixed Q8_0-Attn` / `PTQ2_A32`)* | `AitherCore-3B-Hadamard-Mixed.gguf` · `AitherCore-3B-Hadamard-PTQ2_A32.gguf` | **`1.77 GiB`** / **`1.20 GiB`** | **`2.57 GiB`** / **`2.00 GiB`** | **`1,794.7`** / **`1,874.1 tok/s`** | **`103.1`** / **`117.4 tok/s`** | [HuggingFace](https://huggingface.co/Aitherium/AitherCore-3B-Hadamard-PTQ2_A32) |
| **`AitherCore-8B`** *(`Mixed Q8_0-Attn` / `PTQ2_A32`)* | `AitherCore-8B-Hadamard-Mixed.gguf` · `AitherCore-8B-Hadamard-PTQ2_A32.gguf` | **`3.98 GiB`** / **`2.99 GiB`** | **`4.62 GiB`** / **`3.63 GiB`** | **`764.5 tok/s`** | **`46.5`** / **`58.4 tok/s`** | [HuggingFace](https://huggingface.co/Aitherium/AitherCore-8B-Hadamard-PTQ2_A32) |
| **`AitherCore-14B`** *(`Mixed Q8_0-Attn` + 5-Expert MoLoRA)* | `AitherCore-14B-Hadamard-Mixed.gguf` · `AitherCore-14B-Hadamard-PTQ2_A32.gguf` | **`6.04 GiB`** / **`4.57 GiB`** | **`6.77 GiB`** / **`5.40 GiB`** | **`490.0 tok/s`** | **`30.6`** / **`27.6 tok/s`** *(5-exp)* | [HuggingFace](https://huggingface.co/Aitherium/AitherCore-14B-Hadamard-PTQ2_A32) |

### Dynamic Runtime LoRA Hot-Loading & Unloading (`v1.7.0`)

`awzeal-d` (`v1.7.0`) adds zero-restart runtime LoRA adapter mounting, unloading, and bounded LRU slot management across `libawzeal_qwen4_v2.so` (MoE + Qwen4), `libawzeal_cuda.so` (dense GPU), and `libawzeal_bonsai.so` (CPU/portable):

- **HTTP Management API:**
  - `POST /v1/loras/load` (`{"path", "name"?, "tenant_id"?, "scale"?, "verify_awseal"?: bool, "awseal_pubkey"?}`) — loads a GGUF v3 LoRA directly into the running engine's adapter pool with zero restart, assigns a monotonic external integer `id` mapped onto recycled hardware slots (up to `Q4_LORA_MAX_ADAPTERS=32`), and returns `{ok, id, name, tenant_id, path, rank, alpha, n_tensors, scale, load_ms, sha256, dynamic, awseal_verified, already_loaded, evicted_id?}`.
  - `DELETE /v1/loras/{id}` — unloads a dynamic adapter slot, releases device/host LoRA memory via `q4_lora_unregister` / `awzeal_cuda_lora_unregister` / `bz_lora_unregister`, and refuses unloading boot-time pinned `--lora` adapters (`HTTP 400`).
  - `GET /lora-adapters` — reflects both boot-time pinned (`dynamic: false`) and hot-loaded (`dynamic: true`, `name`, `tenant_id`, `sha256`) adapters immediately.
- **Security & Multi-Tenant Isolation:**
  - Fail-closed admin authentication via `AWZEAL_ADMIN_TOKEN` / `AITHER_INTERNAL_SECRET` (`Authorization: Bearer` or `X-Aither-Internal-Secret`, returning `401` on missing/invalid credentials).
  - Canonical `.gguf` path validation with `..`/control-char rejection and optional root confinement via `AWZEAL_LORA_ALLOWED_ROOTS`.
  - Optional or mandatory Ed25519 bundle verification (`verify_awseal: true` or `AWZEAL_LORA_REQUIRE_AWSEAL=1`) invoking `awseal verify` before tensor upload.
  - Tenant-scoped idempotency (never aliases dynamic slot IDs across distinct tenants), bounded `AWZEAL_MAX_DYNAMIC_LORAS` (default `16`) LRU eviction that never evicts pinned or in-flight adapters, zero default bleed onto requests that omit `"lora"`, and LoRA-keyed Prefix-KV isolation.
- **Live Hardware Verification (36.4 MB rank-16 Qwen4 LoRA, 220 tensor pairs, `verify_awseal=true`, `T=0.0`):**
  - **RTX 5090 (`sm_120`, x86_64):** **`477.1 ms`** sealed hot-load (`320.6 ms` unsealed, `47.4 ms` unload), measured non-zero greedy token delta vs base, deterministic base restoration after unload.
  - **DGX Spark GB10 (`sm_121`, ARM64):** **`673.2 ms`** sealed hot-load (`64.4 ms` unload), measured non-zero greedy token delta vs base, deterministic base restoration after unload.
  - **Verification (`cargo test --workspace`):** `114/114` Rust tests pass (`22` ffi + `9` parity + `3` quant-stream + `60` server + `18` integration + `2` multimodal regressions).

```bash
# Mount a verified LoRA adapter at runtime (zero restart)
curl -sS -X POST http://127.0.0.1:8126/v1/loras/load \
  -H "Content-Type: application/json" \
  -H "X-Aither-Internal-Secret: $AWZEAL_ADMIN_TOKEN" \
  -d '{"path":"/models/loras/specialist.lora.gguf","name":"specialist","tenant_id":"tenant-a","scale":1.0,"verify_awseal":true}'

# Activate it per request via OpenAI-compatible chat completions
curl -sS http://127.0.0.1:8126/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"aitherzeal-35b","messages":[{"role":"user","content":"Hello"}],"lora":[{"id":8,"scale":1.0}]}'

# Unload cleanly and free device memory
curl -sS -X DELETE http://127.0.0.1:8126/v1/loras/8 \
  -H "X-Aither-Internal-Secret: $AWZEAL_ADMIN_TOKEN"
```

### Native Whisper Audio + Pixtral Vision + Qwen3.5 DeltaNet Omni (`v1.6.0`)

`awzeal-d` (`v1.6.0`) unifies native `input_audio` (Whisper CUDA + portable C encoder + `12.5 Hz` `stack_swiglu` `.audioproj.gguf`), native **Pixtral ViT** (`awzeal_mmproj.cu`, CUDA vs HF `transformers` parity `cos=0.999998`, `MAE=0.00005`), Mistral-3 Tekken multimodal token interleaving, and **Qwen3.5 DeltaNet Pre-Hadamard LoRA targets** (`attn_qkv`, `attn_gate`, `ssm_out`) in one resident context — live-verified on a 12 GB RTX 5070 Laptop GPU (`$0.00` cloud spend):

- **[`AitherBits-4B-v3-Omni`](https://huggingface.co/Aitherium/AitherBits-4B-v3-Omni)** — `41.25 tok/s` `batch=1` decode (`1,189.5 tok/s` prefill, `6,321 MiB` free VRAM), `10/10` held-out GUI JSON/schema (`760–1,455 ms` grounder), verbatim 16 kHz speech in `616–884 ms`.
- **[`AitherCore-3B / 8B / 14B Anima Omni`](https://huggingface.co/Aitherium/AitherCore-14B-Hadamard-PTQ2_A32)** — Pixtral Vision + Whisper Audio + GUI LoRA across `3B` (`~3.4 GiB` VRAM, `1,479 ms` grounder), `8B` (`4,232 MiB` free VRAM), and `14B Anima Spine v3` (all 40L GPU-resident, **`42.45 tok/s`** `batch=1`, `1,610 MiB` free VRAM, verbatim speech in `1.0–1.4s`).
- **[`Aither-AudioProj-v3-WhisperSmall`](https://huggingface.co/Aitherium/Aither-AudioProj-v3-WhisperSmall)** — Stage-2 Whisper projectors & AudioVision LoRAs for `AitherZeal-35B-128E` and `AitherZeal-35B` flagship (`54.4–112.3 tok/s` `batch=1` on RTX 5090).
- **Live Receipts & Mirrors:** [Omni Release Receipts (`omni.a30.run`)](https://omni.a30.run/) · [Receipts Directory](https://receipts.a30.run/directory) · [`Aitherium/aitherkvcache`](https://github.com/Aitherium/aitherkvcache)

#### Try AitherCore in 1 Command with Docker (Zero PyTorch, Public GHCR)

```bash
# NVIDIA GPU (Turing / Ampere / Ada / Hopper / Blackwell) — defaults to AitherCore-8B-Mixed (3.98 GiB, ~46 tok/s)
docker run --rm --gpus all -p 8000:8000 -v aithercore-models:/models ghcr.io/aitherium/aithercore:latest

# Flagship 14B-Mixed (6.04 GiB, 0.6636 AitherBench) or ultra-fast 3B-Mixed (1.77 GiB, ~103 tok/s):
docker run --rm --gpus all -p 8000:8000 -e MODEL=14b -v aithercore-models:/models ghcr.io/aitherium/aithercore:latest
docker run --rm --gpus all -p 8000:8000 -e MODEL=3b  -v aithercore-models:/models ghcr.io/aitherium/aithercore:latest

# CPU-only (no GPU required):
docker run --rm -p 8000:8000 -e MODEL=3b -v aithercore-models:/models ghcr.io/aitherium/aithercore:cpu
```

Then hit the OpenAI-compatible API directly:
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"aithercore-8b-mixed","messages":[{"role":"user","content":"Explain Walsh-Hadamard quantization in two sentences."}],"max_tokens":128}'
```

```bash
# Or build from source & serve directly:
make build/libawzeal_bonsai.so build/libawzeal_cuda.so CUDA_ARCHS=120
python3 python/awzeal_serve.py --model ~/.local/share/awnix/models/AitherCore-8B-Hadamard-Mixed.gguf \
  --lib build/libawzeal_bonsai.so --cuda-lib build/libawzeal_cuda.so --gpu-permille 1000 --port 10000 --ctx 4096
```

## What's inside

| Path | Contents |
|---|---|
| `src/portable/` | `bonsai.c` is the freestanding C core (no libc, caller-supplied arena). It loads GGUF Qwen3 / Qwen3.5 / Ternary-Bonsai models with PTQ1_0, PQ2_0, Q2_0, Q1_0 and Q8_0 weights, and does BPE tokenization, AVX2 (x86-64) and portable scalar (aarch64) matmuls and Gated DeltaNet. |
| `src/cuda/` | CUDA + AMD ROCm HIP backends. `awzeal_cuda_hooks.cu` is the single translation unit for `libawzeal_cuda.so` and pulls in `awzeal_gpu_fwd.cu`, `awzeal_batch.cu`, `awzeal_mmproj.cu` and `awzeal_worldmodel.cu`. `awzeal_hip_compat.h` provides the thin ROCm HIP compatibility shim (`make hip`). The rest: `awzeal_qwen4_*.cu` (Qwen4-35B-A3B MoE, paged ternary KV, sparse attention), `awzeal_embed.cu`, `awzeal_whisper.cu`, `awzeal_phoneme.cu`, `awzeal_chatterbox_t3.cu`, and TensorRT-runtime modality engines (`awzeal_{kokoro,sana,acestep,...}.cu`). |
| `src/vulkan/` | **Zero-SDK pure-C Vulkan 1.1+ compute backend (`libawzeal_vulkan.so`, `make vulkan`)** — dynamically loads `libvulkan.so.1` via `dlopen` (zero Vulkan SDK required to compile), embeds a validated SPIR-V 1.3 compute shader (`shaders/awzeal_matmul.wgsl` → `awzeal_matmul_spv.h`) covering all 5 `bonsai.c` quantization formats (`PTQ1_0`, `PQ2_0`, `Q2_0`, `Q1_0`, `Q8_0`) across AMD, Intel, Apple MoltenVK, NVIDIA, and Mesa `llvmpipe`, with ReBAR/staging weight caching and explicit Vulkan memory barriers for ARM64 unified-memory coherency. |
| `src/cli/` | `awzeal-bench` and `bz_cli` (standalone C CLI auto-detecting both `libawzeal_cuda.so` and `libawzeal_vulkan.so`). |
| `src/nitrous/` | A small C helper library for the duplex voice path. |
| `rust/awzeal-d/` | **Native Rust Plane 1 inference daemon (`awzeal-d` + `zeal-ffi`, `AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial`, 3.45 MiB binary)** — evicts Python from the inference hot path via direct `dlopen` FFI to `libawzeal_qwen4_v2.so` + dedicated OS-thread GPU scheduler (`174.37 tok/s` median / `179.08 tok/s` peak `batch=1` live on RTX 5090, `100%` byte-identical greedy parity across 6/6 trials, `20.5%` faster cold load, `-1.12 GiB` live RSS). Includes drop-in systemd unit (`systemd/awzeal-d.service`) and bare-metal `awnix` Quadlet (`quadlets/aither-awzeal-35b.container`). Live RTX 5090 & 3-Plane receipts: https://awzeal.a30.run/ · Awnixmas Day 3: https://www.openaw.org/nixmas/day/3 |
| `python/` | OpenAI-compatible servers: `awzeal_serve.py` (Bonsai/Qwen3.5) and `awzeal_qwen4_v2_serve.py` (Qwen4 MoE). Also the control plane (`awzeal_plane.py`: priority lanes, preemption, NVML telemetry, SSE) and the ctypes engine wrappers. |
| `tools/` | Offline packers and exporters (GGUF packers, TensorRT engine exporters, QAT/quantization tools), `gen_unicode.py` and `bench_b1_http.py`. |
| `tests/` | Unit and integration tests. GPU tests need the matching weights. |
| `reference/` | Small, tested reference implementations of techniques described in the defensive publication (L3 layer pinning, semantic KV tiering). These are not the production engine. |

No model weights, TensorRT engine plans or NVIDIA SDK files are included. Download weights from their publishers under their own licenses.

## Build

Requirements:

- Linux x86-64 or aarch64 (or Windows 10/11 via WSL2 `awnix` — install with `irm a30.run/goodbye | iex`, zero Docker), `gcc`, and `make`.
- For Vulkan GPU builds (`make vulkan`): **zero SDK required** — builds with plain `gcc`, dynamically loads `libvulkan.so.1` at runtime.
- For NVIDIA CUDA builds: CUDA Toolkit ≥ 12.9 (`nvcc`, `cuda-cudart-devel`, `libcublas-devel` — **never** install a Linux NVIDIA driver inside WSL2; the Windows driver supplies `/usr/lib/wsl/lib/libcuda.so`).
- For native Rust `awzeal-d`: Rust ≥ 1.80 (`cargo`, `rustc`).
- For AMD ROCm HIP builds (`make hip`): ROCm `hipcc`.
- TensorRT 10.x only for the `trt` targets.

### Prebuilt Native Windows x64 Engine DLLs (GitHub Releases)

Every tagged release published by [`.github/workflows/windows-dll-release.yml`](.github/workflows/windows-dll-release.yml) attaches prebuilt native Windows x64 libraries (`awzeal-win64-dlls-<tag>.zip`, standalone `.dll` files, and `awzeal-win64-dlls-<tag>.SHA256SUMS.txt`):

- `libawzeal_bonsai.dll` and `libawzeal_superintelligence.dll` (CPU, AVX2/FMA/F16C)
- `libawzeal_cuda.dll` and `libawzeal_qwen4_v2.dll` (CUDA 12.9 fat binaries compiled for `sm_80;86;89;120` covering Ampere RTX 30/A100, Ada RTX 40, and Blackwell RTX 50 GPUs)

For the CUDA DLLs, install the NVIDIA CUDA 12.x runtime (`cublas64_12.dll`, `cublasLt64_12.dll`, `cudart64_12.dll`) locally; NVIDIA SDK binaries are not redistributed in the release archive. To build locally on Windows instead, run `.\tools\build_windows.ps1 -CudaArchs "80;86;89;120" -OutDir build-win`.

### Minimal AitherZeal-35B (`awzeal-d`) Build (Recommended)

> **Important:** `make cuda` does **not** build `libawzeal_ple_cache.so` (it is a pure-C target under `cpu`) and compiles 8 unrelated modality libraries. `awzeal-d` requires `libawzeal_ple_cache.so` beside `--lib` for `--ple-mode ssd-lru`. Build only the 3 required artifacts:

```bash
# Pick your GPU SM arch: 89 = RTX 40-series (Ada), 120 = RTX 50-series (Blackwell), 121 = DGX Spark (GB10)
make build/libawzeal_qwen4_v2.so build/libawzeal_ple_cache.so CUDA_ARCHS=89
cargo build --release --manifest-path rust/awzeal-d/Cargo.toml -p zeal-server

sudo install -d /opt/awzeal/bin /opt/awzeal/out-bonsai
sudo install -m 0755 rust/awzeal-d/target/release/awzeal-d /opt/awzeal/bin/awzeal-d
sudo install -m 0755 build/libawzeal_qwen4_v2.so build/libawzeal_ple_cache.so /opt/awzeal/out-bonsai/
```

`awzeal-d` automatically loads `libawzeal_ple_cache.so` from `/opt/awzeal/out-bonsai/` or from the same directory as `--lib`.

### Zero-SDK Vulkan 1.1+ GPU (AMD / Intel / Apple MoltenVK / NVIDIA / Lavapipe)

```bash
make cpu vulkan
# -> build/libawzeal_bonsai.so  build/libawzeal_vulkan.so  build/libawzeal_qwen4_vulkan.so  build/bz_cli

# Verify all 5 dense quantization formats (PTQ1_0, PQ2_0, Q2_0, Q1_0, Q8_0):
gcc -O2 -Isrc tests/test_vulkan_parity.c -Lbuild -lawzeal_vulkan -Wl,-rpath,build -lm -ldl -o build/test_vulkan_parity
./build/test_vulkan_parity

# Verify AitherZeal-35B / Qwen4-35B-A3B 256-expert MoE (PTQ1_0, PQ2_0, Q8_0 + EMNLP 2026 Eq. 4 top-k router):
gcc -O3 -Isrc tests/test_vulkan_moe_parity.c -Lbuild -lawzeal_qwen4_vulkan -Wl,-rpath,build -lm -o build/test_vulkan_moe_parity
./build/test_vulkan_moe_parity

# Run AitherBits-4B-v2 (or any bonsai.c GGUF) on Vulkan — zero CUDA required:
./build/bz_cli ./build/libawzeal_bonsai.so /path/to/AitherBits-4B-v2-Qwen35-PTQ1_0.gguf \
  "In one sentence, what is a GPU?" 24 12 ./build/libawzeal_vulkan.so 2048 0
```

### AMD ROCm HIP (optional)

```bash
make cpu hip HIP_ARCH=gfx1100   # or gfx1201 / gfx942
```

### CPU only (no CUDA)

```bash
make cpu
# -> build/libawzeal_bonsai.so  build/awzeal-bench  build/libawzeal_nitrous.so
./build/awzeal-bench --cpu --threads 8 --model /path/to/Ternary-Bonsai-2-4B-PTQ1_0.gguf
```

x86-64 builds use `-mavx2 -mfma -mf16c`. aarch64 builds use `-mcpu=native`. Override either with `CPU_ISA=...`.

### NVIDIA RTX 5090 / RTX PRO 6000 Blackwell (sm_120)

```bash
make cpu cuda CUDA_ARCHS=120
```

### NVIDIA DGX Spark / GB10 (sm_121, aarch64, unified memory)

```bash
make cpu cuda CUDA_ARCHS=121
```

On integrated GPUs the CUDA backend detects `cudaDeviceProp.integrated`. It then maps the weights once and uses zero-copy device pointers, with no host/device duplicate.

### Fat binary and containerised build

```bash
make cuda CUDA_ARCHS="89 120 121"     # Ada + Blackwell + GB10 in one .so
podman run --rm -v "$PWD":/src:Z -w /src docker.io/nvidia/cuda:12.9.0-devel-ubuntu24.04 \
  make cuda CUDA_ARCHS="120 121"
```

### TensorRT modality engines (optional)

```bash
make trt CUDA_ARCHS=120 TRT_INC=/path/to/TensorRT/include TRT_LIB=/path/to/TensorRT/lib
# With the pip wheel (tensorrt_cu12_libs), which ships only libnvinfer.so.10:
make trt TRT_INC=... TRT_LIB=.../tensorrt_libs TRT_LDLIB=-l:libnvinfer.so.10
```

Engine plans are built per GPU with `tools/export_*_trt.py`.

### Install

```bash
sudo make install PREFIX=/opt/awzeal   # libs -> /opt/awzeal/out-bonsai, python -> /opt/awzeal
```

The servers default to `PREFIX=/opt/awzeal`. Every library and model path can be overridden by a CLI flag or an environment variable.

## Run

### Native Rust `awzeal-d` (Recommended — Zero Python)

Serve AitherZeal-35B (`128E` or `256E` — `expert_count` is auto-detected from the GGUF) on `127.0.0.1:8126`:

```bash
AWZEAL_LOOP_STEER=1 LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
  /opt/awzeal/bin/awzeal-d \
    --host 127.0.0.1 --port 8126 \
    --gguf /var/lib/aither/models/aitherzeal-35b/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf \
    --lib /opt/awzeal/out-bonsai/libawzeal_qwen4_v2.so \
    --kv-quant fp16 --max-ctx 32768 --n-slots 1 \
    --ple-mode ssd-lru --ple-cache-mb 512 --disable-nvml
```

- **Why `--kv-quant fp16` (now the default):** Exact FP16 KV preserves full answer and tool-call accuracy (e.g., 19/20 answers & 9–10/10 tool calls on 256-expert AitherZeal 35B v2 at `~10.5 GB` VRAM on a 16 GB card). Pass `--kv-quant tq2` as an opt-in low-VRAM mode when you need 6–7× smaller KV pools (such as 1M-token context or 8–12 GB cards).

- **Why explicit `--ple-mode ssd-lru --ple-cache-mb 512`:** `PleMode::Auto` picks `ssd-lru` under WSL2's default 16 GB RAM cap, but if `.wslconfig` raises WSL RAM above ~24 GB, `Auto` flips to full-RAM preload (~13 GB PLE). Pinning `ssd-lru` keeps host RAM deterministic.
- **Clean VRAM unload on WSL2:** Killing `wsl.exe` from Windows does **not** reliably terminate `awzeal-d` inside Linux or release GPU memory. Always send `SIGTERM` explicitly inside the distro:
  ```powershell
  wsl.exe -d awnix -- pkill -TERM -x awzeal-d
  ```
- **Recommended sampling & dynamic Eq. 4:** send `temperature: 0.2`, `presence_penalty: 1.0`, and add `"moe_top_k": 16, "moe_eq4_rescale": true` on high-effort turns (works dynamically on both 128E and 256E).

```bash
curl -s http://127.0.0.1:8126/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"aitherzeal-35b","messages":[{"role":"user","content":"Hello"}],"temperature":0.2,"presence_penalty":1.0,"max_tokens":64}'
```

### Legacy Python Servers (Bonsai 2.5 / Qwen4)

Bonsai 2.5 27B (Qwen3.5 hybrid) with vision, OpenAI-compatible on :8098:

```bash
python3 /opt/awzeal/awzeal_serve.py \
  --lib /opt/awzeal/out-bonsai/libawzeal_bonsai.so \
  --cuda-lib /opt/awzeal/out-bonsai/libawzeal_cuda.so \
  --model /models/Ternary-Bonsai-2.5-27B-PQ2_0.gguf \
  --mmproj /models/Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf \
  --ctx 32768 --slots 8 --interactive-slots 1 --interactive-preempt --busy-no-think \
  --host 127.0.0.1 --port 8098
```

Qwen4-35B-A3B PTQ1_0 MoE with paged KV (defaults to exact `fp16`; pass `--kv-quant tq2` for low-VRAM / 1M context), on :8126:

```bash
python3 /opt/awzeal/awzeal_qwen4_v2_serve.py \
  --gguf /models/Qwen4-35B-A3B-PTQ1_0-MoTE.gguf \
  --lib /opt/awzeal/out-bonsai/libawzeal_qwen4_v2.so \
  --max-ctx 32768 --n-slots 4 --kv-quant fp16 --host 127.0.0.1 --port 8126
```

Then:

```bash
curl -s http://127.0.0.1:8126/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"aitherzeal-35b","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

### Native Rust `awzeal-d`: Dynamic EMNLP 2026 Eq. 4 MoE Scaling & `AWZEAL_LOOP_STEER`

`rust/awzeal-d` (`awzeal-core@d8c11aec` + `@40ca3f79`) exposes two zero-CUDA-ABI-break inference controls on `/v1/chat/completions` and `/health`:

1. **Per-Request Dynamic MoE Top-K + EMNLP 2026 Eq. 4 Rescaling (`d8c11aec`):**
   - Keeps a 4-slot routing-profile CUDA graph cache and routing-isolated Prefix-KV keys so `k=8` fast turns (`138.8–142.7 tok/s`) and `k=16` Eq. 4 high-effort turns (`w_routed = top_k(p) / sum(top_8(p))`, `+4.33 pp` on `v2` / `0.8894` on `v2.1` `AitherBench`) run concurrently on one live server with zero restarts.
   - Controls: env `AWZEAL_MOE_TOPK=8..16` / `AWZEAL_MOE_EQ4_RESCALE=0|1`, per-request JSON `moe_top_k` / `moe_eq4_rescale`, or HTTP headers `X-Awzeal-MoE-TopK` / `X-Awzeal-MoE-Eq4`.

2. **Controlled Reflection & Loop-Escape Steerer (`AWZEAL_LOOP_STEER`, `40ca3f79`):**
   - Per-slot `< 1 µs/tok` rolling loop detector catching 4 failure modes: short exact suffix cycles (`period 3..=7` × 3), long exact cycles (`8..=128` × 2), rolling 96-token bigram novelty collapse (`< 0.32`), adjacent 80-token 4-gram overlap (`>= 0.50`), and long-horizon multi-paragraph 5-gram cycles (`129..=1024` tokens).
   - **Inside `<think>`:** injects a natural reflective pivot ending in `</think>\n` token-by-token through `decode_batch` so the KV cache stays 100% synced, paired with decaying negative logit biases on the looped span tokens.
   - **Outside `<think>`:** never injects `<think>` prose; activates a decaying 36-step host-sampling escape override (`-8.0` to `-14.0` biases, boosted penalties, `T >= 0.45`, `top_k = 40`), escalating to clean EOS termination only if a slot re-loops `max_steers` (`3`) times.
   - **Benchmark transparency & harvest:** toggleable per request via JSON `"loop_steer": true|false` or header `X-Awzeal-Loop-Steer: 0|1` (raw-weight benchmarks run cleanly with `loop_steer: false`), reported in `/health` (`loop_steer`), response JSON (`awzeal_loop_steer`), and header `X-Awzeal-Loop-Steers`, with optional JSONL harvesting via `AWZEAL_LOOP_STEER_LOG`.
   - **Live RTX 5090 receipt (`AitherZeal-35B-v2.1-PTQ1_0-MoTE.gguf`, `T=0`, `top_k=1`, `max_tokens=8192`, `batch=1`):** drops the 5-canary greedy loop gate from **`4/5` loops (`80%`)** (`loop_steer=0`) to **`0/5` loops (`0%`, `139.6–141.2 tok/s`)** in locked content mode and **`0/5` loops (`0%`, `138.7–141.1 tok/s`)** in explicit `<think>` mode, while `"loop_steer": false` reproduces the raw `8192`-token baseline identically.

```bash
AWZEAL_LOOP_STEER=1 AWZEAL_LOOP_STEER_LOG=/var/lib/aither/awzeal-usage/loop_steer_harvest.jsonl \
  awzeal-d --gguf /models/AitherZeal-35B-v2.1-PTQ1_0-MoTE.gguf \
  --lib /opt/awzeal/out-bonsai/libawzeal_qwen4_v2.so --kv-quant tq2 --host 127.0.0.1 --port 8126

curl -s http://127.0.0.1:8126/v1/chat/completions -H 'Content-Type: application/json' \
  -H 'X-Awzeal-MoE-TopK: 16' -H 'X-Awzeal-MoE-Eq4: 1' -H 'X-Awzeal-Loop-Steer: 1' \
  -d '{"model":"aitherzeal-35b-v2.1","messages":[{"role":"user","content":"Hello"}],"max_tokens":256}'
```

## Benchmarks (verified only)

Every number below links to a raw log under [`docs/benchmarks/raw/`](docs/benchmarks/raw/). The method is in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md). Decode throughput is reported **per box at batch=1**. Aggregate multi-slot throughput appears only next to its batch=1 figure.

| Box | Model | Decode tok/s, batch=1 (client-measured) | Server-reported tok/s | TTFT | Whole-GPU load just before each trial (median) | Raw log |
|---|---|---|---|---|---|---|
| RTX 5090 (sm_120, 32 GB GDDR7) | `aitherzeal-35b` | **19.79** (min 18.92, max 20.50; 5 isolated trials) | 19.79 | 0.750 s | 99% util, 29.8 GiB used | [rtx5090-aitherzeal35b-b1-20261205T022515Z.json](docs/benchmarks/raw/throughput/rtx5090-aitherzeal35b-b1-20261205T022515Z.json) |
| DGX Spark GB10 (sm_121, 128 GB unified) | `AitherBits-4B-Qwen35-PTQ1_0` (`bz_cli` + `libawzeal_cuda.so`, FP16 KV) | **24.34** (128-token run; 3 prompts 24.32-25.13) | — | — | 96% util (co-resident server) | [gb10_cuda_bench.log](docs/benchmarks/raw/gb10-aitherbits-4b/gb10_cuda_bench.log) |
| DGX Spark GB10 (`NVIDIA GB10`, Vulkan 1.4, **zero CUDA**) | [`AitherBits-4B-v2-Qwen35-PTQ1_0`](https://huggingface.co/Aitherium/AitherBits-4B-v2-PTQ1_0) (`2,571,373,856 B`, `bz_cli` + `libawzeal_vulkan.so` v2) | **6.36** (`batch=1` decode vs `1.21` 12T CPU = **5.26×**; up from `1.74` v1 = **3.66×**; prefill **5.7–6.0 tok/s**) | — | — | 100% exact greedy token parity (byte-identical to CPU; all 5 quant formats verified on GB10 `74–82 µs` + Mesa `llvmpipe`) | [`tests/test_vulkan_parity.c`](tests/test_vulkan_parity.c) |
| DGX Spark GB10 (`NVIDIA GB10`, Vulkan 1.4, **zero CUDA**) | `AitherZeal-35B` MoE (`E=256, H=2048, I=512, k=8/16 + Q8_0 shared`, `libawzeal_qwen4_vulkan.so` v2) | **5.70 ms / 40L Graph** (`0.143 ms/layer` `PTQ1_0` k=8, **12.8×** faster than v1 & **127×** faster than `llvmpipe`; `10.21 ms / 40L` k=16 Eq. 4; `6.11 ms / 40L` `PQ2_0`) | — | — | `rel_l2 = 1.04e-07` (`max_abs = 4.58e-05` vs exact CPU ref; GPU Q8 quant + 1-submit command-buffer graph; identical on GB10 + `llvmpipe`) | [`tests/test_vulkan_moe_parity.c`](tests/test_vulkan_moe_parity.c) |
| AMD Strix Halo Radeon 8065S (`gfx1151`, 96 GB UMA, ROCm/HIP) | `AitherZeal-35B-v3-PTQ1_0-MoTE` (`libawzeal_qwen4_v2_hip.so`, `tq2` KV, HIP Graphs) | **37.38** (min 37.38, max 37.49; 3 isolated trials) | 37.38 | 0.230 s | 4% util, 22.8 GiB VRAM+GTT | [strix-halo-8065s-aitherzeal35b-hip-b1.json](docs/benchmarks/raw/throughput/strix-halo-8065s-aitherzeal35b-hip-b1.json) · [docs/strix-halo-rocm.md](docs/strix-halo-rocm.md) |

_"Isolated" means no other request was active in the same server before or after the trial. The GPU itself was shared with other co-resident services (see the load column), so these figures are a lower bound for a dedicated GPU. No aggregate multi-slot figure is published in this revision._

### Quantization quality: AitherBits-4B (Qwen3.5-4B → PTQ1_0, KL-distilled QAT)

| Metric | Step 0 (PTQ only) | After QAT | Source |
|---|---|---|---|
| Validation forward KL vs BF16 teacher | 2.106 | **0.3126** (6.74× lower) | [`qat_final_summary.json`](docs/benchmarks/raw/aitherbits-4b/qat_final_summary.json) |
| Student perplexity (teacher 13.189) | 73.33 | **12.63** | same |
| GGUF size | — | 2,571,373,856 B | same |

The per-step curve is in [`qat_metrics.jsonl`](docs/benchmarks/raw/aitherbits-4b/qat_metrics.jsonl). These figures measure model quality only, not engine speed.

## Layout of the defensive publication

[`DEFENSIVE_PUBLICATION.md`](DEFENSIVE_PUBLICATION.md) describes 18 techniques (D1–D18). Each one comes with enabling detail, the exact source files and functions, and the earlier public disclosures. [`docs/BUILD_PROOF.md`](docs/BUILD_PROOF.md) records the clean build of this tree.

> **GPU users: use `v1.1.0` or later.** The `libawzeal_cuda.so` in `v1.0.0` can produce wrong tokens for PQ2_0, PTQ1_0 and Q8_0 models in two cases: batched decode (B≥2), and prefill chunks of 2–15 tokens. The cause was the batched (TB) quantized matmul, which nvcc 12.9 (sm_120) and nvcc 13.5 (sm_121) miscompiled. `v1.1.0` uses one convergent kernel per weight type, so batched decode is bit-identical to B=1, and adds the regression gate [`tests/cuda/tb_matmul_parity.cu`](tests/cuda/tb_matmul_parity.cu). For GPU use, `v1.1.0`'s CUDA libraries supersede the `v1.0.0` artifacts listed in `docs/BUILD_PROOF.md` and the benchmark logs. The CPU path is unaffected.

## License

SPDX-License-Identifier: `AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial`

| Version | License |
|---|---|
| `main` (`v1.1` and later, including `rust/awzeal-d` and compiled `.so`/`.dll` runtime libraries) | **GNU AGPL-3.0-or-later** ([`LICENSE`](LICENSE)) **or** the **Aitherium Commercial License** ([`docs/LICENSE-COMMERCIAL.md`](docs/LICENSE-COMMERCIAL.md)) |
| tag `v1.0.0` (`f956fdb`) | **Apache-2.0**, kept permanently as the defensive-publication prior-art baseline |

- **AGPL-3.0-or-later** is for open-source, research, academic and community use. Its copyleft covers both binary distribution and network use. If you distribute awzeal, or run a modified version as a hosted service such as an OpenAI-compatible API, you must offer the complete corresponding source of your version under AGPL-3.0 (section 13).
- **Commercial license**: if you embed awzeal in a proprietary product or appliance, or run it as a closed-source hosted/SaaS service, you can avoid the AGPL-3.0 copyleft obligations by getting a commercial licence from **Aitherium** (`david@aitherium.com`). See [`docs/LICENSE-COMMERCIAL.md`](docs/LICENSE-COMMERCIAL.md).
- **`v1.0.0` stays Apache-2.0.** Code you obtained at tag `v1.0.0` remains under Apache-2.0, including its express patent licence. The techniques D1–D18 in [`DEFENSIVE_PUBLICATION.md`](DEFENSIVE_PUBLICATION.md) remain public prior art whatever the licence of later code.

Third-party notices are in [`NOTICE`](NOTICE) and [`third_party_licenses/`](third_party_licenses/). The included MIT and Apache-2.0 upstream licences are compatible with AGPL-3.0.
