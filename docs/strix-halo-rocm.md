# AMD Strix Halo (Radeon 8065S, `gfx1151`) ROCm/HIP Build & Inference Guide

`awzeal-core` compiles its CUDA C++ engines (`libawzeal_qwen4_v2_hip.so` for Qwen4-35B-A3B Hadamard-512 PTQ1_0 MoTE and `libawzeal_hip.so` for Bonsai / Qwen3.5 PTQ1_0 / PQ2_0) directly for AMD ROCm/HIP with **zero kernel forks** via:

- [`src/cuda/awzeal_hip_compat.h`](../src/cuda/awzeal_hip_compat.h): runtime API mapping, C++ typed-pointer overloads, 3-arg/5-arg `hipGraphInstantiate`, Wave32 warp shuffle/ballot intrinsics for RDNA 3 / 3.5 (`gfx1151`), `v_dot4_i32_iu8` (`__builtin_amdgcn_sudot4`) for `__dp4a`, and AMDGPU DRM GTT unified-memory detection for `cudaMemGetInfo`.
- [`src/cuda/awzeal_blas_compat.h`](../src/cuda/awzeal_blas_compat.h): `<hipblas/hipblas.h>` when headers exist, or `dlopen("libhipblas.so.3")` fallback for runtime-only TheRock ROCm SDK containers.

## 1. Repeatable Rootless Podman Build (`gfx1151`, zero `/usr` mutations)

On immutable hosts (e.g. Fedora/awnix bootc with `/dev/kfd` and `/dev/dri` live):

```bash
ROCM_ROOT="${ROCM_ROOT:-/var/tmp/aither-rocm}"
podman --root "$ROCM_ROOT/storage" --runroot "$ROCM_ROOT/runroot" run --rm \
  --device=/dev/kfd --device=/dev/dri \
  --group-add=keep-groups --security-opt=seccomp=unconfined --security-opt=label=disable \
  -v "$PWD":/workspace/awzeal-core:rw -w /workspace/awzeal-core \
  docker.io/rocm/pytorch:rocm7.14.1_ubuntu24.04_py3.12_pytorch_release_2.12.0 \
  make clean cpu hip HIP_ARCHS=gfx1151
```

Produces:
- `build/libawzeal_qwen4_v2_hip.so` — native `gfx1151` Qwen4 Hadamard-512 MoTE + Paged TurboQuant KV + HIP Graphs
- `build/libawzeal_hip.so` — native `gfx1151` Bonsai / Qwen3.5 full-GPU engine + Full-Token HIP Graphs
- `build/libawzeal_bonsai.so`, `build/bz_cli`, `build/awzeal-bench`, `build/libawzeal_nitrous.so`

## 2. Serving `AitherZeal-35B-v3-PTQ1_0-MoTE.gguf` Natively on Strix Halo

```bash
ROCM_ROOT="${ROCM_ROOT:-/var/tmp/aither-rocm}"
MODELS_DIR="${MODELS_DIR:-$HOME/.local/share/awnix/models}"
podman --root "$ROCM_ROOT/storage" --runroot "$ROCM_ROOT/runroot" run --rm \
  --device=/dev/kfd --device=/dev/dri \
  --group-add=keep-groups --security-opt=seccomp=unconfined --security-opt=label=disable \
  --network=host \
  -v "$MODELS_DIR":/models:ro \
  -v "$PWD":/workspace/awzeal-core:ro \
  docker.io/rocm/pytorch:rocm7.14.1_ubuntu24.04_py3.12_pytorch_release_2.12.0 \
  python3 -u /workspace/awzeal-core/python/awzeal_qwen4_v2_serve.py \
    --gguf /models/AitherZeal-35B-v3-PTQ1_0-MoTE.gguf \
    --lib /workspace/awzeal-core/build/libawzeal_qwen4_v2_hip.so \
    --model-id aitherzeal-35b-hip \
    --host 127.0.0.1 --port 8198 \
    --max-ctx 32768 --n-slots 2 --kv-quant tq2
```

## 3. Verified `batch=1` Benchmarks on AMD Radeon 8065S (`gfx1151`, 92.28 GiB UMA / 184 GiB RAM)

All trials measured locally at `batch=1` (`temperature=0`, `enable_thinking=False`, 200 completion tokens). Raw JSON for `AitherZeal-35B-v3-PTQ1_0-MoTE`: [`docs/benchmarks/raw/throughput/strix-halo-8065s-aitherzeal35b-hip-b1.json`](benchmarks/raw/throughput/strix-halo-8065s-aitherzeal35b-hip-b1.json).

| Engine / Config | Model | GGUF Size (B) / SHA-256 (prefix) | `batch=1` TTFT | `batch=1` Decode | Notes |
|---|---|---|---|---|---|
| PrismML Vulkan `llama-server` baseline (`-ngl 999 -fa on`, FP16 KV) | `Ternary-Bonsai-2.5-27B-PQ2_0` | `7,253,354,848` / `103a11c94324` | `349–426 ms` | `23.83–23.87 tok/s` | Memory-bandwidth bound (~173 / 176 GB/s UMA) |
| PrismML Vulkan (`-ngl 999 -fa on -ctk q8_0 -ctv q8_0 -np 1 -kvu`) | `Ternary-Bonsai-2.5-27B-PQ2_0` | `7,253,354,848` / `103a11c94324` | `397–468 ms` | `23.91–23.98 tok/s` | Halves KV footprint; `-ctk q4_0 -ctv q4_0` saves 764 MiB GTT (`23.87–23.91 tok/s`) |
| PrismML Vulkan (`--model-draft Ternary-Bonsai-2-4B-PTQ1_0 --spec-type draft-simple --spec-draft-n-max 6`) | `27B-PQ2_0` + `4B-PTQ1_0` | `949,549,920` / `56711263ec9a` | `602–728 ms` | `10.50–11.10 tok/s` | **Regression**: 12.8–13.3% acceptance (`79/617`, `81/610`) + 48-layer DeltaNet rollback tax; solo 4B runs `108.8–109.2 tok/s` |
| **`awzeal` Native ROCm/HIP (`libawzeal_qwen4_v2_hip.so`, `tq2` KV, HIP Graphs ON)** | **`AitherZeal-35B-v3-PTQ1_0-MoTE`** | `23,550,832,512` / `11022ceccf08` | **`206–239 ms`** | **`37.38 tok/s` median** (`37.38–37.49`) | **Previously unrunnable (0 tok/s)**; +56.9% faster than 27B Vulkan; `8.81 GiB` GPU + `13.11 GiB` DDR5 PLE; 8.3s cold load |
| `awzeal` Native ROCm/HIP (`libawzeal_hip.so` + `bz_cli`, Full-Token HIP Graph) | `Ternary-Bonsai-2-4B-PTQ1_0` | `949,549,920` / `56711263ec9a` | `88 ms` (prefill) | `89.15 tok/s` | `1.44 GiB` VRAM, `KV=16.5 MB/slot` |
| `awzeal` Native ROCm/HIP (`libawzeal_hip.so` + `bz_cli`, Full-Token HIP Graph) | `Ternary-Bonsai-2.5-27B-PQ2_0` | `7,253,354,848` / `103a11c94324` | `483 ms` (prefill) | `17.09 tok/s` | `7.94 GiB` VRAM, `KV=33.0 MB/slot` |

### Recommended Strix Halo Serving Recipes

1. **Flagship speed & 35B MoTE quality**: Run `AitherZeal-35B-v3-PTQ1_0-MoTE.gguf` natively on `libawzeal_qwen4_v2_hip.so` (`--kv-quant tq2`, HIP graphs enabled) for **`37.38 tok/s` (`206–239 ms` TTFT)**.
2. **Dense 27B Vulkan (`llama-server`)**: Use `-ngl 999 -fa on -ctk q8_0 -ctv q8_0 -np 1 -kvu` for lower KV footprint at `~23.9 tok/s`. Do **not** attach `Ternary-Bonsai-2-4B-PTQ1_0` as a `draft-simple` drafter for `Ternary-Bonsai-2.5-27B-PQ2_0` (cross-generation acceptance is ~13% and regresses throughput by >50%).
