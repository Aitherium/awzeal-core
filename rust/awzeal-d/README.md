# `awzeal-d` — Native Rust Plane 1 Inference Daemon

`awzeal-d` replaces Python on the Plane 1 GPU inference hot path, loading `libawzeal_qwen4_v2.so` and `libawzeal_ple_cache.so` directly over `dlopen` FFI (`zeal-ffi`) with a dedicated OS-thread continuous-batching scheduler (`zeal-server`).

- **License:** `AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial`
- **Dynamic experts:** reads `qwen4exp.expert_count` directly from the GGUF (`128E` and `256E` supported with zero rebuilds).
- **Per-request EMNLP 2026 Eq. 4 MoE scaling:** JSON `moe_top_k` (`1..16`) / `moe_eq4_rescale` (`true|false`) or headers `X-Awzeal-MoE-TopK` / `X-Awzeal-MoE-Eq4`.
- **Loop-escape steerer:** `AWZEAL_LOOP_STEER=1` (or per-request JSON `"loop_steer": true|false`).

---

## One-Command Setup (Recommended)

```powershell
# Windows 10/11 (NVIDIA 12 GB+ via clean awnix WSL2 — zero Docker, zero admin):
irm a30.run/zeal | iex
```

```bash
# Linux / WSL2 (NVIDIA 12 GB+):
curl -fsSL a30.sh/zeal | sh
```

Auto-detects GPU VRAM (`< 20 GB` -> `128E` `5.49 GiB` GPU weights; `>= 20 GB` -> `256E` `8.81 GiB` GPU weights) and SM architecture (`89` RTX 40, `120` RTX 50, `121` DGX Spark). Override with `ZEAL_MODEL=128e|256e|v3`, `ZEAL_CUDA_ARCHS=89`, `ZEAL_PORT=8126`, or `ZEAL_DRY_RUN=1`.

---

## Minimal Manual Build (Linux / WSL2)

> **Do not run `make cuda` alone:** `libawzeal_ple_cache.so` is a pure-C target under `cpu`, not `cuda`. Without it beside `--lib`, `--ple-mode ssd-lru` fails at startup.

```bash
# From repo root — builds only the 3 required artifacts
make build/libawzeal_qwen4_v2.so build/libawzeal_ple_cache.so CUDA_ARCHS=89   # 89=RTX 40, 120=RTX 50, 121=DGX Spark
cargo build --release --manifest-path rust/awzeal-d/Cargo.toml -p zeal-server

sudo install -d /opt/awzeal/bin /opt/awzeal/out-bonsai
sudo install -m 0755 rust/awzeal-d/target/release/awzeal-d /opt/awzeal/bin/awzeal-d
sudo install -m 0755 build/libawzeal_qwen4_v2.so build/libawzeal_ple_cache.so /opt/awzeal/out-bonsai/
```

---

## Running `awzeal-d` on Windows via `awnix` WSL2

1. **Keep GGUFs on native Linux ext4** (`/var/lib/aither/models/aitherzeal-35b/`), never `/mnt/c` (9p DrvFS stalls SSD-LRU PLE reads).
2. **Pin `--ple-mode ssd-lru --ple-cache-mb 512 --disable-nvml`** so RAM stays bounded even if `.wslconfig` raises VM memory above 24 GB.
3. **Start from Windows:**
   ```powershell
   wsl.exe -d awnix -- env AWZEAL_LOOP_STEER=1 LD_LIBRARY_PATH=/usr/local/cuda/lib64 `
     /opt/awzeal/bin/awzeal-d --host 127.0.0.1 --port 8126 `
     --gguf /var/lib/aither/models/aitherzeal-35b/AitherZeal-35B-v2-128E-PTQ1_0-MoTE.gguf `
     --lib /opt/awzeal/out-bonsai/libawzeal_qwen4_v2.so `
     --kv-quant tq2 --max-ctx 32768 --n-slots 1 `
     --ple-mode ssd-lru --ple-cache-mb 512 --disable-nvml
   ```
4. **Windows UNC paths (for binary/library pinning):**
   - `\\wsl.localhost\awnix\opt\awzeal\bin\awzeal-d`
   - `\\wsl.localhost\awnix\opt\awzeal\out-bonsai\libawzeal_qwen4_v2.so`
   - `\\wsl.localhost\awnix\opt\awzeal\out-bonsai\libawzeal_ple_cache.so`
5. **Clean VRAM unload (critical on WSL2):** killing `wsl.exe` from Windows does **not** reliably stop `awzeal-d` inside Linux or free GPU memory. Always send `SIGTERM` explicitly inside the distro:
   ```powershell
   wsl.exe -d awnix -- pkill -TERM -x awzeal-d
   ```

---

## Recommended Request Defaults

- **Standard turns:** `"temperature": 0.2, "presence_penalty": 1.0` (with `AWZEAL_LOOP_STEER=1` on the server).
- **High-effort / verification turns (EMNLP 2026 Eq. 4):** add `"moe_top_k": 16, "moe_eq4_rescale": true`.
- **KV cache sizing:** `--max-pages` defaults to `0`, which caps at `ceil(max_ctx / 64) * min(n_slots, 4)` (`512` TQ2 pages ≈ `102 MiB` for `32768` ctx / `1` slot) rather than hoarding free VRAM.
