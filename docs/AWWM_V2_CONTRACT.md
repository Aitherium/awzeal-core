# AWWM v2 Binary & Embedded Runtime Contract

Backward-compatible 128-byte extension of the `"AWWM"` v1 TensorRT bundle header (`src/cuda/awzeal_worldmodel_trt.cu`) for **World Models v2**:

1. **Track 1 — Hierarchical JEPA (`AWWM_ARCH_HJEPA = 4`, `AWWM_FLAG_HIERARCHICAL = 1 << 2`):** Dual-engine bundle carrying both Level-0 fast transition engine (`Δt = 1`) and Level-1 macro option transition engine (`Δt = macro_stride`, `num_options` SimVQ codes).
2. **Track 2 — Stochastic / Multi-Modal LV-JEPA (`AWWM_ARCH_LVJEPA = 5`, `AWWM_FLAG_STOCHASTIC = 1 << 3`):** Multi-mode transition engine (`num_modes = K`) emitting per-mode latents, probabilities, rewards, and hazard probabilities, scored with `CVaR(cvar_alpha)` risk-sensitive aggregation in VRAM.
3. **Track 3 — Object-Slot C-JEPA (`AWWM_ARCH_SLOT_CJEPA = 6`, `AWWM_FLAG_SLOT_FACTORED = 1 << 4`):** Slot-factored latent state `[B, num_slots, slot_dim]` (`num_slots * slot_dim == latent_dim`) with occlusion belief persistence and sparse pairwise slot attention.

## 128-Byte Header Layout (Little-Endian, Bit-Compatible with v1)

| Byte Offset | C Field | Type | v1 Value | v2 Meaning |
| ---: | :--- | :--- | :--- | :--- |
| `0..3` | `magic` | `uint32_t` | `0x4D575741` (`"AWWM"`) | Unchanged |
| `4..7` | `version` | `uint32_t` | `1` | `2` (v1 bundles still accepted with v2 defaults) |
| `8..23` | `encoder_offset`, `encoder_size` | `uint64_t[2]` | Engine 0 (optional) | Unchanged |
| `24..39` | `transition_offset`, `transition_size` | `uint64_t[2]` | Engine 1 (required) | Level-0 / primary transition engine |
| `40..55` | `max_batch`, `latent_dim`, `action_dim`, `max_horizon` | `uint32_t[4]` | Geometry | Unchanged (`latent_dim = num_slots * slot_dim` in slot mode) |
| `56..63` | `arch_flags`, `flags` | `uint32_t[2]` | `0..3`, bits `0..1` | `arch_flags` adds `4..6`; `flags` adds bits `2..4` |
| `64..79` | `gamma`, `sigma_min`, `sigma_max`, `latent_clip` | `float[4]` | Dynamics params | Unchanged |
| `80..95` | `macro_transition_offset`, `macro_transition_size` | `uint64_t[2]` | `0` (reserved) | Engine 2: optional Level-1 H-JEPA macro transition engine |
| `96..99` | `macro_stride` | `uint32_t` | `0` (reserved) | Primitive steps per Level-1 macro jump (`> 1` when hierarchical) |
| `100..103` | `num_options` | `uint32_t` | `0` (reserved) | SimVQ macro option codebook size |
| `104..107` | `num_modes` | `uint32_t` | `0` (treated as `1`) | LV-JEPA stochastic modes `K` (`>= 2` when stochastic) |
| `108..111` | `num_slots` | `uint32_t` | `0` (global) | Object-Slot C-JEPA slot count `N` (`>= 2` when slot-factored) |
| `112..115` | `slot_dim` | `uint32_t` | `0` (global) | Per-slot latent dim (`num_slots * slot_dim == latent_dim`) |
| `116..119` | `cvar_alpha` | `float` | `0.0f` (mean) | Default CVaR tail quantile in `[0, 1]` |
| `120..127` | `reserved_v2` | `uint8_t[8]` | `0` | Zero-filled |

## Reference Implementation & Tests
- Python serializer/validator & bundle packer: [awzeal_awwm_v2.py](../python/awzeal_awwm_v2.py)
- Compatibility & validation test suite: [test_awwm_v2.py](../tests/test_awwm_v2.py)
- GPU TensorRT promotion path (post-`M6-T5`): compile Level-0 + Level-1 ONNX graphs on RTX 5090 (`sm_120`) and DGX Spark (`sm_121`) via TensorRT 10.13, wire `AwwmHeaderV2` into `awzeal_worldmodel_trt.cu` + `zeal-ffi/src/worldmodel.rs`, and expose `mode` / `cvar_alpha` / `macro_stride` / `target_slots` on `/v1/worldmodel/rollout`.
