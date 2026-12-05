# awzeal — Defensive Publication

**Title:** Minimal-TCB ternary / hybrid-SSM neural inference engine: Hadamard-rotated 1.58-bit KV caches, barrier-free split-K decoding, single-launch multi-slot CUDA graphs, slot-preserving GPU-step preemption, single-context multimodal execution, semantic KV tiering, and last-level-cache layer pinning for CPU agent swarms.

**Author / assignee:** Aitherium (David, Aitherium).
**Licence of the accompanying code:** at tag `v1.0.0` (commit `f956fdb`, the publication baseline): Apache License 2.0, irrevocably. On `main` from `v1.1` onward: `AGPL-3.0-or-later` OR the Aitherium Commercial License (see `LICENSE`, `docs/LICENSE-COMMERCIAL.md`, `NOTICE`). The licence change does not affect this disclosure. See *Licensing and prior-art status* below.
**Disclosure prepared:** 2026-12-05 (UTC).
**Publication date:** the timestamp of the first public commit or tag of this repository that contains this file, and the publication timestamp of its archived copy (Zenodo DOI / Technical Disclosure Commons entry). Both are recorded in `CITATION.cff` once they are assigned.

## Purpose

This document is a defensive publication. Its purpose is to put the techniques below into the public domain of prior art, so that no party (the author included) can obtain an exclusive patent right over them. Aitherium is not seeking patent protection for these techniques. The code at tag `v1.0.0` is offered for anyone to use under Apache-2.0, which also carries an express patent licence from every contributor.

### Licensing and prior-art status

- **Tag `v1.0.0` (`f956fdb`) stays Apache-2.0 permanently.** It is the defensive-publication baseline. That grant, including its express patent licence, cannot be revoked. The tag will not be moved or rewritten.
- **Techniques D1–D18 remain public prior art** from the publication date of this document. A defensive publication works through public disclosure, not through a software licence, so later licence changes do not affect it.
- **`main` from `v1.1` onward** is dual-licensed under `AGPL-3.0-or-later` OR the Aitherium Commercial License (`docs/LICENSE-COMMERCIAL.md`). In practice it covers code that is new or changed after `v1.0.0`. Code identical to `v1.0.0` can still be taken under Apache-2.0 from that tag. Its purpose is to stop closed-source redistribution and closed hosted (SaaS) use of later engine work. It does not restrict use of the techniques described here.

Each section has the same shape:

- **What it is:** plain prose.
- **How to build it:** enough detail for a practitioner to reproduce it.
- **Where it is in this repository:** files and function names.
- **Earlier public disclosure:** where the technique, or part of it, was already public.

The source code in this repository is part of the disclosure. Where a technique is shipped in production code, the code is the most precise description. Some items are not shipped as production code. For those, this document gives an enabling description and, where useful, a small tested reference implementation under `reference/`. Each section says plainly which kind it is.

## Earlier public disclosures by the same author (cited as prior art)

| Date (UTC) | Location | What it already disclosed |
|---|---|---|
| 2026-11-26 | `github.com/Aitherium/awzeal` (branch `ai`, commit 88fda549c; `aipack/engine/`) | A ring-0 LLM engine binary (`ENGINE.BIN`) inside ZealOS. Zero libc, zero relocations, with the `ZlInit/ZlBegin/ZlNext/ZlEnd` API. |
| 2026-11-26 | same repo, commit 8f31f61dc (`aipack/bonsai/engine/bonsai.c`) | The freestanding ternary (Bonsai) C inference core. |
| 2026-12-02 (`fe91713`, `9848b80`) | `github.com/Aitherium/awzeal-core` (this repository's history) | The portable C core and the CUDA backend: Hadamard 1.58-bit KV, split-K flash decoding, bucketed CUDA graphs, on-GPU sampling, Q8_0 ViT flash attention, the MRL-64 scorer and the AWONT001 verifier. |
| 2026-08-13 (v2.4.0, `ce15020`) | `github.com/Aitherium/aitherkvcache` (`aither_kvcache/kvtransfer/`) | Cross-model KV-cache transfer (layer map, RoPE strip/re-apply, cache translation). |
| 2026-03-28 (`ca84af9`) | `github.com/Aitherium/aitherkvcache` (`vllm/cache.py`) | Spilling and warming KV blocks between VRAM and host DDR. |

---

## D1. Hadamard-rotated 1.58-bit KV cache, barrier-free split-K decoding, single-launch multi-slot decode, and on-device sampling

**What it is.** The engine decodes one token for all active request slots with a single CUDA graph launch. Attention runs over a KV cache that stores every K and V head vector as ternary codes. It never copies the full vocabulary logit vector back to the host.

**How to build it.**

1. *KV write.* Each K/V head vector of power-of-two width D (128 or 256) is rotated by an orthonormal Walsh-Hadamard transform before storage. Scale by 1/√D, then apply log2(D) in-place butterfly stages (u+v, u−v) in shared memory, with one thread per coordinate. Rotation spreads outlier energy evenly across coordinates, which makes coarse quantization safe.
2. *Ternary packing.* Compute mean |x| over the rotated vector. Each coordinate becomes a trit: +1 above 0.70·mean|x|, −1 below −0.70·mean|x|, else 0. Pack four trits per byte (2-bit codes) and store one FP16 scale, 1.45·mean|x|. A D=256 head therefore costs 64 + 2 = 66 bytes instead of 512 bytes in FP16. Some models mix Q8_0 and ternary weights, and for them ternary KV measurably moves the logits. Those models switch the whole per-slot KV to an exact FP16 store (`kv_fp16`, auto-selected when Q8_0 weights are present, overridable with `AWZEAL_KV_FP16`). The slot-indexed chunked prefill, the batched decode graph and fork/slice each have FP16 variants (`k_qk_norm_rope_kv_chunk_f16`, `k_gqa_attn_chunk_f16`, `k_qk_norm_rope_kv_b_f16`, `k_gqa_attn_b_f16` in `awzeal_batch.cu`), and only one of the two KV layouts is allocated.
3. *Decode attention.* The query is rotated by the same transform, so dot products can be computed directly in the rotated domain. The sequence axis is split into S = 16 equal chunks. One thread block of 8 warps handles each (slot, head, split). Each warp keeps its own running max, exp-sum and weighted-V accumulator (online softmax) and reads the trit codes directly, so the inner loop needs no block-wide barrier. Each split writes a partial (m, l, o) tuple.
4. *Merge.* A second kernel combines the 16 partials per head with log-sum-exp rescaling: o = Σ e^{m_s−m*}·o_s / Σ e^{m_s−m*}·l_s, then applies the inverse rotation. At temperature 0 the greedy tokens are the same as with unsplit attention.
5. *Multi-slot graphs.* The whole per-token decode forward for B slots is captured once per batch bucket B ∈ {1, 2, 4, 8} into a CUDA graph. Kernels index per-slot state through device-resident slot tables (`d_slots[b]`, `grid.y = B`), so one captured graph serves any set of slots. Changing which slots are active only updates the tables, and each step is one `cudaGraphLaunch`.
6. *On-device sampling.* Logits stay in device memory. Greedy decoding runs a device argmax and copies back 4 bytes per slot. Stochastic decoding runs these steps on device: repetition and presence penalties over a ring of recent token ids (512 entries); a two-stage max reduction over the vocabulary; compaction of the tokens within the temperature / top-k / top-p / min-p window into a bounded candidate list (at most 2048); and the final draw. Only the selected token id returns to the host.

**Where.**

- `src/cuda/awzeal_batch.cu`:
  - Hadamard rotation: `d_fwht_256_safe`.
  - Split and merge kernels: `k_gqa_attn_split_b`, `k_gqa_attn_merge_b`, `AWZEAL_FLASH_SPLITS 16`.
  - Greedy argmax: `k_argmax_vocab_b*`.
  - Sampling: `k_apply_penalties`, `k_vocab_max_stage1/2`, `k_collect_cands`, `AWZEAL_SAMP_MAX_CANDS`, `AWZEAL_SAMP_MAX_RECENT`, `awzeal_cuda_sample_logits`.
  - Bucketed graph capture and launch: `batch_graphs[bucket]`, `cudaGraphInstantiate` / `cudaGraphLaunch`.
- `src/cuda/awzeal_gpu_fwd.cu`: `d_turboquant_pack` (ternary packing), `k_qk_norm_rope_kv` (QK-norm, then RoPE/YaRN, then Hadamard-ternary KV store).

**Earlier public disclosure:** awzeal-core `fe91713` / `9848b80` (2026-12-01/02).

## D2. KV-multiplexed fan-out for multi-agent work, and fail-closed prefix continuation for hybrid recurrent/attention models

**What it is.** There are two techniques. (a) An orchestrator context is prefilled once and then sliced, device to device, into worker slots, so parallel sub-agents never re-prefill the shared context. (b) A multi-turn agent conversation keeps its recurrent (Gated DeltaNet) state and KV across turns, even when an OpenAI-style client rewrites earlier assistant turns. Any change that matters triggers a full, atomic reset.

**How to build it.**

- *(a) Seed → fork/slice → run → join.*
  - Seed: prefill slot 0 with a list of tagged segments and record a span manifest, `{tag: (start, len)}`, in token positions.
  - Fork/slice: for each sub-task, copy only the needed spans' quantized KV rows (and the recurrent state where the architecture needs it) into a free slot, device to device. No re-encoding happens.
  - Run: run all worker slots together in the batched decode graph (D1).
  - Join: feed the workers' outputs back into slot 0 as new tokens, with a synthesis prompt.
- *(b) Canonical replay records.*
  - For each slot, store the token ids evaluated so far. Alongside them, store a canonical signature for every assistant turn: the content plus the tool calls, with JSON argument keys sorted and whitespace around tool-call delimiters normalized.
  - On the next request, user, system and tool messages must match the stored token prefix exactly. Assistant turns only need to match the canonical signature. That tolerates stripped `reasoning_content`, reordered keys and whitespace changes.
  - When everything matches, the live recurrent state and KV continue from the cached position.
  - On any other mismatch, the slot's cached-token count and recurrent state are reset together and the full prompt is prefilled. Causes include an edited user turn, a changed argument *value*, or a reasoning block that was not simply stripped. Recurrent state cannot be rewound to an arbitrary position, so continuation is allowed only on an exact canonical tail.

**Where.** `python/awzeal_serve.py`:

- (a) `mux_seed`, `mux_fork_slice_run`, `mux_join`; `src/cuda/awzeal_batch.cu` `awzeal_cuda_slot_fork_slice`.
- (b) `_canonical_assistant_sig`, `_AssistantTurnReplayCache`, and the `cached_tokens` / `slot_cached_tokens` reuse path in the scheduler.

**Earlier public disclosure:** none known before this publication.

## D3. Slot-reserving priority scheduler with GPU-step preemption, busy no-think shedding, and a three-plane process boundary

**What it is.** A scheduler that sits inside the inference process and therefore knows the physical slot table. It keeps slots free for interactive callers and preempts background work at single-step granularity without discarding that work's state. Under saturation it sheds reasoning tokens instead of falling back to a smaller model. The process holds no secrets or audit/watchdog code.

**How to build it.**

- *Slot partition.* Of S physical KV/recurrent slots, slots [0, S−R) are general and [S−R, S) are reserved. Each request's priority is the lowest numeric rank found across headers (`X-Priority`, `X-Caller-Priority`) and body metadata. `critical`, `interactive` and `user` qualify for the reserved slots.
- *Preemption.* An interactive request can arrive while background slots are decoding or are partway through chunked prefill (128-token chunks). The scheduler then stops scheduling the background slots: at the next decode-step boundary, or between prefill chunks. Their KV and recurrent state stay resident in VRAM, so nothing is swapped or recomputed. They resume when no interactive work is active or pending.
- *Busy no-think shedding.* When all general slots are busy, a non-interactive request is still served by the primary model, with chain-of-thought disabled (`enable_thinking=False`). The response carries the header `X-Awzeal-Shed: no-think`.
- *Plane 1 (this process) hygiene.*
  - GPU telemetry comes from a persistent NVML reader in a *separate* process. Readers get O(1) cached values, so in-process NVML calls can never stall graph launches.
  - Disconnected clients are detected with `select` plus `recv(1, MSG_PEEK|MSG_DONTWAIT)`, which returns 0 bytes on peer FIN. Their slot leases are released before the final response write. Together this removes TCP CLOSE_WAIT "zombie" slots.
  - The SSE telemetry stream carries metadata only: no prompts, outputs or credentials.
  - Read-only ontology slabs are memory-mapped only after a fail-closed Ed25519 signature check (D12).
- *Planes 2 and 3* are separate OS processes with their own principals.
  - Plane 2 is a credential/key store reachable only over a local socket or loopback API. The inference process never links database drivers or secret material.
  - Plane 3 holds the audit log and the watchdogs, so a crash of the GPU process cannot remove its own watchdog or audit trail.
  - This repository ships Plane 1 only. Planes 2 and 3 are an architectural requirement; any secrets daemon and any external supervisor (for example systemd) satisfy it.

**Where.**

- `python/awzeal_plane.py`:
  - Scheduling: `PriorityLaneScheduler`, `parse_request_priority`, `SlotLease`.
  - Accounting: `record_preemption`, `record_busy_no_think_shed`.
  - Telemetry: `NVMLReader`, `FluxEventBus`, `ComputeTelemetry`.
- `python/awzeal_serve.py`:
  - Preemption: `attach_preemption_hooks`, plus the paused-prefill / resume logic around `interactive_preempt`.
  - Disconnect handling: `_is_socket_disconnected` (MSG_PEEK) and `_release_lease_once`.
  - Shedding and telemetry: the `X-Awzeal-Shed` header and the `/v1/flux/events` SSE.
- `src/cuda/awzeal_embed.cu`: the slab verifier `AwOntHeader`.

**Earlier public disclosure:** none known for the scheduler before this publication.

## D4. Single-context multimodal execution and semantic (MRL) KV-block eviction with integrity-checked restore

**What it is.** The LLM, a quantized vision projector and a Matryoshka embedding encoder all run inside the same CUDA context, so there are no duplicate runtimes. Each KV block is tagged with a small semantic vector and a pin class. Under memory pressure the engine scores blocks on the GPU against the current query and demotes the least relevant non-pinned ones. Demoted blocks can be restored, with integrity and tenant checks and a RoPE position fix-up.

**How to build it.**

- *Single context.* The vision projector (D13) and embedder are built as cuBLAS shared libraries that attach to the host process's existing CUDA primary context. They load on demand and unload to zero VRAM when idle (D15).
- *Tags.* Every KV block (a contiguous token span) stores the first 64 dims of a Matryoshka embedding of its text, as FP16 (128 bytes, D14). It also stores a pin class: `PINNED_SYSTEM`, `PINNED_ONTOLOGY`, `NORMAL` or `EPHEMERAL_LOG`.
- *Scoring.* One GPU thread per block computes the cosine similarity of the active query's MRL-64 vector with the block's tag. Pinned blocks are forced to rank first.
- *Demotion.* Pinned classes are never evicted. Starting from the lowest-scoring non-pinned blocks (ephemeral logs first on ties), the engine copies the K/V bytes to host RAM or to a file and frees them in VRAM. In their place it keeps a tombstone: {block id, sequence start/length, original position, SHA-256 of the K/V bytes, tenant id}.
- *Restore* (for example on a topic pivot, when the query scores a tombstone highly):
  - Check the tenant, then check the SHA-256. Either mismatch raises and leaves the block demoted.
  - Rotate the cached K vectors by the position difference: RoPE(k, a+b) = RoPE(RoPE(k, a), b).
  - Re-insert the block at its new position.

**Where.**

- Single context: `src/cuda/awzeal_mmproj.cu` and `src/cuda/awzeal_embed.cu`, both loaded by `python/awzeal_serve.py`.
- GPU scorer with pin override: `src/cuda/awzeal_embed.cu` `k_score_mrl64_fp16`, `awzeal_score_mrl64_gpu`.
- Per-slot RoPE delta in the GPU path: `src/cuda/awzeal_batch.cu` `d_slot_rope_delta`.
- Tested reference implementation of pin classes, host/disk demotion, SHA-256 tombstones, fail-closed tenant/integrity checks and RoPE-delta restore: `reference/kvtier/kvtier.py` (`KVTierStore.evict`, `KVTierStore.restore`, `rope_rotate`, `score`), tests in `reference/kvtier/test_kvtier.py`.

**Status:** scorer and single context are shipped. Tiering with tombstones is a reference implementation.

**Earlier public disclosure:** scorer, awzeal-core `fe91713` (2026-12-01). VRAM↔host spill, aitherkvcache `ca84af9` (2026-03-28).

## D5. Last-level-cache layer pinning for N concurrent single-core CPU agents over one shared read-only mapping

**What it is.** Run N single-core inference processes over one set of weights. All of them map the weight file once, read-only and shared, so physical memory does not grow with N. Pick the k layers whose combined size fits strictly inside the shared L3, leaving headroom for activations and KV. Read those layers with temporal prefetch hints so they stay cached across all agents, and stream every other layer with non-temporal hints so it cannot evict them.

**How to build it.**

1. `mmap(PROT_READ, MAP_SHARED)` the quantized weight file in every worker, optionally with `MADV_WILLNEED`. The page cache then holds one physical copy, and each process's PSS is about size/N.
2. Pick hot layers greedily in execution order while Σ bytes < L3 − reserve. For example, with a 96 MiB 3D V-Cache, about 80 MiB in 5 layers.
3. In each matrix-vector row loop, prefetch a fixed distance ahead. Use `PREFETCHT0` (aarch64: `PRFM PLDL1KEEP`, `__builtin_prefetch(p,0,3)`) for hot layers, and `PREFETCHNTA` (aarch64: `PLDL1STRM`, `__builtin_prefetch(p,0,0)`) for streamed layers and the output projection.
4. Pin each worker to one core. The data path is the same in both cases, so results are bit-identical to the unpinned engine.

**Where.** Tested reference implementation:

- `reference/l3pin/l3pin.c` with `l3pin_select_layers`, `l3pin_map_shared_ro`, `l3pin_dot_row` / `l3pin_matvec` (T0 vs NTA) and `l3pin_swarm_run`.
- Tests in `reference/l3pin/test_l3pin.c`: selection boundaries, bit-exact T0 = NTA, and shared vs private summed PSS.

**Status:** reference implementation. The production x86-64 assembly engine that uses this technique is not part of this repository.

## D6. One freestanding core compiled for many targets

**What it is.** One portable inference core written in C (or C plus assembly). It has no libc dependency, no tensor framework and no PyTorch. It does no allocation of its own and runs entirely inside a caller-supplied arena. The same core is built for several targets:

- a discrete-GPU host (CUDA backend through function-pointer hooks);
- a unified-memory ARM64 GPU host. Weights are placed once in memory the GPU can address directly, either CUDA managed memory (`cudaMallocManaged`) or mapped, registered host pages with zero-copy device pointers, so there is no host/device duplicate;
- a bare-metal ring-0 kernel binary with zero relocations;
- a static executable, or a WebAssembly module, under 16 KB. The inference loop has no libc, no allocator and no tensor framework, so this size holds. It contains: a GGUF/flat weight walker, Q8_0/Q15 integer matvec, RMSNorm, RoPE, softmax attention over a caller-provided KV arena, SiLU-gated MLP and greedy argmax, plus a few syscalls or WebAssembly imports for I/O.

**How to build it.**

- *Core boundary.* The core includes only `<stddef.h>`, `<stdint.h>` and ISA intrinsics. Its whole state lives in an arena passed to `bz_init`, and it exposes a byte-oriented API (`bz_init/bz_begin/bz_next/bz_end`).
- *GPU attachment.* A GPU backend attaches through `bonsai_set_gpu_hooks` (matmul, subset matmul, full forward, argmax).
- *Unified memory.* On integrated GPUs (`cudaDeviceProp.integrated`) the engine copies nothing to separate device memory. There are two variants:
  - `awzeal_cuda_load_unified` reads the weight file once into a `cudaMallocManaged(..., cudaMemAttachGlobal)` buffer, which both CPU and GPU dereference.
  - Per-step activation and output buffers are pinned host allocations, used through `cudaHostGetDevicePointer`.
- *Ring-0 and WebAssembly.* For ring-0 builds the same C is compiled `-ffreestanding -nostdlib -fno-pic`, linked to a fixed address, and wrapped in a small loader ABI. For WebAssembly it is compiled `--target=wasm32 -nostdlib`, with the arena exported as linear memory.

**Where.**

- `src/portable/bonsai.c` / `bonsai.h`: freestanding core, arena allocator, hook ABI.
- `src/cuda/awzeal_cuda_hooks.cu`:
  - Hook implementation and integrated-GPU zero-copy paths (`is_integrated`, `cudaHostGetDevicePointer`).
  - `awzeal_cuda_load_unified` (managed-memory weight load).
  - Persistent ring on unified memory.
- `Makefile`: `make cpu`, `make cuda CUDA_ARCHS=120` (x86-64 + RTX 50-series), `CUDA_ARCHS=121` (GB10).

**Earlier public disclosure:** ring-0 `ENGINE.BIN` and freestanding `bonsai.c` in Aitherium/awzeal, 2026-11-26.

## D7. Sixteen-way split, eight warps per split, with exact greedy parity

**What it is.** The specific configuration of D1's decode attention: S = 16 sequence splits, each executed by one 256-thread block of 8 warps. It preserves greedy token parity with unsplit attention at temperature 0.

**How to build it.**

- The chunk length is ⌈(pos+1)/16⌉.
- Splits that start past the sequence end write m = −∞, l = 0 and are skipped by the merge.
- Within a split, warp w covers positions start + w, start + w + 8, …, with a warp-level online softmax.
- At the end of the split, the 8 warp partials are combined once through shared memory.

**Where:** `src/cuda/awzeal_batch.cu` `k_gqa_attn_split_b`, `k_gqa_attn_merge_b`.

**Earlier public disclosure:** awzeal-core (2026-12-01).

## D8. Chunked prefill: coalesced ternary→FP16 tile dequantization feeding tensor-core GEMMs, plus a register-resident recurrent chunk kernel

**What it is.** Prompt prefill runs in chunks of T ≤ 128 tokens.

**How to build it.**

- *Dequantization.* Ternary (or 2-bit) weights are expanded on the fly into an FP16 scratch tile. One 32-thread warp handles each 128-element quantization block, so global reads are coalesced.
- *GEMM.* The scratch tile is consumed by a cuBLAS FP16×FP16→FP32 tensor-core GEMM (`cublasGemmEx`) against the T activation rows, processing the weight matrix in row tiles (2048 rows) so scratch memory stays bounded.
- *Recurrent layers.* For Gated DeltaNet layers, a single kernel launch advances the S×S recurrent state across all T tokens. The state stays in registers or shared memory, instead of one launch and one DRAM round trip per token.

**Where.** `src/cuda/awzeal_gpu_fwd.cu`: `k_dequant_to_f16`, `AWZEAL_PREFILL_TMAX 128`, `cublasGemmEx` prefill path. `src/cuda/awzeal_batch.cu`: `k_deltanet_chunk`.

**Earlier public disclosure:** awzeal-core (2026-12-01).

## D9. Candidate-subset output projection

**What it is.** The engine evaluates only a caller-specified subset of vocabulary rows of the output matrix, for example the token ids of "yes"/"no" or of a fixed label set. The full V×d projection is never computed. This makes routing gates, classifiers and guard checks cheap and deterministic.

**How to build it.** Take the subset ids and the final hidden state. Each warp computes one row's dot product, reading only that row's quantized weights, and returns the |subset| logits; argmax over the subset is optional.

**Where:**

- CPU: `src/portable/bonsai.c` `bz_eval_subset`.
- GPU: `src/cuda/awzeal_cuda_hooks.cu` `awzeal_subset_matmul` (the `matmul_subset` hook).
- Callers in `python/awzeal_serve.py`.

**Earlier public disclosure:** awzeal-core (2026-12-01).

## D10. Per-slot co-residence of Gated DeltaNet state and Hadamard-ternary KV

**What it is.** In a hybrid model (for example, 48 Gated DeltaNet layers plus 16 attention layers), every slot owns one fixed-size recurrent region (conv state plus S×S DeltaNet state per recurrent layer) and one growable Hadamard-ternary KV region per attention layer. Both are addressed through the same slot index, so the batched graph (D1), fork/slice (D2) and preemption (D3) treat a slot's whole state as one unit.

**How to build it.** Allocate the regions as `slot_stride × S` arrays, with fixed layer offsets (`slot_q_stride`, `slot_s_stride`, `layer_q_off`, `layer_s_off`). Reset clears both regions of a slot in one call.

**Where:** `src/cuda/awzeal_batch.cu`: slot-indexed kernels, `awzeal_cuda_slot_reset`, `awzeal_cuda_slot_prefill`, `awzeal_cuda_slot_fork_slice`.

## D11. Reaping disconnected clients by non-blocking peek

**What it is.** See D3. Before writing each streamed chunk, and while a request is queued, the server polls the client socket with zero-timeout `select`. If it is readable, `recv(fd, 1, MSG_PEEK|MSG_DONTWAIT)` returning 0 means the peer sent FIN, so the request is cancelled and its slot is released. Slot leases are always released *before* the final write, and `EAGAIN` means the client is alive.

**Where:** `python/awzeal_serve.py` `_is_socket_disconnected`, `_client_disconnected`, `_release_lease_once`.

## D12. Signed read-only ontology slabs (AWONT001)

**What it is.** A binary file format for an immutable semantic dictionary (terms, MRL-64 and full embeddings, clarification thresholds). The inference process maps it read-only only after a signature check.

**How to build it.**

- *Layout.* A 256-byte header holds:
  - magic `AWONT001`, version, flags;
  - term count, MRL and full embedding dimensions, dtype;
  - 64-byte-aligned section offsets (MRL table, full table, metadata);
  - creation time, tenant id (64 B), model id;
  - the signer's Ed25519 public key;
  - the clarification distance.

  The sections follow the header. The file ends with a detached 64-byte Ed25519 signature at `sig_offset = file_size − 64`. It covers every byte in [0, sig_offset), header included.
- *Verification.*
  - The verifier `mmap`s the file `PROT_READ`.
  - It bounds-checks every offset against `sig_offset`.
  - It verifies the signature through OpenSSL `EVP_DigestVerify`, resolved at run time with `dlopen`, so there is no link-time dependency.
  - It exposes the slab only if every check passes. Any single-bit change anywhere is rejected, and a missing libcrypto also means rejection.

**Where:** `src/cuda/awzeal_embed.cu` `AwOntHeader` (`static_assert` 256 B), the slab loader around it, and the dynamic Ed25519 loader. `tests/test_awzeal_embed.py` `build_signed_ont_slab` is a complete Python signer, used in the tamper tests.

**Earlier public disclosure:** verifier in awzeal-core (2026-12-01).

## D13. Q8_0-resident vision projector with O(N) tiled flash attention

**What it is.** The ViT projector keeps its weights in Q8_0 on the GPU and dequantizes tiles on the fly into FP16 for cuBLAS. That needs about 595 MiB instead of about 919 MiB in FP16 (`AWZEAL_MMPROJ_Q8_RESIDENT=1`). Patch attention uses an online-softmax tiled kernel. Each 128-thread block handles one query tile and streams K/V tiles of 32 keys (`VIT_FA_BK = 32`). That needs 2·32·d_head FP16 values of dynamic shared memory per block: about 9 KB (9,216 B for d_head = 72). The kernel never allocates the N×N score matrix. That allows full-HD inputs (thousands of patches) with no quadratic scratch.

**Where:** `src/cuda/awzeal_mmproj.cu`: `k_vit_flash_attn`, the `q8_resident` load path, and the Q8_0→FP16 dequant kernel.

## D14. 64-dim FP16 MRL block tags and a batched GPU scorer

**What it is.** See D4. The tag is the first 64 Matryoshka dimensions stored as FP16, 128 bytes per block. The scorer runs one thread per (block, query) pair and accumulates in FP32. It supports a batch of B queries against N blocks in one launch, with optional attention-mass, recency, noise and pin inputs mixed into the final score. Pinned blocks always rank first.

**How to build it.**

- *Launch.* Use a grid of (⌈N/256⌉, B) with 256 threads per block. `blockIdx.y` selects the query. The block loads that query's 64 FP16 values into shared memory once, along with its inverse norm. Each thread then reads one tag as 32 `half2` loads, so consecutive threads read consecutive 128-byte rows (coalesced), and computes the dot product and the tag norm in FP32.
- *Single pass.* Kernel time is spent mostly on streaming N·128 bytes of tags, and is shared across all B queries in the batch. Throughput in block-scores per second (B·N / kernel time) therefore grows with B and exceeds 10⁹ at moderate batch sizes.
- *Measured.* On an RTX 5090 shared at 99% utilisation with other services, kernel times measured by CUDA events on the library's stream gave:
  - 1.2×10⁹ block-scores/s for N=10,000, B=1;
  - 9.5×10⁹ for N=10,000, B=16;
  - 1.4×10¹⁰ for N=100,000, B=64.

  Against a float64 reference, the maximum absolute cosine error was below 1.3×10⁻⁷. Raw log: `docs/benchmarks/raw/kernels/`. Harness: `tools/bench_mrl64_scorer.py`.

**Where:** `src/cuda/awzeal_embed.cu`:

- `k_score_mrl64_fp16`;
- `awzeal_kvbuf_create` / `awzeal_kvbuf_update_meta` / `awzeal_kvbuf_score_batch`, the batched resident-tag API;
- `awzeal_score_mrl64_gpu`, the one-shot API;
- the host sort helper (pinned first, deterministic tie-break).

## D15. Co-resident speech-to-text with idle eviction to zero VRAM

**What it is.** A Whisper encoder/decoder runs as a cuBLAS library in the same CUDA context as the LLM. After a configurable idle time, all of its weights and buffers are freed, down to 0 bytes of VRAM. The next request reloads it transparently.

**Where:** `src/cuda/awzeal_whisper.cu` `awzeal_whisper_load`, `awzeal_whisper_unload`; `python/awzeal_audio_engine.py` `AwzealAudioEngine(idle_evict_s=…)`.

## D16. Concrete V-Cache configuration

**What it is.** D5 applied to a 96 MiB 3D V-Cache part. Five layers are pinned with temporal hints (about 80 MiB), the rest are streamed with NTA, and 8 concurrent single-core agents share one read-only mapping. Weight memory is paid once instead of 8 times; only KV and activations stay private. Aggregate throughput rises because every agent reads the hot layers from the shared L3 instead of DRAM.

**Where:** `reference/l3pin/` (configurable `l3_bytes`, `reserve_bytes`; `l3pin_l3_bytes()` reads the host value).

## D17. Hybrid-state hand-off between a small edge model and a large workstation model

**What it is.** A compact model (phone or edge) is carrying a conversation. It hands the conversation to a larger model on a workstation or unified-memory peer, and the larger model continues without re-prefilling the history.

**How to build it.**

1. *Attention layers.* Fit an offline layer map from paired runs of both models on the same text. Map each target attention layer to one or more source layers, with a per-layer linear (ridge) projection of K/V after stripping RoPE. At hand-off, translate the source KV through the map and re-apply RoPE at the target positions.
2. *Recurrent (Gated DeltaNet) layers.* Where the two models share the recurrent geometry (same head dimension, same state shape: a family of models at different depths), copy the S×S state directly for aligned layers (for example a 2:1 depth map). Otherwise re-derive the state by re-running only the target's recurrent layers over a short recent tail, and keep the translated KV for the remainder.
3. *Acceptance check.* Compare the target's next-token distribution after hand-off with a short reference continuation. If the divergence exceeds a threshold, fall back to a full prefill. The hand-off fails closed.
4. *Transport.* Send the translated state over any authenticated channel as {layer map id, positions, quantized KV spans, recurrent states, hash}.

**Where.** The attention-layer part is published in aitherkvcache `aither_kvcache/kvtransfer/` (`capture_pair`, `fit_layer_map`, `translate_cache`, `load_pack`; v2.4.0, 2026-08-13). The recurrent-layer and edge-transport parts are disclosed here by description.

**Related prior art:** LatentPort (arXiv:2609.25053).

## D18. Small combined GPU runtime

**What it is.** The language model, vision projector, embedder/scorer and speech-to-text GPU code together compile to a few megabytes of device+host code (`libawzeal_cuda.so` + `libawzeal_embed.so` + `libawzeal_whisper.so`). Compare that with a multi-gigabyte framework container.

**Measured** (clean build of this tree, CUDA 12.9, single architecture sm_120): see `docs/BUILD_PROOF.md` for the exact byte counts.

---

## Status summary

| # | Technique | Status in this repository |
|---|---|---|
| D1, D7, D8, D9, D10 | Ternary-Hadamard KV, split-K decode, graphs, on-GPU sampling, chunked prefill, subset head, slot layout | Shipped (`src/cuda`, `src/portable`) |
| D2 | KV fan-out; fail-closed hybrid prefix continuation | Shipped (`python/awzeal_serve.py`, `src/cuda/awzeal_batch.cu`) |
| D3, D11 | Priority lanes, GPU-step preemption, no-think shedding, peek reaper; three-plane boundary | Plane 1 shipped; planes 2/3 described |
| D4, D14 | Single-context multimodal, MRL-64 scorer; tiering/tombstones/RoPE restore | Scorer shipped; tiering in `reference/kvtier` |
| D5, D16 | L3 layer pinning over shared RO mmap | `reference/l3pin` |
| D6 | Freestanding multi-target core | Core + CUDA + unified-memory shipped; ring-0 public in Aitherium/awzeal; wasm/static ELF described |
| D12 | Signed AWONT001 slabs | Verifier shipped; Python signer in tests |
| D13, D15 | Q8_0 ViT flash attention; STT idle eviction | Shipped |
| D17 | Edge→workstation hybrid hand-off | Attention part public (aitherkvcache); hybrid part described |
| D18 | Few-MB combined GPU runtime | Shipped; sizes in `docs/BUILD_PROOF.md` |
