/* awzeal_qwen4_v2_unified.cu — build unit for libawzeal_qwen4_v2_unified.so ("awzeal nitrous" Qwen4-35B-A3B engine)
 *
 * ONE translation unit / ONE CUDA binary carrying all five verified engine upgrades:
 *   1. expert-coalesced MoE dispatch          awzeal_moe_coalesced.cuh   (runtime kill switch AWZEAL_MOE_COALESCED=0)
 *   2. q4_prefill_chunk >16-tok staging race fix (#275, unconditional in awzeal_qwen4_v2.cu)
 *      + deterministic sparse Top-512 pool selection awzeal_det_topk.cuh (decode, prefill AND spec-verify rows)
 *   3. type-150 LB2B sub-1-bit routed-expert kernels awzeal_lb2.cu       (active only when a GGUF carries type 150)
 *   4. shared-prefix KV (radix + CoW pages + DeltaNet snapshot) awzeal_prefix_kv.cuh (AWZEAL_PREFIX_KV=0 disables)
 *      + write-path CoW guard pkv_cow_range() on every KV writer
 *   5. zero-VRAM prompt-lookup speculative decoding awzeal_spec.cuh      (server: AWZEAL_SPEC / AWZEAL_SPEC_K)
 *
 * This file adds NO headers of its own (no libc / no C++ STL): it only selects the feature defines and includes the
 * engine sources. The exported q4_* API is a strict superset of libawzeal_qwen4_v2.so, _pkv.so and _spec.so.
 */
#ifndef AWZEAL_PREFIX_KV_BUILD
#define AWZEAL_PREFIX_KV_BUILD 1
#endif
#ifndef AWZEAL_DET_TOPK
#define AWZEAL_DET_TOPK 1
#endif
#ifndef AWZEAL_UNIFIED_ENGINE_SRC
#define AWZEAL_UNIFIED_ENGINE_SRC "awzeal_qwen4_v2.cu"
#endif
#include AWZEAL_UNIFIED_ENGINE_SRC
#include "awzeal_spec.cuh"

#define AWZEAL_UNIFIED_ABI 1

extern "C" {

/* Feature bitmask (handle may be NULL for compile-time bits only):
 *   bit0   1  expert-coalesced MoE active on this engine (AWZEAL_MOE_COALESCED != 0 and moec buffers allocated)
 *   bit1   2  prefix-KV active (AWZEAL_PREFIX_KV != 0)
 *   bit2   4  speculative-decoding API compiled (q4_spec_*)
 *   bit3   8  deterministic Top-512 (decode + prefill + spec verify)
 *   bit4  16  LB2B type-150 kernels compiled
 *   bit5  32  prefill sub-chunk staging race fix (#275)
 *   bit6  64  write-path CoW guard compiled
 *   bit7  128 speculative context initialised (q4_spec_init succeeded)
 *   bit8  256 at least one layer holds type-150 LB2B routed experts
 *   bit9  512 at least one layer holds LB2B v3 variable-rank (rec_offsets[E]) routed experts
 *   bit10 1024 at least one layer uses per-expert hybrid PTQ1_0 + LB2 v3 dispatch
 *   bit11 2048 MTP draft head API compiled & ready when loaded (q4_mtp_is_ready)
 *   bit12 4096 native mmproj vision + 3D IM-RoPE + external embedding API compiled
 *   bit13 8192 mmproj vision projector loaded and ready on this engine
 *   bit14 16384 DFlash2 5-layer block-diffusion draft head loaded and ready (q4_df2_is_ready) */
int q4_unified_features(void *handle) {
    int f = 4 | 8 | 16 | 32 | 4096;
#ifndef PKV_NO_COW_GUARD
    f |= 64;
#endif
    Q4Engine *e = (Q4Engine *)handle;
    if (!e) return f;
    if (e->use_moec) f |= 1;
    if (pkv_of(e)) f |= 2;
    if (spec_get(handle)) f |= 128;
#ifndef AWZEAL_NO_MTP
    if (q4_mtp_is_ready(handle)) f |= 2048;
#endif
    if (e->mmproj && e->mmproj->ready) f |= 8192;
#ifndef AWZEAL_NO_DFLASH2
    if (q4_df2_is_ready(handle)) f |= 16384;
#endif
    for (int il = 0; il < Q4_N_LAYERS; il++) {
        if (e->L[il].ffn_down_lb2 || e->L[il].ffn_down_exps_t == GGML_LB2_BIN) {
            f |= 256;
            if (e->L[il].lb2_dn_rec == 0u || e->L[il].lb2_gu_rec == 0u) f |= 512;
        }
        if (e->L[il].is_hybrid_moe) f |= 1024;
    }
    return f;
}

int q4_lb2_v3_abi(void) { return 3; }

int q4_unified_abi(void) { return AWZEAL_UNIFIED_ABI; }

} /* extern "C" */
