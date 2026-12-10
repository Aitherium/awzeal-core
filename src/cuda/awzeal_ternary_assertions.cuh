/*
 * awzeal_ternary_assertions.cuh — Zero-Byte PTQ1_0 A1/A2 Runtime Integrity Assertions
 *                                 & CUDA-Graph-Safe Shadow-Ancilla Ternary Monitor
 *
 * Inspired by:
 *   - "Ternary Logic Design in Topological Quantum Computing" (arXiv:2204.01000v3)
 *   - "Dynamic Runtime Assertions in Quantum Ternary Systems" (arXiv:2312.15309v1)
 *
 * 1. Primitive 1 (Zero-Byte A1/A2 Mod-3 Assertions in GGML_TYPE_PTQ1_0, type 143):
 *    Each 28-byte PTQ1_0 block stores 128 trits + 2-byte FP16 scale LAST:
 *      bytes  0..15: 16 x 5 trits (elems   0..79) via reciprocal base-3 enc5
 *      bytes 16..23:  8 x 5 trits (elems  80..119) via reciprocal base-3 enc5
 *      bytes 24..25:  2 x 4 trits (elems 120..127) via reciprocal base-3 enc4
 *      bytes 26..27: f16 scale d
 *    Because 256 / 81 = 3.1605 >= 3, EVERY 4-trit tuple k in 0..80 has >= 3 exact
 *    byte synonyms {b0(k), b0(k)+1, b0(k)+2} where b0(k) = (k*256 + 80) / 81 that
 *    ALL decode to the exact same 4 trits under unmodified bonsai.c / awzeal CUDA
 *    decoders (ptq1_trit(b, m) = ((((b*m) & 0xFF) * 3) >> 8) - 1).
 *
 *    Therefore:
 *      byte 24 = b0(k24) + s1,   s1 = (sum_{i=0..127} t_i) mod 3         (A1 parity)
 *      byte 25 = b0(k25) + s2,   s2 = (sum_{i=0..127} w_i * t_i) mod 3   (A2 weighted)
 *    where t_i in {0, 1, 2} (mapped from {-1, 0, +1} -> {0, 1, 2}) and
 *    w_i = (slot_n(i) & 1) + 1 in {1, 2} alternates across trit slots within each
 *    byte (avoiding stride-parity degeneracy on PTQ1_0's 16/8/2-strided lanes).
 *
 *    Properties:
 *      - 0 extra bytes (still 28 B / 128 trits, 1.75 bpw, 0% VRAM overhead)
 *      - 100% bit-exact backwards-compatible with unmodified PTQ1_0 decoders
 *      - O(1) register-only verification inside warp GEMV (1 packed uint32 warp sum)
 *      - Also supports the compact 25x5+3 byte-25 quotient codec (byte25 = t3 + 27*(s1 + 3*s2))
 *        via helper functions for standalone/future packing formats.
 *
 * 2. Primitive 3 (Non-Blocking Shadow-Ancilla Mid-Decode Runtime Assertions):
 *    CUDA-Graph-safe, zero-host-sync single-block monitor inspecting:
 *      (a) Classical assertion: NaN/Inf & L2 norm explosion on hidden state
 *      (b) Superposition assertion: logit entropy collapse & repetition stagnation
 *      (c) Entanglement assertion: step-to-step hidden-state cosine lockup
 *    Combines verdicts with exact 3-valued Kleene/ternary gates (Z(+1), Z(+2),
 *    Kleene AND/OR, A1/A2 parity) and writes into a host-mapped lock-free ring.
 */
#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================== Ternary Logic Constants & Gates =========================== */

#define AWZEAL_TRIT_FAIL          (-1)
#define AWZEAL_TRIT_WARN          ( 0)
#define AWZEAL_TRIT_PASS          (+1)

#define AWZEAL_ACTION_NONE              0u
#define AWZEAL_ACTION_THINKGATE_SHED    (1u << 0)
#define AWZEAL_ACTION_REP_PENALTY_NUDGE (1u << 1)
#define AWZEAL_ACTION_LORA_CORRECTION   (1u << 2)
#define AWZEAL_ACTION_ABORT_STEP        (1u << 3)
#define AWZEAL_ACTION_WEIGHT_CORRUPT    (1u << 4)

#define AWZEAL_SHADOW_RING_SIZE   64u
#define AWZEAL_SHADOW_RING_MASK   (AWZEAL_SHADOW_RING_SIZE - 1u)

#pragma pack(push, 1)
struct awzeal_block_ptq1_0 {
    uint8_t  qs[26];
    uint16_t d;
};
#pragma pack(pop)

/* Host-visible mapped status ring entry written by GPU with __threadfence_system() */
struct AwzealShadowSlot {
    uint32_t step_idx;
    int8_t   verdict;        /* +1 = PASS, 0 = WARN/INCONCLUSIVE, -1 = FAIL */
    int8_t   v_classical;    /* NaN/Inf & L2 explosion */
    int8_t   v_superpos;     /* Logit entropy collapse / repetition stagnation */
    int8_t   v_entangle;     /* Hidden-state step-to-step cosine lockup */
    uint32_t action_flags;   /* Bitmask of AWZEAL_ACTION_* */
    uint32_t syndrome_errs;  /* Cumulative PTQ1_0 A1/A2 syndrome errors */
    uint8_t  a1_tag;         /* Mod-3 A1 parity over (v_classical, v_superpos, v_entangle) */
    uint8_t  a2_tag;         /* Mod-3 A2 weighted parity over the 3 monitor trits */
    uint16_t repeat_count;   /* Consecutive repeated token count */
    float    l2_norm;        /* Hidden state L2 norm */
    float    entropy;        /* Projected ancilla logit Shannon entropy (nats) */
    float    cosine_sim;     /* Cosine similarity cos(h_t, h_{t-1}) */
    uint32_t ready_seq;      /* Monotonic commit sequence (written last after fence) */
};

struct AwzealShadowConfig {
    float    l2_warn_thresh;
    float    l2_fail_thresh;
    float    ent_warn_thresh;
    float    ent_fail_thresh;
    float    cos_warn_thresh;
    float    cos_fail_thresh;
    uint16_t rep_warn_count;
    uint16_t rep_fail_count;
};

#ifdef __cplusplus
} /* extern "C" */
#endif

/* =========================== 3-Valued Ternary Logic Gates =========================== */

/* Map signed trit {-1, 0, +1} <-> unsigned balanced-shifted {0, 1, 2} */
static __host__ __device__ __forceinline__ int awzeal_trit_to_u3(int t) {
    return (t < 0) ? 0 : ((t > 0) ? 2 : 1);
}

static __host__ __device__ __forceinline__ int awzeal_u3_to_trit(int u) {
    int r = ((u % 3) + 3) % 3;
    return r - 1;
}

/* Topological cyclic shift gates Z(+1) and Z(+2) on {0,1,2} (arXiv:2204.01000v3) */
static __host__ __device__ __forceinline__ int awzeal_gate_z1(int u) {
    int r = u + 1;
    return (r >= 3) ? (r - 3) : r;
}

static __host__ __device__ __forceinline__ int awzeal_gate_z2(int u) {
    int r = u + 2;
    return (r >= 3) ? (r - 3) : r;
}

/* Strong Kleene 3-valued logic on {-1, 0, +1} */
static __host__ __device__ __forceinline__ int awzeal_kleene_not(int a) { return -a; }
static __host__ __device__ __forceinline__ int awzeal_kleene_and(int a, int b) { return (a < b) ? a : b; }
static __host__ __device__ __forceinline__ int awzeal_kleene_or (int a, int b) { return (a > b) ? a : b; }

/* A1 / A2 ternary assertion gates over 3 monitor trits in {-1, 0, +1} */
static __host__ __device__ __forceinline__ uint8_t awzeal_gate_a1_3(int a, int b, int c) {
    return (uint8_t)((awzeal_trit_to_u3(a) + awzeal_trit_to_u3(b) + awzeal_trit_to_u3(c)) % 3);
}

static __host__ __device__ __forceinline__ uint8_t awzeal_gate_a2_3(int a, int b, int c) {
    return (uint8_t)((1 * awzeal_trit_to_u3(a) + 2 * awzeal_trit_to_u3(b) + 1 * awzeal_trit_to_u3(c)) % 3);
}

/* =========================== Primitive 1: PTQ1_0 A1/A2 Verification =========================== */

/* Decode unsigned trit u in {0, 1, 2} from reciprocal base-3 byte b at slot power m = 3^n */
static __host__ __device__ __forceinline__ uint32_t awzeal_ptq1_u3(uint32_t b, uint32_t m) {
    return (((b * m) & 0xFFu) * 3u) >> 8;
}

/* Base canonical byte b0(k) for 4-trit state k in 0..80 (exact match to (k*256+80)/81).
 * Uses 1-instruction multiply-shift: floor((k*256 + 80)/81) == (k*207125 + 64755) >> 16 for all k in 0..80. */
static __host__ __device__ __forceinline__ uint32_t awzeal_ptq1_enc4_base(uint32_t k4) {
    return (k4 * 207125u + 64755u) >> 16;
}

/* Compact 25x5+3 byte-25 quotient helper (byte25 = t3 + 27 * (s1 + 3*s2), 0..242) */
static __host__ __device__ __forceinline__ uint8_t awzeal_byte25_encode_q(uint8_t t3, uint8_t s1, uint8_t s2) {
    return (uint8_t)(t3 + 27u * (s1 + 3u * s2));
}

static __host__ __device__ __forceinline__ void awzeal_byte25_decode_q(
    uint8_t b25, uint8_t *t3_out, uint8_t *s1_out, uint8_t *s2_out
) {
    uint32_t q = b25 / 27u;
    *t3_out = (uint8_t)(b25 - q * 27u);
    *s1_out = (uint8_t)(q % 3u);
    *s2_out = (uint8_t)(q / 3u);
}

#ifdef __CUDACC__

static __device__ __forceinline__ float awzeal_d_fp16(uint16_t h) {
    __half hh = *reinterpret_cast<const __half *>(&h);
    return __half2float(hh);
}

static __device__ __forceinline__ float awzeal_warp_sum_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    }
    return v;
}

static __device__ __forceinline__ uint32_t awzeal_warp_sum_u32(uint32_t v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    }
    return v;
}

/*
 * Warp-level PTQ1_0 (143) dot product with OPTIONAL zero-byte A1/A2 runtime verification.
 * Template parameter VERIFY_A1A2 compiles away completely when false (0% overhead),
 * and when true runs purely in registers with 1 packed uint32 warp reduction per block
 * and at most ONE atomicAdd per row ONLY if an error is detected!
 */
template <bool VERIFY_A1A2>
static __device__ __forceinline__ float awzeal_dot_row_ptq1_warp(
    const awzeal_block_ptq1_0 * __restrict__ row,
    const float * __restrict__ x,
    int K,
    int lane,
    uint32_t * __restrict__ d_ptq1_syndrome_errs
) {
    const int nb = K >> 7; /* K / 128 */
    float acc = 0.0f;
    /* Row-level linear mod-3 syndrome accumulators (ZERO warp shuffles inside the inner loop!) */
    uint32_t acc_s1 = 0u;
    uint32_t acc_s2 = 0u;
    uint32_t acc_stored = 0u;
    uint32_t bad_syn = 0u;

    for (int b = 0; b < nb; b++) {
        const awzeal_block_ptq1_0 *blk = row + b;
        const float d = awzeal_d_fp16(blk->d);
        const float *xb = x + (b << 7);
        float s = 0.0f;

        if (lane < 16) {
            const uint32_t bv = blk->qs[lane];
            const uint32_t u0 = awzeal_ptq1_u3(bv,  1u);
            const uint32_t u1 = awzeal_ptq1_u3(bv,  3u);
            const uint32_t u2 = awzeal_ptq1_u3(bv,  9u);
            const uint32_t u3 = awzeal_ptq1_u3(bv, 27u);
            const uint32_t u4 = awzeal_ptq1_u3(bv, 81u);
            s = fmaf((float)((int)u0 - 1), xb[lane +  0], s);
            s = fmaf((float)((int)u1 - 1), xb[lane + 16], s);
            s = fmaf((float)((int)u2 - 1), xb[lane + 32], s);
            s = fmaf((float)((int)u3 - 1), xb[lane + 48], s);
            s = fmaf((float)((int)u4 - 1), xb[lane + 64], s);
            if constexpr (VERIFY_A1A2) {
                const uint32_t e = u0 + u2 + u4;
                const uint32_t o = u1 + u3;
                acc_s1 += e + o;
                acc_s2 += e + (o << 1);
            }
        } else if (lane < 24) {
            const uint32_t bv = blk->qs[lane];
            const int j = lane - 16;
            const uint32_t u0 = awzeal_ptq1_u3(bv,  1u);
            const uint32_t u1 = awzeal_ptq1_u3(bv,  3u);
            const uint32_t u2 = awzeal_ptq1_u3(bv,  9u);
            const uint32_t u3 = awzeal_ptq1_u3(bv, 27u);
            const uint32_t u4 = awzeal_ptq1_u3(bv, 81u);
            s = fmaf((float)((int)u0 - 1), xb[80 + j +  0], s);
            s = fmaf((float)((int)u1 - 1), xb[80 + j +  8], s);
            s = fmaf((float)((int)u2 - 1), xb[80 + j + 16], s);
            s = fmaf((float)((int)u3 - 1), xb[80 + j + 24], s);
            s = fmaf((float)((int)u4 - 1), xb[80 + j + 32], s);
            if constexpr (VERIFY_A1A2) {
                const uint32_t e = u0 + u2 + u4;
                const uint32_t o = u1 + u3;
                acc_s1 += e + o;
                acc_s2 += e + (o << 1);
            }
        } else if (lane < 26) {
            const uint32_t bv = blk->qs[lane];
            const int j = lane - 24;
            const uint32_t u0 = awzeal_ptq1_u3(bv,  1u);
            const uint32_t u1 = awzeal_ptq1_u3(bv,  3u);
            const uint32_t u2 = awzeal_ptq1_u3(bv,  9u);
            const uint32_t u3 = awzeal_ptq1_u3(bv, 27u);
            s = fmaf((float)((int)u0 - 1), xb[120 + j + 0], s);
            s = fmaf((float)((int)u1 - 1), xb[120 + j + 2], s);
            s = fmaf((float)((int)u2 - 1), xb[120 + j + 4], s);
            s = fmaf((float)((int)u3 - 1), xb[120 + j + 6], s);
            if constexpr (VERIFY_A1A2) {
                const uint32_t e = u0 + u2;
                const uint32_t o = u1 + u3;
                acc_s1 += e + o;
                acc_s2 += e + (o << 1);
                const uint32_t k4 = u0 * 27u + u1 * 9u + u2 * 3u + u3;
                const uint32_t syn = bv - awzeal_ptq1_enc4_base(k4);
                acc_stored += syn;
                bad_syn |= (syn >= 3u);
            }
        }

        acc = fmaf(d, s, acc);
    }

    if constexpr (VERIFY_A1A2) {
        /* Single warp reduction per row after the loop (zero inner-loop shuffle overhead!) */
        const uint32_t tot_s1 = awzeal_warp_sum_u32(acc_s1);
        const uint32_t tot_s2 = awzeal_warp_sum_u32(acc_s2);
        int lane_mismatch = 0;
        if (lane == 24) lane_mismatch = (bad_syn != 0u) || ((acc_stored % 3u) != (tot_s1 % 3u));
        if (lane == 25) lane_mismatch = (bad_syn != 0u) || ((acc_stored % 3u) != (tot_s2 % 3u));
        const uint32_t err_mask = __ballot_sync(0xFFFFFFFFu, lane_mismatch);
        if (lane == 0 && err_mask != 0u && d_ptq1_syndrome_errs != nullptr) {
            atomicAdd(d_ptq1_syndrome_errs, 1u);
        }
    }

    return awzeal_warp_sum_f32(acc);
}

/* Standalone GEMV kernel parameterized by VERIFY_A1A2 for exact A/B benchmarking */
template <bool VERIFY_A1A2, int WARPS_PER_BLK = 4>
__global__ void k_awzeal_gemv_ptq1_verified(
    const awzeal_block_ptq1_0 * __restrict__ W,
    const float * __restrict__ x,
    float * __restrict__ y,
    int M, int K,
    uint32_t * __restrict__ d_ptq1_syndrome_errs
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WARPS_PER_BLK + wid;
    if (row >= M) return;
    const int nb = K >> 7;
    float v = awzeal_dot_row_ptq1_warp<VERIFY_A1A2>(W + (size_t)row * nb, x, K, lane, d_ptq1_syndrome_errs);
    if (lane == 0) y[row] = v;
}

/* =========================== Primitive 3: Shadow-Ancilla Mid-Decode Monitor =========================== */

/*
 * CUDA-Graph-safe, zero-host-sync shadow-ancilla runtime assertion kernel.
 * Launch with <<<1, 256, 0, stream>>> right inside the decode CUDA Graph!
 *
 * Inputs:
 *   h_curr        : [D_h] current decode hidden state (float32)
 *   h_prev_anc    : [D_anc] persistent shadow ancilla buffer (updated in-place!)
 *   logits_anc    : [V_anc] projected ancilla logit slice (float32, e.g. top-256 or vocab)
 *   d_token_state : [2] device persistent state: [0] = last_token_id, [1] = repeat_count
 *   curr_token_id : current sampled token id (or device pointer if graph-captured)
 *   d_syndrome_errs: optional pointer to PTQ1_0 syndrome error counter
 *   ring          : host-pinned mapped AwzealShadowSlot[AWZEAL_SHADOW_RING_SIZE]
 *   step_idx      : decode step counter (monotonic)
 */
__global__ void k_awzeal_shadow_ancilla_step(
    const float * __restrict__ h_curr,
    int D_h,
    float * __restrict__ h_prev_anc,
    int D_anc,
    const float * __restrict__ logits_anc,
    int V_anc,
    uint32_t * __restrict__ d_token_state,
    const uint32_t * __restrict__ d_curr_token,
    const uint32_t * __restrict__ d_syndrome_errs,
    AwzealShadowSlot * __restrict__ ring,
    uint32_t step_idx,
    AwzealShadowConfig cfg
) {
    __shared__ float sm_l2[8];
    __shared__ float sm_dot[8];
    __shared__ float sm_pnorm[8];
    __shared__ float sm_cnorm[8];
    __shared__ uint32_t sm_nan[8];
    __shared__ float sm_max[8];
    __shared__ float sm_sum[8];
    __shared__ float sm_ent[8];

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    /* (a) Classical assertion: NaN/Inf + full L2 norm over h_curr */
    float l2_sq = 0.0f;
    uint32_t has_nan = 0u;
    for (int i = tid; i < D_h; i += blockDim.x) {
        float v = h_curr[i];
        if (!isfinite(v)) has_nan = 1u;
        else l2_sq = fmaf(v, v, l2_sq);
    }

    /* (c) Entanglement / step-to-step cosine similarity over ancilla slice [0..D_anc) */
    float dot_hp = 0.0f;
    float p_sq = 0.0f;
    float c_sq = 0.0f;
    const int d_lim = (D_anc < D_h) ? D_anc : D_h;
    for (int i = tid; i < d_lim; i += blockDim.x) {
        float hc = h_curr[i];
        float hp = h_prev_anc[i];
        if (isfinite(hc) && isfinite(hp)) {
            dot_hp = fmaf(hc, hp, dot_hp);
            p_sq   = fmaf(hp, hp, p_sq);
            c_sq   = fmaf(hc, hc, c_sq);
        }
        /* Update shadow ancilla buffer in-place for next step */
        h_prev_anc[i] = isfinite(hc) ? hc : 0.0f;
    }

    /* Warp reductions for classical & entanglement metrics */
    l2_sq  = awzeal_warp_sum_f32(l2_sq);
    dot_hp = awzeal_warp_sum_f32(dot_hp);
    p_sq   = awzeal_warp_sum_f32(p_sq);
    c_sq   = awzeal_warp_sum_f32(c_sq);
    has_nan = __any_sync(0xFFFFFFFFu, has_nan != 0u) ? 1u : 0u;

    if (lane == 0) {
        sm_l2[wid]    = l2_sq;
        sm_dot[wid]   = dot_hp;
        sm_pnorm[wid] = p_sq;
        sm_cnorm[wid] = c_sq;
        sm_nan[wid]   = has_nan;
    }

    /* (b) Superposition assertion: Shannon entropy H = -sum p log p over logits_anc */
    float lmax = -1e30f;
    for (int i = tid; i < V_anc; i += blockDim.x) {
        float lv = logits_anc[i];
        if (isfinite(lv) && lv > lmax) lmax = lv;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, o));
    }
    if (lane == 0) sm_max[wid] = lmax;
    __syncthreads();

    float g_max = sm_max[0];
    if (tid == 0) {
        for (int w = 1; w < 8; w++) g_max = fmaxf(g_max, sm_max[w]);
        sm_max[0] = g_max;
    }
    __syncthreads();
    g_max = sm_max[0];

    float exp_sum = 0.0f;
    float exp_x   = 0.0f; /* sum exp(z) * z for 1-pass entropy: H = log(Z) - (sum p*z) */
    for (int i = tid; i < V_anc; i += blockDim.x) {
        float lv = logits_anc[i];
        if (isfinite(lv)) {
            float z = lv - g_max;
            float e = expf(z);
            exp_sum += e;
            exp_x   = fmaf(e, z, exp_x);
        }
    }
    exp_sum = awzeal_warp_sum_f32(exp_sum);
    exp_x   = awzeal_warp_sum_f32(exp_x);
    if (lane == 0) {
        sm_sum[wid] = exp_sum;
        sm_ent[wid] = exp_x;
    }
    __syncthreads();

    if (tid == 0) {
        float tot_l2 = 0.0f, tot_dot = 0.0f, tot_psq = 0.0f, tot_csq = 0.0f;
        uint32_t any_nan = 0u;
        float tot_Z = 0.0f, tot_ez = 0.0f;
        for (int w = 0; w < 8; w++) {
            tot_l2  += sm_l2[w];
            tot_dot += sm_dot[w];
            tot_psq += sm_pnorm[w];
            tot_csq += sm_cnorm[w];
            any_nan |= sm_nan[w];
            tot_Z   += sm_sum[w];
            tot_ez  += sm_ent[w];
        }

        float l2_norm = sqrtf(fmaxf(tot_l2, 0.0f));
        float denom = sqrtf(fmaxf(tot_psq * tot_csq, 1e-24f));
        float cos_sim = (tot_psq > 1e-18f && tot_csq > 1e-18f) ? (tot_dot / denom) : 0.0f;
        float entropy = (tot_Z > 1e-18f) ? (logf(tot_Z) - (tot_ez / tot_Z)) : 0.0f;
        if (entropy < 0.0f) entropy = 0.0f;

        /* Repetition stagnation tracking on GPU (zero host sync) */
        uint16_t rep_cnt = 0u;
        if (d_token_state != nullptr && d_curr_token != nullptr) {
            uint32_t tok = d_curr_token[0];
            if (step_idx > 0u && tok == d_token_state[0]) {
                d_token_state[1] += 1u;
            } else {
                d_token_state[0] = tok;
                d_token_state[1] = 1u;
            }
            rep_cnt = (uint16_t)(d_token_state[1] > 65535u ? 65535u : d_token_state[1]);
        }

        uint32_t syn_errs = (d_syndrome_errs != nullptr) ? d_syndrome_errs[0] : 0u;

        /* Emit 3-valued ternary monitor verdicts {-1, 0, +1} */
        int v_classical = AWZEAL_TRIT_PASS;
        if (any_nan != 0u || l2_norm > cfg.l2_fail_thresh) {
            v_classical = AWZEAL_TRIT_FAIL;
        } else if (l2_norm > cfg.l2_warn_thresh) {
            v_classical = AWZEAL_TRIT_WARN;
        }

        int v_superpos = AWZEAL_TRIT_PASS;
        if (entropy < cfg.ent_fail_thresh || rep_cnt >= cfg.rep_fail_count) {
            v_superpos = AWZEAL_TRIT_FAIL;
        } else if (entropy < cfg.ent_warn_thresh || rep_cnt >= cfg.rep_warn_count) {
            v_superpos = AWZEAL_TRIT_WARN;
        }

        int v_entangle = AWZEAL_TRIT_PASS;
        if (step_idx > 0u) {
            if (cos_sim > cfg.cos_fail_thresh) {
                v_entangle = AWZEAL_TRIT_FAIL;
            } else if (cos_sim > cfg.cos_warn_thresh) {
                v_entangle = AWZEAL_TRIT_WARN;
            }
        }

        /* Combine with Strong Kleene ternary conjunction + syndrome override */
        int verdict = awzeal_kleene_and(v_classical, awzeal_kleene_and(v_superpos, v_entangle));
        uint32_t actions = AWZEAL_ACTION_NONE;
        if (syn_errs > 0u) {
            verdict = AWZEAL_TRIT_FAIL;
            actions |= AWZEAL_ACTION_WEIGHT_CORRUPT | AWZEAL_ACTION_ABORT_STEP;
        }
        if (v_classical == AWZEAL_TRIT_FAIL) {
            actions |= AWZEAL_ACTION_ABORT_STEP;
        } else if (v_classical == AWZEAL_TRIT_WARN) {
            actions |= AWZEAL_ACTION_THINKGATE_SHED;
        }
        if (v_superpos == AWZEAL_TRIT_FAIL) {
            actions |= AWZEAL_ACTION_REP_PENALTY_NUDGE | AWZEAL_ACTION_LORA_CORRECTION;
        } else if (v_superpos == AWZEAL_TRIT_WARN) {
            actions |= AWZEAL_ACTION_REP_PENALTY_NUDGE;
        }
        if (v_entangle == AWZEAL_TRIT_FAIL) {
            actions |= AWZEAL_ACTION_LORA_CORRECTION;
        } else if (v_entangle == AWZEAL_TRIT_WARN) {
            actions |= AWZEAL_ACTION_THINKGATE_SHED;
        }

        AwzealShadowSlot *slot = ring + (step_idx & AWZEAL_SHADOW_RING_MASK);
        slot->step_idx      = step_idx;
        slot->verdict       = (int8_t)verdict;
        slot->v_classical   = (int8_t)v_classical;
        slot->v_superpos    = (int8_t)v_superpos;
        slot->v_entangle    = (int8_t)v_entangle;
        slot->action_flags  = actions;
        slot->syndrome_errs = syn_errs;
        slot->a1_tag        = awzeal_gate_a1_3(v_classical, v_superpos, v_entangle);
        slot->a2_tag        = awzeal_gate_a2_3(v_classical, v_superpos, v_entangle);
        slot->repeat_count  = rep_cnt;
        slot->l2_norm       = l2_norm;
        slot->entropy       = entropy;
        slot->cosine_sim    = cos_sim;
        __threadfence_system();
        slot->ready_seq     = step_idx + 1u;
    }
}

#endif /* __CUDACC__ */
