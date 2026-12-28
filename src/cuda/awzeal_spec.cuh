/* awzeal_spec.cuh — Speculative decoding (K-row parallel draft verification) for awzeal_qwen4_v2.
 *
 * Included at the END of the awzeal_qwen4_v2.cu translation unit by the wrapper TU
 * awzeal_qwen4_v2_spec.cu (so it can see Q4Engine / kernels). awzeal_qwen4_v2.cu itself is NOT modified.
 *
 * Model: Qwen4-35B-A3B hybrid (30 Gated-DeltaNet + 10 QSA attention layers, PLE dilated conv, QSA indexer).
 * Verification runs K consecutive tokens of ONE slot through a single batched forward (the same math as the
 * production chunked-prefill path, which is bit-identical per token to the B=1 decode path), producing
 * logits/argmax for ALL K rows. The batched MoE uses whatever dispatch the engine selected (expert-coalesced
 * `awzeal_moe_coalesced.cuh` by default), so the K rows share each active expert's weight read.
 *
 * Hybrid-state rollback: every per-slot recurrent state is checkpointed after EACH verify row inside the
 * (bit-identical copies of the) chunk kernels:
 *   - DeltaNet SSM state  [30][32][128][128] f32  (k_spec_deltanet_ck)
 *   - GDN conv1d tail      [30][3][8192]  f32     (k_spec_gdn_conv1d_ck)
 *   - PLE dilated-conv hist[9][8192]      f32     (k_spec_ple_conv_ck)
 *   - QSA indexer raw-key accumulator [10][4][128] (k_spec_kpool_ck) — a rejected row in the next pool group
 *     can overwrite acc[sub] of the committed group, so it MUST roll back too.
 * Committing n_keep < K rows copies checkpoint (n_keep-1) back into the slot. Attention KV + pooled QSA keys at
 * positions > committed pos need no rollback: rows only attend to positions <= their own, and every stale
 * KV/pool entry is rewritten by its real token before any later row can read it.
 *
 * Sampling (temp > 0): exact lossless speculative sampling (Leviathan et al. 2023) with a deterministic draft
 * q = delta(d): accept d with prob p(d), else sample from normalize(p - delta(d)) = p with d removed. p is the
 * SAME target distribution as k_sample_gpu_b (0.002*pmax candidate cutoff, top-p nucleus, Gumbel full-vocab
 * fallback when >512 candidates), so the output distribution equals non-speculative awzeal sampling.
 * Greedy (temp <= 0): accept while argmax(row r) == draft[r+1]; output is token-identical to B=1 decode.
 */
#pragma once

#ifndef SPEC_MAX_K
#define SPEC_MAX_K 16
#endif
/* Optional profiling hook (empty in production builds): SPEC_PROF_MARK(section_id) after each forward section. */
#ifndef SPEC_PROF_MARK
#define SPEC_PROF_MARK(sec) ((void)0)
#endif

#ifndef SPEC_ROUTING_SLOTS
#define SPEC_ROUTING_SLOTS 4
#endif

struct SpecCtx {
    Q4Engine *e;
    int max_k;
    size_t ssm_ck_stride;   /* floats per checkpoint = Q4_N_RECR*HV*S*S (identical layout to one slot) */
    size_t conv_ck_stride;  /* Q4_N_RECR*3*CH */
    size_t ple_ck_stride;   /* PLE_HIST*HC_DIM */
    size_t acc_ck_stride;   /* N_QSA*4*IDX_D */
    float *ck_ssm, *ck_conv, *ck_ple, *ck_acc;
    int32_t *d_draft_next;  /* [SPEC_MAX_K] */
    int32_t *d_emit;        /* [SPEC_MAX_K + 1]: [0]=n_emit, [1..n_emit]=tokens */
    float   *d_p, *d_u;     /* [SPEC_MAX_K] */
    int32_t *d_samp;        /* [SPEC_MAX_K] */
    uint64_t *d_seed;       /* [1] */
    float   *d_temp_topp;   /* [2] */
    int32_t *h_draft_next, *h_samp, *h_emit;
    float   *h_p, *h_u, *h_temp_topp;
    uint64_t *h_seed;
    struct {
        int             in_use;
        int             top_k;
        int             eq4_rescale;
        cudaGraph_t     graph[SPEC_MAX_K + 1];
        cudaGraphExec_t gexec[SPEC_MAX_K + 1];
        int             gready[SPEC_MAX_K + 1];
        int             graph_tried[SPEC_MAX_K + 1];
        int             graph_df2_sig[SPEC_MAX_K + 1];
    }               rgraphs[SPEC_ROUTING_SLOTS];
    /* stats */
    unsigned long long n_verify, n_rows, n_emit, n_rollback;
};

static SpecCtx *g_spec_ctx[8] = {0};

static SpecCtx *spec_get(void *handle) {
    for (int i = 0; i < 8; i++) if (g_spec_ctx[i] && g_spec_ctx[i]->e == (Q4Engine *)handle) return g_spec_ctx[i];
    return nullptr;
}

/* ------------------------------------------------------------------------------------------------
 * Checkpointing chunk kernels. Arithmetic is a verbatim copy of the v2 chunk kernels (same expression
 * trees => same FMA contraction => bit-identical outputs); the only additions are checkpoint stores and
 * reading the slot from d_slots[0] (so one CUDA graph per K serves every slot).
 * ------------------------------------------------------------------------------------------------ */
__global__ void k_spec_ple_conv_ck(
    float * __restrict__ ple_hist_base, const int32_t * __restrict__ d_slots,
    const float * __restrict__ norm_g, const uint16_t * __restrict__ w_bf16,
    const float * __restrict__ gated, float * __restrict__ res_hc, int C, int B,
    float * __restrict__ ck /* [K-1][9][C] */
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float *ple_hist_slot = ple_hist_base + (size_t)d_slots[0] * Q4_PLE_HIST * C;
    float h[9];
    #pragma unroll
    for (int k = 0; k < 9; k++) h[k] = ple_hist_slot[k * C + c];
    const uint16_t *wc = w_bf16 + c * 4;
    float w0 = d_bf16(wc[0]), w1 = d_bf16(wc[1]), w2 = d_bf16(wc[2]), w3 = d_bf16(wc[3]);
    for (int b = 0; b < B; b++) {
        float x3 = norm_g[(size_t)b * C + c];
        float y = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * x3;
        #pragma unroll
        for (int k = 0; k < 8; k++) h[k] = h[k + 1];
        h[8] = x3;
        res_hc[(size_t)b * C + c] += gated[(size_t)b * C + c] + d_silu(y);
        if (b < B - 1) {
            float *ckb = ck + (size_t)b * Q4_PLE_HIST * C;
            #pragma unroll
            for (int k = 0; k < 9; k++) ckb[k * C + c] = h[k];
        }
    }
    #pragma unroll
    for (int k = 0; k < 9; k++) ple_hist_slot[k * C + c] = h[k];
}

__global__ void k_spec_gdn_conv1d_ck(
    float * __restrict__ conv_base, size_t slot_stride, size_t layer_off,
    const int32_t * __restrict__ d_slots, const float * __restrict__ qkvz,
    const float * __restrict__ w_conv, float * __restrict__ out, int C, int B,
    float * __restrict__ ck, size_t ck_stride
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float *cs = conv_base + (size_t)d_slots[0] * slot_stride + layer_off;
    float s0 = cs[0 * C + c], s1 = cs[1 * C + c], s2 = cs[2 * C + c];
    const float *wc = w_conv + c * 4;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    for (int b = 0; b < B; b++) {
        float x3 = qkvz[(size_t)b * 12288 + c];
        float v = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x3;
        s0 = s1; s1 = s2; s2 = x3;
        out[(size_t)b * C + c] = d_silu(v);
        if (b < B - 1) {
            float *ckb = ck + (size_t)b * ck_stride + layer_off;
            ckb[0 * C + c] = s0; ckb[1 * C + c] = s1; ckb[2 * C + c] = s2;
        }
    }
    cs[0 * C + c] = s0; cs[1 * C + c] = s1; cs[2 * C + c] = s2;
}

__global__ void k_spec_deltanet_ck(
    float * __restrict__ ssm_base, size_t slot_stride, size_t layer_off,
    const int32_t * __restrict__ d_slots,
    const float * __restrict__ conv_o, const float * __restrict__ ba,
    const float * __restrict__ dt, const float * __restrict__ ssm_a,
    float * __restrict__ o_buf, int B,
    float * __restrict__ ck, size_t ck_stride
) {
    const int h   = blockIdx.x;
    const int jg  = blockIdx.y;
    const int tid = threadIdx.x;
    const int j   = jg * 32 + tid;
    const int hk  = h & 15;
    const float oscale = rsqrtf(128.0f);
    const float dth = dt[h], sah = ssm_a[h];
    float *state_slot = ssm_base + (size_t)d_slots[0] * slot_stride + layer_off;

    __shared__ float4 s_st[32][33]; /* 32 rows x 32 float4 (+1 bank pad): 100% coalesced load/ckpt/store */
    __shared__ float s_q[128], s_k[128];

    float4 *blk4 = (float4 *)(state_slot + ((size_t)h * 128 + jg * 32) * 128);
    #pragma unroll 4
    for (int r = 0; r < 32; r++) s_st[r][tid] = blk4[r * 32 + tid];
    __syncthreads();

    for (int b = 0; b < B; b++) {
        const float *co  = conv_o + (size_t)b * Q4_GDN_CH;
        const float *q   = co + hk * 128;
        const float *k   = co + 2048 + hk * 128;
        const float *v   = co + 4096 + h * 128;
        const float *bab = ba + (size_t)b * 64;

        #pragma unroll
        for (int m = 0; m < 4; m++) {
            s_q[m * 32 + tid] = q[m * 32 + tid];
            s_k[m * 32 + tid] = k[m * 32 + tid];
        }
        __syncthreads();

        const float beta = d_sigmoid(bab[h]);
        const float eg   = expf(d_softplus(bab[32 + h] + dth) * sah);
        float a = 0.0f;
        #pragma unroll 4
        for (int i4 = 0; i4 < 32; i4++) {
            float4 r = s_st[tid][i4];
            r.x *= eg; r.y *= eg; r.z *= eg; r.w *= eg;
            s_st[tid][i4] = r;
            int base = i4 << 2;
            a = fmaf(r.x, s_k[base + 0], a);
            a = fmaf(r.y, s_k[base + 1], a);
            a = fmaf(r.z, s_k[base + 2], a);
            a = fmaf(r.w, s_k[base + 3], a);
        }
        const float delta = (v[j] - a) * beta;
        float bv = 0.0f;
        #pragma unroll 4
        for (int i4 = 0; i4 < 32; i4++) {
            float4 r = s_st[tid][i4];
            int base = i4 << 2;
            r.x = fmaf(s_k[base + 0], delta, r.x);
            r.y = fmaf(s_k[base + 1], delta, r.y);
            r.z = fmaf(s_k[base + 2], delta, r.z);
            r.w = fmaf(s_k[base + 3], delta, r.w);
            s_st[tid][i4] = r;
            bv = fmaf(r.x, s_q[base + 0], bv);
            bv = fmaf(r.y, s_q[base + 1], bv);
            bv = fmaf(r.z, s_q[base + 2], bv);
            bv = fmaf(r.w, s_q[base + 3], bv);
        }
        o_buf[(size_t)b * Q4_GDN_VD + h * 128 + j] = bv * oscale;
        __syncthreads();
        if (b < B - 1) {
            float4 *ck_blk4 = (float4 *)(ck + (size_t)b * ck_stride + layer_off + ((size_t)h * 128 + jg * 32) * 128);
            #pragma unroll 4
            for (int r = 0; r < 32; r++) ck_blk4[r * 32 + tid] = s_st[r][tid];
            __syncthreads();
        }
    }
    #pragma unroll 4
    for (int r = 0; r < 32; r++) blk4[r * 32 + tid] = s_st[r][tid];
}

/* Sequential (chunk-mode) QSA indexer key pooling + per-row checkpoint of this layer's raw-key accumulator. */
__global__ void k_spec_kpool_ck(
    const float * __restrict__ k_raw, float * __restrict__ k_raw_acc_base,
    const float * __restrict__ idx_k_norm, __half * __restrict__ pool_k_base,
    const int32_t * __restrict__ d_page_table, int max_lpages, int q_slot,
    const int32_t * __restrict__ d_slots, const int32_t * __restrict__ d_positions,
    const int32_t * __restrict__ d_qsa_pool_thw0, const int32_t * __restrict__ d_slot_rope_delta,
    int B, float eps, float rope_base,
    float * __restrict__ ck, size_t ck_stride
) {
    const int i = threadIdx.x; /* 0..127 */
    __shared__ float s_v[128];
    __shared__ double s_rms[4];
    for (int b = 0; b < B; b++) {
        const int slot = d_slots[b];
        const int pos  = d_positions[b];
        const int sub  = pos & 3;
        float *acc = k_raw_acc_base + (((size_t)slot * Q4_N_QSA + q_slot) * 4) * Q4_QSA_IDX_D;
        const int32_t *thw0 = d_qsa_pool_thw0 ? (d_qsa_pool_thw0 + ((size_t)slot * Q4_N_QSA + q_slot) * 4) : nullptr;
        acc[sub * Q4_QSA_IDX_D + i] = k_raw[(size_t)b * Q4_QSA_IDX_D + i];
        __syncthreads();

        if (sub == 3) {
            float m = 0.25f * (acc[0 * Q4_QSA_IDX_D + i] + acc[1 * Q4_QSA_IDX_D + i] +
                               acc[2 * Q4_QSA_IDX_D + i] + acc[3 * Q4_QSA_IDX_D + i]);
            double sq = (double)m * (double)m;
            int lane = i & 31, wid = i >> 5;
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
            if (lane == 0) s_rms[wid] = sq;
            __syncthreads();
            if (i == 0) {
                double tot = s_rms[0] + s_rms[1] + s_rms[2] + s_rms[3];
                s_rms[0] = 1.0 / sqrt(tot / (double)Q4_QSA_IDX_D + (double)eps);
            }
            __syncthreads();
            s_v[i] = m * (float)s_rms[0] * idx_k_norm[i];
            __syncthreads();
            const int half_r = Q4_QSA_ROT >> 1;
            if (i < half_r) {
                int rpos = (thw0 && thw0[3] == pos - 3)
                    ? q4_imrope_select_pos(i, thw0[0], thw0[1], thw0[2])
                    : ((pos - 3) - (d_slot_rope_delta ? d_slot_rope_delta[slot] : 0));
                double theta = (double)rpos * pow((double)rope_base, -2.0 * (double)i / (double)Q4_QSA_ROT);
                float sn = sinf((float)theta), cs = cosf((float)theta);
                float x0 = s_v[i], x1 = s_v[i + half_r];
                s_v[i]          = x0 * cs - x1 * sn;
                s_v[i + half_r] = x0 * sn + x1 * cs;
            }
            __syncthreads();
            int lp   = pos >> 6;
            int p_in = (pos >> 2) & 15;
            int phys = d_page_table[(size_t)slot * max_lpages + lp];
            size_t poff = ((((size_t)phys * Q4_N_QSA + q_slot) * Q4_POOL_PER_PAGE) + p_in) * Q4_QSA_IDX_D + i;
            pool_k_base[poff] = __float2half(s_v[i]);
            __syncthreads();
        }
        if (b < B - 1) {
            float *ckb = ck + (size_t)b * ck_stride + ((size_t)q_slot * 4) * Q4_QSA_IDX_D;
            #pragma unroll
            for (int s = 0; s < 4; s++) ckb[s * Q4_QSA_IDX_D + i] = acc[s * Q4_QSA_IDX_D + i];
        }
        __syncthreads();
    }
}

/* ------------------------------------------------------------------------------------------------
 * Lossless speculative sampler. Grid = (K), Block = (256). For row r with draft token d = draft_next[r]
 * (-1 = no draft, i.e. plain sample), computes p_r(d) under EXACTLY k_sample_gpu_b's target distribution,
 * a uniform u_r for the accept test, and a sample from p_r with d removed (renormalized).
 * ------------------------------------------------------------------------------------------------ */
__global__ void k_spec_sample_b(
    const float * __restrict__ logits, const float * __restrict__ b_val, int V,
    const int32_t * __restrict__ draft_next, const float * __restrict__ temp_topp,
    const uint64_t * __restrict__ d_seed,
    float * __restrict__ out_p, float * __restrict__ out_u, int32_t * __restrict__ out_tok
) {
    const int b   = blockIdx.x;
    const int tid = threadIdx.x;
    const float temp = temp_topp[0];
    const float top_p = temp_topp[1];
    const int32_t d = draft_next[b];
    const uint64_t seed_b = d_seed[0] ^ ((uint64_t)(b + 1) * 0xD1B54A32D192ED03ULL);

    __shared__ float s_mv[256];
    s_mv[tid] = b_val[(size_t)b * 256 + tid];
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_mv[tid + s] > s_mv[tid]) s_mv[tid] = s_mv[tid + s];
        __syncthreads();
    }
    const float max_v = s_mv[0];
    const float inv_t = 1.0f / temp;
    const float *row  = logits + (size_t)b * V;

    __shared__ float    s_sc[512];
    __shared__ int32_t  s_id[512];
    __shared__ uint32_t s_cnt;
    __shared__ double   s_red[256];
    if (tid == 0) s_cnt = 0u;
    __syncthreads();
    const float cutoff = max_v + temp * (-6.2146f);
    for (int i = tid; i < V; i += 256) {
        float v = row[i];
        if (v >= cutoff) {
            uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < 512u) { s_sc[pos] = v; s_id[pos] = i; }
        }
    }
    __syncthreads();
    const uint32_t cnt = s_cnt;
    const uint64_t ru = q4_splitmix64(seed_b ^ 0xA5A5A5A5A5A5A5A5ULL);
    const float u_acc = (float)(ru >> 40) * (1.0f / 16777216.0f); /* [0, 1 - 2^-24], exact in fp32 */

    if (cnt > 512u) {
        /* Flat distribution: base sampler = full-vocab softmax(logits/T) via Gumbel-max (no top-p). */
        double part = 0.0;
        for (int i = tid; i < V; i += 256) part += (double)expf((row[i] - max_v) * inv_t);
        s_red[tid] = part;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }
        const double Z = s_red[0];
        __syncthreads();
        float best_g = -3.0e38f; int32_t best_i = 0;
        for (int i = tid; i < V; i += 256) {
            if (i == d) continue;
            uint64_t r = q4_splitmix64(seed_b ^ ((uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL));
            float u = (float)((r >> 40) + 1u) * (1.0f / 16777217.0f);
            float g = (row[i] - max_v) * inv_t - logf(-logf(u));
            if (g > best_g) { best_g = g; best_i = i; }
        }
        __syncthreads();
        s_sc[tid] = best_g; s_id[tid] = best_i;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && s_sc[tid + s] > s_sc[tid]) { s_sc[tid] = s_sc[tid + s]; s_id[tid] = s_id[tid + s]; }
            __syncthreads();
        }
        if (tid == 0) {
            out_tok[b] = s_id[0];
            out_p[b] = (d >= 0 && d < V) ? (float)((double)expf((row[d] - max_v) * inv_t) / Z) : 0.0f;
            out_u[b] = u_acc;
        }
        return;
    }

    uint32_t P = 2u;
    while (P < cnt && P < 512u) P <<= 1;
    for (uint32_t i = cnt + tid; i < P; i += 256u) { s_sc[i] = -3.0e38f; s_id[i] = 0x7FFFFFFF; }
    __syncthreads();
    for (uint32_t k = 2u; k <= P; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t idx = tid; idx < P; idx += 256u) {
                uint32_t ixj = idx ^ j;
                if (ixj > idx) {
                    float va = s_sc[idx], vb = s_sc[ixj];
                    int32_t ia = s_id[idx], ib = s_id[ixj];
                    int a_better = (va > vb) || (va == vb && ia < ib);
                    int want_desc = ((idx & k) == 0u);
                    if ((want_desc && !a_better) || (!want_desc && a_better)) {
                        s_sc[idx] = vb; s_id[idx] = ib;
                        s_sc[ixj] = va; s_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0) {
        float sum_p = 0.0f;
        for (uint32_t i = 0; i < cnt; i++) {
            float p = expf((s_sc[i] - max_v) * inv_t);
            s_sc[i] = p;
            sum_p += p;
        }
        uint32_t n_nuc = cnt;
        float nuc_sum = sum_p;
        if (top_p > 0.0f && top_p < 1.0f && cnt > 1u) {
            float target = top_p * sum_p;
            float acc = 0.0f;
            for (uint32_t i = 0; i < cnt; i++) {
                acc += s_sc[i];
                n_nuc = i + 1u;
                if (acc >= target) break;
            }
            nuc_sum = acc;
        }
        /* p(d) in the nucleus (renormalized), and residual mass without d */
        double pd_raw = 0.0;
        for (uint32_t i = 0; i < n_nuc; i++) if (s_id[i] == d) { pd_raw = (double)s_sc[i]; break; }
        double rem = (double)nuc_sum - pd_raw;
        int32_t chosen = (s_id[0] == d && n_nuc > 1u) ? s_id[1] : s_id[0];
        if (rem > 0.0) {
            uint64_t r64 = q4_splitmix64(seed_b);
            double u = ((double)(r64 >> 11) * (1.0 / 9007199254740992.0)) * rem;
            double cum = 0.0;
            int32_t last = chosen;
            for (uint32_t i = 0; i < n_nuc; i++) {
                if (s_id[i] == d) continue;
                last = s_id[i];
                cum += (double)s_sc[i];
                if (u <= cum) { chosen = s_id[i]; break; }
                chosen = last;
            }
        }
        out_tok[b] = chosen;
        out_p[b] = (float)(pd_raw / (double)nuc_sum);
        out_u[b] = u_acc;
    }
}

/* Exact-B GEMM launcher for K-row speculative verify (eliminates dead-lane loops/branches at K=3,5,6,7
 * while compiling from the exact same k_gemm_*_b<B> template => bit-identical FMA order, max|dlogit|==0). */
#define SPEC_LAUNCH_GEMM_EXACT(BM) do { \
    if      (wtype == GGML_Q4_K) k_gemm_q4k_b<BM><<<blocks, tpb, 0, st>>>((const block_q4_K *)W, X, Y, M, K, BM); \
    else if (wtype == GGML_Q6_K) k_gemm_q6k_b<BM><<<blocks, tpb, 0, st>>>((const block_q6_K *)W, X, Y, M, K, BM); \
    else if (wtype == GGML_BF16) k_gemm_bf16_b<BM><<<blocks, tpb, 0, st>>>((const uint16_t *)W, X, Y, M, K, BM, scale); \
    else if (wtype == GGML_F32)  k_gemm_f32_b<BM><<<blocks, tpb, 0, st>>>((const float *)W, X, Y, M, K, BM); \
} while (0)

static inline void launch_gemm_spec_b(const void *W, int wtype, const float *X, float *Y, int M, int K, int B, float scale, cudaStream_t st) {
    static int exact_on = -1;
    if (exact_on < 0) { const char *v = getenv("AWZEAL_SPEC_EXACT_GEMM"); exact_on = (!v || atoi(v) != 0) ? 1 : 0; }
    if (!exact_on || B < 1 || B > 16) {
        launch_gemm_b(W, wtype, X, Y, M, K, B, scale, st);
        return;
    }
    int blocks = (M + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
    int tpb = WARPS_PER_BLK * 32;
    switch (B) {
        case 1:  SPEC_LAUNCH_GEMM_EXACT(1);  break;
        case 2:  SPEC_LAUNCH_GEMM_EXACT(2);  break;
        case 3:  SPEC_LAUNCH_GEMM_EXACT(3);  break;
        case 4:  SPEC_LAUNCH_GEMM_EXACT(4);  break;
        case 5:  SPEC_LAUNCH_GEMM_EXACT(5);  break;
        case 6:  SPEC_LAUNCH_GEMM_EXACT(6);  break;
        case 7:  SPEC_LAUNCH_GEMM_EXACT(7);  break;
        case 8:  SPEC_LAUNCH_GEMM_EXACT(8);  break;
        case 10: SPEC_LAUNCH_GEMM_EXACT(10); break;
        case 12: SPEC_LAUNCH_GEMM_EXACT(12); break;
        case 16: SPEC_LAUNCH_GEMM_EXACT(16); break;
        default: launch_gemm_b(W, wtype, X, Y, M, K, B, scale, st); break;
    }
}
#undef SPEC_LAUNCH_GEMM_EXACT

static inline int spec_moec_ch(int B) {
    static int env = -1;
    /* Cap at ch=4 (zero register spill in fused gate+up PTQ1_0 kernel; ch=8 spills on K=8..16). */
    if (env < 0) { const char *v = getenv("AWZEAL_SPEC_MOEC_CH"); env = v ? atoi(v) : 0; }
    if (env > 0) return env;
    return B <= 2 ? 2 : 4;
}

/* On-GPU greedy accept + fused vectorized conditional rollback (avoids post-sync D2D round-trip). */
__global__ void k_spec_greedy_accept(
    const int32_t * __restrict__ out_toks,
    const int32_t * __restrict__ draft_next,
    int K,
    int32_t * __restrict__ d_emit
) {
    if (threadIdx.x != 0) return;
    int n_acc = 0;
    while (n_acc < K - 1 && out_toks[n_acc] == draft_next[n_acc]) {
        d_emit[1 + n_acc] = draft_next[n_acc];
        n_acc++;
    }
    d_emit[1 + n_acc] = out_toks[n_acc];
    d_emit[0] = n_acc + 1;
}

__global__ void k_spec_restore_cond_f4(
    const int32_t * __restrict__ d_emit, int K, int slot,
    float4 * __restrict__ ssm_base,  const float4 * __restrict__ ck_ssm,  size_t ssm_f4,
    float4 * __restrict__ conv_base, const float4 * __restrict__ ck_conv, size_t conv_f4,
    float4 * __restrict__ ple_base,  const float4 * __restrict__ ck_ple,  size_t ple_f4,
    float4 * __restrict__ acc_base,  const float4 * __restrict__ ck_acc,  size_t acc_f4
) {
    int n_keep = d_emit[0];
    if (n_keep >= K || n_keep < 1) return;
    size_t idx = (size_t)(n_keep - 1);
    size_t tot = ssm_f4 + conv_f4 + ple_f4 + acc_f4;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < tot; i += stride) {
        if (i < ssm_f4) {
            ssm_base[(size_t)slot * ssm_f4 + i] = ck_ssm[idx * ssm_f4 + i];
        } else if (i < ssm_f4 + conv_f4) {
            size_t j = i - ssm_f4;
            conv_base[(size_t)slot * conv_f4 + j] = ck_conv[idx * conv_f4 + j];
        } else if (i < ssm_f4 + conv_f4 + ple_f4) {
            size_t j = i - ssm_f4 - conv_f4;
            ple_base[(size_t)slot * ple_f4 + j] = ck_ple[idx * ple_f4 + j];
        } else {
            size_t j = i - ssm_f4 - conv_f4 - ple_f4;
            acc_base[(size_t)slot * acc_f4 + j] = ck_acc[idx * acc_f4 + j];
        }
    }
}

/* Router top-k truncation helper for zero-VRAM self-speculation microbenchmarks (top_k_exp in 1..7). */
__global__ void k_spec_truncate_topk(int32_t * __restrict__ topk_ids, float * __restrict__ topk_w, int B, int top_k_exp) {
    int b = blockIdx.x;
    if (threadIdx.x != 0 || b >= B) return;
    int32_t *ids = topk_ids + (size_t)b * Q4_TOPK;
    float   *ws  = topk_w   + (size_t)b * Q4_TOPK;
    float sum = 0.0f;
    for (int k = 0; k < top_k_exp; k++) sum += ws[k];
    float inv = (sum > 1e-12f) ? (1.0f / sum) : 1.0f;
    for (int k = 0; k < top_k_exp; k++) ws[k] *= inv;
    for (int k = top_k_exp; k < Q4_TOPK; k++) {
        ids[k] = ids[0];
        ws[k]  = 0.0f;
    }
}

/* ------------------------------------------------------------------------------------------------
 * K-row single-slot verify forward. Mirror of run_forward_b(e, K, is_chunk=1, slot, logits_mode=1):
 * the three stateful chunk branches + indexer kpool are swapped for the checkpointing kernels above and the
 * slot comes from d_slots[0]. Everything else (HC, GEMMs, QSA attention, MoE dispatch incl. coalesced/LB2,
 * head + argmax) is the identical call sequence. KEEP IN SYNC with run_forward_b (parity test catches drift).
 * ------------------------------------------------------------------------------------------------ */
static void run_forward_spec(Q4Engine *e, SpecCtx *sc, int B) {
    cudaStream_t st = e->stream;
    const float inv_hc = 1.0f / (float)Q4_HC;
    const size_t gdn_conv_slot_stride = (size_t)Q4_N_RECR * 3 * Q4_GDN_CH;
    const size_t gdn_ssm_slot_stride  = (size_t)Q4_N_RECR * Q4_GDN_HV * Q4_GDN_S * Q4_GDN_S;
    const int mch = spec_moec_ch(B);

    k_embed_q4k_to_hc_b<<<dim3(Q4_E >> 8, B), 256, 0, st>>>(
        (const block_q4_K *)e->tok_embd, e->d_toks, nullptr, nullptr, e->d_res_hc, Q4_E, Q4_HC);
    SPEC_PROF_MARK(0);

    for (int il = 0; il < Q4_N_LAYERS; il++) {
        const Q4Layer *L = &e->L[il];

        if (L->is_ple) {
            launch_gemm_spec_b(L->ple_key,   L->ple_key_t,   e->d_ple_emb, e->d_ple_key, Q4_HC_DIM, Q4_E, B, 1.0f, st);
            launch_gemm_spec_b(L->ple_value, L->ple_value_t, e->d_ple_emb, e->d_ple_val, Q4_E,      Q4_E, B, 1.0f, st);
            k_grouped_rmsnorm_b<<<dim3(Q4_HC, B), 256, 0, st>>>(e->d_ple_key, L->ple_norm_key,   e->d_ple_key_n, Q4_E, Q4_HC, e->eps);
            k_grouped_rmsnorm_b<<<dim3(Q4_HC, B), 256, 0, st>>>(e->d_res_hc,  L->ple_norm_query, e->d_ple_qry_n, Q4_E, Q4_HC, e->eps);
            k_ple_gate_value_b<<<dim3(Q4_HC, B), 256, 0, st>>>(e->d_ple_key_n, e->d_ple_qry_n, e->d_ple_val, e->d_ple_gated, Q4_E);
            k_grouped_rmsnorm_b<<<dim3(Q4_HC, B), 256, 0, st>>>(e->d_ple_gated, L->ple_norm_conv, e->d_ple_norm_g, Q4_E, Q4_HC, e->eps);
            k_spec_ple_conv_ck<<<Q4_HC_DIM / 256, 256, 0, st>>>(
                e->d_ple_hist, e->d_slots, e->d_ple_norm_g, L->ple_conv1d, e->d_ple_gated, e->d_res_hc, Q4_HC_DIM, B, sc->ck_ple);
            SPEC_PROF_MARK(1);
        }

        k_grouped_rmsnorm_b<<<dim3(Q4_HC, B), 256, 0, st>>>(e->d_res_hc, L->hc_attn_norm, e->d_xn, Q4_E, Q4_HC, e->eps);
        launch_gemm_spec_b(L->hc_attn_down_inject, GGML_BF16, e->d_xn, e->d_lo_inj, Q4_HC_LR + Q4_HC, Q4_HC_DIM, B, inv_hc, st);
        k_silu_compact_b<<<B, 256, 0, st>>>(e->d_lo_inj, e->d_cur_rot, Q4_HC_LR, Q4_HC_LR + Q4_HC);
        launch_gemm_spec_b(L->hc_attn_up, GGML_BF16, e->d_cur_rot, e->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, B, 1.0f, st);
        k_hc_pre_mix_b<<<dim3(Q4_E / 256, B), 256, 0, st>>>(e->d_xn, e->d_hc_gate, e->d_cur, Q4_E, Q4_HC);
#ifndef AWZEAL_NO_DFLASH2
        if (e->dflash2) q4_df2_capture_layer_hook(e, il, B, st);
#endif
        SPEC_PROF_MARK(2);

        if (L->is_recr) {
            launch_gemm_spec_b(L->attn_qkv_gate, L->attn_qkv_gate_t, e->d_cur, e->d_qkvz, 12288, Q4_E, B, 1.0f, st);
            launch_gemm_spec_b(L->ssm_beta_alpha, GGML_BF16, e->d_cur, e->d_ba, 64, Q4_E, B, 1.0f, st);
            SPEC_PROF_MARK(3);
            size_t conv_loff = (size_t)L->slot * 3 * Q4_GDN_CH;
            size_t ssm_loff  = (size_t)L->slot * Q4_GDN_HV * Q4_GDN_S * Q4_GDN_S;
            k_spec_gdn_conv1d_ck<<<Q4_GDN_CH / 256, 256, 0, st>>>(
                e->d_gdn_conv, gdn_conv_slot_stride, conv_loff, e->d_slots, e->d_qkvz, L->ssm_conv1d, e->d_wconv,
                Q4_GDN_CH, B, sc->ck_conv, sc->conv_ck_stride);
            k_gdn_l2norm_heads_b<<<dim3(2 * Q4_GDN_HK, B), 128, 0, st>>>(e->d_wconv, Q4_GDN_CH, Q4_GDN_S, e->eps);
            k_spec_deltanet_ck<<<dim3(Q4_GDN_HV, 4), 32, 0, st>>>(
                e->d_gdn_ssm, gdn_ssm_slot_stride, ssm_loff, e->d_slots, e->d_wconv, e->d_ba, L->ssm_dt, L->ssm_a,
                e->d_o, B, sc->ck_ssm, sc->ssm_ck_stride);
            SPEC_PROF_MARK(4);
            k_gdn_rmsnorm_gate_b<<<dim3(Q4_GDN_HV, B), Q4_GDN_S, 0, st>>>(e->d_o, L->ssm_norm, e->d_qkvz, e->eps);
            launch_gemm_spec_b(L->ssm_out, L->ssm_out_t, e->d_o, e->d_blk_out, Q4_E, Q4_GDN_VD, B, 1.0f, st);
            SPEC_PROF_MARK(5);
        } else {
            launch_gemm_spec_b(L->attn_q, L->attn_q_t, e->d_cur, e->d_q_full, 8192, Q4_E, B, 1.0f, st);
            launch_gemm_spec_b(L->attn_k, L->attn_k_t, e->d_cur, e->d_k_cur,  512,  Q4_E, B, 1.0f, st);
            launch_gemm_spec_b(L->attn_v, L->attn_v_t, e->d_cur, e->d_v_cur,  512,  Q4_E, B, 1.0f, st);

            k_qsa_qk_norm_rope_kv_paged_b<<<dim3(Q4_QSA_HQ + Q4_QSA_HKV, B), Q4_QSA_HD, 0, st>>>(
                e->d_q_full, e->d_k_cur, e->d_v_cur, L->attn_q_norm, L->attn_k_norm,
                e->d_kv_kq, e->d_kv_ks, e->d_kv_vq, e->d_kv_vs, e->d_kv_k16, e->d_kv_v16,
                e->d_page_table, e->max_lpages, L->slot, e->kv_quant,
                e->d_slots, e->d_positions, nullptr, e->d_slot_rope_delta, e->eps, e->rope_base);

            if (L->idx_k_proj && L->idx_q_proj) {
                launch_gemm_spec_b(L->idx_k_proj, GGML_BF16, e->d_cur, e->d_idx_k, Q4_QSA_IDX_D, Q4_E, B, 1.0f, st);
                k_spec_kpool_ck<<<1, Q4_QSA_IDX_D, 0, st>>>(
                    e->d_idx_k, e->d_qsa_k_raw_acc, L->idx_k_norm, e->d_pool_k,
                    e->d_page_table, e->max_lpages, L->slot, e->d_slots, e->d_positions,
                    e->d_qsa_pool_thw0, e->d_slot_rope_delta,
                    B, e->eps, e->rope_base, sc->ck_acc, sc->acc_ck_stride);
                launch_gemm_spec_b(L->idx_q_proj, GGML_BF16, e->d_cur, e->d_idx_q, Q4_QSA_IDX_H * Q4_QSA_IDX_D, Q4_E, B, 1.0f, st);
                k_qsa_indexer_q_norm_rope_b<<<dim3(Q4_QSA_IDX_H, B), Q4_QSA_IDX_D, 0, st>>>(
                    e->d_idx_q, L->idx_q_norm, e->d_slots, e->d_positions,
                    nullptr, e->d_slot_rope_delta, e->eps, e->rope_base);
                k_qsa_idx_zero_meta_b<<<dim3(4, B), 256, 0, st>>>(e->d_idx_max_u, e->d_idx_hist, e->d_idx_cnt);
                k_qsa_idx_score_b<<<dim3(64, B), 256, 0, st>>>(
                    e->d_idx_q, e->d_pool_k, e->d_page_table, e->max_lpages, L->slot,
                    e->d_slots, e->d_positions, e->d_idx_scores, e->d_idx_max_u, e->max_pools);
                k_qsa_idx_hist_b<<<dim3(64, B), 256, 0, st>>>(
                    e->d_idx_scores, e->d_idx_max_u, e->d_positions, e->d_idx_hist, e->max_pools);
                k_qsa_idx_find_thresh_b<<<B, 1, 0, st>>>(
                    e->d_idx_hist, e->d_idx_max_u, e->d_positions, e->d_idx_tbin, e->d_idx_eqb);
#if defined(AWZEAL_DET_TOPK) && !defined(SPEC_LEGACY_GATHER)
                /* unified build: verify rows MUST use the same deterministic Top-512 selection as the decode /
                 * prefill path (run_forward_b), otherwise above 2052 tokens (> 512 pools) the K verify rows pick a
                 * different pool order/tie set than B=1 decode and greedy parity breaks (max|dlogit| != 0). */
                det_topk_gather512(e->d_idx_scores, e->d_idx_max_u, e->d_positions, e->d_idx_tbin,
                    e->d_idx_eqb, e->d_sel_pools, e->max_pools, B, st);
#else
                k_qsa_idx_gather512_b<<<dim3(64, B), 256, 0, st>>>(
                    e->d_idx_scores, e->d_idx_max_u, e->d_positions, e->d_idx_tbin,
                    e->d_idx_eqb, e->d_idx_cnt, e->d_sel_pools, e->max_pools);
#endif
            }

            k_qsa_flash_split_paged_b<<<dim3(Q4_QSA_HQ, Q4_FLASH_SPLITS, B), 256, 0, st>>>(
                e->d_q_full, e->d_kv_kq, e->d_kv_ks, e->d_kv_vq, e->d_kv_vs, e->d_kv_k16, e->d_kv_v16,
                e->d_page_table, e->d_sel_pools, e->max_lpages, L->slot, e->kv_quant,
                e->d_slots, e->d_positions, e->d_part_m, e->d_part_l, e->d_part_o);
            k_qsa_flash_merge_gate_b<<<dim3(Q4_QSA_HQ, B), Q4_QSA_HD, 0, st>>>(
                e->d_part_m, e->d_part_l, e->d_part_o, e->d_q_full, e->d_o, e->kv_quant);
            launch_gemm_spec_b(L->attn_output, L->attn_output_t, e->d_o, e->d_blk_out, Q4_E, 4096, B, 1.0f, st);
            SPEC_PROF_MARK(6);
        }

        k_hc_combine_b<<<dim3(Q4_E / 256, B), 256, 0, st>>>(
            e->d_res_hc, e->d_blk_out, e->d_lo_inj, Q4_E, Q4_HC, Q4_HC_LR + Q4_HC, Q4_HC_LR);

        k_grouped_rmsnorm_b<<<dim3(Q4_HC, B), 256, 0, st>>>(e->d_res_hc, L->hc_ffn_norm, e->d_xn, Q4_E, Q4_HC, e->eps);
        launch_gemm_spec_b(L->hc_ffn_down_inject, GGML_BF16, e->d_xn, e->d_lo_inj, Q4_HC_LR + Q4_HC, Q4_HC_DIM, B, inv_hc, st);
        k_silu_compact_b<<<B, 256, 0, st>>>(e->d_lo_inj, e->d_cur_rot, Q4_HC_LR, Q4_HC_LR + Q4_HC);
        launch_gemm_spec_b(L->hc_ffn_up, GGML_BF16, e->d_cur_rot, e->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, B, 1.0f, st);
        k_hc_pre_mix_b<<<dim3(Q4_E / 256, B), 256, 0, st>>>(e->d_xn, e->d_hc_gate, e->d_cur, Q4_E, Q4_HC);

        launch_gemm_spec_b(L->ffn_gate_inp, GGML_F32, e->d_cur, e->d_router, e->n_exp, Q4_E, B, 1.0f, st);
        k_moe_router_select_and_shgate_b<<<B, 256, 0, st>>>(
            e->d_router, L->ffn_gate_inp_shexp, e->d_cur, e->d_topk_ids, e->d_topk_w, e->d_sh_gate,
            e->n_exp, e->moe_top_k, e->moe_eq4_rescale);
        SPEC_PROF_MARK(7);
        q4_launch_moe_routed_and_shared(e, L, il, B, mch, st);

        SPEC_PROF_MARK(8);
        k_hc_combine_b<<<dim3(Q4_E / 256, B), 256, 0, st>>>(
            e->d_res_hc, e->d_blk_out, e->d_lo_inj, Q4_E, Q4_HC, Q4_HC_LR + Q4_HC, Q4_HC_LR);
        SPEC_PROF_MARK(9);
    }

    /* logits + argmax for ALL K rows */
    k_grouped_rmsnorm_b<<<dim3(Q4_HC, B), 256, 0, st>>>(e->d_res_hc, e->out_hc_norm, e->d_xn, Q4_E, Q4_HC, e->eps);
    launch_gemm_spec_b(e->out_hc_down, GGML_BF16, e->d_xn, e->d_lo_inj, Q4_HC_LR, Q4_HC_DIM, B, inv_hc, st);
    k_silu_inplace_b<<<dim3(1, B), 256, 0, st>>>(e->d_lo_inj, Q4_HC_LR, Q4_HC_LR);
    launch_gemm_spec_b(e->out_hc_up, GGML_BF16, e->d_lo_inj, e->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, B, 1.0f, st);
    k_hc_pre_mix_b<<<dim3(Q4_E / 256, B), 256, 0, st>>>(e->d_xn, e->d_hc_gate, e->d_cur, Q4_E, Q4_HC);
    launch_gemm_spec_b(e->output_w, e->output_w_t, e->d_cur, e->d_logits, Q4_VOCAB, Q4_E, B, 1.0f, st);
    k_argmax_stage1_b<<<dim3(256, B), 256, 0, st>>>(e->d_logits, Q4_VOCAB, e->d_am_val, e->d_am_idx);
    k_argmax_stage2_b<<<B, 256, 0, st>>>(e->d_am_val, e->d_am_idx, 256, e->d_out_toks);
    SPEC_PROF_MARK(10);
}

/* Host helper: stage K rows of one slot into the engine's input buffers (no sync). */
static int spec_stage_inputs(Q4Engine *e, int slot, const int32_t *toks, int start_pos, int K,
                             const void *ple_mmap, const int32_t *ple_rows) {
    int rc = ensure_slot_pages(e, slot, start_pos + K - 1);
    if (rc < 0) return rc - 100;
#ifdef AWZEAL_PREFIX_KV_BUILD
    /* K speculative rows write KV/pool at [start_pos, start_pos+K-1]; rejected rows are rolled back only in the
     * recurrent state, their KV stays as stale-but-unread garbage. Guarantee none of it can land in a page shared
     * with a fork sibling / donor / radix entry. */
    if (pkv_cow_range(e, slot, start_pos, start_pos + K - 1) < 0) return -103;
#endif
    gather_ple_batch(ple_mmap, e->ple_type, ple_rows, K, e->h_ple_emb);
    for (int b = 0; b < K; b++) {
        e->h_toks[b] = toks[b];
        e->h_slots[b] = slot;
        e->h_positions[b] = start_pos + b;
    }
    cudaMemcpyAsync(e->d_ple_emb,   e->h_ple_emb,   (size_t)K * Q4_E * sizeof(float), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->d_toks,      e->h_toks,      (size_t)K * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->d_slots,     e->h_slots,     (size_t)K * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->d_positions, e->h_positions, (size_t)K * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    return 0;
}

static void spec_launch_forward(Q4Engine *e, SpecCtx *sc, int K) {
    int cur_df2_sig = 0;
#ifndef AWZEAL_NO_DFLASH2
    if (e->dflash2 && q4_df2_is_ready(e)) {
        cur_df2_sig = 1 ^ (e->df2_cap_layers[0] << 2) ^ (e->df2_cap_layers[4] << 8);
    }
#endif
    int slot = -1;
    for (int s = 0; s < SPEC_ROUTING_SLOTS; s++) {
        if (sc->rgraphs[s].in_use &&
            sc->rgraphs[s].top_k == e->moe_top_k &&
            sc->rgraphs[s].eq4_rescale == e->moe_eq4_rescale) {
            slot = s;
            break;
        }
    }
    if (slot < 0) {
        for (int s = 0; s < SPEC_ROUTING_SLOTS; s++) {
            if (!sc->rgraphs[s].in_use) {
                memset(&sc->rgraphs[s], 0, sizeof(sc->rgraphs[s]));
                sc->rgraphs[s].in_use = 1;
                sc->rgraphs[s].top_k = e->moe_top_k;
                sc->rgraphs[s].eq4_rescale = e->moe_eq4_rescale;
                slot = s;
                break;
            }
        }
    }
    if (slot < 0) {
        run_forward_spec(e, sc, K);
        return;
    }
    auto *rg = &sc->rgraphs[slot];
    if (rg->gready[K] && rg->graph_df2_sig[K] != cur_df2_sig) {
        cudaGraphExecDestroy(rg->gexec[K]);
        cudaGraphDestroy(rg->graph[K]);
        rg->gready[K] = 0;
        rg->graph_tried[K] = 0;
    }
    if (!rg->graph_tried[K] && getenv("AWZEAL_SPEC_NO_GRAPH") == nullptr) {
        rg->graph_tried[K] = 1;
        rg->graph_df2_sig[K] = cur_df2_sig;
        cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal);
        run_forward_spec(e, sc, K);
        cudaError_t err = cudaStreamEndCapture(e->stream, &rg->graph[K]);
        if (err == cudaSuccess && cudaGraphInstantiate(&rg->gexec[K], rg->graph[K], 0) == cudaSuccess) {
            rg->gready[K] = 1;
        } else {
            fprintf(stderr, "[awzeal-spec] CUDA graph K=%d (top_k=%d eq4=%d) capture failed (%s) -> eager launches\n",
                    K, e->moe_top_k, e->moe_eq4_rescale, cudaGetErrorString(err));
            cudaGetLastError();
        }
    }
    if (rg->gready[K]) cudaGraphLaunch(rg->gexec[K], e->stream);
    else run_forward_spec(e, sc, K);
}

/* Copy checkpoint idx (state after verify row idx) back into the slot's live recurrent state. */
static void spec_restore_ckpt(Q4Engine *e, SpecCtx *sc, int slot, int idx) {
    cudaStream_t st = e->stream;
    cudaMemcpyAsync(e->d_gdn_ssm + (size_t)slot * sc->ssm_ck_stride, sc->ck_ssm + (size_t)idx * sc->ssm_ck_stride,
                    sc->ssm_ck_stride * sizeof(float), cudaMemcpyDeviceToDevice, st);
    cudaMemcpyAsync(e->d_gdn_conv + (size_t)slot * sc->conv_ck_stride, sc->ck_conv + (size_t)idx * sc->conv_ck_stride,
                    sc->conv_ck_stride * sizeof(float), cudaMemcpyDeviceToDevice, st);
    cudaMemcpyAsync(e->d_ple_hist + (size_t)slot * sc->ple_ck_stride, sc->ck_ple + (size_t)idx * sc->ple_ck_stride,
                    sc->ple_ck_stride * sizeof(float), cudaMemcpyDeviceToDevice, st);
    cudaMemcpyAsync(e->d_qsa_k_raw_acc + (size_t)slot * sc->acc_ck_stride, sc->ck_acc + (size_t)idx * sc->acc_ck_stride,
                    sc->acc_ck_stride * sizeof(float), cudaMemcpyDeviceToDevice, st);
}

/* =========================== Extern "C" spec API =========================== */
extern "C" {

void q4_spec_free(void *handle);

/* Allocate checkpoint buffers for verify widths up to max_k (2..SPEC_MAX_K). VRAM ~= (max_k-1) * 66 MiB. */
int q4_spec_init(void *handle, int max_k) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e) return -1;
    if (max_k < 2) max_k = 2;
    if (max_k > SPEC_MAX_K) max_k = SPEC_MAX_K;
    if (max_k > Q4_MAX_B) max_k = Q4_MAX_B;
    if (SpecCtx *existing = spec_get(handle)) {
        if (existing->max_k >= max_k) return 0;
        q4_spec_free(handle);
    }
    int free_i = -1;
    for (int i = 0; i < 8; i++) if (!g_spec_ctx[i]) { free_i = i; break; }
    if (free_i < 0) return -2;
    SpecCtx *sc = (SpecCtx *)calloc(1, sizeof(SpecCtx));
    sc->e = e;
    sc->max_k = max_k;
    sc->ssm_ck_stride  = (size_t)Q4_N_RECR * Q4_GDN_HV * Q4_GDN_S * Q4_GDN_S;
    sc->conv_ck_stride = (size_t)Q4_N_RECR * 3 * Q4_GDN_CH;
    sc->ple_ck_stride  = (size_t)Q4_PLE_HIST * Q4_HC_DIM;
    sc->acc_ck_stride  = (size_t)Q4_N_QSA * 4 * Q4_QSA_IDX_D;
    const size_t nck = (size_t)(max_k - 1);
    if (cudaMalloc(&sc->ck_ssm,  nck * sc->ssm_ck_stride  * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc->ck_conv, nck * sc->conv_ck_stride * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc->ck_ple,  nck * sc->ple_ck_stride  * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc->ck_acc,  nck * sc->acc_ck_stride  * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc->d_draft_next, SPEC_MAX_K * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&sc->d_emit, (SPEC_MAX_K + 1) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&sc->d_p, SPEC_MAX_K * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc->d_u, SPEC_MAX_K * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&sc->d_samp, SPEC_MAX_K * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&sc->d_seed, sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&sc->d_temp_topp, 2 * sizeof(float)) != cudaSuccess) {
        fprintf(stderr, "[awzeal-spec] cudaMalloc failed for max_k=%d\n", max_k);
        cudaGetLastError();
        cudaFree(sc->ck_ssm); cudaFree(sc->ck_conv); cudaFree(sc->ck_ple); cudaFree(sc->ck_acc);
        cudaFree(sc->d_draft_next); cudaFree(sc->d_emit); cudaFree(sc->d_p); cudaFree(sc->d_u);
        cudaFree(sc->d_samp); cudaFree(sc->d_seed); cudaFree(sc->d_temp_topp);
        free(sc);
        return -3;
    }
    cudaHostAlloc(&sc->h_draft_next, SPEC_MAX_K * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc(&sc->h_emit, (SPEC_MAX_K + 1) * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc(&sc->h_samp, SPEC_MAX_K * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc(&sc->h_p, SPEC_MAX_K * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc(&sc->h_u, SPEC_MAX_K * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc(&sc->h_temp_topp, 2 * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc(&sc->h_seed, sizeof(uint64_t), cudaHostAllocDefault);
    g_spec_ctx[free_i] = sc;
    fprintf(stderr, "[awzeal-spec] init max_k=%d checkpoints=%.1f MiB\n", max_k,
            (double)nck * (sc->ssm_ck_stride + sc->conv_ck_stride + sc->ple_ck_stride + sc->acc_ck_stride) * 4.0 / 1048576.0);
    return 0;
}

void q4_spec_free(void *handle) {
    for (int i = 0; i < 8; i++) {
        SpecCtx *sc = g_spec_ctx[i];
        if (!sc || sc->e != (Q4Engine *)handle) continue;
        for (int s = 0; s < SPEC_ROUTING_SLOTS; s++) {
            if (!sc->rgraphs[s].in_use) continue;
            for (int k = 0; k <= SPEC_MAX_K; k++) {
                if (sc->rgraphs[s].gready[k]) {
                    cudaGraphExecDestroy(sc->rgraphs[s].gexec[k]);
                    cudaGraphDestroy(sc->rgraphs[s].graph[k]);
                }
            }
        }
        cudaFree(sc->ck_ssm); cudaFree(sc->ck_conv); cudaFree(sc->ck_ple); cudaFree(sc->ck_acc);
        cudaFree(sc->d_draft_next); cudaFree(sc->d_emit); cudaFree(sc->d_p); cudaFree(sc->d_u);
        cudaFree(sc->d_samp); cudaFree(sc->d_seed); cudaFree(sc->d_temp_topp);
        cudaFreeHost(sc->h_draft_next); cudaFreeHost(sc->h_emit); cudaFreeHost(sc->h_samp);
        cudaFreeHost(sc->h_p); cudaFreeHost(sc->h_u);
        cudaFreeHost(sc->h_temp_topp); cudaFreeHost(sc->h_seed);
        free(sc);
        g_spec_ctx[i] = nullptr;
    }
}

/* Run the K-row verify forward for one slot WITHOUT committing a rollback.
 * toks[0] = the pending (sampled, not yet processed) token at start_pos; toks[1..K-1] = draft tokens.
 * temp <= 0: out_tok[r] = argmax of row r.  temp > 0: out_tok[r] = sample from p_r minus draft toks[r+1]
 * (row K-1: plain sample), out_p[r] = p_r(toks[r+1]), out_u[r] = accept uniform.
 * out_logits_opt (optional) receives [K, VOCAB] logits. After this call the slot's live state includes ALL K
 * rows; call q4_spec_commit() to roll back to the accepted prefix. */
int q4_spec_verify(void *handle, int slot, const int32_t *toks, int start_pos, int K,
                   const void *ple_mmap, const int32_t *ple_rows,
                   float temp, float top_p, uint64_t seed,
                   int32_t *out_tok, float *out_p, float *out_u, float *out_logits_opt) {
    Q4Engine *e = (Q4Engine *)handle;
    SpecCtx *sc = spec_get(handle);
    if (!sc) return -1;
    if (K < 1 || K > sc->max_k) return -2;
    int rc = spec_stage_inputs(e, slot, toks, start_pos, K, ple_mmap, ple_rows);
    if (rc < 0) return rc;
    spec_launch_forward(e, sc, K);
    const int sampled = temp > 1e-5f;
    if (sampled) {
        for (int r = 0; r < K; r++) sc->h_draft_next[r] = (r + 1 < K) ? toks[r + 1] : -1;
        sc->h_temp_topp[0] = temp; sc->h_temp_topp[1] = top_p; sc->h_seed[0] = seed;
        cudaMemcpyAsync(sc->d_draft_next, sc->h_draft_next, K * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(sc->d_temp_topp, sc->h_temp_topp, 2 * sizeof(float), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(sc->d_seed, sc->h_seed, sizeof(uint64_t), cudaMemcpyHostToDevice, e->stream);
        k_spec_sample_b<<<K, 256, 0, e->stream>>>(e->d_logits, e->d_am_val, Q4_VOCAB, sc->d_draft_next,
                                                   sc->d_temp_topp, sc->d_seed, sc->d_p, sc->d_u, sc->d_samp);
        cudaMemcpyAsync(sc->h_samp, sc->d_samp, K * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
        cudaMemcpyAsync(sc->h_p, sc->d_p, K * sizeof(float), cudaMemcpyDeviceToHost, e->stream);
        cudaMemcpyAsync(sc->h_u, sc->d_u, K * sizeof(float), cudaMemcpyDeviceToHost, e->stream);
    } else {
        cudaMemcpyAsync(sc->h_samp, e->d_out_toks, K * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
    }
    if (out_logits_opt)
        cudaMemcpyAsync(out_logits_opt, e->d_logits, (size_t)K * Q4_VOCAB * sizeof(float), cudaMemcpyDeviceToHost, e->stream);
    cudaError_t err = cudaStreamSynchronize(e->stream);
    if (err != cudaSuccess) { fprintf(stderr, "[awzeal-spec] verify: %s\n", cudaGetErrorString(err)); return -50; }
    memcpy(out_tok, sc->h_samp, K * sizeof(int32_t));
    if (sampled) {
        if (out_p) memcpy(out_p, sc->h_p, K * sizeof(float));
        if (out_u) memcpy(out_u, sc->h_u, K * sizeof(float));
    }
    sc->n_verify++; sc->n_rows += (unsigned long long)K;
    return 0;
}

/* Keep the first n_keep (1..K) verify rows in the slot state; roll back the rest. Async on the engine stream. */
int q4_spec_commit(void *handle, int slot, int n_keep, int K) {
    Q4Engine *e = (Q4Engine *)handle;
    SpecCtx *sc = spec_get(handle);
    if (!sc) return -1;
    if (slot < 0 || slot >= e->n_slots) return -2;
    if (n_keep < 1 || n_keep > K || K > sc->max_k) return -3;
    if (n_keep < K) { spec_restore_ckpt(e, sc, slot, n_keep - 1); sc->n_rollback++; }
    return 0;
}

/* Fused verify + accept + commit (the decode hot path).
 * Returns n_emit (1..K): out_emit[0..n_emit-1] are the new tokens (accepted drafts + 1 corrected/bonus token).
 * The slot then contains rows toks[0..n_emit-1]; the next pending token is out_emit[n_emit-1] at
 * position start_pos + n_emit. Greedy (temp<=0) output is token-identical to non-speculative B=1 decode. */
int q4_spec_step(void *handle, int slot, const int32_t *toks, int start_pos, int K,
                 const void *ple_mmap, const int32_t *ple_rows,
                 float temp, float top_p, uint64_t seed, int32_t *out_emit) {
    Q4Engine *e = (Q4Engine *)handle;
    SpecCtx *sc = spec_get(handle);
    if (!sc) return -1;
    if (slot < 0 || slot >= e->n_slots) return -2;
    if (K < 1 || K > sc->max_k) return -2;

    static int fused_on = -1;
    if (fused_on < 0) { const char *v = getenv("AWZEAL_SPEC_FUSED_COMMIT"); fused_on = (!v || atoi(v) != 0) ? 1 : 0; }

    /* Fast greedy hot path: fuse accept + vectorized conditional checkpoint restore BEFORE the single stream sync. */
    if (fused_on && temp <= 1e-5f) {
        int rc = spec_stage_inputs(e, slot, toks, start_pos, K, ple_mmap, ple_rows);
        if (rc < 0) return rc;
        for (int r = 0; r < K - 1; r++) sc->h_draft_next[r] = toks[r + 1];
        if (K > 1)
            cudaMemcpyAsync(sc->d_draft_next, sc->h_draft_next, (K - 1) * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        spec_launch_forward(e, sc, K);
        k_spec_greedy_accept<<<1, 32, 0, e->stream>>>(e->d_out_toks, sc->d_draft_next, K, sc->d_emit);
        if (K > 1) {
            k_spec_restore_cond_f4<<<2048, 256, 0, e->stream>>>(
                sc->d_emit, K, slot,
                (float4 *)e->d_gdn_ssm,       (const float4 *)sc->ck_ssm,  sc->ssm_ck_stride  >> 2,
                (float4 *)e->d_gdn_conv,      (const float4 *)sc->ck_conv, sc->conv_ck_stride >> 2,
                (float4 *)e->d_ple_hist,      (const float4 *)sc->ck_ple,  sc->ple_ck_stride  >> 2,
                (float4 *)e->d_qsa_k_raw_acc, (const float4 *)sc->ck_acc,  sc->acc_ck_stride  >> 2);
        }
        cudaMemcpyAsync(sc->h_emit, sc->d_emit, (K + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
        cudaError_t err = cudaStreamSynchronize(e->stream);
        if (err != cudaSuccess) { fprintf(stderr, "[awzeal-spec] fused step: %s\n", cudaGetErrorString(err)); return -50; }
        int n_emit = sc->h_emit[0];
        if (n_emit < 1 || n_emit > K) return -51;
        memcpy(out_emit, sc->h_emit + 1, (size_t)n_emit * sizeof(int32_t));
#ifndef AWZEAL_NO_MTP
        if (e->mtp) q4_mtp_on_spec_step(e, slot, start_pos, toks, n_emit, out_emit);
#endif
#ifndef AWZEAL_NO_DFLASH2
        if (e->dflash2) q4_df2_on_spec_step(e, slot, start_pos, n_emit);
#endif
        sc->n_verify++;
        sc->n_rows += (unsigned long long)K;
        sc->n_emit += (unsigned long long)n_emit;
        if (n_emit < K) sc->n_rollback++;
        return n_emit;
    }

    int32_t tok[SPEC_MAX_K];
    float p[SPEC_MAX_K], u[SPEC_MAX_K];
    int rc = q4_spec_verify(handle, slot, toks, start_pos, K, ple_mmap, ple_rows, temp, top_p, seed, tok, p, u, nullptr);
    if (rc != 0) return rc;
    int n_acc = 0;
    if (temp > 1e-5f) {
        while (n_acc < K - 1 && u[n_acc] < p[n_acc]) { out_emit[n_acc] = toks[n_acc + 1]; n_acc++; }
    } else {
        while (n_acc < K - 1 && tok[n_acc] == toks[n_acc + 1]) { out_emit[n_acc] = toks[n_acc + 1]; n_acc++; }
    }
    out_emit[n_acc] = tok[n_acc];
    q4_spec_commit(handle, slot, n_acc + 1, K);
#ifndef AWZEAL_NO_MTP
    if (e->mtp) q4_mtp_on_spec_step(e, slot, start_pos, toks, n_acc + 1, out_emit);
#endif
#ifndef AWZEAL_NO_DFLASH2
    if (e->dflash2) q4_df2_on_spec_step(e, slot, start_pos, n_acc + 1);
#endif
    sc->n_emit += (unsigned long long)(n_acc + 1);
    return n_acc + 1;
}

/* Zero-VRAM single-token self-speculation probe (top_k_exp in 1..8, layer_stride in 1..8).
 * Used to measure empirical self-draft wall-clock ms and greedy argmax agreement vs full top-8 40L decode. */
int32_t q4_spec_self_draft_step(void *handle, int slot, int32_t tok, int pos,
                                const void *ple_mmap, const int32_t *ple_rows,
                                int top_k_exp, int layer_stride) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || slot < 0 || slot >= e->n_slots) return -1;
    if (top_k_exp < 1) top_k_exp = 1;
    if (top_k_exp > Q4_TOPK) top_k_exp = Q4_TOPK;
    if (layer_stride < 1) layer_stride = 1;
    int rc = spec_stage_inputs(e, slot, &tok, pos, 1, ple_mmap, ple_rows);
    if (rc < 0) return rc;
    cudaStream_t st = e->stream;
    const float inv_hc = 1.0f / (float)Q4_HC;
    const size_t gdn_conv_slot_stride = (size_t)Q4_N_RECR * 3 * Q4_GDN_CH;
    const size_t gdn_ssm_slot_stride  = (size_t)Q4_N_RECR * Q4_GDN_HV * Q4_GDN_S * Q4_GDN_S;

    k_embed_q4k_to_hc_b<<<dim3(Q4_E >> 8, 1), 256, 0, st>>>(
        (const block_q4_K *)e->tok_embd, e->d_toks, nullptr, nullptr, e->d_res_hc, Q4_E, Q4_HC);

    for (int il = 0; il < Q4_N_LAYERS; il++) {
        const Q4Layer *L = &e->L[il];
        /* Always run PLE layer and final 2 layers; stride intermediate layers when layer_stride > 1 */
        if (layer_stride > 1 && !L->is_ple && il < Q4_N_LAYERS - 2 && (il % layer_stride) != 0) continue;

        if (L->is_ple) {
            launch_gemm_spec_b(L->ple_key,   L->ple_key_t,   e->d_ple_emb, e->d_ple_key, Q4_HC_DIM, Q4_E, 1, 1.0f, st);
            launch_gemm_spec_b(L->ple_value, L->ple_value_t, e->d_ple_emb, e->d_ple_val, Q4_E,      Q4_E, 1, 1.0f, st);
            k_grouped_rmsnorm_b<<<dim3(Q4_HC, 1), 256, 0, st>>>(e->d_ple_key, L->ple_norm_key,   e->d_ple_key_n, Q4_E, Q4_HC, e->eps);
            k_grouped_rmsnorm_b<<<dim3(Q4_HC, 1), 256, 0, st>>>(e->d_res_hc,  L->ple_norm_query, e->d_ple_qry_n, Q4_E, Q4_HC, e->eps);
            k_ple_gate_value_b<<<dim3(Q4_HC, 1), 256, 0, st>>>(e->d_ple_key_n, e->d_ple_qry_n, e->d_ple_val, e->d_ple_gated, Q4_E);
            k_grouped_rmsnorm_b<<<dim3(Q4_HC, 1), 256, 0, st>>>(e->d_ple_gated, L->ple_norm_conv, e->d_ple_norm_g, Q4_E, Q4_HC, e->eps);
            k_ple_dilated_conv_add_b<<<dim3(Q4_HC_DIM / 256, 1), 256, 0, st>>>(
                e->d_ple_hist, e->d_slots, e->d_ple_norm_g, L->ple_conv1d, e->d_ple_gated, e->d_res_hc, Q4_HC_DIM);
        }

        k_grouped_rmsnorm_b<<<dim3(Q4_HC, 1), 256, 0, st>>>(e->d_res_hc, L->hc_attn_norm, e->d_xn, Q4_E, Q4_HC, e->eps);
        launch_gemm_spec_b(L->hc_attn_down_inject, GGML_BF16, e->d_xn, e->d_lo_inj, Q4_HC_LR + Q4_HC, Q4_HC_DIM, 1, inv_hc, st);
        k_silu_compact_b<<<1, 256, 0, st>>>(e->d_lo_inj, e->d_cur_rot, Q4_HC_LR, Q4_HC_LR + Q4_HC);
        launch_gemm_spec_b(L->hc_attn_up, GGML_BF16, e->d_cur_rot, e->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, 1, 1.0f, st);
        k_hc_pre_mix_b<<<dim3(Q4_E / 256, 1), 256, 0, st>>>(e->d_xn, e->d_hc_gate, e->d_cur, Q4_E, Q4_HC);

        if (L->is_recr) {
            launch_gemm_spec_b(L->attn_qkv_gate, L->attn_qkv_gate_t, e->d_cur, e->d_qkvz, 12288, Q4_E, 1, 1.0f, st);
            launch_gemm_spec_b(L->ssm_beta_alpha, GGML_BF16, e->d_cur, e->d_ba, 64, Q4_E, 1, 1.0f, st);
            size_t conv_loff = (size_t)L->slot * 3 * Q4_GDN_CH;
            size_t ssm_loff  = (size_t)L->slot * Q4_GDN_HV * Q4_GDN_S * Q4_GDN_S;
            k_gdn_conv1d_silu_b<<<dim3(Q4_GDN_CH / 256, 1), 256, 0, st>>>(
                e->d_gdn_conv, gdn_conv_slot_stride, conv_loff, e->d_slots, e->d_qkvz, L->ssm_conv1d, e->d_wconv, Q4_GDN_CH);
            k_gdn_l2norm_heads_b<<<dim3(2 * Q4_GDN_HK, 1), 128, 0, st>>>(e->d_wconv, Q4_GDN_CH, Q4_GDN_S, e->eps);
            k_qwen4_deltanet_split_b<<<dim3(Q4_GDN_HV, 4, 1), 32, 0, st>>>(
                e->d_gdn_ssm, gdn_ssm_slot_stride, ssm_loff, e->d_slots, e->d_wconv, e->d_ba, L->ssm_dt, L->ssm_a, e->d_o);
            k_gdn_rmsnorm_gate_b<<<dim3(Q4_GDN_HV, 1), Q4_GDN_S, 0, st>>>(e->d_o, L->ssm_norm, e->d_qkvz, e->eps);
            launch_gemm_spec_b(L->ssm_out, L->ssm_out_t, e->d_o, e->d_blk_out, Q4_E, Q4_GDN_VD, 1, 1.0f, st);
        } else {
            launch_gemm_spec_b(L->attn_q, L->attn_q_t, e->d_cur, e->d_q_full, 8192, Q4_E, 1, 1.0f, st);
            launch_gemm_spec_b(L->attn_k, L->attn_k_t, e->d_cur, e->d_k_cur,  512,  Q4_E, 1, 1.0f, st);
            launch_gemm_spec_b(L->attn_v, L->attn_v_t, e->d_cur, e->d_v_cur,  512,  Q4_E, 1, 1.0f, st);
            k_qsa_qk_norm_rope_kv_paged_b<<<dim3(Q4_QSA_HQ + Q4_QSA_HKV, 1), Q4_QSA_HD, 0, st>>>(
                e->d_q_full, e->d_k_cur, e->d_v_cur, L->attn_q_norm, L->attn_k_norm,
                e->d_kv_kq, e->d_kv_ks, e->d_kv_vq, e->d_kv_vs, e->d_kv_k16, e->d_kv_v16,
                e->d_page_table, e->max_lpages, L->slot, e->kv_quant,
                e->d_slots, e->d_positions, nullptr, e->d_slot_rope_delta, e->eps, e->rope_base);
            if (L->idx_k_proj && L->idx_q_proj) {
                launch_gemm_spec_b(L->idx_k_proj, GGML_BF16, e->d_cur, e->d_idx_k, Q4_QSA_IDX_D, Q4_E, 1, 1.0f, st);
                k_qsa_indexer_kpool<<<1, Q4_QSA_IDX_D, 0, st>>>(
                    e->d_idx_k, e->d_qsa_k_raw_acc, L->idx_k_norm, e->d_pool_k,
                    e->d_page_table, e->max_lpages, L->slot, e->d_slots, e->d_positions,
                    nullptr, e->d_qsa_pool_thw0, e->d_slot_rope_delta,
                    1, 0, e->eps, e->rope_base);
                launch_gemm_spec_b(L->idx_q_proj, GGML_BF16, e->d_cur, e->d_idx_q, Q4_QSA_IDX_H * Q4_QSA_IDX_D, Q4_E, 1, 1.0f, st);
                k_qsa_indexer_q_norm_rope_b<<<dim3(Q4_QSA_IDX_H, 1), Q4_QSA_IDX_D, 0, st>>>(
                    e->d_idx_q, L->idx_q_norm, e->d_slots, e->d_positions,
                    nullptr, e->d_slot_rope_delta, e->eps, e->rope_base);
                k_qsa_idx_zero_meta_b<<<dim3(4, 1), 256, 0, st>>>(e->d_idx_max_u, e->d_idx_hist, e->d_idx_cnt);
                k_qsa_idx_score_b<<<dim3(64, 1), 256, 0, st>>>(
                    e->d_idx_q, e->d_pool_k, e->d_page_table, e->max_lpages, L->slot,
                    e->d_slots, e->d_positions, e->d_idx_scores, e->d_idx_max_u, e->max_pools);
                k_qsa_idx_hist_b<<<dim3(64, 1), 256, 0, st>>>(
                    e->d_idx_scores, e->d_idx_max_u, e->d_positions, e->d_idx_hist, e->max_pools);
                k_qsa_idx_find_thresh_b<<<1, 1, 0, st>>>(
                    e->d_idx_hist, e->d_idx_max_u, e->d_positions, e->d_idx_tbin, e->d_idx_eqb);
#if defined(AWZEAL_DET_TOPK) && !defined(SPEC_LEGACY_GATHER)
                det_topk_gather512(e->d_idx_scores, e->d_idx_max_u, e->d_positions, e->d_idx_tbin,
                    e->d_idx_eqb, e->d_sel_pools, e->max_pools, 1, st);
#else
                k_qsa_idx_gather512_b<<<dim3(64, 1), 256, 0, st>>>(
                    e->d_idx_scores, e->d_idx_max_u, e->d_positions, e->d_idx_tbin,
                    e->d_idx_eqb, e->d_idx_cnt, e->d_sel_pools, e->max_pools);
#endif
            }
            k_qsa_flash_split_paged_b<<<dim3(Q4_QSA_HQ, Q4_FLASH_SPLITS, 1), 256, 0, st>>>(
                e->d_q_full, e->d_kv_kq, e->d_kv_ks, e->d_kv_vq, e->d_kv_vs, e->d_kv_k16, e->d_kv_v16,
                e->d_page_table, e->d_sel_pools, e->max_lpages, L->slot, e->kv_quant,
                e->d_slots, e->d_positions, e->d_part_m, e->d_part_l, e->d_part_o);
            k_qsa_flash_merge_gate_b<<<dim3(Q4_QSA_HQ, 1), Q4_QSA_HD, 0, st>>>(
                e->d_part_m, e->d_part_l, e->d_part_o, e->d_q_full, e->d_o, e->kv_quant);
            launch_gemm_spec_b(L->attn_output, L->attn_output_t, e->d_o, e->d_blk_out, Q4_E, 4096, 1, 1.0f, st);
        }

        k_hc_combine_b<<<dim3(Q4_E / 256, 1), 256, 0, st>>>(
            e->d_res_hc, e->d_blk_out, e->d_lo_inj, Q4_E, Q4_HC, Q4_HC_LR + Q4_HC, Q4_HC_LR);

        k_grouped_rmsnorm_b<<<dim3(Q4_HC, 1), 256, 0, st>>>(e->d_res_hc, L->hc_ffn_norm, e->d_xn, Q4_E, Q4_HC, e->eps);
        launch_gemm_spec_b(L->hc_ffn_down_inject, GGML_BF16, e->d_xn, e->d_lo_inj, Q4_HC_LR + Q4_HC, Q4_HC_DIM, 1, inv_hc, st);
        k_silu_compact_b<<<1, 256, 0, st>>>(e->d_lo_inj, e->d_cur_rot, Q4_HC_LR, Q4_HC_LR + Q4_HC);
        launch_gemm_spec_b(L->hc_ffn_up, GGML_BF16, e->d_cur_rot, e->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, 1, 1.0f, st);
        k_hc_pre_mix_b<<<dim3(Q4_E / 256, 1), 256, 0, st>>>(e->d_xn, e->d_hc_gate, e->d_cur, Q4_E, Q4_HC);

        launch_gemm_spec_b(L->ffn_gate_inp, GGML_F32, e->d_cur, e->d_router, e->n_exp, Q4_E, 1, 1.0f, st);
        k_moe_router_select_and_shgate_b<<<1, 256, 0, st>>>(
            e->d_router, L->ffn_gate_inp_shexp, e->d_cur, e->d_topk_ids, e->d_topk_w, e->d_sh_gate, e->n_exp);
        if (top_k_exp < Q4_TOPK)
            k_spec_truncate_topk<<<1, 1, 0, st>>>(e->d_topk_ids, e->d_topk_w, 1, top_k_exp);

        q4_launch_moe_routed_and_shared(e, L, il, 1, 1, st);

        k_hc_combine_b<<<dim3(Q4_E / 256, 1), 256, 0, st>>>(
            e->d_res_hc, e->d_blk_out, e->d_lo_inj, Q4_E, Q4_HC, Q4_HC_LR + Q4_HC, Q4_HC_LR);
    }

    k_grouped_rmsnorm_b<<<dim3(Q4_HC, 1), 256, 0, st>>>(e->d_res_hc, e->out_hc_norm, e->d_xn, Q4_E, Q4_HC, e->eps);
    launch_gemm_spec_b(e->out_hc_down, GGML_BF16, e->d_xn, e->d_lo_inj, Q4_HC_LR, Q4_HC_DIM, 1, inv_hc, st);
    k_silu_inplace_b<<<dim3(1, 1), 256, 0, st>>>(e->d_lo_inj, Q4_HC_LR, Q4_HC_LR);
    launch_gemm_spec_b(e->out_hc_up, GGML_BF16, e->d_lo_inj, e->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, 1, 1.0f, st);
    k_hc_pre_mix_b<<<dim3(Q4_E / 256, 1), 256, 0, st>>>(e->d_xn, e->d_hc_gate, e->d_cur, Q4_E, Q4_HC);
    launch_gemm_spec_b(e->output_w, e->output_w_t, e->d_cur, e->d_logits, Q4_VOCAB, Q4_E, 1, 1.0f, st);
    k_argmax_stage1_b<<<dim3(256, 1), 256, 0, st>>>(e->d_logits, Q4_VOCAB, e->d_am_val, e->d_am_idx);
    k_argmax_stage2_b<<<1, 256, 0, st>>>(e->d_am_val, e->d_am_idx, 256, e->d_out_toks);
    cudaMemcpyAsync(e->h_out_toks, e->d_out_toks, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) return -50;
    return e->h_out_toks[0];
}

void q4_spec_stats(void *handle, unsigned long long *out4) {
    SpecCtx *sc = spec_get(handle);
    if (!sc) { out4[0] = out4[1] = out4[2] = out4[3] = 0; return; }
    out4[0] = sc->n_verify; out4[1] = sc->n_rows; out4[2] = sc->n_emit; out4[3] = sc->n_rollback;
}

/* Debug/parity helper: copy one slot's full recurrent state (ssm, conv, ple, acc) to host (float32). */
size_t q4_spec_state_floats(void) {
    return (size_t)Q4_N_RECR * Q4_GDN_HV * Q4_GDN_S * Q4_GDN_S + (size_t)Q4_N_RECR * 3 * Q4_GDN_CH +
           (size_t)Q4_PLE_HIST * Q4_HC_DIM + (size_t)Q4_N_QSA * 4 * Q4_QSA_IDX_D;
}
int q4_spec_dump_state(void *handle, int slot, float *host_out) {
    Q4Engine *e = (Q4Engine *)handle;
    if (slot < 0 || slot > e->n_slots) return -1;
    size_t a = (size_t)Q4_N_RECR * Q4_GDN_HV * Q4_GDN_S * Q4_GDN_S, b = (size_t)Q4_N_RECR * 3 * Q4_GDN_CH;
    size_t c = (size_t)Q4_PLE_HIST * Q4_HC_DIM, d = (size_t)Q4_N_QSA * 4 * Q4_QSA_IDX_D;
    cudaStreamSynchronize(e->stream);
    cudaMemcpy(host_out,             e->d_gdn_ssm + slot * a,       a * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(host_out + a,         e->d_gdn_conv + slot * b,      b * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(host_out + a + b,     e->d_ple_hist + slot * c,      c * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(host_out + a + b + c, e->d_qsa_k_raw_acc + slot * d, d * 4, cudaMemcpyDeviceToHost);
    return 0;
}

/* Copy the last verify's / decode's logits rows to host. */
void q4_spec_get_logits(void *handle, int K, float *host_out) {
    Q4Engine *e = (Q4Engine *)handle;
    cudaMemcpy(host_out, e->d_logits, (size_t)K * Q4_VOCAB * sizeof(float), cudaMemcpyDeviceToHost);
}

/* ------------------------------------------------------------------------------------------------
 * Pure-C Online Suffix Automaton (SAM) + Multiplicity + Sentinel-Isolated Idiom Fallback Drafter
 *
 * Replaces O(N) Python tuple/dict indexing (~1.35s stall at 22K context!) with an O(1)-amortized
 * C Suffix Automaton (~0.12ms for 16K tokens, <0.5us per propose step, 0 B GPU VRAM).
 * ------------------------------------------------------------------------------------------------ */
struct SamNode {
    int32_t  len;
    int32_t  link;
    int32_t  last_end;
    int32_t  first_edge;
    uint16_t occ;
    uint16_t pad;
};

struct SamEdge {
    int32_t tok;
    int32_t dst;
    int32_t next;
};

struct SpecSAM {
    int32_t  *toks;
    int32_t   n_toks;
    int32_t   cap_toks;
    int32_t   n_indexed;

    SamNode  *st;
    int32_t   n_st;
    int32_t   cap_st;
    int32_t   last_state;

    SamEdge  *edges;
    int32_t   n_edges;
    int32_t   cap_edges;

    uint64_t *ht_key; /* UINT64_MAX = empty; else ((uint64_t)(uint32_t)state << 32) | (uint32_t)tok */
    int32_t  *ht_val; /* index into edges[] */
    int32_t   ht_cap; /* power of 2 */
    int32_t   ht_used;

    SpecSAM  *idiom;  /* optional static syntax-idiom SAM (owned by this SpecSAM if non-null) */
};

static inline uint64_t sam_hash64(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static int sam_ht_rehash(SpecSAM *s, int32_t new_cap) {
    uint64_t *nk = (uint64_t *)malloc((size_t)new_cap * sizeof(uint64_t));
    int32_t  *nv = (int32_t *)malloc((size_t)new_cap * sizeof(int32_t));
    if (!nk || !nv) { free(nk); free(nv); return -1; }
    memset(nk, 0xFF, (size_t)new_cap * sizeof(uint64_t));
    uint64_t mask = (uint64_t)(new_cap - 1);
    for (int32_t i = 0; i < s->ht_cap; i++) {
        uint64_t k = s->ht_key[i];
        if (k == 0xFFFFFFFFFFFFFFFFULL) continue;
        uint64_t slot = sam_hash64(k) & mask;
        while (nk[slot] != 0xFFFFFFFFFFFFFFFFULL) slot = (slot + 1ULL) & mask;
        nk[slot] = k;
        nv[slot] = s->ht_val[i];
    }
    free(s->ht_key);
    free(s->ht_val);
    s->ht_key = nk;
    s->ht_val = nv;
    s->ht_cap = new_cap;
    return 0;
}

static inline int32_t sam_get_trans(const SpecSAM *s, int32_t state, int32_t tok) {
    uint64_t k = (((uint64_t)(uint32_t)state) << 32) | (uint32_t)tok;
    uint64_t mask = (uint64_t)(s->ht_cap - 1);
    uint64_t slot = sam_hash64(k) & mask;
    for (;;) {
        uint64_t cur = s->ht_key[slot];
        if (cur == k) return s->edges[s->ht_val[slot]].dst;
        if (cur == 0xFFFFFFFFFFFFFFFFULL) return -1;
        slot = (slot + 1ULL) & mask;
    }
}

static inline int sam_set_trans(SpecSAM *s, int32_t state, int32_t tok, int32_t dst) {
    if ((int64_t)s->ht_used * 10 >= (int64_t)s->ht_cap * 6) {
        if (sam_ht_rehash(s, s->ht_cap * 2) != 0) return -1;
    }
    uint64_t k = (((uint64_t)(uint32_t)state) << 32) | (uint32_t)tok;
    uint64_t mask = (uint64_t)(s->ht_cap - 1);
    uint64_t slot = sam_hash64(k) & mask;
    for (;;) {
        uint64_t cur = s->ht_key[slot];
        if (cur == k) {
            s->edges[s->ht_val[slot]].dst = dst;
            return 0;
        }
        if (cur == 0xFFFFFFFFFFFFFFFFULL) {
            if (s->n_edges >= s->cap_edges) {
                int32_t nc = s->cap_edges * 2;
                SamEdge *ne = (SamEdge *)realloc(s->edges, (size_t)nc * sizeof(SamEdge));
                if (!ne) return -1;
                s->edges = ne;
                s->cap_edges = nc;
            }
            int32_t ei = s->n_edges++;
            s->edges[ei].tok = tok;
            s->edges[ei].dst = dst;
            s->edges[ei].next = s->st[state].first_edge;
            s->st[state].first_edge = ei;
            s->ht_key[slot] = k;
            s->ht_val[slot] = ei;
            s->ht_used++;
            return 0;
        }
        slot = (slot + 1ULL) & mask;
    }
}

static inline int32_t sam_alloc_node(SpecSAM *s) {
    if (s->n_st >= s->cap_st) {
        int32_t nc = s->cap_st * 2;
        SamNode *ns = (SamNode *)realloc(s->st, (size_t)nc * sizeof(SamNode));
        if (!ns) return -1;
        s->st = ns;
        s->cap_st = nc;
    }
    int32_t id = s->n_st++;
    s->st[id].len = 0;
    s->st[id].link = -1;
    s->st[id].last_end = -1;
    s->st[id].first_edge = -1;
    s->st[id].occ = 0;
    s->st[id].pad = 0;
    return id;
}

static int sam_extend(SpecSAM *s, int32_t tok, int32_t pos) {
    int32_t cur = sam_alloc_node(s);
    if (cur < 0) return -1;
    s->st[cur].len = s->st[s->last_state].len + 1;
    s->st[cur].last_end = pos;
    s->st[cur].occ = 1;

    int32_t p = s->last_state;
    while (p >= 0 && sam_get_trans(s, p, tok) < 0) {
        if (sam_set_trans(s, p, tok, cur) != 0) return -1;
        p = s->st[p].link;
    }
    if (p < 0) {
        s->st[cur].link = 0;
    } else {
        int32_t q = sam_get_trans(s, p, tok);
        if (s->st[p].len + 1 == s->st[q].len) {
            s->st[cur].link = q;
        } else {
            int32_t clone = sam_alloc_node(s);
            if (clone < 0) return -1;
            s->st[clone].len = s->st[p].len + 1;
            s->st[clone].link = s->st[q].link;
            s->st[clone].last_end = s->st[q].last_end;
            s->st[clone].occ = s->st[q].occ;
            int32_t ei = s->st[q].first_edge;
            while (ei >= 0) {
                int32_t etok = s->edges[ei].tok;
                int32_t edst = s->edges[ei].dst;
                int32_t enxt = s->edges[ei].next;
                if (sam_set_trans(s, clone, etok, edst) != 0) return -1;
                ei = enxt;
            }
            while (p >= 0 && sam_get_trans(s, p, tok) == q) {
                if (sam_set_trans(s, p, tok, clone) != 0) return -1;
                p = s->st[p].link;
            }
            s->st[q].link = clone;
            s->st[cur].link = clone;
        }
    }
    /* Refresh recency + multiplicity up bounded suffix-link chain (O(1) worst-case). */
    int32_t v = s->st[cur].link;
    for (int hop = 0; hop < 16 && v > 0; hop++, v = s->st[v].link) {
        s->st[v].last_end = pos;
        if (s->st[v].occ < 65535u) s->st[v].occ++;
    }
    s->last_state = cur;
    return 0;
}

static SpecSAM *sam_new_internal(int32_t hint_toks) {
    if (hint_toks < 256) hint_toks = 256;
    SpecSAM *s = (SpecSAM *)calloc(1, sizeof(SpecSAM));
    if (!s) return nullptr;
    s->cap_toks = hint_toks;
    s->cap_st = hint_toks * 2;
    s->cap_edges = hint_toks * 3;
    int32_t hc = 1024;
    while (hc < s->cap_edges * 2) hc <<= 1;
    s->ht_cap = hc;
    s->toks = (int32_t *)malloc((size_t)s->cap_toks * sizeof(int32_t));
    s->st = (SamNode *)malloc((size_t)s->cap_st * sizeof(SamNode));
    s->edges = (SamEdge *)malloc((size_t)s->cap_edges * sizeof(SamEdge));
    s->ht_key = (uint64_t *)malloc((size_t)s->ht_cap * sizeof(uint64_t));
    s->ht_val = (int32_t *)malloc((size_t)s->ht_cap * sizeof(int32_t));
    if (!s->toks || !s->st || !s->edges || !s->ht_key || !s->ht_val) {
        free(s->toks); free(s->st); free(s->edges); free(s->ht_key); free(s->ht_val); free(s);
        return nullptr;
    }
    memset(s->ht_key, 0xFF, (size_t)s->ht_cap * sizeof(uint64_t));
    sam_alloc_node(s); /* state 0 = root */
    s->last_state = 0;
    return s;
}

static void sam_free_internal(SpecSAM *s) {
    if (!s) return;
    if (s->idiom) sam_free_internal(s->idiom);
    free(s->toks); free(s->st); free(s->edges); free(s->ht_key); free(s->ht_val);
    free(s);
}

void *q4_sam_create(int max_ctx_hint) {
    return (void *)sam_new_internal(max_ctx_hint);
}

void q4_sam_free(void *sam_ptr) {
    sam_free_internal((SpecSAM *)sam_ptr);
}

void q4_sam_reset(void *sam_ptr) {
    SpecSAM *s = (SpecSAM *)sam_ptr;
    if (!s) return;
    s->n_toks = 0;
    s->n_indexed = 0;
    s->n_st = 0;
    s->n_edges = 0;
    s->ht_used = 0;
    memset(s->ht_key, 0xFF, (size_t)s->ht_cap * sizeof(uint64_t));
    sam_alloc_node(s);
    s->last_state = 0;
}

int q4_sam_append(void *sam_ptr, const int32_t *toks, int n) {
    SpecSAM *s = (SpecSAM *)sam_ptr;
    if (!s || n < 0) return -1;
    if (n == 0) return 0;
    if (s->n_toks + n > s->cap_toks) {
        int32_t nc = s->cap_toks * 2;
        while (nc < s->n_toks + n) nc *= 2;
        int32_t *nt = (int32_t *)realloc(s->toks, (size_t)nc * sizeof(int32_t));
        if (!nt) return -2;
        s->toks = nt;
        s->cap_toks = nc;
    }
    memcpy(s->toks + s->n_toks, toks, (size_t)n * sizeof(int32_t));
    s->n_toks += n;
    /* Index up to n_toks - 1 so every SAM state has last_end <= n_toks - 2 (guaranteed >= 1 continuation token). */
    while (s->n_indexed < s->n_toks - 1) {
        int32_t pos = s->n_indexed;
        if (sam_extend(s, s->toks[pos], pos) != 0) return -3;
        s->n_indexed++;
    }
    return 0;
}

int q4_sam_load_idioms(void *sam_ptr, const int32_t *flat_seqs, const int32_t *lengths, int n_seqs) {
    SpecSAM *s = (SpecSAM *)sam_ptr;
    if (!s || n_seqs <= 0) return -1;
    int32_t total = 0;
    for (int i = 0; i < n_seqs; i++) total += lengths[i] + 1;
    if (s->idiom) sam_free_internal(s->idiom);
    SpecSAM *id = sam_new_internal(total + 16);
    if (!id) return -2;
    int32_t off = 0;
    for (int i = 0; i < n_seqs; i++) {
        int32_t L = lengths[i];
        for (int j = 0; j < L; j++) {
            int32_t pos = id->n_toks;
            id->toks[id->n_toks++] = flat_seqs[off + j];
            if (sam_extend(id, flat_seqs[off + j], pos) != 0) { sam_free_internal(id); return -3; }
        }
        /* Negative sentinel isolates adjacent idioms so continuations never cross idiom boundaries. */
        int32_t sent = -(1000 + i);
        int32_t spos = id->n_toks;
        id->toks[id->n_toks++] = sent;
        if (sam_extend(id, sent, spos) != 0) { sam_free_internal(id); return -3; }
        off += L;
    }
    id->n_indexed = id->n_toks;
    s->idiom = id;
    return 0;
}

static inline void sam_match_tail(const SpecSAM *m, const int32_t *tail, int n_tail, int32_t *out_u, int32_t *out_l) {
    int32_t u = 0, l = 0;
    for (int i = 0; i < n_tail; i++) {
        int32_t c = tail[i];
        int32_t nxt = sam_get_trans(m, u, c);
        while (u > 0 && nxt < 0) {
            u = m->st[u].link;
            l = m->st[u].len;
            nxt = sam_get_trans(m, u, c);
        }
        if (nxt >= 0) {
            u = nxt;
            l++;
        }
    }
    *out_u = u;
    *out_l = l;
}

/* Propose up to max_draft continuation tokens.
 * ewma_alpha < 0: un-gated mode (any match >= min_ctx_len proposes up to max_draft).
 * ewma_alpha >= 0: confidence-calibrated adaptive verify width (eliminates weak 2-gram regressions while
 *                  bursting up to K=8 on long structural/identifier matches).
 * out_meta3 (optional) receives {match_len, occ_count, source (1=ctx_sam, 2=idiom, 0=none)}. */
int q4_sam_propose(void *sam_ptr, int max_draft, int min_ctx_len, float ewma_alpha,
                   int32_t *out_draft, int32_t *out_meta3) {
    if (out_meta3) { out_meta3[0] = 0; out_meta3[1] = 0; out_meta3[2] = 0; }
    SpecSAM *s = (SpecSAM *)sam_ptr;
    if (!s || max_draft <= 0 || s->n_toks < 2) return 0;
    if (min_ctx_len < 1) min_ctx_len = 1;

    const int32_t N = s->n_toks;
    const int win = (N < 64) ? N : 64;
    int32_t u = 0, l = 0;
    sam_match_tail(s, s->toks + (N - win), win, &u, &l);

    if (u > 0 && l >= min_ctx_len) {
        int32_t j = s->st[u].last_end;
        int32_t occ = (int32_t)s->st[u].occ;
        int k_cap = max_draft;
        if (ewma_alpha >= 0.0f && min_ctx_len >= 2) {
            const int32_t age = (N - 1) - j;
            if (l == 2) {
                /* Local 2-grams (age <= 1024) capture prompt edits/identifiers with low collision rate;
                 * distant 2-grams in 16K+ contexts require occ >= 3 to suppress random suffix collisions. */
                if (age <= 1024) {
                    k_cap = (occ >= 2 && ewma_alpha >= 0.45f) ? 3 : 1;
                } else if (occ >= 3 && ewma_alpha >= 0.40f) {
                    k_cap = 1;
                } else {
                    k_cap = 0;
                }
            } else if (l >= 12 && occ >= 2 && ewma_alpha >= 0.65f) {
                /* High-confidence verbatim block clone -> K=7 (6 drafts, avoids K=8 3-wave cliff). */
                k_cap = 6;
            } else {
                /* K=4 (3 drafts, c_v ~= 1.54x) is the exact B<=4 SM wave-boundary sweet spot on RTX 5090 MoE. */
                k_cap = 3;
            }
            if (k_cap > max_draft) k_cap = max_draft;
        }
        if (k_cap > 0 && j >= 0 && j + 1 < N) {
            int m = 0;
            while (m < k_cap && j + 1 + m < N) {
                int32_t t = s->toks[j + 1 + m];
                if (t < 0) break;
                out_draft[m++] = t;
            }
            if (m > 0) {
                if (out_meta3) { out_meta3[0] = l; out_meta3[1] = occ; out_meta3[2] = 1; }
                return m;
            }
        }
    }

    /* Fallback tier: universal programming / JSON syntax-idiom SAM when context SAM has no strong match. */
    if (s->idiom && (ewma_alpha < 0.0f || ewma_alpha >= 0.22f)) {
        const int iwin = (N < 24) ? N : 24;
        int32_t iu = 0, il = 0;
        sam_match_tail(s->idiom, s->toks + (N - iwin), iwin, &iu, &il);
        if (iu > 0 && il >= 4) {
            int32_t ij = s->idiom->st[iu].last_end;
            int ik_cap = (il >= 6) ? 3 : 1;
            if (ik_cap > max_draft) ik_cap = max_draft;
            if (ij >= 0 && ij + 1 < s->idiom->n_toks) {
                int m = 0;
                while (m < ik_cap && ij + 1 + m < s->idiom->n_toks) {
                    int32_t t = s->idiom->toks[ij + 1 + m];
                    if (t < 0) break;
                    out_draft[m++] = t;
                }
                if (m > 0) {
                    if (out_meta3) { out_meta3[0] = il; out_meta3[1] = (int32_t)s->idiom->st[iu].occ; out_meta3[2] = 2; }
                    return m;
                }
            }
        }
    }

    return 0;
}

} /* extern "C" */
