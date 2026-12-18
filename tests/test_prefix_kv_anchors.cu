/*
 * test_prefix_kv_anchors.cu — Live CUDA verification of decode-time PrefixKV anchor snapshots
 *                             (src/cuda/awzeal_prefix_kv.cuh) on real GPU hardware.
 *
 * Proves bit-exact GDN/conv/PLE/QSA recurrent state + QSA KV page snapshot & restore at
 * arbitrary mid-block decode positions (pos 73, pos 131 — off the 64-token boundary!) while:
 *   - keeping total GPU allocation < 4 MiB (safe alongside live 11.2 GiB awzeal-v2-5070.service)
 *   - preserving 64-token prefill boundary snapshots (both lookup coexistence & eviction priority)
 *   - verifying zero decode stall (`q4_pkv_cow_write_pages == 0`) when the donor slot keeps decoding
 *   - verifying LoRA-keyed anchor isolation, multi-restore immutability, and zero page leaks.
 *
 * Build (into /tmp so worktree stays clean):
 *   /usr/local/cuda/bin/nvcc -O2 -std=c++17 tests/test_prefix_kv_anchors.cu -o /tmp/test_prefix_kv_anchors
 *   /tmp/test_prefix_kv_anchors
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* Compact model geometry preserving production Q4_PAGE_SIZE=64 while staying < 4 MiB VRAM total */
#define Q4_PAGE_SIZE         64
#define Q4_N_RECR            4
#define Q4_GDN_CH            128
#define Q4_GDN_HV            4
#define Q4_GDN_S             16
#define Q4_PLE_HIST          9
#define Q4_HC_DIM            128
#define Q4_N_QSA             2
#define Q4_QSA_HKV           2
#define Q4_QSA_HD            64
#define Q4_QSA_HD3B          24
#define Q4_QSA_TQ3_G         2
#define Q4_QSA_IDX_D         32
#define Q4_POOL_PER_PAGE     16
#define Q4_KV_FMT_K16V3      3
#define Q4_LORA_MAX_SLOTS    8
#define Q4_LORA_MAX_ADAPTERS 8

struct Q4LoraState {
    float h_slot_scales[Q4_LORA_MAX_SLOTS][Q4_LORA_MAX_ADAPTERS];
};

struct Q4Engine {
    cudaStream_t stream;
    int          n_slots;
    int          max_pages;
    int          max_lpages;
    int          kv_quant;

    int         *free_pages;
    int          free_top;
    int32_t     *h_page_table;
    int         *slot_pages;
    int32_t     *d_page_table;

    float       *d_gdn_conv;
    float       *d_gdn_ssm;
    float       *d_ple_hist;
    float       *d_qsa_k_raw_acc;

    uint8_t     *d_kv_kq;
    __half      *d_kv_ks;
    uint8_t     *d_kv_vq;
    __half      *d_kv_vs;
    __half      *d_kv_k16;
    __half      *d_kv_v16;
    __half      *d_pool_k;

    void        *pkv;
    void        *lora;
};

static inline size_t q4_kvq_head_bytes(const Q4Engine *e) {
    return (e->kv_quant == 2) ? (size_t)Q4_QSA_HD3B : (size_t)(Q4_QSA_HD / 4);
}
static inline size_t q4_kvs_head_count(const Q4Engine *e) {
    return (e->kv_quant == 2) ? (size_t)Q4_QSA_TQ3_G : 1u;
}
static inline size_t q4_kv_page_bytes_impl(const Q4Engine *e) {
    const size_t h = (size_t)Q4_N_QSA * Q4_PAGE_SIZE * Q4_QSA_HKV;
    const size_t pk = (size_t)Q4_N_QSA * Q4_POOL_PER_PAGE * Q4_QSA_IDX_D * sizeof(__half);
    if (e->kv_quant == 0) return 2 * h * Q4_QSA_HD * sizeof(__half) + pk;
    return 2 * h * q4_kvq_head_bytes(e) + 2 * h * q4_kvs_head_count(e) * sizeof(__half) + pk;
}
static inline const Q4LoraState *q4_lora_of(const Q4Engine *e) {
    return e ? (const Q4LoraState *)e->lora : nullptr;
}
static inline void q4_lora_set_slot_scale_internal(Q4Engine *e, int slot, int a, float sc) {
    if (!e || !e->lora || slot < 0 || slot >= Q4_LORA_MAX_SLOTS || a < 0 || a >= Q4_LORA_MAX_ADAPTERS) return;
    ((Q4LoraState *)e->lora)->h_slot_scales[slot][a] = sc;
}
static inline void q4_df2_pkv_fork_hook(Q4Engine *, int, int) {}
static inline void q4_df2_pkv_save_hook(Q4Engine *, int, int) {}
static inline void q4_df2_pkv_restore_hook(Q4Engine *, int, int) {}

#include "../src/cuda/awzeal_prefix_kv.cuh"

extern "C" void q4_slot_reset(void *handle, int slot) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || slot < 0 || slot >= e->n_slots) return;
    int have = e->slot_pages[slot];
    int32_t *hrow = e->h_page_table + (size_t)slot * e->max_lpages;
    for (int lp = 0; lp < have; lp++) {
        pkv_release_page(e, hrow[lp]);
        hrow[lp] = e->max_pages;
    }
    e->slot_pages[slot] = 0;
    if (have > 0) {
        cudaMemcpyAsync(e->d_page_table + (size_t)slot * e->max_lpages, hrow,
                        (size_t)have * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    }
    cudaMemsetAsync(e->d_gdn_conv      + (size_t)slot * PKV_CONV_F, 0, PKV_CONV_F * sizeof(float), e->stream);
    cudaMemsetAsync(e->d_gdn_ssm       + (size_t)slot * PKV_SSM_F,  0, PKV_SSM_F  * sizeof(float), e->stream);
    cudaMemsetAsync(e->d_ple_hist      + (size_t)slot * PKV_PLE_F,  0, PKV_PLE_F  * sizeof(float), e->stream);
    cudaMemsetAsync(e->d_qsa_k_raw_acc + (size_t)slot * PKV_ACC_F,  0, PKV_ACC_F  * sizeof(float), e->stream);
    if (e->lora && slot < Q4_LORA_MAX_SLOTS) {
        memset(((Q4LoraState *)e->lora)->h_slot_scales[slot], 0, sizeof(float) * Q4_LORA_MAX_ADAPTERS);
    }
    cudaStreamSynchronize(e->stream);
}

/* ---- Deterministic GPU kernels simulating GDN/conv/PLE/QSA recurrent updates + paged KV writes ---- */

__global__ void k_step_recurrent_buf(float *buf, int n, int32_t tok, int pos, uint32_t salt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float prev = buf[i];
    uint32_t u = (uint32_t)tok * 2654435761u ^ (uint32_t)(pos + 1) * 2246822519u ^ (uint32_t)i * 3266489917u ^ salt;
    u ^= u >> 16; u *= 0x7feb352du; u ^= u >> 15;
    float drive = ((float)(u & 0xFFFFu) / 65535.0f) - 0.5f;
    /* Stateful nonlinear recurrence depending strictly on (prev, tok, pos) */
    buf[i] = prev * 0.9375f + drive * 0.125f + (float)((tok + pos) & 7) * 0.001f;
}

__global__ void k_write_kv_token(
    __half *d_kv_k16, __half *d_kv_v16, __half *d_pool_k,
    int32_t phys_page, int tok_in_page, int32_t tok, int pos
) {
    const int n_kv = Q4_N_QSA * Q4_QSA_HKV * Q4_QSA_HD;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_kv) {
        int qsa = tid / (Q4_QSA_HKV * Q4_QSA_HD);
        int rem = tid % (Q4_QSA_HKV * Q4_QSA_HD);
        int hkv = rem / Q4_QSA_HD;
        int d   = rem % Q4_QSA_HD;
        size_t page_stride = (size_t)Q4_N_QSA * Q4_PAGE_SIZE * Q4_QSA_HKV * Q4_QSA_HD;
        size_t off = (size_t)phys_page * page_stride
                   + (((size_t)qsa * Q4_PAGE_SIZE + (size_t)tok_in_page) * Q4_QSA_HKV + (size_t)hkv) * Q4_QSA_HD
                   + (size_t)d;
        float kv = sinf((float)(tok * 13 + pos * 7 + tid) * 0.01f);
        float vv = cosf((float)(tok * 17 + pos * 11 + tid) * 0.01f);
        d_kv_k16[off] = __float2half(kv);
        d_kv_v16[off] = __float2half(vv);
    }
    const int n_pool = Q4_N_QSA * Q4_QSA_IDX_D;
    if (tid < n_pool) {
        int qsa = tid / Q4_QSA_IDX_D;
        int d   = tid % Q4_QSA_IDX_D;
        int pool_idx = tok_in_page / 4;
        size_t p_stride = (size_t)Q4_N_QSA * Q4_POOL_PER_PAGE * Q4_QSA_IDX_D;
        size_t poff = (size_t)phys_page * p_stride
                    + ((size_t)qsa * Q4_POOL_PER_PAGE + (size_t)pool_idx) * Q4_QSA_IDX_D + (size_t)d;
        d_pool_k[poff] = __float2half((float)((tok + pos + d) % 97) * 0.01f);
    }
}

static int ensure_slot_pages_test(Q4Engine *e, int slot, int need_pages) {
    int have = e->slot_pages[slot];
    if (need_pages <= have) return 0;
    if (need_pages > e->max_lpages) return -2;
    int32_t *hrow = e->h_page_table + (size_t)slot * e->max_lpages;
    for (int lp = have; lp < need_pages; lp++) {
        if (e->free_top < 1) return -3;
        hrow[lp] = e->free_pages[--e->free_top];
    }
    e->slot_pages[slot] = need_pages;
    cudaMemcpyAsync(e->d_page_table + (size_t)slot * e->max_lpages, hrow,
                    (size_t)need_pages * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    return 0;
}

static int step_token_gpu(Q4Engine *e, int slot, int pos, int32_t tok) {
    int lp = pos / Q4_PAGE_SIZE;
    if (ensure_slot_pages_test(e, slot, lp + 1) < 0) return -1;
    if (pkv_cow_range(e, slot, pos, pos) < 0) return -2;
    int32_t phys = e->h_page_table[(size_t)slot * e->max_lpages + lp];
    int blk = 256;
    k_step_recurrent_buf<<<(int)((PKV_CONV_F + blk - 1) / blk), blk, 0, e->stream>>>(
        e->d_gdn_conv + (size_t)slot * PKV_CONV_F, (int)PKV_CONV_F, tok, pos, 0x1111u);
    k_step_recurrent_buf<<<(int)((PKV_SSM_F + blk - 1) / blk), blk, 0, e->stream>>>(
        e->d_gdn_ssm + (size_t)slot * PKV_SSM_F, (int)PKV_SSM_F, tok, pos, 0x2222u);
    k_step_recurrent_buf<<<(int)((PKV_PLE_F + blk - 1) / blk), blk, 0, e->stream>>>(
        e->d_ple_hist + (size_t)slot * PKV_PLE_F, (int)PKV_PLE_F, tok, pos, 0x3333u);
    k_step_recurrent_buf<<<(int)((PKV_ACC_F + blk - 1) / blk), blk, 0, e->stream>>>(
        e->d_qsa_k_raw_acc + (size_t)slot * PKV_ACC_F, (int)PKV_ACC_F, tok, pos, 0x4444u);
    const int n_kv = Q4_N_QSA * Q4_QSA_HKV * Q4_QSA_HD;
    k_write_kv_token<<<(n_kv + blk - 1) / blk, blk, 0, e->stream>>>(
        e->d_kv_k16, e->d_kv_v16, e->d_pool_k, phys, pos % Q4_PAGE_SIZE, tok, pos);
    return 0;
}

static void download_slot_state(Q4Engine *e, int slot, uint8_t *out) {
    cudaStreamSynchronize(e->stream);
    float *arr[4] = { e->d_gdn_conv, e->d_gdn_ssm, e->d_ple_hist, e->d_qsa_k_raw_acc };
    const size_t n[4] = { PKV_CONV_F, PKV_SSM_F, PKV_PLE_F, PKV_ACC_F };
    size_t off = 0;
    for (int i = 0; i < 4; i++) {
        size_t nb = n[i] * sizeof(float);
        cudaMemcpy(out + off, arr[i] + (size_t)slot * n[i], nb, cudaMemcpyDeviceToHost);
        off += nb;
    }
}

/* Download exact FP16 K+V for positions [0, n_toks) of `slot` for bit-exact comparison. */
static void download_slot_kv_prefix(Q4Engine *e, int slot, int n_toks, __half *out_k, __half *out_v) {
    cudaStreamSynchronize(e->stream);
    const size_t page_stride = (size_t)Q4_N_QSA * Q4_PAGE_SIZE * Q4_QSA_HKV * Q4_QSA_HD;
    const size_t page_bytes  = page_stride * sizeof(__half);
    __half *tmp_k = (__half *)malloc(page_bytes);
    __half *tmp_v = (__half *)malloc(page_bytes);
    const int32_t *hrow = e->h_page_table + (size_t)slot * e->max_lpages;
    const size_t per_tok_elems = (size_t)Q4_N_QSA * Q4_QSA_HKV * Q4_QSA_HD;
    const int n_pages = (n_toks + Q4_PAGE_SIZE - 1) / Q4_PAGE_SIZE;
    for (int lp = 0; lp < n_pages; lp++) {
        int32_t phys = hrow[lp];
        cudaMemcpy(tmp_k, e->d_kv_k16 + (size_t)phys * page_stride, page_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(tmp_v, e->d_kv_v16 + (size_t)phys * page_stride, page_bytes, cudaMemcpyDeviceToHost);
        int t_end = (lp + 1) * Q4_PAGE_SIZE;
        if (t_end > n_toks) t_end = n_toks;
        for (int t = lp * Q4_PAGE_SIZE; t < t_end; t++) {
            int tip = t % Q4_PAGE_SIZE;
            for (int qsa = 0; qsa < Q4_N_QSA; qsa++) {
                size_t src_off = ((size_t)qsa * Q4_PAGE_SIZE + (size_t)tip) * Q4_QSA_HKV * Q4_QSA_HD;
                size_t dst_off = (size_t)t * per_tok_elems + (size_t)qsa * Q4_QSA_HKV * Q4_QSA_HD;
                memcpy(out_k + dst_off, tmp_k + src_off, (size_t)Q4_QSA_HKV * Q4_QSA_HD * sizeof(__half));
                memcpy(out_v + dst_off, tmp_v + src_off, (size_t)Q4_QSA_HKV * Q4_QSA_HD * sizeof(__half));
            }
        }
    }
    free(tmp_k);
    free(tmp_v);
}

static Q4Engine *create_test_engine(int n_slots, int max_pages, int max_entries) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%d", max_entries);
    setenv("AWZEAL_PREFIX_KV", "1", 1);
    setenv("AWZEAL_PKV_MAX_ENTRIES", buf, 1);

    Q4Engine *e = (Q4Engine *)calloc(1, sizeof(Q4Engine));
    e->n_slots    = n_slots;
    e->max_pages  = max_pages;
    e->max_lpages = 8; /* up to 512 tokens */
    e->kv_quant   = 0; /* lossless FP16 */
    cudaError_t s_err = cudaStreamCreate(&e->stream);
    if (s_err != cudaSuccess) {
        fprintf(stderr, "[FATAL] cudaStreamCreate failed: %s\n", cudaGetErrorString(s_err));
        free(e);
        return nullptr;
    }

    e->free_pages   = (int *)malloc((size_t)max_pages * sizeof(int));
    e->free_top     = max_pages;
    for (int i = 0; i < max_pages; i++) e->free_pages[i] = max_pages - 1 - i;
    e->h_page_table = (int32_t *)malloc((size_t)(n_slots + 1) * e->max_lpages * sizeof(int32_t));
    for (int i = 0; i < (n_slots + 1) * e->max_lpages; i++) e->h_page_table[i] = max_pages;
    e->slot_pages   = (int *)calloc((size_t)(n_slots + 1), sizeof(int));
    e->lora         = calloc(1, sizeof(Q4LoraState));

    const size_t n_st = (size_t)(n_slots + 1);
    const size_t kv_elems = (size_t)(max_pages + 1) * Q4_N_QSA * Q4_PAGE_SIZE * Q4_QSA_HKV * Q4_QSA_HD;
    const size_t pool_elems = (size_t)(max_pages + 1) * Q4_N_QSA * Q4_POOL_PER_PAGE * Q4_QSA_IDX_D;

    cudaError_t err = cudaSuccess;
    err = cudaMalloc(&e->d_page_table,    (size_t)(n_slots + 1) * e->max_lpages * sizeof(int32_t));
    if (err == cudaSuccess) err = cudaMalloc(&e->d_gdn_conv,      n_st * PKV_CONV_F * sizeof(float));
    if (err == cudaSuccess) err = cudaMalloc(&e->d_gdn_ssm,       n_st * PKV_SSM_F  * sizeof(float));
    if (err == cudaSuccess) err = cudaMalloc(&e->d_ple_hist,      n_st * PKV_PLE_F  * sizeof(float));
    if (err == cudaSuccess) err = cudaMalloc(&e->d_qsa_k_raw_acc, n_st * PKV_ACC_F  * sizeof(float));
    if (err == cudaSuccess) err = cudaMalloc(&e->d_kv_k16,        kv_elems * sizeof(__half));
    if (err == cudaSuccess) err = cudaMalloc(&e->d_kv_v16,        kv_elems * sizeof(__half));
    if (err == cudaSuccess) err = cudaMalloc(&e->d_pool_k,        pool_elems * sizeof(__half));
    if (err != cudaSuccess) {
        fprintf(stderr, "[FATAL] CUDA alloc failed: %s\n", cudaGetErrorString(err));
        return nullptr;
    }
    cudaMemset(e->d_kv_k16, 0, kv_elems * sizeof(__half));
    cudaMemset(e->d_kv_v16, 0, kv_elems * sizeof(__half));
    cudaMemset(e->d_pool_k, 0, pool_elems * sizeof(__half));
    pkv_init(e);
    for (int s = 0; s < n_slots; s++) q4_slot_reset(e, s);
    return e;
}

static void destroy_test_engine(Q4Engine *e) {
    if (!e) return;
    pkv_destroy(e);
    cudaFree(e->d_page_table);
    cudaFree(e->d_gdn_conv);
    cudaFree(e->d_gdn_ssm);
    cudaFree(e->d_ple_hist);
    cudaFree(e->d_qsa_k_raw_acc);
    cudaFree(e->d_kv_k16);
    cudaFree(e->d_kv_v16);
    cudaFree(e->d_pool_k);
    cudaStreamDestroy(e->stream);
    free(e->free_pages);
    free(e->h_page_table);
    free(e->slot_pages);
    free(e->lora);
    free(e);
}

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        return 1; \
    } \
} while (0)

int main(void) {
    int dev_count = 0;
    cudaError_t cerr = cudaGetDeviceCount(&dev_count);
    CHECK(cerr == cudaSuccess && dev_count > 0, "No CUDA device available");
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("[test_prefix_kv_anchors] GPU: %s (sm_%d%d), state_bytes=%zu B\n",
           prop.name, prop.major, prop.minor, pkv_state_bytes());

    /* ---- Test 1: awzeal_prefix_kv_should_anchor ---- */
    const int32_t anchors[4] = { 151657 /*<tool_call>*/, 151658 /*</tool_call>*/, 151668 /*</think>*/, 151645 /*<|im_end|>*/ };
    CHECK(awzeal_prefix_kv_should_anchor(151657, anchors, 4) == 1, "should_anchor <tool_call>");
    CHECK(awzeal_prefix_kv_should_anchor(151658, anchors, 4) == 1, "should_anchor </tool_call>");
    CHECK(awzeal_prefix_kv_should_anchor(151668, anchors, 4) == 1, "should_anchor </think>");
    CHECK(awzeal_prefix_kv_should_anchor(151645, anchors, 4) == 1, "should_anchor <|im_end|>");
    CHECK(awzeal_prefix_kv_should_anchor(42,     anchors, 4) == 0, "non-anchor must return 0");
    CHECK(awzeal_prefix_kv_should_anchor(-1,     anchors, 4) == 0, "negative token must return 0");
    CHECK(awzeal_prefix_kv_should_anchor(151657, nullptr, 4) == 0, "NULL anchors must return 0");
    CHECK(awzeal_prefix_kv_should_anchor(151657, anchors, 0) == 0, "n_anchors=0 must return 0");
    printf("  [PASS] Test 1: awzeal_prefix_kv_should_anchor\n");

    Q4Engine *e = create_test_engine(/*n_slots=*/4, /*max_pages=*/32, /*max_entries=*/6);
    CHECK(e != nullptr && q4_pkv_enabled(e) == 1, "engine creation + pkv_init");

    const size_t sb = pkv_state_bytes();
    uint8_t *ref_state_73  = (uint8_t *)malloc(sb);
    uint8_t *ref_state_131 = (uint8_t *)malloc(sb);
    uint8_t *ref_state_90  = (uint8_t *)malloc(sb);
    uint8_t *ref_state_145 = (uint8_t *)malloc(sb);
    uint8_t *got_state     = (uint8_t *)malloc(sb);

    int32_t seq[180];
    for (int i = 0; i < 180; i++) seq[i] = 1000 + i;
    seq[72]  = 151668; /* </think> at index 72 -> prefix length P = 73 (off 64-tok boundary!) */
    seq[130] = 151657; /* <tool_call> at index 130 -> prefix length P = 131 (off 64-tok boundary!) */

    /* ---- Test 2: Mid-block anchor at pos 73 + boundary at pos 64 + donor mutation safety ---- */
    for (int p = 0; p < 64; p++) CHECK(step_token_gpu(e, 0, p, seq[p]) == 0, "step 0..63");
    int ent_64 = q4_pkv_insert(e, 0, seq, 64);
    CHECK(ent_64 >= 0, "insert 64-tok boundary");
    int out_P = 0, out_is_anchor = -1; int32_t out_tok = 0;
    CHECK(awzeal_prefix_kv_entry_info(e, ent_64, &out_P, &out_is_anchor, &out_tok) == 1 && out_P == 64 && out_is_anchor == 0,
          "boundary entry metadata");

    for (int p = 64; p < 73; p++) CHECK(step_token_gpu(e, 0, p, seq[p]) == 0, "step 64..72");
    CHECK(awzeal_prefix_kv_should_anchor(seq[72], anchors, 4) == 1, "token 72 triggers anchor");
    download_slot_state(e, 0, ref_state_73);

    const size_t per_tok_elems = (size_t)Q4_N_QSA * Q4_QSA_HKV * Q4_QSA_HD;
    __half *ref_k73 = (__half *)malloc(73 * per_tok_elems * sizeof(__half));
    __half *ref_v73 = (__half *)malloc(73 * per_tok_elems * sizeof(__half));
    __half *got_k73 = (__half *)malloc(73 * per_tok_elems * sizeof(__half));
    __half *got_v73 = (__half *)malloc(73 * per_tok_elems * sizeof(__half));
    download_slot_kv_prefix(e, 0, 73, ref_k73, ref_v73);

    int ent_73 = awzeal_prefix_kv_snapshot_anchor(e, 0, seq, 73, seq[72]);
    CHECK(ent_73 >= 0 && ent_73 != ent_64, "snapshot anchor at pos 73");
    CHECK(awzeal_prefix_kv_entry_info(e, ent_73, &out_P, &out_is_anchor, &out_tok) == 1 &&
          out_P == 73 && out_is_anchor == 1 && out_tok == 151668, "anchor 73 metadata");

    /* Donor slot 0 continues decoding to pos 128 (heavily writing page 1 positions 73..127!) */
    for (int p = 73; p < 128; p++) CHECK(step_token_gpu(e, 0, p, seq[p]) == 0, "step 73..127");
    CHECK(q4_pkv_cow_write_pages(e) == 0, "donor continuation past pos 73 must incur 0 write-path CoW stalls");

    int ent_128 = q4_pkv_insert(e, 0, seq, 128);
    CHECK(ent_128 >= 0, "insert 128-tok boundary");

    /* Continue donor slot 0 to pos 131 (<tool_call>) and snapshot second mid-block anchor! */
    for (int p = 128; p < 131; p++) CHECK(step_token_gpu(e, 0, p, seq[p]) == 0, "step 128..130");
    CHECK(awzeal_prefix_kv_should_anchor(seq[130], anchors, 4) == 1, "token 130 triggers anchor");
    download_slot_state(e, 0, ref_state_131);
    int ent_131 = awzeal_prefix_kv_snapshot_anchor(e, 0, seq, 131, seq[130]);
    CHECK(ent_131 >= 0, "snapshot anchor at pos 131");

    /* Keep mutating slot 0 through pos 160 to verify anchor 131 partial page 2 stays frozen */
    for (int p = 131; p < 160; p++) CHECK(step_token_gpu(e, 0, p, seq[p]) == 0, "step 131..159");
    CHECK(q4_pkv_cow_write_pages(e) == 0, "donor continuation past pos 131 must incur 0 write-path CoW stalls");

    /* Turn 2a: diverges right after pos 73 (rewrote post-</think> continuation) */
    int32_t turn2a[90];
    memcpy(turn2a, seq, 73 * sizeof(int32_t));
    for (int p = 73; p < 90; p++) turn2a[p] = 50000 + p;

    int hit_ent = -1;
    int hit_P = q4_pkv_lookup(e, turn2a, 90, 89, &hit_ent);
    CHECK(hit_P == 73 && hit_ent == ent_73, "lookup turn2a must hit anchor pos 73 (not 64)");
    CHECK(q4_pkv_restore(e, hit_ent, 1) == 73, "restore anchor 73 into slot 1");

    /* Verify BIT-EXACT GDN/conv/PLE/QSA recurrent state + KV pages at pos 73! */
    download_slot_state(e, 1, got_state);
    CHECK(memcmp(got_state, ref_state_73, sb) == 0, "BIT-EXACT recurrent state parity at pos 73");
    download_slot_kv_prefix(e, 1, 73, got_k73, got_v73);
    CHECK(memcmp(got_k73, ref_k73, 73 * per_tok_elems * sizeof(__half)) == 0, "BIT-EXACT K parity at pos 73");
    CHECK(memcmp(got_v73, ref_v73, 73 * per_tok_elems * sizeof(__half)) == 0, "BIT-EXACT V parity at pos 73");

    /* Verify page 0 is shared zero-copy with donor while partial page 1 is private CoW */
    int32_t s0_pages[8], s1_pages[8];
    q4_pkv_slot_pages(e, 0, s0_pages, 8);
    q4_pkv_slot_pages(e, 1, s1_pages, 8);
    CHECK(s1_pages[0] == s0_pages[0], "full page 0 must be shared zero-copy");
    CHECK(s1_pages[1] != s0_pages[1], "partial page 1 must be private CoW page");

    /* Continue slot 1 from restored pos 73 -> 90 vs fresh from-scratch slot 2 from 0 -> 90 */
    for (int p = 73; p < 90; p++) CHECK(step_token_gpu(e, 1, p, turn2a[p]) == 0, "slot 1 step 73..89");
    q4_slot_reset(e, 2);
    for (int p = 0; p < 90; p++) CHECK(step_token_gpu(e, 2, p, turn2a[p]) == 0, "slot 2 from-scratch 0..89");
    download_slot_state(e, 1, got_state);
    download_slot_state(e, 2, ref_state_90);
    CHECK(memcmp(got_state, ref_state_90, sb) == 0, "BIT-EXACT end-to-end recurrent parity after pos 73 restore -> 90");
    printf("  [PASS] Test 2: mid-block pos=73 (</think>) bit-exact GDN/SWA/KV snapshot & restore\n");

    /* ---- Test 3: Deepest-match lookup across {64, 73, 128, 131} + pos 131 bit-exact restore ---- */
    int32_t q_div66[90];
    memcpy(q_div66, seq, 66 * sizeof(int32_t));
    for (int p = 66; p < 90; p++) q_div66[p] = 60000 + p;
    CHECK(q4_pkv_lookup(e, q_div66, 90, 89, &hit_ent) == 64 && hit_ent == ent_64, "diverge at 66 -> hit boundary 64");

    int32_t q_div129[140];
    memcpy(q_div129, seq, 129 * sizeof(int32_t));
    for (int p = 129; p < 140; p++) q_div129[p] = 70000 + p;
    CHECK(q4_pkv_lookup(e, q_div129, 140, 139, &hit_ent) == 128 && hit_ent == ent_128, "diverge at 129 -> hit boundary 128");

    int32_t turn2b[145];
    memcpy(turn2b, seq, 131 * sizeof(int32_t));
    for (int p = 131; p < 145; p++) turn2b[p] = 80000 + p;
    CHECK(q4_pkv_lookup(e, turn2b, 145, 144, &hit_ent) == 131 && hit_ent == ent_131, "diverge at 131 -> hit anchor 131");
    CHECK(q4_pkv_restore(e, hit_ent, 1) == 131, "restore anchor 131 into slot 1");
    download_slot_state(e, 1, got_state);
    CHECK(memcmp(got_state, ref_state_131, sb) == 0, "BIT-EXACT recurrent state parity at pos 131");

    for (int p = 131; p < 145; p++) CHECK(step_token_gpu(e, 1, p, turn2b[p]) == 0, "slot 1 step 131..144");
    q4_slot_reset(e, 2);
    for (int p = 0; p < 145; p++) CHECK(step_token_gpu(e, 2, p, turn2b[p]) == 0, "slot 2 from-scratch 0..144");
    download_slot_state(e, 1, got_state);
    download_slot_state(e, 2, ref_state_145);
    CHECK(memcmp(got_state, ref_state_145, sb) == 0, "BIT-EXACT end-to-end recurrent parity after pos 131 restore -> 145");
    printf("  [PASS] Test 3: mid-block pos=131 (<tool_call>) bit-exact restore & deepest-match coexistence {64,73,128,131}\n");

    /* ---- Test 4: Multi-restore immutability of anchor 73 across slots 1, 2, 3 ---- */
    CHECK(q4_pkv_restore(e, ent_73, 1) == 73, "multi-restore slot 1");
    CHECK(q4_pkv_restore(e, ent_73, 2) == 73, "multi-restore slot 2");
    for (int p = 73; p < 82; p++) {
        CHECK(step_token_gpu(e, 1, p, 31000 + p) == 0, "mutate slot 1");
        CHECK(step_token_gpu(e, 2, p, 41000 + p) == 0, "mutate slot 2");
    }
    CHECK(q4_pkv_restore(e, ent_73, 3) == 73, "multi-restore slot 3");
    download_slot_state(e, 3, got_state);
    CHECK(memcmp(got_state, ref_state_73, sb) == 0, "slot 3 still bit-exact after slots 1 & 2 diverged");
    download_slot_kv_prefix(e, 3, 73, got_k73, got_v73);
    CHECK(memcmp(got_k73, ref_k73, 73 * per_tok_elems * sizeof(__half)) == 0, "slot 3 KV K still bit-exact");
    CHECK(memcmp(got_v73, ref_v73, 73 * per_tok_elems * sizeof(__half)) == 0, "slot 3 KV V still bit-exact");
    printf("  [PASS] Test 4: multi-restore anchor immutability across 3 diverging slots\n");

    /* ---- Test 5: LoRA-keyed anchor isolation ---- */
    const uint64_t lora_a = 0xDEADBEEF12345678ull;
    const uint64_t lora_b = 0x1111222233334444ull;
    int ent_lora = awzeal_prefix_kv_snapshot_anchor_keyed(e, 3, seq, 73, 151668, lora_a);
    CHECK(ent_lora >= 0 && ent_lora != ent_73, "LoRA-keyed anchor snapshot");
    CHECK(q4_pkv_lookup_keyed(e, turn2a, 90, 89, lora_a, &hit_ent) == 73 && hit_ent == ent_lora, "LoRA-A hits LoRA-A anchor");
    CHECK(q4_pkv_lookup_keyed(e, turn2a, 90, 89, lora_b, &hit_ent) == 0 && hit_ent == -1, "LoRA-B must miss");
    CHECK(q4_pkv_lookup_keyed(e, turn2a, 90, 89, 0ull, &hit_ent) == 73 && hit_ent == ent_73, "base hits base anchor");

    long long astats[4] = {0};
    awzeal_prefix_kv_anchor_stats(e, astats);
    CHECK(astats[0] >= 3 && astats[1] >= 4 && astats[2] >= 3 && astats[3] >= 3, "anchor_stats populated");
    printf("  [PASS] Test 5: LoRA-keyed anchor isolation & anchor_stats (inserts=%lld hits=%lld cow_pages=%lld live=%lld)\n",
           astats[0], astats[1], astats[2], astats[3]);

    /* ---- Test 6: Boundary preservation under anchor eviction pressure & zero page leak ---- */
    Q4Engine *e2 = create_test_engine(/*n_slots=*/2, /*max_pages=*/24, /*max_entries=*/4);
    CHECK(e2 != nullptr, "create eviction-test engine (max_entries=4)");
    for (int p = 0; p < 64; p++) CHECK(step_token_gpu(e2, 0, p, seq[p]) == 0, "e2 step 0..63");
    int b64 = q4_pkv_insert(e2, 0, seq, 64);
    for (int p = 64; p < 73; p++) CHECK(step_token_gpu(e2, 0, p, seq[p]) == 0, "e2 step 64..72");
    int a73 = awzeal_prefix_kv_snapshot_anchor(e2, 0, seq, 73, 151668);
    for (int p = 73; p < 128; p++) CHECK(step_token_gpu(e2, 0, p, seq[p]) == 0, "e2 step 73..127");
    int b128 = q4_pkv_insert(e2, 0, seq, 128);
    for (int p = 128; p < 131; p++) CHECK(step_token_gpu(e2, 0, p, seq[p]) == 0, "e2 step 128..130");
    int a131 = awzeal_prefix_kv_snapshot_anchor(e2, 0, seq, 131, 151657);
    CHECK(b64 >= 0 && a73 >= 0 && b128 >= 0 && a131 >= 0, "fill 2 boundaries + 2 anchors");

    /* Insert 3 more mid-block anchors -> MUST evict older anchors while PRESERVING BOTH 64-tok boundaries! */
    for (int extra = 0; extra < 3; extra++) {
        int target_p = 135 + extra * 4;
        for (int p = (extra == 0 ? 131 : 135 + (extra - 1) * 4); p < target_p; p++) {
            CHECK(step_token_gpu(e2, 0, p, seq[p]) == 0, "e2 extra step");
        }
        CHECK(awzeal_prefix_kv_snapshot_anchor(e2, 0, seq, target_p, 151657) >= 0, "insert extra anchor");
    }
    CHECK(q4_pkv_lookup(e2, q_div66, 90, 89, &hit_ent) == 64, "64-tok boundary survived anchor pressure");
    CHECK(q4_pkv_lookup(e2, q_div129, 140, 139, &hit_ent) == 128, "128-tok boundary survived anchor pressure");

    /* Zero page leak check across BOTH engines */
    for (int s = 0; s < 4; s++) q4_slot_reset(e, s);
    CHECK(q4_pkv_evict(e, -1) == 0, "evict all e");
    long long st_e[16] = {0};
    q4_pkv_stats(e, st_e);
    CHECK(st_e[2] == 0 && st_e[4] == 0 && st_e[13] == 0, "e: zero live entries, zero extra refs, zero leaked pages");

    for (int s = 0; s < 2; s++) q4_slot_reset(e2, s);
    CHECK(q4_pkv_evict(e2, -1) == 0, "evict all e2");
    long long st_e2[16] = {0};
    q4_pkv_stats(e2, st_e2);
    CHECK(st_e2[2] == 0 && st_e2[4] == 0 && st_e2[13] == 0, "e2: zero live entries, zero extra refs, zero leaked pages");
    printf("  [PASS] Test 6: 64-tok boundary preservation under anchor eviction & zero page leaks\n");

    free(ref_state_73); free(ref_state_131); free(ref_state_90); free(ref_state_145); free(got_state);
    free(ref_k73); free(ref_v73); free(got_k73); free(got_v73);
    destroy_test_engine(e2);
    destroy_test_engine(e);

    printf("[ALL 6 CUDA PREFIX-KV ANCHOR TESTS PASSED — BIT-EXACT ON LIVE GPU]\n");
    return 0;
}
