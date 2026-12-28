/*
 * test_prefix_kv_eviction.cu — Live CUDA regression test for KV page pool eviction on exhaustion
 *                              (ensure_slot_pages, pkv_cow_range, pkv_map_prefix).
 *
 * Verifies that when the physical KV page pool is full:
 *   1. ensure_slot_pages() evicts the oldest (LRU) saved prefix(es) and succeeds instead of -3 (-103),
 *      while preserving newer saved prefixes.
 *   2. pkv_cow_range() on a page shared exclusively with the oldest saved prefix evicts that prefix,
 *      making the page private (zero copy needed) and succeeds instead of -3 (-103).
 *   3. pkv_cow_range() on a page shared with another active slot evicts the oldest unshared saved
 *      prefix to free a CoW page, copies bit-exact, and leaves the sibling slot uncorrupted.
 *   4. q4_pkv_restore() of a mid-block anchor (partial tail page) under 0 free pages evicts the
 *      oldest OTHER saved prefix without evicting the target entry being restored.
 *   5. Genuinely impossible allocations (all pages held by active slots, 0 saved prefixes) still
 *      fail cleanly with -3 and zero page leaks.
 *
 * Total GPU memory footprint < 4 MiB (safe alongside live inference services).
 *
 * Build & run (into /tmp so worktree stays clean):
 *   nvcc -O2 -std=c++17 tests/test_prefix_kv_eviction.cu -o /tmp/test_prefix_kv_eviction
 *   /tmp/test_prefix_kv_eviction
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    int          max_ctx;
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

static int pkv_reclaim_free_pages(Q4Engine *e, int need_free, int skip_entry);

/* Exact production ensure_slot_pages() logic under test */
static int ensure_slot_pages(Q4Engine *e, int slot, int max_pos) {
    if (slot < 0 || slot >= e->n_slots) return -1;
    int need_lp = (max_pos >> 6) + 1;
    if (need_lp > e->max_lpages) return -2;
    int have = e->slot_pages[slot];
    if (need_lp <= have) return 0;
    int add = need_lp - have;
    if (e->free_top < add) {
        pkv_reclaim_free_pages(e, add, -1);
        if (e->free_top < add) return -3;
    }
    int32_t *hrow = e->h_page_table + (size_t)slot * e->max_lpages;
    for (int lp = have; lp < need_lp; lp++) {
        hrow[lp] = e->free_pages[--e->free_top];
    }
    e->slot_pages[slot] = need_lp;
    cudaMemcpyAsync(
        e->d_page_table + (size_t)slot * e->max_lpages + have,
        hrow + have,
        (size_t)add * sizeof(int32_t),
        cudaMemcpyHostToDevice,
        e->stream
    );
    return 0;
}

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
    cudaStreamSynchronize(e->stream);
}

__global__ void k_fill_page_tag(__half *d_kv_k16, __half *d_kv_v16, int32_t phys, float tag) {
    const size_t stride = (size_t)Q4_N_QSA * Q4_PAGE_SIZE * Q4_QSA_HKV * Q4_QSA_HD;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < stride) {
        d_kv_k16[(size_t)phys * stride + tid] = __float2half(tag + (float)(tid & 15) * 0.01f);
        d_kv_v16[(size_t)phys * stride + tid] = __float2half(-tag + (float)(tid & 7) * 0.02f);
    }
}

static void stamp_slot_pages(Q4Engine *e, int slot, float tag_base) {
    const size_t stride = (size_t)Q4_N_QSA * Q4_PAGE_SIZE * Q4_QSA_HKV * Q4_QSA_HD;
    int32_t *hrow = e->h_page_table + (size_t)slot * e->max_lpages;
    for (int lp = 0; lp < e->slot_pages[slot]; lp++) {
        k_fill_page_tag<<<(int)((stride + 255) / 256), 256, 0, e->stream>>>(
            e->d_kv_k16, e->d_kv_v16, hrow[lp], tag_base + (float)lp);
    }
    cudaStreamSynchronize(e->stream);
}

static float read_page_head0(Q4Engine *e, int32_t phys) {
    const size_t stride = (size_t)Q4_N_QSA * Q4_PAGE_SIZE * Q4_QSA_HKV * Q4_QSA_HD;
    __half h;
    cudaStreamSynchronize(e->stream);
    cudaMemcpy(&h, e->d_kv_k16 + (size_t)phys * stride, sizeof(__half), cudaMemcpyDeviceToHost);
    return __half2float(h);
}

static Q4Engine *create_engine(int n_slots, int max_pages, int max_entries) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%d", max_entries);
    setenv("AWZEAL_PKV_MAX_ENTRIES", buf, 1);
    setenv("AWZEAL_PREFIX_KV", "1", 1);

    Q4Engine *e = (Q4Engine *)calloc(1, sizeof(Q4Engine));
    cudaStreamCreate(&e->stream);
    e->max_ctx = max_pages * Q4_PAGE_SIZE;
    e->n_slots = n_slots;
    e->max_pages = max_pages;
    e->max_lpages = max_pages;
    e->kv_quant = 0;

    e->free_pages = (int *)malloc((size_t)max_pages * sizeof(int));
    for (int p = 0; p < max_pages; p++) e->free_pages[p] = max_pages - 1 - p;
    e->free_top = max_pages;

    e->slot_pages = (int *)calloc((size_t)n_slots, sizeof(int));
    e->h_page_table = (int32_t *)malloc((size_t)n_slots * e->max_lpages * sizeof(int32_t));
    for (int i = 0; i < n_slots * e->max_lpages; i++) e->h_page_table[i] = max_pages;
    cudaMalloc(&e->d_page_table, (size_t)n_slots * e->max_lpages * sizeof(int32_t));

    cudaMalloc(&e->d_gdn_conv,      (size_t)n_slots * PKV_CONV_F * sizeof(float));
    cudaMalloc(&e->d_gdn_ssm,       (size_t)n_slots * PKV_SSM_F  * sizeof(float));
    cudaMalloc(&e->d_ple_hist,      (size_t)n_slots * PKV_PLE_F  * sizeof(float));
    cudaMalloc(&e->d_qsa_k_raw_acc, (size_t)n_slots * PKV_ACC_F  * sizeof(float));

    const size_t kv_elems = (size_t)max_pages * Q4_N_QSA * Q4_PAGE_SIZE * Q4_QSA_HKV * Q4_QSA_HD;
    const size_t pool_elems = (size_t)max_pages * Q4_N_QSA * Q4_POOL_PER_PAGE * Q4_QSA_IDX_D;
    cudaMalloc(&e->d_kv_k16, kv_elems * sizeof(__half));
    cudaMalloc(&e->d_kv_v16, kv_elems * sizeof(__half));
    cudaMalloc(&e->d_pool_k, pool_elems * sizeof(__half));
    e->lora = calloc(1, sizeof(Q4LoraState));
    pkv_init(e);
    return e;
}

static void destroy_engine(Q4Engine *e) {
    if (!e) return;
    for (int s = 0; s < e->n_slots; s++) q4_slot_reset(e, s);
    pkv_destroy(e);
    free(e->lora);
    cudaFree(e->d_kv_k16);
    cudaFree(e->d_kv_v16);
    cudaFree(e->d_pool_k);
    cudaFree(e->d_gdn_conv);
    cudaFree(e->d_gdn_ssm);
    cudaFree(e->d_ple_hist);
    cudaFree(e->d_qsa_k_raw_acc);
    cudaFree(e->d_page_table);
    free(e->h_page_table);
    free(e->slot_pages);
    free(e->free_pages);
    cudaStreamDestroy(e->stream);
    free(e);
}

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
        return 1; \
    } \
} while (0)

int main(void) {
    int dev_cnt = 0;
    CHECK(cudaGetDeviceCount(&dev_cnt) == cudaSuccess && dev_cnt > 0, "CUDA GPU required");

    /* ---- Test 1: ensure_slot_pages() evicts oldest saved prefixes instead of returning -3 (-103) ---- */
    {
        Q4Engine *e = create_engine(2, 8, 4);
        int32_t t1[128], t2[128], t3[128];
        for (int i = 0; i < 128; i++) { t1[i] = 1000 + i; t2[i] = 2000 + i; t3[i] = 3000 + i; }

        /* Save 3 prefixes of 2 pages each (6 of 8 pages pinned in PrefixKV, 2 free) */
        CHECK(ensure_slot_pages(e, 0, 127) == 0, "alloc p1");
        int e1 = q4_pkv_insert(e, 0, t1, 128); CHECK(e1 >= 0, "insert p1");
        q4_slot_reset(e, 0);

        CHECK(ensure_slot_pages(e, 0, 127) == 0, "alloc p2");
        int e2 = q4_pkv_insert(e, 0, t2, 128); CHECK(e2 >= 0, "insert p2");
        q4_slot_reset(e, 0);

        CHECK(ensure_slot_pages(e, 0, 127) == 0, "alloc p3");
        int e3 = q4_pkv_insert(e, 0, t3, 128); CHECK(e3 >= 0, "insert p3");
        q4_slot_reset(e, 0);
        CHECK(e->free_top == 2, "6 pages held by saved prefixes, 2 free");

        /* Request 6 pages on slot 0 (max_pos = 383): must evict p1 and p2 (oldest), keep p3, and SUCCEED */
        CHECK(ensure_slot_pages(e, 0, 383) == 0, "ensure_slot_pages recovered via LRU prefix eviction");
        CHECK(e->slot_pages[0] == 6, "slot 0 allocated 6 pages");
        CHECK(e->free_top == 0, "all 8 pages cleanly accounted for (6 slot0 + 2 p3)");

        long long st[16] = {0};
        q4_pkv_stats(e, st);
        CHECK(st[9] == 2, "exactly 2 oldest saved prefixes evicted");

        int hit = -1;
        CHECK(q4_pkv_lookup(e, t1, 128, 128, &hit) == 0, "oldest p1 was evicted");
        CHECK(q4_pkv_lookup(e, t2, 128, 128, &hit) == 0, "second-oldest p2 was evicted");
        CHECK(q4_pkv_lookup(e, t3, 128, 128, &hit) == 128 && hit == e3, "newest p3 preserved");

        q4_slot_reset(e, 0);
        q4_pkv_evict(e, -1);
        CHECK(e->free_top == 8, "zero page leaks after cleanup (Test 1)");
        destroy_engine(e);
        printf("  [PASS] Test 1: ensure_slot_pages() evicts oldest saved prefixes and recovers from pool exhaustion\n");
    }

    /* ---- Test 2: pkv_cow_range() evicts oldest saved prefix holding sole extra_ref (makes page private) ---- */
    {
        Q4Engine *e = create_engine(2, 4, 4);
        int32_t t1[256];
        for (int i = 0; i < 256; i++) t1[i] = 4000 + i;

        CHECK(ensure_slot_pages(e, 0, 255) == 0, "slot 0 fills all 4 pages");
        CHECK(e->free_top == 0, "0 free pages");
        CHECK(q4_pkv_insert(e, 0, t1, 256) >= 0, "save prefix sharing all 4 pages");

        /* Page 0 has extra_ref==1 and free_top==0: pkv_cow_range must evict saved prefix -> page 0 becomes private */
        int cow_rc = pkv_cow_range(e, 0, 0, 63);
        CHECK(cow_rc == 0, "pkv_cow_range succeeded after evicting saved prefix (page became private)");

        long long st[16] = {0};
        q4_pkv_stats(e, st);
        CHECK(st[9] == 1, "saved prefix evicted by pkv_cow_range");

        q4_slot_reset(e, 0);
        CHECK(e->free_top == 4, "zero page leaks after cleanup (Test 2)");
        destroy_engine(e);
        printf("  [PASS] Test 2: pkv_cow_range() evicts sole sharing saved prefix and recovers without -103\n");
    }

    /* ---- Test 3: pkv_cow_range() evicts oldest unshared prefix to CoW a sibling-shared page ---- */
    {
        Q4Engine *e = create_engine(2, 6, 4);
        int32_t t_old[128];
        for (int i = 0; i < 128; i++) t_old[i] = 5000 + i;

        /* Old saved prefix owns 2 pages exclusively (donor reset) */
        CHECK(ensure_slot_pages(e, 0, 127) == 0, "alloc old prefix");
        CHECK(q4_pkv_insert(e, 0, t_old, 128) >= 0, "insert old prefix");
        q4_slot_reset(e, 0);
        CHECK(e->free_top == 4, "4 free pages remaining");

        /* Slot 0 fills 2 pages, stamps them, forks to slot 1 (shares pages 0..1), then takes 2 more private pages -> free_top == 0 */
        CHECK(ensure_slot_pages(e, 0, 127) == 0, "slot 0 alloc 2 pages");
        stamp_slot_pages(e, 0, 7.0f);
        CHECK(q4_pkv_fork(e, 0, 1, 128) == 2, "fork 2 shared pages to slot 1");
        CHECK(ensure_slot_pages(e, 0, 255) == 0, "slot 0 alloc 2 more pages");
        CHECK(e->free_top == 0, "pool completely exhausted (0 free pages)");

        int32_t orig_s1_p0 = e->h_page_table[1 * e->max_lpages + 0];
        /* Slot 0 rewinds/writes into shared page 0 while slot 1 also holds it and free_top == 0 */
        int cow_rc = pkv_cow_range(e, 0, 0, 63);
        CHECK(cow_rc == 1, "pkv_cow_range evicted old prefix and CoW-copied 1 page");
        int32_t new_s0_p0 = e->h_page_table[0 * e->max_lpages + 0];
        CHECK(new_s0_p0 != orig_s1_p0, "slot 0 got private CoW page distinct from slot 1");
        CHECK(fabsf(read_page_head0(e, new_s0_p0) - 7.0f) < 1e-3f, "CoW copy preserved page contents");
        CHECK(fabsf(read_page_head0(e, orig_s1_p0) - 7.0f) < 1e-3f, "sibling slot 1 page untouched");

        q4_slot_reset(e, 0);
        q4_slot_reset(e, 1);
        CHECK(e->free_top == 6, "zero page leaks after cleanup (Test 3)");
        destroy_engine(e);
        printf("  [PASS] Test 3: pkv_cow_range() evicts oldest unshared prefix to CoW sibling-shared page\n");
    }

    /* ---- Test 4: q4_pkv_restore() mid-block anchor under 0 free pages evicts oldest OTHER prefix ---- */
    {
        Q4Engine *e = create_engine(2, 5, 4);
        int32_t t_old[128], t_anc[73];
        for (int i = 0; i < 128; i++) t_old[i] = 6000 + i;
        for (int i = 0; i < 73; i++)  t_anc[i] = 7000 + i;

        /* Old prefix holds 2 pages */
        CHECK(ensure_slot_pages(e, 0, 127) == 0, "alloc t_old");
        CHECK(q4_pkv_insert(e, 0, t_old, 128) >= 0, "insert t_old");
        q4_slot_reset(e, 0);

        /* Newer mid-block anchor (P=73: 1 full + 1 private partial = 2 pages) */
        CHECK(ensure_slot_pages(e, 0, 72) == 0, "alloc t_anc");
        stamp_slot_pages(e, 0, 11.0f);
        int e_anc = q4_pkv_insert(e, 0, t_anc, 73);
        CHECK(e_anc >= 0, "insert mid-block anchor");
        q4_slot_reset(e, 0);
        /* Remaining 1 free page consumed by slot 1 -> free_top == 0 */
        CHECK(ensure_slot_pages(e, 1, 10) == 0, "slot 1 consumes last free page");
        CHECK(e->free_top == 0, "0 free pages before restore");

        /* Restore e_anc into slot 0: needs 1 free page for partial page CoW -> evicts t_old, NOT e_anc! */
        CHECK(q4_pkv_restore(e, e_anc, 0) == 73, "q4_pkv_restore succeeded without evicting target entry");
        CHECK(fabsf(read_page_head0(e, e->h_page_table[0]) - 11.0f) < 1e-3f, "restored page 0 intact");

        q4_slot_reset(e, 0);
        q4_slot_reset(e, 1);
        q4_pkv_evict(e, -1);
        CHECK(e->free_top == 5, "zero page leaks after cleanup (Test 4)");
        destroy_engine(e);
        printf("  [PASS] Test 4: q4_pkv_restore() evicts oldest other prefix without self-eviction\n");
    }

    /* ---- Test 5: Genuinely exhausted pool with 0 saved prefixes still returns -3 cleanly ---- */
    {
        Q4Engine *e = create_engine(2, 4, 4);
        CHECK(ensure_slot_pages(e, 0, 127) == 0, "slot 0 takes 2 pages");
        CHECK(ensure_slot_pages(e, 1, 127) == 0, "slot 1 takes 2 pages");
        CHECK(e->free_top == 0, "all 4 pages held by active slots");
        CHECK(ensure_slot_pages(e, 0, 191) == -3, "truly exhausted pool with no saved prefixes returns -3");
        q4_slot_reset(e, 0);
        q4_slot_reset(e, 1);
        CHECK(e->free_top == 4, "zero page leaks after failed alloc (Test 5)");
        destroy_engine(e);
        printf("  [PASS] Test 5: truly exhausted pool with 0 saved prefixes returns -3 cleanly\n");
    }

    printf("ALL 5 PREFIX-KV EVICTION TESTS PASSED\n");
    return 0;
}
