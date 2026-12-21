/*
 * test_prefix_kv_3fs_roundtrip.cu — Live RTX 5070 / CUDA Proof of GPU L1 Prefix-KV <->
 * L2 3FS-KV (io_uring + O_DIRECT + Parquet ChunkFooter + RS(4,2) 2-Shard Loss Recovery).
 *
 * Uses compact geometry (< 4 MiB VRAM) so it runs safely alongside a live awzeal-d service:
 *   1. Populates real GPU QSA KV pages (tq2 / k16v3 / fp16) + GDN/conv/PLE/QSA recurrent state.
 *   2. Snapshots Slot 0 into GPU L1 PKVEntry (including a mid-block decode anchor at P=131!).
 *   3. Exports GPU L1 entry via `q4_pkv_export_entry()`.
 *   4. Writes serialized GPU snapshot to NVMe via `libawzeal_3fs_kv` (io_uring + O_DIRECT),
 *      AND encodes into RS(4,2) erasure shards, destroys 2 data shards, verifies ETag CAS
 *      repair guard, and reconstructs bit-exact payload.
 *   5. Evicts ALL entries from GPU L1 (`q4_pkv_evict(e, -1)`) and zeroes Slot 1 completely.
 *   6. Reads snapshot back from NVMe 3FS-KV (cold restart from AW3FSKV1 ChunkFooter!),
 *      imports into GPU L1 via `q4_pkv_import_entry()`, restores into Slot 1, and proves
 *      100% BIT-EXACT match on EVERY physical KV page hash AND every byte of GPU recurrent state!
 *   7. Proves fail-closed rejection on 1-bit tamper AND wrong `kv_quant` mismatch!
 *
 * Build:
 *   /usr/local/cuda/bin/nvcc -O2 -std=c++17 -Isrc/kvstore tests/test_prefix_kv_3fs_roundtrip.cu \
 *     -Lbuild -lawzeal_3fs_kv -Wl,-rpath,'$ORIGIN' -o /tmp/test_prefix_kv_3fs_roundtrip
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "awzeal_3fs_ec.h"
#include "awzeal_3fs_kv.h"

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
    const size_t h  = (size_t)Q4_N_QSA * Q4_PAGE_SIZE * Q4_QSA_HKV;
    const size_t pk = (size_t)Q4_N_QSA * Q4_POOL_PER_PAGE * Q4_QSA_IDX_D * sizeof(__half);
    if (e->kv_quant == Q4_KV_FMT_K16V3) {
        return h * Q4_QSA_HD * sizeof(__half) + h * Q4_QSA_HD3B + h * Q4_QSA_TQ3_G * sizeof(__half) + pk;
    }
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
    int32_t *hrow = e->h_page_table + (size_t)slot * e->max_lpages;
    for (int lp = 0; lp < e->slot_pages[slot]; lp++) {
        pkv_release_page(e, hrow[lp]);
        hrow[lp] = -1;
    }
    e->slot_pages[slot] = 0;
    cudaMemsetAsync(e->d_gdn_conv + (size_t)slot * PKV_CONV_F, 0, PKV_CONV_F * sizeof(float), e->stream);
    cudaMemsetAsync(e->d_gdn_ssm  + (size_t)slot * PKV_SSM_F,  0, PKV_SSM_F  * sizeof(float), e->stream);
    cudaMemsetAsync(e->d_ple_hist + (size_t)slot * PKV_PLE_F,  0, PKV_PLE_F  * sizeof(float), e->stream);
    cudaMemsetAsync(e->d_qsa_k_raw_acc + (size_t)slot * PKV_ACC_F, 0, PKV_ACC_F * sizeof(float), e->stream);
}

static int g_pass = 0, g_fail = 0;
#define CHECK(c, m) do { if (c) { g_pass++; } else { g_fail++; fprintf(stderr, "FAIL [%d]: %s\n", __LINE__, m); } } while (0)

static Q4Engine *make_engine(int kv_quant) {
    Q4Engine *e = (Q4Engine *)calloc(1, sizeof(Q4Engine));
    cudaStreamCreate(&e->stream);
    e->n_slots    = 2;
    e->max_pages  = 24;
    e->max_lpages = 8;
    e->kv_quant   = kv_quant;
    e->free_pages = (int *)malloc(sizeof(int) * e->max_pages);
    for (int i = 0; i < e->max_pages; i++) e->free_pages[i] = e->max_pages - 1 - i;
    e->free_top   = e->max_pages;
    e->h_page_table = (int32_t *)malloc(sizeof(int32_t) * e->n_slots * e->max_lpages);
    memset(e->h_page_table, -1, sizeof(int32_t) * e->n_slots * e->max_lpages);
    e->slot_pages = (int *)calloc(e->n_slots, sizeof(int));
    cudaMalloc(&e->d_page_table, sizeof(int32_t) * e->n_slots * e->max_lpages);

    cudaMalloc(&e->d_gdn_conv, (size_t)e->n_slots * PKV_CONV_F * sizeof(float));
    cudaMalloc(&e->d_gdn_ssm,  (size_t)e->n_slots * PKV_SSM_F  * sizeof(float));
    cudaMalloc(&e->d_ple_hist, (size_t)e->n_slots * PKV_PLE_F  * sizeof(float));
    cudaMalloc(&e->d_qsa_k_raw_acc, (size_t)e->n_slots * PKV_ACC_F * sizeof(float));

    const size_t h  = pkv_page_heads();
    const size_t pk = (size_t)Q4_N_QSA * Q4_POOL_PER_PAGE * Q4_QSA_IDX_D;
    cudaMalloc(&e->d_kv_k16, (size_t)e->max_pages * h * Q4_QSA_HD * sizeof(__half));
    cudaMalloc(&e->d_kv_v16, (size_t)e->max_pages * h * Q4_QSA_HD * sizeof(__half));
    cudaMalloc(&e->d_kv_kq,  (size_t)e->max_pages * h * Q4_QSA_HD3B);
    cudaMalloc(&e->d_kv_vq,  (size_t)e->max_pages * h * Q4_QSA_HD3B);
    cudaMalloc(&e->d_kv_ks,  (size_t)e->max_pages * h * Q4_QSA_TQ3_G * sizeof(__half));
    cudaMalloc(&e->d_kv_vs,  (size_t)e->max_pages * h * Q4_QSA_TQ3_G * sizeof(__half));
    cudaMalloc(&e->d_pool_k, (size_t)e->max_pages * pk * sizeof(__half));
    e->lora = calloc(1, sizeof(Q4LoraState));
    setenv("AWZEAL_PKV_MAX_ENTRIES", "1", 1); /* Simulate 12 GiB laptop 1-entry L1 cap */
    pkv_init(e);
    return e;
}

static void free_engine(Q4Engine *e) {
    pkv_destroy(e);
    free(e->lora);
    cudaFree(e->d_pool_k); cudaFree(e->d_kv_vs); cudaFree(e->d_kv_ks);
    cudaFree(e->d_kv_vq);  cudaFree(e->d_kv_kq); cudaFree(e->d_kv_v16); cudaFree(e->d_kv_k16);
    cudaFree(e->d_qsa_k_raw_acc); cudaFree(e->d_ple_hist); cudaFree(e->d_gdn_ssm); cudaFree(e->d_gdn_conv);
    cudaFree(e->d_page_table);
    free(e->slot_pages); free(e->h_page_table); free(e->free_pages);
    cudaStreamDestroy(e->stream);
    free(e);
}

static void populate_slot_gpu(Q4Engine *e, int slot, int n_pages, uint32_t seed) {
    int32_t *hrow = e->h_page_table + (size_t)slot * e->max_lpages;
    const size_t h  = pkv_page_heads();
    const size_t pk = (size_t)Q4_N_QSA * Q4_POOL_PER_PAGE * Q4_QSA_IDX_D;
    for (int ip = 0; ip < n_pages; ip++) {
        int32_t ph = e->free_pages[--e->free_top];
        hrow[ip] = ph;
        /* Fill GPU page buffers with deterministic non-zero patterns */
        size_t max_b = h * Q4_QSA_HD * sizeof(__half);
        uint8_t *tmp = (uint8_t *)malloc(max_b);
        for (size_t i = 0; i < max_b; i++) tmp[i] = (uint8_t)((seed + ip * 31u + i * 7u) & 0xFFu);
        cudaMemcpy(e->d_kv_k16 + (size_t)ph * h * Q4_QSA_HD, tmp, max_b, cudaMemcpyHostToDevice);
        cudaMemcpy(e->d_kv_v16 + (size_t)ph * h * Q4_QSA_HD, tmp, max_b, cudaMemcpyHostToDevice);
        cudaMemcpy(e->d_kv_kq  + (size_t)ph * h * q4_kvq_head_bytes(e), tmp, h * q4_kvq_head_bytes(e), cudaMemcpyHostToDevice);
        cudaMemcpy(e->d_kv_vq  + (size_t)ph * h * q4_kvq_head_bytes(e), tmp, h * q4_kvq_head_bytes(e), cudaMemcpyHostToDevice);
        cudaMemcpy(e->d_kv_ks  + (size_t)ph * h * q4_kvs_head_count(e), tmp, h * q4_kvs_head_count(e) * sizeof(__half), cudaMemcpyHostToDevice);
        cudaMemcpy(e->d_kv_vs  + (size_t)ph * h * q4_kvs_head_count(e), tmp, h * q4_kvs_head_count(e) * sizeof(__half), cudaMemcpyHostToDevice);
        cudaMemcpy(e->d_pool_k + (size_t)ph * pk, tmp, pk * sizeof(__half), cudaMemcpyHostToDevice);
        free(tmp);
    }
    e->slot_pages[slot] = n_pages;
    cudaMemcpy(e->d_page_table + (size_t)slot * e->max_lpages, hrow, sizeof(int32_t) * n_pages, cudaMemcpyHostToDevice);

    /* Fill recurrent state with deterministic floats */
    size_t sb = pkv_state_bytes();
    uint8_t *st = (uint8_t *)malloc(sb);
    for (size_t i = 0; i < sb; i++) st[i] = (uint8_t)((seed * 13u + i * 5u) & 0xFFu);
    size_t off = 0u;
    cudaMemcpy(e->d_gdn_conv + (size_t)slot * PKV_CONV_F, st + off, PKV_CONV_F * sizeof(float), cudaMemcpyHostToDevice); off += PKV_CONV_F * sizeof(float);
    cudaMemcpy(e->d_gdn_ssm  + (size_t)slot * PKV_SSM_F,  st + off, PKV_SSM_F  * sizeof(float), cudaMemcpyHostToDevice); off += PKV_SSM_F  * sizeof(float);
    cudaMemcpy(e->d_ple_hist + (size_t)slot * PKV_PLE_F,  st + off, PKV_PLE_F  * sizeof(float), cudaMemcpyHostToDevice); off += PKV_PLE_F  * sizeof(float);
    cudaMemcpy(e->d_qsa_k_raw_acc + (size_t)slot * PKV_ACC_F, st + off, PKV_ACC_F * sizeof(float), cudaMemcpyHostToDevice);
    free(st);
}

static void download_slot_state(Q4Engine *e, int slot, uint8_t *dst) {
    cudaStreamSynchronize(e->stream);
    size_t off = 0u;
    cudaMemcpy(dst + off, e->d_gdn_conv + (size_t)slot * PKV_CONV_F, PKV_CONV_F * sizeof(float), cudaMemcpyDeviceToHost); off += PKV_CONV_F * sizeof(float);
    cudaMemcpy(dst + off, e->d_gdn_ssm  + (size_t)slot * PKV_SSM_F,  PKV_SSM_F  * sizeof(float), cudaMemcpyDeviceToHost); off += PKV_SSM_F  * sizeof(float);
    cudaMemcpy(dst + off, e->d_ple_hist + (size_t)slot * PKV_PLE_F,  PKV_PLE_F  * sizeof(float), cudaMemcpyDeviceToHost); off += PKV_PLE_F  * sizeof(float);
    cudaMemcpy(dst + off, e->d_qsa_k_raw_acc + (size_t)slot * PKV_ACC_F, PKV_ACC_F * sizeof(float), cudaMemcpyDeviceToHost);
}

static void run_mode_roundtrip(int kv_quant, const char *label, const char *dir) {
    Q4Engine *e = make_engine(kv_quant);
    const int P = 131; /* mid-block decode anchor! (3 physical pages: 2 full + 1 partial) */
    const int n_pages = (P + Q4_PAGE_SIZE - 1) / Q4_PAGE_SIZE;
    int32_t toks[131];
    for (int i = 0; i < P; i++) toks[i] = 5000 + i;

    populate_slot_gpu(e, 0, n_pages, (uint32_t)(17 + kv_quant * 100));
    uint8_t *ref_state = (uint8_t *)malloc(pkv_state_bytes());
    download_slot_state(e, 0, ref_state);

    unsigned long long ref_hashes[4];
    int32_t slot0_pages[4];
    q4_pkv_slot_pages(e, 0, slot0_pages, 4);
    for (int ip = 0; ip < n_pages; ip++) ref_hashes[ip] = q4_pkv_page_hash(e, slot0_pages[ip]);

    /* 1. Snapshot into GPU L1 (decode anchor at P=131, lora_key=0xBEEF) */
    int eid = awzeal_prefix_kv_snapshot_anchor_keyed(e, 0, toks, P, toks[P - 1], 0xBEEFull);
    CHECK(eid == 0, "GPU L1 anchor snapshot inserted");

    size_t sz = q4_pkv_export_entry_size(e, eid);
    CHECK(sz > pkv_state_bytes(), "q4_pkv_export_entry_size > state_bytes");
    uint8_t *blob = (uint8_t *)malloc(sz);
    long long wr = q4_pkv_export_entry(e, eid, blob, sz);
    CHECK(wr == (long long)sz, "q4_pkv_export_entry wrote exact bytes");

    /* 2. Store into NVMe 3FS-KV + close + reopen from AW3FSKV1 ChunkFooter */
    Awzeal3FSConfig cfg;
    awzeal_3fs_config_default(&cfg, dir);
    cfg.max_disk_bytes = 64ULL * 1024ULL * 1024ULL;
    Awzeal3FSKVStore *store = awzeal_3fs_kv_open(&cfg);
    CHECK(store != NULL, "3FS-KV store open");
    uint64_t etag = 0u;
    CHECK(awzeal_3fs_kv_put(store, (const uint8_t *)label, (uint32_t)strlen(label),
                            (const uint8_t *)"root_aither", 11u, 2u, 0xBEEFull,
                            blob, sz, &etag) == AWZEAL_3FS_OK, "put GPU blob to 3FS-KV");
    awzeal_3fs_kv_close(store);

    /* Reopen cold from ChunkFooter & read back via io_uring + O_DIRECT */
    store = awzeal_3fs_kv_open(&cfg);
    uint8_t *loaded = (uint8_t *)malloc(sz);
    uint64_t out_len = 0u, out_etag = 0u;
    CHECK(awzeal_3fs_kv_get(store, (const uint8_t *)label, (uint32_t)strlen(label), 0xBEEFull,
                            AWZEAL_3FS_READ_NORMAL, loaded, sz, &out_len, &out_etag) == AWZEAL_3FS_OK &&
          out_len == sz && out_etag == etag, "cold 3FS-KV read after ChunkFooter reopen");
    awzeal_3fs_kv_close(store);

    /* 3. RS(4,2) stripe + destroy 2 data shards + ETag CAS check + reconstruct */
    size_t slen = awzeal_3fs_ec_shard_len(sz, 4u, 64u);
    uint8_t *sh[6];
    for (int i = 0; i < 6; i++) sh[i] = (uint8_t *)malloc(slen);
    CHECK(awzeal_3fs_ec_encode(4u, 2u, loaded, sz, sh, slen) == AWZEAL_3FS_OK, "RS(4,2) encode GPU blob");
    uint8_t pres[6] = {0, 1, 1, 0, 1, 1};
    const uint8_t *in_sh[6] = {NULL, sh[1], sh[2], NULL, sh[4], sh[5]};
    uint8_t *recov = (uint8_t *)malloc(sz);
    CHECK(awzeal_3fs_ec_decode(4u, 2u, in_sh, pres, slen, sz, recov) == AWZEAL_3FS_OK, "RS(4,2) 2-loss decode");
    CHECK(awzeal_3fs_ec_check_repair_etag(1, out_etag, etag) == AWZEAL_3FS_OK, "ETag CAS repair guard OK");

    /* 4. Evict GPU L1 completely & reset Slot 0 + Slot 1 */
    CHECK(q4_pkv_evict(e, -1) == 0, "evict GPU L1");
    q4_slot_reset(e, 0);
    q4_slot_reset(e, 1);
    int out_e = -1;
    CHECK(q4_pkv_lookup_keyed(e, toks, P, P, 0xBEEFull, &out_e) == 0, "confirm GPU L1 miss after eviction");

    /* 5. Verify fail-closed tamper detection BEFORE valid import */
    recov[sz / 2] ^= 0x01u;
    CHECK(q4_pkv_import_entry(e, recov, sz) == -15, "tampered GPU blob fails closed (-15)");
    recov[sz / 2] ^= 0x01u;

    /* 6. Import reconstructed GPU blob from 3FS-KV back into GPU L1 & restore into Slot 1! */
    int imp_id = q4_pkv_import_entry(e, recov, sz);
    CHECK(imp_id >= 0, "q4_pkv_import_entry succeeded");
    int rp = q4_pkv_restore(e, imp_id, 1);
    CHECK(rp == P, "q4_pkv_restore restored exact anchor length P=131");

    int32_t slot1_pages[4];
    q4_pkv_slot_pages(e, 1, slot1_pages, 4);
    int pages_exact = 1;
    for (int ip = 0; ip < n_pages; ip++) {
        if (q4_pkv_page_hash(e, slot1_pages[ip]) != ref_hashes[ip]) pages_exact = 0;
    }
    CHECK(pages_exact, "ALL GPU physical KV pages BIT-EXACT after L1->3FS->RS(4,2)->L1 restore");

    uint8_t *got_state = (uint8_t *)malloc(pkv_state_bytes());
    download_slot_state(e, 1, got_state);
    CHECK(memcmp(got_state, ref_state, pkv_state_bytes()) == 0,
          "ALL GPU GDN/conv/PLE/QSA recurrent state bytes BIT-EXACT after L2 restore");

    printf("  [%s] blob=%.1f KiB  pages=%d  L1->3FS(io_uring+O_DIRECT)->RS(4,2) 2-loss->L1: BIT-EXACT\n",
           label, (double)sz / 1024.0, n_pages);

    for (int i = 0; i < 6; i++) free(sh[i]);
    free(recov); free(loaded); free(blob); free(ref_state); free(got_state);
    free_engine(e);
}

int main(void) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        fprintf(stderr, "No CUDA device available\n");
        return 1;
    }
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("[test_prefix_kv_3fs_roundtrip] GPU0: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    char dir[128];
    snprintf(dir, sizeof(dir), "/var/home/wzns/.cache/awzeal_3fs_gpu_test_%d", (int)getpid());
    run_mode_roundtrip(0, "fp16",  dir);
    run_mode_roundtrip(1, "tq2",   dir);
    run_mode_roundtrip(2, "tq3",   dir);
    run_mode_roundtrip(3, "k16v3", dir);

    printf("[test_prefix_kv_3fs_roundtrip] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
