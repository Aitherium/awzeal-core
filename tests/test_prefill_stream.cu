/*
 * test_prefill_stream.cu — Live RTX 5070 (sm_120) Verification & Overlap Proof
 *
 * Tests all 3 Slice #2 primitives in `src/cuda/awzeal_prefill_stream.cuh` with
 * strictly compact GPU buffers (<= 32 MiB VRAM peak, safe alongside live
 * awzeal-v2-5070.service):
 *   1. Bit-exact non-temporal `awzeal_fast_index_copy_multi_kernel` vs reference
 *      memcpy across 16B-aligned large/small banks, 4B-aligned & unaligned odd
 *      banks, scattered indices, sentinel skipping, and device dynamic count.
 *   2. Exact >= 256 KiB (`AWZEAL_BATCH_MEMCPY_MIN_BYTES`) threshold routing
 *      (pure policy + live mixed-size H2D dispatch & contiguous run promotion).
 *   3. `AwzealHitD2DSplit` resident cache hit vs cold host-slab miss partition
 *      (384-expert layer split, live device-side compaction kernel parity,
 *      active top-K split, and live hybrid Hit-D2D + H2D double-buffer stage).
 *   4. `AwzealPrefillDoubleBuffer` measurable `H2D(N+1) || compute(N)` overlap
 *      speedup + bit-exact 12-layer checksum parity with ZERO host sync stalls
 *      in the layer loop.
 */
#include "awzeal_prefill_stream.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>

#define CHECK_CUDA(expr) do { \
    cudaError_t _err = (expr); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "CUDA ERROR %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr, cudaGetErrorString(_err)); \
        exit(1); \
    } \
} while (0)

#define CHECK_TRUE(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); \
        return 1; \
    } \
} while (0)

static inline uint8_t pattern_byte(uint32_t seed, size_t idx) {
    uint64_t x = ((uint64_t)seed * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)idx * 0xBF58476D1CE4E5B9ULL);
    x ^= (x >> 27);
    x *= 0x94D049BB133111EBULL;
    return (uint8_t)((x >> 32) & 0xFFu);
}

static void fill_pattern(uint8_t *buf, size_t n, uint32_t seed) {
    uint32_t *w = reinterpret_cast<uint32_t *>(buf);
    size_t nw = n >> 2;
    uint32_t s = seed ^ 0xA5A55A5Au;
    for (size_t i = 0; i < nw; ++i) {
        uint32_t x = s + (uint32_t)i * 2654435761u;
        x ^= x >> 16;
        x *= 0x7FEB352Du;
        x ^= x >> 15;
        w[i] = x;
    }
    for (size_t i = nw << 2; i < n; ++i) {
        buf[i] = pattern_byte(seed, i);
    }
}

/* ========================================================================== */
/* Test 1: Bit-exact non-temporal awzeal_fast_index_copy_multi_kernel         */
/* ========================================================================== */

static int test_fast_index_copy_multi_bit_exact() {
    printf("[Test 1] Non-temporal awzeal_fast_index_copy_multi_kernel bit-exactness...\n");

    const int n_banks = 5;
    /* Bank 0: large 16B-aligned (row-outer zero-div path)
     * Bank 1: medium 16B-aligned
     * Bank 2: small 16B-aligned (flat multi-row path)
     * Bank 3: 4B-aligned non-16B-multiple
     * Bank 4: unaligned odd byte length */
    const size_t feat_bytes[5] = { 262144u, 65536u, 4096u, 1044u, 517u };
    const int src_rows = 12;
    const int dst_rows = 12;
    const int n_copy   = 7; /* active count < max_count to verify d_valid_count */
    const int max_copy = 10;

    /* Includes a negative sentinel at index 3 to verify sentinel skipping */
    const int32_t h_src_idx[10] = { 11, 2, 7, -1, 0, 9, 4, 5, 6, 8 };
    const int32_t h_dst_idx[10] = {  3, 8, 1,  6, 10, 0, 5, 2, 4, 7 };

    std::vector<uint8_t> h_src[5], h_dst_ref[5], h_dst_got[5];
    uint8_t *d_src[5] = {}, *d_dst[5] = {};
    uint64_t h_src_ptrs[5], h_dst_ptrs[5], h_feat[5];

    for (int b = 0; b < n_banks; ++b) {
        h_src[b].resize((size_t)src_rows * feat_bytes[b]);
        h_dst_ref[b].assign((size_t)dst_rows * feat_bytes[b], 0xA5u);
        h_dst_got[b].resize((size_t)dst_rows * feat_bytes[b]);
        fill_pattern(h_src[b].data(), h_src[b].size(), 1000u + (uint32_t)b);

        /* Reference CPU memcpy for rows 0..n_copy-1 */
        for (int i = 0; i < n_copy; ++i) {
            if (h_src_idx[i] < 0 || h_dst_idx[i] < 0) continue;
            memcpy(h_dst_ref[b].data() + (size_t)h_dst_idx[i] * feat_bytes[b],
                   h_src[b].data()     + (size_t)h_src_idx[i] * feat_bytes[b],
                   feat_bytes[b]);
        }

        CHECK_CUDA(cudaMalloc(&d_src[b], h_src[b].size()));
        CHECK_CUDA(cudaMalloc(&d_dst[b], h_dst_ref[b].size()));
        CHECK_CUDA(cudaMemcpy(d_src[b], h_src[b].data(), h_src[b].size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_dst[b], 0xA5, h_dst_ref[b].size()));

        h_src_ptrs[b] = (uint64_t)(uintptr_t)d_src[b];
        h_dst_ptrs[b] = (uint64_t)(uintptr_t)d_dst[b];
        h_feat[b]     = (uint64_t)feat_bytes[b];
    }

    uint64_t *d_src_ptrs = nullptr, *d_dst_ptrs = nullptr, *d_feat = nullptr;
    int32_t  *d_si = nullptr, *d_di = nullptr, *d_valid = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src_ptrs, sizeof(h_src_ptrs)));
    CHECK_CUDA(cudaMalloc(&d_dst_ptrs, sizeof(h_dst_ptrs)));
    CHECK_CUDA(cudaMalloc(&d_feat,     sizeof(h_feat)));
    CHECK_CUDA(cudaMalloc(&d_si,       sizeof(h_src_idx)));
    CHECK_CUDA(cudaMalloc(&d_di,       sizeof(h_dst_idx)));
    CHECK_CUDA(cudaMalloc(&d_valid,    sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_src_ptrs, h_src_ptrs, sizeof(h_src_ptrs), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dst_ptrs, h_dst_ptrs, sizeof(h_dst_ptrs), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_feat,     h_feat,     sizeof(h_feat),     cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_si,       h_src_idx,  sizeof(h_src_idx),  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_di,       h_dst_idx,  sizeof(h_dst_idx),  cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_valid,    &n_copy,    sizeof(int32_t),    cudaMemcpyHostToDevice));

    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    /* 1a. Pointer-array kernel with device-side dynamic valid_count */
    const int32_t bpb = 16;
    awzeal_fast_index_copy_multi_kernel<<<n_banks * bpb, AWZEAL_PREFILL_COPY_THREADS, 0, st>>>(
        d_dst_ptrs, d_src_ptrs, d_feat, d_di, d_si, d_valid, max_copy, n_banks, bpb
    );
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaStreamSynchronize(st));

    size_t total_checked_bytes = 0;
    for (int b = 0; b < n_banks; ++b) {
        CHECK_CUDA(cudaMemcpy(h_dst_got[b].data(), d_dst[b], h_dst_got[b].size(), cudaMemcpyDeviceToHost));
        CHECK_TRUE(memcmp(h_dst_got[b].data(), h_dst_ref[b].data(), h_dst_got[b].size()) == 0,
                   "pointer-array awzeal_fast_index_copy_multi_kernel mismatch vs reference memcpy");
        total_checked_bytes += h_dst_got[b].size();
    }

    /* 1b. Value-descriptor kernel + pinned UVA host->device non-temporal gather */
    uint8_t *h_pin_src = nullptr;
    const size_t pin_feat = 16384u;
    const size_t pin_sz   = (size_t)src_rows * pin_feat;
    CHECK_CUDA(cudaHostAlloc(&h_pin_src, pin_sz, cudaHostAllocDefault));
    fill_pattern(h_pin_src, pin_sz, 7777u);
    CHECK_CUDA(cudaMemset(d_dst[1], 0x5A, (size_t)dst_rows * pin_feat));

    AwzealMultiBankDesc desc;
    memset(&desc, 0, sizeof(desc));
    desc.num_banks    = 1;
    desc.dst_ptrs[0]  = (uint64_t)(uintptr_t)d_dst[1];
    desc.src_ptrs[0]  = (uint64_t)(uintptr_t)h_pin_src;
    desc.feat_bytes[0]= pin_feat;
    awzeal_fast_index_copy_multi_desc_kernel<<<bpb, AWZEAL_PREFILL_COPY_THREADS, 0, st>>>(
        desc, d_di, d_si, d_valid, max_copy, bpb
    );
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaStreamSynchronize(st));

    std::vector<uint8_t> pin_ref((size_t)dst_rows * pin_feat, 0x5Au);
    std::vector<uint8_t> pin_got((size_t)dst_rows * pin_feat, 0u);
    for (int i = 0; i < n_copy; ++i) {
        if (h_src_idx[i] < 0 || h_dst_idx[i] < 0) continue;
        memcpy(pin_ref.data() + (size_t)h_dst_idx[i] * pin_feat,
               h_pin_src      + (size_t)h_src_idx[i] * pin_feat,
               pin_feat);
    }
    CHECK_CUDA(cudaMemcpy(pin_got.data(), d_dst[1], pin_got.size(), cudaMemcpyDeviceToHost));
    CHECK_TRUE(memcmp(pin_got.data(), pin_ref.data(), pin_got.size()) == 0,
               "UVA pinned host->device awzeal_fast_index_copy_multi_desc_kernel mismatch");
    total_checked_bytes += pin_got.size();

    CHECK_CUDA(cudaFreeHost(h_pin_src));
    CHECK_CUDA(cudaStreamDestroy(st));
    cudaFree(d_src_ptrs); cudaFree(d_dst_ptrs); cudaFree(d_feat);
    cudaFree(d_si); cudaFree(d_di); cudaFree(d_valid);
    for (int b = 0; b < n_banks; ++b) { cudaFree(d_src[b]); cudaFree(d_dst[b]); }

    printf("  PASS: 5-bank D2D + UVA H2D non-temporal copy 100%% bit-exact (%zu bytes verified, sentinel & valid_count OK)\n",
           total_checked_bytes);
    return 0;
}

/* ========================================================================== */
/* Test 2: >= 256 KiB Async Batch-Memcpy Floor vs Kernel Routing              */
/* ========================================================================== */

static int test_batch_memcpy_256kb_floor() {
    printf("[Test 2] >= 256 KiB batch-memcpy floor routing & live mixed-bank H2D dispatch...\n");

    /* 2a. Pure policy checks at exact boundary 262,143 B vs 262,144 B */
    CHECK_TRUE(awzeal_select_copy_route(512 * 1024, 512 * 1024, /*is_d2d=*/1, 1) == AWZEAL_COPY_ROUTE_KERNEL_NT,
               "D2D must route to KERNEL_NT");
    CHECK_TRUE(awzeal_select_copy_route(AWZEAL_BATCH_MEMCPY_MIN_BYTES, AWZEAL_BATCH_MEMCPY_MIN_BYTES, 0, 1) == AWZEAL_COPY_ROUTE_BATCH_MEMCPY_ASYNC,
               "256 KiB H2D must route to BATCH_MEMCPY_ASYNC");
    CHECK_TRUE(awzeal_select_copy_route(AWZEAL_BATCH_MEMCPY_MIN_BYTES - 1, AWZEAL_BATCH_MEMCPY_MIN_BYTES, 0, 1) == AWZEAL_COPY_ROUTE_WHOLE_LAYER_PROMOTED,
               "256 KiB - 1 with whole >= 256 KiB must route to WHOLE_LAYER_PROMOTED");
    CHECK_TRUE(awzeal_select_copy_route(64 * 1024, 128 * 1024, 0, 1) == AWZEAL_COPY_ROUTE_KERNEL_NT,
               "sub-256 KiB UVA pinned H2D must route to KERNEL_NT");
    CHECK_TRUE(awzeal_select_copy_route(64 * 1024, 128 * 1024, 0, 0) == AWZEAL_COPY_ROUTE_ASYNC_FALLBACK,
               "sub-256 KiB pageable H2D must route to ASYNC_FALLBACK");

    /* 2b. Live mixed 3-bank H2D dispatch on pinned host memory:
     *   Bank 0: 256 KiB / row (>= floor -> cudaMemcpyBatchAsync)
     *   Bank 1: 384 KiB / row (>= floor -> cudaMemcpyBatchAsync)
     *   Bank 2:  64 KiB / row (<  floor on non-contiguous rows -> non-temporal kernel!) */
    const int n_banks = 3;
    const size_t feat[3] = { 262144u, 393216u, 65536u };
    const int rows = 8;
    const int n_copy = 4;
    /* Two runs: [1, 2] (len=2) and [5, 6] (len=2) -> Bank 2 runs are 128 KiB (< 256 KiB!) */
    const int32_t src_idx[4] = { 1, 2, 5, 6 };
    const int32_t dst_idx[4] = { 0, 1, 4, 5 };

    uint8_t *h_src[3] = {}, *d_dst[3] = {};
    for (int b = 0; b < n_banks; ++b) {
        const size_t sz = (size_t)rows * feat[b];
        CHECK_CUDA(cudaHostAlloc(&h_src[b], sz, cudaHostAllocDefault));
        fill_pattern(h_src[b], sz, 2000u + (uint32_t)b);
        CHECK_CUDA(cudaMalloc(&d_dst[b], sz));
        CHECK_CUDA(cudaMemset(d_dst[b], 0x3C, sz));
    }

    int32_t *d_si_scr = nullptr, *d_di_scr = nullptr;
    CHECK_CUDA(cudaMalloc(&d_si_scr, (size_t)rows * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_di_scr, (size_t)rows * sizeof(int32_t)));

    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    void       *dst_ptrs[3] = { d_dst[0], d_dst[1], d_dst[2] };
    const void *src_ptrs[3] = { h_src[0], h_src[1], h_src[2] };
    AwzealCopyDispatchStats stats;
    memset(&stats, 0, sizeof(stats));

    CHECK_CUDA(awzeal_dispatch_index_copy_multi(
        n_banks, dst_ptrs, src_ptrs, feat,
        dst_idx, src_idx, n_copy,
        /*is_d2d=*/0, /*src_device_accessible=*/1,
        d_di_scr, d_si_scr, st, &stats
    ));
    CHECK_CUDA(cudaStreamSynchronize(st));

    /* Verify exact routing separation: Bank 0+1 -> 4 coalesced runs in batch_memcpy, Bank 2 -> 1 kernel bank */
    const uint64_t expected_batch_bytes  = (uint64_t)n_copy * (feat[0] + feat[1]);
    const uint64_t expected_kernel_bytes = (uint64_t)n_copy * feat[2];
    CHECK_TRUE(stats.batch_memcpy_entries == 4, "Expected 4 coalesced >=256 KiB batch entries (2 banks x 2 runs)");
    CHECK_TRUE(stats.batch_memcpy_bytes == expected_batch_bytes, "batch_memcpy_bytes mismatch");
    CHECK_TRUE(stats.kernel_nt_banks == 1, "Expected 1 sub-256 KiB bank routed to non-temporal kernel");
    CHECK_TRUE(stats.kernel_nt_bytes == expected_kernel_bytes, "kernel_nt_bytes mismatch");
    CHECK_TRUE(stats.async_fallback_entries == 0, "Expected 0 fallback entries on pinned UVA host");

    /* Verify bit-exact destination contents */
    for (int b = 0; b < n_banks; ++b) {
        const size_t sz = (size_t)rows * feat[b];
        std::vector<uint8_t> ref(sz, 0x3Cu), got(sz, 0u);
        for (int i = 0; i < n_copy; ++i) {
            memcpy(ref.data() + (size_t)dst_idx[i] * feat[b],
                   h_src[b]   + (size_t)src_idx[i] * feat[b],
                   feat[b]);
        }
        CHECK_CUDA(cudaMemcpy(got.data(), d_dst[b], sz, cudaMemcpyDeviceToHost));
        CHECK_TRUE(memcmp(got.data(), ref.data(), sz) == 0, "Mixed batch/kernel H2D payload mismatch");
    }

    /* 2c. Contiguous run coalescing crosses 256 KiB threshold: 4 contiguous 64 KiB rows = 256 KiB -> batch_memcpy! */
    const int32_t contig_src[4] = { 2, 3, 4, 5 };
    const int32_t contig_dst[4] = { 0, 1, 2, 3 };
    AwzealCopyDispatchStats stats_c;
    memset(&stats_c, 0, sizeof(stats_c));
    void *dst_b2[1] = { d_dst[2] };
    const void *src_b2[1] = { h_src[2] };
    const size_t feat_b2[1] = { feat[2] };
    CHECK_CUDA(awzeal_dispatch_index_copy_multi(
        1, dst_b2, src_b2, feat_b2,
        contig_dst, contig_src, 4,
        0, 1, d_di_scr, d_si_scr, st, &stats_c
    ));
    CHECK_CUDA(cudaStreamSynchronize(st));
    CHECK_TRUE(stats_c.batch_memcpy_entries == 1 && stats_c.batch_memcpy_bytes == 262144u && stats_c.kernel_nt_banks == 0,
               "Coalesced 4 x 64 KiB = 256 KiB run must promote to batch_memcpy");

    CHECK_CUDA(cudaStreamDestroy(st));
    cudaFree(d_si_scr); cudaFree(d_di_scr);
    for (int b = 0; b < n_banks; ++b) { cudaFreeHost(h_src[b]); cudaFree(d_dst[b]); }

    printf("  PASS: >=256 KiB routing enforced (batch=%llu entries/%llu B, kernel_nt=%llu banks/%llu B, coalesced promotion OK)\n",
           (unsigned long long)stats.batch_memcpy_entries, (unsigned long long)stats.batch_memcpy_bytes,
           (unsigned long long)stats.kernel_nt_banks, (unsigned long long)stats.kernel_nt_bytes);
    return 0;
}

/* ========================================================================== */
/* Test 3: AwzealHitD2DSplit + Live Device Compaction + Hybrid Staging        */
/* ========================================================================== */

static int test_hit_d2d_split_and_staging() {
    printf("[Test 3] AwzealHitD2DSplit (384E layer + device compaction + top-8 + live hybrid stage)...\n");

    /* 3a. 384-expert full-layer partition + live GPU compaction kernel parity */
    const int32_t E384 = 384;
    const int32_t stable_floor = 64;
    std::vector<int32_t> h_slots(E384, -1);
    int32_t expect_hits = 0;
    for (int32_t e = 0; e < E384; ++e) {
        if (e % 3 == 0) {
            h_slots[e] = stable_floor + (e / 3); /* resident hit */
            ++expect_hits;
        } else if (e % 7 == 0) {
            h_slots[e] = e % stable_floor;       /* volatile staging slot (< floor -> MUST be miss!) */
        } else {
            h_slots[e] = -1;                     /* cold host miss */
        }
    }

    AwzealHitD2DSplit split;
    CHECK_TRUE(awzeal_hit_d2d_init(&split, E384, /*alloc_device_compact=*/1) == 0, "hit_d2d_init failed");
    CHECK_TRUE(awzeal_hit_d2d_partition_layer(&split, h_slots.data(), E384, stable_floor) == 0, "partition_layer failed");
    CHECK_TRUE(split.n_hits == expect_hits && split.n_misses == (E384 - expect_hits), "hit/miss counts wrong");
    CHECK_TRUE(split.n_miss_runs > 0 && split.n_miss_runs < split.n_misses, "expected contiguous miss run coalescing");
    const int32_t saved_miss_runs = split.n_miss_runs;

    /* Verify hit & miss sets are disjoint and cover 0..383 completely */
    std::vector<int> seen(E384, 0);
    for (int32_t i = 0; i < split.n_hits; ++i) {
        int32_t e = split.h_hit_dst[i];
        CHECK_TRUE(e >= 0 && e < E384 && seen[e] == 0 && split.h_hit_src[i] == h_slots[e], "bad hit entry");
        seen[e] = 1;
    }
    int32_t run_covered = 0;
    for (int32_t r = 0; r < split.n_miss_runs; ++r) {
        for (int32_t k = 0; k < split.h_miss_runs[r].count; ++k) {
            int32_t e = split.h_miss_runs[r].dst_start + k;
            CHECK_TRUE(e >= 0 && e < E384 && seen[e] == 0, "miss run overlaps hit or duplicate");
            seen[e] = 2;
            ++run_covered;
        }
    }
    CHECK_TRUE(run_covered == split.n_misses, "miss runs do not cover all misses");

    /* Run live device-side awzeal_prefill_hit_compact_kernel on RTX 5070 */
    int32_t *d_slots = nullptr;
    CHECK_CUDA(cudaMalloc(&d_slots, (size_t)E384 * sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), (size_t)E384 * sizeof(int32_t), cudaMemcpyHostToDevice));
    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    CHECK_CUDA(awzeal_hit_d2d_compact_device(&split, d_slots, E384, stable_floor, st));
    CHECK_CUDA(cudaStreamSynchronize(st));

    int32_t dev_hit_count = -1;
    std::vector<int32_t> dev_hit_dst(E384, -1), dev_hit_src(E384, -1);
    CHECK_CUDA(cudaMemcpy(&dev_hit_count, split.d_hit_count, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(dev_hit_dst.data(), split.d_hit_dst, (size_t)dev_hit_count * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(dev_hit_src.data(), split.d_hit_src, (size_t)dev_hit_count * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_TRUE(dev_hit_count == split.n_hits, "device compaction hit_count mismatch");
    CHECK_TRUE(memcmp(dev_hit_dst.data(), split.h_hit_dst, (size_t)dev_hit_count * sizeof(int32_t)) == 0, "device compaction dst mismatch");
    CHECK_TRUE(memcmp(dev_hit_src.data(), split.h_hit_src, (size_t)dev_hit_count * sizeof(int32_t)) == 0, "device compaction src mismatch");
    cudaFree(d_slots);

    /* 3b. Active top-8 split check */
    const int32_t topk[8] = { 0, 1, 3, 4, 5, 9, 12, 14 };
    CHECK_TRUE(awzeal_hit_d2d_partition_active(&split, topk, 8, h_slots.data(), E384, stable_floor) == 0,
               "partition_active failed");
    /* Hits in topk: 0, 3, 9, 12 (4 hits); Misses: 1, 4, 5, 14 (4 misses) */
    CHECK_TRUE(split.n_hits == 4 && split.n_misses == 4, "active top-8 hit/miss count wrong");
    CHECK_TRUE(split.h_is_hit[0] == 1 && split.h_is_hit[1] == 0 && split.h_is_hit[2] == 1 && split.h_is_hit[7] == 0,
               "active top-8 is_hit mask wrong");
    awzeal_hit_d2d_destroy(&split);

    /* 3c. End-to-end live Hit-D2D + H2D staging through AwzealPrefillDoubleBuffer
     *   E = 16 experts, 3 banks:
     *     Bank 0: 256 KiB / expert (>= floor -> Hits D2D, Misses coalesced batch H2D!)
     *     Bank 1:  32 KiB / expert (whole = 512 KiB >= floor -> promoted whole-layer H2D, skipped in D2D!)
     *     Bank 2:   8 KiB / expert (whole = 128 KiB <  floor -> Hits D2D, Misses non-temporal kernel H2D!)
     *   Total GPU VRAM: ~18 MiB. */
    const int32_t E16 = 16;
    const size_t bfeat[3]  = { 262144u, 32768u, 8192u };
    const size_t bstage[3] = { (size_t)E16 * bfeat[0], (size_t)E16 * bfeat[1], (size_t)E16 * bfeat[2] };
    const int32_t cache_slots = 12;
    const int32_t c_floor = 4;

    /* 8 resident hits (even experts -> cache slots 4..11), 8 misses (odd experts -> -1) */
    int32_t slot_map[16];
    for (int e = 0; e < E16; ++e) {
        slot_map[e] = (e % 2 == 0) ? (c_floor + (e / 2)) : -1;
    }

    uint8_t *h_slab[3] = {}, *d_cache[3] = {};
    std::vector<uint8_t> h_cache_img[3];
    for (int b = 0; b < 3; ++b) {
        CHECK_CUDA(cudaHostAlloc(&h_slab[b], bstage[b], cudaHostAllocDefault));
        fill_pattern(h_slab[b], bstage[b], 3100u + (uint32_t)b);
        h_cache_img[b].resize((size_t)cache_slots * bfeat[b]);
        /* Give cache distinct seed 4100+b so we PROVE hits came from GPU cache (D2D), NOT host slab! */
        fill_pattern(h_cache_img[b].data(), h_cache_img[b].size(), 4100u + (uint32_t)b);
        CHECK_CUDA(cudaMalloc(&d_cache[b], h_cache_img[b].size()));
        CHECK_CUDA(cudaMemcpy(d_cache[b], h_cache_img[b].data(), h_cache_img[b].size(), cudaMemcpyHostToDevice));
    }

    AwzealPrefillDoubleBuffer db;
    AwzealHitD2DSplit split16;
    CHECK_TRUE(awzeal_prefill_db_init_alloc(&db, 3, E16, bfeat, bstage) == 0, "db_init_alloc failed");
    CHECK_TRUE(awzeal_hit_d2d_init(&split16, E16, 0) == 0, "hit_d2d_init(16) failed");

    CHECK_CUDA(awzeal_prefill_db_begin(&db, st));
    const void *host_ptrs[3]  = { h_slab[0],  h_slab[1],  h_slab[2] };
    const void *cache_ptrs[3] = { d_cache[0], d_cache[1], d_cache[2] };
    CHECK_CUDA(awzeal_prefill_db_prefetch_layer(
        &db, /*layer_id=*/0, /*step=*/0, host_ptrs, bfeat, bstage, /*src_uva=*/1,
        &split16, cache_ptrs, slot_map, c_floor
    ));
    void *staged[AWZEAL_PREFILL_MAX_BANKS] = {};
    CHECK_CUDA(awzeal_prefill_db_wait_layer(&db, 0, 0, staged));
    CHECK_CUDA(awzeal_prefill_db_release_layer(&db, 0, 0));
    CHECK_CUDA(cudaStreamSynchronize(st));

    CHECK_TRUE(db.hit_experts_d2d == 8 && db.miss_experts_h2d == 8, "Expected 8 hits + 8 misses");
    CHECK_TRUE(db.copy_stats.whole_layer_promoted_banks == 1, "Bank 1 (32 KiB x 16 = 512 KiB) must be whole-layer promoted");
    /* Bank 0 misses = 8 * 256 KiB = 2 MiB; Bank 1 promoted = 512 KiB => batch_memcpy_bytes = 2.5 MiB (NO Bank 0 hits over PCIe!) */
    CHECK_TRUE(db.copy_stats.batch_memcpy_bytes == (8u * bfeat[0] + bstage[1]),
               "Bank 0 resident hits must NOT cross PCIe H2D");

    /* Verify exact bytes for every row of every bank */
    for (int b = 0; b < 3; ++b) {
        std::vector<uint8_t> got(bstage[b]);
        CHECK_CUDA(cudaMemcpy(got.data(), staged[b], bstage[b], cudaMemcpyDeviceToHost));
        for (int e = 0; e < E16; ++e) {
            const uint8_t *expected = nullptr;
            if (b == 1) {
                /* Promoted whole-layer bank comes from host slab */
                expected = h_slab[b] + (size_t)e * bfeat[b];
            } else if (slot_map[e] >= c_floor) {
                /* Resident hit MUST come from GPU cache (seed 4100+b) */
                expected = h_cache_img[b].data() + (size_t)slot_map[e] * bfeat[b];
            } else {
                /* Cold miss MUST come from host slab (seed 3100+b) */
                expected = h_slab[b] + (size_t)e * bfeat[b];
            }
            CHECK_TRUE(memcmp(got.data() + (size_t)e * bfeat[b], expected, bfeat[b]) == 0,
                       "Hybrid Hit-D2D/H2D staged row payload mismatch");
        }
    }

    awzeal_hit_d2d_destroy(&split16);
    awzeal_prefill_db_destroy(&db);
    CHECK_CUDA(cudaStreamDestroy(st));
    for (int b = 0; b < 3; ++b) { cudaFreeHost(h_slab[b]); cudaFree(d_cache[b]); }

    printf("  PASS: 384E host+device compaction exact (hits=%d, misses=%d, runs=%d) + live Hit-D2D zero-H2D verified!\n",
           expect_hits, E384 - expect_hits, saved_miss_runs);
    return 0;
}

/* ========================================================================== */
/* Test 4: AwzealPrefillDoubleBuffer Measurable H2D(N+1) || Compute(N)        */
/* ========================================================================== */

/*
 * Realistic per-layer GEMM-like compute workload that reads every uint4 from
 * both staged banks (gate/up + down) and executes deterministic FMA iterations
 * tuned to match PCIe H2D duration, outputting deterministic per-block digests
 * (zero atomicAdd -> 0.00e+00 bit-exact parity between serial & overlapped!).
 */
__global__ void k_test_layer_compute(
    const uint4 * __restrict__ bank0,
    const uint4 * __restrict__ bank1,
    uint64_t                   n_u4,
    int                        fma_iters,
    float       * __restrict__ out_blocks
) {
    float acc = 0.0f;
    const uint64_t tid    = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x  * blockDim.x;
    for (uint64_t i = tid; i < n_u4; i += stride) {
        const uint4 a = bank0[i];
        const uint4 b = bank1[i];
        float x = (float)((a.x ^ a.y ^ a.z ^ a.w) & 0xFFFFu) * 1.5258789e-5f;
        float y = (float)((b.x ^ b.y ^ b.z ^ b.w) & 0xFFFFu) * 1.5258789e-5f;
        float z = x + 0.125f;
        #pragma unroll 4
        for (int k = 0; k < fma_iters; ++k) {
            z = fmaf(z, 0.99998474f, y * 1e-3f);
            y = fmaf(y, 0.99996948f, x * 1e-3f);
        }
        acc += z + y;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    __shared__ float s_w[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) s_w[wid] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int w = 0; w < 8; ++w) sum += s_w[w];
        out_blocks[blockIdx.x] = sum;
    }
}

static int test_double_buffer_overlap() {
    printf("[Test 4] AwzealPrefillDoubleBuffer measurable H2D(N+1) || Compute(N) overlap proof...\n");

    const int N_LAYERS = 12;
    const int32_t E = 8;
    const size_t feat_b[2]  = { 524288u, 524288u };                  /* 512 KiB / expert (>= 256 KiB floor!) */
    const size_t stage_b[2] = { (size_t)E * feat_b[0], (size_t)E * feat_b[1] }; /* 4 MiB x 2 = 8 MiB / layer */
    const uint64_t n_u4     = stage_b[0] / sizeof(uint4);
    const int grid_blks     = 64;

    /* Total pinned host slab = 12 * 8 MiB = 96 MiB; GPU VRAM = 2 * 8 MiB (double buffer) + 8 MiB (serial) = 24 MiB (<= 64 MiB)! */
    std::vector<uint8_t *> h_b0(N_LAYERS, nullptr), h_b1(N_LAYERS, nullptr);
    for (int l = 0; l < N_LAYERS; ++l) {
        CHECK_CUDA(cudaHostAlloc(&h_b0[l], stage_b[0], cudaHostAllocDefault));
        CHECK_CUDA(cudaHostAlloc(&h_b1[l], stage_b[1], cudaHostAllocDefault));
        fill_pattern(h_b0[l], stage_b[0], 5000u + (uint32_t)l * 2u);
        fill_pattern(h_b1[l], stage_b[1], 5001u + (uint32_t)l * 2u);
    }

    size_t vram_free_before = 0, vram_total = 0;
    CHECK_CUDA(cudaMemGetInfo(&vram_free_before, &vram_total));

    AwzealPrefillDoubleBuffer db;
    CHECK_TRUE(awzeal_prefill_db_init_alloc(&db, 2, E, feat_b, stage_b) == 0, "db_init_alloc failed");

    uint8_t *d_ser0 = nullptr, *d_ser1 = nullptr;
    float   *d_out_ser = nullptr, *d_out_ovl = nullptr;
    const size_t out_count = (size_t)N_LAYERS * (size_t)grid_blks;
    CHECK_CUDA(cudaMalloc(&d_ser0, stage_b[0]));
    CHECK_CUDA(cudaMalloc(&d_ser1, stage_b[1]));
    CHECK_CUDA(cudaMalloc(&d_out_ser, out_count * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_ovl, out_count * sizeof(float)));

    size_t vram_free_peak = 0;
    CHECK_CUDA(cudaMemGetInfo(&vram_free_peak, &vram_total));
    const double peak_delta_mib = (vram_free_before > vram_free_peak)
        ? (double)(vram_free_before - vram_free_peak) / (1024.0 * 1024.0) : 0.0;

    cudaStream_t compute_st = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&compute_st, cudaStreamNonBlocking));
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    /* Warmup GPU clocks (P8 -> P0 boost) before calibrating H2D vs Compute */
    for (int w = 0; w < 2; ++w) {
        void *bdst[2]       = { d_ser0, d_ser1 };
        const void *bsrc[2] = { h_b0[0], h_b1[0] };
        CHECK_CUDA(awzeal_batch_memcpy_async(bdst, bsrc, stage_b, 2, compute_st));
        k_test_layer_compute<<<grid_blks, 256, 0, compute_st>>>(
            reinterpret_cast<const uint4 *>(d_ser0),
            reinterpret_cast<const uint4 *>(d_ser1),
            n_u4, 64, d_out_ser
        );
    }
    CHECK_CUDA(cudaStreamSynchronize(compute_st));

    /* Measure steady-state H2D-only time (3-trial average) */
    double h2d_sum = 0.0;
    for (int t = 0; t < 3; ++t) {
        CHECK_CUDA(cudaEventRecord(ev0, compute_st));
        for (int l = 0; l < N_LAYERS; ++l) {
            void *bdst[2]       = { d_ser0, d_ser1 };
            const void *bsrc[2] = { h_b0[l], h_b1[l] };
            CHECK_CUDA(awzeal_batch_memcpy_async(bdst, bsrc, stage_b, 2, compute_st));
        }
        CHECK_CUDA(cudaEventRecord(ev1, compute_st));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        h2d_sum += ms;
    }
    const float h2d_only_ms = (float)(h2d_sum / 3.0);

    /* Auto-calibrate fma_iters so Compute(12 layers) closely matches H2D(12 layers) */
    int fma_iters = 64;
    float comp_only_ms = 0.0f;
    for (int probe = 0; probe < 6; ++probe) {
        CHECK_CUDA(cudaEventRecord(ev0, compute_st));
        for (int l = 0; l < N_LAYERS; ++l) {
            k_test_layer_compute<<<grid_blks, 256, 0, compute_st>>>(
                reinterpret_cast<const uint4 *>(d_ser0),
                reinterpret_cast<const uint4 *>(d_ser1),
                n_u4, fma_iters, d_out_ser + (size_t)l * grid_blks
            );
        }
        CHECK_CUDA(cudaEventRecord(ev1, compute_st));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        CHECK_CUDA(cudaEventElapsedTime(&comp_only_ms, ev0, ev1));
        if (comp_only_ms > 0.01f) {
            float ratio = h2d_only_ms / comp_only_ms;
            if (ratio > 0.85f && ratio < 1.18f) break;
            int next_iters = (int)((float)fma_iters * ratio);
            if (next_iters < 8) next_iters = 8;
            if (next_iters > 8192) next_iters = 8192;
            fma_iters = next_iters;
        }
    }

    auto run_serial = [&](float *out_ms) {
        CHECK_CUDA(cudaEventRecord(ev0, compute_st));
        for (int l = 0; l < N_LAYERS; ++l) {
            void *bdst[2]       = { d_ser0, d_ser1 };
            const void *bsrc[2] = { h_b0[l], h_b1[l] };
            CHECK_CUDA(awzeal_batch_memcpy_async(bdst, bsrc, stage_b, 2, compute_st));
            k_test_layer_compute<<<grid_blks, 256, 0, compute_st>>>(
                reinterpret_cast<const uint4 *>(d_ser0),
                reinterpret_cast<const uint4 *>(d_ser1),
                n_u4, fma_iters, d_out_ser + (size_t)l * grid_blks
            );
        }
        CHECK_CUDA(cudaEventRecord(ev1, compute_st));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        CHECK_CUDA(cudaEventElapsedTime(out_ms, ev0, ev1));
    };

    auto run_overlapped = [&](float *out_ms) {
        CHECK_CUDA(cudaEventRecord(ev0, compute_st));

        /* Zero cudaStreamSynchronize calls inside the entire 12-layer loop! */
        CHECK_CUDA(awzeal_prefill_db_begin(&db, compute_st));
        const void *p0[2] = { h_b0[0], h_b1[0] };
        CHECK_CUDA(awzeal_prefill_db_prefetch_layer(&db, 0, 0, p0, feat_b, stage_b, 1, nullptr, nullptr, nullptr, 0));

        for (int l = 0; l < N_LAYERS; ++l) {
            void *staged[AWZEAL_PREFILL_MAX_BANKS] = {};
            CHECK_CUDA(awzeal_prefill_db_wait_layer(&db, l, l, staged));
            if (l + 1 < N_LAYERS) {
                const void *pn[2] = { h_b0[l + 1], h_b1[l + 1] };
                CHECK_CUDA(awzeal_prefill_db_prefetch_layer(&db, l + 1, l + 1, pn, feat_b, stage_b, 1, nullptr, nullptr, nullptr, 0));
            }
            k_test_layer_compute<<<grid_blks, 256, 0, compute_st>>>(
                reinterpret_cast<const uint4 *>(staged[0]),
                reinterpret_cast<const uint4 *>(staged[1]),
                n_u4, fma_iters, d_out_ovl + (size_t)l * grid_blks
            );
            CHECK_CUDA(awzeal_prefill_db_release_layer(&db, l, l));
        }

        CHECK_CUDA(cudaEventRecord(ev1, compute_st));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        CHECK_CUDA(cudaEventElapsedTime(out_ms, ev0, ev1));
    };

    float dummy_ms = 0.0f;
    run_serial(&dummy_ms);
    run_overlapped(&dummy_ms);

    const int TRIALS = 5;
    double sum_ser = 0.0, sum_ovl = 0.0;
    for (int t = 0; t < TRIALS; ++t) {
        float ms_s = 0.0f, ms_o = 0.0f;
        run_serial(&ms_s);
        run_overlapped(&ms_o);
        sum_ser += ms_s;
        sum_ovl += ms_o;
    }
    const double avg_ser = sum_ser / TRIALS;
    const double avg_ovl = sum_ovl / TRIALS;
    const double speedup = avg_ser / avg_ovl;
    const double min_phase = (h2d_only_ms < comp_only_ms) ? h2d_only_ms : comp_only_ms;
    const double hidden_ms = avg_ser - avg_ovl;
    const double overlap_pct = (min_phase > 0.0) ? (100.0 * hidden_ms / min_phase) : 0.0;

    /* Verify 100% bit-exact parity across all 12 layers x 64 blocks! */
    std::vector<float> h_out_ser(out_count), h_out_ovl(out_count);
    CHECK_CUDA(cudaMemcpy(h_out_ser.data(), d_out_ser, out_count * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_out_ovl.data(), d_out_ovl, out_count * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_TRUE(memcmp(h_out_ser.data(), h_out_ovl.data(), out_count * sizeof(float)) == 0,
               "Overlapped layer output was not bit-exact vs serial baseline (possible buffer race!)");

    printf("  Calibrated fma_iters=%d | H2D-only=%.3f ms | Compute-only=%.3f ms | Peak test VRAM delta=%.2f MiB\n",
           fma_iters, h2d_only_ms, comp_only_ms, peak_delta_mib);
    printf("  Serial=%.3f ms | Overlapped=%.3f ms | Speedup=%.2fx | Hidden=%.3f ms (%.1f%% of min(H2D,Compute)) | parity=BIT-EXACT\n",
           avg_ser, avg_ovl, speedup, hidden_ms, overlap_pct);

    CHECK_TRUE(avg_ovl < avg_ser && speedup > 1.15,
               "Expected measurable H2D(N+1) || Compute(N) overlap speedup > 1.15x");
    CHECK_TRUE(peak_delta_mib <= 64.0, "Peak VRAM delta exceeded 64 MiB safety budget");

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
    CHECK_CUDA(cudaStreamDestroy(compute_st));
    cudaFree(d_ser0); cudaFree(d_ser1); cudaFree(d_out_ser); cudaFree(d_out_ovl);
    awzeal_prefill_db_destroy(&db);
    for (int l = 0; l < N_LAYERS; ++l) { cudaFreeHost(h_b0[l]); cudaFreeHost(h_b1[l]); }

    printf("  PASS: Two-buffer ring overlap & 12-layer bit-exact parity verified with zero sync stalls!\n");
    return 0;
}

static int test_host_policy_and_partition_cpu_only() {
    printf("[CPU Host Logic Self-Check] Testing >=256 KiB policy + 384E/top-8 AwzealHitD2DSplit...\n");
    CHECK_TRUE(awzeal_select_copy_route(512 * 1024, 512 * 1024, 1, 1) == AWZEAL_COPY_ROUTE_KERNEL_NT, "D2D policy");
    CHECK_TRUE(awzeal_select_copy_route(AWZEAL_BATCH_MEMCPY_MIN_BYTES, AWZEAL_BATCH_MEMCPY_MIN_BYTES, 0, 1) == AWZEAL_COPY_ROUTE_BATCH_MEMCPY_ASYNC, "256KiB policy");
    CHECK_TRUE(awzeal_select_copy_route(AWZEAL_BATCH_MEMCPY_MIN_BYTES - 1, AWZEAL_BATCH_MEMCPY_MIN_BYTES, 0, 1) == AWZEAL_COPY_ROUTE_WHOLE_LAYER_PROMOTED, "promoted policy");
    CHECK_TRUE(awzeal_select_copy_route(65536u, 131072u, 0, 1) == AWZEAL_COPY_ROUTE_KERNEL_NT, "UVA small policy");
    CHECK_TRUE(awzeal_select_copy_route(65536u, 131072u, 0, 0) == AWZEAL_COPY_ROUTE_ASYNC_FALLBACK, "pageable small policy");

    const int32_t E384 = 384, floor_s = 64;
    std::vector<int32_t> slots(E384, -1);
    int32_t expect_hits = 0;
    for (int32_t e = 0; e < E384; ++e) {
        if (e % 3 == 0) { slots[e] = floor_s + (e / 3); ++expect_hits; }
        else if (e % 7 == 0) { slots[e] = e % floor_s; }
    }
    AwzealHitD2DSplit s;
    CHECK_TRUE(awzeal_hit_d2d_init(&s, E384, 0) == 0, "cpu hit_d2d_init");
    CHECK_TRUE(awzeal_hit_d2d_partition_layer(&s, slots.data(), E384, floor_s) == 0, "cpu partition_layer");
    CHECK_TRUE(s.n_hits == expect_hits && s.n_misses == (E384 - expect_hits), "cpu hit/miss counts");
    CHECK_TRUE(s.n_miss_runs > 0 && s.n_miss_runs < s.n_misses, "cpu miss run coalescing");
    int32_t topk[8] = { 0, 1, 3, 4, 5, 9, 12, 14 };
    CHECK_TRUE(awzeal_hit_d2d_partition_active(&s, topk, 8, slots.data(), E384, floor_s) == 0, "cpu partition_active");
    CHECK_TRUE(s.n_hits == 4 && s.n_misses == 4 && s.n_miss_runs == 3, "cpu topk active split");
    awzeal_hit_d2d_destroy(&s);
    printf("  PASS: CPU host policy & 384E/top-8 Hit-D2D partitioner 100%% exact!\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--cpu-only") == 0) {
        return test_host_policy_and_partition_cpu_only();
    }

    int dev = 0;
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    size_t free_b = 0, total_b = 0;
    CHECK_CUDA(cudaMemGetInfo(&free_b, &total_b));
    printf("=== awzeal-core Slice #2 Prefill Stream Verification ===\n");
    printf("GPU: %s (sm_%d%d, asyncEngineCount=%d) | VRAM free=%.1f / %.1f MiB | CUDART=%d\n",
           prop.name, prop.major, prop.minor, prop.asyncEngineCount,
           free_b / (1024.0 * 1024.0), total_b / (1024.0 * 1024.0), (int)CUDART_VERSION);

    int fails = 0;
    fails += test_fast_index_copy_multi_bit_exact();
    fails += test_batch_memcpy_256kb_floor();
    fails += test_hit_d2d_split_and_staging();
    fails += test_double_buffer_overlap();

    if (fails == 0) {
        printf("=== ALL 4/4 PREFILL STREAM TESTS PASSED ===\n");
    } else {
        printf("=== %d TEST(S) FAILED ===\n", fails);
    }
    return fails ? 1 : 0;
}
