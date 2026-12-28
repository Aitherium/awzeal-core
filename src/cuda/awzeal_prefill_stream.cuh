/*
 * awzeal_prefill_stream.cuh — Overlapped Double-Buffered Prefill Streaming,
 *                             Hit-D2D Resident Expert Split, and Non-Temporal
 *                             Multi-Bank Index Copy for awzeal-core.
 *
 * Copyright Aitherium, LLC.
 * Adapted algorithmic concepts from FlashML-org/FreeToken (Apache-2.0, arXiv:2608.16157):
 *   1. Non-temporal 128-bit multi-bank gather-copy (`ld.global.L1::no_allocate` /
 *      `st.global.wt`) fusing all expert weight banks into one launch without L1/L2
 *      cache pollution, paired with a host dispatcher enforcing the CUDA 13
 *      >= 256 KiB async batch-memcpy floor (`AWZEAL_BATCH_MEMCPY_MIN_BYTES`).
 *   2. Hit-D2D resident/miss expert partitioning (`AwzealHitD2DSplit`): keeps
 *      GPU-resident cache hits completely off PCIe (direct D2D gather or in-place
 *      slot resolution) while coalescing cold host-slab misses into contiguous
 *      DMA runs.
 *   3. Two-buffer overlapped prefill ring (`AwzealPrefillDoubleBuffer`): dedicated
 *      `copy_stream` + borrowed `compute_stream` coordinated purely via
 *      `cudaEventRecord` / `cudaStreamWaitEvent` (`ready_events[2]` +
 *      `release_events[2]` + `begin_event`) overlapping Layer N+1 H2D transfer
 *      behind Layer N GEMM compute with zero `cudaStreamSynchronize` stalls.
 *
 * Pure header-only CUDA/C++17 — zero PyTorch, zero Triton, zero external SDKs.
 */
#pragma once

#include "awzeal_hip_compat.h"
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define AWZEAL_PREFILL_MAX_BANKS       8
#define AWZEAL_PREFILL_RING_SLOTS      2
#define AWZEAL_PREFILL_IDX_RING        64
#define AWZEAL_PREFILL_MAX_BATCH_OPS   2048
#define AWZEAL_PREFILL_COPY_THREADS    256
#define AWZEAL_PREFILL_D2D_BLKS_BANK   32
#define AWZEAL_PREFILL_H2D_BLKS_BANK   8

/*
 * CUDA 13.0+ `cudaMemcpyBatchAsync` silently degrades to a SYNCHRONOUS host stall
 * when a batch mixes large transfers with sub-~256 KiB entries on registered host
 * memory. Keep every `cudaMemcpyBatchAsync` entry >= 256 KiB (262,144 bytes);
 * route sub-256 KiB banks either via whole-layer promotion (when E * feat >= 256 KiB)
 * or via `awzeal_fast_index_copy_multi_kernel` (UVA/pinned) / `cudaMemcpyAsync`.
 */
#define AWZEAL_BATCH_MEMCPY_MIN_BYTES  ((size_t)(256u * 1024u))

/* ========================================================================== */
/* 1. Non-Temporal 128-bit / 32-bit PTX Memory Primitives                     */
/* ========================================================================== */

static __device__ __forceinline__ uint4 awzeal_ld_nt_u4(const uint4 * __restrict__ src) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ld.global.L1::no_allocate.v4.b32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(src)
    );
#elif defined(__CUDA_ARCH__)
    asm volatile(
        "ld.global.cs.v4.b32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(src)
    );
#else
    v = *src;
#endif
    return v;
}

static __device__ __forceinline__ void awzeal_st_nt_u4(uint4 * __restrict__ dst, uint4 v) {
#if defined(__CUDA_ARCH__)
    asm volatile(
        "st.global.wt.v4.b32 [%0], {%1, %2, %3, %4};"
        :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
    );
#else
    *dst = v;
#endif
}

static __device__ __forceinline__ uint32_t awzeal_ld_nt_u32(const uint32_t * __restrict__ src) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(src));
#elif defined(__CUDA_ARCH__)
    asm volatile("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(src));
#else
    v = *src;
#endif
    return v;
}

static __device__ __forceinline__ void awzeal_st_nt_u32(uint32_t * __restrict__ dst, uint32_t v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.wt.b32 [%0], %1;" :: "l"(dst), "r"(v));
#else
    *dst = v;
#endif
}

/* Core single-bank worker shared by device-pointer and value-descriptor kernels */
static __device__ __forceinline__ void awzeal_copy_bank_nt_impl(
    uint8_t       * __restrict__ dst,
    const uint8_t * __restrict__ src,
    uint64_t                     feat,
    const int32_t * __restrict__ dst_indices,
    const int32_t * __restrict__ src_indices,
    int32_t                      n,
    int32_t                      blk,
    int32_t                      blocks_per_bank
) {
    if (n <= 0 || feat == 0 || !dst || !src) return;

    const uint64_t stride = (uint64_t)blocks_per_bank * (uint64_t)blockDim.x;
    const uint64_t tid0   = (uint64_t)blk * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;

    const int aligned16 = ((((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u) && ((feat & 15u) == 0u);
    if (aligned16) {
        const uint64_t units = feat >> 4;
        if (units >= stride) {
            /* Zero-division coalesced row-outer loop: uniform index load per warp */
            for (int32_t row = 0; row < n; ++row) {
                const int32_t pd = dst_indices ? dst_indices[row] : row;
                const int32_t ps = src_indices ? src_indices[row] : row;
                if (pd < 0 || ps < 0) continue;
                const uint4 * __restrict__ srow =
                    reinterpret_cast<const uint4 *>(src + (uint64_t)ps * feat);
                uint4 * __restrict__ drow =
                    reinterpret_cast<uint4 *>(dst + (uint64_t)pd * feat);
                for (uint64_t c = tid0; c < units; c += stride) {
                    const uint4 v = awzeal_ld_nt_u4(srow + c);
                    awzeal_st_nt_u4(drow + c, v);
                }
            }
        } else {
            /* Flat across rows so all blocks stay saturated when feat is small */
            const uint64_t total = (uint64_t)n * units;
            const uint32_t units32 = (uint32_t)units;
            for (uint64_t u = tid0; u < total; u += stride) {
                const uint32_t row = (uint32_t)(u / units32);
                const uint32_t col = (uint32_t)(u - (uint64_t)row * units32);
                const int32_t pd = dst_indices ? dst_indices[row] : (int32_t)row;
                const int32_t ps = src_indices ? src_indices[row] : (int32_t)row;
                if (pd < 0 || ps < 0) continue;
                const uint4 * __restrict__ srow =
                    reinterpret_cast<const uint4 *>(src + (uint64_t)ps * feat);
                uint4 * __restrict__ drow =
                    reinterpret_cast<uint4 *>(dst + (uint64_t)pd * feat);
                const uint4 v = awzeal_ld_nt_u4(srow + col);
                awzeal_st_nt_u4(drow + col, v);
            }
        }
        return;
    }

    const int aligned4 = ((((uintptr_t)dst | (uintptr_t)src) & 3u) == 0u) && ((feat & 3u) == 0u);
    if (aligned4) {
        const uint64_t units4 = feat >> 2;
        for (int32_t row = 0; row < n; ++row) {
            const int32_t pd = dst_indices ? dst_indices[row] : row;
            const int32_t ps = src_indices ? src_indices[row] : row;
            if (pd < 0 || ps < 0) continue;
            const uint32_t * __restrict__ srow =
                reinterpret_cast<const uint32_t *>(src + (uint64_t)ps * feat);
            uint32_t * __restrict__ drow =
                reinterpret_cast<uint32_t *>(dst + (uint64_t)pd * feat);
            for (uint64_t c = tid0; c < units4; c += stride) {
                const uint32_t v = awzeal_ld_nt_u32(srow + c);
                awzeal_st_nt_u32(drow + c, v);
            }
        }
        return;
    }

    /* General unaligned / odd-byte-length exact fallback */
    for (int32_t row = 0; row < n; ++row) {
        const int32_t pd = dst_indices ? dst_indices[row] : row;
        const int32_t ps = src_indices ? src_indices[row] : row;
        if (pd < 0 || ps < 0) continue;
        const uint8_t * __restrict__ srow = src + (uint64_t)ps * feat;
        uint8_t       * __restrict__ drow = dst + (uint64_t)pd * feat;
        for (uint64_t c = tid0; c < feat; c += stride) {
            drow[c] = srow[c];
        }
    }
}

/*
 * Graph-safe pointer-array fused multi-bank non-temporal gather-copy kernel.
 * Launches `num_banks * blocks_per_bank` blocks of `AWZEAL_PREFILL_COPY_THREADS`.
 */
__global__ __launch_bounds__(AWZEAL_PREFILL_COPY_THREADS)
void awzeal_fast_index_copy_multi_kernel(
    const uint64_t * __restrict__ dst_ptrs,      /* [num_banks] device addresses */
    const uint64_t * __restrict__ src_ptrs,      /* [num_banks] device or UVA pinned host addresses */
    const uint64_t * __restrict__ feat_bytes,    /* [num_banks] bytes per expert row */
    const int32_t  * __restrict__ dst_indices,   /* [max_count] or nullptr -> identity */
    const int32_t  * __restrict__ src_indices,   /* [max_count] or nullptr -> identity */
    const int32_t  * __restrict__ d_valid_count, /* [1] device dynamic count, or nullptr -> max_count */
    int32_t                       max_count,
    int32_t                       num_banks,
    int32_t                       blocks_per_bank
) {
    const int32_t b = (int32_t)(blockIdx.x / (unsigned)blocks_per_bank);
    if (b >= num_banks) return;
    const int32_t blk = (int32_t)(blockIdx.x % (unsigned)blocks_per_bank);
    int32_t n = d_valid_count ? d_valid_count[0] : max_count;
    if (n <= 0) return;
    if (n > max_count) n = max_count;

    uint8_t       *dst = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(dst_ptrs[b]));
    const uint8_t *src = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(src_ptrs[b]));
    awzeal_copy_bank_nt_impl(dst, src, feat_bytes[b], dst_indices, src_indices, n, blk, blocks_per_bank);
}

/* Value-passed bank descriptor (192 B in constant param memory -> zero H2D descriptor sync!) */
struct AwzealMultiBankDesc {
    uint64_t dst_ptrs[AWZEAL_PREFILL_MAX_BANKS];
    uint64_t src_ptrs[AWZEAL_PREFILL_MAX_BANKS];
    uint64_t feat_bytes[AWZEAL_PREFILL_MAX_BANKS];
    int32_t  num_banks;
};

__global__ __launch_bounds__(AWZEAL_PREFILL_COPY_THREADS)
void awzeal_fast_index_copy_multi_desc_kernel(
    AwzealMultiBankDesc           desc,
    const int32_t * __restrict__  dst_indices,   /* [max_count] or nullptr -> identity */
    const int32_t * __restrict__  src_indices,   /* [max_count] or nullptr -> identity */
    const int32_t * __restrict__  d_valid_count, /* [1] optional device dynamic count */
    int32_t                       max_count,
    int32_t                       blocks_per_bank
) {
    const int32_t b = (int32_t)(blockIdx.x / (unsigned)blocks_per_bank);
    if (b >= desc.num_banks) return;
    const int32_t blk = (int32_t)(blockIdx.x % (unsigned)blocks_per_bank);
    int32_t n = d_valid_count ? d_valid_count[0] : max_count;
    if (n <= 0) return;
    if (n > max_count) n = max_count;

    uint8_t       *dst = reinterpret_cast<uint8_t *>(static_cast<uintptr_t>(desc.dst_ptrs[b]));
    const uint8_t *src = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(desc.src_ptrs[b]));
    awzeal_copy_bank_nt_impl(dst, src, desc.feat_bytes[b], dst_indices, src_indices, n, blk, blocks_per_bank);
}

/* ========================================================================== */
/* 2. Device-Side Hit Compaction Kernel (Zero Host Round-Trip)                */
/* ========================================================================== */

/*
 * Single-block pure-CUDA compaction of GPU-resident cache hits:
 * scans `d_slot_for_id[0..num_experts-1]` and emits compacted pairs
 * `(d_hit_dst[k] = expert_id, d_hit_src[k] = cache_slot)` for every expert
 * with `slot >= stable_slot_floor`, plus `d_hit_count[0] = total_hits`.
 * Handles arbitrary `num_experts` (64, 128, 256, 384, 512, 1024+) via tiled
 * 256-thread warp-ballot exclusive scans.
 */
__global__ __launch_bounds__(256)
void awzeal_prefill_hit_compact_kernel(
    const int32_t * __restrict__ d_slot_for_id,
    int32_t       * __restrict__ d_hit_dst,
    int32_t       * __restrict__ d_hit_src,
    int32_t       * __restrict__ d_hit_count,
    int32_t                      stable_slot_floor,
    int32_t                      num_experts
) {
    __shared__ int32_t s_warp_cnt[8];
    __shared__ int32_t s_base;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    if (tid == 0) s_base = 0;
    __syncthreads();

    for (int32_t tile = 0; tile < num_experts; tile += 256) {
        const int32_t e = tile + tid;
        const int32_t slot = (e < num_experts) ? d_slot_for_id[e] : -1;
        const int is_hit = (e < num_experts) && (slot >= stable_slot_floor);

        const unsigned mask = __ballot_sync(0xFFFFFFFFu, is_hit);
        const int in_warp = __popc(mask & ((1u << lane) - 1u));
        if (lane == 0) s_warp_cnt[wid] = __popc(mask);
        __syncthreads();

        int warp_off = 0;
        int tile_tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            const int c = s_warp_cnt[w];
            if (w < wid) warp_off += c;
            tile_tot += c;
        }

        if (is_hit) {
            const int32_t pos = s_base + warp_off + in_warp;
            d_hit_dst[pos] = e;
            d_hit_src[pos] = slot;
        }
        __syncthreads();
        if (tid == 0) s_base += tile_tot;
        __syncthreads();
    }

    if (tid == 0 && d_hit_count) {
        d_hit_count[0] = s_base;
    }
}

/* ========================================================================== */
/* 3. Host Dispatcher Enforcing the >= 256 KiB Async Batch-Memcpy Floor       */
/* ========================================================================== */

enum AwzealCopyRoute {
    AWZEAL_COPY_ROUTE_KERNEL_NT            = 0,
    AWZEAL_COPY_ROUTE_BATCH_MEMCPY_ASYNC   = 1,
    AWZEAL_COPY_ROUTE_WHOLE_LAYER_PROMOTED = 2,
    AWZEAL_COPY_ROUTE_ASYNC_FALLBACK       = 3
};

struct AwzealCopyDispatchStats {
    uint64_t batch_memcpy_entries;
    uint64_t batch_memcpy_bytes;
    uint64_t kernel_nt_launches;
    uint64_t kernel_nt_banks;
    uint64_t kernel_nt_bytes;
    uint64_t whole_layer_promoted_banks;
    uint64_t async_fallback_entries;
    uint64_t async_fallback_bytes;
};

static inline int awzeal_ptr_is_device_accessible(const void *ptr) {
    if (!ptr) return 0;
    cudaPointerAttributes attr;
    memset(&attr, 0, sizeof(attr));
    cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
    if (err != cudaSuccess) {
        (void)cudaGetLastError(); /* clear benign error on unregistered host ptr */
        return 0;
    }
    return (attr.type == cudaMemoryTypeDevice ||
            attr.type == cudaMemoryTypeHost   ||
            attr.type == cudaMemoryTypeManaged) ? 1 : 0;
}

/*
 * Pure routing policy:
 *   - D2D gathers ALWAYS use non-temporal `awzeal_fast_index_copy_multi_kernel`.
 *   - H2D entries >= 256 KiB (`AWZEAL_BATCH_MEMCPY_MIN_BYTES`) route to
 *     `cudaMemcpyBatchAsync` (never degraded to sync on CUDA 13+).
 *   - H2D per-row entries < 256 KiB: if the full layer (`whole_layer_bytes`)
 *     is >= 256 KiB, promote to a single whole-layer async batch entry; else
 *     route to `awzeal_fast_index_copy_multi_kernel` (if pinned/UVA) or
 *     individual `cudaMemcpyAsync` (never mixed into `cudaMemcpyBatchAsync`).
 */
static inline AwzealCopyRoute awzeal_select_copy_route(
    size_t entry_bytes,
    size_t whole_layer_bytes,
    int    is_d2d,
    int    src_device_accessible
) {
    if (is_d2d) {
        return AWZEAL_COPY_ROUTE_KERNEL_NT;
    }
    if (entry_bytes >= AWZEAL_BATCH_MEMCPY_MIN_BYTES) {
        return AWZEAL_COPY_ROUTE_BATCH_MEMCPY_ASYNC;
    }
    if (whole_layer_bytes >= AWZEAL_BATCH_MEMCPY_MIN_BYTES) {
        return AWZEAL_COPY_ROUTE_WHOLE_LAYER_PROMOTED;
    }
    if (src_device_accessible) {
        return AWZEAL_COPY_ROUTE_KERNEL_NT;
    }
    return AWZEAL_COPY_ROUTE_ASYNC_FALLBACK;
}

/*
 * Enqueue `count` independent copies via CUDA 13.0+ `cudaMemcpyBatchAsync`
 * (with clean fallback to `cudaMemcpyAsync` on CUDA < 13.0, null stream, or
 * driver/runtime mismatch).
 */
static inline cudaError_t awzeal_batch_memcpy_async(
    void *const        *dsts,
    const void *const  *srcs,
    const size_t       *sizes,
    size_t              count,
    cudaStream_t        stream
) {
    if (count == 0) return cudaSuccess;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    if (stream != nullptr) {
        cudaMemcpyAttributes attr;
        memset(&attr, 0, sizeof(attr));
        attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
        size_t attr_idx = 0;
        cudaError_t err = cudaMemcpyBatchAsync(
            dsts, srcs, sizes, count, &attr, &attr_idx, 1, stream
        );
        if (err == cudaSuccess) {
            return cudaSuccess;
        }
        if (err != cudaErrorNotSupported &&
            err != cudaErrorInsufficientDriver &&
            err != cudaErrorCallRequiresNewerDriver) {
            return err;
        }
        (void)cudaGetLastError();
    }
#endif
    for (size_t i = 0; i < count; ++i) {
        if (sizes[i] == 0) continue;
        cudaError_t err = cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], cudaMemcpyDefault, stream);
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

/* ========================================================================== */
/* 4. AwzealHitD2DSplit: Resident Cache Hit vs Cold Host-Slab Miss Splitter   */
/* ========================================================================== */

struct AwzealContiguousRun {
    int32_t src_start; /* first expert id in host slab */
    int32_t dst_start; /* first target row in staging buffer */
    int32_t count;     /* contiguous expert count */
};

struct AwzealHitD2DSplit {
    int32_t              max_experts;
    int32_t             *h_hit_dst;
    int32_t             *h_hit_src;
    int32_t             *h_miss_dst;
    int32_t             *h_miss_src;
    AwzealContiguousRun *h_miss_runs;
    int32_t             *h_resolved_slots;
    uint8_t             *h_is_hit;

    /* Optional device buffers for zero-host-sync compaction */
    int32_t             *d_hit_dst;
    int32_t             *d_hit_src;
    int32_t             *d_hit_count;

    /* Last partition results */
    int32_t              n_hits;
    int32_t              n_misses;
    int32_t              n_miss_runs;

    /* Cumulative telemetry */
    uint64_t             total_hits;
    uint64_t             total_misses;
    uint64_t             total_runs;
    int                  initialized;
};

static inline void awzeal_hit_d2d_destroy(AwzealHitD2DSplit *s) {
    if (!s) return;
    if (s->h_hit_dst)        { free(s->h_hit_dst);        s->h_hit_dst        = nullptr; }
    if (s->h_hit_src)        { free(s->h_hit_src);        s->h_hit_src        = nullptr; }
    if (s->h_miss_dst)       { free(s->h_miss_dst);       s->h_miss_dst       = nullptr; }
    if (s->h_miss_src)       { free(s->h_miss_src);       s->h_miss_src       = nullptr; }
    if (s->h_miss_runs)      { free(s->h_miss_runs);      s->h_miss_runs      = nullptr; }
    if (s->h_resolved_slots) { free(s->h_resolved_slots); s->h_resolved_slots = nullptr; }
    if (s->h_is_hit)         { free(s->h_is_hit);         s->h_is_hit         = nullptr; }
    if (s->d_hit_dst)        { cudaFree(s->d_hit_dst);    s->d_hit_dst        = nullptr; }
    if (s->d_hit_src)        { cudaFree(s->d_hit_src);    s->d_hit_src        = nullptr; }
    if (s->d_hit_count)      { cudaFree(s->d_hit_count);  s->d_hit_count      = nullptr; }
    s->max_experts = 0;
    s->n_hits = s->n_misses = s->n_miss_runs = 0;
    s->initialized = 0;
}

static inline int awzeal_hit_d2d_init(AwzealHitD2DSplit *s, int32_t max_experts, int alloc_device_compact) {
    if (!s || max_experts <= 0) return -1;
    memset(s, 0, sizeof(*s));
    s->max_experts = max_experts;

    s->h_hit_dst        = (int32_t *)malloc((size_t)max_experts * sizeof(int32_t));
    s->h_hit_src        = (int32_t *)malloc((size_t)max_experts * sizeof(int32_t));
    s->h_miss_dst       = (int32_t *)malloc((size_t)max_experts * sizeof(int32_t));
    s->h_miss_src       = (int32_t *)malloc((size_t)max_experts * sizeof(int32_t));
    s->h_miss_runs      = (AwzealContiguousRun *)malloc((size_t)max_experts * sizeof(AwzealContiguousRun));
    s->h_resolved_slots = (int32_t *)malloc((size_t)max_experts * sizeof(int32_t));
    s->h_is_hit         = (uint8_t *)malloc((size_t)max_experts * sizeof(uint8_t));
    if (!s->h_hit_dst || !s->h_hit_src || !s->h_miss_dst || !s->h_miss_src ||
        !s->h_miss_runs || !s->h_resolved_slots || !s->h_is_hit) {
        awzeal_hit_d2d_destroy(s);
        return -2;
    }

    if (alloc_device_compact) {
        if (cudaMalloc(&s->d_hit_dst,   (size_t)max_experts * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&s->d_hit_src,   (size_t)max_experts * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&s->d_hit_count, sizeof(int32_t))                       != cudaSuccess) {
            awzeal_hit_d2d_destroy(s);
            return -3;
        }
    }
    s->initialized = 1;
    return 0;
}

static inline void awzeal_hit_d2d_coalesce_runs(AwzealHitD2DSplit *s) {
    int32_t n_runs = 0;
    for (int32_t i = 0; i < s->n_misses; ) {
        const int32_t s0 = s->h_miss_src[i];
        const int32_t d0 = s->h_miss_dst[i];
        int32_t len = 1;
        while (i + len < s->n_misses &&
               s->h_miss_src[i + len] == s0 + len &&
               s->h_miss_dst[i + len] == d0 + len) {
            ++len;
        }
        s->h_miss_runs[n_runs].src_start = s0;
        s->h_miss_runs[n_runs].dst_start = d0;
        s->h_miss_runs[n_runs].count     = len;
        ++n_runs;
        i += len;
    }
    s->n_miss_runs = n_runs;
    s->total_runs += (uint64_t)n_runs;
}

/*
 * Full-layer partition (experts 0..num_experts-1):
 *   - Expert e with `slot_for_id[e] >= stable_slot_floor` -> GPU-resident cache HIT
 *     (`h_hit_dst[h] = e`, `h_hit_src[h] = slot_for_id[e]`, 0 H2D).
 *   - Expert e with `slot_for_id[e] < stable_slot_floor` (incl. -1) -> cold host MISS
 *     (`h_miss_dst[m] = e`, `h_miss_src[m] = e`), coalesced into contiguous DMA runs.
 */
static inline int awzeal_hit_d2d_partition_layer(
    AwzealHitD2DSplit *s,
    const int32_t     *slot_for_id,
    int32_t            num_experts,
    int32_t            stable_slot_floor
) {
    if (!s || !s->initialized || num_experts <= 0 || num_experts > s->max_experts) return -1;
    int32_t nh = 0, nm = 0;
    for (int32_t e = 0; e < num_experts; ++e) {
        const int32_t slot = slot_for_id ? slot_for_id[e] : -1;
        if (slot >= stable_slot_floor) {
            s->h_hit_dst[nh]        = e;
            s->h_hit_src[nh]        = slot;
            s->h_resolved_slots[e]  = slot;
            s->h_is_hit[e]          = 1u;
            ++nh;
        } else {
            s->h_miss_dst[nm]       = e;
            s->h_miss_src[nm]       = e;
            s->h_resolved_slots[e]  = -1;
            s->h_is_hit[e]          = 0u;
            ++nm;
        }
    }
    s->n_hits   = nh;
    s->n_misses = nm;
    s->total_hits   += (uint64_t)nh;
    s->total_misses += (uint64_t)nm;
    awzeal_hit_d2d_coalesce_runs(s);
    return 0;
}

/*
 * Active routed top-K partition (`active_expert_ids[0..n_active-1]`):
 *   - Resident hit: `h_hit_dst[h] = k`, `h_hit_src[h] = slot`, `h_resolved_slots[k] = slot`,
 *     `h_is_hit[k] = 1` (zero H2D — direct D2D or in-place slot dereference).
 *   - Cold host miss: `h_miss_dst[m] = k`, `h_miss_src[m] = eid`, `h_resolved_slots[k] = k`,
 *     `h_is_hit[k] = 0` (coalesced into `h_miss_runs`).
 */
static inline int awzeal_hit_d2d_partition_active(
    AwzealHitD2DSplit *s,
    const int32_t     *active_expert_ids,
    int32_t            n_active,
    const int32_t     *slot_for_id,
    int32_t            num_experts,
    int32_t            stable_slot_floor
) {
    if (!s || !s->initialized || !active_expert_ids || n_active <= 0 || n_active > s->max_experts) return -1;
    int32_t nh = 0, nm = 0;
    for (int32_t k = 0; k < n_active; ++k) {
        const int32_t eid = active_expert_ids[k];
        const int32_t slot = (slot_for_id && eid >= 0 && eid < num_experts) ? slot_for_id[eid] : -1;
        if (slot >= stable_slot_floor) {
            s->h_hit_dst[nh]       = k;
            s->h_hit_src[nh]       = slot;
            s->h_resolved_slots[k] = slot;
            s->h_is_hit[k]         = 1u;
            ++nh;
        } else {
            s->h_miss_dst[nm]      = k;
            s->h_miss_src[nm]      = eid;
            s->h_resolved_slots[k] = k;
            s->h_is_hit[k]         = 0u;
            ++nm;
        }
    }
    s->n_hits   = nh;
    s->n_misses = nm;
    s->total_hits   += (uint64_t)nh;
    s->total_misses += (uint64_t)nm;
    awzeal_hit_d2d_coalesce_runs(s);
    return 0;
}

/* Device-side zero-sync hit compaction into `s->d_hit_dst`, `s->d_hit_src`, `s->d_hit_count` */
static inline cudaError_t awzeal_hit_d2d_compact_device(
    AwzealHitD2DSplit *s,
    const int32_t     *d_slot_for_id,
    int32_t            num_experts,
    int32_t            stable_slot_floor,
    cudaStream_t       stream
) {
    if (!s || !s->d_hit_dst || !s->d_hit_src || !s->d_hit_count || !d_slot_for_id) {
        return cudaErrorInvalidValue;
    }
    if (num_experts <= 0 || num_experts > s->max_experts) {
        return cudaErrorInvalidValue;
    }
    awzeal_prefill_hit_compact_kernel<<<1, 256, 0, stream>>>(
        d_slot_for_id, s->d_hit_dst, s->d_hit_src, s->d_hit_count,
        stable_slot_floor, num_experts
    );
    return cudaGetLastError();
}

/* ========================================================================== */
/* 5. Standalone Host Dispatcher for Multi-Bank Indexed Gather-Copy           */
/* ========================================================================== */

/*
 * Dispatches multi-bank indexed copy for `n_rows` rows across `num_banks` banks:
 *   - D2D copies: ONE fused `awzeal_fast_index_copy_multi_desc_kernel` launch
 *     with non-temporal `ld.global.L1::no_allocate` + `st.global.wt`.
 *   - H2D copies: coalesces contiguous `(src_idx, dst_idx)` runs and strictly
 *     enforces the `>= 256 KiB` (`AWZEAL_BATCH_MEMCPY_MIN_BYTES`) floor:
 *       * Runs >= 256 KiB -> `cudaMemcpyBatchAsync` (never stalled!)
 *       * Runs <  256 KiB -> fused non-temporal kernel (if pinned/UVA) or
 *         direct `cudaMemcpyAsync` (if pageable), NEVER mixed into batch memcpy.
 *
 * `d_idx_dst_scratch` / `d_idx_src_scratch` (optional device buffers of length
 * >= `n_rows`) avoid per-call allocation when the kernel path is selected.
 */
static inline cudaError_t awzeal_dispatch_index_copy_multi(
    int                        num_banks,
    void *const               *dst_ptrs,
    const void *const         *src_ptrs,
    const size_t              *feat_bytes,
    const int32_t             *host_dst_indices, /* nullable -> identity */
    const int32_t             *host_src_indices, /* nullable -> identity */
    int32_t                    n_rows,
    int                        is_d2d,
    int                        src_device_accessible,
    int32_t                   *d_idx_dst_scratch,
    int32_t                   *d_idx_src_scratch,
    cudaStream_t               stream,
    AwzealCopyDispatchStats   *stats_opt
) {
    if (num_banks <= 0 || num_banks > AWZEAL_PREFILL_MAX_BANKS || n_rows <= 0) {
        return cudaSuccess;
    }

    /* Fast path: D2D always uses one fused non-temporal kernel launch */
    if (is_d2d) {
        AwzealMultiBankDesc desc;
        memset(&desc, 0, sizeof(desc));
        uint64_t total_bytes = 0;
        for (int b = 0; b < num_banks; ++b) {
            if (!dst_ptrs[b] || !src_ptrs[b] || feat_bytes[b] == 0) continue;
            int k = desc.num_banks++;
            desc.dst_ptrs[k]   = (uint64_t)(uintptr_t)dst_ptrs[b];
            desc.src_ptrs[k]   = (uint64_t)(uintptr_t)src_ptrs[b];
            desc.feat_bytes[k] = (uint64_t)feat_bytes[b];
            total_bytes += (uint64_t)n_rows * (uint64_t)feat_bytes[b];
        }
        if (desc.num_banks == 0) return cudaSuccess;

        int32_t *d_di = nullptr, *d_si = nullptr;
        int owned_di = 0, owned_si = 0;
        cudaError_t err = cudaSuccess;
        if (host_dst_indices) {
            d_di = d_idx_dst_scratch;
            if (!d_di) {
                err = cudaMalloc(&d_di, (size_t)n_rows * sizeof(int32_t));
                if (err != cudaSuccess) return err;
                owned_di = 1;
            }
            err = cudaMemcpyAsync(d_di, host_dst_indices, (size_t)n_rows * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream);
            if (err != cudaSuccess) { if (owned_di) cudaFree(d_di); return err; }
        }
        if (host_src_indices) {
            d_si = d_idx_src_scratch;
            if (!d_si) {
                err = cudaMalloc(&d_si, (size_t)n_rows * sizeof(int32_t));
                if (err != cudaSuccess) { if (owned_di) cudaFree(d_di); return err; }
                owned_si = 1;
            }
            err = cudaMemcpyAsync(d_si, host_src_indices, (size_t)n_rows * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream);
            if (err != cudaSuccess) {
                if (owned_di) cudaFree(d_di);
                if (owned_si) cudaFree(d_si);
                return err;
            }
        }

        const int32_t bpb = AWZEAL_PREFILL_D2D_BLKS_BANK;
        awzeal_fast_index_copy_multi_desc_kernel<<<desc.num_banks * bpb, AWZEAL_PREFILL_COPY_THREADS, 0, stream>>>(
            desc, d_di, d_si, nullptr, n_rows, bpb
        );
        err = cudaGetLastError();
        if (owned_di || owned_si) {
            cudaStreamSynchronize(stream);
            if (owned_di) cudaFree(d_di);
            if (owned_si) cudaFree(d_si);
        }
        if (stats_opt && err == cudaSuccess) {
            stats_opt->kernel_nt_launches += 1;
            stats_opt->kernel_nt_banks    += (uint64_t)desc.num_banks;
            stats_opt->kernel_nt_bytes    += total_bytes;
        }
        return err;
    }

    /* H2D path: coalesce contiguous runs, enforce >= 256 KiB batch-memcpy floor */
    AwzealContiguousRun runs_stack[512];
    AwzealContiguousRun *runs = runs_stack;
    int heap_runs = 0;
    if (n_rows > 512) {
        runs = (AwzealContiguousRun *)malloc((size_t)n_rows * sizeof(AwzealContiguousRun));
        if (!runs) return cudaErrorMemoryAllocation;
        heap_runs = 1;
    }
    int32_t n_runs = 0;
    for (int32_t i = 0; i < n_rows; ) {
        const int32_t s0 = host_src_indices ? host_src_indices[i] : i;
        const int32_t d0 = host_dst_indices ? host_dst_indices[i] : i;
        int32_t len = 1;
        while (i + len < n_rows) {
            const int32_t sn = host_src_indices ? host_src_indices[i + len] : (i + len);
            const int32_t dn = host_dst_indices ? host_dst_indices[i + len] : (i + len);
            if (sn != s0 + len || dn != d0 + len) break;
            ++len;
        }
        runs[n_runs].src_start = s0;
        runs[n_runs].dst_start = d0;
        runs[n_runs].count     = len;
        ++n_runs;
        i += len;
    }

    void       *batch_dsts[AWZEAL_PREFILL_MAX_BATCH_OPS];
    const void *batch_srcs[AWZEAL_PREFILL_MAX_BATCH_OPS];
    size_t      batch_sizes[AWZEAL_PREFILL_MAX_BATCH_OPS];
    size_t      n_batch = 0;
    uint64_t    batch_bytes = 0;

    AwzealMultiBankDesc kdesc;
    memset(&kdesc, 0, sizeof(kdesc));
    uint64_t kernel_bytes = 0;

    cudaError_t err = cudaSuccess;

    for (int b = 0; b < num_banks; ++b) {
        if (!dst_ptrs[b] || !src_ptrs[b] || feat_bytes[b] == 0) continue;
        const size_t feat = feat_bytes[b];
        uint8_t       *dbase = (uint8_t *)dst_ptrs[b];
        const uint8_t *sbase = (const uint8_t *)src_ptrs[b];

        /* Check if ALL coalesced runs for this bank satisfy >= 256 KiB */
        int all_ge_floor = 1;
        for (int32_t r = 0; r < n_runs; ++r) {
            if ((size_t)runs[r].count * feat < AWZEAL_BATCH_MEMCPY_MIN_BYTES) {
                all_ge_floor = 0;
                break;
            }
        }

        if (all_ge_floor) {
            for (int32_t r = 0; r < n_runs; ++r) {
                const size_t nb = (size_t)runs[r].count * feat;
                void       *dp = dbase + (size_t)runs[r].dst_start * feat;
                const void *sp = sbase + (size_t)runs[r].src_start * feat;
                if (n_batch >= AWZEAL_PREFILL_MAX_BATCH_OPS) {
                    err = awzeal_batch_memcpy_async(batch_dsts, batch_srcs, batch_sizes, n_batch, stream);
                    if (err != cudaSuccess) goto cleanup;
                    if (stats_opt) {
                        stats_opt->batch_memcpy_entries += (uint64_t)n_batch;
                        stats_opt->batch_memcpy_bytes   += batch_bytes;
                    }
                    n_batch = 0;
                    batch_bytes = 0;
                }
                batch_dsts[n_batch]  = dp;
                batch_srcs[n_batch]  = sp;
                batch_sizes[n_batch] = nb;
                ++n_batch;
                batch_bytes += (uint64_t)nb;
            }
        } else if (src_device_accessible) {
            /* Sub-256 KiB bank on UVA/pinned host memory -> fused non-temporal kernel! */
            int k = kdesc.num_banks++;
            kdesc.dst_ptrs[k]   = (uint64_t)(uintptr_t)dbase;
            kdesc.src_ptrs[k]   = (uint64_t)(uintptr_t)sbase;
            kdesc.feat_bytes[k] = (uint64_t)feat;
            kernel_bytes += (uint64_t)n_rows * (uint64_t)feat;
        } else {
            /* Sub-256 KiB bank on pageable host memory -> per-run cudaMemcpyAsync (never mixed into batch!) */
            for (int32_t r = 0; r < n_runs; ++r) {
                const size_t nb = (size_t)runs[r].count * feat;
                void       *dp = dbase + (size_t)runs[r].dst_start * feat;
                const void *sp = sbase + (size_t)runs[r].src_start * feat;
                if (nb >= AWZEAL_BATCH_MEMCPY_MIN_BYTES && n_batch < AWZEAL_PREFILL_MAX_BATCH_OPS) {
                    batch_dsts[n_batch]  = dp;
                    batch_srcs[n_batch]  = sp;
                    batch_sizes[n_batch] = nb;
                    ++n_batch;
                    batch_bytes += (uint64_t)nb;
                } else {
                    err = cudaMemcpyAsync(dp, sp, nb, cudaMemcpyHostToDevice, stream);
                    if (err != cudaSuccess) goto cleanup;
                    if (stats_opt) {
                        stats_opt->async_fallback_entries += 1;
                        stats_opt->async_fallback_bytes   += (uint64_t)nb;
                    }
                }
            }
        }
    }

    if (n_batch > 0) {
        err = awzeal_batch_memcpy_async(batch_dsts, batch_srcs, batch_sizes, n_batch, stream);
        if (err != cudaSuccess) goto cleanup;
        if (stats_opt) {
            stats_opt->batch_memcpy_entries += (uint64_t)n_batch;
            stats_opt->batch_memcpy_bytes   += batch_bytes;
        }
    }

    if (kdesc.num_banks > 0) {
        int32_t *d_di = nullptr, *d_si = nullptr;
        int owned_di = 0, owned_si = 0;
        if (host_dst_indices) {
            d_di = d_idx_dst_scratch;
            if (!d_di) {
                err = cudaMalloc(&d_di, (size_t)n_rows * sizeof(int32_t));
                if (err != cudaSuccess) goto cleanup;
                owned_di = 1;
            }
            err = cudaMemcpyAsync(d_di, host_dst_indices, (size_t)n_rows * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream);
            if (err != cudaSuccess) { if (owned_di) cudaFree(d_di); goto cleanup; }
        }
        if (host_src_indices) {
            d_si = d_idx_src_scratch;
            if (!d_si) {
                err = cudaMalloc(&d_si, (size_t)n_rows * sizeof(int32_t));
                if (err != cudaSuccess) { if (owned_di) cudaFree(d_di); goto cleanup; }
                owned_si = 1;
            }
            err = cudaMemcpyAsync(d_si, host_src_indices, (size_t)n_rows * sizeof(int32_t),
                                  cudaMemcpyHostToDevice, stream);
            if (err != cudaSuccess) {
                if (owned_di) cudaFree(d_di);
                if (owned_si) cudaFree(d_si);
                goto cleanup;
            }
        }
        const int32_t bpb = AWZEAL_PREFILL_H2D_BLKS_BANK;
        awzeal_fast_index_copy_multi_desc_kernel<<<kdesc.num_banks * bpb, AWZEAL_PREFILL_COPY_THREADS, 0, stream>>>(
            kdesc, d_di, d_si, nullptr, n_rows, bpb
        );
        err = cudaGetLastError();
        if (owned_di || owned_si) {
            cudaStreamSynchronize(stream);
            if (owned_di) cudaFree(d_di);
            if (owned_si) cudaFree(d_si);
        }
        if (stats_opt && err == cudaSuccess) {
            stats_opt->kernel_nt_launches += 1;
            stats_opt->kernel_nt_banks    += (uint64_t)kdesc.num_banks;
            stats_opt->kernel_nt_bytes    += kernel_bytes;
        }
    }

cleanup:
    if (heap_runs) free(runs);
    return err;
}

/* ========================================================================== */
/* 6. AwzealPrefillDoubleBuffer: Two-Buffer Overlapped Prefill Stream Ring    */
/* ========================================================================== */

struct AwzealPrefillDoubleBuffer {
    cudaStream_t copy_stream;
    cudaStream_t compute_stream; /* borrowed — never destroyed by double buffer */
    cudaEvent_t  ready_events[AWZEAL_PREFILL_RING_SLOTS];
    cudaEvent_t  release_events[AWZEAL_PREFILL_RING_SLOTS];
    cudaEvent_t  begin_event;

    int          n_banks;
    int32_t      num_experts;
    size_t       bank_feat_bytes[AWZEAL_PREFILL_MAX_BANKS];
    size_t       bank_stage_bytes[AWZEAL_PREFILL_MAX_BANKS];
    uint8_t     *d_stage[AWZEAL_PREFILL_RING_SLOTS][AWZEAL_PREFILL_MAX_BANKS];
    int          owns_buffers;

    /* Ring state */
    int          buf_layer[AWZEAL_PREFILL_RING_SLOTS];
    int          buf_released[AWZEAL_PREFILL_RING_SLOTS];
    int          buf_has_release[AWZEAL_PREFILL_RING_SLOTS];

    /*
     * 64-deep async index ring (pinned host + device mirror) so Hit-D2D and
     * sub-256 KiB kernel launches can enqueue 64 layers ahead without ever
     * synchronizing the host or overwriting in-flight index uploads!
     */
    int32_t     *h_idx_dst_ring;
    int32_t     *h_idx_src_ring;
    int32_t     *d_idx_dst_ring;
    int32_t     *d_idx_src_ring;
    uint32_t     idx_ring_cursor;

    /* Telemetry */
    uint64_t                layers_prefetched;
    uint64_t                hit_experts_d2d;
    uint64_t                miss_experts_h2d;
    AwzealCopyDispatchStats copy_stats;
    int                     initialized;
};

static inline void awzeal_prefill_db_destroy(AwzealPrefillDoubleBuffer *db) {
    if (!db) return;
    if (db->copy_stream) {
        cudaStreamSynchronize(db->copy_stream);
    }
    if (db->owns_buffers) {
        for (int s = 0; s < AWZEAL_PREFILL_RING_SLOTS; ++s) {
            for (int b = 0; b < db->n_banks && b < AWZEAL_PREFILL_MAX_BANKS; ++b) {
                if (db->d_stage[s][b]) {
                    cudaFree(db->d_stage[s][b]);
                    db->d_stage[s][b] = nullptr;
                }
            }
        }
    }
    if (db->h_idx_dst_ring) { cudaFreeHost(db->h_idx_dst_ring); db->h_idx_dst_ring = nullptr; }
    if (db->h_idx_src_ring) { cudaFreeHost(db->h_idx_src_ring); db->h_idx_src_ring = nullptr; }
    if (db->d_idx_dst_ring) { cudaFree(db->d_idx_dst_ring);     db->d_idx_dst_ring = nullptr; }
    if (db->d_idx_src_ring) { cudaFree(db->d_idx_src_ring);     db->d_idx_src_ring = nullptr; }

    for (int s = 0; s < AWZEAL_PREFILL_RING_SLOTS; ++s) {
        if (db->ready_events[s])   { cudaEventDestroy(db->ready_events[s]);   db->ready_events[s]   = nullptr; }
        if (db->release_events[s]) { cudaEventDestroy(db->release_events[s]); db->release_events[s] = nullptr; }
    }
    if (db->begin_event) { cudaEventDestroy(db->begin_event); db->begin_event = nullptr; }
    if (db->copy_stream) { cudaStreamDestroy(db->copy_stream); db->copy_stream = nullptr; }
    db->compute_stream = nullptr;
    db->initialized = 0;
}

static inline int awzeal_prefill_db_init_common(
    AwzealPrefillDoubleBuffer *db,
    int                        n_banks,
    int32_t                    num_experts,
    const size_t              *bank_feat_bytes,
    const size_t              *bank_stage_bytes
) {
    if (!db || n_banks <= 0 || n_banks > AWZEAL_PREFILL_MAX_BANKS || num_experts <= 0) return -1;
    memset(db, 0, sizeof(*db));
    db->n_banks     = n_banks;
    db->num_experts = num_experts;
    for (int b = 0; b < n_banks; ++b) {
        db->bank_feat_bytes[b]  = bank_feat_bytes  ? bank_feat_bytes[b]  : 0;
        db->bank_stage_bytes[b] = bank_stage_bytes ? bank_stage_bytes[b] : 0;
    }
    for (int s = 0; s < AWZEAL_PREFILL_RING_SLOTS; ++s) {
        db->buf_layer[s]       = -1;
        db->buf_released[s]    = 1;
        db->buf_has_release[s] = 0;
    }

    if (cudaStreamCreateWithFlags(&db->copy_stream, cudaStreamNonBlocking) != cudaSuccess) {
        awzeal_prefill_db_destroy(db);
        return -2;
    }
    for (int s = 0; s < AWZEAL_PREFILL_RING_SLOTS; ++s) {
        if (cudaEventCreateWithFlags(&db->ready_events[s],   cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&db->release_events[s], cudaEventDisableTiming) != cudaSuccess) {
            awzeal_prefill_db_destroy(db);
            return -3;
        }
    }
    if (cudaEventCreateWithFlags(&db->begin_event, cudaEventDisableTiming) != cudaSuccess) {
        awzeal_prefill_db_destroy(db);
        return -4;
    }

    const size_t ring_bytes = (size_t)AWZEAL_PREFILL_IDX_RING * (size_t)num_experts * sizeof(int32_t);
    if (cudaHostAlloc(&db->h_idx_dst_ring, ring_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&db->h_idx_src_ring, ring_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&db->d_idx_dst_ring, ring_bytes) != cudaSuccess ||
        cudaMalloc(&db->d_idx_src_ring, ring_bytes) != cudaSuccess) {
        awzeal_prefill_db_destroy(db);
        return -5;
    }
    return 0;
}

/* Allocate owned 2-buffer GPU staging ring */
static inline int awzeal_prefill_db_init_alloc(
    AwzealPrefillDoubleBuffer *db,
    int                        n_banks,
    int32_t                    num_experts,
    const size_t              *bank_feat_bytes,
    const size_t              *bank_stage_bytes
) {
    int rc = awzeal_prefill_db_init_common(db, n_banks, num_experts, bank_feat_bytes, bank_stage_bytes);
    if (rc != 0) return rc;
    db->owns_buffers = 1;
    for (int s = 0; s < AWZEAL_PREFILL_RING_SLOTS; ++s) {
        for (int b = 0; b < n_banks; ++b) {
            size_t nb = db->bank_stage_bytes[b];
            if (nb == 0 && db->bank_feat_bytes[b] > 0) {
                nb = (size_t)num_experts * db->bank_feat_bytes[b];
                db->bank_stage_bytes[b] = nb;
            }
            if (nb == 0) continue;
            if (cudaMalloc(&db->d_stage[s][b], nb) != cudaSuccess) {
                awzeal_prefill_db_destroy(db);
                return -6;
            }
        }
    }
    db->initialized = 1;
    return 0;
}

/* Carve 2-buffer staging views directly out of caller-owned VRAM cache pools (0 extra VRAM) */
static inline int awzeal_prefill_db_init_views(
    AwzealPrefillDoubleBuffer *db,
    int                        n_banks,
    int32_t                    num_experts,
    const size_t              *bank_feat_bytes,
    const size_t              *bank_stage_bytes,
    uint8_t *const            *stage_buf0,
    uint8_t *const            *stage_buf1
) {
    if (!stage_buf0 || !stage_buf1) return -1;
    int rc = awzeal_prefill_db_init_common(db, n_banks, num_experts, bank_feat_bytes, bank_stage_bytes);
    if (rc != 0) return rc;
    db->owns_buffers = 0;
    for (int b = 0; b < n_banks; ++b) {
        db->d_stage[0][b] = stage_buf0[b];
        db->d_stage[1][b] = stage_buf1[b];
    }
    db->initialized = 1;
    return 0;
}

/*
 * Start a prefill pass: fences `copy_stream` behind all prior work on
 * `compute_stream` via `begin_event` (zero `cudaStreamSynchronize`).
 */
static inline cudaError_t awzeal_prefill_db_begin(
    AwzealPrefillDoubleBuffer *db,
    cudaStream_t               compute_stream
) {
    if (!db || !db->initialized) return cudaErrorInvalidValue;
    db->compute_stream = compute_stream;
    for (int s = 0; s < AWZEAL_PREFILL_RING_SLOTS; ++s) {
        db->buf_layer[s]       = -1;
        db->buf_released[s]    = 1;
        db->buf_has_release[s] = 0;
    }
    cudaError_t err = cudaEventRecord(db->begin_event, compute_stream);
    if (err != cudaSuccess) return err;
    return cudaStreamWaitEvent(db->copy_stream, db->begin_event, 0);
}

/*
 * Prefetch `layer_id` into ring buffer `(step & 1)` asynchronously:
 *   - `copy_stream` waits on `release_events[buf]` (no host sync!)
 *   - If Hit-D2D split is provided (`split_opt && d_cache_bank_ptrs_opt && slot_for_id_opt`):
 *       * Banks with `feat >= 256 KiB`: GPU-resident hits are gathered D2D via
 *         `awzeal_fast_index_copy_multi_desc_kernel` on `compute_stream` (0 H2D!);
 *         cold host-slab misses transfer as coalesced contiguous runs on
 *         `copy_stream` via `cudaMemcpyBatchAsync`.
 *       * Banks with `feat < 256 KiB`: promoted to one whole-layer H2D entry if
 *         `E * feat >= 256 KiB` (skipped in D2D gather -> zero race, zero CUDA 13
 *         sub-256 KiB sync stall!), otherwise routed via non-temporal kernel
 *         (UVA/pinned) or `cudaMemcpyAsync` (pageable).
 *   - Otherwise: transfers full layer banks on `copy_stream` using the `>= 256 KiB`
 *     batch-memcpy floor dispatcher.
 *   - Records `ready_events[buf]` on `copy_stream`.
 */
static inline cudaError_t awzeal_prefill_db_prefetch_layer(
    AwzealPrefillDoubleBuffer *db,
    int                        layer_id,
    int                        step,
    const void *const         *host_bank_ptrs,
    const size_t              *layer_feat_bytes_opt,
    const size_t              *layer_total_bytes_opt,
    int                        src_device_accessible,
    AwzealHitD2DSplit         *split_opt,
    const void *const         *d_cache_bank_ptrs_opt,
    const int32_t             *slot_for_id_opt,
    int32_t                    stable_slot_floor
) {
    if (!db || !db->initialized || !host_bank_ptrs || layer_id < 0) {
        return cudaErrorInvalidValue;
    }
    const int buf_id = step & 1;
    if (db->buf_layer[buf_id] == layer_id && !db->buf_released[buf_id]) {
        return cudaSuccess;
    }

    cudaError_t err = cudaSuccess;
    if (db->buf_has_release[buf_id]) {
        err = cudaStreamWaitEvent(db->copy_stream, db->release_events[buf_id], 0);
        if (err != cudaSuccess) return err;
    }

    const int use_hit_d2d = (split_opt != nullptr && split_opt->initialized &&
                             d_cache_bank_ptrs_opt != nullptr && slot_for_id_opt != nullptr);

    void       *batch_dsts[AWZEAL_PREFILL_MAX_BATCH_OPS];
    const void *batch_srcs[AWZEAL_PREFILL_MAX_BATCH_OPS];
    size_t      batch_sizes[AWZEAL_PREFILL_MAX_BATCH_OPS];
    size_t      n_batch = 0;
    uint64_t    batch_bytes = 0;

    AwzealMultiBankDesc d2d_desc;
    memset(&d2d_desc, 0, sizeof(d2d_desc));
    uint64_t d2d_bytes = 0;

    AwzealMultiBankDesc h2d_kdesc;
    memset(&h2d_kdesc, 0, sizeof(h2d_kdesc));
    uint64_t h2d_kbytes = 0;

    if (use_hit_d2d) {
        if (awzeal_hit_d2d_partition_layer(split_opt, slot_for_id_opt, db->num_experts, stable_slot_floor) != 0) {
            return cudaErrorInvalidValue;
        }
        db->hit_experts_d2d  += (uint64_t)split_opt->n_hits;
        db->miss_experts_h2d += (uint64_t)split_opt->n_misses;

        for (int b = 0; b < db->n_banks; ++b) {
            uint8_t       *stage = db->d_stage[buf_id][b];
            const uint8_t *hsrc  = (const uint8_t *)host_bank_ptrs[b];
            const uint8_t *csrc  = (const uint8_t *)d_cache_bank_ptrs_opt[b];
            const size_t feat = (layer_feat_bytes_opt && layer_feat_bytes_opt[b] > 0)
                                    ? layer_feat_bytes_opt[b]
                                    : db->bank_feat_bytes[b];
            const size_t whole = (layer_total_bytes_opt && layer_total_bytes_opt[b] > 0)
                                     ? layer_total_bytes_opt[b]
                                     : (size_t)db->num_experts * feat;
            if (!stage || !hsrc || whole == 0) continue;

            /* Variable-layout blob (e.g. LB2_BIN where whole != E * feat) -> full-layer H2D */
            if (feat == 0 || whole != (size_t)db->num_experts * feat || !csrc) {
                if (whole >= AWZEAL_BATCH_MEMCPY_MIN_BYTES && n_batch < AWZEAL_PREFILL_MAX_BATCH_OPS) {
                    batch_dsts[n_batch]  = stage;
                    batch_srcs[n_batch]  = hsrc;
                    batch_sizes[n_batch] = whole;
                    ++n_batch;
                    batch_bytes += (uint64_t)whole;
                } else {
                    err = cudaMemcpyAsync(stage, hsrc, whole, cudaMemcpyHostToDevice, db->copy_stream);
                    if (err != cudaSuccess) return err;
                    db->copy_stats.async_fallback_entries += 1;
                    db->copy_stats.async_fallback_bytes   += (uint64_t)whole;
                }
                continue;
            }

            if (feat < AWZEAL_BATCH_MEMCPY_MIN_BYTES && whole >= AWZEAL_BATCH_MEMCPY_MIN_BYTES) {
                /*
                 * Promote sub-256 KiB bank to a single whole-layer H2D entry
                 * (even if n_misses == 0) and exclude it from D2D hit gather:
                 * avoids CUDA 13 sync degradation and guarantees disjointness!
                 */
                if (n_batch < AWZEAL_PREFILL_MAX_BATCH_OPS) {
                    batch_dsts[n_batch]  = stage;
                    batch_srcs[n_batch]  = hsrc;
                    batch_sizes[n_batch] = whole;
                    ++n_batch;
                    batch_bytes += (uint64_t)whole;
                    db->copy_stats.whole_layer_promoted_banks += 1;
                } else {
                    err = cudaMemcpyAsync(stage, hsrc, whole, cudaMemcpyHostToDevice, db->copy_stream);
                    if (err != cudaSuccess) return err;
                    db->copy_stats.async_fallback_entries += 1;
                    db->copy_stats.async_fallback_bytes   += (uint64_t)whole;
                }
                continue;
            }

            /* Resident hits -> fused D2D gather on compute_stream (0 H2D!) */
            if (split_opt->n_hits > 0) {
                int k = d2d_desc.num_banks++;
                d2d_desc.dst_ptrs[k]   = (uint64_t)(uintptr_t)stage;
                d2d_desc.src_ptrs[k]   = (uint64_t)(uintptr_t)csrc;
                d2d_desc.feat_bytes[k] = (uint64_t)feat;
                d2d_bytes += (uint64_t)split_opt->n_hits * (uint64_t)feat;
            }

            /* Cold misses -> coalesced contiguous runs on copy_stream */
            if (split_opt->n_misses > 0) {
                if (feat >= AWZEAL_BATCH_MEMCPY_MIN_BYTES) {
                    for (int32_t r = 0; r < split_opt->n_miss_runs; ++r) {
                        const AwzealContiguousRun &run = split_opt->h_miss_runs[r];
                        const size_t nb = (size_t)run.count * feat;
                        void       *dp = stage + (size_t)run.dst_start * feat;
                        const void *sp = hsrc  + (size_t)run.src_start * feat;
                        if (n_batch >= AWZEAL_PREFILL_MAX_BATCH_OPS) {
                            err = awzeal_batch_memcpy_async(batch_dsts, batch_srcs, batch_sizes, n_batch, db->copy_stream);
                            if (err != cudaSuccess) return err;
                            db->copy_stats.batch_memcpy_entries += (uint64_t)n_batch;
                            db->copy_stats.batch_memcpy_bytes   += batch_bytes;
                            n_batch = 0;
                            batch_bytes = 0;
                        }
                        batch_dsts[n_batch]  = dp;
                        batch_srcs[n_batch]  = sp;
                        batch_sizes[n_batch] = nb;
                        ++n_batch;
                        batch_bytes += (uint64_t)nb;
                    }
                } else if (src_device_accessible) {
                    int k = h2d_kdesc.num_banks++;
                    h2d_kdesc.dst_ptrs[k]   = (uint64_t)(uintptr_t)stage;
                    h2d_kdesc.src_ptrs[k]   = (uint64_t)(uintptr_t)hsrc;
                    h2d_kdesc.feat_bytes[k] = (uint64_t)feat;
                    h2d_kbytes += (uint64_t)split_opt->n_misses * (uint64_t)feat;
                } else {
                    for (int32_t r = 0; r < split_opt->n_miss_runs; ++r) {
                        const AwzealContiguousRun &run = split_opt->h_miss_runs[r];
                        const size_t nb = (size_t)run.count * feat;
                        err = cudaMemcpyAsync(stage + (size_t)run.dst_start * feat,
                                              hsrc  + (size_t)run.src_start * feat,
                                              nb, cudaMemcpyHostToDevice, db->copy_stream);
                        if (err != cudaSuccess) return err;
                        db->copy_stats.async_fallback_entries += 1;
                        db->copy_stats.async_fallback_bytes   += (uint64_t)nb;
                    }
                }
            }
        }

        /* Launch D2D resident hit gather on compute_stream (disjoint rows from H2D misses) */
        if (d2d_desc.num_banks > 0 && split_opt->n_hits > 0) {
            const uint32_t rslot = (db->idx_ring_cursor++) % AWZEAL_PREFILL_IDX_RING;
            const size_t off = (size_t)rslot * (size_t)db->num_experts;
            const size_t ib  = (size_t)split_opt->n_hits * sizeof(int32_t);
            memcpy(db->h_idx_dst_ring + off, split_opt->h_hit_dst, ib);
            memcpy(db->h_idx_src_ring + off, split_opt->h_hit_src, ib);
            err = cudaMemcpyAsync(db->d_idx_dst_ring + off, db->h_idx_dst_ring + off,
                                  ib, cudaMemcpyHostToDevice, db->compute_stream);
            if (err != cudaSuccess) return err;
            err = cudaMemcpyAsync(db->d_idx_src_ring + off, db->h_idx_src_ring + off,
                                  ib, cudaMemcpyHostToDevice, db->compute_stream);
            if (err != cudaSuccess) return err;
            const int32_t bpb = AWZEAL_PREFILL_D2D_BLKS_BANK;
            awzeal_fast_index_copy_multi_desc_kernel<<<d2d_desc.num_banks * bpb, AWZEAL_PREFILL_COPY_THREADS, 0, db->compute_stream>>>(
                d2d_desc, db->d_idx_dst_ring + off, db->d_idx_src_ring + off,
                nullptr, split_opt->n_hits, bpb
            );
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            db->copy_stats.kernel_nt_launches += 1;
            db->copy_stats.kernel_nt_banks    += (uint64_t)d2d_desc.num_banks;
            db->copy_stats.kernel_nt_bytes    += d2d_bytes;
        }

        /* Launch H2D sub-256 KiB UVA misses on copy_stream */
        if (h2d_kdesc.num_banks > 0 && split_opt->n_misses > 0) {
            const uint32_t rslot = (db->idx_ring_cursor++) % AWZEAL_PREFILL_IDX_RING;
            const size_t off = (size_t)rslot * (size_t)db->num_experts;
            const size_t ib  = (size_t)split_opt->n_misses * sizeof(int32_t);
            memcpy(db->h_idx_dst_ring + off, split_opt->h_miss_dst, ib);
            memcpy(db->h_idx_src_ring + off, split_opt->h_miss_src, ib);
            err = cudaMemcpyAsync(db->d_idx_dst_ring + off, db->h_idx_dst_ring + off,
                                  ib, cudaMemcpyHostToDevice, db->copy_stream);
            if (err != cudaSuccess) return err;
            err = cudaMemcpyAsync(db->d_idx_src_ring + off, db->h_idx_src_ring + off,
                                  ib, cudaMemcpyHostToDevice, db->copy_stream);
            if (err != cudaSuccess) return err;
            const int32_t bpb = AWZEAL_PREFILL_H2D_BLKS_BANK;
            awzeal_fast_index_copy_multi_desc_kernel<<<h2d_kdesc.num_banks * bpb, AWZEAL_PREFILL_COPY_THREADS, 0, db->copy_stream>>>(
                h2d_kdesc, db->d_idx_dst_ring + off, db->d_idx_src_ring + off,
                nullptr, split_opt->n_misses, bpb
            );
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            db->copy_stats.kernel_nt_launches += 1;
            db->copy_stats.kernel_nt_banks    += (uint64_t)h2d_kdesc.num_banks;
            db->copy_stats.kernel_nt_bytes    += h2d_kbytes;
        }
    } else {
        /* Full-layer H2D streaming without Hit-D2D cache */
        db->miss_experts_h2d += (uint64_t)db->num_experts;
        for (int b = 0; b < db->n_banks; ++b) {
            uint8_t       *stage = db->d_stage[buf_id][b];
            const uint8_t *hsrc  = (const uint8_t *)host_bank_ptrs[b];
            const size_t feat = (layer_feat_bytes_opt && layer_feat_bytes_opt[b] > 0)
                                    ? layer_feat_bytes_opt[b]
                                    : db->bank_feat_bytes[b];
            const size_t whole = (layer_total_bytes_opt && layer_total_bytes_opt[b] > 0)
                                     ? layer_total_bytes_opt[b]
                                     : db->bank_stage_bytes[b];
            if (!stage || !hsrc || whole == 0) continue;

            if (whole >= AWZEAL_BATCH_MEMCPY_MIN_BYTES && n_batch < AWZEAL_PREFILL_MAX_BATCH_OPS) {
                batch_dsts[n_batch]  = stage;
                batch_srcs[n_batch]  = hsrc;
                batch_sizes[n_batch] = whole;
                ++n_batch;
                batch_bytes += (uint64_t)whole;
            } else if (src_device_accessible && feat > 0 && whole == (size_t)db->num_experts * feat) {
                int k = h2d_kdesc.num_banks++;
                h2d_kdesc.dst_ptrs[k]   = (uint64_t)(uintptr_t)stage;
                h2d_kdesc.src_ptrs[k]   = (uint64_t)(uintptr_t)hsrc;
                h2d_kdesc.feat_bytes[k] = (uint64_t)feat;
                h2d_kbytes += (uint64_t)whole;
            } else {
                err = cudaMemcpyAsync(stage, hsrc, whole, cudaMemcpyHostToDevice, db->copy_stream);
                if (err != cudaSuccess) return err;
                db->copy_stats.async_fallback_entries += 1;
                db->copy_stats.async_fallback_bytes   += (uint64_t)whole;
            }
        }
        if (h2d_kdesc.num_banks > 0) {
            const int32_t bpb = AWZEAL_PREFILL_H2D_BLKS_BANK;
            awzeal_fast_index_copy_multi_desc_kernel<<<h2d_kdesc.num_banks * bpb, AWZEAL_PREFILL_COPY_THREADS, 0, db->copy_stream>>>(
                h2d_kdesc, nullptr, nullptr, nullptr, db->num_experts, bpb
            );
            err = cudaGetLastError();
            if (err != cudaSuccess) return err;
            db->copy_stats.kernel_nt_launches += 1;
            db->copy_stats.kernel_nt_banks    += (uint64_t)h2d_kdesc.num_banks;
            db->copy_stats.kernel_nt_bytes    += h2d_kbytes;
        }
    }

    if (n_batch > 0) {
        err = awzeal_batch_memcpy_async(batch_dsts, batch_srcs, batch_sizes, n_batch, db->copy_stream);
        if (err != cudaSuccess) return err;
        db->copy_stats.batch_memcpy_entries += (uint64_t)n_batch;
        db->copy_stats.batch_memcpy_bytes   += batch_bytes;
    }

    err = cudaEventRecord(db->ready_events[buf_id], db->copy_stream);
    if (err != cudaSuccess) return err;

    db->buf_layer[buf_id]    = layer_id;
    db->buf_released[buf_id] = 0;
    db->layers_prefetched   += 1;
    return cudaSuccess;
}

/*
 * Wait on `compute_stream` for `layer_id` in ring buffer `(step & 1)` via
 * `cudaStreamWaitEvent` (zero `cudaStreamSynchronize` stall!) and return its
 * staged GPU bank pointers.
 */
static inline cudaError_t awzeal_prefill_db_wait_layer(
    AwzealPrefillDoubleBuffer *db,
    int                        layer_id,
    int                        step,
    void                     **out_stage_ptrs
) {
    if (!db || !db->initialized || !out_stage_ptrs) return cudaErrorInvalidValue;
    const int buf_id = step & 1;
    if (db->buf_layer[buf_id] != layer_id) return cudaErrorInvalidValue;
    cudaError_t err = cudaStreamWaitEvent(db->compute_stream, db->ready_events[buf_id], 0);
    if (err != cudaSuccess) return err;
    for (int b = 0; b < db->n_banks; ++b) {
        out_stage_ptrs[b] = db->d_stage[buf_id][b];
    }
    return cudaSuccess;
}

/*
 * Release ring buffer `(step & 1)` after Layer `layer_id` GEMMs are enqueued
 * on `compute_stream` via `cudaEventRecord` (zero `cudaStreamSynchronize` stall!).
 */
static inline cudaError_t awzeal_prefill_db_release_layer(
    AwzealPrefillDoubleBuffer *db,
    int                        layer_id,
    int                        step
) {
    if (!db || !db->initialized) return cudaErrorInvalidValue;
    const int buf_id = step & 1;
    if (db->buf_layer[buf_id] != layer_id) return cudaSuccess;
    cudaError_t err = cudaEventRecord(db->release_events[buf_id], db->compute_stream);
    if (err != cudaSuccess) return err;
    db->buf_has_release[buf_id] = 1;
    db->buf_released[buf_id]    = 1;
    return cudaSuccess;
}
