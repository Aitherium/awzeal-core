/* SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 *
 * awzeal_gpu_sync.cuh — Header-only Zero-SDK CUDA Stream-Memop Doorbell
 *                       (dlopen("libcuda.so.1") cuStreamWriteValue64 / WaitValue64),
 *                       Conditional Zero-CPU-Wake Publish/Combine Kernels,
 *                       WSL LockedFetch Safe Staging Path, and Device-Side q*
 *                       Stochastic-Rounding Hybrid MoE LRU Split Kernel.
 *
 * Zero static libcuda link requirement: resolves cuStreamWriteValue64(_v2) and
 * cuStreamWaitValue64(_v2) dynamically at runtime via dlopen("libcuda.so.1"),
 * validates with a functional startup probe, and falls back cleanly to a
 * zero-SM-spin cudaLaunchHostFunc path when stream memops are unavailable.
 *
 * Adapted clean-room concepts from FlashML-org/FreeToken (Apache-2.0,
 * arXiv:2608.16157), redesigned for awzeal-core's zero-Python / zero-SDK
 * CUDA/C11 Plane 1 runtime (with stochastic rounding as default).
 */
#pragma once

#include "awzeal_hip_compat.h"
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#include <sched.h>
#include <time.h>
#endif

/* ========================================================================= */
/* 1. Shared 128-Byte Cache-Line-Separated Doorbell ABI                      */
/* ========================================================================= */

#ifndef AWZEAL_DOORBELL_WORDS_DEFINED
#define AWZEAL_DOORBELL_WORDS_DEFINED
typedef struct awzeal_doorbell_words {
    volatile int64_t ready;
    uint8_t          _pad0[56];
    volatile int64_t done;
    uint8_t          _pad1[56];
} awzeal_doorbell_words_t;

static inline uint64_t awzeal_doorbell_pack_task(uint32_t layer_id, uint32_t num_tokens) {
    return (((uint64_t)num_tokens) << 32) | (uint64_t)layer_id;
}

static inline uint32_t awzeal_doorbell_task_layer(uint64_t task) {
    return (uint32_t)(task & 0xFFFFFFFFULL);
}

static inline uint32_t awzeal_doorbell_task_tokens(uint64_t task) {
    return (uint32_t)(task >> 32);
}

static inline int64_t awzeal_flag_load_acquire(const volatile int64_t *p) {
#if defined(_MSC_VER)
    int64_t v = *p;
    _ReadWriteBarrier();
    return v;
#else
    return __atomic_load_n((const int64_t *)p, __ATOMIC_ACQUIRE);
#endif
}

static inline void awzeal_flag_store_release(volatile int64_t *p, int64_t v) {
#if defined(_MSC_VER)
    _ReadWriteBarrier();
    *p = v;
#else
    __atomic_store_n((int64_t *)p, v, __ATOMIC_RELEASE);
#endif
}
#endif /* AWZEAL_DOORBELL_WORDS_DEFINED */

/* ========================================================================= */
/* 2. Zero-SDK dlopen("libcuda.so.1") Stream-Memop Resolution                */
/* ========================================================================= */

typedef int (*awzeal_cu_stream_memop64_fn)(
    void *stream,
    unsigned long long addr,
    unsigned long long value,
    unsigned int flags
);

static constexpr unsigned int AWZEAL_CU_STREAM_WAIT_VALUE_GEQ     = 0x0u;
static constexpr unsigned int AWZEAL_CU_STREAM_WRITE_VALUE_DEFAULT = 0x0u;

struct AwzealCudaMemopApi {
    awzeal_cu_stream_memop64_fn write64 = nullptr;
    awzeal_cu_stream_memop64_fn wait64  = nullptr;
    int resolved = 0;
    int available = 0;
};

static inline AwzealCudaMemopApi &awzeal_memop_api_singleton() {
    static AwzealCudaMemopApi api;
    if (!api.resolved) {
#if defined(_WIN32)
        HMODULE h = ::LoadLibraryA("nvcuda.dll");
        if (h) {
            api.write64 = reinterpret_cast<awzeal_cu_stream_memop64_fn>(::GetProcAddress(h, "cuStreamWriteValue64_v2"));
            if (!api.write64) api.write64 = reinterpret_cast<awzeal_cu_stream_memop64_fn>(::GetProcAddress(h, "cuStreamWriteValue64"));
            api.wait64 = reinterpret_cast<awzeal_cu_stream_memop64_fn>(::GetProcAddress(h, "cuStreamWaitValue64_v2"));
            if (!api.wait64) api.wait64 = reinterpret_cast<awzeal_cu_stream_memop64_fn>(::GetProcAddress(h, "cuStreamWaitValue64"));
        }
#else
        void *h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        if (h) {
            api.write64 = reinterpret_cast<awzeal_cu_stream_memop64_fn>(dlsym(h, "cuStreamWriteValue64_v2"));
            if (!api.write64) api.write64 = reinterpret_cast<awzeal_cu_stream_memop64_fn>(dlsym(h, "cuStreamWriteValue64"));
            api.wait64 = reinterpret_cast<awzeal_cu_stream_memop64_fn>(dlsym(h, "cuStreamWaitValue64_v2"));
            if (!api.wait64) api.wait64 = reinterpret_cast<awzeal_cu_stream_memop64_fn>(dlsym(h, "cuStreamWaitValue64"));
        }
#endif
        api.available = (api.write64 != nullptr && api.wait64 != nullptr) ? 1 : 0;
        api.resolved = 1;
    }
    return api;
}

static inline int awzeal_gpu_sync_flag_env_enabled() {
    const char *env = getenv("AWZEAL_CPU_MOE_FLAG_SYNC");
    if (env && strcmp(env, "0") == 0) return 0;
    return 1;
}

/* Functional startup probe on a scratch mapped-pinned 64-bit word:
 * enqueues WRITE(7) + WAIT(>=7) + cudaStreamSynchronize(stream) and checks *word == 7. */
static inline int awzeal_gpu_sync_probe_memops(cudaStream_t stream) {
    if (!awzeal_gpu_sync_flag_env_enabled()) return 0;
    AwzealCudaMemopApi &api = awzeal_memop_api_singleton();
    if (!api.available) return 0;

    void *host_scratch = nullptr;
    void *dev_scratch  = nullptr;
    if (cudaHostAlloc(&host_scratch, sizeof(int64_t), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    if (cudaHostGetDevicePointer(&dev_scratch, host_scratch, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaFreeHost(host_scratch);
        return 0;
    }
    *static_cast<volatile int64_t *>(host_scratch) = 0;

    const unsigned long long addr = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(dev_scratch));
    int rc_w = api.write64(reinterpret_cast<void *>(stream), addr, 7ULL, AWZEAL_CU_STREAM_WRITE_VALUE_DEFAULT);
    int rc_r = (rc_w == 0)
        ? api.wait64(reinterpret_cast<void *>(stream), addr, 7ULL, AWZEAL_CU_STREAM_WAIT_VALUE_GEQ)
        : -1;
    cudaError_t sync_rc = cudaStreamSynchronize(stream);
    const int64_t observed = awzeal_flag_load_acquire(static_cast<const volatile int64_t *>(host_scratch));

    (void)cudaFreeHost(host_scratch);
    return (rc_w == 0 && rc_r == 0 && sync_rc == cudaSuccess && observed == 7) ? 1 : 0;
}

/* ========================================================================= */
/* 3. AwzealGpuDoorbell Struct + Stream Memop & Zero-SM-Spin Fallback Path   */
/* ========================================================================= */

struct AwzealGpuDoorbell;

typedef struct AwzealFallbackSubmitArg {
    struct AwzealGpuDoorbell *db;
    uint64_t                  task;
} AwzealFallbackSubmitArg;

typedef struct AwzealGpuDoorbell {
    awzeal_doorbell_words_t *host_words;
    awzeal_doorbell_words_t *dev_words;
    int32_t                 *d_has_cpu;
    int                      memops_available;
    int                      use_fallback;
    int                      initialized;
    uint64_t                 memop_submits;
    uint64_t                 fallback_submits;
    AwzealFallbackSubmitArg  fallback_slots[64];
    uint32_t                 fallback_cursor;
} AwzealGpuDoorbell;

static inline void awzeal_gpu_sync_host_relax() {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(_WIN32)
    YieldProcessor();
#endif
}

static inline void CUDART_CB awzeal_doorbell_fallback_submit_cb(void *user_data) {
    AwzealFallbackSubmitArg *arg = static_cast<AwzealFallbackSubmitArg *>(user_data);
    if (!arg || !arg->db || !arg->db->host_words) return;
    /* Reset done BEFORE raising ready so completion for this step is never clobbered. */
    awzeal_flag_store_release(&arg->db->host_words->done, 0);
    awzeal_flag_store_release(&arg->db->host_words->ready, static_cast<int64_t>(arg->task));
}

static inline void CUDART_CB awzeal_doorbell_fallback_wait_cb(void *user_data) {
    AwzealGpuDoorbell *db = static_cast<AwzealGpuDoorbell *>(user_data);
    if (!db || !db->host_words) return;
    /* Zero-SM-spin fallback wait on the CUDA callback thread (laptop power safe). */
    int spins = 0;
    while (awzeal_flag_load_acquire(&db->host_words->done) < 1) {
        if (spins < 4096) {
            awzeal_gpu_sync_host_relax();
            spins++;
        } else {
#if defined(_WIN32)
            ::SwitchToThread();
#else
            sched_yield();
#endif
        }
    }
}

static inline cudaError_t awzeal_gpu_doorbell_init(
    AwzealGpuDoorbell *db,
    cudaStream_t probe_stream,
    int force_fallback
) {
    if (!db) return cudaErrorInvalidValue;
    memset(db, 0, sizeof(*db));

    void *host_blk = nullptr;
    void *dev_blk  = nullptr;
    cudaError_t rc = cudaHostAlloc(&host_blk, sizeof(awzeal_doorbell_words_t),
                                   cudaHostAllocPortable | cudaHostAllocMapped);
    if (rc != cudaSuccess) return rc;
    memset(host_blk, 0, sizeof(awzeal_doorbell_words_t));

    rc = cudaHostGetDevicePointer(&dev_blk, host_blk, 0);
    if (rc != cudaSuccess) {
        (void)cudaFreeHost(host_blk);
        return rc;
    }

    int32_t *d_has_cpu = nullptr;
    rc = cudaMalloc(reinterpret_cast<void **>(&d_has_cpu), sizeof(int32_t));
    if (rc != cudaSuccess) {
        (void)cudaFreeHost(host_blk);
        return rc;
    }
    rc = cudaMemset(d_has_cpu, 0, sizeof(int32_t));
    if (rc != cudaSuccess) {
        (void)cudaFree(d_has_cpu);
        (void)cudaFreeHost(host_blk);
        return rc;
    }

    db->host_words = static_cast<awzeal_doorbell_words_t *>(host_blk);
    db->dev_words  = static_cast<awzeal_doorbell_words_t *>(dev_blk);
    db->d_has_cpu  = d_has_cpu;
    db->memops_available = awzeal_gpu_sync_probe_memops(probe_stream);
    db->use_fallback     = (force_fallback || !db->memops_available) ? 1 : 0;
    db->initialized      = 1;
    return cudaSuccess;
}

static inline void awzeal_gpu_doorbell_destroy(AwzealGpuDoorbell *db) {
    if (!db || !db->initialized) return;
    if (db->d_has_cpu)  (void)cudaFree(db->d_has_cpu);
    if (db->host_words) (void)cudaFreeHost(db->host_words);
    memset(db, 0, sizeof(*db));
}

static inline unsigned long long awzeal_gpu_doorbell_ready_dev_addr(const AwzealGpuDoorbell *db) {
    return static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(&db->dev_words->ready));
}

static inline unsigned long long awzeal_gpu_doorbell_done_dev_addr(const AwzealGpuDoorbell *db) {
    return static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(&db->dev_words->done));
}

/* Enqueue GPU -> CPU doorbell submit on `stream` (CUDA-graph-capturable). */
static inline cudaError_t awzeal_gpu_doorbell_submit(
    AwzealGpuDoorbell *db,
    cudaStream_t stream,
    uint64_t task
) {
    if (!db || !db->initialized || task == 0ULL) return cudaErrorInvalidValue;
    if (db->memops_available && !db->use_fallback) {
        AwzealCudaMemopApi &api = awzeal_memop_api_singleton();
        int r0 = api.write64(reinterpret_cast<void *>(stream),
                             awzeal_gpu_doorbell_done_dev_addr(db), 0ULL,
                             AWZEAL_CU_STREAM_WRITE_VALUE_DEFAULT);
        int r1 = (r0 == 0)
            ? api.write64(reinterpret_cast<void *>(stream),
                          awzeal_gpu_doorbell_ready_dev_addr(db), task,
                          AWZEAL_CU_STREAM_WRITE_VALUE_DEFAULT)
            : r0;
        if (r0 == 0 && r1 == 0) {
            db->memop_submits++;
            return cudaSuccess;
        }
        /* Degrade cleanly to fallback if driver rejected capture-time memop. */
        db->use_fallback = 1;
    }
    AwzealFallbackSubmitArg *slot = &db->fallback_slots[db->fallback_cursor++ & 63u];
    slot->db   = db;
    slot->task = task;
    db->fallback_submits++;
    return cudaLaunchHostFunc(stream, awzeal_doorbell_fallback_submit_cb, slot);
}

/* Enqueue CPU -> GPU front-end wait on `stream` (0 SM spin; CUDA-graph-capturable). */
static inline cudaError_t awzeal_gpu_doorbell_wait(
    AwzealGpuDoorbell *db,
    cudaStream_t stream
) {
    if (!db || !db->initialized) return cudaErrorInvalidValue;
    if (db->memops_available && !db->use_fallback) {
        AwzealCudaMemopApi &api = awzeal_memop_api_singleton();
        int r = api.wait64(reinterpret_cast<void *>(stream),
                           awzeal_gpu_doorbell_done_dev_addr(db), 1ULL,
                           AWZEAL_CU_STREAM_WAIT_VALUE_GEQ);
        if (r == 0) return cudaSuccess;
        db->use_fallback = 1;
    }
    return cudaLaunchHostFunc(stream, awzeal_doorbell_fallback_wait_cb, db);
}

static inline uint64_t awzeal_gpu_doorbell_cpu_poll(AwzealGpuDoorbell *db) {
    if (!db || !db->host_words) return 0ULL;
    int64_t t = awzeal_flag_load_acquire(&db->host_words->ready);
    if (t == 0) return 0ULL;
    awzeal_flag_store_release(&db->host_words->ready, 0);
    return static_cast<uint64_t>(t);
}

static inline void awzeal_gpu_doorbell_cpu_done(AwzealGpuDoorbell *db) {
    if (!db || !db->host_words) return;
    awzeal_flag_store_release(&db->host_words->done, 1);
}

/* ========================================================================= */
/* 4. Conditional Zero-CPU-Wake Publish & Combine Kernels (F32 & BF16)       */
/* ========================================================================= */

static __device__ __forceinline__ float awzeal_dev_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

static __device__ __forceinline__ uint16_t awzeal_dev_f32_to_bf16(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

/* Conditional publish (float32 activations):
 *   - Scans ids[0..n_ids-1] in parallel.
 *   - If zero routes overflow to CPU (GPU cache hit): writes *has_cpu=0, *done=1,
 *     __threadfence_system(), and returns WITHOUT touching *ready (0 us CPU wake!).
 *   - Otherwise copies x/ids/w into mapped pinned IO, fences system memory, and
 *     rings *done=0 -> *ready=task. */
__global__ static void k_awzeal_publish_cpu_moe_f32(
    const float * __restrict__ x,
    const int32_t * __restrict__ ids,
    const float * __restrict__ w,
    int64_t n_x,
    int64_t n_ids,
    float * __restrict__ io_x,
    int32_t * __restrict__ io_ids,
    float * __restrict__ io_w,
    volatile int64_t *ready,
    volatile int64_t *done,
    int64_t task,
    int32_t *has_cpu
) {
    __shared__ int s_any;
    if (threadIdx.x == 0) s_any = 0;
    __syncthreads();
    for (int64_t i = threadIdx.x; i < n_ids; i += blockDim.x) {
        if (ids[i] >= 0) s_any = 1;
    }
    __syncthreads();
    if (!s_any) {
        if (threadIdx.x == 0) {
            *has_cpu = 0;
            *done = 1;
            __threadfence_system();
        }
        return;
    }

    const bool vec = (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(io_x)) & 15u) == 0u) && ((n_x & 3) == 0);
    if (vec) {
        for (int64_t i = threadIdx.x; i < (n_x >> 2); i += blockDim.x) {
            reinterpret_cast<float4 *>(io_x)[i] = reinterpret_cast<const float4 *>(x)[i];
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_x; i += blockDim.x) {
            io_x[i] = x[i];
        }
    }
    for (int64_t i = threadIdx.x; i < n_ids; i += blockDim.x) {
        io_ids[i] = ids[i];
        io_w[i]   = w[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *has_cpu = 1;
        *done = 0;
        __threadfence_system();
        *ready = task;
        __threadfence_system();
    }
}

/* Conditional publish (bfloat16 activations). */
__global__ static void k_awzeal_publish_cpu_moe_bf16(
    const uint16_t * __restrict__ x,
    const int32_t * __restrict__ ids,
    const float * __restrict__ w,
    int64_t n_x,
    int64_t n_ids,
    uint16_t * __restrict__ io_x,
    int32_t * __restrict__ io_ids,
    float * __restrict__ io_w,
    volatile int64_t *ready,
    volatile int64_t *done,
    int64_t task,
    int32_t *has_cpu
) {
    __shared__ int s_any;
    if (threadIdx.x == 0) s_any = 0;
    __syncthreads();
    for (int64_t i = threadIdx.x; i < n_ids; i += blockDim.x) {
        if (ids[i] >= 0) s_any = 1;
    }
    __syncthreads();
    if (!s_any) {
        if (threadIdx.x == 0) {
            *has_cpu = 0;
            *done = 1;
            __threadfence_system();
        }
        return;
    }

    const bool vec = (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(io_x)) & 15u) == 0u) && ((n_x & 7) == 0);
    if (vec) {
        for (int64_t i = threadIdx.x; i < (n_x >> 3); i += blockDim.x) {
            reinterpret_cast<uint4 *>(io_x)[i] = reinterpret_cast<const uint4 *>(x)[i];
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_x; i += blockDim.x) {
            io_x[i] = x[i];
        }
    }
    for (int64_t i = threadIdx.x; i < n_ids; i += blockDim.x) {
        io_ids[i] = ids[i];
        io_w[i]   = w[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *has_cpu = 1;
        *done = 0;
        __threadfence_system();
        *ready = task;
        __threadfence_system();
    }
}

/* Combine CPU partial sum back into GPU MoE output (float32).
 * `io_y` is volatile so CUDA graph replays always read fresh host writes. */
__global__ static void k_awzeal_combine_cpu_moe_f32(
    float * __restrict__ out,
    const volatile float *io_y,
    const int32_t * __restrict__ has_cpu,
    int64_t n,
    int accumulate
) {
    const int on = (*has_cpu != 0);
    if (accumulate && !on) return;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float v = accumulate ? out[i] : 0.0f;
        if (on) v += io_y[i];
        out[i] = v;
    }
}

/* Combine CPU partial sum back into GPU MoE output (bfloat16). */
__global__ static void k_awzeal_combine_cpu_moe_bf16(
    uint16_t * __restrict__ out,
    const volatile uint16_t *io_y,
    const int32_t * __restrict__ has_cpu,
    int64_t n,
    int accumulate
) {
    const int on = (*has_cpu != 0);
    if (accumulate && !on) return;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float v = accumulate ? awzeal_dev_bf16_to_f32(out[i]) : 0.0f;
        if (on) v += awzeal_dev_bf16_to_f32(io_y[i]);
        out[i] = awzeal_dev_f32_to_bf16(v);
    }
}

static inline cudaError_t awzeal_launch_publish_f32(
    cudaStream_t stream,
    const AwzealGpuDoorbell *db,
    const float *d_x,
    const int32_t *d_cpu_ids,
    const float *d_w,
    int64_t n_x,
    int64_t n_ids,
    float *dev_io_x,
    int32_t *dev_io_ids,
    float *dev_io_w,
    uint64_t task
) {
    k_awzeal_publish_cpu_moe_f32<<<1, 256, 0, stream>>>(
        d_x, d_cpu_ids, d_w, n_x, n_ids,
        dev_io_x, dev_io_ids, dev_io_w,
        &db->dev_words->ready, &db->dev_words->done,
        static_cast<int64_t>(task), db->d_has_cpu
    );
    return cudaGetLastError();
}

static inline cudaError_t awzeal_launch_publish_bf16(
    cudaStream_t stream,
    const AwzealGpuDoorbell *db,
    const uint16_t *d_x,
    const int32_t *d_cpu_ids,
    const float *d_w,
    int64_t n_x,
    int64_t n_ids,
    uint16_t *dev_io_x,
    int32_t *dev_io_ids,
    float *dev_io_w,
    uint64_t task
) {
    k_awzeal_publish_cpu_moe_bf16<<<1, 256, 0, stream>>>(
        d_x, d_cpu_ids, d_w, n_x, n_ids,
        dev_io_x, dev_io_ids, dev_io_w,
        &db->dev_words->ready, &db->dev_words->done,
        static_cast<int64_t>(task), db->d_has_cpu
    );
    return cudaGetLastError();
}

static inline cudaError_t awzeal_launch_combine_f32(
    cudaStream_t stream,
    const AwzealGpuDoorbell *db,
    float *d_out,
    const float *dev_io_y,
    int64_t n,
    int accumulate
) {
    if (n <= 0) return cudaSuccess;
    unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
    if (blocks > 1024u) blocks = 1024u;
    k_awzeal_combine_cpu_moe_f32<<<blocks, 256, 0, stream>>>(
        d_out, dev_io_y, db->d_has_cpu, n, accumulate
    );
    return cudaGetLastError();
}

static inline cudaError_t awzeal_launch_combine_bf16(
    cudaStream_t stream,
    const AwzealGpuDoorbell *db,
    uint16_t *d_out,
    const uint16_t *dev_io_y,
    int64_t n,
    int accumulate
) {
    if (n <= 0) return cudaSuccess;
    unsigned int blocks = static_cast<unsigned int>((n + 255) / 256);
    if (blocks > 1024u) blocks = 1024u;
    k_awzeal_combine_cpu_moe_bf16<<<blocks, 256, 0, stream>>>(
        d_out, dev_io_y, db->d_has_cpu, n, accumulate
    );
    return cudaGetLastError();
}

/* ========================================================================= */
/* 5. WSL LockedFetch Staging Safe Path (OS-Locked Unpinned Host Banks)      */
/* ========================================================================= */

typedef struct AwzealLockedFetchMeta {
    volatile int64_t count;
    int32_t          rows[1]; /* flexible tail: max_rows entries */
} AwzealLockedFetchMeta;

__global__ static void k_awzeal_locked_fetch_publish(
    const int64_t * __restrict__ d_num_indices,
    const int32_t * __restrict__ d_src_indices,
    int max_rows,
    volatile int64_t *meta_count,
    int32_t * __restrict__ meta_rows,
    volatile int64_t *ready,
    volatile int64_t *done,
    int64_t task
) {
    int64_t n = *d_num_indices;
    if (n < 0) n = 0;
    if (n > max_rows) n = max_rows;

    if (n == 0) {
        if (threadIdx.x == 0) {
            *meta_count = 0;
            *done = 1;
            __threadfence_system();
        }
        return;
    }

    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        meta_rows[i] = d_src_indices[i];
    }
    if (threadIdx.x == 0) *meta_count = n;
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *done = 0;
        __threadfence_system();
        *ready = task;
        __threadfence_system();
    }
}

typedef struct AwzealLockedFetchChannel {
    AwzealGpuDoorbell       db;
    AwzealLockedFetchMeta  *host_meta;
    AwzealLockedFetchMeta  *dev_meta;
    int                     max_rows;
    int                     initialized;
} AwzealLockedFetchChannel;

static inline cudaError_t awzeal_locked_fetch_init(
    AwzealLockedFetchChannel *ch,
    int max_rows,
    cudaStream_t probe_stream,
    int force_fallback
) {
    if (!ch || max_rows <= 0) return cudaErrorInvalidValue;
    memset(ch, 0, sizeof(*ch));

    cudaError_t rc = awzeal_gpu_doorbell_init(&ch->db, probe_stream, force_fallback);
    if (rc != cudaSuccess) return rc;

    size_t meta_bytes = sizeof(int64_t) + static_cast<size_t>(max_rows) * sizeof(int32_t);
    meta_bytes = (meta_bytes + 63ULL) & ~63ULL;
    void *h_meta = nullptr;
    void *d_meta = nullptr;
    rc = cudaHostAlloc(&h_meta, meta_bytes, cudaHostAllocPortable | cudaHostAllocMapped);
    if (rc != cudaSuccess) {
        awzeal_gpu_doorbell_destroy(&ch->db);
        return rc;
    }
    memset(h_meta, 0, meta_bytes);
    rc = cudaHostGetDevicePointer(&d_meta, h_meta, 0);
    if (rc != cudaSuccess) {
        (void)cudaFreeHost(h_meta);
        awzeal_gpu_doorbell_destroy(&ch->db);
        return rc;
    }

    ch->host_meta   = static_cast<AwzealLockedFetchMeta *>(h_meta);
    ch->dev_meta    = static_cast<AwzealLockedFetchMeta *>(d_meta);
    ch->max_rows    = max_rows;
    ch->initialized = 1;
    return cudaSuccess;
}

static inline void awzeal_locked_fetch_destroy(AwzealLockedFetchChannel *ch) {
    if (!ch || !ch->initialized) return;
    if (ch->host_meta) (void)cudaFreeHost(ch->host_meta);
    awzeal_gpu_doorbell_destroy(&ch->db);
    memset(ch, 0, sizeof(*ch));
}

/* Publish fetch list to host staging copier and wait on `stream` (graph-safe). */
static inline cudaError_t awzeal_locked_fetch_publish_and_wait(
    AwzealLockedFetchChannel *ch,
    cudaStream_t stream,
    uint32_t layer_id,
    const int64_t *d_num_indices,
    const int32_t *d_src_indices
) {
    if (!ch || !ch->initialized) return cudaErrorInvalidValue;
    const int64_t task = static_cast<int64_t>(awzeal_doorbell_pack_task(layer_id, 1u));
    k_awzeal_locked_fetch_publish<<<1, 256, 0, stream>>>(
        d_num_indices, d_src_indices, ch->max_rows,
        &ch->dev_meta->count, ch->dev_meta->rows,
        &ch->db.dev_words->ready, &ch->db.dev_words->done,
        task
    );
    cudaError_t rc = cudaGetLastError();
    if (rc != cudaSuccess) return rc;
    return awzeal_gpu_doorbell_wait(&ch->db, stream);
}

/* Host-side servicing helper: copies requested rows from unpinned OS-locked host
 * buffer `src_unpinned` into pinned staging buffer `dst_pinned_staging` and completes
 * the doorbell. Returns number of rows staged (or -1 if no doorbell pending). */
static inline int64_t awzeal_locked_fetch_host_service_once(
    AwzealLockedFetchChannel *ch,
    const uint8_t *src_unpinned,
    uint8_t *dst_pinned_staging,
    size_t row_bytes
) {
    if (!ch || !ch->initialized) return -1;
    uint64_t task = awzeal_gpu_doorbell_cpu_poll(&ch->db);
    if (task == 0ULL) return -1;

    int64_t n = awzeal_flag_load_acquire(&ch->host_meta->count);
    if (n < 0) n = 0;
    if (n > ch->max_rows) n = ch->max_rows;
    for (int64_t i = 0; i < n; i++) {
        int32_t row = ch->host_meta->rows[i];
        if (row >= 0) {
            memcpy(dst_pinned_staging + static_cast<size_t>(i) * row_bytes,
                   src_unpinned + static_cast<size_t>(row) * row_bytes,
                   row_bytes);
        }
    }
    awzeal_gpu_doorbell_cpu_done(&ch->db);
    return n;
}

/* ========================================================================= */
/* 6. Device-Side q* Stochastic-Rounding Hybrid MoE LRU Split Kernel         */
/* ========================================================================= */

#define AWZEAL_HYBRID_MAX_EXPERTS 512

static __device__ __forceinline__ uint16_t awzeal_dev_qstar_prng_u16(
    uint64_t seed, uint64_t step, uint32_t layer_id
) {
    uint64_t x = seed ^ (step * 0x9E3779B97F4A7C15ULL) ^ (static_cast<uint64_t>(layer_id) * 0xBF58476D1CE4E5B9ULL);
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return static_cast<uint16_t>(x >> 48);
}

/*
 * Pure-CUDA single-block hybrid LRU split kernel (CUDA-graph-safe, zero Triton):
 *   - round_mode: 0 = stochastic (default), 1 = min-wait, 2 = prefer-fetch
 *   - by_recency: 1 = prioritize recurring misses via expert_recency (default), 0 = lowest expert id
 *   - clamp_gpu_slots: 1 = write 0 instead of -1 in expert_ids for CPU routes (with gpu_w = 0.0f)
 *
 * Outputs:
 *   - expert_ids[0..num_active-1] rewritten in place to GPU cache slot (or -1 / 0 for CPU routes)
 *   - gpu_w[0..num_active-1]      router weight for GPU routes, 0.0f for CPU routes
 *   - cpu_ids[0..num_active-1]    original expert id for CPU overflow routes, -1 for GPU routes
 *   - evict_slots[0..num_fetch-1] destination cache slots for PCIe copy_missing
 *   - src_indices[0..num_fetch-1] layer-local expert ids to copy over PCIe
 *   - num_indices[0]              capped fetch count (num_fetch)
 *   - num_missing_full[0]         pre-cap unique miss count
 */
__global__ static void k_awzeal_moe_hybrid_split(
    int32_t * __restrict__ expert_ids,        /* [num_active] in: expert ids, out: GPU slots */
    int32_t * __restrict__ slot_for_id,       /* [num_layers * num_experts] */
    int32_t * __restrict__ id_of_slot,        /* [cache_size] */
    int64_t * __restrict__ usage,             /* [cache_size] */
    int64_t * __restrict__ step_ptr,          /* [1] monotonic step counter */
    int64_t * __restrict__ expert_recency,    /* [num_layers * num_experts] */
    const float * __restrict__ weights,       /* [num_active] */
    int32_t * __restrict__ evict_slots,       /* [<= num_experts] */
    int32_t * __restrict__ src_indices,       /* [<= num_experts] */
    int64_t * __restrict__ num_indices,       /* [1] */
    int64_t * __restrict__ num_missing_full,  /* [1] */
    int32_t * __restrict__ cpu_ids,           /* [num_active] */
    float   * __restrict__ gpu_w,             /* [num_active] */
    int layer_id,
    int num_active,
    int num_experts,
    int cache_size,
    int fetch_cap,
    uint32_t fetch_frac_q16,
    int round_mode,
    int by_recency,
    int clamp_gpu_slots,
    uint64_t seed
) {
    __shared__ int     s_active[AWZEAL_HYBRID_MAX_EXPERTS];
    __shared__ uint8_t s_missing[AWZEAL_HYBRID_MAX_EXPERTS];
    __shared__ int64_t s_step;
    __shared__ int     s_num_hits;
    __shared__ int     s_num_missing;
    __shared__ int     s_num_fetch;
    __shared__ int64_t s_best_u[256];
    __shared__ int32_t s_best_s[256];

    const int tid = threadIdx.x;
    const int base = layer_id * num_experts;

    for (int e = tid; e < num_experts; e += blockDim.x) {
        s_active[e] = 0;
        s_missing[e] = 0;
    }
    if (tid == 0) {
        int64_t st = *step_ptr + 1;
        *step_ptr = st;
        s_step = st;
        s_num_hits = 0;
        s_num_missing = 0;
        s_num_fetch = 0;
    }
    __syncthreads();

    /* Phase 1: mark active experts (racecheck-clean atomic mark) */
    for (int a = tid; a < num_active; a += blockDim.x) {
        int e = expert_ids[a];
        if (e >= 0 && e < num_experts) atomicExch(&s_active[e], 1);
    }
    __syncthreads();

    /* Classify active experts as hit vs missing & stamp hit LRU usage */
    const int64_t step = s_step;
    int local_hits = 0;
    int local_miss = 0;
    for (int e = tid; e < num_experts; e += blockDim.x) {
        if (s_active[e]) {
            int32_t sl = slot_for_id[base + e];
            if (sl >= 0) {
                usage[sl] = step;
                local_hits++;
            } else {
                s_missing[e] = 1;
                local_miss++;
            }
        }
    }
    if (local_hits) atomicAdd(&s_num_hits, local_hits);
    if (local_miss) atomicAdd(&s_num_missing, local_miss);
    __syncthreads();

    /* Compute q* capped fetch count (stochastic rounding default) */
    if (tid == 0) {
        const int nm = s_num_missing;
        const int nh = s_num_hits;
        int raw_fetch = 0;
        if (nm > 0) {
            if (fetch_frac_q16 == 0u) {
                raw_fetch = 0;
            } else if (fetch_frac_q16 >= 65536u) {
                raw_fetch = nm;
            } else {
                uint64_t prod = static_cast<uint64_t>(nm) * static_cast<uint64_t>(fetch_frac_q16);
                int lo = static_cast<int>(prod >> 16);
                uint32_t rem = static_cast<uint32_t>(prod & 0xFFFFu);
                if (round_mode == 0) {
                    uint16_t u16 = awzeal_dev_qstar_prng_u16(seed, static_cast<uint64_t>(step), static_cast<uint32_t>(layer_id));
                    raw_fetch = lo + ((static_cast<uint32_t>(u16) < rem) ? 1 : 0);
                } else if (round_mode == 2) {
                    raw_fetch = static_cast<int>((prod + 0xFFFFULL) >> 16);
                } else {
                    uint64_t inv = 65536ULL - static_cast<uint64_t>(fetch_frac_q16);
                    uint64_t p_lo = static_cast<uint64_t>(lo) * inv;
                    uint64_t c_lo = static_cast<uint64_t>(nm - lo) * static_cast<uint64_t>(fetch_frac_q16);
                    uint64_t cost_lo = p_lo > c_lo ? p_lo : c_lo;
                    int hi = (lo + 1 < nm) ? (lo + 1) : nm;
                    uint64_t p_hi = static_cast<uint64_t>(hi) * inv;
                    uint64_t c_hi = static_cast<uint64_t>(nm - hi) * static_cast<uint64_t>(fetch_frac_q16);
                    uint64_t cost_hi = p_hi > c_hi ? p_hi : c_hi;
                    raw_fetch = (cost_lo <= cost_hi) ? lo : hi;
                }
            }
        }
        int cap = nm;
        if (fetch_cap >= 0 && fetch_cap < cap) cap = fetch_cap;
        int free_slots = cache_size - nh;
        if (free_slots < 0) free_slots = 0;
        int nf = raw_fetch < cap ? raw_fetch : cap;
        if (nf > free_slots) nf = free_slots;
        s_num_fetch = nf;
        *num_missing_full = static_cast<int64_t>(nm);
        *num_indices = static_cast<int64_t>(nf);
    }
    __syncthreads();

    /* Phase 2: evict LRU victims for s_num_fetch missing experts (BY_RECENCY priority) */
    const int nf = s_num_fetch;
    for (int f = 0; f < nf; f++) {
        /* Parallel argmin over usage[0..cache_size-1] (ties -> lowest slot) */
        int64_t my_u = 0x7FFFFFFFFFFFFFFFLL;
        int32_t my_s = 0x7FFFFFFF;
        for (int s = tid; s < cache_size; s += blockDim.x) {
            int64_t u = usage[s];
            if (u < my_u || (u == my_u && s < my_s)) {
                my_u = u;
                my_s = s;
            }
        }
        s_best_u[tid] = my_u;
        s_best_s[tid] = my_s;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                int64_t ou = s_best_u[tid + stride];
                int32_t os = s_best_s[tid + stride];
                if (ou < s_best_u[tid] || (ou == s_best_u[tid] && os < s_best_s[tid])) {
                    s_best_u[tid] = ou;
                    s_best_s[tid] = os;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int32_t victim = s_best_s[0];
            int32_t old_id = id_of_slot[victim];
            if (old_id >= 0) slot_for_id[old_id] = -1;

            /* Pick highest-priority missing expert */
            int chosen_e = -1;
            int64_t best_rec = -1;
            for (int e = 0; e < num_experts; e++) {
                if (!s_missing[e]) continue;
                if (!by_recency) {
                    chosen_e = e;
                    break;
                }
                int64_t rec = expert_recency[base + e];
                if (chosen_e < 0 || rec > best_rec) {
                    best_rec = rec;
                    chosen_e = e;
                }
            }
            if (chosen_e >= 0) {
                s_missing[chosen_e] = 0;
                id_of_slot[victim] = base + chosen_e;
                slot_for_id[base + chosen_e] = victim;
                usage[victim] = step;
                evict_slots[f] = victim;
                src_indices[f] = chosen_e;
            }
        }
        __syncthreads();
    }

    /* Phase 3: rewrite routes into disjoint GPU slots vs CPU overflow ids */
    for (int a = tid; a < num_active; a += blockDim.x) {
        int32_t orig_e = expert_ids[a];
        int32_t sl = (orig_e >= 0 && orig_e < num_experts) ? slot_for_id[base + orig_e] : -1;
        if (sl >= 0) {
            expert_ids[a] = sl;
            gpu_w[a]      = weights[a];
            cpu_ids[a]    = -1;
        } else {
            expert_ids[a] = clamp_gpu_slots ? 0 : -1;
            gpu_w[a]      = 0.0f;
            cpu_ids[a]    = orig_e;
        }
    }

    /* Phase 4: bump recency for ALL active experts (including CPU misses) */
    if (by_recency) {
        for (int e = tid; e < num_experts; e += blockDim.x) {
            if (s_active[e]) expert_recency[base + e] = step;
        }
    }
}

static inline cudaError_t awzeal_launch_moe_hybrid_split(
    cudaStream_t stream,
    int32_t *expert_ids,
    int32_t *slot_for_id,
    int32_t *id_of_slot,
    int64_t *usage,
    int64_t *step_ptr,
    int64_t *expert_recency,
    const float *weights,
    int32_t *evict_slots,
    int32_t *src_indices,
    int64_t *num_indices,
    int64_t *num_missing_full,
    int32_t *cpu_ids,
    float   *gpu_w,
    int layer_id,
    int num_active,
    int num_experts,
    int cache_size,
    int fetch_cap,
    uint32_t fetch_frac_q16,
    int round_mode,
    int by_recency,
    int clamp_gpu_slots,
    uint64_t seed
) {
    if (num_experts <= 0 || num_experts > AWZEAL_HYBRID_MAX_EXPERTS) return cudaErrorInvalidValue;
    k_awzeal_moe_hybrid_split<<<1, 256, 0, stream>>>(
        expert_ids, slot_for_id, id_of_slot, usage, step_ptr, expert_recency,
        weights, evict_slots, src_indices, num_indices, num_missing_full,
        cpu_ids, gpu_w, layer_id, num_active, num_experts, cache_size,
        fetch_cap, fetch_frac_q16, round_mode, by_recency, clamp_gpu_slots, seed
    );
    return cudaGetLastError();
}
