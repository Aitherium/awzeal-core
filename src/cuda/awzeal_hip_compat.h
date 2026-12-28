/*
 * SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 * awzeal_hip_compat.h — Zero-overhead CUDA <-> AMD ROCm/HIP runtime compatibility layer for awzeal.
 *
 * On NVIDIA CUDA builds (nvcc), this header simply includes <cuda_runtime.h> and <cuda_fp16.h>
 * with zero codegen or ABI changes.
 *
 * On AMD ROCm/HIP builds (hipcc, __HIP_PLATFORM_AMD__), it maps:
 *   - CUDA runtime types, constants, streams, events, memory, and CUDA Graphs -> HIP equivalents
 *   - C++ typed-pointer template overloads for hipMalloc / hipHostMalloc / hipHostGetDevicePointer / hipFuncSetAttribute
 *   - Both 3-arg CUDA 12 and 5-arg legacy cudaGraphInstantiate -> hipGraphInstantiate
 *   - Unified-memory-aware cudaMemGetInfo for AMD APUs (e.g. Strix Halo gfx1151, 4 GiB carveout + 96 GB GTT)
 *   - Wave32 warp shuffle/ballot intrinsics for RDNA 3 / 3.5 (gfx11xx, warpSize == 32) + AWZEAL_SHFL_XOR
 *   - Portable __dp4a (__builtin_amdgcn_sudot4 on RDNA 3/3.5/4) and __nanosleep (__builtin_amdgcn_s_sleep)
 */
#ifndef AWZEAL_HIP_COMPAT_H
#define AWZEAL_HIP_COMPAT_H

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __linux__
#include <dirent.h>
#endif

/* ---- Runtime types & error codes ---- */
#define cudaError_t                         hipError_t
#define cudaSuccess                         hipSuccess
#define cudaErrorNotReady                   hipErrorNotReady
#define cudaErrorInvalidValue               hipErrorInvalidValue
#define cudaStream_t                        hipStream_t
#define cudaEvent_t                         hipEvent_t
#define cudaGraph_t                         hipGraph_t
#define cudaGraphExec_t                     hipGraphExec_t
#define cudaDeviceProp                      hipDeviceProp_t

/* ---- Memcpy / stream / event / host alloc flags ---- */
#define cudaMemcpyHostToDevice              hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost              hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice            hipMemcpyDeviceToDevice
#define cudaStreamNonBlocking               hipStreamNonBlocking
#define cudaEventDisableTiming              hipEventDisableTiming
#define cudaHostAllocDefault                hipHostMallocDefault
#define cudaHostAllocMapped                 hipHostMallocMapped
#define cudaMemAttachGlobal                 hipMemAttachGlobal
#define cudaStreamCaptureModeThreadLocal    hipStreamCaptureModeThreadLocal
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize

/* ---- Typed-pointer C++ wrappers matching CUDA runtime templates ---- */
template <typename T>
static inline hipError_t awzeal_hip_malloc(T **devPtr, size_t size) {
    return hipMalloc(reinterpret_cast<void **>(devPtr), size);
}
template <typename T>
static inline hipError_t awzeal_hip_malloc_managed(T **devPtr, size_t size, unsigned int flags = hipMemAttachGlobal) {
    return hipMallocManaged(reinterpret_cast<void **>(devPtr), size, flags);
}
template <typename T>
static inline hipError_t awzeal_hip_host_alloc(T **ptr, size_t size, unsigned int flags = hipHostMallocDefault) {
    return hipHostMalloc(reinterpret_cast<void **>(ptr), size, flags);
}
template <typename T>
static inline hipError_t awzeal_hip_host_get_device_pointer(T **devPtr, void *hstPtr, unsigned int flags = 0) {
    return hipHostGetDevicePointer(reinterpret_cast<void **>(devPtr), hstPtr, flags);
}
template <typename T>
static inline hipError_t awzeal_hip_func_set_attribute(T *func, hipFuncAttribute attr, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void *>(func), attr, value);
}

/* ---- Runtime API functions ---- */
#define cudaMalloc                          awzeal_hip_malloc
#define cudaMallocManaged                   awzeal_hip_malloc_managed
#define cudaFree                            hipFree
#define cudaHostAlloc                       awzeal_hip_host_alloc
#define cudaFreeHost                        hipHostFree
#define cudaHostGetDevicePointer            awzeal_hip_host_get_device_pointer
#define cudaMemcpy                          hipMemcpy
#define cudaMemcpyAsync                     hipMemcpyAsync
#define cudaMemset                          hipMemset
#define cudaMemsetAsync                     hipMemsetAsync
#define cudaStreamCreate                    hipStreamCreate
#define cudaStreamCreateWithFlags           hipStreamCreateWithFlags
#define cudaStreamDestroy                   hipStreamDestroy
#define cudaStreamSynchronize               hipStreamSynchronize
#define cudaDeviceSynchronize               hipDeviceSynchronize
#define cudaEventCreateWithFlags            hipEventCreateWithFlags
#define cudaEventDestroy                    hipEventDestroy
#define cudaEventQuery                      hipEventQuery
#define cudaEventRecord                     hipEventRecord
#define cudaEventSynchronize                hipEventSynchronize
#define cudaStreamBeginCapture              hipStreamBeginCapture
#define cudaStreamEndCapture                hipStreamEndCapture
#define cudaGraphLaunch                     hipGraphLaunch
#define cudaGraphDestroy                    hipGraphDestroy
#define cudaGraphExecDestroy                hipGraphExecDestroy
#define cudaGetLastError                    hipGetLastError
#define cudaGetErrorString                  hipGetErrorString
#define cudaGetDevice                       hipGetDevice
#define cudaSetDevice                       hipSetDevice
#define cudaGetDeviceCount                  hipGetDeviceCount
#define cudaGetDeviceProperties             hipGetDeviceProperties
#define cudaFuncSetAttribute                awzeal_hip_func_set_attribute

/* CUDA 12 supports both 3-arg and legacy 5-arg cudaGraphInstantiate; HIP uses 5-arg form. */
static inline hipError_t awzeal_hip_graph_instantiate(
    hipGraphExec_t *exec, hipGraph_t graph, unsigned long long flags = 0
) {
    (void)flags;
    return hipGraphInstantiate(exec, graph, nullptr, nullptr, 0);
}
static inline hipError_t awzeal_hip_graph_instantiate(
    hipGraphExec_t *exec, hipGraph_t graph, hipGraphNode_t *errNode, char *logBuf, size_t bufSize
) {
    return hipGraphInstantiate(exec, graph, errNode, logBuf, bufSize);
}
#define cudaGraphInstantiate awzeal_hip_graph_instantiate

/*
 * Unified-memory-aware memory query for AMD APUs (e.g. Strix Halo Radeon 8065S gfx1151):
 * hipMemGetInfo() may report only the BIOS VRAM carveout (often 512 MiB - 4 GiB) on older kernels/ROCm
 * even when Linux AMDGPU GTT exposes 96+ GiB of unified GPU-accessible memory. On integrated GPUs where
 * hipMemGetInfo reports < 16 GiB, we combine VRAM + GTT from DRM sysfs, clamped by MemAvailable.
 */
static inline int awzeal_read_u64_file(const char *path, size_t *out) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    unsigned long long v = 0;
    int ok = (fscanf(f, "%llu", &v) == 1);
    fclose(f);
    if (ok) *out = (size_t)v;
    return ok;
}

static inline size_t awzeal_read_linux_mem_available(void) {
#ifdef __linux__
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t avail_kb = 0;
    while (fgets(line, sizeof(line), f)) {
        unsigned long long v = 0;
        if (sscanf(line, "MemAvailable: %llu kB", &v) == 1) {
            avail_kb = (size_t)v;
            break;
        }
    }
    fclose(f);
    return avail_kb * 1024ULL;
#else
    return 0;
#endif
}

static inline hipError_t awzeal_hip_mem_get_info(size_t *free_b, size_t *total_b) {
    size_t v_free = 0, v_total = 0;
    hipError_t err = hipMemGetInfo(&v_free, &v_total);
    if (err != hipSuccess) return err;

    int dev = 0;
    int integrated = 0;
    if (hipGetDevice(&dev) == hipSuccess) {
        (void)hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, dev);
    }

#ifdef __linux__
    if ((integrated && v_total < (16ULL << 30)) || v_total < (8ULL << 30)) {
        size_t best_gtt_total = 0, best_gtt_used = 0;
        DIR *d = opendir("/sys/class/drm");
        if (d) {
            struct dirent *de;
            while ((de = readdir(d)) != nullptr) {
                if (strncmp(de->d_name, "card", 4) != 0 || strchr(de->d_name, '-') != nullptr) continue;
                char pt[256], pu[256];
                snprintf(pt, sizeof(pt), "/sys/class/drm/%s/device/mem_info_gtt_total", de->d_name);
                snprintf(pu, sizeof(pu), "/sys/class/drm/%s/device/mem_info_gtt_used", de->d_name);
                size_t gt = 0, gu = 0;
                if (awzeal_read_u64_file(pt, &gt) && gt > best_gtt_total) {
                    best_gtt_total = gt;
                    best_gtt_used = awzeal_read_u64_file(pu, &gu) ? gu : 0;
                }
            }
            closedir(d);
        }
        if (best_gtt_total > v_total) {
            size_t gtt_free = (best_gtt_total > best_gtt_used) ? (best_gtt_total - best_gtt_used) : 0;
            size_t comb_total = v_total + best_gtt_total;
            size_t comb_free  = v_free + gtt_free;
            size_t sys_avail  = awzeal_read_linux_mem_available();
            if (sys_avail > 0) {
                size_t cap = (sys_avail > (4ULL << 30)) ? (sys_avail - (4ULL << 30)) : (sys_avail / 2);
                if (comb_free > v_free + cap) comb_free = v_free + cap;
            }
            if (free_b)  *free_b  = comb_free;
            if (total_b) *total_b = comb_total;
            return hipSuccess;
        }
    }
#endif

    if (free_b)  *free_b  = v_free;
    if (total_b) *total_b = v_total;
    return hipSuccess;
}
#define cudaMemGetInfo awzeal_hip_mem_get_info

/* ---- Wave32 warp intrinsics (RDNA 3 / 3.5: gfx1100, gfx1150, gfx1151) ---- */
/* Defined for both host and device passes because hipcc parses __device__ bodies in both. */
#ifndef __AWZEAL_HIP_SHFL_DEFINED
#define __AWZEAL_HIP_SHFL_DEFINED
#define __shfl_xor_sync(mask, val, laneMask)  __shfl_xor((val), (laneMask), 32)
#define __shfl_down_sync(mask, val, delta)    __shfl_down((val), (delta), 32)
#define __shfl_up_sync(mask, val, delta)      __shfl_up((val), (delta), 32)
#define __shfl_sync(mask, val, srcLane)       __shfl((val), (srcLane), 32)
#if defined(__GFX11__) || defined(__GFX10__) || defined(__GFX12__)
#define __ballot_sync(mask, pred)             ((uint32_t)__ballot((pred)))
#else
#define __ballot_sync(mask, pred)             ((uint32_t)(__ballot((pred)) & 0xFFFFFFFFULL))
#endif
#define __syncwarp(mask)                      ((void)(mask))
#endif

#ifndef AWZEAL_SHFL_XOR
#define AWZEAL_SHFL_XOR(mask, val, lane_mask) __shfl_xor((val), (lane_mask), 32)
#endif

static __device__ __forceinline__ void __nanosleep(unsigned int ns) {
    (void)ns;
#ifdef __HIP_DEVICE_COMPILE__
    __builtin_amdgcn_s_sleep(1);
#endif
}

static __device__ __forceinline__ int awzeal_hip_dp4a(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    /* RDNA 3 / 3.5 / 4 (gfx1151 etc.) implement signed 4x int8 dot via v_dot4_i32_iu8 (sudot4). */
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    const int8_t *pa = reinterpret_cast<const int8_t *>(&a);
    const int8_t *pb = reinterpret_cast<const int8_t *>(&b);
    return c + (int)pa[0] * (int)pb[0] + (int)pa[1] * (int)pb[1]
             + (int)pa[2] * (int)pb[2] + (int)pa[3] * (int)pb[3];
#endif
}
#define __dp4a(a, b, c) awzeal_hip_dp4a((a), (b), (c))

#else /* NVIDIA CUDA */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#ifndef AWZEAL_SHFL_XOR
#define AWZEAL_SHFL_XOR(mask, val, lane_mask) __shfl_xor_sync((mask), (val), (lane_mask))
#endif

#endif /* __HIP_PLATFORM_AMD__ */

#endif /* AWZEAL_HIP_COMPAT_H */
