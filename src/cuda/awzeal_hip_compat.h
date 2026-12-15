/* SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 * awzeal_hip_compat.h -- Thin AMD ROCm HIP compatibility shim for awzeal-core CUDA kernels.
 *
 * Include before CUDA runtime calls when compiling with `hipcc -D__HIP_PLATFORM_AMD__`.
 */
#ifndef AWZEAL_HIP_COMPAT_H
#define AWZEAL_HIP_COMPAT_H

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>

#define cudaError_t                  hipError_t
#define cudaSuccess                  hipSuccess
#define cudaStream_t                 hipStream_t
#define cudaEvent_t                  hipEvent_t
#define cudaGraph_t                  hipGraph_t
#define cudaGraphExec_t              hipGraphExec_t
#define cudaDeviceProp               hipDeviceProp_t
#define cudaMemcpyHostToDevice       hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost       hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice     hipMemcpyDeviceToDevice
#define cudaHostAllocMapped          hipHostMallocMapped
#define cudaStreamNonBlocking        hipStreamNonBlocking
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal

#define cudaGetDeviceCount           hipGetDeviceCount
#define cudaGetDevice                hipGetDevice
#define cudaSetDevice                hipSetDevice
#define cudaGetDeviceProperties      hipGetDeviceProperties
#define cudaMalloc                   hipMalloc
#define cudaFree                     hipFree
#define cudaHostAlloc                hipHostMalloc
#define cudaFreeHost                 hipHostFree
#define cudaHostGetDevicePointer     hipHostGetDevicePointer
#define cudaMemcpy                   hipMemcpy
#define cudaMemcpyAsync              hipMemcpyAsync
#define cudaMemsetAsync              hipMemsetAsync
#define cudaStreamCreateWithFlags    hipStreamCreateWithFlags
#define cudaStreamSynchronize        hipStreamSynchronize
#define cudaStreamDestroy            hipStreamDestroy
#define cudaStreamBeginCapture       hipStreamBeginCapture
#define cudaStreamEndCapture         hipStreamEndCapture
#define cudaGraphInstantiate         hipGraphInstantiate
#define cudaGraphLaunch              hipGraphLaunch
#define cudaGraphDestroy             hipGraphDestroy
#define cudaGraphExecDestroy         hipGraphExecDestroy
#define cudaDeviceSynchronize        hipDeviceSynchronize
#define cudaGetLastError             hipGetLastError
#define cudaGetErrorString           hipGetErrorString

#define cublasHandle_t               hipblasHandle_t
#define cublasStatus_t               hipblasStatus_t
#define CUBLAS_STATUS_SUCCESS        HIPBLAS_STATUS_SUCCESS
#define cublasCreate                 hipblasCreate
#define cublasDestroy                hipblasDestroy
#define cublasSetStream              hipblasSetStream

/* Portable warp/wavefront butterfly shuffle (32-lane RDNA & 64-lane CDNA safe) */
#ifndef AWZEAL_SHFL_XOR
#define AWZEAL_SHFL_XOR(mask, val, lane_mask) __shfl_xor((val), (lane_mask), 32)
#endif

#ifndef __ldg
#define __ldg(ptr) (*(ptr))
#endif

#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#ifndef AWZEAL_SHFL_XOR
#define AWZEAL_SHFL_XOR(mask, val, lane_mask) __shfl_xor_sync((mask), (val), (lane_mask))
#endif
#endif

#endif /* AWZEAL_HIP_COMPAT_H */
