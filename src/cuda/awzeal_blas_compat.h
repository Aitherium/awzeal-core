/*
 * SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 * awzeal_blas_compat.h — Zero-overhead cuBLAS <-> hipBLAS compatibility header for awzeal.
 *
 * Uses <hipblas/hipblas.h> directly when the hipBLAS development headers are installed;
 * otherwise resolves libhipblas.so.{3,2,1} dynamically via dlopen() so text-only and
 * vision/BF16-prefill builds succeed inside runtime-only ROCm SDK images (e.g. TheRock PyTorch).
 */
#pragma once

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

#if defined(__has_include) && __has_include(<hipblas/hipblas.h>)
#include <hipblas/hipblas.h>
#define cublasHandle_t                  hipblasHandle_t
#define cublasStatus_t                  hipblasStatus_t
#define CUBLAS_STATUS_SUCCESS           HIPBLAS_STATUS_SUCCESS
#define CUBLAS_OP_N                     HIPBLAS_OP_N
#define CUBLAS_OP_T                     HIPBLAS_OP_T
#define CUDA_R_16F                      HIP_R_16F
#define CUDA_R_16BF                     HIP_R_16BF
#define CUDA_R_32F                      HIP_R_32F
#define CUBLAS_COMPUTE_32F              HIPBLAS_COMPUTE_32F
#define CUBLAS_COMPUTE_32F_FAST_TF32    HIPBLAS_COMPUTE_32F
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP   HIPBLAS_GEMM_DEFAULT
#define cublasCreate                    hipblasCreate
#define cublasDestroy                   hipblasDestroy
#define cublasSetStream                 hipblasSetStream
#define cublasGemmEx                    hipblasGemmEx
#else
#include <dlfcn.h>
#include <hip/hip_runtime.h>

typedef void *cublasHandle_t;
typedef int   cublasStatus_t;
#define CUBLAS_STATUS_SUCCESS           0
#define CUBLAS_STATUS_NOT_INITIALIZED   1
#define CUBLAS_OP_N                     111  /* HIPBLAS_OP_N */
#define CUBLAS_OP_T                     112  /* HIPBLAS_OP_T */
#define CUDA_R_32F                      0    /* HIP_R_32F */
#define CUDA_R_16F                      2    /* HIP_R_16F */
#define CUDA_R_16BF                     14   /* HIP_R_16BF */
#define CUBLAS_COMPUTE_32F              1    /* HIPBLAS_COMPUTE_32F (hipblasComputeType_t) */
#define CUBLAS_COMPUTE_32F_FAST_TF32    1    /* HIPBLAS_COMPUTE_32F */
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP   160  /* HIPBLAS_GEMM_DEFAULT */

struct AwzealHipblasDl {
    void *lib;
    cublasStatus_t (*create)(cublasHandle_t *);
    cublasStatus_t (*destroy)(cublasHandle_t);
    cublasStatus_t (*set_stream)(cublasHandle_t, hipStream_t);
    cublasStatus_t (*gemm_ex)(
        cublasHandle_t, int, int, int, int, int,
        const void *, const void *, int, int,
        const void *, int, int,
        const void *, void *, int, int,
        int, int
    );
};

static inline AwzealHipblasDl *awzeal_hipblas_dl(void) {
    static AwzealHipblasDl api = {};
    static int inited = 0;
    if (!inited) {
        inited = 1;
        const char *cands[] = { "libhipblas.so.3", "libhipblas.so.2", "libhipblas.so", nullptr };
        for (int i = 0; cands[i] && !api.lib; i++) {
            api.lib = dlopen(cands[i], RTLD_LAZY | RTLD_LOCAL);
        }
        if (api.lib) {
            api.create     = reinterpret_cast<decltype(api.create)>(dlsym(api.lib, "hipblasCreate"));
            api.destroy    = reinterpret_cast<decltype(api.destroy)>(dlsym(api.lib, "hipblasDestroy"));
            api.set_stream = reinterpret_cast<decltype(api.set_stream)>(dlsym(api.lib, "hipblasSetStream"));
            api.gemm_ex    = reinterpret_cast<decltype(api.gemm_ex)>(dlsym(api.lib, "hipblasGemmEx2"));
            if (!api.gemm_ex) {
                api.gemm_ex = reinterpret_cast<decltype(api.gemm_ex)>(dlsym(api.lib, "hipblasGemmEx"));
            }
        }
    }
    return &api;
}

static inline cublasStatus_t cublasCreate(cublasHandle_t *h) {
    AwzealHipblasDl *a = awzeal_hipblas_dl();
    return (a->create) ? a->create(h) : CUBLAS_STATUS_NOT_INITIALIZED;
}
static inline cublasStatus_t cublasDestroy(cublasHandle_t h) {
    AwzealHipblasDl *a = awzeal_hipblas_dl();
    return (a->destroy) ? a->destroy(h) : CUBLAS_STATUS_NOT_INITIALIZED;
}
static inline cublasStatus_t cublasSetStream(cublasHandle_t h, hipStream_t st) {
    AwzealHipblasDl *a = awzeal_hipblas_dl();
    return (a->set_stream) ? a->set_stream(h, st) : CUBLAS_STATUS_NOT_INITIALIZED;
}
static inline cublasStatus_t cublasGemmEx(
    cublasHandle_t h, int opA, int opB, int m, int n, int k,
    const void *alpha, const void *A, int Atype, int lda,
    const void *B, int Btype, int ldb,
    const void *beta, void *C, int Ctype, int ldc,
    int computeType, int algo
) {
    AwzealHipblasDl *a = awzeal_hipblas_dl();
    return (a->gemm_ex)
        ? a->gemm_ex(h, opA, opB, m, n, k, alpha, A, Atype, lda, B, Btype, ldb, beta, C, Ctype, ldc, computeType, algo)
        : CUBLAS_STATUS_NOT_INITIALIZED;
}
#endif

#else

#include <cublas_v2.h>

#endif
