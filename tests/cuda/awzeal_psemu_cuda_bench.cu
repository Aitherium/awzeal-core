/*
 * awzeal_psemu_cuda_bench.cu — Standalone zero-dependency single-file CUDA kernel
 * micro-benchmark & parity harness for compiler / psemu / unikernel profiling.
 *
 * License: Apache-2.0 (v1.0.0 defensive-publication prior-art kernels).
 * Dependencies: CUDA runtime only (zero PyTorch, zero TensorRT, zero cuBLAS).
 *
 * Build examples:
 *   nvcc -O3 -lineinfo --ptxas-options=-v -gencode arch=compute_120,code=sm_120 \
 *       awzeal_psemu_cuda_bench.cu -o awzeal_psemu_cuda_bench
 *   nvcc -O3 -lineinfo --ptxas-options=-v -gencode arch=compute_121,code=sm_121 \
 *       awzeal_psemu_cuda_bench.cu -o awzeal_psemu_cuda_bench
 *   nvcc -O3 -lineinfo --ptxas-options=-v -gencode arch=compute_89,code=sm_89 \
 *       awzeal_psemu_cuda_bench.cu -o awzeal_psemu_cuda_bench
 *
 * Kernels exercised (with bit-exact / tolerance CPU parity verification):
 *   1. k_gemv_ptq1_0            — Base-3 packed PTQ1_0 (28B/128-trit) warp GEMV
 *   2. k_gemv_lop3_ternary_popc — Inline PTX lop3.b32 (0xD8/0xE4) + __popc bit-sliced GEMV
 *   3. k_fwht_sign              — Sign-multiply + Sylvester-Walsh-Hadamard (block=128)
 *   4. k_argmax_vocab           — Single-block device vocab argmax (248,320 vs 49,152)
 */

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_CHECK(expr)                                                           \
    do {                                                                           \
        cudaError_t _err = (expr);                                                 \
        if (_err != cudaSuccess) {                                                 \
            fprintf(stderr, "CUDA error %d (%s) at %s:%d\n",                       \
                    (int)_err, cudaGetErrorString(_err), __FILE__, __LINE__);      \
            return 1;                                                              \
        }                                                                          \
    } while (0)

#define WARPS_PER_BLK 4

#pragma pack(push, 1)
struct block_ptq1_0 {
    uint8_t  qs[26];
    uint16_t d;
};
#pragma pack(pop)
static_assert(sizeof(block_ptq1_0) == 28, "block_ptq1_0 must be 28 bytes");

/* 32-trit bit-sliced ternary word (p_pos / p_neg mutually exclusive per lane) */
struct bitplane_ternary_32 {
    uint32_t p_pos;
    uint32_t p_neg;
};

/* =========================== Device Helpers =========================== */

static __device__ __forceinline__ float d_fp16(uint16_t h) {
    __half hh = *reinterpret_cast<const __half *>(&h);
    return __half2float(hh);
}

static __device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

static __device__ __forceinline__ int warp_sum_i32(int v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

static __host__ __device__ __forceinline__ int ptq1_trit(uint32_t b, uint32_t m) {
    return (int)((((b * m) & 0xFFu) * 3u) >> 8) - 1;
}

template <uint32_t IMM8>
static __device__ __forceinline__ uint32_t lop3_b32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, %4;"
        : "=r"(out)
        : "r"(a), "r"(b), "r"(c), "n"(IMM8 & 0xFFu));
    return out;
}

/* =========================== Kernel 1: PTQ1_0 GEMV =========================== */
/* Exact warp-cooperative PTQ1_0 row dot from awzeal_qwen4_v2.cu (batch=1 decode). */

__global__ void k_gemv_ptq1_0(
    const block_ptq1_0 * __restrict__ W,
    const float        * __restrict__ x,
    float              * __restrict__ y,
    int M,
    int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row_idx = blockIdx.x * WARPS_PER_BLK + warp_id;
    if (row_idx >= M) return;

    const int nb = K >> 7;
    const block_ptq1_0 *row = W + (size_t)row_idx * (size_t)nb;
    float acc = 0.0f;

    for (int b = 0; b < nb; b++) {
        const block_ptq1_0 *blk = row + b;
        const float d = d_fp16(__ldg(&blk->d));
        const float *xb = x + (b << 7);
        float s = 0.0f;
        if (lane < 16) {
            const uint32_t bv = __ldg(&blk->qs[lane]);
            s = fmaf((float)ptq1_trit(bv,  1u), xb[lane +  0], s);
            s = fmaf((float)ptq1_trit(bv,  3u), xb[lane + 16], s);
            s = fmaf((float)ptq1_trit(bv,  9u), xb[lane + 32], s);
            s = fmaf((float)ptq1_trit(bv, 27u), xb[lane + 48], s);
            s = fmaf((float)ptq1_trit(bv, 81u), xb[lane + 64], s);
        } else if (lane < 24) {
            const uint32_t bv = __ldg(&blk->qs[lane]);
            const int j = lane - 16;
            s = fmaf((float)ptq1_trit(bv,  1u), xb[80 + j +  0], s);
            s = fmaf((float)ptq1_trit(bv,  3u), xb[80 + j +  8], s);
            s = fmaf((float)ptq1_trit(bv,  9u), xb[80 + j + 16], s);
            s = fmaf((float)ptq1_trit(bv, 27u), xb[80 + j + 24], s);
            s = fmaf((float)ptq1_trit(bv, 81u), xb[80 + j + 32], s);
        } else if (lane < 26) {
            const uint32_t bv = __ldg(&blk->qs[lane]);
            const int j = lane - 24;
            s = fmaf((float)ptq1_trit(bv,  1u), xb[120 + j + 0], s);
            s = fmaf((float)ptq1_trit(bv,  3u), xb[120 + j + 2], s);
            s = fmaf((float)ptq1_trit(bv,  9u), xb[120 + j + 4], s);
            s = fmaf((float)ptq1_trit(bv, 27u), xb[120 + j + 6], s);
        }
        acc = fmaf(d, s, acc);
    }
    const float total = warp_sum(acc);
    if (lane == 0) y[row_idx] = total;
}

/* =========================== Kernel 2: LOP3 Ternary GEMV =========================== */
/* Bit-sliced 1-instruction LOP3.B32 ternary-sign dot product (32 lanes/word):
 *   pos_mask = (p_pos & ~act_sign) | (p_neg &  act_sign)  => imm8 = 0xD8
 *   neg_mask = (p_pos &  act_sign) | (p_neg & ~act_sign)  => imm8 = 0xE4
 *   dot      = popc(pos_mask) - popc(neg_mask)
 */

__global__ void k_gemv_lop3_ternary_popc(
    const bitplane_ternary_32 * __restrict__ W,
    const uint32_t            * __restrict__ act_sign,
    const float               * __restrict__ row_scale,
    float                     * __restrict__ y,
    int M,
    int K_words
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row_idx = blockIdx.x * WARPS_PER_BLK + warp_id;
    if (row_idx >= M) return;

    const bitplane_ternary_32 *row = W + (size_t)row_idx * (size_t)K_words;
    int acc = 0;
    for (int w = lane; w < K_words; w += 32) {
        const bitplane_ternary_32 bp = row[w];
        const uint32_t asign = __ldg(&act_sign[w]);
        const uint32_t pos = lop3_b32<0xD8u>(bp.p_pos, bp.p_neg, asign);
        const uint32_t neg = lop3_b32<0xE4u>(bp.p_pos, bp.p_neg, asign);
        acc += __popc(pos) - __popc(neg);
    }
    const int total = warp_sum_i32(acc);
    if (lane == 0) y[row_idx] = (float)total * __ldg(&row_scale[row_idx]);
}

/* =========================== Kernel 3: FWHT Sign =========================== */
/* Exact normalized Sylvester-Walsh-Hadamard transform from awzeal_gpu_fwd.cu. */

__global__ void k_fwht_sign(
    float       * __restrict__ out,
    const float * __restrict__ in,
    const float * __restrict__ sign,
    uint32_t K,
    uint32_t had_block
) {
    extern __shared__ float s[];
    const uint32_t blk  = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const uint32_t base = blk * had_block;
    const float *xt = in + (size_t)t * K + base;
    float *ot       = out + (size_t)t * K + base;
    const float sc  = rsqrtf((float)had_block);

    for (uint32_t i = threadIdx.x; i < had_block; i += blockDim.x) {
        s[i] = xt[i] * sign[base + i] * sc;
    }
    __syncthreads();

    for (uint32_t len = 1u; len < had_block; len <<= 1) {
        for (uint32_t idx = threadIdx.x; idx < (had_block >> 1); idx += blockDim.x) {
            uint32_t grp = idx / len;
            uint32_t j   = idx - grp * len;
            uint32_t i0  = grp * (len << 1) + j;
            uint32_t i1  = i0 + len;
            float u = s[i0], v = s[i1];
            s[i0] = u + v;
            s[i1] = u - v;
        }
        __syncthreads();
    }
    for (uint32_t i = threadIdx.x; i < had_block; i += blockDim.x) {
        ot[i] = s[i];
    }
}

/* =========================== Kernel 4: Vocab Argmax =========================== */
/* Exact single-block GPU argmax from awzeal_gpu_fwd.cu. */

__global__ void k_argmax_vocab(
    const float * __restrict__ logits,
    uint32_t n_vocab,
    int32_t * __restrict__ out_id
) {
    float best_v = -3.0e38f;
    int32_t best_i = 0;
    for (uint32_t i = threadIdx.x; i < n_vocab; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = (int32_t)i; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    uint32_t lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { s_v[wid] = best_v; s_i[wid] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0u) {
        uint32_t nw = blockDim.x >> 5;
        float fv = s_v[0]; int32_t fi = s_i[0];
        for (uint32_t k = 1u; k < nw; k++) {
            if (s_v[k] > fv || (s_v[k] == fv && s_i[k] < fi)) { fv = s_v[k]; fi = s_i[k]; }
        }
        *out_id = fi;
    }
}

/* =========================== Host Helpers & Parity Refs =========================== */

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static uint16_t host_f32_to_f16(float val) {
    __half h = __float2half(val);
    return *reinterpret_cast<const uint16_t *>(&h);
}

static float host_f16_to_f32(uint16_t bits) {
    __half h = *reinterpret_cast<const __half *>(&bits);
    return __half2float(h);
}

static void init_ptq1_luts(uint8_t enc5[243], uint8_t enc4[81]) {
    for (int k = 0; k < 243; k++) enc5[k] = (uint8_t)((k * 256 + 242) / 243);
    for (int k = 0; k < 81; k++)  enc4[k] = (uint8_t)((k * 256 + 80) / 81);
}

static void ref_gemv_ptq1_0(
    const block_ptq1_0 *W, const float *x, float *y, int M, int K
) {
    const int nb = K >> 7;
    for (int r = 0; r < M; r++) {
        const block_ptq1_0 *row = W + (size_t)r * (size_t)nb;
        double acc = 0.0;
        for (int b = 0; b < nb; b++) {
            const block_ptq1_0 *blk = row + b;
            const double d = (double)host_f16_to_f32(blk->d);
            const float *xb = x + (b << 7);
            double s = 0.0;
            for (int j = 0; j < 16; j++) {
                uint32_t bv = blk->qs[j];
                s += (double)ptq1_trit(bv,  1u) * (double)xb[j +  0];
                s += (double)ptq1_trit(bv,  3u) * (double)xb[j + 16];
                s += (double)ptq1_trit(bv,  9u) * (double)xb[j + 32];
                s += (double)ptq1_trit(bv, 27u) * (double)xb[j + 48];
                s += (double)ptq1_trit(bv, 81u) * (double)xb[j + 64];
            }
            for (int j = 0; j < 8; j++) {
                uint32_t bv = blk->qs[16 + j];
                s += (double)ptq1_trit(bv,  1u) * (double)xb[80 + j +  0];
                s += (double)ptq1_trit(bv,  3u) * (double)xb[80 + j +  8];
                s += (double)ptq1_trit(bv,  9u) * (double)xb[80 + j + 16];
                s += (double)ptq1_trit(bv, 27u) * (double)xb[80 + j + 24];
                s += (double)ptq1_trit(bv, 81u) * (double)xb[80 + j + 32];
            }
            for (int j = 0; j < 2; j++) {
                uint32_t bv = blk->qs[24 + j];
                s += (double)ptq1_trit(bv,  1u) * (double)xb[120 + j + 0];
                s += (double)ptq1_trit(bv,  3u) * (double)xb[120 + j + 2];
                s += (double)ptq1_trit(bv,  9u) * (double)xb[120 + j + 4];
                s += (double)ptq1_trit(bv, 27u) * (double)xb[120 + j + 6];
            }
            acc += d * s;
        }
        y[r] = (float)acc;
    }
}

static void ref_gemv_lop3(
    const bitplane_ternary_32 *W, const uint32_t *act_sign, const float *row_scale,
    float *y, int M, int K_words
) {
    for (int r = 0; r < M; r++) {
        const bitplane_ternary_32 *row = W + (size_t)r * (size_t)K_words;
        int acc = 0;
        for (int w = 0; w < K_words; w++) {
            uint32_t p = row[w].p_pos, n = row[w].p_neg, a = act_sign[w];
            uint32_t pos = (p & ~a) | (n &  a);
            uint32_t neg = (p &  a) | (n & ~a);
            acc += __builtin_popcount(pos) - __builtin_popcount(neg);
        }
        y[r] = (float)acc * row_scale[r];
    }
}

static void ref_fwht_sign(
    float *out, const float *in, const float *sign, uint32_t T, uint32_t K, uint32_t had_block
) {
    const float sc = 1.0f / sqrtf((float)had_block);
    const uint32_t nblk = K / had_block;
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t blk = 0; blk < nblk; blk++) {
            const uint32_t base = blk * had_block;
            const float *xt = in + (size_t)t * K + base;
            float *ot = out + (size_t)t * K + base;
            for (uint32_t i = 0; i < had_block; i++) ot[i] = xt[i] * sign[base + i] * sc;
            for (uint32_t len = 1u; len < had_block; len <<= 1) {
                for (uint32_t pos = 0; pos < had_block; pos += (len << 1)) {
                    for (uint32_t j = 0; j < len; j++) {
                        float u = ot[pos + j], v = ot[pos + j + len];
                        ot[pos + j]       = u + v;
                        ot[pos + j + len] = u - v;
                    }
                }
            }
        }
    }
}

int main(int argc, char **argv) {
    int iters = 200;
    for (int i = 1; i + 1 < argc; i++) {
        if (strcmp(argv[i], "--iters") == 0) {
            iters = atoi(argv[i + 1]);
            if (iters < 1) iters = 1;
        }
    }

    int dev = 0, clock_khz = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev));
    printf("DEVICE: %s (sm_%d%d, SMs=%d, clock=%d MHz, iters=%d)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           clock_khz / 1000, iters);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    uint64_t rng = 0xA17E05BEEF123456ULL;

    /* ── 1. PTQ1_0 GEMV [M=4096, K=4096] ── */
    {
        const int M = 4096, K = 4096, nb = K >> 7;
        const size_t n_blocks = (size_t)M * (size_t)nb;
        uint8_t enc5[243], enc4[81];
        init_ptq1_luts(enc5, enc4);

        block_ptq1_0 *h_W = (block_ptq1_0 *)malloc(n_blocks * sizeof(block_ptq1_0));
        float *h_x   = (float *)malloc((size_t)K * sizeof(float));
        float *h_y   = (float *)malloc((size_t)M * sizeof(float));
        float *h_ref = (float *)malloc((size_t)M * sizeof(float));

        for (int i = 0; i < K; i++) {
            h_x[i] = ((float)(xorshift64(&rng) & 0xFFFFu) / 32768.0f) - 1.0f;
        }
        for (size_t b = 0; b < n_blocks; b++) {
            for (int j = 0; j < 24; j++) h_W[b].qs[j] = enc5[xorshift64(&rng) % 243u];
            for (int j = 24; j < 26; j++) h_W[b].qs[j] = enc4[xorshift64(&rng) % 81u];
            h_W[b].d = host_f32_to_f16(0.02f + 0.05f * ((float)(xorshift64(&rng) & 0xFFu) / 255.0f));
        }

        block_ptq1_0 *d_W = NULL;
        float *d_x = NULL, *d_y = NULL;
        CUDA_CHECK(cudaMalloc(&d_W, n_blocks * sizeof(block_ptq1_0)));
        CUDA_CHECK(cudaMalloc(&d_x, (size_t)K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y, (size_t)M * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_W, h_W, n_blocks * sizeof(block_ptq1_0), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_x, h_x, (size_t)K * sizeof(float), cudaMemcpyHostToDevice));

        dim3 grid((M + WARPS_PER_BLK - 1) / WARPS_PER_BLK);
        dim3 block(WARPS_PER_BLK * 32);
        for (int w = 0; w < 10; w++) k_gemv_ptq1_0<<<grid, block>>>(d_W, d_x, d_y, M, K);
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaEventRecord(ev0));
        for (int it = 0; it < iters; it++) k_gemv_ptq1_0<<<grid, block>>>(d_W, d_x, d_y, M, K);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        CUDA_CHECK(cudaMemcpy(h_y, d_y, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));

        ref_gemv_ptq1_0(h_W, h_x, h_ref, M, K);
        float max_err = 0.0f;
        for (int i = 0; i < M; i++) {
            float e = fabsf(h_y[i] - h_ref[i]);
            if (e > max_err) max_err = e;
        }
        double avg_us = (double)ms * 1000.0 / (double)iters;
        double bytes = (double)n_blocks * sizeof(block_ptq1_0) + (double)(K + M) * sizeof(float);
        double gbps = (bytes / (avg_us * 1e-6)) / 1e9;
        double gops = (2.0 * (double)M * (double)K / (avg_us * 1e-6)) / 1e9;
        printf("k_gemv_ptq1_0            | %dx%d | %7.2f us | %6.2f GB/s | %7.1f GOPS | max_err=%.2e %s\n",
               M, K, avg_us, gbps, gops, max_err, max_err < 1e-3f ? "PASS" : "FAIL");
        if (max_err >= 1e-3f) return 1;

        CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_y));
        free(h_W); free(h_x); free(h_y); free(h_ref);
    }

    /* ── 2. LOP3 Bit-Sliced Ternary GEMV [M=4096, K=4096] ── */
    {
        const int M = 4096, K = 4096, K_words = K / 32;
        const size_t n_words = (size_t)M * (size_t)K_words;

        bitplane_ternary_32 *h_W = (bitplane_ternary_32 *)malloc(n_words * sizeof(bitplane_ternary_32));
        uint32_t *h_act = (uint32_t *)malloc((size_t)K_words * sizeof(uint32_t));
        float *h_sc  = (float *)malloc((size_t)M * sizeof(float));
        float *h_y   = (float *)malloc((size_t)M * sizeof(float));
        float *h_ref = (float *)malloc((size_t)M * sizeof(float));

        for (int w = 0; w < K_words; w++) h_act[w] = (uint32_t)xorshift64(&rng);
        for (int r = 0; r < M; r++) h_sc[r] = 0.01f + 0.03f * ((float)(xorshift64(&rng) & 0xFFu) / 255.0f);
        for (size_t i = 0; i < n_words; i++) {
            uint32_t a = (uint32_t)xorshift64(&rng);
            uint32_t b = (uint32_t)xorshift64(&rng);
            h_W[i].p_pos = a & b;
            h_W[i].p_neg = (~a) & b; /* strictly disjoint with p_pos */
        }

        bitplane_ternary_32 *d_W = NULL;
        uint32_t *d_act = NULL;
        float *d_sc = NULL, *d_y = NULL;
        CUDA_CHECK(cudaMalloc(&d_W, n_words * sizeof(bitplane_ternary_32)));
        CUDA_CHECK(cudaMalloc(&d_act, (size_t)K_words * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_sc, (size_t)M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_y, (size_t)M * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_W, h_W, n_words * sizeof(bitplane_ternary_32), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_act, h_act, (size_t)K_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sc, h_sc, (size_t)M * sizeof(float), cudaMemcpyHostToDevice));

        dim3 grid((M + WARPS_PER_BLK - 1) / WARPS_PER_BLK);
        dim3 block(WARPS_PER_BLK * 32);
        for (int w = 0; w < 10; w++) k_gemv_lop3_ternary_popc<<<grid, block>>>(d_W, d_act, d_sc, d_y, M, K_words);
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaEventRecord(ev0));
        for (int it = 0; it < iters; it++) k_gemv_lop3_ternary_popc<<<grid, block>>>(d_W, d_act, d_sc, d_y, M, K_words);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        CUDA_CHECK(cudaMemcpy(h_y, d_y, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));

        ref_gemv_lop3(h_W, h_act, h_sc, h_ref, M, K_words);
        float max_err = 0.0f;
        for (int i = 0; i < M; i++) {
            float e = fabsf(h_y[i] - h_ref[i]);
            if (e > max_err) max_err = e;
        }
        double avg_us = (double)ms * 1000.0 / (double)iters;
        double bytes = (double)n_words * sizeof(bitplane_ternary_32) + (double)K_words * 4.0 + (double)M * 8.0;
        double gbps = (bytes / (avg_us * 1e-6)) / 1e9;
        double gops = (2.0 * (double)M * (double)K / (avg_us * 1e-6)) / 1e9;
        printf("k_gemv_lop3_ternary_popc | %dx%d | %7.2f us | %6.2f GB/s | %7.1f GOPS | max_err=%.2e %s\n",
               M, K, avg_us, gbps, gops, max_err, max_err == 0.0f ? "PASS" : "FAIL");
        if (max_err != 0.0f) return 1;

        CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_act));
        CUDA_CHECK(cudaFree(d_sc)); CUDA_CHECK(cudaFree(d_y));
        free(h_W); free(h_act); free(h_sc); free(h_y); free(h_ref);
    }

    /* ── 3. FWHT Sign Transform [T=256, K=3072, had_block=128] ── */
    {
        const uint32_t T = 256, K = 3072, had_block = 128;
        const size_t n_elems = (size_t)T * (size_t)K;
        float *h_in   = (float *)malloc(n_elems * sizeof(float));
        float *h_sign = (float *)malloc((size_t)K * sizeof(float));
        float *h_out  = (float *)malloc(n_elems * sizeof(float));
        float *h_ref  = (float *)malloc(n_elems * sizeof(float));

        for (size_t i = 0; i < n_elems; i++) h_in[i] = ((float)(xorshift64(&rng) & 0xFFFFu) / 32768.0f) - 1.0f;
        for (uint32_t i = 0; i < K; i++) h_sign[i] = (xorshift64(&rng) & 1u) ? 1.0f : -1.0f;

        float *d_in = NULL, *d_sign = NULL, *d_out = NULL;
        CUDA_CHECK(cudaMalloc(&d_in, n_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sign, (size_t)K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, n_elems * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_in, h_in, n_elems * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sign, h_sign, (size_t)K * sizeof(float), cudaMemcpyHostToDevice));

        dim3 grid(K / had_block, T);
        dim3 block(64);
        size_t smem = had_block * sizeof(float);
        for (int w = 0; w < 10; w++) k_fwht_sign<<<grid, block, smem>>>(d_out, d_in, d_sign, K, had_block);
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaEventRecord(ev0));
        for (int it = 0; it < iters; it++) k_fwht_sign<<<grid, block, smem>>>(d_out, d_in, d_sign, K, had_block);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        CUDA_CHECK(cudaMemcpy(h_out, d_out, n_elems * sizeof(float), cudaMemcpyDeviceToHost));

        ref_fwht_sign(h_ref, h_in, h_sign, T, K, had_block);
        float max_err = 0.0f;
        for (size_t i = 0; i < n_elems; i++) {
            float e = fabsf(h_out[i] - h_ref[i]);
            if (e > max_err) max_err = e;
        }
        double avg_us = (double)ms * 1000.0 / (double)iters;
        double bytes = 2.0 * (double)n_elems * sizeof(float);
        double gbps = (bytes / (avg_us * 1e-6)) / 1e9;
        printf("k_fwht_sign              | %ux%u(b%u) | %7.2f us | %6.2f GB/s | max_err=%.2e %s\n",
               T, K, had_block, avg_us, gbps, max_err, max_err < 1e-4f ? "PASS" : "FAIL");
        if (max_err >= 1e-4f) return 1;

        CUDA_CHECK(cudaFree(d_in)); CUDA_CHECK(cudaFree(d_sign)); CUDA_CHECK(cudaFree(d_out));
        free(h_in); free(h_sign); free(h_out); free(h_ref);
    }

    /* ── 4. Single-Block Vocab Argmax (248,320 vs 49,152) ── */
    {
        const uint32_t vocabs[2] = {248320u, 49152u};
        for (int vi = 0; vi < 2; vi++) {
            const uint32_t V = vocabs[vi];
            float *h_l = (float *)malloc((size_t)V * sizeof(float));
            int32_t expected = (int32_t)(V - 137u);
            for (uint32_t i = 0; i < V; i++) {
                h_l[i] = ((float)(xorshift64(&rng) & 0xFFFFu) / 65536.0f) * 10.0f;
            }
            h_l[expected] = 42.5f;

            float *d_l = NULL;
            int32_t *d_id = NULL, h_id = -1;
            CUDA_CHECK(cudaMalloc(&d_l, (size_t)V * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_id, sizeof(int32_t)));
            CUDA_CHECK(cudaMemcpy(d_l, h_l, (size_t)V * sizeof(float), cudaMemcpyHostToDevice));

            for (int w = 0; w < 10; w++) k_argmax_vocab<<<1, 256>>>(d_l, V, d_id);
            CUDA_CHECK(cudaDeviceSynchronize());

            CUDA_CHECK(cudaEventRecord(ev0));
            for (int it = 0; it < iters; it++) k_argmax_vocab<<<1, 256>>>(d_l, V, d_id);
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));

            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            CUDA_CHECK(cudaMemcpy(&h_id, d_id, sizeof(int32_t), cudaMemcpyDeviceToHost));
            double avg_us = (double)ms * 1000.0 / (double)iters;
            double gbps = ((double)V * sizeof(float) / (avg_us * 1e-6)) / 1e9;
            printf("k_argmax_vocab           | V=%-7u | %7.2f us | %6.2f GB/s | id=%d (exp=%d) %s\n",
                   V, avg_us, gbps, h_id, expected, h_id == expected ? "PASS" : "FAIL");
            if (h_id != expected) return 1;

            CUDA_CHECK(cudaFree(d_l)); CUDA_CHECK(cudaFree(d_id));
            free(h_l);
        }
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    printf("ALL 4 CUDA KERNEL PARITY & BENCHMARK CHECKS PASSED.\n");
    return 0;
}
