/* awzeal_stillness.cu — CUDA backend for Anima Stillness (bridge, JEPA halting head, Loop-LoRA).
 *
 * SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 *
 * Zero-dependency hand kernels (no cuBLAS, no PyTorch): one 256-thread block per token / pooled
 * row, warp-per-output-row matvecs with coalesced lane-strided weight reads and FP32
 * accumulation. Weights are FP32 on device (BF16 sidecar values expanded exactly at load), so the
 * whole 1.5B-spine sidecar costs ~5.8 MiB VRAM without LoRA, ~43 MiB with Loop-LoRA uploaded.
 */
#include "../stillness/awzeal_stillness_internal.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define STILL_THREADS 256
#define STILL_WARPS (STILL_THREADS / 32)

struct awz_stillness_gpu {
    const awz_stillness *m;
    int device;
    int H, B, L, HH, K, R;
    float gate;
    float bridge_eps, wm_eps;
    size_t bytes;
    float *norm_prev, *down, *up, *step;
    float *enc_norm, *enc1_w, *enc1_b, *enc2_w, *enc2_b;
    float *pred1_w, *pred1_b, *pred2_w, *pred2_b;
    float *halt1_w, *halt1_b, *halt2_w, *halt2_b;
    int n_lora;
    float **lora_a; /* host array of device pointers, NULL entries when LoRA not uploaded */
    float **lora_b;
};

#define CK(expr)                                                     \
    do {                                                             \
        cudaError_t e_ = (expr);                                     \
        if (e_ != cudaSuccess) {                                     \
            fprintf(stderr, "[awzeal_stillness] %s: %s\n", #expr,    \
                    cudaGetErrorString(e_));                         \
            return AWZ_STILL_ECUDA;                                  \
        }                                                            \
    } while (0)

/* ------------------------------------------------------------------------------ device utils */
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

/* block-wide sum; every thread receives the result. `red` = __shared__ float[STILL_WARPS + 1] */
__device__ float block_sum(float v, float *red) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float t = lane < STILL_WARPS ? red[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) red[STILL_WARPS] = t;
    }
    __syncthreads();
    return red[STILL_WARPS];
}

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

/* y[o] = act(W[o,:] . x + b[o]) for o in [0, n_out): warp per row, x in shared memory. */
__device__ void block_matvec(const float *__restrict__ W, const float *__restrict__ b,
                             const float *x, int n_out, int n_in, float *y, int apply_silu) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int o = wid; o < n_out; o += STILL_WARPS) {
        const float *w = W + (size_t)o * n_in;
        float acc = 0.0f;
        for (int i = lane; i < n_in; i += 32) acc = fmaf(w[i], x[i], acc);
        acc = warp_sum(acc);
        if (lane == 0) {
            if (b) acc += b[o];
            y[o] = apply_silu ? silu_f(acc) : acc;
        }
    }
}

__device__ __forceinline__ float ld(const float *p, size_t i) { return p[i]; }
__device__ __forceinline__ float ld(const __nv_bfloat16 *p, size_t i) { return __bfloat162float(p[i]); }
__device__ __forceinline__ void st(float *p, size_t i, float v) { p[i] = v; }
__device__ __forceinline__ void st(__nv_bfloat16 *p, size_t i, float v) { p[i] = __float2bfloat16_rn(v); }

/* ------------------------------------------------------------------------------ kernels */
template <typename T>
__global__ void __launch_bounds__(STILL_THREADS)
stillness_bridge_kernel(const T *__restrict__ h_prelude, const T *__restrict__ h_prev,
                        T *__restrict__ out, const float *__restrict__ norm_w,
                        const float *__restrict__ down, const float *__restrict__ up,
                        const float *__restrict__ step_vec, float gate, float eps, int H, int B) {
    extern __shared__ float sm[];
    __shared__ float red[STILL_WARPS + 1];
    float *xn = sm;     /* [H] */
    float *a = sm + H;  /* [B] */
    const size_t base = (size_t)blockIdx.x * H;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += STILL_THREADS) {
        float v = ld(h_prev, base + i);
        xn[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / (float)H + eps);
    for (int i = threadIdx.x; i < H; i += STILL_THREADS) xn[i] = xn[i] * inv * norm_w[i];
    __syncthreads();
    block_matvec(down, NULL, xn, B, H, a, 1);
    __syncthreads();
    for (int o = wid; o < H; o += STILL_WARPS) {
        const float *w = up + (size_t)o * B;
        float acc = 0.0f;
        for (int i = lane; i < B; i += 32) acc = fmaf(w[i], a[i], acc);
        acc = warp_sum(acc);
        if (lane == 0) st(out, base + o, ld(h_prelude, base + o) + gate * (acc + step_vec[o]));
    }
}

__global__ void __launch_bounds__(STILL_THREADS)
stillness_wm_kernel(const float *__restrict__ pooled, int H, int L, int HH, float loop_frac,
                    float eps, const float *__restrict__ enc_norm, const float *__restrict__ enc1_w,
                    const float *__restrict__ enc1_b, const float *__restrict__ enc2_w,
                    const float *__restrict__ enc2_b, const float *__restrict__ pred1_w,
                    const float *__restrict__ pred1_b, const float *__restrict__ pred2_w,
                    const float *__restrict__ pred2_b, const float *__restrict__ halt1_w,
                    const float *__restrict__ halt1_b, const float *__restrict__ halt2_w,
                    const float *__restrict__ halt2_b, float *__restrict__ z_out,
                    float *__restrict__ energy_out, float *__restrict__ logit_out) {
    extern __shared__ float sm[];
    __shared__ float red[STILL_WARPS + 1];
    float *xn = sm;          /* [H] */
    float *t1 = xn + H;      /* [L] */
    float *z = t1 + L;       /* [L] */
    float *t2 = z + L;       /* [L] */
    float *zp = t2 + L;      /* [L] */
    float *feat = zp + L;    /* [L + 2] */
    float *hh = feat + L + 2;/* [HH] */
    const int row = blockIdx.x;
    const float *x = pooled + (size_t)row * H;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += STILL_THREADS) ss = fmaf(x[i], x[i], ss);
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / (float)H + eps);
    for (int i = threadIdx.x; i < H; i += STILL_THREADS) xn[i] = x[i] * inv * enc_norm[i];
    __syncthreads();
    block_matvec(enc1_w, enc1_b, xn, L, H, t1, 1);
    __syncthreads();
    block_matvec(enc2_w, enc2_b, t1, L, L, z, 0);
    __syncthreads();
    float zz = 0.0f;
    for (int i = threadIdx.x; i < L; i += STILL_THREADS) zz = fmaf(z[i], z[i], zz);
    zz = block_sum(zz, red);
    const float zn = fmaxf(sqrtf(zz), 1e-12f);
    for (int i = threadIdx.x; i < L; i += STILL_THREADS) z[i] = z[i] / zn;
    __syncthreads();
    block_matvec(pred1_w, pred1_b, z, L, L, t2, 1);
    __syncthreads();
    block_matvec(pred2_w, pred2_b, t2, L, L, zp, 0);
    __syncthreads();
    float pp = 0.0f;
    for (int i = threadIdx.x; i < L; i += STILL_THREADS) pp = fmaf(zp[i], zp[i], pp);
    pp = block_sum(pp, red);
    const float pn = fmaxf(sqrtf(pp), 1e-12f);
    float ee = 0.0f;
    for (int i = threadIdx.x; i < L; i += STILL_THREADS) {
        const float d = zp[i] / pn - z[i];
        ee = fmaf(d, d, ee);
        feat[i] = z[i];
    }
    ee = block_sum(ee, red) / (float)L;
    if (threadIdx.x == 0) {
        feat[L] = ee;
        feat[L + 1] = loop_frac;
    }
    __syncthreads();
    block_matvec(halt1_w, halt1_b, feat, HH, L + 2, hh, 1);
    __syncthreads();
    if (threadIdx.x < 32) {
        float acc = 0.0f;
        for (int i = threadIdx.x; i < HH; i += 32) acc = fmaf(halt2_w[i], hh[i], acc);
        acc = warp_sum(acc);
        if (threadIdx.x == 0) {
            energy_out[row] = ee;
            logit_out[row] = acc + halt2_b[0];
        }
    }
    if (z_out)
        for (int i = threadIdx.x; i < L; i += STILL_THREADS) z_out[(size_t)row * L + i] = z[i];
}

__global__ void __launch_bounds__(STILL_THREADS)
stillness_lora_kernel(const float *__restrict__ x, float *__restrict__ y,
                      const float *__restrict__ A, const float *__restrict__ Bm, int in_f,
                      int out_f, int R, float scale) {
    extern __shared__ float tmp[]; /* [R] */
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const float *xt = x + (size_t)blockIdx.x * in_f;
    float *yt = y + (size_t)blockIdx.x * out_f;
    for (int r = wid; r < R; r += STILL_WARPS) {
        const float *ar = A + (size_t)r * in_f;
        float acc = 0.0f;
        for (int i = lane; i < in_f; i += 32) acc = fmaf(ar[i], xt[i], acc);
        acc = warp_sum(acc);
        if (lane == 0) tmp[r] = acc;
    }
    __syncthreads();
    for (int o = threadIdx.x; o < out_f; o += STILL_THREADS) {
        const float *br = Bm + (size_t)o * R;
        float acc = 0.0f;
        for (int r = 0; r < R; r++) acc = fmaf(br[r], tmp[r], acc);
        yt[o] += acc * scale;
    }
}

/* ------------------------------------------------------------------------------ host side */
static int upload(awz_stillness_gpu *g, float **dst, const float *src, size_t n) {
    CK(cudaMalloc((void **)dst, n * sizeof(float)));
    g->bytes += n * sizeof(float);
    CK(cudaMemcpy(*dst, src, n * sizeof(float), cudaMemcpyHostToDevice));
    return AWZ_STILL_OK;
}

extern "C" int awz_stillness_has_cuda(void) {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

extern "C" void awz_stillness_gpu_destroy(awz_stillness_gpu *g) {
    if (!g) return;
    cudaSetDevice(g->device);
    float *ptrs[] = {g->norm_prev, g->down, g->up, g->step, g->enc_norm, g->enc1_w, g->enc1_b,
                     g->enc2_w, g->enc2_b, g->pred1_w, g->pred1_b, g->pred2_w, g->pred2_b,
                     g->halt1_w, g->halt1_b, g->halt2_w, g->halt2_b};
    for (size_t i = 0; i < sizeof(ptrs) / sizeof(ptrs[0]); i++)
        if (ptrs[i]) cudaFree(ptrs[i]);
    if (g->lora_a)
        for (int i = 0; i < g->n_lora; i++) {
            if (g->lora_a[i]) cudaFree(g->lora_a[i]);
            if (g->lora_b[i]) cudaFree(g->lora_b[i]);
        }
    free(g->lora_a);
    free(g->lora_b);
    free(g);
}

extern "C" size_t awz_stillness_gpu_bytes(const awz_stillness_gpu *g) { return g ? g->bytes : 0; }

extern "C" int awz_stillness_gpu_create(const awz_stillness *m, int device, int upload_lora,
                                        awz_stillness_gpu **out, char *err, size_t errlen) {
    if (!m || !out) return AWZ_STILL_EINVAL;
    *out = NULL;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || device < 0 || device >= ndev) {
        if (err && errlen) snprintf(err, errlen, "cuda device %d unavailable (%d devices)", device, ndev);
        return AWZ_STILL_ECUDA;
    }
    if (cudaSetDevice(device) != cudaSuccess) {
        if (err && errlen) snprintf(err, errlen, "cudaSetDevice(%d) failed", device);
        return AWZ_STILL_ECUDA;
    }
    awz_stillness_gpu *g = (awz_stillness_gpu *)calloc(1, sizeof(*g));
    if (!g) return AWZ_STILL_ENOMEM;
    const awz_stillness_info *in = &m->info;
    g->m = m;
    g->device = device;
    g->H = (int)in->hidden_size;
    g->B = (int)in->bottleneck;
    g->L = (int)in->latent_dim;
    g->HH = (int)in->halt_hidden;
    g->K = (int)in->trained_max_loops;
    g->R = (int)in->lora_rank;
    g->gate = in->gate;
    g->bridge_eps = in->bridge_rms_eps;
    g->wm_eps = in->wm_rms_eps;
    const size_t H = g->H, B = g->B, L = g->L, HH = g->HH, K = g->K;
    int rc = AWZ_STILL_OK;
#define UP(field, n) \
    if (rc == AWZ_STILL_OK) rc = upload(g, &g->field, m->field, (n))
    UP(norm_prev, H);
    UP(down, B * H);
    UP(up, H * B);
    UP(step, (K + 1) * H);
    UP(enc_norm, H);
    UP(enc1_w, L * H);
    UP(enc1_b, L);
    UP(enc2_w, L * L);
    UP(enc2_b, L);
    UP(pred1_w, L * L);
    UP(pred1_b, L);
    UP(pred2_w, L * L);
    UP(pred2_b, L);
    UP(halt1_w, HH * (L + 2));
    UP(halt1_b, HH);
    UP(halt2_w, HH);
    UP(halt2_b, 1);
#undef UP
    g->n_lora = m->n_lora;
    g->lora_a = (float **)calloc((size_t)(m->n_lora > 0 ? m->n_lora : 1), sizeof(float *));
    g->lora_b = (float **)calloc((size_t)(m->n_lora > 0 ? m->n_lora : 1), sizeof(float *));
    if (!g->lora_a || !g->lora_b) rc = AWZ_STILL_ENOMEM;
    if (upload_lora)
        for (int i = 0; i < m->n_lora && rc == AWZ_STILL_OK; i++) {
            const awz_stillness_lora *lo = &m->lora[i];
            rc = upload(g, &g->lora_a[i], lo->a, (size_t)g->R * lo->in_f);
            if (rc == AWZ_STILL_OK) rc = upload(g, &g->lora_b[i], lo->b, (size_t)lo->out_f * g->R);
        }
    if (rc != AWZ_STILL_OK) {
        if (err && errlen) snprintf(err, errlen, "weight upload failed (%s)", awz_stillness_strerror(rc));
        awz_stillness_gpu_destroy(g);
        return rc;
    }
    *out = g;
    return AWZ_STILL_OK;
}

static int step_index(const awz_stillness_gpu *g, int loop_idx) {
    return loop_idx < g->K ? loop_idx : g->K;
}

extern "C" int awz_stillness_gpu_bridge(awz_stillness_gpu *g, const float *d_h_prelude,
                                        const float *d_h_prev, int n_tokens, int loop_idx,
                                        float *d_out, void *stream) {
    if (!g || !d_h_prelude || !d_h_prev || !d_out || n_tokens < 0 || loop_idx < 0) return AWZ_STILL_EINVAL;
    if (n_tokens == 0) return AWZ_STILL_OK;
    const size_t smem = sizeof(float) * (size_t)(g->H + g->B);
    stillness_bridge_kernel<float><<<n_tokens, STILL_THREADS, smem, (cudaStream_t)stream>>>(
        d_h_prelude, d_h_prev, d_out, g->norm_prev, g->down, g->up,
        g->step + (size_t)step_index(g, loop_idx) * g->H, g->gate, g->bridge_eps, g->H, g->B);
    CK(cudaGetLastError());
    return AWZ_STILL_OK;
}

extern "C" int awz_stillness_gpu_bridge_bf16(awz_stillness_gpu *g, const uint16_t *d_h_prelude,
                                             const uint16_t *d_h_prev, int n_tokens, int loop_idx,
                                             uint16_t *d_out, void *stream) {
    if (!g || !d_h_prelude || !d_h_prev || !d_out || n_tokens < 0 || loop_idx < 0) return AWZ_STILL_EINVAL;
    if (n_tokens == 0) return AWZ_STILL_OK;
    const size_t smem = sizeof(float) * (size_t)(g->H + g->B);
    stillness_bridge_kernel<__nv_bfloat16><<<n_tokens, STILL_THREADS, smem, (cudaStream_t)stream>>>(
        (const __nv_bfloat16 *)d_h_prelude, (const __nv_bfloat16 *)d_h_prev, (__nv_bfloat16 *)d_out,
        g->norm_prev, g->down, g->up, g->step + (size_t)step_index(g, loop_idx) * g->H, g->gate,
        g->bridge_eps, g->H, g->B);
    CK(cudaGetLastError());
    return AWZ_STILL_OK;
}

extern "C" int awz_stillness_gpu_wm(awz_stillness_gpu *g, const float *d_pooled, int n, int loop_k,
                                    float *d_z, float *d_energy, float *d_logit, void *stream) {
    if (!g || !d_pooled || !d_energy || !d_logit || n < 0 || loop_k < 0) return AWZ_STILL_EINVAL;
    if (n == 0) return AWZ_STILL_OK;
    const size_t smem = sizeof(float) * (size_t)(g->H + 5 * g->L + 2 + g->HH);
    const float frac = (float)((double)loop_k / (double)g->K);
    stillness_wm_kernel<<<n, STILL_THREADS, smem, (cudaStream_t)stream>>>(
        d_pooled, g->H, g->L, g->HH, frac, g->wm_eps, g->enc_norm, g->enc1_w, g->enc1_b, g->enc2_w,
        g->enc2_b, g->pred1_w, g->pred1_b, g->pred2_w, g->pred2_b, g->halt1_w, g->halt1_b,
        g->halt2_w, g->halt2_b, d_z, d_energy, d_logit);
    CK(cudaGetLastError());
    return AWZ_STILL_OK;
}

extern "C" int awz_stillness_gpu_lora_apply(awz_stillness_gpu *g, int layer, int proj,
                                            const float *d_x, int n_tokens, int num_loops,
                                            float *d_y, void *stream) {
    if (!g || !d_x || !d_y || n_tokens < 0) return AWZ_STILL_EINVAL;
    const awz_stillness_lora *lo = awz_stillness_lora_get(g->m, layer, proj);
    if (!lo) return AWZ_STILL_EINVAL;
    const int idx = (layer - (int)g->m->info.core_start) * AWZ_STILL_N_PROJ + proj;
    if (!g->lora_a[idx]) return AWZ_STILL_EINVAL; /* created without upload_lora */
    if (n_tokens == 0) return AWZ_STILL_OK;
    stillness_lora_kernel<<<n_tokens, STILL_THREADS, sizeof(float) * (size_t)g->R,
                            (cudaStream_t)stream>>>(d_x, d_y, g->lora_a[idx], g->lora_b[idx],
                                                    lo->in_f, lo->out_f, g->R,
                                                    awz_stillness_lora_scale(g->m, num_loops));
    CK(cudaGetLastError());
    return AWZ_STILL_OK;
}

/* ---- synchronous host wrappers ------------------------------------------------------------ */
struct dev_bufs {
    void *p[6];
    int n;
};

static void free_bufs(dev_bufs *b) {
    for (int i = 0; i < b->n; i++) cudaFree(b->p[i]);
    b->n = 0;
}

static int dalloc(dev_bufs *b, size_t bytes, void **out) {
    if (cudaMalloc(out, bytes ? bytes : 4) != cudaSuccess) return AWZ_STILL_ECUDA;
    b->p[b->n++] = *out;
    return AWZ_STILL_OK;
}

extern "C" int awz_stillness_gpu_bridge_host(awz_stillness_gpu *g, const float *h_prelude,
                                             const float *h_prev, int n_tokens, int loop_idx,
                                             float *out) {
    if (!g || n_tokens < 0) return AWZ_STILL_EINVAL;
    dev_bufs b = {{0}, 0};
    const size_t bytes = sizeof(float) * (size_t)n_tokens * g->H;
    float *dp = NULL, *dv = NULL, *dout = NULL;
    int rc = cudaSetDevice(g->device) == cudaSuccess ? AWZ_STILL_OK : AWZ_STILL_ECUDA;
    if (!rc) rc = dalloc(&b, bytes, (void **)&dp);
    if (!rc) rc = dalloc(&b, bytes, (void **)&dv);
    if (!rc) rc = dalloc(&b, bytes, (void **)&dout);
    if (!rc && (cudaMemcpy(dp, h_prelude, bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(dv, h_prev, bytes, cudaMemcpyHostToDevice) != cudaSuccess))
        rc = AWZ_STILL_ECUDA;
    if (!rc) rc = awz_stillness_gpu_bridge(g, dp, dv, n_tokens, loop_idx, dout, NULL);
    if (!rc && cudaMemcpy(out, dout, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) rc = AWZ_STILL_ECUDA;
    free_bufs(&b);
    return rc;
}

extern "C" int awz_stillness_gpu_wm_host(awz_stillness_gpu *g, const float *pooled, int n,
                                         int loop_k, float *z_out, float *energy, float *logit) {
    if (!g || n < 0) return AWZ_STILL_EINVAL;
    dev_bufs b = {{0}, 0};
    float *dp = NULL, *dz = NULL, *de = NULL, *dl = NULL;
    int rc = cudaSetDevice(g->device) == cudaSuccess ? AWZ_STILL_OK : AWZ_STILL_ECUDA;
    if (!rc) rc = dalloc(&b, sizeof(float) * (size_t)n * g->H, (void **)&dp);
    if (!rc && z_out) rc = dalloc(&b, sizeof(float) * (size_t)n * g->L, (void **)&dz);
    if (!rc) rc = dalloc(&b, sizeof(float) * (size_t)n, (void **)&de);
    if (!rc) rc = dalloc(&b, sizeof(float) * (size_t)n, (void **)&dl);
    if (!rc && cudaMemcpy(dp, pooled, sizeof(float) * (size_t)n * g->H, cudaMemcpyHostToDevice) != cudaSuccess)
        rc = AWZ_STILL_ECUDA;
    if (!rc) rc = awz_stillness_gpu_wm(g, dp, n, loop_k, dz, de, dl, NULL);
    if (!rc && (cudaMemcpy(energy, de, sizeof(float) * (size_t)n, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(logit, dl, sizeof(float) * (size_t)n, cudaMemcpyDeviceToHost) != cudaSuccess ||
                (z_out && cudaMemcpy(z_out, dz, sizeof(float) * (size_t)n * g->L,
                                     cudaMemcpyDeviceToHost) != cudaSuccess)))
        rc = AWZ_STILL_ECUDA;
    free_bufs(&b);
    return rc;
}

extern "C" int awz_stillness_gpu_lora_apply_host(awz_stillness_gpu *g, int layer, int proj,
                                                 const float *x, int n_tokens, int num_loops,
                                                 float *y) {
    if (!g || n_tokens < 0) return AWZ_STILL_EINVAL;
    const awz_stillness_lora *lo = awz_stillness_lora_get(g->m, layer, proj);
    if (!lo) return AWZ_STILL_EINVAL;
    dev_bufs b = {{0}, 0};
    float *dx = NULL, *dy = NULL;
    const size_t xb = sizeof(float) * (size_t)n_tokens * lo->in_f;
    const size_t yb = sizeof(float) * (size_t)n_tokens * lo->out_f;
    int rc = cudaSetDevice(g->device) == cudaSuccess ? AWZ_STILL_OK : AWZ_STILL_ECUDA;
    if (!rc) rc = dalloc(&b, xb, (void **)&dx);
    if (!rc) rc = dalloc(&b, yb, (void **)&dy);
    if (!rc && (cudaMemcpy(dx, x, xb, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(dy, y, yb, cudaMemcpyHostToDevice) != cudaSuccess))
        rc = AWZ_STILL_ECUDA;
    if (!rc) rc = awz_stillness_gpu_lora_apply(g, layer, proj, dx, n_tokens, num_loops, dy, NULL);
    if (!rc && cudaMemcpy(y, dy, yb, cudaMemcpyDeviceToHost) != cudaSuccess) rc = AWZ_STILL_ECUDA;
    free_bufs(&b);
    return rc;
}
