/*
 * awzeal_ternary_assertions.cu — C-ABI shared library wrapper for Python/C FFI
 * Exposes Primitives 1, 2, and 3 on RTX 5090 (sm_120) with zero-overhead dispatch.
 */
#include "awzeal_ternary_assertions.cuh"
#include "awzeal_chrestenson.cuh"
#include <string.h>

extern "C" {

/* Primitive 1: Host-callable PTQ1_0 GEMV (verified or unverified) */
int awzeal_ptq1_gemv_f32(
    const void *h_W_ptq1,
    const float *h_x,
    float *h_y,
    int M, int K,
    int verify_a1a2,
    uint32_t *out_syndrome_errs,
    float *out_kernel_ms
) {
    if (!h_W_ptq1 || !h_x || !h_y || M <= 0 || K <= 0 || (K & 127) != 0) return -1;
    const size_t nb_row = (size_t)(K >> 7);
    const size_t w_bytes = (size_t)M * nb_row * sizeof(awzeal_block_ptq1_0);
    const size_t x_bytes = (size_t)K * sizeof(float);
    const size_t y_bytes = (size_t)M * sizeof(float);

    awzeal_block_ptq1_0 *d_W = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    uint32_t *d_errs = nullptr;

    if (cudaMalloc(&d_W, w_bytes) != cudaSuccess) return -2;
    if (cudaMalloc(&d_x, x_bytes) != cudaSuccess) { cudaFree(d_W); return -2; }
    if (cudaMalloc(&d_y, y_bytes) != cudaSuccess) { cudaFree(d_W); cudaFree(d_x); return -2; }
    if (cudaMalloc(&d_errs, sizeof(uint32_t)) != cudaSuccess) {
        cudaFree(d_W); cudaFree(d_x); cudaFree(d_y); return -2;
    }

    cudaMemcpy(d_W, h_W_ptq1, w_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x, x_bytes, cudaMemcpyHostToDevice);
    cudaMemset(d_errs, 0, sizeof(uint32_t));

    constexpr int WARPS_PER_BLK = 4;
    const int grid = (M + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
    const int threads = WARPS_PER_BLK * 32;

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    if (verify_a1a2) {
        k_awzeal_gemv_ptq1_verified<true, WARPS_PER_BLK><<<grid, threads>>>(d_W, d_x, d_y, M, K, d_errs);
    } else {
        k_awzeal_gemv_ptq1_verified<false, WARPS_PER_BLK><<<grid, threads>>>(d_W, d_x, d_y, M, K, nullptr);
    }
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    if (out_kernel_ms) *out_kernel_ms = ms;

    cudaMemcpy(h_y, d_y, y_bytes, cudaMemcpyDeviceToHost);
    uint32_t errs = 0;
    cudaMemcpy(&errs, d_errs, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    if (out_syndrome_errs) *out_syndrome_errs = errs;

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_W);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_errs);
    return 0;
}

/* Primitive 2a: Mixed-Radix 3 * 2^k Orthogonal Transform (width in {1536, 3072, 6144}) */
int awzeal_mixed_radix_3x2k_f32(
    const float *h_in,
    float *h_out,
    int n_rows,
    int width,
    float *out_kernel_ms
) {
    if (!h_in || !h_out || n_rows <= 0) return -1;
    if (width != 1536 && width != 3072 && width != 6144) return -3;
    const size_t nbytes = (size_t)n_rows * (size_t)width * sizeof(float);

    float *d_in = nullptr, *d_out = nullptr;
    if (cudaMalloc(&d_in, nbytes) != cudaSuccess) return -2;
    if (cudaMalloc(&d_out, nbytes) != cudaSuccess) { cudaFree(d_in); return -2; }
    cudaMemcpy(d_in, h_in, nbytes, cudaMemcpyHostToDevice);

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    if (width == 1536) {
        k_awzeal_mixed_radix_3x2k<512><<<n_rows, 256>>>(d_in, d_out, n_rows);
    } else if (width == 3072) {
        k_awzeal_mixed_radix_3x2k<1024><<<n_rows, 256>>>(d_in, d_out, n_rows);
    } else {
        k_awzeal_mixed_radix_3x2k<2048><<<n_rows, 256>>>(d_in, d_out, n_rows);
    }
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    if (out_kernel_ms) *out_kernel_ms = ms;

    cudaMemcpy(h_out, d_out, nbytes, cudaMemcpyDeviceToHost);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}

/* Primitive 2b: Complex Unitary Chrestenson Ch1 (inverse=0) / Ch2 (inverse=1) on 3-pair RoPE groups */
int awzeal_chrestenson_rope_f32(
    const float *h_in,
    float *h_out,
    int n_groups,
    int inverse,
    float *out_kernel_ms
) {
    if (!h_in || !h_out || n_groups <= 0) return -1;
    const size_t nbytes = (size_t)n_groups * 6u * sizeof(float);

    float *d_in = nullptr, *d_out = nullptr;
    if (cudaMalloc(&d_in, nbytes) != cudaSuccess) return -2;
    if (cudaMalloc(&d_out, nbytes) != cudaSuccess) { cudaFree(d_in); return -2; }
    cudaMemcpy(d_in, h_in, nbytes, cudaMemcpyHostToDevice);

    const int threads = 256;
    const int grid = (n_groups + threads - 1) / threads;

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cudaEventRecord(ev0);
    if (!inverse) {
        k_awzeal_chrestenson_rope_kv<+1><<<grid, threads>>>(d_in, d_out, n_groups);
    } else {
        k_awzeal_chrestenson_rope_kv<-1><<<grid, threads>>>(d_in, d_out, n_groups);
    }
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, ev0, ev1);
    if (out_kernel_ms) *out_kernel_ms = ms;

    cudaMemcpy(h_out, d_out, nbytes, cudaMemcpyDeviceToHost);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}

/* Primitive 3: Persistent Shadow-Ancilla Monitor Handle (CUDA-Graph-safe mapped ring) */
struct AwzealShadowMonitor {
    int               D_anc;
    float            *d_h_prev;
    uint32_t         *d_token_state;
    uint32_t         *d_curr_token;
    uint32_t         *d_syndrome_errs;
    AwzealShadowSlot *h_ring;
    AwzealShadowSlot *d_ring;
    AwzealShadowConfig cfg;
};

AwzealShadowMonitor *awzeal_shadow_create(int D_anc, const AwzealShadowConfig *cfg) {
    if (D_anc <= 0 || !cfg) return nullptr;
    AwzealShadowMonitor *m = new AwzealShadowMonitor();
    memset(m, 0, sizeof(*m));
    m->D_anc = D_anc;
    m->cfg   = *cfg;

    if (cudaMalloc(&m->d_h_prev, (size_t)D_anc * sizeof(float)) != cudaSuccess) { delete m; return nullptr; }
    cudaMemset(m->d_h_prev, 0, (size_t)D_anc * sizeof(float));
    cudaMalloc(&m->d_token_state, 2 * sizeof(uint32_t));
    cudaMemset(m->d_token_state, 0, 2 * sizeof(uint32_t));
    cudaMalloc(&m->d_curr_token, sizeof(uint32_t));
    cudaMemset(m->d_curr_token, 0, sizeof(uint32_t));
    cudaMalloc(&m->d_syndrome_errs, sizeof(uint32_t));
    cudaMemset(m->d_syndrome_errs, 0, sizeof(uint32_t));

    cudaHostAlloc(&m->h_ring, AWZEAL_SHADOW_RING_SIZE * sizeof(AwzealShadowSlot), cudaHostAllocMapped);
    memset(m->h_ring, 0, AWZEAL_SHADOW_RING_SIZE * sizeof(AwzealShadowSlot));
    cudaHostGetDevicePointer(&m->d_ring, m->h_ring, 0);
    return m;
}

void awzeal_shadow_destroy(AwzealShadowMonitor *m) {
    if (!m) return;
    if (m->d_h_prev)        cudaFree(m->d_h_prev);
    if (m->d_token_state)   cudaFree(m->d_token_state);
    if (m->d_curr_token)    cudaFree(m->d_curr_token);
    if (m->d_syndrome_errs) cudaFree(m->d_syndrome_errs);
    if (m->h_ring)          cudaFreeHost(m->h_ring);
    delete m;
}

int awzeal_shadow_step_host(
    AwzealShadowMonitor *m,
    const float *h_curr,
    int D_h,
    const float *h_logits_anc,
    int V_anc,
    uint32_t curr_token,
    uint32_t syndrome_errs,
    uint32_t step_idx,
    AwzealShadowSlot *out_slot
) {
    if (!m || !h_curr || !h_logits_anc || D_h <= 0 || V_anc <= 0) return -1;
    float *d_h = nullptr, *d_l = nullptr;
    if (cudaMalloc(&d_h, (size_t)D_h * sizeof(float)) != cudaSuccess) return -2;
    if (cudaMalloc(&d_l, (size_t)V_anc * sizeof(float)) != cudaSuccess) { cudaFree(d_h); return -2; }

    cudaMemcpy(d_h, h_curr, (size_t)D_h * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_l, h_logits_anc, (size_t)V_anc * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(m->d_curr_token, &curr_token, sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(m->d_syndrome_errs, &syndrome_errs, sizeof(uint32_t), cudaMemcpyHostToDevice);

    k_awzeal_shadow_ancilla_step<<<1, 256>>>(
        d_h, D_h, m->d_h_prev, m->D_anc,
        d_l, V_anc, m->d_token_state, m->d_curr_token,
        m->d_syndrome_errs, m->d_ring, step_idx, m->cfg
    );
    cudaDeviceSynchronize();

    if (out_slot) {
        *out_slot = m->h_ring[step_idx & AWZEAL_SHADOW_RING_MASK];
    }
    cudaFree(d_h);
    cudaFree(d_l);
    return 0;
}

} /* extern "C" */
