// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
// tests/cuda/tb_matmul_parity.cu -- regression gate for the batched (TB) quantized matmul.
//
// Checks gpu_matmul's T<16 dispatch (TB=4 groups, then TB=2, then a T=1 tail) against the per-row
// awzeal_stream_matmul kernel (T=1, the B=1 decode path). It requires BIT-EXACT equality for every weight
// type (PTQ1_0, Q8_0, PQ2_0, Q1_0), K in {1024..17408} and T in {2,3,4,8}. In v1.0.0 the TB kernel
// was miscompiled by nvcc 12.9 (sm_120) and 13.5 (sm_121, compute_90 JIT), which corrupted B>=2 decode
// and 2..15-token prefill chunks. The test fails on that kernel (build with -DOLD_TB against v1.0.0) and
// passes on the fixed one.
//
//   nvcc -O3 -gencode arch=compute_120,code=sm_120 -Isrc -Isrc/cuda tests/cuda/tb_matmul_parity.cu -lcublas -o tb_matmul_parity
//   ./tb_matmul_parity        # expect: TBTEST2 cases=128 fails=0
#include "awzeal_cuda_hooks.cu"
#include <math.h>
#include <vector>
#include <random>

template<int TB>
static void launch_tb(dim3 g, const void *w, uint32_t wt, const uint32_t *ad, const uint32_t *aq, float *o, uint32_t M, uint32_t K) {
#ifdef OLD_TB
    awzeal_stream_matmul_tb<TB><<<g, 128>>>(w, wt, ad, aq, o, 0u, M, K, M);
#else
    awzeal_launch_matmul_tb<TB>(g, 0, w, wt, ad, aq, o, 0u, M, K, M);
#endif
}

// exact copy of gpu_matmul's quantized (T<16) dispatch
static void mm_dispatch(const void *d_w, uint32_t w_type, const uint32_t *act_d, const int8_t *act_qs, uint32_t M, uint32_t K, uint32_t T, float *d_out) {
    uint32_t gx = (M + 3u) >> 2;
    size_t n_q8 = (size_t)(K >> 5);
    uint32_t n4 = T >> 2;
    if (n4 > 0u) launch_tb<4>(dim3(gx, n4, 1u), d_w, w_type, act_d, (const uint32_t *)act_qs, d_out, M, K);
    uint32_t t_rem = T & 3u, t_off = n4 << 2;
    if (t_rem >= 2u) {
        launch_tb<2>(dim3(gx, 1u, 1u), d_w, w_type, act_d + (size_t)t_off * n_q8,
                     (const uint32_t *)(act_qs + (size_t)t_off * K), d_out + (size_t)t_off * M, M, K);
        t_off += 2u; t_rem -= 2u;
    }
    if (t_rem == 1u)
        awzeal_stream_matmul<<<dim3(gx, 1u, 1u), 128>>>(d_w, w_type, act_d + (size_t)t_off * n_q8,
            (const uint32_t *)(act_qs + (size_t)t_off * K), d_out + (size_t)t_off * M, 1u, 0u, M, K, M);
}

static int run_case(uint32_t w_type, uint32_t M, uint32_t K, uint32_t T) {
    uint32_t n_blk = K >> 7, n_q8 = K >> 5;
    size_t bb = (w_type == TYPE_PTQ1_0) ? 28u : ((w_type == TYPE_Q8_0) ? 136u : ((w_type == TYPE_Q1_0) ? 18u : 34u));
    size_t wbytes = (size_t)M * n_blk * bb;
    std::mt19937 rng(1234u + K * 7u + T);
    std::vector<uint8_t> w(wbytes);
    for (auto &x : w) x = (uint8_t)(rng() % 243u);
    if (w_type == TYPE_PTQ1_0) {
        for (size_t b = 0; b < (size_t)M * n_blk; b++) { uint16_t h = 0x2000 + (rng() % 0x400); memcpy(&w[b * 28 + 26], &h, 2); }
    } else if (w_type == TYPE_Q8_0) {
        for (size_t s = 0; s < (size_t)M * n_q8; s++) { uint16_t h = 0x2000 + (rng() % 0x400); memcpy(&w[s * 34], &h, 2); for (int j = 0; j < 32; j++) w[s*34+2+j] = (uint8_t)(rng() % 255u); }
    } else if (w_type == TYPE_Q1_0) {
        for (size_t b = 0; b < (size_t)M * n_blk; b++) { uint16_t h = 0x2000 + (rng() % 0x400); memcpy(&w[b * 18], &h, 2); for (int j = 0; j < 16; j++) w[b*18+2+j] = (uint8_t)rng(); }
    } else {
        for (size_t b = 0; b < (size_t)M * n_blk; b++) { uint16_t h = 0x2000 + (rng() % 0x400); memcpy(&w[b * 34], &h, 2); for (int j = 0; j < 32; j++) w[b*34+2+j] = (uint8_t)rng(); }
    }
    std::vector<uint32_t> ad((size_t)T * n_q8);
    std::vector<int8_t> aq((size_t)T * K);
    for (auto &x : ad) x = 0x2000 + (rng() % 0x400);
    for (auto &x : aq) x = (int8_t)((int)(rng() % 255u) - 127);
    void *dw; uint32_t *dad; int8_t *daq; float *o1, *o2;
    cudaMalloc(&dw, wbytes); cudaMalloc(&dad, ad.size() * 4); cudaMalloc(&daq, aq.size());
    cudaMalloc(&o1, (size_t)T * M * 4); cudaMalloc(&o2, (size_t)T * M * 4);
    cudaMemcpy(dw, w.data(), wbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dad, ad.data(), ad.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(daq, aq.data(), aq.size(), cudaMemcpyHostToDevice);
    cudaMemset(o2, 0xFF, (size_t)T * M * 4);
    uint32_t gx = (M + 3u) >> 2;
    for (uint32_t t = 0; t < T; t++)
        awzeal_stream_matmul<<<dim3(gx, 1, 1), 128>>>(dw, w_type, dad + (size_t)t * n_q8, (const uint32_t *)(daq + (size_t)t * K), o1 + (size_t)t * M, 1u, 0u, M, K, M);
    mm_dispatch(dw, w_type, dad, daq, M, K, T, o2);
    cudaError_t e = cudaDeviceSynchronize();
    std::vector<float> h1((size_t)T * M), h2((size_t)T * M);
    cudaMemcpy(h1.data(), o1, h1.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h2.data(), o2, h2.size() * 4, cudaMemcpyDeviceToHost);
    size_t bad = 0, first_bad = (size_t)-1;
    for (size_t i = 0; i < h1.size(); i++) {
        if (memcmp(&h1[i], &h2[i], 4) != 0) { bad++; if (first_bad == (size_t)-1) first_bad = i; }
    }
    cudaFree(dw); cudaFree(dad); cudaFree(daq); cudaFree(o1); cudaFree(o2);
    if (bad || e != cudaSuccess) {
        printf("FAIL type=%u K=%u T=%u err=%s bitdiff=%zu/%zu", w_type, K, T, cudaGetErrorString(e), bad, h1.size());
        if (bad) printf(" first(t=%zu col=%zu) row=%.6g tb=%.6g", first_bad / M, first_bad % M, h1[first_bad], h2[first_bad]);
        printf("\n");
        if (e != cudaSuccess) exit(3);
        return 1;
    }
    return 0;
}

int main() {
    int f = 0, n = 0;
    uint32_t types[4] = {TYPE_PTQ1_0, TYPE_Q8_0, TYPE_PQ2_0, TYPE_Q1_0};
    uint32_t Ks[8] = {1024, 2560, 4096, 5120, 6144, 9216, 12288, 17408};
    uint32_t Ts[4] = {2, 3, 4, 8};
    for (uint32_t ty : types) for (uint32_t K : Ks) for (uint32_t T : Ts) { f += run_case(ty, 1000, K, T); n++; }
    printf("TBTEST2 cases=%d fails=%d (bit-exact TB dispatch vs T=1 row kernel)\n", n, f);
    return f ? 1 : 0;
}
