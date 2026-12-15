/*
 * test_ternary_assertions_cuda.cu — Live RTX 5090 (sm_120) Proof & Benchmark Suite
 * Covers ALL 3 Ternary Quantum-Inspired Primitives:
 *   1. Zero-Byte PTQ1_0 A1/A2 Runtime Integrity Assertions (131,072 blocks, fault injection, GEMV latency)
 *   2. Mixed-Radix 3*2^k Orthogonal Butterflies (1536/3072/6144) & Complex Ch1/Ch2 RoPE KV Rotation
 *   3. CUDA-Graph-Safe Zero-Host-Sync Shadow-Ancilla Mid-Decode Monitor
 */
#include "awzeal_ternary_assertions.cuh"
#include "awzeal_chrestenson.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>
#include <cstring>

static uint8_t g_enc5[243];
static uint8_t g_enc4[81];

static void init_ptq1_tables() {
    for (int k = 0; k < 243; k++) g_enc5[k] = (uint8_t)((k * 256 + 242) / 243);
    for (int k = 0; k < 81;  k++) g_enc4[k] = (uint8_t)((k * 256 + 80)  / 81);
}

static void pack_ptq1_block(const int8_t trits[128], float scale, bool stamp_a1a2, awzeal_block_ptq1_0 &blk) {
    uint8_t u[128];
    uint32_t s1 = 0, s2 = 0;
    for (int i = 0; i < 128; i++) {
        u[i] = (uint8_t)(trits[i] + 1);
    }
    /* Bytes 0..15: e = j + 16*n, n in 0..4 */
    for (int j = 0; j < 16; j++) {
        uint32_t u0 = u[j +  0], u1 = u[j + 16], u2 = u[j + 32], u3 = u[j + 48], u4 = u[j + 64];
        blk.qs[j] = g_enc5[u0 * 81 + u1 * 27 + u2 * 9 + u3 * 3 + u4];
        s1 += u0 + u1 + u2 + u3 + u4;
        s2 += u0 + 2u * u1 + u2 + 2u * u3 + u4;
    }
    /* Bytes 16..23: e = 80 + j + 8*n, n in 0..4 */
    for (int j = 0; j < 8; j++) {
        uint32_t u0 = u[80 + j +  0], u1 = u[80 + j +  8], u2 = u[80 + j + 16],
                 u3 = u[80 + j + 24], u4 = u[80 + j + 32];
        blk.qs[16 + j] = g_enc5[u0 * 81 + u1 * 27 + u2 * 9 + u3 * 3 + u4];
        s1 += u0 + u1 + u2 + u3 + u4;
        s2 += u0 + 2u * u1 + u2 + 2u * u3 + u4;
    }
    /* Bytes 24..25: e = 120 + j + 2*n, n in 0..3 */
    uint32_t k24 = 0, k25 = 0;
    for (int j = 0; j < 2; j++) {
        uint32_t u0 = u[120 + j + 0], u1 = u[120 + j + 2], u2 = u[120 + j + 4], u3 = u[120 + j + 6];
        uint32_t k4 = u0 * 27 + u1 * 9 + u2 * 3 + u3;
        if (j == 0) k24 = k4; else k25 = k4;
        s1 += u0 + u1 + u2 + u3;
        s2 += u0 + 2u * u1 + u2 + 2u * u3;
    }
    s1 %= 3u;
    s2 %= 3u;
    blk.qs[24] = (uint8_t)(g_enc4[k24] + (stamp_a1a2 ? s1 : 0u));
    blk.qs[25] = (uint8_t)(g_enc4[k25] + (stamp_a1a2 ? s2 : 0u));

    __half h = __float2half(scale);
    memcpy(&blk.d, &h, 2);
}

static void unpack_ptq1_block(const awzeal_block_ptq1_0 &blk, float out[128]) {
    __half h;
    memcpy(&h, &blk.d, 2);
    float d = __half2float(h);
    const uint32_t p3[5] = {1u, 3u, 9u, 27u, 81u};
    for (int j = 0; j < 16; j++)
        for (int n = 0; n < 5; n++)
            out[j + 16 * n] = (float)((int)awzeal_ptq1_u3(blk.qs[j], p3[n]) - 1) * d;
    for (int j = 0; j < 8; j++)
        for (int n = 0; n < 5; n++)
            out[80 + j + 8 * n] = (float)((int)awzeal_ptq1_u3(blk.qs[16 + j], p3[n]) - 1) * d;
    for (int j = 0; j < 2; j++)
        for (int n = 0; n < 4; n++)
            out[120 + j + 2 * n] = (float)((int)awzeal_ptq1_u3(blk.qs[24 + j], p3[n]) - 1) * d;
}

int main() {
    init_ptq1_tables();
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    printf("=== AWZEAL TERNARY QUANTUM-INSPIRED PRIMITIVES — RTX SILICON PROOF ===\n");
    printf("GPU: %s (sm_%d%d, %.1f GB)\n\n", prop.name, prop.major, prop.minor,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    std::mt19937 rng(20261210);
    std::uniform_int_distribution<int> trit_dist(-1, 1);
    std::uniform_real_distribution<float> f_dist(-1.0f, 1.0f);

    /* ==================== PRIMITIVE 1 ==================== */
    printf("--- [PRIMITIVE 1] Zero-Byte PTQ1_0 A1/A2 Runtime Integrity Assertions ---\n");
    const int M = 4096, K = 4096;
    const int nb_row = K / 128;
    const size_t n_blocks = (size_t)M * nb_row; /* 131,072 blocks! */

    std::vector<awzeal_block_ptq1_0> h_W_unstamped(n_blocks);
    std::vector<awzeal_block_ptq1_0> h_W_stamped(n_blocks);
    std::vector<float> h_x(K);
    for (int i = 0; i < K; i++) h_x[i] = f_dist(rng);

    float max_dequant_err = 0.0f;
    for (size_t b = 0; b < n_blocks; b++) {
        int8_t trits[128];
        for (int i = 0; i < 128; i++) trits[i] = (int8_t)trit_dist(rng);
        float sc = 0.05f + 0.2f * fabsf(f_dist(rng));
        pack_ptq1_block(trits, sc, false, h_W_unstamped[b]);
        pack_ptq1_block(trits, sc, true,  h_W_stamped[b]);
        if (b < 10000) {
            float u0[128], u1[128];
            unpack_ptq1_block(h_W_unstamped[b], u0);
            unpack_ptq1_block(h_W_stamped[b],   u1);
            for (int i = 0; i < 128; i++) {
                float e = fabsf(u0[i] - u1[i]);
                if (e > max_dequant_err) max_dequant_err = e;
            }
        }
    }

    awzeal_block_ptq1_0 *d_W_un = nullptr, *d_W_st = nullptr;
    float *d_x = nullptr, *d_y_un = nullptr, *d_y_st = nullptr;
    uint32_t *d_errs = nullptr;
    cudaMalloc(&d_W_un, n_blocks * sizeof(awzeal_block_ptq1_0));
    cudaMalloc(&d_W_st, n_blocks * sizeof(awzeal_block_ptq1_0));
    cudaMalloc(&d_x, K * sizeof(float));
    cudaMalloc(&d_y_un, M * sizeof(float));
    cudaMalloc(&d_y_st, M * sizeof(float));
    cudaMalloc(&d_errs, sizeof(uint32_t));
    cudaMemcpy(d_W_un, h_W_unstamped.data(), n_blocks * sizeof(awzeal_block_ptq1_0), cudaMemcpyHostToDevice);
    cudaMemcpy(d_W_st, h_W_stamped.data(),   n_blocks * sizeof(awzeal_block_ptq1_0), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_errs, 0, sizeof(uint32_t));

    constexpr int WARPS = 4;
    const int grid = (M + WARPS - 1) / WARPS;
    k_awzeal_gemv_ptq1_verified<false, WARPS><<<grid, WARPS * 32>>>(d_W_un, d_x, d_y_un, M, K, nullptr);
    k_awzeal_gemv_ptq1_verified<true,  WARPS><<<grid, WARPS * 32>>>(d_W_st, d_x, d_y_st, M, K, d_errs);
    cudaDeviceSynchronize();

    uint32_t clean_errs = 999;
    cudaMemcpy(&clean_errs, d_errs, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    std::vector<float> h_y_un(M), h_y_st(M);
    cudaMemcpy(h_y_un.data(), d_y_un, M * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_y_st.data(), d_y_st, M * sizeof(float), cudaMemcpyDeviceToHost);
    float max_gemv_diff = 0.0f;
    for (int i = 0; i < M; i++) max_gemv_diff = fmaxf(max_gemv_diff, fabsf(h_y_un[i] - h_y_st[i]));

    printf("Clean stamped blocks: %zu | syndrome_errs=%u | max_dequant_err=%.6g | max_gemv_diff=%.6g\n",
           n_blocks, clean_errs, max_dequant_err, max_gemv_diff);
    if (clean_errs != 0 || max_dequant_err != 0.0f || max_gemv_diff != 0.0f) {
        fprintf(stderr, "FAIL: clean verification failed!\n");
        return 1;
    }

    /* Latency benchmark: 500 timed iterations (unverified vs verified) */
    const int ITERS = 500;
    for (int i = 0; i < 20; i++) {
        k_awzeal_gemv_ptq1_verified<false, WARPS><<<grid, WARPS * 32>>>(d_W_st, d_x, d_y_un, M, K, nullptr);
        k_awzeal_gemv_ptq1_verified<true,  WARPS><<<grid, WARPS * 32>>>(d_W_st, d_x, d_y_st, M, K, d_errs);
    }
    cudaDeviceSynchronize();

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    cudaEventRecord(e0);
    for (int i = 0; i < ITERS; i++)
        k_awzeal_gemv_ptq1_verified<false, WARPS><<<grid, WARPS * 32>>>(d_W_st, d_x, d_y_un, M, K, nullptr);
    cudaEventRecord(e1);
    for (int i = 0; i < ITERS; i++)
        k_awzeal_gemv_ptq1_verified<true,  WARPS><<<grid, WARPS * 32>>>(d_W_st, d_x, d_y_st, M, K, d_errs);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);

    float ms_un = 0.0f, ms_ve = 0.0f;
    cudaEventElapsedTime(&ms_un, e0, e1);
    cudaEventElapsedTime(&ms_ve, e1, e2);
    float us_un = (ms_un * 1000.0f) / ITERS;
    float us_ve = (ms_ve * 1000.0f) / ITERS;
    float overhead_pct = ((us_ve - us_un) / us_un) * 100.0f;
    double bytes_moved = (double)n_blocks * 28.0 + (double)K * 4.0 + (double)M * 4.0;
    printf("RTX 5090 GEMV [4096x4096, %zu blks]: unverified=%.2f us (%.1f GB/s) | verified=%.2f us (%.1f GB/s) | overhead=%+.2f%%\n",
           n_blocks, us_un, bytes_moved / (us_un * 1e3), us_ve, bytes_moved / (us_ve * 1e3), overhead_pct);

    /* Adversarial fault injection: 10,000 blocks each for 1-trit, adj-swap, 1-bit, 2-bit flips */
    const int N_FAULT = 10000;
    std::vector<awzeal_block_ptq1_0> h_f1b(N_FAULT), h_f2b(N_FAULT), h_f1t(N_FAULT), h_fswap(N_FAULT);
    std::uniform_int_distribution<int> byte_dist(0, 25);
    std::uniform_int_distribution<int> bit_dist(0, 7);

    for (int i = 0; i < N_FAULT; i++) {
        int8_t trits[128];
        for (int j = 0; j < 128; j++) trits[j] = (int8_t)trit_dist(rng);
        awzeal_block_ptq1_0 clean{};
        pack_ptq1_block(trits, 0.1f, true, clean);

        /* 1-bit flip */
        h_f1b[i] = clean;
        h_f1b[i].qs[byte_dist(rng)] ^= (uint8_t)(1u << bit_dist(rng));

        /* 2-bit flip (two distinct bit positions) */
        h_f2b[i] = clean;
        int b1 = byte_dist(rng), bit1 = bit_dist(rng);
        int b2 = byte_dist(rng), bit2 = bit_dist(rng);
        while (b2 == b1 && bit2 == bit1) { b2 = byte_dist(rng); bit2 = bit_dist(rng); }
        h_f2b[i].qs[b1] ^= (uint8_t)(1u << bit1);
        h_f2b[i].qs[b2] ^= (uint8_t)(1u << bit2);

        /* Single-trit flip in bytes 0..23 (keep stamped bytes 24..25 untouched) */
        int8_t t1[128];
        memcpy(t1, trits, 128);
        int pos = rng() % 120;
        t1[pos] = (int8_t)(((t1[pos] + 1 + 1 + (rng() % 2)) % 3) - 1);
        awzeal_block_ptq1_0 c1{};
        pack_ptq1_block(t1, 0.1f, false, c1);
        c1.qs[24] = clean.qs[24];
        c1.qs[25] = clean.qs[25];
        h_f1t[i] = c1;

        /* Adjacent slot swap / cancelling pair (+1 on slot 0, -1 on slot 1 of same byte -> A1=0, A2!=0!) */
        int8_t ts[128];
        memcpy(ts, trits, 128);
        int j_lane = rng() % 16;
        /* Ensure slot 0 (j_lane) != slot 1 (j_lane + 16) */
        if (ts[j_lane] == ts[j_lane + 16]) {
            ts[j_lane] = -1; ts[j_lane + 16] = +1;
            pack_ptq1_block(ts, 0.1f, true, clean);
        }
        std::swap(ts[j_lane], ts[j_lane + 16]);
        awzeal_block_ptq1_0 cs{};
        pack_ptq1_block(ts, 0.1f, false, cs);
        cs.qs[24] = clean.qs[24];
        cs.qs[25] = clean.qs[25];
        h_fswap[i] = cs;
    }

    awzeal_block_ptq1_0 *d_fault = nullptr;
    float *d_yf = nullptr;
    cudaMalloc(&d_fault, N_FAULT * sizeof(awzeal_block_ptq1_0));
    cudaMalloc(&d_yf, N_FAULT * sizeof(float));

    auto run_fault_suite = [&](const char *label, const std::vector<awzeal_block_ptq1_0> &vec) -> uint32_t {
        cudaMemcpy(d_fault, vec.data(), N_FAULT * sizeof(awzeal_block_ptq1_0), cudaMemcpyHostToDevice);
        cudaMemset(d_errs, 0, sizeof(uint32_t));
        int gf = (N_FAULT + WARPS - 1) / WARPS;
        k_awzeal_gemv_ptq1_verified<true, WARPS><<<gf, WARPS * 32>>>(d_fault, d_x, d_yf, N_FAULT, 128, d_errs);
        cudaDeviceSynchronize();
        uint32_t caught = 0;
        cudaMemcpy(&caught, d_errs, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        printf("  Fault injection [%s, N=%d]: caught=%u (%.2f%%)\n",
               label, N_FAULT, caught, 100.0 * (double)caught / N_FAULT);
        return caught;
    };

    uint32_t c_1t   = run_fault_suite("1-trit flip (A1 exact)", h_f1t);
    uint32_t c_swap = run_fault_suite("adj-slot swap (A2 catches A1-blind)", h_fswap);
    uint32_t c_1b   = run_fault_suite("1-bit flip in qs[0..25]", h_f1b);
    uint32_t c_2b   = run_fault_suite("2-bit flip in qs[0..25]", h_f2b);
    if (c_1t != (uint32_t)N_FAULT || c_swap != (uint32_t)N_FAULT || c_1b < 9000u || c_2b < 8700u) {
        fprintf(stderr, "FAIL: fault detection below threshold!\n");
        return 1;
    }

    /* DRAM-resident realistic LLM projection GEMV [32768 x 6144] = 1,572,864 blocks (44 MB) */
    {
        const int M_big = 32768, K_big = 6144;
        const size_t nb_big = (size_t)M_big * (K_big / 128);
        awzeal_block_ptq1_0 *d_Wb = nullptr;
        float *d_xb = nullptr, *d_yb = nullptr;
        cudaMalloc(&d_Wb, nb_big * sizeof(awzeal_block_ptq1_0));
        cudaMalloc(&d_xb, K_big * sizeof(float));
        cudaMalloc(&d_yb, M_big * sizeof(float));
        /* Tile stamped blocks into d_Wb */
        for (size_t off = 0; off < nb_big; off += n_blocks) {
            size_t cnt = std::min(n_blocks, nb_big - off);
            cudaMemcpy(d_Wb + off, d_W_st, cnt * sizeof(awzeal_block_ptq1_0), cudaMemcpyDeviceToDevice);
        }
        cudaMemset(d_xb, 0, K_big * sizeof(float));
        cudaMemset(d_errs, 0, sizeof(uint32_t));
        const int g_big = (M_big + WARPS - 1) / WARPS;
        for (int i = 0; i < 10; i++) {
            k_awzeal_gemv_ptq1_verified<false, WARPS><<<g_big, WARPS * 32>>>(d_Wb, d_xb, d_yb, M_big, K_big, nullptr);
            k_awzeal_gemv_ptq1_verified<true,  WARPS><<<g_big, WARPS * 32>>>(d_Wb, d_xb, d_yb, M_big, K_big, d_errs);
        }
        cudaDeviceSynchronize();
        const int B_ITERS = 100;
        cudaEventRecord(e0);
        for (int i = 0; i < B_ITERS; i++)
            k_awzeal_gemv_ptq1_verified<false, WARPS><<<g_big, WARPS * 32>>>(d_Wb, d_xb, d_yb, M_big, K_big, nullptr);
        cudaEventRecord(e1);
        for (int i = 0; i < B_ITERS; i++)
            k_awzeal_gemv_ptq1_verified<true,  WARPS><<<g_big, WARPS * 32>>>(d_Wb, d_xb, d_yb, M_big, K_big, d_errs);
        cudaEventRecord(e2);
        cudaEventSynchronize(e2);
        float m0 = 0, m1 = 0;
        cudaEventElapsedTime(&m0, e0, e1);
        cudaEventElapsedTime(&m1, e1, e2);
        float u0 = m0 * 1000.0f / B_ITERS, u1 = m1 * 1000.0f / B_ITERS;
        double bm = (double)nb_big * 28.0 + (double)(K_big + M_big) * 4.0;
        uint32_t big_errs = 999;
        cudaMemcpy(&big_errs, d_errs, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        printf("RTX 5090 GEMV [32768x6144, %zu blks, %.1f MB]: unverified=%.2f us (%.1f GB/s) | verified=%.2f us (%.1f GB/s) | overhead=%+.2f%% | errs=%u\n",
               nb_big, bm / 1e6, u0, bm / (u0 * 1e3), u1, bm / (u1 * 1e3), ((u1 - u0) / u0) * 100.0f, big_errs);
        cudaFree(d_Wb); cudaFree(d_xb); cudaFree(d_yb);
    }

    /* ==================== PRIMITIVE 2 ==================== */
    printf("\n--- [PRIMITIVE 2] Mixed-Radix 3*2^k Butterflies & Complex Ch1/Ch2 RoPE ---\n");
    const int widths[3] = {1536, 3072, 6144};
    for (int wi = 0; wi < 3; wi++) {
        const int W = widths[wi];
        const int R = 64;
        std::vector<float> h_in(R * W), h_mid(R * W), h_rec(R * W);
        for (int i = 0; i < R * W; i++) h_in[i] = f_dist(rng);

        float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
        cudaMalloc(&d_a, R * W * sizeof(float));
        cudaMalloc(&d_b, R * W * sizeof(float));
        cudaMalloc(&d_c, R * W * sizeof(float));
        cudaMemcpy(d_a, h_in.data(), R * W * sizeof(float), cudaMemcpyHostToDevice);

        auto launch_w = [&](const float *src, float *dst) {
            if (W == 1536)      k_awzeal_mixed_radix_3x2k<512><<<R, 256>>>(src, dst, R);
            else if (W == 3072) k_awzeal_mixed_radix_3x2k<1024><<<R, 256>>>(src, dst, R);
            else                k_awzeal_mixed_radix_3x2k<2048><<<R, 256>>>(src, dst, R);
        };
        launch_w(d_a, d_b);
        launch_w(d_b, d_c);
        cudaDeviceSynchronize();

        cudaEventRecord(e0);
        for (int it = 0; it < 200; it++) launch_w(d_a, d_b);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms_t = 0.0f;
        cudaEventElapsedTime(&ms_t, e0, e1);

        cudaMemcpy(h_mid.data(), d_b, R * W * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_rec.data(), d_c, R * W * sizeof(float), cudaMemcpyDeviceToHost);

        double max_inv_err = 0.0, max_norm_err = 0.0;
        for (int r = 0; r < R; r++) {
            double n0 = 0.0, n1 = 0.0;
            for (int j = 0; j < W; j++) {
                double a = h_in[r * W + j], m = h_mid[r * W + j], c = h_rec[r * W + j];
                n0 += a * a; n1 += m * m;
                max_inv_err = fmax(max_inv_err, fabs(c - a));
            }
            max_norm_err = fmax(max_norm_err, fabs(sqrt(n1) / sqrt(n0) - 1.0));
        }
        printf("  Mixed-Radix T_%d (3*%d, R=%d): ||T^2 x - x||_inf=%.2e | norm_err=%.2e | latency=%.2f us\n",
               W, W / 3, R, max_inv_err, max_norm_err, (ms_t * 1000.0f) / 200.0f);
        if (max_inv_err > 1e-5 || max_norm_err > 1e-5) {
            fprintf(stderr, "FAIL: Mixed-Radix orthogonality failed!\n");
            return 1;
        }
        cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    }

    /* Complex Ch1 / Ch2 unitarity + inner-product invariance */
    const int N_GRP = 4096;
    std::vector<float> h_q(N_GRP * 6), h_k(N_GRP * 6), h_q1(N_GRP * 6), h_k1(N_GRP * 6), h_q2(N_GRP * 6);
    for (int i = 0; i < N_GRP * 6; i++) { h_q[i] = f_dist(rng); h_k[i] = f_dist(rng); }
    float *dq = nullptr, *dk = nullptr, *dq1 = nullptr, *dk1 = nullptr, *dq2 = nullptr;
    cudaMalloc(&dq, N_GRP * 6 * sizeof(float)); cudaMalloc(&dk, N_GRP * 6 * sizeof(float));
    cudaMalloc(&dq1, N_GRP * 6 * sizeof(float)); cudaMalloc(&dk1, N_GRP * 6 * sizeof(float));
    cudaMalloc(&dq2, N_GRP * 6 * sizeof(float));
    cudaMemcpy(dq, h_q.data(), N_GRP * 6 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dk, h_k.data(), N_GRP * 6 * sizeof(float), cudaMemcpyHostToDevice);
    int g_c = (N_GRP + 255) / 256;
    k_awzeal_chrestenson_rope_kv<+1><<<g_c, 256>>>(dq, dq1, N_GRP);
    k_awzeal_chrestenson_rope_kv<+1><<<g_c, 256>>>(dk, dk1, N_GRP);
    k_awzeal_chrestenson_rope_kv<-1><<<g_c, 256>>>(dq1, dq2, N_GRP);
    cudaDeviceSynchronize();
    cudaMemcpy(h_q1.data(), dq1, N_GRP * 6 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_k1.data(), dk1, N_GRP * 6 * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_q2.data(), dq2, N_GRP * 6 * sizeof(float), cudaMemcpyDeviceToHost);

    double max_ch_inv = 0.0, max_ip_err = 0.0;
    for (int g = 0; g < N_GRP; g++) {
        double ip0 = 0.0, ip1 = 0.0;
        for (int j = 0; j < 6; j++) {
            max_ch_inv = fmax(max_ch_inv, fabs(h_q2[g * 6 + j] - h_q[g * 6 + j]));
            ip0 += (double)h_q[g * 6 + j] * (double)h_k[g * 6 + j];
            ip1 += (double)h_q1[g * 6 + j] * (double)h_k1[g * 6 + j];
        }
        max_ip_err = fmax(max_ip_err, fabs(ip1 - ip0));
    }
    printf("  Complex Ch1/Ch2 RoPE (N_groups=%d): ||Ch2*Ch1*q - q||_inf=%.2e | |Re<Ch1 q,Ch1 k> - Re<q,k>|_inf=%.2e\n",
           N_GRP, max_ch_inv, max_ip_err);
    if (max_ch_inv > 1e-5 || max_ip_err > 1e-5) {
        fprintf(stderr, "FAIL: Complex Chrestenson unitarity failed!\n");
        return 1;
    }
    cudaFree(dq); cudaFree(dk); cudaFree(dq1); cudaFree(dk1); cudaFree(dq2);

    /* ==================== PRIMITIVE 3 ==================== */
    printf("\n--- [PRIMITIVE 3] CUDA-Graph-Safe Zero-Host-Sync Shadow-Ancilla Monitor ---\n");
    const int D_H = 3072, D_ANC = 256, V_ANC = 256;
    float *d_h = nullptr, *d_hp = nullptr, *d_log = nullptr;
    uint32_t *d_tstate = nullptr, *d_ctok = nullptr, *d_serr = nullptr;
    AwzealShadowSlot *h_ring = nullptr, *d_ring = nullptr;
    cudaMalloc(&d_h, D_H * sizeof(float));
    cudaMalloc(&d_hp, D_ANC * sizeof(float));
    cudaMalloc(&d_log, V_ANC * sizeof(float));
    cudaMalloc(&d_tstate, 2 * sizeof(uint32_t));
    cudaMalloc(&d_ctok, sizeof(uint32_t));
    cudaMalloc(&d_serr, sizeof(uint32_t));
    cudaMemset(d_hp, 0, D_ANC * sizeof(float));
    cudaMemset(d_tstate, 0, 2 * sizeof(uint32_t));
    cudaMemset(d_serr, 0, sizeof(uint32_t));
    cudaHostAlloc(&h_ring, AWZEAL_SHADOW_RING_SIZE * sizeof(AwzealShadowSlot), cudaHostAllocMapped);
    memset(h_ring, 0, AWZEAL_SHADOW_RING_SIZE * sizeof(AwzealShadowSlot));
    cudaHostGetDevicePointer(&d_ring, h_ring, 0);

    AwzealShadowConfig cfg{150.0f, 500.0f, 0.50f, 0.10f, 0.985f, 0.998f, 3u, 6u};

    /* Verify CUDA Graph capture & replay (zero host sync inside graph!) */
    std::vector<float> h_vec(D_H, 0.5f), h_logits(V_ANC, 0.0f);
    for (int i = 0; i < V_ANC; i++) h_logits[i] = f_dist(rng);
    cudaMemcpy(d_h, h_vec.data(), D_H * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_log, h_logits.data(), V_ANC * sizeof(float), cudaMemcpyHostToDevice);
    uint32_t tok0 = 42;
    cudaMemcpy(d_ctok, &tok0, sizeof(uint32_t), cudaMemcpyHostToDevice);

    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    k_awzeal_shadow_ancilla_step<<<1, 256, 0, stream>>>(
        d_h, D_H, d_hp, D_ANC, d_log, V_ANC, d_tstate, d_ctok, d_serr, d_ring, 0u, cfg
    );
    cudaStreamEndCapture(stream, &graph);
    cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0);

    cudaEventRecord(e0, stream);
    for (int it = 0; it < 200; it++) cudaGraphLaunch(graph_exec, stream);
    cudaEventRecord(e1, stream);
    cudaStreamSynchronize(stream);
    float ms_g = 0.0f;
    cudaEventElapsedTime(&ms_g, e0, e1);

    AwzealShadowSlot s0 = h_ring[0];
    printf("  CUDA-Graph Replay [healthy step 0]: verdict=%+d (cl=%+d sp=%+d en=%+d) a1=%u a2=%u l2=%.2f H=%.2f cos=%.3f latency=%.2f us\n",
           (int)s0.verdict, (int)s0.v_classical, (int)s0.v_superpos, (int)s0.v_entangle,
           s0.a1_tag, s0.a2_tag, s0.l2_norm, s0.entropy, s0.cosine_sim, (ms_g * 1000.0f) / 200.0f);
    if (s0.verdict != AWZEAL_TRIT_PASS || s0.ready_seq != 1u) {
        fprintf(stderr, "FAIL: healthy shadow-ancilla step did not PASS!\n");
        return 1;
    }

    /* Step 1: identical hidden state -> cosine lockup FAIL (-1) + LORA_CORRECTION */
    uint32_t tok1 = 99;
    cudaMemcpy(d_ctok, &tok1, sizeof(uint32_t), cudaMemcpyHostToDevice);
    k_awzeal_shadow_ancilla_step<<<1, 256>>>(d_h, D_H, d_hp, D_ANC, d_log, V_ANC, d_tstate, d_ctok, d_serr, d_ring, 1u, cfg);
    cudaDeviceSynchronize();
    AwzealShadowSlot s1 = h_ring[1];
    printf("  Step 1 [cosine lockup]:             verdict=%+d (cl=%+d sp=%+d en=%+d) cos=%.4f actions=0x%x\n",
           (int)s1.verdict, (int)s1.v_classical, (int)s1.v_superpos, (int)s1.v_entangle, s1.cosine_sim, s1.action_flags);
    if (s1.verdict != AWZEAL_TRIT_FAIL || s1.v_entangle != AWZEAL_TRIT_FAIL || !(s1.action_flags & AWZEAL_ACTION_LORA_CORRECTION)) {
        fprintf(stderr, "FAIL: cosine lockup not caught!\n");
        return 1;
    }

    /* Step 2: NaN injection -> classical FAIL (-1) + ABORT_STEP */
    h_vec[17] = NAN;
    cudaMemcpy(d_h, h_vec.data(), D_H * sizeof(float), cudaMemcpyHostToDevice);
    k_awzeal_shadow_ancilla_step<<<1, 256>>>(d_h, D_H, d_hp, D_ANC, d_log, V_ANC, d_tstate, d_ctok, d_serr, d_ring, 2u, cfg);
    cudaDeviceSynchronize();
    AwzealShadowSlot s2 = h_ring[2];
    printf("  Step 2 [NaN classical fault]:       verdict=%+d (cl=%+d sp=%+d en=%+d) actions=0x%x\n",
           (int)s2.verdict, (int)s2.v_classical, (int)s2.v_superpos, (int)s2.v_entangle, s2.action_flags);
    if (s2.verdict != AWZEAL_TRIT_FAIL || s2.v_classical != AWZEAL_TRIT_FAIL || !(s2.action_flags & AWZEAL_ACTION_ABORT_STEP)) {
        fprintf(stderr, "FAIL: NaN fault not caught!\n");
        return 1;
    }

    /* Step 3: Entropy collapse (peaked logit) -> superposition FAIL (-1) + REP_PENALTY_NUDGE */
    for (int i = 0; i < D_H; i++) h_vec[i] = f_dist(rng);
    std::fill(h_logits.begin(), h_logits.end(), -20.0f);
    h_logits[0] = 20.0f;
    cudaMemcpy(d_h, h_vec.data(), D_H * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_log, h_logits.data(), V_ANC * sizeof(float), cudaMemcpyHostToDevice);
    k_awzeal_shadow_ancilla_step<<<1, 256>>>(d_h, D_H, d_hp, D_ANC, d_log, V_ANC, d_tstate, d_ctok, d_serr, d_ring, 3u, cfg);
    cudaDeviceSynchronize();
    AwzealShadowSlot s3 = h_ring[3];
    printf("  Step 3 [entropy collapse]:          verdict=%+d (cl=%+d sp=%+d en=%+d) H=%.4f actions=0x%x\n",
           (int)s3.verdict, (int)s3.v_classical, (int)s3.v_superpos, (int)s3.v_entangle, s3.entropy, s3.action_flags);
    if (s3.verdict != AWZEAL_TRIT_FAIL || s3.v_superpos != AWZEAL_TRIT_FAIL || !(s3.action_flags & AWZEAL_ACTION_REP_PENALTY_NUDGE)) {
        fprintf(stderr, "FAIL: entropy collapse not caught!\n");
        return 1;
    }

    printf("\nALL 3 TERNARY QUANTUM-INSPIRED PRIMITIVES VERIFIED ON REAL RTX 5090 SILICON!\n");

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_h); cudaFree(d_hp); cudaFree(d_log); cudaFree(d_tstate); cudaFree(d_ctok); cudaFree(d_serr);
    cudaFreeHost(h_ring);
    cudaFree(d_W_un); cudaFree(d_W_st); cudaFree(d_x); cudaFree(d_y_un); cudaFree(d_y_st); cudaFree(d_errs);
    cudaFree(d_fault); cudaFree(d_yf);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    return 0;
}
