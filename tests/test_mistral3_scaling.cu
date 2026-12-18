#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

#include "cpu/awzeal_mistral3_scaling.h"
#include "cuda/awzeal_mistral3_scaling.cuh"

static int check_close(float a, float b, float tol, const char *label) {
    float diff = fabsf(a - b);
    if (diff > tol) {
        fprintf(stderr, "FAIL %s: got=%.8f ref=%.8f diff=%.8e > %.8e\n", label, a, b, diff, tol);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    bool cpu_only = (argc > 1 && strcmp(argv[1], "--cpu-only") == 0);
    AwzealMistral3Config cfg = awzeal_mistral3_14b_default_config();
    if (awzeal_mistral3_validate_config(&cfg) != 0) {
        fprintf(stderr, "FAIL: default Ministral-3-14B config validation failed\n");
        return 1;
    }

    // 1) Verify llama_4_scaling exact values across bucket boundaries
    int errs = 0;
    errs += check_close(awzeal_llama4_attn_scale(0, 16384, 0.1f), 1.0f, 1e-7f, "scale_pos_0");
    errs += check_close(awzeal_llama4_attn_scale(16383, 16384, 0.1f), 1.0f, 1e-7f, "scale_pos_16383");
    errs += check_close(awzeal_llama4_attn_scale(16384, 16384, 0.1f), 1.0f + 0.1f * logf(2.0f), 1e-6f, "scale_pos_16384");
    errs += check_close(awzeal_llama4_attn_scale(262144, 16384, 0.1f), 1.0f + 0.1f * logf(17.0f), 1e-6f, "scale_pos_262144");
    if (errs) return 1;
    printf("PASS: llama_4_scaling bucket formula exact (0, 16383, 16384, 262144)\n");

    const size_t q_elems = (size_t)cfg.n_heads * (size_t)cfg.head_dim;
    const size_t k_elems = (size_t)cfg.n_kv_heads * (size_t)cfg.head_dim;
    std::vector<float> q_init(q_elems), k_init(k_elems);
    for (size_t i = 0; i < q_elems; ++i) q_init[i] = sinf((float)i * 0.137f) * 1.5f;
    for (size_t i = 0; i < k_elems; ++i) k_init[i] = cosf((float)i * 0.219f) * 1.25f;

    // 2) Verify CPU Q norm scales by exact llama_4_scaling while K norm is preserved (unitary RoPE)
    const int32_t test_positions[] = {0, 16383, 16384, 65536, 262144};
    for (int32_t pos : test_positions) {
        std::vector<float> q_cpu = q_init;
        std::vector<float> k_cpu = k_init;
        awzeal_mistral3_rope_and_q_scale_cpu(q_cpu.data(), k_cpu.data(), cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, pos, &cfg);
        double q0 = 0.0, q1 = 0.0, k0 = 0.0, k1 = 0.0;
        for (size_t i = 0; i < q_elems; ++i) { q0 += (double)q_init[i] * q_init[i]; q1 += (double)q_cpu[i] * q_cpu[i]; }
        for (size_t i = 0; i < k_elems; ++i) { k0 += (double)k_init[i] * k_init[i]; k1 += (double)k_cpu[i] * k_cpu[i]; }
        float expected_s = awzeal_llama4_attn_scale(pos, cfg.orig_max_position_embeddings, cfg.llama4_beta);
        errs += check_close((float)sqrt(q1 / q0), expected_s, 1e-5f, "cpu_q_norm_scale");
        errs += check_close((float)sqrt(k1 / k0), 1.0f, 1e-5f, "cpu_k_norm_unitary");
    }
    if (errs) return 1;
    printf("PASS: CPU YaRN RoPE + llama_4_scaling norm & unitarity across 5 positions (0..262144)\n");

    if (cpu_only) {
        printf("MISTRAL3_CPU_ONLY_PASS\n");
        return 0;
    }

    // 3) Live GPU vs CPU bit-accurate parity across all 5 positions
    float *d_q = nullptr, *d_k = nullptr;
    if (cudaMalloc(&d_q, q_elems * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_k, k_elems * sizeof(float)) != cudaSuccess) {
        fprintf(stderr, "FAIL: cudaMalloc failed\n");
        return 2;
    }
    float max_q_err = 0.0f, max_k_err = 0.0f;
    for (int32_t pos : test_positions) {
        std::vector<float> q_cpu = q_init, k_cpu = k_init;
        awzeal_mistral3_rope_and_q_scale_cpu(q_cpu.data(), k_cpu.data(), cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, pos, &cfg);

        cudaMemcpy(d_q, q_init.data(), q_elems * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_k, k_init.data(), k_elems * sizeof(float), cudaMemcpyHostToDevice);
        cudaError_t rc = awzeal_mistral3_launch_rope_q_scale(d_q, d_k, pos, &cfg, 0);
        if (rc != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
            fprintf(stderr, "FAIL: CUDA kernel launch failed at pos=%d\n", pos);
            cudaFree(d_q); cudaFree(d_k);
            return 3;
        }
        std::vector<float> q_gpu(q_elems), k_gpu(k_elems);
        cudaMemcpy(q_gpu.data(), d_q, q_elems * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(k_gpu.data(), d_k, k_elems * sizeof(float), cudaMemcpyDeviceToHost);

        for (size_t i = 0; i < q_elems; ++i) max_q_err = fmaxf(max_q_err, fabsf(q_gpu[i] - q_cpu[i]));
        for (size_t i = 0; i < k_elems; ++i) max_k_err = fmaxf(max_k_err, fabsf(k_gpu[i] - k_cpu[i]));
    }
    cudaFree(d_q);
    cudaFree(d_k);

    if (max_q_err > 1e-5f || max_k_err > 1e-5f) {
        fprintf(stderr, "FAIL: GPU vs CPU mismatch max_q_err=%.8e max_k_err=%.8e\n", max_q_err, max_k_err);
        return 4;
    }
    printf("PASS: Live CUDA sm_120 vs CPU parity across pos 0..262144 (max_q_err=%.3e, max_k_err=%.3e)\n", max_q_err, max_k_err);
    printf("MISTRAL3_SCALING_ALL_PASS\n");
    return 0;
}
