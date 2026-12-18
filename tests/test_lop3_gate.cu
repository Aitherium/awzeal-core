/*
 * test_lop3_gate.cu — LOP3-NET Zero-VRAM Compiled Logic-Gate Silicon Proof & Benchmark
 *
 * Build (RTX 5070 Blackwell sm_120, 0 errors, 0 warnings):
 *   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -gencode arch=compute_120,code=sm_120 \
 *       -I/var/home/wzns/dev/awzeal-core-lop3/src \
 *       /var/home/wzns/dev/awzeal-core-lop3/tests/test_lop3_gate.cu -o /tmp/test_lop3_gate
 *
 * Proves on live NVIDIA Blackwell silicon:
 *   1. Exhaustive 256-opcode hardware `lop3.b32` truth-table parity (0x00..0xFF, 32 lanes).
 *   2. Single-instruction `lop3.b32` bit-sliced `PTQ1_0` 3-bitplane ternary unpack & 1-hot
 *      fault detection parity against integer reference dot products.
 *   3. Bit-exact GPU (PTX `lop3.b32`) vs CPU (`awzeal_vpternlog_gate.h`) parity across
 *      131,072 samples for ThinkGate, MoE Hot-Expert Prefetch, and MicroSec Triage Gate
 *      with 0 bytes of VRAM weight storage.
 *   4. Live Blackwell throughput (billions of evaluations/sec & gate-ops/sec) and latency.
 */

#include "cuda/awzeal_lop3_gate.cuh"
#include "cpu/awzeal_vpternlog_gate.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CUDA_CHECK(expr)                                                                 \
    do {                                                                                 \
        cudaError_t _err = (expr);                                                       \
        if (_err != cudaSuccess) {                                                       \
            fprintf(stderr, "CUDA error at %s:%d: %s (%d)\n",                            \
                    __FILE__, __LINE__, cudaGetErrorString(_err), (int)_err);            \
            return 1;                                                                    \
        }                                                                                \
    } while (0)

/* ============================================================================
 * 1. Exhaustive Compile-Time All-256 `awzeal_lop3_b32<IMM8>` Hardware Test
 * ============================================================================ */

template <uint32_t BASE>
static __device__ __forceinline__ void eval_lop3_block16(
    uint32_t a, uint32_t b, uint32_t c, uint32_t *out
) {
    out[BASE +  0] = awzeal_lop3_b32<BASE +  0>(a, b, c);
    out[BASE +  1] = awzeal_lop3_b32<BASE +  1>(a, b, c);
    out[BASE +  2] = awzeal_lop3_b32<BASE +  2>(a, b, c);
    out[BASE +  3] = awzeal_lop3_b32<BASE +  3>(a, b, c);
    out[BASE +  4] = awzeal_lop3_b32<BASE +  4>(a, b, c);
    out[BASE +  5] = awzeal_lop3_b32<BASE +  5>(a, b, c);
    out[BASE +  6] = awzeal_lop3_b32<BASE +  6>(a, b, c);
    out[BASE +  7] = awzeal_lop3_b32<BASE +  7>(a, b, c);
    out[BASE +  8] = awzeal_lop3_b32<BASE +  8>(a, b, c);
    out[BASE +  9] = awzeal_lop3_b32<BASE +  9>(a, b, c);
    out[BASE + 10] = awzeal_lop3_b32<BASE + 10>(a, b, c);
    out[BASE + 11] = awzeal_lop3_b32<BASE + 11>(a, b, c);
    out[BASE + 12] = awzeal_lop3_b32<BASE + 12>(a, b, c);
    out[BASE + 13] = awzeal_lop3_b32<BASE + 13>(a, b, c);
    out[BASE + 14] = awzeal_lop3_b32<BASE + 14>(a, b, c);
    out[BASE + 15] = awzeal_lop3_b32<BASE + 15>(a, b, c);
}

__global__ void k_verify_all_256_lop3(
    uint32_t a, uint32_t b, uint32_t c, uint32_t * __restrict__ d_out
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        eval_lop3_block16<  0u>(a, b, c, d_out);
        eval_lop3_block16< 16u>(a, b, c, d_out);
        eval_lop3_block16< 32u>(a, b, c, d_out);
        eval_lop3_block16< 48u>(a, b, c, d_out);
        eval_lop3_block16< 64u>(a, b, c, d_out);
        eval_lop3_block16< 80u>(a, b, c, d_out);
        eval_lop3_block16< 96u>(a, b, c, d_out);
        eval_lop3_block16<112u>(a, b, c, d_out);
        eval_lop3_block16<128u>(a, b, c, d_out);
        eval_lop3_block16<144u>(a, b, c, d_out);
        eval_lop3_block16<160u>(a, b, c, d_out);
        eval_lop3_block16<176u>(a, b, c, d_out);
        eval_lop3_block16<192u>(a, b, c, d_out);
        eval_lop3_block16<208u>(a, b, c, d_out);
        eval_lop3_block16<224u>(a, b, c, d_out);
        eval_lop3_block16<240u>(a, b, c, d_out);
    }
}

/* ============================================================================
 * 2. Bit-Sliced PTQ1_0 3-Bitplane Ternary Unpack Verification Kernel
 * ============================================================================ */

struct Ptq1UnpackResult {
    uint32_t valid_mask;
    uint32_t pos_3p;
    uint32_t neg_3p;
    uint32_t pos_u2;
    uint32_t neg_u2;
    int32_t  dot32;
};

__global__ void k_verify_ptq1_3plane_unpack(
    const AwzealPtq1Bitplanes32 * __restrict__ d_bp,
    const uint32_t * __restrict__ d_act_sign,
    Ptq1UnpackResult * __restrict__ d_res,
    uint32_t n_slices
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_slices) return;
    AwzealPtq1Bitplanes32 bp = d_bp[tid];
    uint32_t asgn = d_act_sign[tid];

    /* Equivalent 2-bit shifted u = w + 1 representation: u_hi = p_pos, u_lo = p_zero */
    uint32_t u_hi = bp.p_pos;
    uint32_t u_lo = bp.p_zero;

    Ptq1UnpackResult r;
    r.valid_mask = awzeal_ptq1_3plane_valid_b32(bp.p_pos, bp.p_neg, bp.p_zero);
    r.pos_3p     = awzeal_ptq1_3plane_unpack_pos_b32(bp.p_pos, bp.p_neg, asgn);
    r.neg_3p     = awzeal_ptq1_3plane_unpack_neg_b32(bp.p_pos, bp.p_neg, asgn);
    r.pos_u2     = awzeal_ptq1_u2_unpack_pos_b32(u_hi, u_lo, asgn);
    r.neg_u2     = awzeal_ptq1_u2_unpack_neg_b32(u_hi, u_lo, asgn);
    r.dot32      = awzeal_ptq1_3plane_dot32_b32(bp.p_pos, bp.p_neg, asgn);
    d_res[tid] = r;
}

/* ============================================================================
 * 3. Compute-Roofline Register Benchmark Kernel (Zero Weight Loads)
 * ============================================================================ */

__global__ void k_bench_thinkgate_roofline(
    const AwzealLop3Input16 * __restrict__ d_in,
    uint32_t * __restrict__ d_out,
    uint32_t n_tiles,
    uint32_t unroll_reps
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tiles) return;
    AwzealLop3Input16 x = d_in[tid];
    uint32_t acc = 0u;
    for (uint32_t r = 0u; r < unroll_reps; ++r) {
        uint32_t v = awzeal_lop3_thinkgate_eval_inline(x);
        acc ^= v;
        x.w[0] ^= v;
        x.w[7] ^= (v << 1) | (v >> 31);
    }
    d_out[tid] = acc;
}

__global__ void k_bench_prefetch_roofline(
    const AwzealLop3Input16 * __restrict__ d_in,
    AwzealLop3Mask8 * __restrict__ d_out,
    uint32_t n_tiles,
    uint32_t unroll_reps
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tiles) return;
    AwzealLop3Input16 x = d_in[tid];
    AwzealLop3Mask8 acc = {{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}};
    for (uint32_t r = 0u; r < unroll_reps; ++r) {
        AwzealLop3Mask8 m = awzeal_lop3_expert_prefetch_eval_inline(x);
        for (int e = 0; e < 8; ++e) acc.m[e] ^= m.m[e];
        x.w[0] ^= m.m[0];
        x.w[1] ^= m.m[4];
    }
    d_out[tid] = acc;
}

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== AWZEAL LOP3-NET ZERO-VRAM LOGIC-GATE ENGINE — LIVE SILICON PROOF ===\n");
    printf("GPU: %s (sm_%d%d, %.2f GiB VRAM, %d SMs)\n",
           prop.name, prop.major, prop.minor,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
           prop.multiProcessorCount);
    printf("Compiled weight VRAM allocated: 0 bytes (all truth tables baked in LOP3.LUT imm8)\n\n");

    std::mt19937 rng(20261218u);

    /* ---- Test 1: Exhaustive 256-opcode hardware LOP3.B32 truth-table verification ---- */
    {
        uint32_t a = 0xF0F0A55Au;
        uint32_t b = 0xCCCC3C69u;
        uint32_t c = 0xAAAA96C3u;
        uint32_t *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_out, 256 * sizeof(uint32_t)));
        k_verify_all_256_lop3<<<1, 1>>>(a, b, c, d_out);
        CUDA_CHECK(cudaDeviceSynchronize());

        uint32_t h_out[256];
        CUDA_CHECK(cudaMemcpy(h_out, d_out, 256 * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_out));

        int errs = 0;
        for (uint32_t imm = 0u; imm < 256u; ++imm) {
            uint32_t ref = awzeal_lop3_eval_scalar_u32(a, b, c, imm);
            if (h_out[imm] != ref) {
                fprintf(stderr, "FAIL: LOP3<0x%02X> gpu=0x%08X != ref=0x%08X\n", imm, h_out[imm], ref);
                ++errs;
            }
        }
        printf("[1/4] Exhaustive 256-opcode LOP3.B32 hardware truth table (8,192 lane-ops): %s (errs=%d)\n",
               errs == 0 ? "PASS" : "FAIL", errs);
        if (errs != 0) return 1;
    }

    /* ---- Test 2: Bit-sliced 1-instruction PTQ1_0 3-bitplane ternary unpack ---- */
    {
        const uint32_t N_SLICES = 4096u; /* 1,024 full 128-trit PTQ1_0 blocks */
        std::vector<AwzealPtq1Bitplanes32> h_bp(N_SLICES);
        std::vector<uint32_t> h_asgn(N_SLICES);
        std::vector<int32_t> h_ref_dot(N_SLICES);
        std::vector<uint32_t> h_expect_valid(N_SLICES);

        for (uint32_t s = 0u; s < N_SLICES; ++s) {
            int8_t trits[32];
            uint32_t asgn = rng();
            int32_t dot = 0;
            for (uint32_t i = 0u; i < 32u; ++i) {
                int t = (int)(rng() % 3u) - 1;
                trits[i] = (int8_t)t;
                int x_sgn = ((asgn >> i) & 1u) ? -1 : +1;
                dot += t * x_sgn;
            }
            AwzealPtq1Bitplanes32 bp = awzeal_ptq1_pack_3bitplane32(trits);
            uint32_t expect_valid = 0xFFFFFFFFu;
            /* Inject single-bit fault on last 512 slices to prove 1-instruction fault detection */
            if (s >= N_SLICES - 512u) {
                uint32_t fault_lane = s & 31u;
                bp.p_zero ^= (1u << fault_lane);
                expect_valid ^= (1u << fault_lane);
            }
            h_bp[s] = bp;
            h_asgn[s] = asgn;
            h_ref_dot[s] = dot;
            h_expect_valid[s] = expect_valid;
        }

        AwzealPtq1Bitplanes32 *d_bp = nullptr;
        uint32_t *d_asgn = nullptr;
        Ptq1UnpackResult *d_res = nullptr;
        CUDA_CHECK(cudaMalloc(&d_bp, N_SLICES * sizeof(AwzealPtq1Bitplanes32)));
        CUDA_CHECK(cudaMalloc(&d_asgn, N_SLICES * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_res, N_SLICES * sizeof(Ptq1UnpackResult)));
        CUDA_CHECK(cudaMemcpy(d_bp, h_bp.data(), N_SLICES * sizeof(AwzealPtq1Bitplanes32), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_asgn, h_asgn.data(), N_SLICES * sizeof(uint32_t), cudaMemcpyHostToDevice));

        k_verify_ptq1_3plane_unpack<<<(N_SLICES + 255u) / 256u, 256u>>>(d_bp, d_asgn, d_res, N_SLICES);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<Ptq1UnpackResult> h_res(N_SLICES);
        CUDA_CHECK(cudaMemcpy(h_res.data(), d_res, N_SLICES * sizeof(Ptq1UnpackResult), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_bp));
        CUDA_CHECK(cudaFree(d_asgn));
        CUDA_CHECK(cudaFree(d_res));

        int errs = 0;
        for (uint32_t s = 0u; s < N_SLICES; ++s) {
            if (h_res[s].valid_mask != h_expect_valid[s]) ++errs;
            if (s < N_SLICES - 512u) {
                uint32_t cpu_pos = awzeal_ptq1_3plane_unpack_pos_cpu(h_bp[s].p_pos, h_bp[s].p_neg, h_asgn[s]);
                uint32_t cpu_neg = awzeal_ptq1_3plane_unpack_neg_cpu(h_bp[s].p_pos, h_bp[s].p_neg, h_asgn[s]);
                if (h_res[s].pos_3p != cpu_pos || h_res[s].neg_3p != cpu_neg) ++errs;
                if (h_res[s].pos_u2 != cpu_pos || h_res[s].neg_u2 != cpu_neg) ++errs;
                if (h_res[s].dot32 != h_ref_dot[s]) ++errs;
            }
        }
        printf("[2/4] PTQ1_0 3-bitplane 1-instruction LOP3 unpack (4,096 slices, 512 faults): %s (errs=%d)\n",
               errs == 0 ? "PASS" : "FAIL", errs);
        if (errs != 0) return 1;
    }

    /* ---- Test 3: Bit-Exact GPU vs CPU Parity across 131,072 samples (4,096 tiles) ---- */
    const uint32_t PARITY_TILES = 4096u;
    std::vector<AwzealLop3Input16> h_in(PARITY_TILES);
    for (uint32_t t = 0u; t < PARITY_TILES; ++t) {
        for (int f = 0; f < 16; ++f) h_in[t].w[f] = rng();
    }

    AwzealLop3Input16 *d_in = nullptr;
    uint32_t *d_tg_inline = nullptr, *d_tg_body = nullptr;
    AwzealLop3Mask8 *d_ep_inline = nullptr, *d_ep_body = nullptr;
    AwzealLop3QuadOut *d_ms_out = nullptr;

    CUDA_CHECK(cudaMalloc(&d_in, PARITY_TILES * sizeof(AwzealLop3Input16)));
    CUDA_CHECK(cudaMalloc(&d_tg_inline, PARITY_TILES * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_tg_body, PARITY_TILES * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ep_inline, PARITY_TILES * sizeof(AwzealLop3Mask8)));
    CUDA_CHECK(cudaMalloc(&d_ep_body, PARITY_TILES * sizeof(AwzealLop3Mask8)));
    CUDA_CHECK(cudaMalloc(&d_ms_out, PARITY_TILES * sizeof(AwzealLop3QuadOut)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), PARITY_TILES * sizeof(AwzealLop3Input16), cudaMemcpyHostToDevice));

    uint32_t grid = (PARITY_TILES + 255u) / 256u;
    awzeal_lop3_thinkgate_eval_kernel<<<grid, 256u>>>(d_in, d_tg_inline, PARITY_TILES);
    awzeal_lop3_thinkgate_reg_kernel<<<1, 1>>>(h_in[0], d_tg_body);
    awzeal_lop3_expert_prefetch_kernel<<<grid, 256u>>>(d_in, d_ep_inline, PARITY_TILES);
    awzeal_lop3_expert_prefetch_reg_kernel<<<1, 1>>>(h_in[0], d_ep_body);
    awzeal_lop3_microsec_eval_kernel<<<grid, 256u>>>(d_in, d_ms_out, PARITY_TILES);
    AwzealLop3QuadOut *d_ms_reg = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ms_reg, sizeof(AwzealLop3QuadOut)));
    awzeal_lop3_microsec_reg_kernel<<<1, 1>>>(h_in[0], d_ms_reg);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint32_t> h_tg_inline(PARITY_TILES);
    uint32_t h_tg_reg = 0u;
    std::vector<AwzealLop3Mask8> h_ep_inline(PARITY_TILES);
    AwzealLop3Mask8 h_ep_reg{};
    std::vector<AwzealLop3QuadOut> h_ms_out(PARITY_TILES);
    AwzealLop3QuadOut h_ms_reg{};
    CUDA_CHECK(cudaMemcpy(h_tg_inline.data(), d_tg_inline, PARITY_TILES * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_tg_reg, d_tg_body, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ep_inline.data(), d_ep_inline, PARITY_TILES * sizeof(AwzealLop3Mask8), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_ep_reg, d_ep_body, sizeof(AwzealLop3Mask8), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ms_out.data(), d_ms_out, PARITY_TILES * sizeof(AwzealLop3QuadOut), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_ms_reg, d_ms_reg, sizeof(AwzealLop3QuadOut), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_ms_reg));

    int tg_errs = 0, ep_errs = 0, ms_errs = 0;
    for (uint32_t t = 0u; t < PARITY_TILES; ++t) {
        uint32_t cpu_tg = awzeal_lop3_thinkgate_eval_u32(h_in[t].w);
        if (h_tg_inline[t] != cpu_tg) ++tg_errs;
        if (t == 0u && h_tg_reg != cpu_tg) ++tg_errs;

        uint32_t cpu_ep[8];
        awzeal_lop3_expert_prefetch_eval_u32(h_in[t].w, cpu_ep);
        for (int e = 0; e < 8; ++e) {
            if (h_ep_inline[t].m[e] != cpu_ep[e]) ++ep_errs;
            if (t == 0u && h_ep_reg.m[e] != cpu_ep[e]) ++ep_errs;
        }

        uint32_t cpu_lo = 0u, cpu_hi = 0u;
        awzeal_lop3_microsec_eval_u32(h_in[t].w, &cpu_lo, &cpu_hi);
        if (h_ms_out[t].cls_lo != cpu_lo || h_ms_out[t].cls_hi != cpu_hi) ++ms_errs;
        if (t == 0u && (h_ms_reg.cls_lo != cpu_lo || h_ms_reg.cls_hi != cpu_hi)) ++ms_errs;
    }

    printf("[3/4] GPU vs CPU bit-exact parity (131,072 samples/net):\n");
    printf("      ThinkGate (%d gates)       : %s (errs=%d)\n",
           AWZEAL_LOP3_THINKGATE_TOTAL_GATES, tg_errs == 0 ? "PASS" : "FAIL", tg_errs);
    printf("      MoE Prefetch (%d gates)    : %s (errs=%d)\n",
           AWZEAL_LOP3_EXPERT_PREFETCH_TOTAL_GATES, ep_errs == 0 ? "PASS" : "FAIL", ep_errs);
    printf("      MicroSec Triage (%d gates) : %s (errs=%d)\n",
           AWZEAL_LOP3_MICROSEC_TOTAL_GATES, ms_errs == 0 ? "PASS" : "FAIL", ms_errs);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_tg_inline));
    CUDA_CHECK(cudaFree(d_tg_body));
    CUDA_CHECK(cudaFree(d_ep_inline));
    CUDA_CHECK(cudaFree(d_ep_body));
    CUDA_CHECK(cudaFree(d_ms_out));

    if (tg_errs != 0 || ep_errs != 0 || ms_errs != 0) return 1;

    /* ---- Test 4: Live Blackwell Throughput (Gevals/s, GGOP/s) & Latency Benchmark ---- */
    const uint32_t BENCH_TILES = 65536u; /* 2,097,152 parallel evaluations per pass */
    std::vector<AwzealLop3Input16> h_bench(BENCH_TILES);
    for (uint32_t t = 0u; t < BENCH_TILES; ++t) {
        for (int f = 0; f < 16; ++f) h_bench[t].w[f] = rng();
    }

    AwzealLop3Input16 *d_bin = nullptr;
    uint32_t *d_bout = nullptr;
    AwzealLop3Mask8 *d_epout = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bin, BENCH_TILES * sizeof(AwzealLop3Input16)));
    CUDA_CHECK(cudaMalloc(&d_bout, BENCH_TILES * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_epout, BENCH_TILES * sizeof(AwzealLop3Mask8)));
    CUDA_CHECK(cudaMemcpy(d_bin, h_bench.data(), BENCH_TILES * sizeof(AwzealLop3Input16), cudaMemcpyHostToDevice));

    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    const uint32_t bgrid = (BENCH_TILES + 255u) / 256u;
    const int WARMUP = 20;
    const int ITERS = 200;

    /* 4a. Streaming batch ThinkGate (full VRAM input load + 320-gate LOP3 + output store) */
    for (int i = 0; i < WARMUP; ++i) awzeal_lop3_thinkgate_eval_kernel<<<bgrid, 256u>>>(d_bin, d_bout, BENCH_TILES);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev_start));
    for (int i = 0; i < ITERS; ++i) awzeal_lop3_thinkgate_eval_kernel<<<bgrid, 256u>>>(d_bin, d_bout, BENCH_TILES);
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    float ms_tg_stream = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_tg_stream, ev_start, ev_stop));

    double tg_stream_evals = (double)BENCH_TILES * 32.0 * (double)ITERS;
    double tg_stream_gevals_s = tg_stream_evals / ((double)ms_tg_stream * 1e6);
    double tg_stream_ggop_s = tg_stream_gevals_s * (double)AWZEAL_LOP3_THINKGATE_TOTAL_GATES;

    /* 4b. Compute-roofline in-register ThinkGate (64 passes/thread) */
    const uint32_t ROOFLINE_REPS = 64u;
    for (int i = 0; i < 10; ++i) k_bench_thinkgate_roofline<<<bgrid, 256u>>>(d_bin, d_bout, BENCH_TILES, ROOFLINE_REPS);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev_start));
    for (int i = 0; i < 50; ++i) k_bench_thinkgate_roofline<<<bgrid, 256u>>>(d_bin, d_bout, BENCH_TILES, ROOFLINE_REPS);
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    float ms_tg_roof = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_tg_roof, ev_start, ev_stop));

    double tg_roof_evals = (double)BENCH_TILES * 32.0 * (double)ROOFLINE_REPS * 50.0;
    double tg_roof_gevals_s = tg_roof_evals / ((double)ms_tg_roof * 1e6);
    double tg_roof_tgop_s = (tg_roof_gevals_s * (double)AWZEAL_LOP3_THINKGATE_TOTAL_GATES) / 1000.0;

    /* 4c. Compute-roofline MoE Hot-Expert Prefetch (64 passes/thread) */
    for (int i = 0; i < 10; ++i) k_bench_prefetch_roofline<<<bgrid, 256u>>>(d_bin, d_epout, BENCH_TILES, ROOFLINE_REPS);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev_start));
    for (int i = 0; i < 50; ++i) k_bench_prefetch_roofline<<<bgrid, 256u>>>(d_bin, d_epout, BENCH_TILES, ROOFLINE_REPS);
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    float ms_ep_roof = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_ep_roof, ev_start, ev_stop));

    double ep_roof_evals = (double)BENCH_TILES * 32.0 * (double)ROOFLINE_REPS * 50.0;
    double ep_roof_gevals_s = ep_roof_evals / ((double)ms_ep_roof * 1e6);
    double ep_roof_tgop_s = (ep_roof_gevals_s * (double)AWZEAL_LOP3_EXPERT_PREFETCH_TOTAL_GATES) / 1000.0;

    /* 4d. Low-latency 1-warp (1,024 parallel evaluations) ThinkGate launch latency */
    const int LAT_ITERS = 500;
    for (int i = 0; i < 50; ++i) awzeal_lop3_thinkgate_eval_kernel<<<1, 32u>>>(d_bin, d_bout, 32u);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev_start));
    for (int i = 0; i < LAT_ITERS; ++i) awzeal_lop3_thinkgate_eval_kernel<<<1, 32u>>>(d_bin, d_bout, 32u);
    CUDA_CHECK(cudaEventRecord(ev_stop));
    CUDA_CHECK(cudaEventSynchronize(ev_stop));
    float ms_lat = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_lat, ev_start, ev_stop));
    double us_per_warp_launch = ((double)ms_lat * 1000.0) / (double)LAT_ITERS;
    double ns_per_eval_warp = (us_per_warp_launch * 1000.0) / 1024.0;

    printf("\n[4/4] Live Blackwell sm_%d%d Throughput & Latency Benchmark:\n", prop.major, prop.minor);
    printf("      ThinkGate streaming (2.10M evals/launch): %.2f Gevals/s | %.2f GGOP/s | %.2f us/launch\n",
           tg_stream_gevals_s, tg_stream_ggop_s, ((double)ms_tg_stream * 1000.0) / ITERS);
    printf("      ThinkGate roofline  (in-register LOP3)  : %.2f Gevals/s | %.2f TGOP/s\n",
           tg_roof_gevals_s, tg_roof_tgop_s);
    printf("      MoE Prefetch roofline (8 clusters/eval) : %.2f Gevals/s | %.2f TGOP/s\n",
           ep_roof_gevals_s, ep_roof_tgop_s);
    printf("      1-warp batch (1,024 evals) latency      : %.2f us/launch (%.2f ns/eval)\n",
           us_per_warp_launch, ns_per_eval_warp);

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));
    CUDA_CHECK(cudaFree(d_bin));
    CUDA_CHECK(cudaFree(d_bout));
    CUDA_CHECK(cudaFree(d_epout));

    printf("\nALL LOP3-NET ZERO-VRAM SILICON TESTS PASSED!\n");
    return 0;
}
