/* SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 *
 * test_gpu_sync_and_hybrid_moe.cu — Live RTX Silicon Verification Suite for
 *   src/cuda/awzeal_gpu_sync.cuh + src/cpu/awzeal_cpu_moe.{h,c}:
 *
 *   1. Live dlopen("libcuda.so.1") cuStreamWriteValue64/WaitValue64 probe &
 *      200-iteration GPU <-> CPU doorbell round-trip latency (zero -lcuda link)
 *   2. Conditional publish_kernel: 0 us CPU wake on GPU cache hit (0 doorbells!)
 *   3. Single CUDA Graph capture & multi-replay (publish -> WaitValue64 -> combine)
 *   4. Clean zero-SM-spin cudaLaunchHostFunc fallback path verification
 *   5. WSL LockedFetch staging safe path (skip on count==0 + unpinned->pinned copy)
 *   6. Device-side q* stochastic-rounding hybrid LRU split kernel (disjoint routes,
 *      BY_RECENCY priority, stochastic cache warmup vs min-wait stall)
 *   7. End-to-end Hybrid CPU + GPU MoE dispatch parity (F32 & BF16 inside 1 CUDA Graph)
 *   8. Live compact overlapped PCIe H2D + CPU MoE benchbw micro-calibrator
 *
 * VRAM Budget: strictly compact (<= 4 MiB total GPU allocations) to coexist safely
 * with live awzeal-v2-5070.service (~11.2 / 12.2 GiB VRAM on RTX 5070 Laptop GPU).
 *
 * Compile & run (zero -lcuda static link!):
 *   /usr/local/cuda/bin/nvcc -O3 -arch=sm_89 -Isrc \
 *       tests/test_gpu_sync_and_hybrid_moe.cu src/cpu/awzeal_cpu_moe.c \
 *       -lpthread -ldl -lm -o /tmp/test_gpu_sync_and_hybrid_moe
 *   /tmp/test_gpu_sync_and_hybrid_moe
 */
#include "cuda/awzeal_gpu_sync.cuh"
#include "cpu/awzeal_cpu_moe.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { \
        g_pass++; \
    } else { \
        g_fail++; \
        fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

#define CUDA_OK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        g_fail++; \
        fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(_e)); \
        return; \
    } \
} while (0)

static uint64_t g_rng = 0x517CC1B727220A95ULL;
static uint32_t rng_u32() {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return static_cast<uint32_t>((x * 0x2545F4914F6CDD1DULL) >> 32);
}
static float rng_f32() {
    return (static_cast<float>(rng_u32() & 0xFFFFu) / 32768.0f) - 1.0f;
}

static uint64_t host_now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

/* Simple exact GPU MoE expert kernel for resident (GPU-assigned) routes:
 * computes y_gpu[t, h] = sum_{k: gpu_slots[t,k] >= 0} gpu_w[t,k] * (W_down[s] @ (silu(W_gate[s]@x) * (W_up[s]@x))) */
__global__ static void k_gpu_moe_resident_f32(
    const float * __restrict__ x,          /* [B, H] */
    const int32_t * __restrict__ gpu_slots,/* [B, top_k] */
    const float * __restrict__ gpu_w,      /* [B, top_k] */
    const float * __restrict__ w_gate,     /* [cache_slots, I, H] */
    const float * __restrict__ w_up,       /* [cache_slots, I, H] */
    const float * __restrict__ w_down,     /* [cache_slots, H, I] */
    float * __restrict__ out,              /* [B, H] */
    int B, int top_k, int H, int I
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H) return;
    int t = idx / H;
    int h = idx % H;
    const float *xt = x + t * H;
    float sum = 0.0f;
    for (int k = 0; k < top_k; k++) {
        int s = gpu_slots[t * top_k + k];
        float rw = gpu_w[t * top_k + k];
        if (s < 0 || rw == 0.0f) continue;
        const float *wg = w_gate + static_cast<size_t>(s) * I * H;
        const float *wu = w_up   + static_cast<size_t>(s) * I * H;
        const float *wd = w_down + static_cast<size_t>(s) * H * I + static_cast<size_t>(h) * I;
        float dv = 0.0f;
        for (int i = 0; i < I; i++) {
            const float *wgi = wg + static_cast<size_t>(i) * H;
            const float *wui = wu + static_cast<size_t>(i) * H;
            float gv = 0.0f, uv = 0.0f;
            for (int j = 0; j < H; j++) {
                float xv = xt[j];
                gv += wgi[j] * xv;
                uv += wui[j] * xv;
            }
            float silu = gv / (1.0f + expf(-gv));
            dv += wd[i] * (silu * uv);
        }
        sum += rw * dv;
    }
    out[idx] = sum;
}

__global__ static void k_gpu_moe_resident_bf16(
    const uint16_t * __restrict__ x,
    const int32_t * __restrict__ gpu_slots,
    const float * __restrict__ gpu_w,
    const uint16_t * __restrict__ w_gate,
    const uint16_t * __restrict__ w_up,
    const uint16_t * __restrict__ w_down,
    uint16_t * __restrict__ out,
    int B, int top_k, int H, int I
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H) return;
    int t = idx / H;
    int h = idx % H;
    const uint16_t *xt = x + t * H;
    float sum = 0.0f;
    for (int k = 0; k < top_k; k++) {
        int s = gpu_slots[t * top_k + k];
        float rw = gpu_w[t * top_k + k];
        if (s < 0 || rw == 0.0f) continue;
        const uint16_t *wg = w_gate + static_cast<size_t>(s) * I * H;
        const uint16_t *wu = w_up   + static_cast<size_t>(s) * I * H;
        const uint16_t *wd = w_down + static_cast<size_t>(s) * H * I + static_cast<size_t>(h) * I;
        float dv = 0.0f;
        for (int i = 0; i < I; i++) {
            const uint16_t *wgi = wg + static_cast<size_t>(i) * H;
            const uint16_t *wui = wu + static_cast<size_t>(i) * H;
            float gv = 0.0f, uv = 0.0f;
            for (int j = 0; j < H; j++) {
                float xv = awzeal_dev_bf16_to_f32(xt[j]);
                gv += awzeal_dev_bf16_to_f32(wgi[j]) * xv;
                uv += awzeal_dev_bf16_to_f32(wui[j]) * xv;
            }
            float silu = gv / (1.0f + expf(-gv));
            dv += awzeal_dev_bf16_to_f32(wd[i]) * (silu * uv);
        }
        sum += rw * dv;
    }
    out[idx] = awzeal_dev_f32_to_bf16(sum);
}

static void ref_all_experts_f32(
    const float *x, const int32_t *ids, const float *w,
    const float *w_gate, const float *w_up, const float *w_down,
    float *out, int B, int top_k, int H, int I
) {
    std::vector<float> mid(I);
    for (int t = 0; t < B; t++) {
        float *yt = out + t * H;
        memset(yt, 0, sizeof(float) * H);
        const float *xt = x + t * H;
        for (int k = 0; k < top_k; k++) {
            int e = ids[t * top_k + k];
            float rw = w[t * top_k + k];
            const float *wg = w_gate + static_cast<size_t>(e) * I * H;
            const float *wu = w_up   + static_cast<size_t>(e) * I * H;
            const float *wd = w_down + static_cast<size_t>(e) * H * I;
            for (int i = 0; i < I; i++) {
                double gv = 0.0, uv = 0.0;
                for (int j = 0; j < H; j++) {
                    gv += static_cast<double>(wg[i * H + j]) * xt[j];
                    uv += static_cast<double>(wu[i * H + j]) * xt[j];
                }
                mid[i] = static_cast<float>((gv / (1.0 + exp(-gv))) * uv);
            }
            for (int h = 0; h < H; h++) {
                double dv = 0.0;
                for (int i = 0; i < I; i++) dv += static_cast<double>(wd[h * I + i]) * mid[i];
                yt[h] += static_cast<float>(static_cast<double>(rw) * dv);
            }
        }
    }
}

/* ---- Test 1: Live dlopen Stream-Memop Doorbell Round-Trip Latency ---- */
static void test_doorbell_roundtrip_latency(cudaStream_t stream) {
    AwzealGpuDoorbell db;
    CUDA_OK(awzeal_gpu_doorbell_init(&db, stream, 0));
    CHECK(db.memops_available == 1 && db.use_fallback == 0,
          "dlopen cuStreamWriteValue64/WaitValue64 probe failed on RTX GPU!");

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> served{0};
    std::atomic<uint64_t> last_task{0};

    std::thread responder([&] {
        while (!stop.load(std::memory_order_relaxed)) {
            uint64_t t = awzeal_gpu_doorbell_cpu_poll(&db);
            if (t != 0ULL) {
                last_task.store(t, std::memory_order_relaxed);
                served.fetch_add(1, std::memory_order_relaxed);
                awzeal_gpu_doorbell_cpu_done(&db);
            } else {
                awzeal_gpu_sync_host_relax();
            }
        }
        awzeal_gpu_doorbell_cpu_done(&db);
    });

    const int warmup = 20;
    const int iters = 200;
    std::vector<double> us_samples;
    us_samples.reserve(iters);

    for (int i = 0; i < warmup + iters; i++) {
        uint64_t task = awzeal_doorbell_pack_task(static_cast<uint32_t>(i & 63), 1u);
        uint64_t t0 = host_now_ns();
        CUDA_OK(awzeal_gpu_doorbell_submit(&db, stream, task));
        CUDA_OK(awzeal_gpu_doorbell_wait(&db, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        uint64_t dt = host_now_ns() - t0;
        if (i >= warmup) us_samples.push_back(static_cast<double>(dt) * 1e-3);
    }

    stop.store(true, std::memory_order_release);
    responder.join();

    std::sort(us_samples.begin(), us_samples.end());
    double min_us = us_samples.front();
    double med_us = us_samples[us_samples.size() / 2];
    double p95_us = us_samples[(us_samples.size() * 95) / 100];

    CHECK(served.load() == static_cast<uint64_t>(warmup + iters),
          "served mismatch: %llu", static_cast<unsigned long long>(served.load()));
    CHECK(db.memop_submits == static_cast<uint64_t>(warmup + iters) && db.fallback_submits == 0,
          "expected pure memops submits");

    printf("[PASS] Test 1: Live dlopen cuStreamWriteValue64/WaitValue64 doorbell (%d trips): min=%.2f us, median=%.2f us, p95=%.2f us\n",
           iters, min_us, med_us, p95_us);

    awzeal_gpu_doorbell_destroy(&db);
}

/* ---- Test 2 & 3 & 7: Conditional Skip + CUDA Graph + End-to-End Hybrid MoE Parity ---- */
static void test_hybrid_e2e_f32_and_graph(cudaStream_t stream, int force_fallback, const char *label) {
    const int E = 8, cache_slots = 4, top_k = 4, H = 128, I = 128, B = 2;

    /* Host expert banks (all E experts) */
    std::vector<float> h_wg(static_cast<size_t>(E) * I * H);
    std::vector<float> h_wu(static_cast<size_t>(E) * I * H);
    std::vector<float> h_wd(static_cast<size_t>(E) * H * I);
    for (size_t i = 0; i < h_wg.size(); i++) {
        h_wg[i] = rng_f32() * 0.25f;
        h_wu[i] = rng_f32() * 0.25f;
        h_wd[i] = rng_f32() * 0.25f;
    }

    /* GPU resident cache holds experts {0, 1, 2, 3} in slots {0, 1, 2, 3}.
     * Experts {4, 5, 6, 7} are non-resident -> computed on CPU via doorbell! */
    float *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
    size_t gpu_bank_bytes = static_cast<size_t>(cache_slots) * I * H * sizeof(float);
    CUDA_OK(cudaMalloc(&d_wg, gpu_bank_bytes));
    CUDA_OK(cudaMalloc(&d_wu, gpu_bank_bytes));
    CUDA_OK(cudaMalloc(&d_wd, gpu_bank_bytes));
    CUDA_OK(cudaMemcpy(d_wg, h_wg.data(), gpu_bank_bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_wu, h_wu.data(), gpu_bank_bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_wd, h_wd.data(), gpu_bank_bytes, cudaMemcpyHostToDevice));

    /* Mapped pinned IO block */
    void *h_io_x = nullptr, *h_io_ids = nullptr, *h_io_w = nullptr, *h_io_y = nullptr;
    void *d_io_x = nullptr, *d_io_ids = nullptr, *d_io_w = nullptr, *d_io_y = nullptr;
    CUDA_OK(cudaHostAlloc(&h_io_x,   B * H * sizeof(float),   cudaHostAllocPortable | cudaHostAllocMapped));
    CUDA_OK(cudaHostAlloc(&h_io_ids, B * top_k * sizeof(int32_t), cudaHostAllocPortable | cudaHostAllocMapped));
    CUDA_OK(cudaHostAlloc(&h_io_w,   B * top_k * sizeof(float),   cudaHostAllocPortable | cudaHostAllocMapped));
    CUDA_OK(cudaHostAlloc(&h_io_y,   B * H * sizeof(float),   cudaHostAllocPortable | cudaHostAllocMapped));
    CUDA_OK(cudaHostGetDevicePointer(&d_io_x,   h_io_x,   0));
    CUDA_OK(cudaHostGetDevicePointer(&d_io_ids, h_io_ids, 0));
    CUDA_OK(cudaHostGetDevicePointer(&d_io_w,   h_io_w,   0));
    CUDA_OK(cudaHostGetDevicePointer(&d_io_y,   h_io_y,   0));

    AwzealGpuDoorbell db;
    CUDA_OK(awzeal_gpu_doorbell_init(&db, stream, force_fallback));

    awzeal_moe_layer_bank_t bank = { h_wg.data(), h_wu.data(), h_wd.data(), AWZEAL_MOE_FMT_F32, 0 };
    awzeal_cpu_moe_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.num_layers = 1;
    cfg.num_experts = E;
    cfg.top_k = top_k;
    cfg.hidden = H;
    cfg.inter = I;
    cfg.max_tokens = B;
    cfg.enable_spin_wait = 1;
    cfg.enable_doorbell = 1;
    cfg.doorbell = db.host_words;
    cfg.io.x = h_io_x;
    cfg.io.ids = static_cast<const int32_t *>(h_io_ids);
    cfg.io.weights = static_cast<const float *>(h_io_w);
    cfg.io.y = h_io_y;
    cfg.io.io_is_bf16 = 0;

    awzeal_cpu_moe_pool_t *pool = awzeal_cpu_moe_pool_create(&cfg, &bank);
    CHECK(pool != NULL, "%s: cpu moe pool create failed", label);

    /* Device input/output tensors */
    float *d_x = nullptr, *d_out = nullptr, *d_gpu_w = nullptr, *d_all_w = nullptr;
    int32_t *d_gpu_slots = nullptr, *d_cpu_ids = nullptr;
    CUDA_OK(cudaMalloc(&d_x, B * H * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_out, B * H * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_gpu_w, B * top_k * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_all_w, B * top_k * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_gpu_slots, B * top_k * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_cpu_ids, B * top_k * sizeof(int32_t)));

    /* Capture ONE CUDA graph for the entire hybrid MoE step:
     *   1. publish_kernel (copies x/cpu_ids/w & rings doorbell ONLY if any cpu_id >= 0)
     *   2. GPU resident MoE kernel (overlaps with CPU MoE computation!)
     *   3. doorbell_wait (cuStreamWaitValue64(done >= 1) or host-func fallback)
     *   4. combine_kernel (accumulates volatile io_y into d_out) */
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    const uint64_t task = awzeal_doorbell_pack_task(0u, static_cast<uint32_t>(B));

    CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CUDA_OK(awzeal_launch_publish_f32(
        stream, &db, d_x, d_cpu_ids, d_all_w, B * H, B * top_k,
        static_cast<float *>(d_io_x), static_cast<int32_t *>(d_io_ids),
        static_cast<float *>(d_io_w), task));
    k_gpu_moe_resident_f32<<<(B * H + 127) / 128, 128, 0, stream>>>(
        d_x, d_gpu_slots, d_gpu_w, d_wg, d_wu, d_wd, d_out, B, top_k, H, I);
    CUDA_OK(awzeal_gpu_doorbell_wait(&db, stream));
    CUDA_OK(awzeal_launch_combine_f32(
        stream, &db, d_out, static_cast<const float *>(d_io_y), B * H, 1));
    CUDA_OK(cudaStreamEndCapture(stream, &graph));
    CUDA_OK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    /* (A) Hybrid split replays (2 GPU resident + 2 CPU overflow experts per token) */
    int32_t full_ids[8]  = { 0, 5, 2, 7,   1, 4, 3, 6 };
    int32_t gpu_slots[8] = { 0,-1, 2,-1,   1,-1, 3,-1 };
    int32_t cpu_ids[8]   = {-1, 5,-1, 7,  -1, 4,-1, 6 };
    float   all_w[8]     = { 0.35f, 0.25f, 0.20f, 0.20f,   0.15f, 0.40f, 0.30f, 0.15f };
    float   gpu_w[8]     = { 0.35f, 0.00f, 0.20f, 0.00f,   0.15f, 0.00f, 0.30f, 0.00f };

    CUDA_OK(cudaMemcpy(d_gpu_slots, gpu_slots, sizeof(gpu_slots), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_cpu_ids,   cpu_ids,   sizeof(cpu_ids),   cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_all_w,     all_w,     sizeof(all_w),     cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_gpu_w,     gpu_w,     sizeof(gpu_w),     cudaMemcpyHostToDevice));

    std::vector<float> h_x(B * H), h_out(B * H), h_ref(B * H);
    double worst_err = 0.0;
    uint64_t db_before = awzeal_cpu_moe_doorbells_served(pool);

    const int replays = 10;
    for (int r = 0; r < replays; r++) {
        for (int i = 0; i < B * H; i++) h_x[i] = rng_f32() * 0.6f;
        CUDA_OK(cudaMemcpy(d_x, h_x.data(), B * H * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaGraphLaunch(graph_exec, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaMemcpy(h_out.data(), d_out, B * H * sizeof(float), cudaMemcpyDeviceToHost));

        ref_all_experts_f32(h_x.data(), full_ids, all_w, h_wg.data(), h_wu.data(), h_wd.data(),
                            h_ref.data(), B, top_k, H, I);
        for (int i = 0; i < B * H; i++) {
            double e = fabs(static_cast<double>(h_out[i]) - static_cast<double>(h_ref[i]));
            if (e > worst_err) worst_err = e;
        }
    }
    uint64_t db_after_hybrid = awzeal_cpu_moe_doorbells_served(pool);
    CHECK(db_after_hybrid - db_before == static_cast<uint64_t>(replays),
          "%s: expected %d doorbells, got %llu", label, replays,
          static_cast<unsigned long long>(db_after_hybrid - db_before));
    CHECK(worst_err < 1e-4, "%s: hybrid graph parity error %g >= 1e-4", label, worst_err);

    /* (B) Conditional skip on 100% GPU cache hit (all cpu_ids = -1) => 0 CPU wakes! */
    int32_t hit_ids[8]   = { 0, 1, 2, 3,   3, 2, 1, 0 };
    int32_t no_cpu[8]    = {-1,-1,-1,-1,  -1,-1,-1,-1 };
    CUDA_OK(cudaMemcpy(d_gpu_slots, hit_ids, sizeof(hit_ids), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_cpu_ids,   no_cpu,  sizeof(no_cpu),  cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_gpu_w,     all_w,   sizeof(all_w),   cudaMemcpyHostToDevice));

    uint64_t db_before_hit = awzeal_cpu_moe_doorbells_served(pool);
    const int hit_iters = 50;
    uint64_t t0_hit = host_now_ns();
    for (int r = 0; r < hit_iters; r++) {
        CUDA_OK(cudaGraphLaunch(graph_exec, stream));
    }
    CUDA_OK(cudaStreamSynchronize(stream));
    double avg_hit_us = static_cast<double>(host_now_ns() - t0_hit) * 1e-3 / hit_iters;

    uint64_t db_after_hit = awzeal_cpu_moe_doorbells_served(pool);
    int32_t has_cpu_host = -1;
    CUDA_OK(cudaMemcpy(&has_cpu_host, db.d_has_cpu, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_out.data(), d_out, B * H * sizeof(float), cudaMemcpyDeviceToHost));
    ref_all_experts_f32(h_x.data(), hit_ids, all_w, h_wg.data(), h_wu.data(), h_wd.data(),
                        h_ref.data(), B, top_k, H, I);
    double hit_err = 0.0;
    for (int i = 0; i < B * H; i++) {
        double e = fabs(static_cast<double>(h_out[i]) - static_cast<double>(h_ref[i]));
        if (e > hit_err) hit_err = e;
    }

    CHECK(db_after_hit == db_before_hit,
          "%s: GPU cache hit woke CPU %llu times (expected 0)!",
          label, static_cast<unsigned long long>(db_after_hit - db_before_hit));
    CHECK(has_cpu_host == 0 && awzeal_flag_load_acquire(&db.host_words->done) == 1,
          "%s: skip path left has_cpu=%d done=%lld", label, has_cpu_host,
          static_cast<long long>(awzeal_flag_load_acquire(&db.host_words->done)));
    CHECK(hit_err < 1e-4, "%s: cache-hit parity error %g", label, hit_err);

    printf("[PASS] Test (%s): 10 CUDA-graph hybrid replays max|diff|=%.3e | 50 GPU-hit replays: 0 CPU wakes (%.2f us/step, max|diff|=%.3e)\n",
           label, worst_err, avg_hit_us, hit_err);

    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);
    awzeal_cpu_moe_pool_destroy(pool);
    awzeal_gpu_doorbell_destroy(&db);
    cudaFree(d_cpu_ids); cudaFree(d_gpu_slots); cudaFree(d_all_w); cudaFree(d_gpu_w); cudaFree(d_out); cudaFree(d_x);
    cudaFreeHost(h_io_y); cudaFreeHost(h_io_w); cudaFreeHost(h_io_ids); cudaFreeHost(h_io_x);
    cudaFree(d_wd); cudaFree(d_wu); cudaFree(d_wg);
}

/* ---- Test 7b: BF16 End-to-End Hybrid Parity ---- */
static void test_hybrid_e2e_bf16(cudaStream_t stream) {
    const int E = 4, cache_slots = 2, top_k = 4, H = 128, I = 128, B = 1;
    std::vector<float> f_wg(E * I * H), f_wu(E * I * H), f_wd(E * H * I), f_x(B * H);
    std::vector<uint16_t> b_wg(E * I * H), b_wu(E * I * H), b_wd(E * H * I), b_x(B * H);
    for (size_t i = 0; i < f_wg.size(); i++) {
        f_wg[i] = rng_f32() * 0.25f;
        f_wu[i] = rng_f32() * 0.25f;
        f_wd[i] = rng_f32() * 0.25f;
    }
    for (int i = 0; i < B * H; i++) f_x[i] = rng_f32() * 0.5f;
    awzeal_f32_to_bf16_vec(f_wg.data(), b_wg.data(), f_wg.size());
    awzeal_f32_to_bf16_vec(f_wu.data(), b_wu.data(), f_wu.size());
    awzeal_f32_to_bf16_vec(f_wd.data(), b_wd.data(), f_wd.size());
    awzeal_f32_to_bf16_vec(f_x.data(),  b_x.data(),  f_x.size());
    /* Align reference inputs to exact BF16 values */
    awzeal_bf16_to_f32_vec(b_wg.data(), f_wg.data(), f_wg.size());
    awzeal_bf16_to_f32_vec(b_wu.data(), f_wu.data(), f_wu.size());
    awzeal_bf16_to_f32_vec(b_wd.data(), f_wd.data(), f_wd.size());
    awzeal_bf16_to_f32_vec(b_x.data(),  f_x.data(),  f_x.size());

    uint16_t *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr, *d_x = nullptr, *d_out = nullptr;
    size_t gb = static_cast<size_t>(cache_slots) * I * H * sizeof(uint16_t);
    CUDA_OK(cudaMalloc(&d_wg, gb));
    CUDA_OK(cudaMalloc(&d_wu, gb));
    CUDA_OK(cudaMalloc(&d_wd, gb));
    CUDA_OK(cudaMalloc(&d_x, B * H * sizeof(uint16_t)));
    CUDA_OK(cudaMalloc(&d_out, B * H * sizeof(uint16_t)));
    CUDA_OK(cudaMemcpy(d_wg, b_wg.data(), gb, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_wu, b_wu.data(), gb, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_wd, b_wd.data(), gb, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_x,  b_x.data(),  B * H * sizeof(uint16_t), cudaMemcpyHostToDevice));

    int32_t *d_gpu_slots = nullptr, *d_cpu_ids = nullptr;
    float *d_gpu_w = nullptr, *d_all_w = nullptr;
    CUDA_OK(cudaMalloc(&d_gpu_slots, top_k * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_cpu_ids,   top_k * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_gpu_w,     top_k * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_all_w,     top_k * sizeof(float)));

    int32_t full_ids[4]  = { 0, 2, 1, 3 };
    int32_t gpu_slots[4] = { 0,-1, 1,-1 };
    int32_t cpu_ids[4]   = {-1, 2,-1, 3 };
    float   all_w[4]     = { 0.30f, 0.25f, 0.25f, 0.20f };
    float   gpu_w[4]     = { 0.30f, 0.00f, 0.25f, 0.00f };
    CUDA_OK(cudaMemcpy(d_gpu_slots, gpu_slots, sizeof(gpu_slots), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_cpu_ids,   cpu_ids,   sizeof(cpu_ids),   cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_all_w,     all_w,     sizeof(all_w),     cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_gpu_w,     gpu_w,     sizeof(gpu_w),     cudaMemcpyHostToDevice));

    void *h_io_x = nullptr, *h_io_ids = nullptr, *h_io_w = nullptr, *h_io_y = nullptr;
    void *d_io_x = nullptr, *d_io_ids = nullptr, *d_io_w = nullptr, *d_io_y = nullptr;
    CUDA_OK(cudaHostAlloc(&h_io_x,   B * H * sizeof(uint16_t), cudaHostAllocPortable | cudaHostAllocMapped));
    CUDA_OK(cudaHostAlloc(&h_io_ids, top_k * sizeof(int32_t),  cudaHostAllocPortable | cudaHostAllocMapped));
    CUDA_OK(cudaHostAlloc(&h_io_w,   top_k * sizeof(float),    cudaHostAllocPortable | cudaHostAllocMapped));
    CUDA_OK(cudaHostAlloc(&h_io_y,   B * H * sizeof(uint16_t), cudaHostAllocPortable | cudaHostAllocMapped));
    CUDA_OK(cudaHostGetDevicePointer(&d_io_x,   h_io_x,   0));
    CUDA_OK(cudaHostGetDevicePointer(&d_io_ids, h_io_ids, 0));
    CUDA_OK(cudaHostGetDevicePointer(&d_io_w,   h_io_w,   0));
    CUDA_OK(cudaHostGetDevicePointer(&d_io_y,   h_io_y,   0));

    AwzealGpuDoorbell db;
    CUDA_OK(awzeal_gpu_doorbell_init(&db, stream, 0));
    awzeal_moe_layer_bank_t bank = { b_wg.data(), b_wu.data(), b_wd.data(), AWZEAL_MOE_FMT_BF16, 0 };
    awzeal_cpu_moe_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.num_layers = 1; cfg.num_experts = E; cfg.top_k = top_k; cfg.hidden = H; cfg.inter = I; cfg.max_tokens = B;
    cfg.enable_spin_wait = 1; cfg.enable_doorbell = 1; cfg.doorbell = db.host_words;
    cfg.io.x = h_io_x; cfg.io.ids = static_cast<const int32_t *>(h_io_ids);
    cfg.io.weights = static_cast<const float *>(h_io_w); cfg.io.y = h_io_y; cfg.io.io_is_bf16 = 1;

    awzeal_cpu_moe_pool_t *pool = awzeal_cpu_moe_pool_create(&cfg, &bank);
    CHECK(pool != NULL, "BF16 pool create failed");

    uint64_t task = awzeal_doorbell_pack_task(0u, 1u);
    CUDA_OK(awzeal_launch_publish_bf16(stream, &db, d_x, d_cpu_ids, d_all_w, B * H, top_k,
        static_cast<uint16_t *>(d_io_x), static_cast<int32_t *>(d_io_ids), static_cast<float *>(d_io_w), task));
    k_gpu_moe_resident_bf16<<<1, 128, 0, stream>>>(d_x, d_gpu_slots, d_gpu_w, d_wg, d_wu, d_wd, d_out, B, top_k, H, I);
    CUDA_OK(awzeal_gpu_doorbell_wait(&db, stream));
    CUDA_OK(awzeal_launch_combine_bf16(stream, &db, d_out, static_cast<const uint16_t *>(d_io_y), B * H, 1));
    CUDA_OK(cudaStreamSynchronize(stream));

    std::vector<uint16_t> b_out(B * H);
    std::vector<float> h_out(B * H), h_ref(B * H);
    CUDA_OK(cudaMemcpy(b_out.data(), d_out, B * H * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    awzeal_bf16_to_f32_vec(b_out.data(), h_out.data(), B * H);
    ref_all_experts_f32(f_x.data(), full_ids, all_w, f_wg.data(), f_wu.data(), f_wd.data(), h_ref.data(), B, top_k, H, I);

    double max_err = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < B * H; i++) {
        double e = fabs(static_cast<double>(h_out[i]) - static_cast<double>(h_ref[i]));
        if (e > max_err) max_err = e;
        dot += static_cast<double>(h_out[i]) * h_ref[i];
        na  += static_cast<double>(h_out[i]) * h_out[i];
        nb  += static_cast<double>(h_ref[i]) * h_ref[i];
    }
    double cos_v = dot / (sqrt(na) * sqrt(nb));
    CHECK(max_err < 2e-2 && cos_v > 0.9998, "BF16 hybrid parity failed: max_err=%g cos=%.6f", max_err, cos_v);
    printf("[PASS] Test 7b (BF16 hybrid E2E): max|diff|=%.3e, cosine=%.7f\n", max_err, cos_v);

    awzeal_cpu_moe_pool_destroy(pool);
    awzeal_gpu_doorbell_destroy(&db);
    cudaFreeHost(h_io_y); cudaFreeHost(h_io_w); cudaFreeHost(h_io_ids); cudaFreeHost(h_io_x);
    cudaFree(d_all_w); cudaFree(d_gpu_w); cudaFree(d_cpu_ids); cudaFree(d_gpu_slots);
    cudaFree(d_out); cudaFree(d_x); cudaFree(d_wd); cudaFree(d_wu); cudaFree(d_wg);
}

/* ---- Test 5: WSL LockedFetch Safe Staging Path ---- */
static void test_wsl_locked_fetch_staging(cudaStream_t stream) {
    const int num_rows = 8, max_rows = 4;
    const size_t row_bytes = 4096;
    std::vector<uint8_t> unpinned_bank(num_rows * row_bytes);
    for (int r = 0; r < num_rows; r++) {
        for (size_t j = 0; j < row_bytes; j++) {
            unpinned_bank[r * row_bytes + j] = static_cast<uint8_t>((r * 37 + j * 13) & 0xFFu);
        }
    }

    uint8_t *pinned_staging = nullptr;
    CUDA_OK(cudaHostAlloc(&pinned_staging, max_rows * row_bytes, cudaHostAllocPortable));
    memset(pinned_staging, 0, max_rows * row_bytes);

    int64_t *d_num = nullptr;
    int32_t *d_src = nullptr;
    CUDA_OK(cudaMalloc(&d_num, sizeof(int64_t)));
    CUDA_OK(cudaMalloc(&d_src, max_rows * sizeof(int32_t)));

    AwzealLockedFetchChannel ch;
    CUDA_OK(awzeal_locked_fetch_init(&ch, max_rows, stream, 0));

    std::atomic<bool> stop{false};
    std::atomic<int64_t> staged_calls{0};
    std::thread copier([&] {
        while (!stop.load(std::memory_order_relaxed)) {
            int64_t n = awzeal_locked_fetch_host_service_once(&ch, unpinned_bank.data(), pinned_staging, row_bytes);
            if (n >= 0) staged_calls.fetch_add(1, std::memory_order_relaxed);
            else awzeal_gpu_sync_host_relax();
        }
        awzeal_gpu_doorbell_cpu_done(&ch.db);
    });

    /* (A) Zero-row skip: must NOT wake copier */
    int64_t zero = 0;
    CUDA_OK(cudaMemcpy(d_num, &zero, sizeof(zero), cudaMemcpyHostToDevice));
    CUDA_OK(awzeal_locked_fetch_publish_and_wait(&ch, stream, 0u, d_num, d_src));
    CUDA_OK(cudaStreamSynchronize(stream));
    CHECK(staged_calls.load() == 0, "LockedFetch count=0 woke copier!");

    /* (B) Stage 3 scattered rows {6, 2, 7} from unpinned bank -> pinned staging */
    int64_t three = 3;
    int32_t req[3] = { 6, 2, 7 };
    CUDA_OK(cudaMemcpy(d_num, &three, sizeof(three), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_src, req, sizeof(req), cudaMemcpyHostToDevice));
    CUDA_OK(awzeal_locked_fetch_publish_and_wait(&ch, stream, 0u, d_num, d_src));
    CUDA_OK(cudaStreamSynchronize(stream));

    stop.store(true, std::memory_order_release);
    copier.join();

    int match = 1;
    for (int i = 0; i < 3; i++) {
        if (memcmp(pinned_staging + i * row_bytes, unpinned_bank.data() + req[i] * row_bytes, row_bytes) != 0) {
            match = 0;
        }
    }
    CHECK(staged_calls.load() == 1 && match, "LockedFetch staged copy mismatch (calls=%lld)",
          static_cast<long long>(staged_calls.load()));
    printf("[PASS] Test 5: WSL LockedFetch staging verified (count=0 zero-wake + 3x4KiB unpinned->pinned byte-exact)\n");

    awzeal_locked_fetch_destroy(&ch);
    cudaFree(d_src); cudaFree(d_num);
    cudaFreeHost(pinned_staging);
}

/* ---- Test 6: Device-Side q* Stochastic-Rounding Hybrid LRU Split Kernel ---- */
static void test_device_hybrid_lru_split(cudaStream_t stream) {
    const int num_experts = 64, cache_size = 16, num_active = 4;
    int32_t *d_ids = nullptr, *d_slot_for_id = nullptr, *d_id_of_slot = nullptr;
    int32_t *d_evict = nullptr, *d_src = nullptr, *d_cpu_ids = nullptr;
    int64_t *d_usage = nullptr, *d_step = nullptr, *d_recency = nullptr;
    int64_t *d_num_idx = nullptr, *d_num_miss = nullptr;
    float *d_w = nullptr, *d_gpu_w = nullptr;

    CUDA_OK(cudaMalloc(&d_ids, num_active * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_slot_for_id, num_experts * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_id_of_slot, cache_size * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_usage, cache_size * sizeof(int64_t)));
    CUDA_OK(cudaMalloc(&d_step, sizeof(int64_t)));
    CUDA_OK(cudaMalloc(&d_recency, num_experts * sizeof(int64_t)));
    CUDA_OK(cudaMalloc(&d_evict, num_experts * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_src, num_experts * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_num_idx, sizeof(int64_t)));
    CUDA_OK(cudaMalloc(&d_num_miss, sizeof(int64_t)));
    CUDA_OK(cudaMalloc(&d_cpu_ids, num_active * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_w, num_active * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_gpu_w, num_active * sizeof(float)));

    std::vector<int32_t> init_sfi(num_experts, -1);
    std::vector<int32_t> init_ios(cache_size, -1);
    std::vector<int64_t> init_zero_c(cache_size, 0);
    std::vector<int64_t> init_zero_e(num_experts, 0);
    float w_in[4] = { 0.4f, 0.3f, 0.2f, 0.1f };
    CUDA_OK(cudaMemcpy(d_w, w_in, sizeof(w_in), cudaMemcpyHostToDevice));

    /* Compare stochastic (round_mode=0) vs min-wait (round_mode=1) on GPU with f=0.225, 2 misses */
    uint32_t frac_q16 = awzeal_qstar_frac_to_q16(0.225);
    int64_t total_stoch_fetches = 0, total_minwait_fetches = 0;
    int disjoint_ok = 1;

    for (int mode = 0; mode <= 1; mode++) {
        int64_t zero = 0;
        CUDA_OK(cudaMemcpy(d_slot_for_id, init_sfi.data(), num_experts * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_id_of_slot,  init_ios.data(), cache_size * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_usage,       init_zero_c.data(), cache_size * sizeof(int64_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_recency,     init_zero_e.data(), num_experts * sizeof(int64_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_step,        &zero, sizeof(int64_t), cudaMemcpyHostToDevice));

        /* Pre-seed slots 0,1 with experts 0,1 so every step has 2 hits + 2 misses */
        int32_t s0 = 0, s1 = 1;
        CUDA_OK(cudaMemcpy(d_slot_for_id + 0, &s0, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_slot_for_id + 1, &s1, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_id_of_slot + 0,  &s0, sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_id_of_slot + 1,  &s1, sizeof(int32_t), cudaMemcpyHostToDevice));

        for (int t = 0; t < 40; t++) {
            int e2 = 2 + ((t * 2) % 60);
            int e3 = 3 + ((t * 2) % 60);
            int32_t ids_in[4] = { 0, 1, e2, e3 };
            CUDA_OK(cudaMemcpy(d_ids, ids_in, sizeof(ids_in), cudaMemcpyHostToDevice));
            CUDA_OK(awzeal_launch_moe_hybrid_split(
                stream, d_ids, d_slot_for_id, d_id_of_slot, d_usage, d_step, d_recency,
                d_w, d_evict, d_src, d_num_idx, d_num_miss, d_cpu_ids, d_gpu_w,
                0, num_active, num_experts, cache_size, num_active, frac_q16, mode, 1, 0, 0xCAFEBABEULL));
            CUDA_OK(cudaStreamSynchronize(stream));

            int64_t nf = 0;
            int32_t g_out[4], c_out[4];
            float gw_out[4];
            CUDA_OK(cudaMemcpy(&nf, d_num_idx, sizeof(int64_t), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(g_out, d_ids, sizeof(g_out), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(c_out, d_cpu_ids, sizeof(c_out), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(gw_out, d_gpu_w, sizeof(gw_out), cudaMemcpyDeviceToHost));

            for (int k = 0; k < 4; k++) {
                bool on_gpu = (g_out[k] >= 0);
                bool on_cpu = (c_out[k] >= 0);
                if (on_gpu == on_cpu) disjoint_ok = 0;
                if (on_gpu && fabsf(gw_out[k] - w_in[k]) > 1e-6f) disjoint_ok = 0;
                if (on_cpu && gw_out[k] != 0.0f) disjoint_ok = 0;
            }
            if (mode == 0) total_stoch_fetches += nf;
            else total_minwait_fetches += nf;
        }
    }

    CHECK(disjoint_ok, "GPU/CPU route partition was not strictly disjoint!");
    CHECK(total_minwait_fetches == 0, "expected min-wait GPU stall == 0, got %lld",
          static_cast<long long>(total_minwait_fetches));
    CHECK(total_stoch_fetches > 0, "expected stochastic GPU warmup > 0, got %lld",
          static_cast<long long>(total_stoch_fetches));

    printf("[PASS] Test 6: Device k_awzeal_moe_hybrid_split verified (disjoint routes=OK, stochastic fetches=%lld vs min-wait=%lld over 40 steps)\n",
           static_cast<long long>(total_stoch_fetches), static_cast<long long>(total_minwait_fetches));

    cudaFree(d_gpu_w); cudaFree(d_w); cudaFree(d_cpu_ids); cudaFree(d_num_miss); cudaFree(d_num_idx);
    cudaFree(d_src); cudaFree(d_evict); cudaFree(d_recency); cudaFree(d_step); cudaFree(d_usage);
    cudaFree(d_id_of_slot); cudaFree(d_slot_for_id); cudaFree(d_ids);
}

/* ---- Test 8: Live Compact Overlapped PCIe H2D + CPU MoE benchbw ---- */
struct CudaH2dBenchCtx {
    void        *pinned_src;
    void        *dev_dst;
    size_t       bytes;
    cudaStream_t stream;
};

static int cuda_h2d_step_cb(void *arg, size_t *out_bytes) {
    auto *c = static_cast<CudaH2dBenchCtx *>(arg);
    if (cudaMemcpyAsync(c->dev_dst, c->pinned_src, c->bytes, cudaMemcpyHostToDevice, c->stream) != cudaSuccess)
        return -1;
    if (cudaStreamSynchronize(c->stream) != cudaSuccess) return -1;
    *out_bytes = c->bytes;
    return 0;
}

static void test_live_overlapped_benchbw(cudaStream_t stream) {
    const int E = 16, top_k = 4, H = 512, I = 256;
    const size_t rb_h = awzeal_moe_row_bytes(AWZEAL_MOE_FMT_PTQ1_0, H);
    const size_t rb_i = awzeal_moe_row_bytes(AWZEAL_MOE_FMT_PTQ1_0, I);
    std::vector<uint8_t> w_gate(static_cast<size_t>(E) * 2 * I * rb_h, 0);
    std::vector<uint8_t> w_down(static_cast<size_t>(E) * H * rb_i, 0);

    awzeal_moe_layer_bank_t bank = { w_gate.data(), nullptr, w_down.data(), AWZEAL_MOE_FMT_PTQ1_0, 1 };
    awzeal_cpu_moe_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.num_layers = 1; cfg.num_experts = E; cfg.top_k = top_k; cfg.hidden = H; cfg.inter = I; cfg.max_tokens = 1;
    cfg.enable_spin_wait = 1;

    awzeal_cpu_moe_pool_t *pool = awzeal_cpu_moe_pool_create(&cfg, &bank);
    CHECK(pool != NULL, "live benchbw pool create failed");

    /* Compact 2 MiB GPU buffer so we stay tiny alongside live awzeal-v2-5070.service */
    CudaH2dBenchCtx h2d;
    h2d.bytes = 2 * 1024 * 1024;
    h2d.stream = stream;
    CUDA_OK(cudaHostAlloc(&h2d.pinned_src, h2d.bytes, cudaHostAllocPortable));
    CUDA_OK(cudaMalloc(&h2d.dev_dst, h2d.bytes));
    memset(h2d.pinned_src, 0x3C, h2d.bytes);

    awzeal_benchbw_result_t res;
    CHECK(awzeal_benchbw_calibrate(pool, 0, 4, 16, 0.20, cuda_h2d_step_cb, &h2d, &res) == 0,
          "live benchbw_calibrate failed");
    CHECK(res.pcie_overlap_gbs > 0.5 && res.cpu_overlap_gbs > 0.5 &&
          res.qstar_frac > 0.0 && res.qstar_frac < 1.0,
          "live benchbw produced invalid numbers: pcie_ov=%.2f cpu_ov=%.2f q*=%.3f",
          res.pcie_overlap_gbs, res.cpu_overlap_gbs, res.qstar_frac);

    printf("[PASS] Test 8: Live RTX overlapped benchbw (2 MiB H2D, isa=%s, t=%d): CPU=%.2f (ov %.2f) GB/s, PCIe=%.2f (ov %.2f) GB/s -> q*=%.3f (locked %.3f)\n",
           res.isa_name, res.worker_threads, res.cpu_standalone_gbs, res.cpu_overlap_gbs,
           res.pcie_standalone_gbs, res.pcie_overlap_gbs, res.qstar_frac, res.qstar_locked_frac);

    awzeal_cpu_moe_pool_destroy(pool);
    cudaFree(h2d.dev_dst);
    cudaFreeHost(h2d.pinned_src);
}

int main() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        fprintf(stderr, "No CUDA device available\n");
        return 1;
    }
    size_t free_b = 0, total_b = 0;
    (void)cudaMemGetInfo(&free_b, &total_b);
    printf("=== AWZEAL GPU SYNC + HYBRID CPU-GPU MoE LIVE SILICON SUITE ===\n");
    printf("GPU: %s (sm_%d%d, VRAM free=%.1f MiB / total=%.1f MiB)\n",
           prop.name, prop.major, prop.minor,
           static_cast<double>(free_b) / (1024.0 * 1024.0),
           static_cast<double>(total_b) / (1024.0 * 1024.0));

    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        fprintf(stderr, "cudaStreamCreateWithFlags failed\n");
        return 1;
    }

    test_doorbell_roundtrip_latency(stream);
    test_hybrid_e2e_f32_and_graph(stream, 0, "F32-memops-graph");
    test_hybrid_e2e_f32_and_graph(stream, 1, "F32-fallback-hostfunc");
    test_hybrid_e2e_bf16(stream);
    test_wsl_locked_fetch_staging(stream);
    test_device_hybrid_lru_split(stream);
    test_live_overlapped_benchbw(stream);

    cudaStreamDestroy(stream);
    printf("=== SUMMARY: %d checks passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
