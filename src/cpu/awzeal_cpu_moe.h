/* SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 *
 * awzeal_cpu_moe.h — Pure C11 zero-dependency Hybrid CPU-GPU MoE Worker Pool,
 *                    q* Bandwidth-Adaptive Split Solver (Stochastic Rounding),
 *                    Physical-Core & cgroup v2 Quota Topology, and Overlapped
 *                    H2D/CPU benchbw Micro-Calibrator for awzeal-core.
 *
 * Adapted clean-room concepts from FlashML-org/FreeToken (Apache-2.0,
 * arXiv:2608.16157), redesigned for awzeal-core's zero-Python / zero-PyTorch /
 * zero-SDK C11 + CUDA Plane 1 runtime with cross-architecture x86-64 AVX2,
 * ARM64 NEON SDOT, and portable scalar kernels.
 */
#ifndef AWZEAL_CPU_MOE_H
#define AWZEAL_CPU_MOE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* 1. Shared 128-Byte Cache-Line-Separated GPU <-> CPU Doorbell ABI          */
/* ========================================================================= */

/*
 * ready and done occupy separate 64-byte cache lines inside one mapped-pinned
 * 128-byte block so CPU polling on `ready` never false-shares with GPU/CPU
 * updates to `done`.
 *
 * Task word encoding:
 *   bits [31:0]  = layer_id
 *   bits [63:32] = num_tokens (>= 1, so any valid task word is strictly nonzero;
 *                  0 means idle / no doorbell pending).
 */
#ifndef AWZEAL_DOORBELL_WORDS_DEFINED
#define AWZEAL_DOORBELL_WORDS_DEFINED
typedef struct awzeal_doorbell_words {
    volatile int64_t ready;
    uint8_t          _pad0[56];
    volatile int64_t done;
    uint8_t          _pad1[56];
} awzeal_doorbell_words_t;

static inline uint64_t awzeal_doorbell_pack_task(uint32_t layer_id, uint32_t num_tokens) {
    return (((uint64_t)num_tokens) << 32) | (uint64_t)layer_id;
}

static inline uint32_t awzeal_doorbell_task_layer(uint64_t task) {
    return (uint32_t)(task & 0xFFFFFFFFULL);
}

static inline uint32_t awzeal_doorbell_task_tokens(uint64_t task) {
    return (uint32_t)(task >> 32);
}

/* Portable acquire/release doorbell ordering (safe on x86-64 TSO and ARM64). */
static inline int64_t awzeal_flag_load_acquire(const volatile int64_t *p) {
#if defined(_MSC_VER)
    int64_t v = *p;
    _ReadWriteBarrier();
    return v;
#else
    return __atomic_load_n((const int64_t *)p, __ATOMIC_ACQUIRE);
#endif
}

static inline void awzeal_flag_store_release(volatile int64_t *p, int64_t v) {
#if defined(_MSC_VER)
    _ReadWriteBarrier();
    *p = v;
#else
    __atomic_store_n((int64_t *)p, v, __ATOMIC_RELEASE);
#endif
}
#endif /* AWZEAL_DOORBELL_WORDS_DEFINED */

/* ========================================================================= */
/* 2. Physical-Core Topology & cgroup v2 Quota Guard                         */
/* ========================================================================= */

#define AWZEAL_CGROUP_QUOTA_SPARE 3
#define AWZEAL_CPU_MAX_CORES      512

typedef struct awzeal_cpu_topology {
    int physical_cores[AWZEAL_CPU_MAX_CORES];
    int num_physical;
    int logical_cpus[AWZEAL_CPU_MAX_CORES];
    int num_logical;
    int has_cgroup_quota;
    double cgroup_quota_cpus;
} awzeal_cpu_topology_t;

/* Detect allowed logical CPUs and one representative logical CPU per physical
 * core (skipping SMT siblings via Linux sysfs thread_siblings_list). */
int awzeal_cpu_detect_physical_cores(int *out_cpus, int max_cpus);

/* Detect full process-allowed topology + cgroup v2/v1 CPU quota. */
int awzeal_cpu_detect_topology(awzeal_cpu_topology_t *out);

/* Parse a cgroup v2 cpu.max line ("<quota> <period>" or "max <period>").
 * Returns 1 if a finite quota was parsed into *out_quota_cpus, 0 if "max",
 * -1 on malformed input. */
int awzeal_cpu_parse_cgroup_v2_max(const char *line, double *out_quota_cpus);

/* Query effective cgroup CPU quota (minimum across cgroup v2 hierarchy, or v1).
 * Returns 1 if quota active (*out_quota_cpus set), 0 if unlimited/unavailable. */
int awzeal_cpu_cgroup_quota(double *out_quota_cpus);

/* Resolve worker thread count, physical-core pinning order, optional dedicated
 * coordinator CPU, and whether busy-spin waiting is safe (>= 2 spare logical
 * CPUs outside the pool).
 *
 * If topo_override != NULL, uses that topology instead of probing live sysfs
 * (enables deterministic unit testing of cgroup ceilings and SMT skipping). */
int awzeal_cpu_resolve_pool_config(
    int requested_threads,
    int reserve_coordinator,
    const awzeal_cpu_topology_t *topo_override,
    int *out_worker_cpus,
    int max_workers,
    int *out_coord_cpu,
    int *out_spin_ok
);

/* ========================================================================= */
/* 3. q* Bandwidth-Adaptive CPU/GPU Split Solver (Stochastic Rounding)       */
/* ========================================================================= */

typedef enum awzeal_qstar_round_mode {
    /* Default: unbiased stochastic rounding (fixes min-wait's up-to-13%
     * large-cache warmup stall when f * misses < 1). */
    AWZEAL_QSTAR_ROUND_STOCHASTIC   = 0,
    /* Picks floor vs ceil minimizing max(pcie_time, cpu_time) for this step. */
    AWZEAL_QSTAR_ROUND_MIN_WAIT     = 1,
    /* Always rounds up to favor cache population. */
    AWZEAL_QSTAR_ROUND_PREFER_FETCH = 2
} awzeal_qstar_round_mode_t;

typedef struct awzeal_qstar_split {
    int      fetch_count;     /* Missing experts fetched over PCIe to GPU */
    int      cpu_count;       /* Overflow missing experts computed on CPU */
    int      capped_by_cache; /* 1 if cache free slots bounded fetch_count */
    uint32_t frac_q16;        /* Effective Q16 fetch fraction [0..65536] */
} awzeal_qstar_split_t;

/* Compute optimal fetch fraction:
 *   Standard mapped-pinned layer: q* = p / (p + c)
 *   OS-locked (WSL staged) layer: q* = p / (2*p + c)
 * Clamped to [0.0, 1.0]. */
double awzeal_qstar_fetch_fraction(double pcie_bw_gbs, double cpu_bw_gbs, int locked_layer);

/* Convert [0.0, 1.0] fraction to Q16 fixed-point [0..65536]. */
uint32_t awzeal_qstar_frac_to_q16(double frac);

/* Deterministic uniform [0, 65535] draw matching device-side stochastic split. */
uint16_t awzeal_qstar_prng_u16(uint64_t seed, uint64_t step, uint32_t layer_id);

/* Solve integer (fetch_count, cpu_count) split for one MoE layer-step. */
awzeal_qstar_split_t awzeal_qstar_solve_split(
    int num_missing,
    int num_hits,
    int cache_slots,
    int fetch_cap,
    uint32_t frac_q16,
    awzeal_qstar_round_mode_t round_mode,
    uint64_t seed,
    uint64_t step,
    uint32_t layer_id
);

/* Recommend hybrid (1) vs offload-only (0): hybrid iff cpu_bw > threshold * pcie_bw.
 * If threshold <= 0, defaults to 2.0. */
int awzeal_qstar_recommend_hybrid(double cpu_bw_gbs, double pcie_bw_gbs, double threshold);

/* ========================================================================= */
/* 4. Expert Weight Formats & Cross-Arch CPU MoE Worker Pool                 */
/* ========================================================================= */

typedef enum awzeal_moe_fmt {
    AWZEAL_MOE_FMT_F32    = 0,  /* Raw float32 [rows, K] */
    AWZEAL_MOE_FMT_BF16   = 1,  /* IEEE bfloat16 uint16_t [rows, K] */
    AWZEAL_MOE_FMT_Q8_0   = 2,  /* ggml block_q8_0: 34 B / 32 elems (K % 32 == 0) */
    AWZEAL_MOE_FMT_PTQ1_0 = 3,  /* awzeal PTQ1_0 (143): 28 B / 128 elems (K % 128 == 0) */
    AWZEAL_MOE_FMT_Q4_K   = 4   /* ggml block_q4_K: 144 B / 256 elems (K % 256 == 0) */
} awzeal_moe_fmt_t;

typedef enum awzeal_cpu_isa {
    AWZEAL_CPU_ISA_AUTO      = 0,
    AWZEAL_CPU_ISA_SCALAR    = 1,
    AWZEAL_CPU_ISA_AVX2      = 2,
    AWZEAL_CPU_ISA_NEON_SDOT = 3
} awzeal_cpu_isa_t;

/* Per-layer host expert weight banks:
 *   w_gate[e] starts at (const uint8_t *)w_gate + e * gate_expert_bytes
 *   w_up[e]   starts at (const uint8_t *)w_up   + e * up_expert_bytes
 *   w_down[e] starts at (const uint8_t *)w_down + e * down_expert_bytes
 *
 * If gate and up are packed contiguously per expert as [2*I, H] (gate rows
 * followed by up rows), set w_up = NULL and gate_expert_bytes = 2 * I * row_bytes_h
 * (or set gate_up_fused = 1); otherwise pass separate w_gate and w_up banks. */
typedef struct awzeal_moe_layer_bank {
    const void      *w_gate;
    const void      *w_up;          /* NULL when fused in w_gate as [E, 2*I, H] */
    const void      *w_down;
    awzeal_moe_fmt_t fmt;
    int              gate_up_fused; /* 1 => w_gate layout is [E, 2*I, H] */
} awzeal_moe_layer_bank_t;

/* Pinned mapped IO block shared between GPU publish/combine kernels and CPU pool. */
typedef struct awzeal_cpu_moe_io {
    const void    *x;          /* [max_tokens, H] float32 or uint16_t bf16 */
    const int32_t *ids;        /* [max_tokens, top_k] expert id, or -1 for GPU route */
    const float   *weights;    /* [max_tokens, top_k] router probabilities */
    void          *y;          /* [max_tokens, H] float32 or uint16_t bf16 */
    int            io_is_bf16; /* 0 = float32 IO, 1 = bfloat16 IO */
} awzeal_cpu_moe_io_t;

typedef struct awzeal_cpu_moe_config {
    int              num_layers;
    int              num_experts;
    int              top_k;
    int              hidden;
    int              inter;
    int              max_tokens;
    int              requested_threads; /* 0 = auto physical cores capped by cgroup - 3 */
    awzeal_cpu_isa_t force_isa;         /* AWZEAL_CPU_ISA_AUTO = best hardware ISA */
    int              enable_spin_wait;  /* 1 = allow 50 ms hot spin if >= 2 spare CPUs */
    int              enable_doorbell;   /* 1 = spawn persistent doorbell coordinator */
    awzeal_doorbell_words_t *doorbell;  /* Required if enable_doorbell != 0 */
    awzeal_cpu_moe_io_t      io;        /* Required if enable_doorbell != 0 */
} awzeal_cpu_moe_config_t;

typedef struct awzeal_cpu_moe_pool awzeal_cpu_moe_pool_t;

/* Byte size of one row of length K (and one full expert of shape [H, I]) for fmt. */
size_t awzeal_moe_row_bytes(awzeal_moe_fmt_t fmt, int K);
size_t awzeal_moe_expert_bytes(awzeal_moe_fmt_t fmt, int hidden, int inter);

/* Query runtime-resolved ISA name ("x86_64-avx2-fma", "aarch64-neon-sdot", "portable-scalar"). */
const char *awzeal_cpu_moe_active_isa_name(const awzeal_cpu_moe_pool_t *pool);
int         awzeal_cpu_moe_num_workers(const awzeal_cpu_moe_pool_t *pool);
int         awzeal_cpu_moe_worker_cpus(const awzeal_cpu_moe_pool_t *pool, int *out_cpus, int max_cpus);
int         awzeal_cpu_moe_spin_enabled(const awzeal_cpu_moe_pool_t *pool);
uint64_t    awzeal_cpu_moe_doorbells_served(const awzeal_cpu_moe_pool_t *pool);

/* Create / destroy persistent physical-core CPU MoE pool (+ optional doorbell coordinator). */
awzeal_cpu_moe_pool_t *awzeal_cpu_moe_pool_create(
    const awzeal_cpu_moe_config_t *cfg,
    const awzeal_moe_layer_bank_t *layers /* [cfg->num_layers] */
);

void awzeal_cpu_moe_pool_destroy(awzeal_cpu_moe_pool_t *pool);

/* Execute one MoE layer synchronously on the worker pool (returns 0 on success).
 * Routes with ids[t * top_k + k] < 0 are skipped (handled on GPU).
 * Output y is overwritten with the CPU overflow partial sum (zeros for tokens with
 * no CPU routes). */
int awzeal_cpu_moe_run_layer(
    awzeal_cpu_moe_pool_t *pool,
    int layer_id,
    int num_tokens,
    const void *x,
    const int32_t *ids,
    const float *weights,
    void *y,
    int io_is_bf16
);

/* Quantization / packing helpers (useful for tests & runtime host bank prep). */
void awzeal_f32_to_bf16_vec(const float *src, uint16_t *dst, size_t n);
void awzeal_bf16_to_f32_vec(const uint16_t *src, float *dst, size_t n);
void awzeal_pack_row_q8_0(const float *src, int K, uint8_t *dst);
void awzeal_pack_row_ptq1_0(const int8_t *trits, float scale, int K, uint8_t *dst);
void awzeal_dequant_row_to_f32(const uint8_t *src, awzeal_moe_fmt_t fmt, int K, float *dst);

/* ========================================================================= */
/* 5. Overlapped H2D / CPU benchbw Micro-Calibrator                          */
/* ========================================================================= */

typedef int (*awzeal_h2d_step_fn)(void *ctx, size_t *out_bytes_moved);

typedef struct awzeal_benchbw_result {
    double   cpu_standalone_gbs;
    double   pcie_standalone_gbs;
    double   cpu_overlap_gbs;
    double   pcie_overlap_gbs;
    double   cpu_step_median_us;
    double   qstar_frac;
    double   qstar_locked_frac;
    uint32_t qstar_frac_q16;
    uint32_t qstar_locked_frac_q16;
    int      recommend_hybrid;
    int      worker_threads;
    size_t   expert_bytes;
    const char *isa_name;
} awzeal_benchbw_result_t;

/* Measure standalone CPU MoE GEMV bandwidth, optional standalone H2D bandwidth,
 * and concurrent overlapped (DRAM-contended) CPU + H2D bandwidths, then solve
 * q* = p_ov / (p_ov + c_ov) and q*_locked = p_ov / (2*p_ov + c_ov).
 *
 * If h2d_fn == NULL, measures standalone CPU MoE bandwidth only. */
int awzeal_benchbw_calibrate(
    awzeal_cpu_moe_pool_t *pool,
    int layer_id,
    int warmup_iters,
    int standalone_iters,
    double overlap_seconds,
    awzeal_h2d_step_fn h2d_fn,
    void *h2d_ctx,
    awzeal_benchbw_result_t *out
);

#ifdef __cplusplus
}
#endif

#endif /* AWZEAL_CPU_MOE_H */
