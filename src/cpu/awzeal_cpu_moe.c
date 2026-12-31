/* SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 *
 * awzeal_cpu_moe.c — Pure C11 zero-dependency Hybrid CPU-GPU MoE Worker Pool,
 *                    q* Bandwidth-Adaptive Split Solver (Stochastic Rounding),
 *                    Physical-Core & cgroup v2 Quota Topology, and Overlapped
 *                    H2D/CPU benchbw Micro-Calibrator for awzeal-core.
 *
 * Cross-architecture SIMD dispatch:
 *   - x86-64: runtime-dispatched AVX2+FMA via __attribute__((target("avx2,fma")))
 *             (works even when compiled with plain `gcc -O3 -std=c11 -pthread`)
 *   - ARM64:  NEON SDOT (`vdotq_s32`) + NEON FMA when compiled with dotprod
 *   - All:    portable scalar fallback (bit-checked against SIMD paths)
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "awzeal_cpu_moe.h"

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define AWZEAL_X86_SIMD_CAPABLE 1
#else
#define AWZEAL_X86_SIMD_CAPABLE 0
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#define AWZEAL_ARM64_SDOT_CAPABLE 1
#else
#define AWZEAL_ARM64_SDOT_CAPABLE 0
#endif

/* ========================================================================= */
/* 0. Low-Level Helpers (Time, Relax, Aligned Alloc, FP16/BF16, PTQ1 LUTs)   */
/* ========================================================================= */

static inline void awzeal_cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}

static inline uint64_t awzeal_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline void awzeal_sleep_us(int64_t us) {
    if (us <= 0) return;
    struct timespec ts;
    ts.tv_sec = (time_t)(us / 1000000LL);
    ts.tv_nsec = (long)((us % 1000000LL) * 1000LL);
    nanosleep(&ts, NULL);
}

static void *awzeal_alloc_aligned(size_t align, size_t bytes) {
    if (bytes == 0) bytes = align;
    void *ptr = NULL;
    if (posix_memalign(&ptr, align, bytes) != 0) return NULL;
    return ptr;
}

static inline float awzeal_f16_to_f32(uint16_t h) {
#if defined(__aarch64__)
    __fp16 fh;
    memcpy(&fh, &h, 2);
    return (float)fh;
#else
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 31u;
    uint32_t m = h & 1023u;
    uint32_t u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            while (!(m & 1024u)) {
                m <<= 1;
                e--;
            }
            m &= 1023u;
            u = s | ((e + 113u) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &u, 4);
    return f;
#endif
}

static inline uint16_t awzeal_f32_to_f16(float f) {
#if defined(__aarch64__)
    __fp16 fh = (__fp16)f;
    uint16_t h;
    memcpy(&h, &fh, 2);
    return h;
#else
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int e = (int)((u >> 23) & 0xFFu) - 112;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | ((m + 0x1000u) >> 13));
#endif
}

static inline float awzeal_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* Round-to-nearest-even FP32 -> BF16 (matches CUDA / PyTorch bf16 rounding). */
static inline uint16_t awzeal_f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

void awzeal_f32_to_bf16_vec(const float *src, uint16_t *dst, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = awzeal_f32_to_bf16(src[i]);
}

void awzeal_bf16_to_f32_vec(const uint16_t *src, float *dst, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = awzeal_bf16_to_f32(src[i]);
}

/* PTQ1_0 base-3 decode & encode tables (bit-exact with awzeal_dsv4_arm64.c). */
static int8_t  g_ptq1_trit5[5][256];
static uint8_t g_ptq1_enc5[243];
static uint8_t g_ptq1_enc4[81];
static pthread_once_t g_ptq1_lut_once = PTHREAD_ONCE_INIT;

static void awzeal_init_ptq1_luts(void) {
    static const int pow3[5] = {1, 3, 9, 27, 81};
    for (int b = 0; b < 256; b++) {
        for (int t = 0; t < 5; t++) {
            g_ptq1_trit5[t][b] = (int8_t)(((((b * pow3[t]) & 0xFF) * 3) >> 8) - 1);
        }
    }
    for (int k = 0; k < 243; k++) {
        g_ptq1_enc5[k] = (uint8_t)((k * 256 + 242) / 243);
    }
    for (int k = 0; k < 81; k++) {
        g_ptq1_enc4[k] = (uint8_t)((k * 256 + 80) / 81);
    }
}

static inline void awzeal_ensure_ptq1_luts(void) {
    pthread_once(&g_ptq1_lut_once, awzeal_init_ptq1_luts);
}

/* ========================================================================= */
/* 1. Hardware Topology, Physical-Core Pinning & cgroup v2 Quota Guard       */
/* ========================================================================= */

static void awzeal_pin_this_thread(int cpu) {
#if defined(__linux__)
    if (cpu < 0 || cpu >= CPU_SETSIZE) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void)cpu;
#endif
}

static void awzeal_trim_ascii(char *s) {
    size_t len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1])) {
        s[--len] = '\0';
    }
    size_t start = 0;
    while (s[start] && isspace((unsigned char)s[start])) start++;
    if (start > 0) memmove(s, s + start, len - start + 1);
}

int awzeal_cpu_parse_cgroup_v2_max(const char *line, double *out_quota_cpus) {
    if (!line || !out_quota_cpus) return -1;
    char tok0[64] = {0};
    long long period = 0;
    if (sscanf(line, " %63s %lld", tok0, &period) != 2) return -1;
    if (period <= 0) return -1;
    if (strcmp(tok0, "max") == 0) return 0;
    char *endp = NULL;
    long long quota = strtoll(tok0, &endp, 10);
    if (!endp || *endp != '\0' || quota <= 0) return -1;
    *out_quota_cpus = (double)quota / (double)period;
    return 1;
}

int awzeal_cpu_cgroup_quota(double *out_quota_cpus) {
    if (!out_quota_cpus) return 0;
    *out_quota_cpus = 0.0;
#if !defined(__linux__)
    return 0;
#else
    char cg_rel[512] = {0};
    FILE *fp = fopen("/proc/self/cgroup", "r");
    if (fp) {
        char buf[600];
        while (fgets(buf, sizeof(buf), fp)) {
            if (strncmp(buf, "0::", 3) == 0) {
                char *p = buf + 3;
                awzeal_trim_ascii(p);
                while (*p == '/') p++;
                if (strstr(p, "..") == NULL) {
                    size_t n = strlen(p);
                    if (n >= sizeof(cg_rel)) n = sizeof(cg_rel) - 1;
                    memcpy(cg_rel, p, n);
                    cg_rel[n] = '\0';
                }
                break;
            }
        }
        fclose(fp);
    }

    int is_v2 = 0;
    int has_quota = 0;
    double min_quota = 1e30;

    char cur[512];
    snprintf(cur, sizeof(cur), "%s", cg_rel);

    for (;;) {
        char path[640];
        if (cur[0] != '\0') {
            snprintf(path, sizeof(path), "/sys/fs/cgroup/%s/cpu.max", cur);
        } else {
            snprintf(path, sizeof(path), "/sys/fs/cgroup/cpu.max");
        }
        FILE *cf = fopen(path, "r");
        if (cf) {
            char line[128] = {0};
            if (fgets(line, sizeof(line), cf)) {
                double q = 0.0;
                int rc = awzeal_cpu_parse_cgroup_v2_max(line, &q);
                if (rc >= 0) {
                    is_v2 = 1;
                    if (rc == 1 && q < min_quota) {
                        min_quota = q;
                        has_quota = 1;
                    }
                }
            }
            fclose(cf);
        }
        if (cur[0] == '\0') break;
        char *slash = strrchr(cur, '/');
        if (slash) {
            *slash = '\0';
        } else {
            cur[0] = '\0';
        }
    }

    if (is_v2) {
        if (has_quota) {
            *out_quota_cpus = min_quota;
            return 1;
        }
        return 0;
    }

    /* Fallback: cgroup v1 cpu.cfs_quota_us / cpu.cfs_period_us */
    FILE *fq = fopen("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "r");
    FILE *fp1 = fopen("/sys/fs/cgroup/cpu/cpu.cfs_period_us", "r");
    if (fq && fp1) {
        long long q = -1, p = -1;
        if (fscanf(fq, "%lld", &q) == 1 && fscanf(fp1, "%lld", &p) == 1 && q > 0 && p > 0) {
            *out_quota_cpus = (double)q / (double)p;
            fclose(fq);
            fclose(fp1);
            return 1;
        }
    }
    if (fq) fclose(fq);
    if (fp1) fclose(fp1);
    return 0;
#endif
}

int awzeal_cpu_detect_topology(awzeal_cpu_topology_t *out) {
    if (!out) return -1;
    memset(out, 0, sizeof(*out));

#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        int limit = CPU_SETSIZE < AWZEAL_CPU_MAX_CORES ? CPU_SETSIZE : AWZEAL_CPU_MAX_CORES;
        for (int c = 0; c < limit; c++) {
            if (CPU_ISSET(c, &set)) {
                out->logical_cpus[out->num_logical++] = c;
            }
        }
    }
    if (out->num_logical == 0) {
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        if (n < 1) n = 1;
        if (n > AWZEAL_CPU_MAX_CORES) n = AWZEAL_CPU_MAX_CORES;
        for (int c = 0; c < (int)n; c++) out->logical_cpus[out->num_logical++] = c;
    }

    char seen_keys[AWZEAL_CPU_MAX_CORES][64];
    int num_seen = 0;
    for (int i = 0; i < out->num_logical; i++) {
        int cpu = out->logical_cpus[i];
        char path[160];
        snprintf(path, sizeof(path),
                 "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        FILE *f = fopen(path, "r");
        if (!f) {
            out->physical_cores[out->num_physical++] = cpu;
            continue;
        }
        char key[64] = {0};
        int ok = (fgets(key, sizeof(key), f) != NULL);
        fclose(f);
        if (!ok) {
            out->physical_cores[out->num_physical++] = cpu;
            continue;
        }
        awzeal_trim_ascii(key);
        int dup = 0;
        for (int s = 0; s < num_seen; s++) {
            if (strcmp(seen_keys[s], key) == 0) {
                dup = 1;
                break;
            }
        }
        if (!dup) {
            if (num_seen < AWZEAL_CPU_MAX_CORES) {
                snprintf(seen_keys[num_seen], sizeof(seen_keys[0]), "%s", key);
                num_seen++;
            }
            out->physical_cores[out->num_physical++] = cpu;
        }
    }
    if (out->num_physical == 0) {
        out->physical_cores[0] = out->logical_cpus[0];
        out->num_physical = 1;
    }
    double q = 0.0;
    if (awzeal_cpu_cgroup_quota(&q)) {
        out->has_cgroup_quota = 1;
        out->cgroup_quota_cpus = q;
    }
#else
    out->logical_cpus[0] = 0;
    out->num_logical = 1;
    out->physical_cores[0] = 0;
    out->num_physical = 1;
#endif
    return 0;
}

int awzeal_cpu_detect_physical_cores(int *out_cpus, int max_cpus) {
    if (!out_cpus || max_cpus <= 0) return 0;
    awzeal_cpu_topology_t topo;
    if (awzeal_cpu_detect_topology(&topo) != 0) return 0;
    int n = topo.num_physical < max_cpus ? topo.num_physical : max_cpus;
    for (int i = 0; i < n; i++) out_cpus[i] = topo.physical_cores[i];
    return n;
}

static int awzeal_int_in_array(int val, const int *arr, int n) {
    for (int i = 0; i < n; i++) {
        if (arr[i] == val) return 1;
    }
    return 0;
}

int awzeal_cpu_resolve_pool_config(
    int requested_threads,
    int reserve_coordinator,
    const awzeal_cpu_topology_t *topo_override,
    int *out_worker_cpus,
    int max_workers,
    int *out_coord_cpu,
    int *out_spin_ok
) {
    awzeal_cpu_topology_t live_topo;
    const awzeal_cpu_topology_t *topo = topo_override;
    if (!topo) {
        awzeal_cpu_detect_topology(&live_topo);
        topo = &live_topo;
    }

    int num_phys = topo->num_physical > 0 ? topo->num_physical : 1;
    int num_log  = topo->num_logical > 0 ? topo->num_logical : num_phys;

    /* Build ordered CPU list: physical-core reps first, then remaining logical CPUs. */
    int order[AWZEAL_CPU_MAX_CORES];
    int n_order = 0;
    for (int i = 0; i < topo->num_physical && n_order < AWZEAL_CPU_MAX_CORES; i++) {
        order[n_order++] = topo->physical_cores[i];
    }
    for (int i = 0; i < topo->num_logical && n_order < AWZEAL_CPU_MAX_CORES; i++) {
        if (!awzeal_int_in_array(topo->logical_cpus[i], order, n_order)) {
            order[n_order++] = topo->logical_cpus[i];
        }
    }
    if (n_order == 0) {
        order[0] = 0;
        n_order = 1;
    }

    int total_budget = 0;
    if (requested_threads > 0) {
        total_budget = requested_threads;
    } else {
        total_budget = num_phys;
        if (topo->has_cgroup_quota) {
            int fit = (int)floor(topo->cgroup_quota_cpus) - AWZEAL_CGROUP_QUOTA_SPARE;
            if (fit < 1) fit = 1;
            if (fit < total_budget) total_budget = fit;
        }
    }

    int n_workers = total_budget;
    int coord_cpu = -1;
    if (reserve_coordinator) {
        if (requested_threads > 0) {
            /* Explicit worker count requested: place coordinator on next distinct core if any. */
            n_workers = requested_threads;
            if (n_workers < n_order) {
                coord_cpu = order[n_workers];
            } else {
                coord_cpu = -1;
            }
        } else {
            /* Auto mode: keep workers + coordinator strictly within total_budget (cgroup ceiling). */
            if (total_budget >= 2) {
                n_workers = total_budget - 1;
                coord_cpu = order[n_workers];
            } else {
                n_workers = 1;
                coord_cpu = (n_order >= 2) ? order[1] : -1;
            }
        }
    }

    if (max_workers > 0 && n_workers > max_workers) n_workers = max_workers;
    if (n_workers < 1) n_workers = 1;

    if (out_worker_cpus) {
        for (int i = 0; i < n_workers; i++) {
            out_worker_cpus[i] = order[i % n_order];
        }
    }
    if (out_coord_cpu) *out_coord_cpu = coord_cpu;

    if (out_spin_ok) {
        const char *env_spin = getenv("AWZEAL_CPU_MOE_SPIN");
        int spin_env_ok = (!env_spin || strcmp(env_spin, "0") != 0);
        int pool_cpus[AWZEAL_CPU_MAX_CORES + 1];
        int n_pool = 0;
        int distinct = 1;
        for (int i = 0; i < n_workers; i++) {
            int c = order[i % n_order];
            if (awzeal_int_in_array(c, pool_cpus, n_pool)) {
                distinct = 0;
                break;
            }
            pool_cpus[n_pool++] = c;
        }
        if (distinct && coord_cpu >= 0) {
            if (awzeal_int_in_array(coord_cpu, pool_cpus, n_pool)) {
                distinct = 0;
            } else {
                pool_cpus[n_pool++] = coord_cpu;
            }
        }
        int spare = num_log - n_pool;
        *out_spin_ok = (spin_env_ok && distinct && spare >= 2) ? 1 : 0;
    }

    return n_workers;
}

/* ========================================================================= */
/* 2. q* Bandwidth-Adaptive Split Solver with Stochastic Rounding            */
/* ========================================================================= */

double awzeal_qstar_fetch_fraction(double pcie_bw_gbs, double cpu_bw_gbs, int locked_layer) {
    if (pcie_bw_gbs <= 0.0) return 0.0;
    if (cpu_bw_gbs <= 0.0) return 1.0;
    double denom = locked_layer ? (2.0 * pcie_bw_gbs + cpu_bw_gbs) : (pcie_bw_gbs + cpu_bw_gbs);
    if (denom <= 0.0) return 0.0;
    double q = pcie_bw_gbs / denom;
    if (q < 0.0) q = 0.0;
    if (q > 1.0) q = 1.0;
    return q;
}

uint32_t awzeal_qstar_frac_to_q16(double frac) {
    if (frac <= 0.0) return 0u;
    if (frac >= 1.0) return 65536u;
    double scaled = frac * 65536.0 + 0.5;
    if (scaled >= 65536.0) return 65536u;
    return (uint32_t)scaled;
}

/* SplitMix64 hash matching the CUDA kernel's stochastic draw bit-for-bit. */
uint16_t awzeal_qstar_prng_u16(uint64_t seed, uint64_t step, uint32_t layer_id) {
    uint64_t x = seed ^ (step * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)layer_id * 0xBF58476D1CE4E5B9ULL);
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return (uint16_t)(x >> 48);
}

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
) {
    awzeal_qstar_split_t res;
    memset(&res, 0, sizeof(res));
    if (frac_q16 > 65536u) frac_q16 = 65536u;
    res.frac_q16 = frac_q16;

    if (num_missing <= 0) return res;
    if (num_hits < 0) num_hits = 0;

    int raw_fetch = 0;
    if (frac_q16 == 0u) {
        raw_fetch = 0;
    } else if (frac_q16 >= 65536u) {
        raw_fetch = num_missing;
    } else {
        uint64_t prod = (uint64_t)num_missing * (uint64_t)frac_q16;
        int lo = (int)(prod >> 16);
        uint32_t rem = (uint32_t)(prod & 0xFFFFu);

        if (round_mode == AWZEAL_QSTAR_ROUND_STOCHASTIC) {
            uint16_t u16 = awzeal_qstar_prng_u16(seed, step, layer_id);
            raw_fetch = lo + (((uint32_t)u16 < rem) ? 1 : 0);
        } else if (round_mode == AWZEAL_QSTAR_ROUND_PREFER_FETCH) {
            raw_fetch = (int)((prod + 0xFFFFULL) >> 16);
        } else {
            /* AWZEAL_QSTAR_ROUND_MIN_WAIT:
             * PCIe time ~ k * (1 - q*), CPU time ~ (M - k) * q* */
            uint64_t inv = 65536ULL - (uint64_t)frac_q16;
            uint64_t p_lo = (uint64_t)lo * inv;
            uint64_t c_lo = (uint64_t)(num_missing - lo) * (uint64_t)frac_q16;
            uint64_t cost_lo = p_lo > c_lo ? p_lo : c_lo;

            int hi = lo + 1;
            if (hi > num_missing) hi = num_missing;
            uint64_t p_hi = (uint64_t)hi * inv;
            uint64_t c_hi = (uint64_t)(num_missing - hi) * (uint64_t)frac_q16;
            uint64_t cost_hi = p_hi > c_hi ? p_hi : c_hi;

            raw_fetch = (cost_lo <= cost_hi) ? lo : hi;
        }
    }

    if (raw_fetch < 0) raw_fetch = 0;
    if (raw_fetch > num_missing) raw_fetch = num_missing;

    int cap = num_missing;
    if (fetch_cap >= 0 && fetch_cap < cap) cap = fetch_cap;
    int fetch = raw_fetch < cap ? raw_fetch : cap;

    int free_slots = cache_slots - num_hits;
    if (free_slots < 0) free_slots = 0;
    if (fetch > free_slots) {
        fetch = free_slots;
        res.capped_by_cache = 1;
    }

    res.fetch_count = fetch;
    res.cpu_count = num_missing - fetch;
    return res;
}

int awzeal_qstar_recommend_hybrid(double cpu_bw_gbs, double pcie_bw_gbs, double threshold) {
    if (threshold <= 0.0) threshold = 2.0;
    if (cpu_bw_gbs <= 0.0 || pcie_bw_gbs <= 0.0) return 0;
    return (cpu_bw_gbs > threshold * pcie_bw_gbs) ? 1 : 0;
}

/* ========================================================================= */
/* 3. Format Sizing, Packing & Activation Q8_0 Quantization                  */
/* ========================================================================= */

typedef struct awzeal_q8_block {
    int8_t q[32];
    float  d;
} awzeal_q8_block_t;

size_t awzeal_moe_row_bytes(awzeal_moe_fmt_t fmt, int K) {
    if (K <= 0) return 0;
    switch (fmt) {
        case AWZEAL_MOE_FMT_F32:    return (size_t)K * sizeof(float);
        case AWZEAL_MOE_FMT_BF16:   return (size_t)K * sizeof(uint16_t);
        case AWZEAL_MOE_FMT_Q8_0:   return (size_t)(K / 32) * 34ULL;
        case AWZEAL_MOE_FMT_PTQ1_0: return (size_t)(K / 128) * 28ULL;
        case AWZEAL_MOE_FMT_Q4_K:   return (size_t)(K / 256) * 144ULL;
        default:                    return 0;
    }
}

size_t awzeal_moe_expert_bytes(awzeal_moe_fmt_t fmt, int hidden, int inter) {
    size_t gate_up = (size_t)(2 * inter) * awzeal_moe_row_bytes(fmt, hidden);
    size_t down    = (size_t)hidden * awzeal_moe_row_bytes(fmt, inter);
    return gate_up + down;
}

void awzeal_pack_row_q8_0(const float *src, int K, uint8_t *dst) {
    const int nb = K / 32;
    for (int b = 0; b < nb; b++) {
        const float *xs = src + (size_t)b * 32;
        uint8_t *blk = dst + (size_t)b * 34;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = fabsf(xs[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        uint16_t dh = awzeal_f32_to_f16(d);
        memcpy(blk, &dh, 2);
        for (int j = 0; j < 32; j++) {
            int q = (int)lrintf(xs[j] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            blk[2 + j] = (uint8_t)(int8_t)q;
        }
    }
}

void awzeal_pack_row_ptq1_0(const int8_t *trits, float scale, int K, uint8_t *dst) {
    awzeal_ensure_ptq1_luts();
    const int nb = K / 128;
    const uint16_t dh = awzeal_f32_to_f16(scale);
    for (int b = 0; b < nb; b++) {
        const int8_t *t = trits + (size_t)b * 128;
        uint8_t *blk = dst + (size_t)b * 28;
        uint8_t u[128];
        for (int i = 0; i < 128; i++) {
            int v = (int)t[i];
            if (v < -1) v = -1;
            if (v > 1) v = 1;
            u[i] = (uint8_t)(v + 1);
        }
        for (int j = 0; j < 16; j++) {
            int k = u[j] * 81 + u[j + 16] * 27 + u[j + 32] * 9 + u[j + 48] * 3 + u[j + 64];
            blk[j] = g_ptq1_enc5[k];
        }
        for (int j = 0; j < 8; j++) {
            int k = u[80 + j] * 81 + u[88 + j] * 27 + u[96 + j] * 9 + u[104 + j] * 3 + u[112 + j];
            blk[16 + j] = g_ptq1_enc5[k];
        }
        for (int j = 0; j < 2; j++) {
            int k = u[120 + j] * 27 + u[122 + j] * 9 + u[124 + j] * 3 + u[126 + j];
            blk[24 + j] = g_ptq1_enc4[k];
        }
        memcpy(blk + 26, &dh, 2);
    }
}

void awzeal_dequant_row_to_f32(const uint8_t *src, awzeal_moe_fmt_t fmt, int K, float *dst) {
    switch (fmt) {
        case AWZEAL_MOE_FMT_F32:
            memcpy(dst, src, (size_t)K * sizeof(float));
            return;
        case AWZEAL_MOE_FMT_BF16: {
            const uint16_t *p = (const uint16_t *)src;
            for (int i = 0; i < K; i++) dst[i] = awzeal_bf16_to_f32(p[i]);
            return;
        }
        case AWZEAL_MOE_FMT_Q8_0: {
            const int nb = K / 32;
            for (int b = 0; b < nb; b++) {
                const uint8_t *blk = src + (size_t)b * 34;
                uint16_t dh;
                memcpy(&dh, blk, 2);
                float d = awzeal_f16_to_f32(dh);
                for (int j = 0; j < 32; j++) {
                    dst[b * 32 + j] = d * (float)(int8_t)blk[2 + j];
                }
            }
            return;
        }
        case AWZEAL_MOE_FMT_PTQ1_0: {
            awzeal_ensure_ptq1_luts();
            const int nb = K / 128;
            for (int b = 0; b < nb; b++) {
                const uint8_t *blk = src + (size_t)b * 28;
                uint16_t dh;
                memcpy(&dh, blk + 26, 2);
                float d = awzeal_f16_to_f32(dh);
                for (int e = 0; e < 80; e++) {
                    dst[b * 128 + e] = d * (float)g_ptq1_trit5[e >> 4][blk[e & 15]];
                }
                for (int e = 80; e < 120; e++) {
                    dst[b * 128 + e] = d * (float)g_ptq1_trit5[(e - 80) >> 3][blk[16 + ((e - 80) & 7)]];
                }
                for (int e = 120; e < 128; e++) {
                    dst[b * 128 + e] = d * (float)g_ptq1_trit5[(e - 120) >> 1][blk[24 + ((e - 120) & 1)]];
                }
            }
            return;
        }
        case AWZEAL_MOE_FMT_Q4_K: {
            const int nb = K / 256;
            for (int b = 0; b < nb; b++) {
                const uint8_t *blk = src + (size_t)b * 144;
                uint16_t hd, hdm;
                memcpy(&hd, blk, 2);
                memcpy(&hdm, blk + 2, 2);
                float d = awzeal_f16_to_f32(hd);
                float dmin = awzeal_f16_to_f32(hdm);
                const uint8_t *sc = blk + 4;
                const uint8_t *qs = blk + 16;
                uint8_t ls[8], lm[8];
                for (int i = 0; i < 4; i++) {
                    ls[i]     = sc[i] & 63u;
                    lm[i]     = sc[i + 4] & 63u;
                    ls[i + 4] = (uint8_t)((sc[i + 8] & 0x0Fu) | ((sc[i] >> 6) << 4));
                    lm[i + 4] = (uint8_t)((sc[i + 8] >> 4)   | ((sc[i + 4] >> 6) << 4));
                }
                for (int g = 0; g < 4; g++) {
                    float d0 = d * (float)ls[2 * g],     m0 = dmin * (float)lm[2 * g];
                    float d1 = d * (float)ls[2 * g + 1], m1 = dmin * (float)lm[2 * g + 1];
                    const uint8_t *qg = qs + g * 32;
                    for (int j = 0; j < 32; j++) {
                        dst[b * 256 + (2 * g) * 32 + j]     = d0 * (float)(qg[j] & 0x0Fu) - m0;
                        dst[b * 256 + (2 * g + 1) * 32 + j] = d1 * (float)(qg[j] >> 4)    - m1;
                    }
                }
            }
            return;
        }
    }
}

static void awzeal_quantize_act_q8(const float *x, int K, awzeal_q8_block_t *out) {
    const int nb = K / 32;
    for (int b = 0; b < nb; b++) {
        const float *xs = x + (size_t)b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = fabsf(xs[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        out[b].d = d;
        for (int j = 0; j < 32; j++) {
            int q = (int)lrintf(xs[j] * id);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            out[b].q[j] = (int8_t)q;
        }
    }
}

/* ========================================================================= */
/* 4. Dot Product Kernels: Portable Scalar, x86-64 AVX2+FMA, ARM64 NEON SDOT */
/* ========================================================================= */

static float dot_f32_scalar(const uint8_t *w_raw, const float *x, int K) {
    const float *w = (const float *)w_raw;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int i = 0;
    for (; i + 3 < K; i += 4) {
        s0 += w[i + 0] * x[i + 0];
        s1 += w[i + 1] * x[i + 1];
        s2 += w[i + 2] * x[i + 2];
        s3 += w[i + 3] * x[i + 3];
    }
    float acc = (s0 + s1) + (s2 + s3);
    for (; i < K; i++) acc += w[i] * x[i];
    return acc;
}

static float dot_bf16_scalar(const uint8_t *w_raw, const float *x, int K) {
    const uint16_t *w = (const uint16_t *)w_raw;
    float acc = 0.0f;
    for (int i = 0; i < K; i++) {
        acc += awzeal_bf16_to_f32(w[i]) * x[i];
    }
    return acc;
}

static float dot_q8_0_scalar(const uint8_t *w_raw, const awzeal_q8_block_t *xq, int K) {
    const int nb = K / 32;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w_raw + (size_t)b * 34;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        float dw = awzeal_f16_to_f32(dh);
        const int8_t *wq = (const int8_t *)(blk + 2);
        const int8_t *aq = xq[b].q;
        int32_t s = 0;
        for (int j = 0; j < 32; j++) s += (int32_t)wq[j] * (int32_t)aq[j];
        acc += (dw * xq[b].d) * (float)s;
    }
    return acc;
}

static float dot_ptq1_0_scalar(const uint8_t *w_raw, const awzeal_q8_block_t *xq, int K) {
    const int nb = K / 128;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w_raw + (size_t)b * 28;
        uint16_t dh;
        memcpy(&dh, blk + 26, 2);
        float dw = awzeal_f16_to_f32(dh);
        const awzeal_q8_block_t *xb = xq + (size_t)b * 4;
        int32_t s[4] = {0, 0, 0, 0};
        for (int e = 0; e < 80; e++) {
            s[e >> 5] += (int32_t)g_ptq1_trit5[e >> 4][blk[e & 15]] * (int32_t)xb[e >> 5].q[e & 31];
        }
        for (int e = 80; e < 120; e++) {
            s[e >> 5] += (int32_t)g_ptq1_trit5[(e - 80) >> 3][blk[16 + ((e - 80) & 7)]] * (int32_t)xb[e >> 5].q[e & 31];
        }
        for (int e = 120; e < 128; e++) {
            s[3] += (int32_t)g_ptq1_trit5[(e - 120) >> 1][blk[24 + ((e - 120) & 1)]] * (int32_t)xb[3].q[e & 31];
        }
        for (int sb = 0; sb < 4; sb++) {
            acc += (dw * xb[sb].d) * (float)s[sb];
        }
    }
    return acc;
}

static float dot_q4_k_scalar(const uint8_t *w_raw, const float *x, int K) {
    const int nb = K / 256;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w_raw + (size_t)b * 144;
        const float *xb = x + (size_t)b * 256;
        uint16_t hd, hdm;
        memcpy(&hd, blk, 2);
        memcpy(&hdm, blk + 2, 2);
        float d = awzeal_f16_to_f32(hd);
        float dmin = awzeal_f16_to_f32(hdm);
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;
        uint8_t ls[8], lm[8];
        for (int i = 0; i < 4; i++) {
            ls[i]     = sc[i] & 63u;
            lm[i]     = sc[i + 4] & 63u;
            ls[i + 4] = (uint8_t)((sc[i + 8] & 0x0Fu) | ((sc[i] >> 6) << 4));
            lm[i + 4] = (uint8_t)((sc[i + 8] >> 4)   | ((sc[i + 4] >> 6) << 4));
        }
        for (int g = 0; g < 4; g++) {
            float d0 = d * (float)ls[2 * g],     m0 = dmin * (float)lm[2 * g];
            float d1 = d * (float)ls[2 * g + 1], m1 = dmin * (float)lm[2 * g + 1];
            const uint8_t *qg = qs + g * 32;
            const float *x0 = xb + (2 * g) * 32;
            const float *x1 = xb + (2 * g + 1) * 32;
            float s0 = 0.0f, s1 = 0.0f;
            for (int j = 0; j < 32; j++) {
                s0 += (d0 * (float)(qg[j] & 0x0Fu) - m0) * x0[j];
                s1 += (d1 * (float)(qg[j] >> 4)    - m1) * x1[j];
            }
            acc += s0 + s1;
        }
    }
    return acc;
}

/* ---- x86-64 AVX2 + FMA Kernels (runtime-dispatched, zero -mavx2 required) ---- */
#if AWZEAL_X86_SIMD_CAPABLE

__attribute__((target("avx2,fma")))
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    __m128 sums = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

__attribute__((target("avx2,fma")))
static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2,fma")))
static float dot_f32_avx2(const uint8_t *w_raw, const float *x, int K) {
    const float *w = (const float *)w_raw;
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < K; i += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i),     _mm256_loadu_ps(x + i),     a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8), _mm256_loadu_ps(x + i + 8), a1);
    }
    for (; i + 7 < K; i += 8) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i), a0);
    }
    float acc = hsum256_ps(_mm256_add_ps(a0, a1));
    for (; i < K; i++) acc += w[i] * x[i];
    return acc;
}

__attribute__((target("avx2,fma")))
static float dot_bf16_avx2(const uint8_t *w_raw, const float *x, int K) {
    const uint16_t *w = (const uint16_t *)w_raw;
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < K; i += 16) {
        __m128i w0_16 = _mm_loadu_si128((const __m128i *)(w + i));
        __m128i w1_16 = _mm_loadu_si128((const __m128i *)(w + i + 8));
        __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w0_16), 16));
        __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w1_16), 16));
        a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i),     a0);
        a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + i + 8), a1);
    }
    for (; i + 7 < K; i += 8) {
        __m128i w0_16 = _mm_loadu_si128((const __m128i *)(w + i));
        __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w0_16), 16));
        a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + i), a0);
    }
    float acc = hsum256_ps(_mm256_add_ps(a0, a1));
    for (; i < K; i++) acc += awzeal_bf16_to_f32(w[i]) * x[i];
    return acc;
}

__attribute__((target("avx2,fma")))
static inline int32_t dot32_i8_avx2(const int8_t *a, const int8_t *b) {
    __m256i a0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a + 0)));
    __m256i b0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b + 0)));
    __m256i a1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(a + 16)));
    __m256i b1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(b + 16)));
    __m256i p = _mm256_add_epi32(_mm256_madd_epi16(a0, b0), _mm256_madd_epi16(a1, b1));
    return hsum256_epi32(p);
}

__attribute__((target("avx2,fma")))
static float dot_q8_0_avx2(const uint8_t *w_raw, const awzeal_q8_block_t *xq, int K) {
    const int nb = K / 32;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w_raw + (size_t)b * 34;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        float dw = awzeal_f16_to_f32(dh);
        int32_t s = dot32_i8_avx2((const int8_t *)(blk + 2), xq[b].q);
        acc += (dw * xq[b].d) * (float)s;
    }
    return acc;
}

__attribute__((target("avx2,fma")))
static inline __m256i avx2_trit16(__m128i bytes16, __m256i mul_pow3) {
    __m256i v = _mm256_cvtepu8_epi16(bytes16);
    v = _mm256_and_si256(_mm256_mullo_epi16(v, mul_pow3), _mm256_set1_epi16(0x00FF));
    __m256i v3 = _mm256_add_epi16(v, _mm256_slli_epi16(v, 1));
    return _mm256_sub_epi16(_mm256_srli_epi16(v3, 8), _mm256_set1_epi16(1));
}

__attribute__((target("avx2,fma")))
static float dot_ptq1_0_avx2(const uint8_t *w_raw, const awzeal_q8_block_t *xq, int K) {
    const int nb = K / 128;
    const __m256i p1  = _mm256_set1_epi16(1);
    const __m256i p3  = _mm256_set1_epi16(3);
    const __m256i p9  = _mm256_set1_epi16(9);
    const __m256i p27 = _mm256_set1_epi16(27);
    const __m256i p81 = _mm256_set1_epi16(81);
    float acc = 0.0f;

    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w_raw + (size_t)b * 28;
        const awzeal_q8_block_t *xb = xq + (size_t)b * 4;

        __m128i qs0 = _mm_loadu_si128((const __m128i *)blk);
        __m256i w0 = avx2_trit16(qs0, p1);
        __m256i w1 = avx2_trit16(qs0, p3);
        __m256i w2 = avx2_trit16(qs0, p9);
        __m256i w3 = avx2_trit16(qs0, p27);
        __m256i w4 = avx2_trit16(qs0, p81);

        /* Bytes 16..23 (8 bytes) & 24..25 (2 bytes) unpacked via small aligned buffer */
        int8_t tail[48];
        for (int j = 0; j < 8; j++) {
            uint8_t bv = blk[16 + j];
            tail[0  + j] = g_ptq1_trit5[0][bv];
            tail[8  + j] = g_ptq1_trit5[1][bv];
            tail[16 + j] = g_ptq1_trit5[2][bv];
            tail[24 + j] = g_ptq1_trit5[3][bv];
            tail[32 + j] = g_ptq1_trit5[4][bv];
        }
        for (int j = 0; j < 2; j++) {
            uint8_t bv = blk[24 + j];
            tail[40 + j + 0] = g_ptq1_trit5[0][bv];
            tail[40 + j + 2] = g_ptq1_trit5[1][bv];
            tail[40 + j + 4] = g_ptq1_trit5[2][bv];
            tail[40 + j + 6] = g_ptq1_trit5[3][bv];
        }

        __m256i w5 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(tail + 0)));
        __m256i w6 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(tail + 16)));
        __m256i w7 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(tail + 32)));

        __m256i x0 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(xb[0].q + 0)));
        __m256i x1 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(xb[0].q + 16)));
        __m256i x2 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(xb[1].q + 0)));
        __m256i x3 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(xb[1].q + 16)));
        __m256i x4 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(xb[2].q + 0)));
        __m256i x5 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(xb[2].q + 16)));
        __m256i x6 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(xb[3].q + 0)));
        __m256i x7 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(xb[3].q + 16)));

        int32_t s0 = hsum256_epi32(_mm256_add_epi32(_mm256_madd_epi16(w0, x0), _mm256_madd_epi16(w1, x1)));
        int32_t s1 = hsum256_epi32(_mm256_add_epi32(_mm256_madd_epi16(w2, x2), _mm256_madd_epi16(w3, x3)));
        int32_t s2 = hsum256_epi32(_mm256_add_epi32(_mm256_madd_epi16(w4, x4), _mm256_madd_epi16(w5, x5)));
        int32_t s3 = hsum256_epi32(_mm256_add_epi32(_mm256_madd_epi16(w6, x6), _mm256_madd_epi16(w7, x7)));

        uint16_t dh;
        memcpy(&dh, blk + 26, 2);
        float dw = awzeal_f16_to_f32(dh);
        acc += dw * (xb[0].d * (float)s0 + xb[1].d * (float)s1 + xb[2].d * (float)s2 + xb[3].d * (float)s3);
    }
    return acc;
}

__attribute__((target("avx2,fma")))
static float dot_q4_k_avx2(const uint8_t *w_raw, const float *x, int K) {
    const int nb = K / 256;
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    float acc = 0.0f;

    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w_raw + (size_t)b * 144;
        const float *xb = x + (size_t)b * 256;
        uint16_t hd, hdm;
        memcpy(&hd, blk, 2);
        memcpy(&hdm, blk + 2, 2);
        float d = awzeal_f16_to_f32(hd);
        float dmin = awzeal_f16_to_f32(hdm);
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;
        uint8_t ls[8], lm[8];
        for (int i = 0; i < 4; i++) {
            ls[i]     = sc[i] & 63u;
            lm[i]     = sc[i + 4] & 63u;
            ls[i + 4] = (uint8_t)((sc[i + 8] & 0x0Fu) | ((sc[i] >> 6) << 4));
            lm[i + 4] = (uint8_t)((sc[i + 8] >> 4)   | ((sc[i + 4] >> 6) << 4));
        }

        for (int g = 0; g < 4; g++) {
            float d0 = d * (float)ls[2 * g],     m0 = dmin * (float)lm[2 * g];
            float d1 = d * (float)ls[2 * g + 1], m1 = dmin * (float)lm[2 * g + 1];
            const uint8_t *qg = qs + g * 32;
            const float *x0 = xb + (2 * g) * 32;
            const float *x1 = xb + (2 * g + 1) * 32;

            __m256 qx0 = _mm256_setzero_ps(), sx0 = _mm256_setzero_ps();
            __m256 qx1 = _mm256_setzero_ps(), sx1 = _mm256_setzero_ps();

            for (int j = 0; j < 32; j += 8) {
                __m128i raw8 = _mm_loadl_epi64((const __m128i *)(qg + j));
                __m128i lo8 = _mm_and_si128(raw8, mask0f);
                __m128i hi8 = _mm_and_si128(_mm_srli_epi16(raw8, 4), mask0f);
                __m256 ql = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo8));
                __m256 qh = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi8));
                __m256 xv0 = _mm256_loadu_ps(x0 + j);
                __m256 xv1 = _mm256_loadu_ps(x1 + j);
                qx0 = _mm256_fmadd_ps(ql, xv0, qx0);
                sx0 = _mm256_add_ps(sx0, xv0);
                qx1 = _mm256_fmadd_ps(qh, xv1, qx1);
                sx1 = _mm256_add_ps(sx1, xv1);
            }
            acc += (d0 * hsum256_ps(qx0) - m0 * hsum256_ps(sx0))
                 + (d1 * hsum256_ps(qx1) - m1 * hsum256_ps(sx1));
        }
    }
    return acc;
}

static int awzeal_host_has_avx2_fma(void) {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}
#endif /* AWZEAL_X86_SIMD_CAPABLE */

/* ---- ARM64 NEON SDOT Kernels ---- */
#if AWZEAL_ARM64_SDOT_CAPABLE
static inline int8x16_t neon_trit16(uint8x16_t bytes, uint16x8_t mul_pow3) {
    uint16x8_t lo = vandq_u16(vmulq_u16(vmovl_u8(vget_low_u8(bytes)), mul_pow3), vdupq_n_u16(0xFF));
    uint16x8_t hi = vandq_u16(vmulq_u16(vmovl_u8(vget_high_u8(bytes)), mul_pow3), vdupq_n_u16(0xFF));
    lo = vshrq_n_u16(vaddq_u16(lo, vaddq_u16(lo, lo)), 8);
    hi = vshrq_n_u16(vaddq_u16(hi, vaddq_u16(hi, hi)), 8);
    return vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(vmovn_u16(lo), vmovn_u16(hi))), vdupq_n_s8(1));
}

static inline int8x8_t neon_trit8(uint8x8_t bytes, uint16x8_t mul_pow3) {
    uint16x8_t v = vandq_u16(vmulq_u16(vmovl_u8(bytes), mul_pow3), vdupq_n_u16(0xFF));
    v = vshrq_n_u16(vaddq_u16(v, vaddq_u16(v, v)), 8);
    return vsub_s8(vreinterpret_s8_u8(vmovn_u16(v)), vdup_n_s8(1));
}

static float dot_f32_neon(const uint8_t *w_raw, const float *x, int K) {
    const float *w = (const float *)w_raw;
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 7 < K; i += 8) {
        a0 = vfmaq_f32(a0, vld1q_f32(w + i),     vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
    }
    float acc = vaddvq_f32(vaddq_f32(a0, a1));
    for (; i < K; i++) acc += w[i] * x[i];
    return acc;
}

static float dot_q8_0_neon(const uint8_t *w_raw, const awzeal_q8_block_t *xq, int K) {
    const int nb = K / 32;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w_raw + (size_t)b * 34;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        float dw = awzeal_f16_to_f32(dh);
        int32x4_t s = vdotq_s32(vdupq_n_s32(0), vld1q_s8((const int8_t *)(blk + 2)),  vld1q_s8(xq[b].q + 0));
        s           = vdotq_s32(s,              vld1q_s8((const int8_t *)(blk + 18)), vld1q_s8(xq[b].q + 16));
        acc += (dw * xq[b].d) * (float)vaddvq_s32(s);
    }
    return acc;
}

static float dot_ptq1_0_neon(const uint8_t *w_raw, const awzeal_q8_block_t *xq, int K) {
    const int nb = K / 128;
    const uint16x8_t p1 = vdupq_n_u16(1), p3 = vdupq_n_u16(3), p9 = vdupq_n_u16(9);
    const uint16x8_t p27 = vdupq_n_u16(27), p81 = vdupq_n_u16(81);
    static const uint16_t qh_pows[8] = {1, 1, 3, 3, 9, 9, 27, 27};
    const uint16x8_t p_qh = vld1q_u16(qh_pows);
    float32x4_t acc = vdupq_n_f32(0.0f);

    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w_raw + (size_t)b * 28;
        const awzeal_q8_block_t *xb = xq + (size_t)b * 4;
        uint8x16_t qs0 = vld1q_u8(blk);
        uint8x8_t  qs1 = vld1_u8(blk + 16);
        uint16_t qh16;
        memcpy(&qh16, blk + 24, 2);
        uint8x8_t qh8 = vreinterpret_u8_u16(vdup_n_u16(qh16));

        int8x16_t w0 = neon_trit16(qs0, p1);
        int8x16_t w1 = neon_trit16(qs0, p3);
        int8x16_t w2 = neon_trit16(qs0, p9);
        int8x16_t w3 = neon_trit16(qs0, p27);
        int8x16_t w4 = neon_trit16(qs0, p81);
        int8x16_t w5 = vcombine_s8(neon_trit8(qs1, p1),  neon_trit8(qs1, p3));
        int8x16_t w6 = vcombine_s8(neon_trit8(qs1, p9),  neon_trit8(qs1, p27));
        int8x16_t w7 = vcombine_s8(neon_trit8(qs1, p81), neon_trit8(qh8, p_qh));

        int32x4_t s0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xb[0].q + 0)), w1, vld1q_s8(xb[0].q + 16));
        int32x4_t s1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2, vld1q_s8(xb[1].q + 0)), w3, vld1q_s8(xb[1].q + 16));
        int32x4_t s2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w4, vld1q_s8(xb[2].q + 0)), w5, vld1q_s8(xb[2].q + 16));
        int32x4_t s3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w6, vld1q_s8(xb[3].q + 0)), w7, vld1q_s8(xb[3].q + 16));
        int32x4_t sums = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));

        float xd_arr[4] = {xb[0].d, xb[1].d, xb[2].d, xb[3].d};
        uint16_t dw16;
        memcpy(&dw16, blk + 26, 2);
        float dw = awzeal_f16_to_f32(dw16);
        acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), vmulq_n_f32(vld1q_f32(xd_arr), dw));
    }
    return vaddvq_f32(acc);
}
#endif /* AWZEAL_ARM64_SDOT_CAPABLE */

/* Dispatch table selected once per pool according to hardware ISA + override. */
typedef struct awzeal_dot_ops {
    float (*dot_f32)(const uint8_t *w, const float *x, int K);
    float (*dot_bf16)(const uint8_t *w, const float *x, int K);
    float (*dot_q8_0)(const uint8_t *w, const awzeal_q8_block_t *xq, int K);
    float (*dot_ptq1_0)(const uint8_t *w, const awzeal_q8_block_t *xq, int K);
    float (*dot_q4_k)(const uint8_t *w, const float *x, int K);
    const char *isa_name;
} awzeal_dot_ops_t;

static awzeal_dot_ops_t awzeal_select_dot_ops(awzeal_cpu_isa_t force_isa) {
    awzeal_dot_ops_t ops;
    ops.dot_f32    = dot_f32_scalar;
    ops.dot_bf16   = dot_bf16_scalar;
    ops.dot_q8_0   = dot_q8_0_scalar;
    ops.dot_ptq1_0 = dot_ptq1_0_scalar;
    ops.dot_q4_k   = dot_q4_k_scalar;
    ops.isa_name   = "portable-scalar";

    if (force_isa == AWZEAL_CPU_ISA_AUTO) {
        const char *env = getenv("AWZEAL_CPU_MOE_ISA");
        if (env) {
            if (strcmp(env, "scalar") == 0) force_isa = AWZEAL_CPU_ISA_SCALAR;
            else if (strcmp(env, "avx2") == 0) force_isa = AWZEAL_CPU_ISA_AVX2;
            else if (strcmp(env, "neon") == 0) force_isa = AWZEAL_CPU_ISA_NEON_SDOT;
        }
    }
    if (force_isa == AWZEAL_CPU_ISA_SCALAR) return ops;

#if AWZEAL_X86_SIMD_CAPABLE
    if ((force_isa == AWZEAL_CPU_ISA_AUTO || force_isa == AWZEAL_CPU_ISA_AVX2) &&
        awzeal_host_has_avx2_fma()) {
        ops.dot_f32    = dot_f32_avx2;
        ops.dot_bf16   = dot_bf16_avx2;
        ops.dot_q8_0   = dot_q8_0_avx2;
        ops.dot_ptq1_0 = dot_ptq1_0_avx2;
        ops.dot_q4_k   = dot_q4_k_avx2;
        ops.isa_name   = "x86_64-avx2-fma";
        return ops;
    }
#endif

#if AWZEAL_ARM64_SDOT_CAPABLE
    if (force_isa == AWZEAL_CPU_ISA_AUTO || force_isa == AWZEAL_CPU_ISA_NEON_SDOT) {
        ops.dot_f32    = dot_f32_neon;
        ops.dot_q8_0   = dot_q8_0_neon;
        ops.dot_ptq1_0 = dot_ptq1_0_neon;
        ops.isa_name   = "aarch64-neon-sdot";
        return ops;
    }
#endif
    return ops;
}

/* ========================================================================= */
/* 5. Persistent Physical-Core Worker Pool & Doorbell Coordinator            */
/* ========================================================================= */

#define AWZEAL_HOT_SPIN_NS 50000000ULL /* 50 ms hot spin before park/sleep */
#define AWZEAL_P1_TILE_MIN 32
#define AWZEAL_P2_TILE_ROWS 32

typedef struct awzeal_active_route {
    int token;
    int slot_k;
    int expert_id;
    float weight;
} awzeal_active_route_t;

struct awzeal_cpu_moe_pool {
    awzeal_cpu_moe_config_t cfg;
    awzeal_moe_layer_bank_t *layers;
    awzeal_dot_ops_t ops;

    int num_workers;
    int worker_cpus[AWZEAL_CPU_MAX_CORES];
    int coord_cpu;
    int spin_ok;

    pthread_t *workers;
    int *worker_ids;
    pthread_t coord_thread;
    int has_coord;

    /* Pre-allocated scratch (zero malloc on hot path) */
    float *scratch_x_f32;          /* [max_tokens * hidden] */
    awzeal_q8_block_t *scratch_x_q8; /* [max_tokens * (hidden / 32)] */
    float *scratch_mid_f32;        /* [max_tokens * top_k * inter] */
    awzeal_q8_block_t *scratch_mid_q8; /* [max_tokens * top_k * (inter / 32)] */
    awzeal_active_route_t *active_routes; /* [max_tokens * top_k] */
    int *active_tokens;            /* [max_tokens] */
    int *tok_route_off;            /* [max_tokens] */
    int *tok_route_cnt;            /* [max_tokens] */

    /* Current layer job description (read-only by workers during a generation) */
    int cur_layer_id;
    int cur_num_tokens;
    int cur_io_is_bf16;
    void *cur_y;
    int cur_num_active_routes;
    int cur_num_active_tokens;
    int cur_p1_tile;
    int cur_p1_tiles_per_route;
    int cur_p1_total;
    int cur_p2_tiles_per_tok;
    int cur_p2_total;

    /* Synchronization */
    pthread_mutex_t run_mtx;
    pthread_mutex_t wake_mtx;
    pthread_cond_t  wake_cv;
    pthread_mutex_t done_mtx;
    pthread_cond_t  done_cv;

    _Alignas(64) uint64_t submitted_gen;
    _Alignas(64) int      completed_workers;
    _Alignas(64) int      parked_workers;
    _Alignas(64) int      p1_next;
    _Alignas(64) int      p2_next;
    _Alignas(64) int      bar_count;
    _Alignas(64) int      bar_sense;
    _Alignas(64) int      stop;
    _Alignas(64) int      coord_stop;
    _Alignas(64) uint64_t doorbells_served;
};

static inline float awzeal_dot_row_dispatch(
    const awzeal_dot_ops_t *ops,
    awzeal_moe_fmt_t fmt,
    const uint8_t *w_row,
    const float *x_f32,
    const awzeal_q8_block_t *x_q8,
    int K
) {
    switch (fmt) {
        case AWZEAL_MOE_FMT_F32:    return ops->dot_f32(w_row, x_f32, K);
        case AWZEAL_MOE_FMT_BF16:   return ops->dot_bf16(w_row, x_f32, K);
        case AWZEAL_MOE_FMT_Q8_0:   return ops->dot_q8_0(w_row, x_q8, K);
        case AWZEAL_MOE_FMT_PTQ1_0: return ops->dot_ptq1_0(w_row, x_q8, K);
        case AWZEAL_MOE_FMT_Q4_K:   return ops->dot_q4_k(w_row, x_f32, K);
        default:                    return 0.0f;
    }
}

static inline void awzeal_pool_barrier(awzeal_cpu_moe_pool_t *pool, int *local_sense) {
    int target = (*local_sense) ^ 1;
    *local_sense = target;
    if (__atomic_fetch_add(&pool->bar_count, 1, __ATOMIC_ACQ_REL) + 1 == pool->num_workers) {
        __atomic_store_n(&pool->bar_count, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&pool->bar_sense, target, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&pool->bar_sense, __ATOMIC_ACQUIRE) != target) {
            awzeal_cpu_relax();
        }
    }
}

static void awzeal_exec_worker_step(awzeal_cpu_moe_pool_t *pool, int *local_sense) {
    const awzeal_moe_layer_bank_t *bank = &pool->layers[pool->cur_layer_id];
    const awzeal_moe_fmt_t fmt = bank->fmt;
    const int H = pool->cfg.hidden;
    const int I = pool->cfg.inter;
    const size_t rb_h = awzeal_moe_row_bytes(fmt, H);
    const size_t rb_i = awzeal_moe_row_bytes(fmt, I);
    const size_t gate_exp_bytes = bank->gate_up_fused ? ((size_t)(2 * I) * rb_h) : ((size_t)I * rb_h);
    const size_t up_exp_bytes   = (size_t)I * rb_h;
    const size_t down_exp_bytes = (size_t)H * rb_i;
    const int need_q8 = (fmt == AWZEAL_MOE_FMT_Q8_0 || fmt == AWZEAL_MOE_FMT_PTQ1_0);
    const int x_q8_stride = H / 32;
    const int m_q8_stride = I / 32;

    /* Pass 1: gate + up + fused SwiGLU (+ Q8 activation quant per tile if needed) */
    for (;;) {
        int item = __atomic_fetch_add(&pool->p1_next, 1, __ATOMIC_RELAXED);
        if (item >= pool->cur_p1_total) break;

        int r_idx = item / pool->cur_p1_tiles_per_route;
        int tile  = item % pool->cur_p1_tiles_per_route;
        int i0 = tile * pool->cur_p1_tile;
        int i1 = i0 + pool->cur_p1_tile;
        if (i1 > I) i1 = I;

        const awzeal_active_route_t rt = pool->active_routes[r_idx];
        const float *x_f32 = pool->scratch_x_f32 + (size_t)rt.token * (size_t)H;
        const awzeal_q8_block_t *x_q8 = pool->scratch_x_q8 + (size_t)rt.token * (size_t)x_q8_stride;

        const uint8_t *wg_base = (const uint8_t *)bank->w_gate + (size_t)rt.expert_id * gate_exp_bytes;
        const uint8_t *wu_base = bank->gate_up_fused
            ? (wg_base + (size_t)I * rb_h)
            : ((const uint8_t *)bank->w_up + (size_t)rt.expert_id * up_exp_bytes);

        float *mid_dst = pool->scratch_mid_f32 + (size_t)r_idx * (size_t)I;
        for (int i = i0; i < i1; i++) {
            float gv = awzeal_dot_row_dispatch(&pool->ops, fmt, wg_base + (size_t)i * rb_h, x_f32, x_q8, H);
            float uv = awzeal_dot_row_dispatch(&pool->ops, fmt, wu_base + (size_t)i * rb_h, x_f32, x_q8, H);
            float silu = gv / (1.0f + expf(-gv));
            mid_dst[i] = silu * uv;
        }
        if (need_q8) {
            awzeal_quantize_act_q8(
                mid_dst + i0,
                i1 - i0,
                pool->scratch_mid_q8 + (size_t)r_idx * (size_t)m_q8_stride + (size_t)(i0 / 32)
            );
        }
    }

    awzeal_pool_barrier(pool, local_sense);

    /* Pass 2: down projection + weighted expert sum -> output y */
    for (;;) {
        int item = __atomic_fetch_add(&pool->p2_next, 1, __ATOMIC_RELAXED);
        if (item >= pool->cur_p2_total) break;

        int t_idx = item / pool->cur_p2_tiles_per_tok;
        int tile  = item % pool->cur_p2_tiles_per_tok;
        int h0 = tile * AWZEAL_P2_TILE_ROWS;
        int h1 = h0 + AWZEAL_P2_TILE_ROWS;
        if (h1 > H) h1 = H;

        int tok = pool->active_tokens[t_idx];
        int r_off = pool->tok_route_off[tok];
        int r_cnt = pool->tok_route_cnt[tok];

        float acc[AWZEAL_P2_TILE_ROWS];
        int n_rows = h1 - h0;
        for (int j = 0; j < n_rows; j++) acc[j] = 0.0f;

        for (int k = 0; k < r_cnt; k++) {
            int r_idx = r_off + k;
            const awzeal_active_route_t rt = pool->active_routes[r_idx];
            const uint8_t *wd_base = (const uint8_t *)bank->w_down + (size_t)rt.expert_id * down_exp_bytes;
            const float *mid_f32 = pool->scratch_mid_f32 + (size_t)r_idx * (size_t)I;
            const awzeal_q8_block_t *mid_q8 = pool->scratch_mid_q8 + (size_t)r_idx * (size_t)m_q8_stride;
            const float w = rt.weight;
            for (int j = 0; j < n_rows; j++) {
                float dv = awzeal_dot_row_dispatch(&pool->ops, fmt, wd_base + (size_t)(h0 + j) * rb_i, mid_f32, mid_q8, I);
                acc[j] += w * dv;
            }
        }

        if (pool->cur_io_is_bf16) {
            uint16_t *dst = (uint16_t *)pool->cur_y + (size_t)tok * (size_t)H + h0;
            for (int j = 0; j < n_rows; j++) dst[j] = awzeal_f32_to_bf16(acc[j]);
        } else {
            float *dst = (float *)pool->cur_y + (size_t)tok * (size_t)H + h0;
            for (int j = 0; j < n_rows; j++) dst[j] = acc[j];
        }
    }
}

typedef struct awzeal_worker_arg {
    awzeal_cpu_moe_pool_t *pool;
    int wid;
} awzeal_worker_arg_t;

static void *awzeal_worker_main(void *arg) {
    awzeal_worker_arg_t *wa = (awzeal_worker_arg_t *)arg;
    awzeal_cpu_moe_pool_t *pool = wa->pool;
    int wid = wa->wid;
    free(wa);

    if (wid >= 0 && wid < pool->num_workers) {
        awzeal_pin_this_thread(pool->worker_cpus[wid]);
    }

    uint64_t seen = 0;
    int local_sense = 0;
    uint64_t last_active_ns = awzeal_now_ns();

    for (;;) {
        uint64_t gen = __atomic_load_n(&pool->submitted_gen, __ATOMIC_ACQUIRE);
        if (gen == seen) {
            if (__atomic_load_n(&pool->stop, __ATOMIC_ACQUIRE)) break;
            if (pool->spin_ok && (awzeal_now_ns() - last_active_ns) < AWZEAL_HOT_SPIN_NS) {
                awzeal_cpu_relax();
                continue;
            }
            pthread_mutex_lock(&pool->wake_mtx);
            __atomic_fetch_add(&pool->parked_workers, 1, __ATOMIC_SEQ_CST);
            while (__atomic_load_n(&pool->submitted_gen, __ATOMIC_SEQ_CST) == seen &&
                   !__atomic_load_n(&pool->stop, __ATOMIC_SEQ_CST)) {
                pthread_cond_wait(&pool->wake_cv, &pool->wake_mtx);
            }
            __atomic_fetch_sub(&pool->parked_workers, 1, __ATOMIC_SEQ_CST);
            pthread_mutex_unlock(&pool->wake_mtx);
            if (__atomic_load_n(&pool->stop, __ATOMIC_ACQUIRE)) break;
            gen = __atomic_load_n(&pool->submitted_gen, __ATOMIC_ACQUIRE);
            if (gen == seen) continue;
        }

        seen = gen;
        awzeal_exec_worker_step(pool, &local_sense);

        if (__atomic_fetch_add(&pool->completed_workers, 1, __ATOMIC_ACQ_REL) + 1 == pool->num_workers) {
            pthread_mutex_lock(&pool->done_mtx);
            pthread_cond_signal(&pool->done_cv);
            pthread_mutex_unlock(&pool->done_mtx);
        }
        last_active_ns = awzeal_now_ns();
    }
    return NULL;
}

static void *awzeal_coord_main(void *arg) {
    awzeal_cpu_moe_pool_t *pool = (awzeal_cpu_moe_pool_t *)arg;
    if (pool->coord_cpu >= 0) {
        awzeal_pin_this_thread(pool->coord_cpu);
    }

    awzeal_doorbell_words_t *db = pool->cfg.doorbell;
    uint64_t last_active_ns = awzeal_now_ns();
    int64_t sleep_us = 20;

    while (!__atomic_load_n(&pool->coord_stop, __ATOMIC_ACQUIRE)) {
        int64_t raw = awzeal_flag_load_acquire(&db->ready);
        if (raw == 0) {
            if (pool->spin_ok && (awzeal_now_ns() - last_active_ns) < AWZEAL_HOT_SPIN_NS) {
                awzeal_cpu_relax();
            } else {
                awzeal_sleep_us(sleep_us);
                if (sleep_us < 2000) {
                    sleep_us *= 2;
                    if (sleep_us > 2000) sleep_us = 2000;
                }
            }
            continue;
        }

        /* Consume doorbell and unpack (layer_id, num_tokens) */
        awzeal_flag_store_release(&db->ready, 0);
        uint64_t task = (uint64_t)raw;
        int layer_id   = (int)awzeal_doorbell_task_layer(task);
        int num_tokens = (int)awzeal_doorbell_task_tokens(task);

        (void)awzeal_cpu_moe_run_layer(
            pool,
            layer_id,
            num_tokens,
            pool->cfg.io.x,
            pool->cfg.io.ids,
            pool->cfg.io.weights,
            pool->cfg.io.y,
            pool->cfg.io.io_is_bf16
        );

        /* Release fence: all IO y writes are visible to GPU before done=1 */
        awzeal_flag_store_release(&db->done, 1);
        __atomic_fetch_add(&pool->doorbells_served, 1, __ATOMIC_RELAXED);

        last_active_ns = awzeal_now_ns();
        sleep_us = 20;
    }

    /* Unblock any in-flight GPU stream wait during teardown. */
    awzeal_flag_store_release(&db->done, 1);
    return NULL;
}

awzeal_cpu_moe_pool_t *awzeal_cpu_moe_pool_create(
    const awzeal_cpu_moe_config_t *cfg,
    const awzeal_moe_layer_bank_t *layers
) {
    if (!cfg || !layers) return NULL;
    if (cfg->num_layers <= 0 || cfg->num_experts <= 0 || cfg->top_k <= 0 ||
        cfg->hidden <= 0 || cfg->inter <= 0 || cfg->max_tokens <= 0) {
        return NULL;
    }
    if (cfg->enable_doorbell && (!cfg->doorbell || !cfg->io.x || !cfg->io.ids || !cfg->io.weights || !cfg->io.y)) {
        return NULL;
    }

    awzeal_ensure_ptq1_luts();

    awzeal_cpu_moe_pool_t *pool = (awzeal_cpu_moe_pool_t *)awzeal_alloc_aligned(64, sizeof(*pool));
    if (!pool) return NULL;
    memset(pool, 0, sizeof(*pool));
    pool->cfg = *cfg;
    pool->ops = awzeal_select_dot_ops(cfg->force_isa);

    pool->layers = (awzeal_moe_layer_bank_t *)calloc((size_t)cfg->num_layers, sizeof(*pool->layers));
    if (!pool->layers) goto fail;
    memcpy(pool->layers, layers, (size_t)cfg->num_layers * sizeof(*pool->layers));

    /* Validate format alignment requirements */
    for (int l = 0; l < cfg->num_layers; l++) {
        if (!pool->layers[l].w_gate || !pool->layers[l].w_down) goto fail;
        if (!pool->layers[l].gate_up_fused && !pool->layers[l].w_up) goto fail;
        awzeal_moe_fmt_t f = pool->layers[l].fmt;
        if (f == AWZEAL_MOE_FMT_Q8_0 && ((cfg->hidden % 32) != 0 || (cfg->inter % 32) != 0)) goto fail;
        if (f == AWZEAL_MOE_FMT_PTQ1_0 && ((cfg->hidden % 128) != 0 || (cfg->inter % 128) != 0)) goto fail;
        if (f == AWZEAL_MOE_FMT_Q4_K && ((cfg->hidden % 256) != 0 || (cfg->inter % 256) != 0)) goto fail;
    }

    int spin_ok = 0;
    pool->num_workers = awzeal_cpu_resolve_pool_config(
        cfg->requested_threads,
        cfg->enable_doorbell ? 1 : 0,
        NULL,
        pool->worker_cpus,
        AWZEAL_CPU_MAX_CORES,
        &pool->coord_cpu,
        &spin_ok
    );
    pool->spin_ok = (cfg->enable_spin_wait && spin_ok) ? 1 : 0;

    size_t max_routes = (size_t)cfg->max_tokens * (size_t)cfg->top_k;
    pool->scratch_x_f32   = (float *)awzeal_alloc_aligned(64, (size_t)cfg->max_tokens * (size_t)cfg->hidden * sizeof(float));
    pool->scratch_x_q8    = (awzeal_q8_block_t *)awzeal_alloc_aligned(64, (size_t)cfg->max_tokens * (size_t)((cfg->hidden + 31) / 32) * sizeof(awzeal_q8_block_t));
    pool->scratch_mid_f32 = (float *)awzeal_alloc_aligned(64, max_routes * (size_t)cfg->inter * sizeof(float));
    pool->scratch_mid_q8  = (awzeal_q8_block_t *)awzeal_alloc_aligned(64, max_routes * (size_t)((cfg->inter + 31) / 32) * sizeof(awzeal_q8_block_t));
    pool->active_routes   = (awzeal_active_route_t *)calloc(max_routes, sizeof(awzeal_active_route_t));
    pool->active_tokens   = (int *)calloc((size_t)cfg->max_tokens, sizeof(int));
    pool->tok_route_off   = (int *)calloc((size_t)cfg->max_tokens, sizeof(int));
    pool->tok_route_cnt   = (int *)calloc((size_t)cfg->max_tokens, sizeof(int));
    pool->workers         = (pthread_t *)calloc((size_t)pool->num_workers, sizeof(pthread_t));
    if (!pool->scratch_x_f32 || !pool->scratch_x_q8 || !pool->scratch_mid_f32 || !pool->scratch_mid_q8 ||
        !pool->active_routes || !pool->active_tokens || !pool->tok_route_off || !pool->tok_route_cnt || !pool->workers) {
        goto fail;
    }

    pthread_mutex_init(&pool->run_mtx, NULL);
    pthread_mutex_init(&pool->wake_mtx, NULL);
    pthread_cond_init(&pool->wake_cv, NULL);
    pthread_mutex_init(&pool->done_mtx, NULL);
    pthread_cond_init(&pool->done_cv, NULL);

    for (int t = 0; t < pool->num_workers; t++) {
        awzeal_worker_arg_t *wa = (awzeal_worker_arg_t *)malloc(sizeof(*wa));
        if (!wa) goto fail_threads;
        wa->pool = pool;
        wa->wid = t;
        if (pthread_create(&pool->workers[t], NULL, awzeal_worker_main, wa) != 0) {
            free(wa);
            pool->num_workers = t;
            goto fail_threads;
        }
    }

    if (cfg->enable_doorbell) {
        if (pthread_create(&pool->coord_thread, NULL, awzeal_coord_main, pool) != 0) {
            goto fail_threads;
        }
        pool->has_coord = 1;
    }

    return pool;

fail_threads:
    __atomic_store_n(&pool->stop, 1, __ATOMIC_SEQ_CST);
    pthread_mutex_lock(&pool->wake_mtx);
    pthread_cond_broadcast(&pool->wake_cv);
    pthread_mutex_unlock(&pool->wake_mtx);
    for (int t = 0; t < pool->num_workers; t++) pthread_join(pool->workers[t], NULL);
    pthread_mutex_destroy(&pool->run_mtx);
    pthread_mutex_destroy(&pool->wake_mtx);
    pthread_cond_destroy(&pool->wake_cv);
    pthread_mutex_destroy(&pool->done_mtx);
    pthread_cond_destroy(&pool->done_cv);
fail:
    free(pool->workers);
    free(pool->tok_route_cnt);
    free(pool->tok_route_off);
    free(pool->active_tokens);
    free(pool->active_routes);
    free(pool->scratch_mid_q8);
    free(pool->scratch_mid_f32);
    free(pool->scratch_x_q8);
    free(pool->scratch_x_f32);
    free(pool->layers);
    free(pool);
    return NULL;
}

void awzeal_cpu_moe_pool_destroy(awzeal_cpu_moe_pool_t *pool) {
    if (!pool) return;
    if (pool->has_coord) {
        __atomic_store_n(&pool->coord_stop, 1, __ATOMIC_RELEASE);
        pthread_join(pool->coord_thread, NULL);
        pool->has_coord = 0;
    }
    __atomic_store_n(&pool->stop, 1, __ATOMIC_SEQ_CST);
    pthread_mutex_lock(&pool->wake_mtx);
    pthread_cond_broadcast(&pool->wake_cv);
    pthread_mutex_unlock(&pool->wake_mtx);
    for (int t = 0; t < pool->num_workers; t++) {
        pthread_join(pool->workers[t], NULL);
    }
    pthread_mutex_destroy(&pool->run_mtx);
    pthread_mutex_destroy(&pool->wake_mtx);
    pthread_cond_destroy(&pool->wake_cv);
    pthread_mutex_destroy(&pool->done_mtx);
    pthread_cond_destroy(&pool->done_cv);

    free(pool->workers);
    free(pool->tok_route_cnt);
    free(pool->tok_route_off);
    free(pool->active_tokens);
    free(pool->active_routes);
    free(pool->scratch_mid_q8);
    free(pool->scratch_mid_f32);
    free(pool->scratch_x_q8);
    free(pool->scratch_x_f32);
    free(pool->layers);
    free(pool);
}

const char *awzeal_cpu_moe_active_isa_name(const awzeal_cpu_moe_pool_t *pool) {
    return pool ? pool->ops.isa_name : "none";
}

int awzeal_cpu_moe_num_workers(const awzeal_cpu_moe_pool_t *pool) {
    return pool ? pool->num_workers : 0;
}

int awzeal_cpu_moe_worker_cpus(const awzeal_cpu_moe_pool_t *pool, int *out_cpus, int max_cpus) {
    if (!pool || !out_cpus || max_cpus <= 0) return 0;
    int n = pool->num_workers < max_cpus ? pool->num_workers : max_cpus;
    for (int i = 0; i < n; i++) out_cpus[i] = pool->worker_cpus[i];
    return n;
}

int awzeal_cpu_moe_spin_enabled(const awzeal_cpu_moe_pool_t *pool) {
    return pool ? pool->spin_ok : 0;
}

uint64_t awzeal_cpu_moe_doorbells_served(const awzeal_cpu_moe_pool_t *pool) {
    return pool ? __atomic_load_n(&pool->doorbells_served, __ATOMIC_ACQUIRE) : 0ULL;
}

int awzeal_cpu_moe_run_layer(
    awzeal_cpu_moe_pool_t *pool,
    int layer_id,
    int num_tokens,
    const void *x,
    const int32_t *ids,
    const float *weights,
    void *y,
    int io_is_bf16
) {
    if (!pool || !x || !ids || !weights || !y) return -1;
    if (layer_id < 0 || layer_id >= pool->cfg.num_layers) return -1;
    if (num_tokens <= 0 || num_tokens > pool->cfg.max_tokens) return -1;

    pthread_mutex_lock(&pool->run_mtx);

    const int H = pool->cfg.hidden;
    const int I = pool->cfg.inter;
    const int E = pool->cfg.num_experts;
    const int top_k = pool->cfg.top_k;
    const awzeal_moe_fmt_t fmt = pool->layers[layer_id].fmt;
    const int need_q8 = (fmt == AWZEAL_MOE_FMT_Q8_0 || fmt == AWZEAL_MOE_FMT_PTQ1_0);
    const size_t row_out_bytes = (size_t)H * (io_is_bf16 ? sizeof(uint16_t) : sizeof(float));

    int n_routes = 0;
    int n_active_tok = 0;
    for (int t = 0; t < num_tokens; t++) {
        pool->tok_route_off[t] = n_routes;
        int cnt = 0;
        for (int k = 0; k < top_k; k++) {
            int e = ids[(size_t)t * (size_t)top_k + (size_t)k];
            if (e >= 0 && e < E) {
                awzeal_active_route_t rt;
                rt.token = t;
                rt.slot_k = k;
                rt.expert_id = e;
                rt.weight = weights[(size_t)t * (size_t)top_k + (size_t)k];
                pool->active_routes[n_routes++] = rt;
                cnt++;
            }
        }
        pool->tok_route_cnt[t] = cnt;
        if (cnt > 0) {
            pool->active_tokens[n_active_tok++] = t;
        } else {
            /* Zero output row for tokens with zero CPU overflow routes */
            memset((uint8_t *)y + (size_t)t * row_out_bytes, 0, row_out_bytes);
        }
    }

    if (n_routes == 0) {
        pthread_mutex_unlock(&pool->run_mtx);
        return 0;
    }

    /* Prepare f32 + optional Q8_0 activations for active tokens */
    const int x_q8_stride = H / 32;
    for (int ti = 0; ti < n_active_tok; ti++) {
        int tok = pool->active_tokens[ti];
        float *xf = pool->scratch_x_f32 + (size_t)tok * (size_t)H;
        if (io_is_bf16) {
            awzeal_bf16_to_f32_vec((const uint16_t *)x + (size_t)tok * (size_t)H, xf, (size_t)H);
        } else {
            memcpy(xf, (const float *)x + (size_t)tok * (size_t)H, (size_t)H * sizeof(float));
        }
        if (need_q8) {
            awzeal_quantize_act_q8(xf, H, pool->scratch_x_q8 + (size_t)tok * (size_t)x_q8_stride);
        }
    }

    /* Choose Pass 1 tile size aligned to 32 (so Q8_0 block quantization stays aligned) */
    int p1_tile = AWZEAL_P1_TILE_MIN;
    if (I >= 256) p1_tile = 64;
    if (p1_tile > I) p1_tile = I;
    if (need_q8 && p1_tile >= 32) p1_tile = (p1_tile / 32) * 32;
    if (p1_tile < 1) p1_tile = 1;

    pool->cur_layer_id = layer_id;
    pool->cur_num_tokens = num_tokens;
    pool->cur_io_is_bf16 = io_is_bf16;
    pool->cur_y = y;
    pool->cur_num_active_routes = n_routes;
    pool->cur_num_active_tokens = n_active_tok;
    pool->cur_p1_tile = p1_tile;
    pool->cur_p1_tiles_per_route = (I + p1_tile - 1) / p1_tile;
    pool->cur_p1_total = n_routes * pool->cur_p1_tiles_per_route;
    pool->cur_p2_tiles_per_tok = (H + AWZEAL_P2_TILE_ROWS - 1) / AWZEAL_P2_TILE_ROWS;
    pool->cur_p2_total = n_active_tok * pool->cur_p2_tiles_per_tok;

    __atomic_store_n(&pool->p1_next, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&pool->p2_next, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&pool->completed_workers, 0, __ATOMIC_RELAXED);

    uint64_t next_gen = __atomic_load_n(&pool->submitted_gen, __ATOMIC_RELAXED) + 1ULL;
    __atomic_store_n(&pool->submitted_gen, next_gen, __ATOMIC_SEQ_CST);

    if (__atomic_load_n(&pool->parked_workers, __ATOMIC_SEQ_CST) > 0) {
        pthread_mutex_lock(&pool->wake_mtx);
        pthread_cond_broadcast(&pool->wake_cv);
        pthread_mutex_unlock(&pool->wake_mtx);
    }

    if (pool->spin_ok) {
        while (__atomic_load_n(&pool->completed_workers, __ATOMIC_ACQUIRE) < pool->num_workers) {
            awzeal_cpu_relax();
        }
    } else {
        pthread_mutex_lock(&pool->done_mtx);
        while (__atomic_load_n(&pool->completed_workers, __ATOMIC_ACQUIRE) < pool->num_workers) {
            pthread_cond_wait(&pool->done_cv, &pool->done_mtx);
        }
        pthread_mutex_unlock(&pool->done_mtx);
    }

    pthread_mutex_unlock(&pool->run_mtx);
    return 0;
}

/* ========================================================================= */
/* 6. Overlapped H2D / CPU benchbw Micro-Calibrator                          */
/* ========================================================================= */

static int awzeal_cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

typedef struct awzeal_overlap_ctx {
    awzeal_cpu_moe_pool_t *pool;
    int layer_id;
    const float *x;
    float *y;
    const float *w;
    int32_t *ids;
    int top_k;
    int num_experts;
    size_t expert_bytes;
    pthread_barrier_t *bar;
    int *stop_flag;
    double cpu_gbs;
} awzeal_overlap_ctx_t;

static void *awzeal_overlap_cpu_worker(void *arg) {
    awzeal_overlap_ctx_t *ctx = (awzeal_overlap_ctx_t *)arg;
    pthread_barrier_wait(ctx->bar);
    uint64_t t0 = awzeal_now_ns();
    uint64_t steps = 0;
    while (!__atomic_load_n(ctx->stop_flag, __ATOMIC_ACQUIRE)) {
        for (int k = 0; k < ctx->top_k; k++) {
            ctx->ids[k] = (int32_t)((steps * (uint64_t)ctx->top_k + (uint64_t)k) % (uint64_t)ctx->num_experts);
        }
        if (awzeal_cpu_moe_run_layer(ctx->pool, ctx->layer_id, 1, ctx->x, ctx->ids, ctx->w, ctx->y, 0) != 0) {
            break;
        }
        steps++;
    }
    double sec = (double)(awzeal_now_ns() - t0) * 1e-9;
    if (sec > 0.0 && steps > 0) {
        ctx->cpu_gbs = ((double)steps * (double)ctx->top_k * (double)ctx->expert_bytes) / sec / 1e9;
    } else {
        ctx->cpu_gbs = 0.0;
    }
    return NULL;
}

int awzeal_benchbw_calibrate(
    awzeal_cpu_moe_pool_t *pool,
    int layer_id,
    int warmup_iters,
    int standalone_iters,
    double overlap_seconds,
    awzeal_h2d_step_fn h2d_fn,
    void *h2d_ctx,
    awzeal_benchbw_result_t *out
) {
    if (!pool || !out || layer_id < 0 || layer_id >= pool->cfg.num_layers) return -1;
    memset(out, 0, sizeof(*out));
    if (warmup_iters < 1) warmup_iters = 4;
    if (standalone_iters < 3) standalone_iters = 16;
    if (overlap_seconds <= 0.0) overlap_seconds = 0.25;

    const int H = pool->cfg.hidden;
    const int I = pool->cfg.inter;
    const int E = pool->cfg.num_experts;
    const int top_k = pool->cfg.top_k;
    const size_t eb = awzeal_moe_expert_bytes(pool->layers[layer_id].fmt, H, I);

    float *x = (float *)awzeal_alloc_aligned(64, (size_t)H * sizeof(float));
    float *y = (float *)awzeal_alloc_aligned(64, (size_t)H * sizeof(float));
    float *w = (float *)calloc((size_t)top_k, sizeof(float));
    int32_t *ids = (int32_t *)calloc((size_t)top_k, sizeof(int32_t));
    double *samples = (double *)calloc((size_t)standalone_iters, sizeof(double));
    if (!x || !y || !w || !ids || !samples) {
        free(x); free(y); free(w); free(ids); free(samples);
        return -1;
    }

    for (int i = 0; i < H; i++) x[i] = 0.05f * (float)((i % 17) - 8);
    for (int k = 0; k < top_k; k++) w[k] = 1.0f / (float)top_k;

    /* 1. Warmup + standalone CPU MoE GEMV bandwidth (rotating expert window) */
    for (int i = 0; i < warmup_iters; i++) {
        for (int k = 0; k < top_k; k++) ids[k] = (i * top_k + k) % E;
        if (awzeal_cpu_moe_run_layer(pool, layer_id, 1, x, ids, w, y, 0) != 0) goto err;
    }
    for (int i = 0; i < standalone_iters; i++) {
        for (int k = 0; k < top_k; k++) ids[k] = ((warmup_iters + i) * top_k + k) % E;
        uint64_t t0 = awzeal_now_ns();
        if (awzeal_cpu_moe_run_layer(pool, layer_id, 1, x, ids, w, y, 0) != 0) goto err;
        samples[i] = (double)(awzeal_now_ns() - t0) * 1e-9;
    }
    qsort(samples, (size_t)standalone_iters, sizeof(double), awzeal_cmp_double);
    double med_s = samples[standalone_iters / 2];
    if (med_s <= 0.0) med_s = 1e-9;
    out->cpu_step_median_us = med_s * 1e6;
    out->cpu_standalone_gbs = ((double)top_k * (double)eb) / med_s / 1e9;
    out->worker_threads = pool->num_workers;
    out->expert_bytes = eb;
    out->isa_name = pool->ops.isa_name;

    /* 2. Optional standalone H2D + concurrent overlapped contention measurement */
    if (h2d_fn) {
        size_t bytes_once = 0;
        for (int i = 0; i < warmup_iters; i++) {
            if (h2d_fn(h2d_ctx, &bytes_once) != 0) goto err;
        }
        uint64_t total_h2d_bytes = 0;
        uint64_t t0 = awzeal_now_ns();
        for (int i = 0; i < standalone_iters; i++) {
            size_t b = 0;
            if (h2d_fn(h2d_ctx, &b) != 0) goto err;
            total_h2d_bytes += (uint64_t)b;
        }
        double h2d_s = (double)(awzeal_now_ns() - t0) * 1e-9;
        if (h2d_s > 0.0) {
            out->pcie_standalone_gbs = (double)total_h2d_bytes / h2d_s / 1e9;
        }

        /* Overlapped run: CPU MoE thread + H2D loop contend concurrently on host DRAM */
        pthread_barrier_t bar;
        pthread_barrier_init(&bar, NULL, 2);
        int stop_flag = 0;

        awzeal_overlap_ctx_t octx;
        memset(&octx, 0, sizeof(octx));
        octx.pool = pool;
        octx.layer_id = layer_id;
        octx.x = x;
        octx.y = y;
        octx.w = w;
        octx.ids = ids;
        octx.top_k = top_k;
        octx.num_experts = E;
        octx.expert_bytes = eb;
        octx.bar = &bar;
        octx.stop_flag = &stop_flag;

        pthread_t th;
        if (pthread_create(&th, NULL, awzeal_overlap_cpu_worker, &octx) != 0) {
            pthread_barrier_destroy(&bar);
            goto err;
        }

        pthread_barrier_wait(&bar);
        uint64_t ov_t0 = awzeal_now_ns();
        uint64_t ov_deadline = ov_t0 + (uint64_t)(overlap_seconds * 1e9);
        uint64_t ov_bytes = 0;
        int ov_iters = 0;
        while (ov_iters < 2 || awzeal_now_ns() < ov_deadline) {
            size_t b = 0;
            if (h2d_fn(h2d_ctx, &b) != 0) break;
            ov_bytes += (uint64_t)b;
            ov_iters++;
        }
        double ov_sec = (double)(awzeal_now_ns() - ov_t0) * 1e-9;
        __atomic_store_n(&stop_flag, 1, __ATOMIC_RELEASE);
        pthread_join(th, NULL);
        pthread_barrier_destroy(&bar);

        out->cpu_overlap_gbs = octx.cpu_gbs;
        if (ov_sec > 0.0 && ov_bytes > 0) {
            out->pcie_overlap_gbs = (double)ov_bytes / ov_sec / 1e9;
        }

        double p_eff = (out->pcie_overlap_gbs > 0.0) ? out->pcie_overlap_gbs : out->pcie_standalone_gbs;
        double c_eff = (out->cpu_overlap_gbs  > 0.0) ? out->cpu_overlap_gbs  : out->cpu_standalone_gbs;
        out->qstar_frac = awzeal_qstar_fetch_fraction(p_eff, c_eff, 0);
        out->qstar_locked_frac = awzeal_qstar_fetch_fraction(p_eff, c_eff, 1);
        out->qstar_frac_q16 = awzeal_qstar_frac_to_q16(out->qstar_frac);
        out->qstar_locked_frac_q16 = awzeal_qstar_frac_to_q16(out->qstar_locked_frac);
        out->recommend_hybrid = awzeal_qstar_recommend_hybrid(out->cpu_standalone_gbs, out->pcie_standalone_gbs, 2.0);
    }

    free(x); free(y); free(w); free(ids); free(samples);
    return 0;

err:
    free(x); free(y); free(w); free(ids); free(samples);
    return -1;
}
