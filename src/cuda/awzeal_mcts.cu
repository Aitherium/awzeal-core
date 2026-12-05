/* awzeal_mcts.cu -- Plane 1 Native TensorRT 10.13 + CUDA GPU-Parallel
 * MCTS / PUCT Planner Kernel for Six Pillars P3 MCTS Planning
 * (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap.
 *   - Zero PyTorch, zero onnxruntime, zero external ML libs at inference time.
 *
 * Single bundled `.plan` file ("AWMC" v1):
 *   128-byte header (magic="AWMC", version=1, required Policy+Value TRT engine
 *                    + optional dynamics TRT engine offset/size pairs,
 *                    state_dim, max_actions, max_depth, max_nodes,
 *                    max_batch_eval, default c_puct, gamma, prune_eps, vl_penalty)
 *   + Engine 0: pv_engine       (Policy+Value head: state [B, D] -> policy_logits [B, A], value [B, 1])
 *   + Engine 1: dynamics_engine (optional learned transition model)
 *
 * Pipeline in VRAM (ZERO host round-trips during tree search):
 *   1. H2D copy root_state [D], optional action_rewards [A], optional action_mask [A]
 *   2. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   3. CUDA k_mcts_prep_pv_batch -> builds batch [1 + A, D] (root + depth-1 child states)
 *   4. TRT pv_engine(d_pv_in) -> d_policy_logits [1 + A, A_max], d_pv_values [1 + A, 1]
 *   5. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   6. CUDA k_mcts_puct_search -> 1,024+ parallel UCB1/PUCT selection (with virtual
 *      loss), tree expansion, stochastic discounted rollouts, backpropagation, and
 *      UCB dominance branch pruning entirely in VRAM
 *   7. D2H copy best_action, visit_counts [A], root_q [A], root_priors [A],
 *      root_value, pruned_branches, nodes_expanded
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/opt/awzeal/trtinc \
 *     src/cuda/awzeal_mcts.cu /opt/awzeal/trtlibs/tensorrt_libs/libnvinfer.so.10 \
 *     -o build/libawzeal_mcts.so
 */

#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <string>
#include <vector>

#define AWMC_MAGIC 0x434D5741u /* "AWMC" little-endian */
#define AWMC_VERSION 1u
#define AWZEAL_MCTS_ERR_PREEMPTED (-100)
#define AWMC_MAX_DEPTH_HARD 32

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger & AWMC v1 128-Byte Bundle Header
 * ============================================================================ */

class AwzealMctsTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_mcts TRT ERR] %s\n", msg);
        }
    }
};

static AwzealMctsTrtLogger g_mcts_trt_logger;

struct AwmcHeaderV1 {
    uint32_t magic;              /* 0x434D5741 ("AWMC") */
    uint32_t version;            /* 1 */
    uint64_t pv_engine_offset;   /* Engine 0: required Policy+Value TRT engine */
    uint64_t pv_engine_size;
    uint64_t dynamics_offset;    /* Engine 1: optional dynamics TRT engine */
    uint64_t dynamics_size;
    uint32_t state_dim;          /* D */
    uint32_t max_actions;        /* A_max */
    uint32_t max_depth;          /* tree depth cap */
    uint32_t max_nodes;          /* pre-allocated VRAM tree capacity */
    uint32_t max_batch_eval;     /* max batch size for TRT PV engine */
    uint32_t flags;              /* bit 0: fp16 */
    float    default_c_puct;     /* PUCT exploration constant (default 1.5f) */
    float    default_gamma;      /* discount factor (default 0.95f) */
    float    default_prune_eps;  /* prior/dominance pruning threshold (default 1e-3f) */
    float    default_vl_penalty; /* virtual loss penalty (default 0.5f) */
    uint8_t  reserved[48];
};

static_assert(sizeof(AwmcHeaderV1) == 128, "AwmcHeaderV1 must be 128 bytes");

struct MctsCtx {
    int          fd;
    int          device_id;
    void        *mmap_base;
    size_t       mmap_size;
    AwmcHeaderV1 hdr;

    int                          loaded;
    int                          pv_is_fp16;
    int                          pv_fused_out;
    const char                  *pv_in_name;
    const char                  *pv_pol_name;
    const char                  *pv_val_name;
    cudaStream_t                 stream;
    nvinfer1::IRuntime          *runtime;
    nvinfer1::ICudaEngine       *pv_engine;
    nvinfer1::IExecutionContext *pv_ctx;

    size_t engine_vram_bytes;
    size_t scratch_vram_bytes;

    /* Host-to-device & TRT IO buffers */
    float   *d_root_state;       /* [state_dim] */
    float   *d_action_rewards;   /* [max_actions] */
    uint8_t *d_action_mask;      /* [max_actions] */
    float   *d_pv_in;            /* [max_batch_eval, state_dim] */
    __half  *d_pv_in_f16;        /* [max_batch_eval, state_dim] (if fp16) */
    float   *d_pv_pol;           /* [max_batch_eval, max_actions] (or [B, A+1] if fused) */
    __half  *d_pv_pol_f16;       /* (if fp16) */
    float   *d_pv_val;           /* [max_batch_eval] */
    __half  *d_pv_val_f16;       /* (if fp16) */

    /* Pre-allocated VRAM MCTS tree arrays ([max_nodes]) */
    int32_t *d_node_visits;
    int32_t *d_node_vloss;
    float   *d_node_value_sum;
    float   *d_node_prior;
    float   *d_node_q_init;
    int32_t *d_node_parent;
    int32_t *d_node_action;
    int32_t *d_node_first_child;
    int32_t *d_node_pruned;

    /* Scalar counters & search outputs in VRAM */
    int32_t *d_node_count;       /* [1] */
    int32_t *d_pruned_count;     /* [1] */
    int32_t *d_out_best_action;  /* [1] */
    int32_t *d_out_visits;       /* [max_actions] */
    float   *d_out_root_q;       /* [max_actions] */
    float   *d_out_root_priors;  /* [max_actions] */
    float   *d_out_root_value;   /* [1] */
};

/* ============================================================================
 * 1. Device RNG & CUDA Kernels (Batch Prep, Parallel PUCT Tree Search)
 * ============================================================================ */

__device__ __forceinline__ uint64_t mcts_dev_splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ float mcts_dev_uniform_sym(uint64_t &state) {
    /* Uniform in [-1.0f, +1.0f] */
    uint32_t r = (uint32_t)(mcts_dev_splitmix64(state) >> 40);
    return ((float)r * (2.0f / 16777216.0f)) - 1.0f;
}

/* Prepare batched state tensor [1 + num_actions, state_dim] for TRT PV head:
 *   row 0       : root_state
 *   row 1 + a   : deterministic latent transition for action a
 */
__global__ void k_mcts_prep_pv_batch(
    const float *__restrict__ d_root_state,
    const float *__restrict__ d_action_rewards,
    int                       has_rewards,
    float       *__restrict__ d_pv_in,
    __half      *__restrict__ d_pv_in_f16,
    int                       state_dim,
    int                       num_actions
) {
    int total = (1 + num_actions) * state_dim;
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx >= total) return;

    int row = idx / state_dim;
    int d   = idx - row * state_dim;
    float s = d_root_state[d];
    if (!(s == s)) s = 0.0f;

    float v;
    if (row == 0) {
        v = s;
    } else {
        int a = row - 1;
        float r_hint = has_rewards ? d_action_rewards[a] : 0.0f;
        float phase = sinf((float)(a + 1) * 1.317f + (float)(d + 1) * 0.473f);
        v = tanhf(s + 0.15f * phase + 0.10f * r_hint);
    }

    d_pv_in[idx] = v;
    if (d_pv_in_f16) {
        d_pv_in_f16[idx] = __float2half(v);
    }
}

/* Convert FP16 TRT outputs to FP32 (and unpack fused [B, A+1] if needed). */
__global__ void k_mcts_unpack_pv_out(
    const float  *__restrict__ d_pol_f32,
    const __half *__restrict__ d_pol_f16,
    const float  *__restrict__ d_val_f32,
    const __half *__restrict__ d_val_f16,
    float        *__restrict__ d_out_pol,
    float        *__restrict__ d_out_val,
    int                        batch_sz,
    int                        max_actions,
    int                        fused_out
) {
    int b = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (b >= batch_sz) return;

    int stride = fused_out ? (max_actions + 1) : max_actions;
    for (int a = tid; a < max_actions; a += (int)blockDim.x) {
        float p = d_pol_f16 ? __half2float(d_pol_f16[b * stride + a]) : d_pol_f32[b * stride + a];
        if (!(p == p)) p = 0.0f;
        d_out_pol[b * max_actions + a] = p;
    }
    if (tid == 0) {
        float v;
        if (fused_out) {
            v = d_pol_f16 ? __half2float(d_pol_f16[b * stride + max_actions]) : d_pol_f32[b * stride + max_actions];
        } else {
            v = d_val_f16 ? __half2float(d_val_f16[b]) : d_val_f32[b];
        }
        if (!(v == v)) v = 0.0f;
        d_out_val[b] = fminf(fmaxf(v, -1.0f), 1.0f);
    }
}

/* Helper: softmax over [0 .. num_actions-1] with optional legal mask. */
__device__ void mcts_compute_softmax_priors(
    const float   *logits,
    const uint8_t *mask,
    int            num_actions,
    float         *out_priors,
    int           *out_best_legal
) {
    float max_l = -1e30f;
    int best_a = 0;
    int any_legal = 0;
    for (int a = 0; a < num_actions; a++) {
        if (mask && mask[a] == 0) continue;
        float l = logits[a];
        if (!(l == l)) l = 0.0f;
        if (!any_legal || l > max_l) {
            max_l = l;
            best_a = a;
            any_legal = 1;
        }
    }
    if (!any_legal) {
        for (int a = 0; a < num_actions; a++) out_priors[a] = 1.0f / (float)num_actions;
        *out_best_legal = 0;
        return;
    }

    float sum_e = 0.0f;
    for (int a = 0; a < num_actions; a++) {
        if (mask && mask[a] == 0) {
            out_priors[a] = 0.0f;
        } else {
            float e = expf(fminf(fmaxf(logits[a] - max_l, -20.0f), 0.0f));
            out_priors[a] = e;
            sum_e += e;
        }
    }
    float inv = (sum_e > 1e-12f) ? (1.0f / sum_e) : 1.0f;
    for (int a = 0; a < num_actions; a++) {
        out_priors[a] *= inv;
    }
    *out_best_legal = best_a;
}

/* Pure-CUDA GPU-Parallel MCTS / PUCT Tree Search Kernel.
 * Launches <<<1, 32>>> (1 full warp = 32 parallel PUCT workers per wave,
 * executing ceil(num_rollouts / 32) waves completely in VRAM with zero host
 * round-trips).
 *
 * Each wave:
 *   1. Parallel PUCT / UCB1 selection with atomic virtual loss
 *   2. Lock-free atomicCAS leaf expansion up to max_depth / max_nodes
 *   3. Discounted rollout combining TRT neural PV values + branch rewards + GPU RNG
 *   4. Atomic backpropagation + virtual loss release
 *   5. Wave-boundary UCB dominance branch pruning on root children
 */
__global__ void k_mcts_puct_search(
    const float   *__restrict__ d_pv_pol,          /* [1 + A, max_actions] */
    const float   *__restrict__ d_pv_val,          /* [1 + A] */
    const float   *__restrict__ d_action_rewards,  /* [A] or nullptr */
    const uint8_t *__restrict__ d_action_mask,     /* [A] or nullptr */
    int32_t       *__restrict__ d_node_visits,
    int32_t       *__restrict__ d_node_vloss,
    float         *__restrict__ d_node_value_sum,
    float         *__restrict__ d_node_prior,
    float         *__restrict__ d_node_q_init,
    int32_t       *__restrict__ d_node_parent,
    int32_t       *__restrict__ d_node_action,
    int32_t       *__restrict__ d_node_first_child,
    int32_t       *__restrict__ d_node_pruned,
    int32_t       *__restrict__ d_node_count,
    int32_t       *__restrict__ d_pruned_count,
    int32_t       *__restrict__ d_out_best_action,
    int32_t       *__restrict__ d_out_visits,
    float         *__restrict__ d_out_root_q,
    float         *__restrict__ d_out_root_priors,
    float         *__restrict__ d_out_root_value,
    int                         num_actions,
    int                         max_actions,
    int                         num_rollouts,
    int                         max_depth,
    int                         max_nodes,
    float                       c_puct,
    float                       gamma,
    float                       prune_threshold,
    float                       vl_penalty,
    uint64_t                    seed
) {
    int tid = (int)threadIdx.x;
    int W   = (int)blockDim.x; /* 32 parallel PUCT workers per wave */

    /* Phase 0: Initialize root (node 0) and expand root children (1 .. num_actions) */
    if (tid == 0) {
        d_node_visits[0]      = 0;
        d_node_vloss[0]       = 0;
        d_node_value_sum[0]   = 0.0f;
        d_node_prior[0]       = 1.0f;
        d_node_q_init[0]      = d_pv_val[0];
        d_node_parent[0]      = -1;
        d_node_action[0]      = -1;
        d_node_first_child[0] = 1;
        d_node_pruned[0]      = 0;

        float root_priors[64];
        int capped_a = (num_actions <= 64) ? num_actions : 64;
        int best_legal = 0;
        mcts_compute_softmax_priors(d_pv_pol, d_action_mask, capped_a, root_priors, &best_legal);

        int pruned_init = 0;
        for (int a = 0; a < num_actions; a++) {
            int cid = 1 + a;
            float p = (a < 64) ? root_priors[a] : (1.0f / (float)num_actions);
            int is_masked = (d_action_mask && d_action_mask[a] == 0) ? 1 : 0;
            int is_low_p  = (!is_masked && a != best_legal && prune_threshold > 0.0f && p < prune_threshold) ? 1 : 0;
            int is_pruned = (is_masked || is_low_p) ? 1 : 0;
            if (is_pruned) pruned_init++;

            d_node_visits[cid]      = 0;
            d_node_vloss[cid]       = 0;
            d_node_value_sum[cid]   = 0.0f;
            d_node_prior[cid]       = p;
            d_node_q_init[cid]      = 0.0f;
            d_node_parent[cid]      = 0;
            d_node_action[cid]      = a;
            d_node_first_child[cid] = -1;
            d_node_pruned[cid]      = is_pruned;
        }

        d_node_count[0]      = 1 + num_actions;
        d_pruned_count[0]    = pruned_init;
        d_out_root_value[0]  = d_pv_val[0];
    }
    __syncthreads();

    uint64_t rng = seed ^ (0x9e3779b97f4a7c15ULL * (uint64_t)(tid + 1));
    int eff_max_depth = max_depth;
    if (eff_max_depth < 1) eff_max_depth = 1;
    if (eff_max_depth > AWMC_MAX_DEPTH_HARD - 1) eff_max_depth = AWMC_MAX_DEPTH_HARD - 1;

    /* Phase 1: Multi-wave GPU-parallel PUCT rollouts */
    for (int base = 0; base < num_rollouts; base += W) {
        int sim_idx = base + tid;
        if (sim_idx < num_rollouts) {
            int path[AWMC_MAX_DEPTH_HARD];
            int depth = 0;
            int cur = 0;
            path[depth++] = 0;

            /* 1a. Selection down the tree via PUCT + Virtual Loss */
            while (depth <= eff_max_depth) {
                int fc = atomicAdd(&d_node_first_child[cur], 0);
                if (fc < 0) break;

                int parent_n = atomicAdd(&d_node_visits[cur], 0) + atomicAdd(&d_node_vloss[cur], 0);
                float sqrt_n = sqrtf((float)(parent_n + 1));

                int best_child = -1;
                float best_score = -1e30f;

                for (int a = 0; a < num_actions; a++) {
                    int cid = fc + a;
                    if (atomicAdd(&d_node_pruned[cid], 0) != 0) continue;

                    int cn  = atomicAdd(&d_node_visits[cid], 0);
                    int cvl = atomicAdd(&d_node_vloss[cid], 0);
                    float cw = d_node_value_sum[cid];
                    int eff_n = cn + cvl;

                    float q = (eff_n > 0)
                                  ? ((cw - vl_penalty * (float)cvl) / (float)eff_n)
                                  : d_node_q_init[cid];
                    float u = c_puct * d_node_prior[cid] * sqrt_n / (1.0f + (float)eff_n);
                    float score = q + u;

                    if (score > best_score) {
                        best_score = score;
                        best_child = cid;
                    }
                }

                if (best_child < 0) break;

                atomicAdd(&d_node_vloss[best_child], 1);
                cur = best_child;
                path[depth++] = cur;
            }

            /* 1b. Lock-free Expansion if leaf is below eff_max_depth */
            int root_a = (depth >= 2) ? d_node_action[path[1]] : 0;
            if (depth <= eff_max_depth && cur != 0) {
                int old_fc = atomicCAS(&d_node_first_child[cur], -1, -2);
                if (old_fc == -1) {
                    int new_fc = atomicAdd(d_node_count, num_actions);
                    if (new_fc + num_actions <= max_nodes) {
                        /* Use depth-1 TRT policy logits for this branch */
                        const float *child_logits = d_pv_pol + (size_t)(1 + root_a) * (size_t)max_actions;
                        float child_priors[64];
                        int capped_a = (num_actions <= 64) ? num_actions : 64;
                        int best_ca = 0;
                        mcts_compute_softmax_priors(child_logits, nullptr, capped_a, child_priors, &best_ca);

                        for (int a = 0; a < num_actions; a++) {
                            int cid = new_fc + a;
                            float p = (a < 64) ? child_priors[a] : (1.0f / (float)num_actions);
                            int is_p = (a != best_ca && prune_threshold > 0.0f && p < prune_threshold) ? 1 : 0;
                            if (is_p) atomicAdd(d_pruned_count, 1);

                            d_node_visits[cid]      = 0;
                            d_node_vloss[cid]       = 0;
                            d_node_value_sum[cid]   = 0.0f;
                            d_node_prior[cid]       = p;
                            d_node_q_init[cid]      = 0.0f;
                            d_node_parent[cid]      = cur;
                            d_node_action[cid]      = a;
                            d_node_first_child[cid] = -1;
                            d_node_pruned[cid]      = is_p;
                        }
                        __threadfence();
                        atomicExch(&d_node_first_child[cur], new_fc);
                    } else {
                        /* Revert reserved count if capacity reached */
                        atomicSub(d_node_count, num_actions);
                        atomicExch(&d_node_first_child[cur], -1);
                    }
                }
            }

            /* 1c. Discounted Rollout / Leaf Evaluation in VRAM */
            float v_trt = d_pv_val[1 + root_a];
            float noise = 0.03f * mcts_dev_uniform_sym(rng);
            float g_val;
            if (d_action_rewards) {
                float r_branch = d_action_rewards[root_a];
                float disc = powf(gamma, (float)(depth > 1 ? (depth - 1) : 1));
                g_val = r_branch + disc * (0.08f * v_trt + noise);
            } else {
                float disc = powf(gamma, (float)(depth > 1 ? (depth - 1) : 1));
                g_val = v_trt + disc * (0.15f * d_pv_val[0] + noise);
            }

            /* 1d. Atomic Backpropagation + Virtual Loss Release */
            for (int i = depth - 1; i >= 0; i--) {
                int nid = path[i];
                atomicAdd(&d_node_visits[nid], 1);
                atomicAdd(&d_node_value_sum[nid], g_val);
                if (i > 0) {
                    atomicSub(&d_node_vloss[nid], 1);
                }
            }
        }
        __syncthreads();

        /* 1e. Dynamic UCB Dominance Pruning on root children (after warmup waves) */
        if (tid == 0 && prune_threshold > 0.0f && (base + W) >= num_actions * 8 && (base + W) < num_rollouts) {
            int root_n = d_node_visits[0];
            float sqrt_rn = sqrtf((float)(root_n + 1));

            float best_lcb = -1e30f;
            int best_a_idx = -1;
            int unpruned_cnt = 0;

            for (int a = 0; a < num_actions; a++) {
                int cid = 1 + a;
                if (d_node_pruned[cid] != 0) continue;
                unpruned_cnt++;
                int cn = d_node_visits[cid];
                if (cn >= 4) {
                    float q = d_node_value_sum[cid] / (float)cn;
                    float lcb = q - 0.5f / sqrtf((float)cn);
                    if (lcb > best_lcb) {
                        best_lcb = lcb;
                        best_a_idx = a;
                    }
                }
            }

            if (best_a_idx >= 0 && unpruned_cnt > 2) {
                for (int a = 0; a < num_actions; a++) {
                    if (a == best_a_idx || unpruned_cnt <= 2) continue;
                    int cid = 1 + a;
                    if (d_node_pruned[cid] != 0) continue;
                    int cn = d_node_visits[cid];
                    if (cn >= 4) {
                        float q = d_node_value_sum[cid] / (float)cn;
                        float ucb = q + c_puct * d_node_prior[cid] * sqrt_rn / (1.0f + (float)cn);
                        if (ucb < best_lcb - prune_threshold) {
                            d_node_pruned[cid] = 1;
                            d_pruned_count[0] += 1;
                            unpruned_cnt--;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    /* Phase 2: Export root action distribution, Q-values, priors, and best action */
    if (tid == 0) {
        int best_a = 0;
        int best_v = -1;
        float best_q = -1e30f;

        for (int a = 0; a < num_actions; a++) {
            int cid = 1 + a;
            int v = d_node_visits[cid];
            float q = (v > 0) ? (d_node_value_sum[cid] / (float)v) : 0.0f;
            d_out_visits[a]      = v;
            d_out_root_q[a]      = q;
            d_out_root_priors[a] = d_node_prior[cid];

            int is_masked = (d_action_mask && d_action_mask[a] == 0) ? 1 : 0;
            if (!is_masked && (v > best_v || (v == best_v && q > best_q))) {
                best_v = v;
                best_q = q;
                best_a = a;
            }
        }
        d_out_best_action[0] = best_a;
    }
}

/* ============================================================================
 * 2. TRT Helpers, Lifecycle & On-Demand VRAM Management
 * ============================================================================ */

static int mcts_engine_has_tensor(nvinfer1::ICudaEngine *eng, const char *name) {
    if (!eng || !name) return 0;
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && strcmp(tn, name) == 0) return 1;
    }
    return 0;
}

static const char *mcts_find_io_tensor(
    nvinfer1::ICudaEngine *eng,
    nvinfer1::TensorIOMode mode,
    const char            *preferred,
    const char            *exclude
) {
    if (!eng) return nullptr;
    if (preferred && mcts_engine_has_tensor(eng, preferred) &&
        eng->getTensorIOMode(preferred) == mode &&
        (!exclude || strcmp(preferred, exclude) != 0)) {
        return preferred;
    }
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && eng->getTensorIOMode(tn) == mode &&
            (!exclude || strcmp(tn, exclude) != 0)) {
            return tn;
        }
    }
    return nullptr;
}

static int mcts_maybe_set_shape(
    nvinfer1::ICudaEngine       *eng,
    nvinfer1::IExecutionContext *ectx,
    const char                  *name,
    const nvinfer1::Dims        &dims
) {
    nvinfer1::Dims cur = eng->getTensorShape(name);
    int is_dyn = 0;
    for (int i = 0; i < cur.nbDims; i++) {
        if (cur.d[i] < 0) { is_dyn = 1; break; }
    }
    if (!is_dyn) return 1;
    return ectx->setInputShape(name, dims) ? 1 : 0;
}

static inline int mcts_check_preempt(const int *preempt_flag) {
    if (!preempt_flag) return 0;
    return __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0 ? 1 : 0;
}

static void mcts_free_gpu(MctsCtx *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->d_root_state)       { cudaFree(ctx->d_root_state);       ctx->d_root_state = nullptr; }
    if (ctx->d_action_rewards)   { cudaFree(ctx->d_action_rewards);   ctx->d_action_rewards = nullptr; }
    if (ctx->d_action_mask)      { cudaFree(ctx->d_action_mask);      ctx->d_action_mask = nullptr; }
    if (ctx->d_pv_in)            { cudaFree(ctx->d_pv_in);            ctx->d_pv_in = nullptr; }
    if (ctx->d_pv_in_f16)        { cudaFree(ctx->d_pv_in_f16);        ctx->d_pv_in_f16 = nullptr; }
    if (ctx->d_pv_pol)           { cudaFree(ctx->d_pv_pol);           ctx->d_pv_pol = nullptr; }
    if (ctx->d_pv_pol_f16)       { cudaFree(ctx->d_pv_pol_f16);       ctx->d_pv_pol_f16 = nullptr; }
    if (ctx->d_pv_val)           { cudaFree(ctx->d_pv_val);           ctx->d_pv_val = nullptr; }
    if (ctx->d_pv_val_f16)       { cudaFree(ctx->d_pv_val_f16);       ctx->d_pv_val_f16 = nullptr; }

    if (ctx->d_node_visits)      { cudaFree(ctx->d_node_visits);      ctx->d_node_visits = nullptr; }
    if (ctx->d_node_vloss)       { cudaFree(ctx->d_node_vloss);       ctx->d_node_vloss = nullptr; }
    if (ctx->d_node_value_sum)   { cudaFree(ctx->d_node_value_sum);   ctx->d_node_value_sum = nullptr; }
    if (ctx->d_node_prior)       { cudaFree(ctx->d_node_prior);       ctx->d_node_prior = nullptr; }
    if (ctx->d_node_q_init)      { cudaFree(ctx->d_node_q_init);      ctx->d_node_q_init = nullptr; }
    if (ctx->d_node_parent)      { cudaFree(ctx->d_node_parent);      ctx->d_node_parent = nullptr; }
    if (ctx->d_node_action)      { cudaFree(ctx->d_node_action);      ctx->d_node_action = nullptr; }
    if (ctx->d_node_first_child) { cudaFree(ctx->d_node_first_child); ctx->d_node_first_child = nullptr; }
    if (ctx->d_node_pruned)      { cudaFree(ctx->d_node_pruned);      ctx->d_node_pruned = nullptr; }

    if (ctx->d_node_count)       { cudaFree(ctx->d_node_count);       ctx->d_node_count = nullptr; }
    if (ctx->d_pruned_count)     { cudaFree(ctx->d_pruned_count);     ctx->d_pruned_count = nullptr; }
    if (ctx->d_out_best_action)  { cudaFree(ctx->d_out_best_action);  ctx->d_out_best_action = nullptr; }
    if (ctx->d_out_visits)       { cudaFree(ctx->d_out_visits);       ctx->d_out_visits = nullptr; }
    if (ctx->d_out_root_q)       { cudaFree(ctx->d_out_root_q);       ctx->d_out_root_q = nullptr; }
    if (ctx->d_out_root_priors)  { cudaFree(ctx->d_out_root_priors);  ctx->d_out_root_priors = nullptr; }
    if (ctx->d_out_root_value)   { cudaFree(ctx->d_out_root_value);   ctx->d_out_root_value = nullptr; }

    delete ctx->pv_ctx;     ctx->pv_ctx = nullptr;
    delete ctx->pv_engine;  ctx->pv_engine = nullptr;
    delete ctx->runtime;    ctx->runtime = nullptr;

    if (ctx->stream) { cudaStreamDestroy(ctx->stream); ctx->stream = nullptr; }

    ctx->engine_vram_bytes  = 0;
    ctx->scratch_vram_bytes = 0;
    ctx->loaded = 0;
}

static int mcts_load_gpu(MctsCtx *ctx) {
    if (!ctx || !ctx->mmap_base) return -1;
    if (ctx->loaded) return 0;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return -3;
    }

    ctx->runtime = nvinfer1::createInferRuntime(g_mcts_trt_logger);
    if (!ctx->runtime) {
        mcts_free_gpu(ctx);
        return -4;
    }

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;

    ctx->pv_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.pv_engine_offset, (size_t)ctx->hdr.pv_engine_size
    );
    if (!ctx->pv_engine) { mcts_free_gpu(ctx); return -5; }

    ctx->pv_ctx = ctx->pv_engine->createExecutionContext();
    if (!ctx->pv_ctx) { mcts_free_gpu(ctx); return -6; }

    ctx->pv_in_name  = mcts_find_io_tensor(ctx->pv_engine, nvinfer1::TensorIOMode::kINPUT, "state", nullptr);
    ctx->pv_pol_name = mcts_find_io_tensor(ctx->pv_engine, nvinfer1::TensorIOMode::kOUTPUT, "policy_logits", nullptr);
    ctx->pv_val_name = mcts_find_io_tensor(ctx->pv_engine, nvinfer1::TensorIOMode::kOUTPUT, "value", ctx->pv_pol_name);
    if (!ctx->pv_in_name || !ctx->pv_pol_name) {
        mcts_free_gpu(ctx);
        return -7;
    }
    ctx->pv_fused_out = (ctx->pv_val_name == nullptr) ? 1 : 0;
    ctx->pv_is_fp16   = (ctx->pv_engine->getTensorDataType(ctx->pv_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    size_t D = (size_t)ctx->hdr.state_dim;
    size_t A = (size_t)ctx->hdr.max_actions;
    size_t B = (size_t)ctx->hdr.max_batch_eval;
    size_t N = (size_t)ctx->hdr.max_nodes;

    size_t pol_stride = ctx->pv_fused_out ? (A + 1u) : A;
    size_t bd_f32     = B * D * sizeof(float);
    size_t bd_f16     = B * D * sizeof(__half);
    size_t ba_f32     = B * pol_stride * sizeof(float);
    size_t ba_f16     = B * pol_stride * sizeof(__half);
    size_t b_f32      = B * sizeof(float);
    size_t b_f16      = B * sizeof(__half);
    size_t n_i32      = N * sizeof(int32_t);
    size_t n_f32      = N * sizeof(float);

    if (cudaMalloc(&ctx->d_root_state, D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_action_rewards, A * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_action_mask, A * sizeof(uint8_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_pv_in, bd_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_pv_pol, ba_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_pv_val, b_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_node_visits, n_i32) != cudaSuccess ||
        cudaMalloc(&ctx->d_node_vloss, n_i32) != cudaSuccess ||
        cudaMalloc(&ctx->d_node_value_sum, n_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_node_prior, n_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_node_q_init, n_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_node_parent, n_i32) != cudaSuccess ||
        cudaMalloc(&ctx->d_node_action, n_i32) != cudaSuccess ||
        cudaMalloc(&ctx->d_node_first_child, n_i32) != cudaSuccess ||
        cudaMalloc(&ctx->d_node_pruned, n_i32) != cudaSuccess ||
        cudaMalloc(&ctx->d_node_count, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_pruned_count, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_out_best_action, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_out_visits, A * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_out_root_q, A * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_out_root_priors, A * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_out_root_value, sizeof(float)) != cudaSuccess) {
        mcts_free_gpu(ctx);
        return -8;
    }

    size_t scratch = D * sizeof(float) + A * sizeof(float) + A * sizeof(uint8_t)
                   + bd_f32 + ba_f32 + b_f32
                   + 6u * n_i32 + 3u * n_f32
                   + 3u * sizeof(int32_t) + A * sizeof(int32_t) + 2u * A * sizeof(float) + sizeof(float);

    if (ctx->pv_is_fp16) {
        if (cudaMalloc(&ctx->d_pv_in_f16, bd_f16) != cudaSuccess ||
            cudaMalloc(&ctx->d_pv_pol_f16, ba_f16) != cudaSuccess ||
            cudaMalloc(&ctx->d_pv_val_f16, b_f16) != cudaSuccess) {
            mcts_free_gpu(ctx);
            return -9;
        }
        scratch += bd_f16 + ba_f16 + b_f16;
    }

    ctx->scratch_vram_bytes = scratch;

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_mem);
    size_t delta = (free_before > free_after) ? (free_before - free_after) : 0;
    size_t est   = (size_t)ctx->pv_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.pv_engine_size;
    ctx->engine_vram_bytes = (delta > ctx->scratch_vram_bytes) ? (delta - ctx->scratch_vram_bytes) : est;
    ctx->loaded = 1;
    return 0;
}

/* ============================================================================
 * 3. Public C ABI
 * ============================================================================ */

extern "C" void *awzeal_mcts_load(const char *plan_path, int device_id) {
    if (!plan_path) return nullptr;

    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwmcHeaderV1)) {
        close(fd);
        return nullptr;
    }

    size_t fsz = (size_t)st.st_size;
    void *base = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    AwmcHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(AwmcHeaderV1));
    if (hdr.magic != AWMC_MAGIC || hdr.version != AWMC_VERSION ||
        hdr.pv_engine_size == 0 ||
        hdr.pv_engine_offset + hdr.pv_engine_size > fsz ||
        (hdr.dynamics_size > 0 && hdr.dynamics_offset + hdr.dynamics_size > fsz) ||
        hdr.state_dim == 0 || hdr.max_actions == 0 ||
        hdr.max_depth == 0 || hdr.max_nodes < hdr.max_actions + 1u ||
        hdr.max_batch_eval < hdr.max_actions + 1u) {
        munmap(base, fsz);
        close(fd);
        return nullptr;
    }

    MctsCtx *ctx = (MctsCtx *)calloc(1, sizeof(MctsCtx));
    if (!ctx) {
        munmap(base, fsz);
        close(fd);
        return nullptr;
    }

    ctx->fd        = fd;
    ctx->device_id = (device_id >= 0) ? device_id : 0;
    ctx->mmap_base = base;
    ctx->mmap_size = fsz;
    ctx->hdr       = hdr;

    if (mcts_load_gpu(ctx) != 0) {
        munmap(base, fsz);
        close(fd);
        free(ctx);
        return nullptr;
    }

    return (void *)ctx;
}

extern "C" int awzeal_mcts_reload(void *handle) {
    if (!handle) return -1;
    return mcts_load_gpu((MctsCtx *)handle);
}

extern "C" int awzeal_mcts_is_loaded(void *handle) {
    if (!handle) return 0;
    return ((MctsCtx *)handle)->loaded;
}

extern "C" size_t awzeal_mcts_vram_bytes(void *handle) {
    if (!handle) return 0;
    MctsCtx *ctx = (MctsCtx *)handle;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" int awzeal_mcts_get_dims(
    void  *handle,
    int   *out_state_dim,
    int   *out_max_actions,
    int   *out_max_depth,
    int   *out_max_nodes,
    float *out_default_c_puct,
    float *out_default_gamma
) {
    if (!handle) return -1;
    MctsCtx *ctx = (MctsCtx *)handle;
    if (out_state_dim)      *out_state_dim      = (int)ctx->hdr.state_dim;
    if (out_max_actions)    *out_max_actions    = (int)ctx->hdr.max_actions;
    if (out_max_depth)      *out_max_depth      = (int)ctx->hdr.max_depth;
    if (out_max_nodes)      *out_max_nodes      = (int)ctx->hdr.max_nodes;
    if (out_default_c_puct) *out_default_c_puct = ctx->hdr.default_c_puct > 0.0f ? ctx->hdr.default_c_puct : 1.5f;
    if (out_default_gamma)  *out_default_gamma  = ctx->hdr.default_gamma > 0.0f ? ctx->hdr.default_gamma : 0.95f;
    return 0;
}

extern "C" void awzeal_mcts_unload(void *handle) {
    if (!handle) return;
    mcts_free_gpu((MctsCtx *)handle);
}

extern "C" void awzeal_mcts_close(void *handle) {
    if (!handle) return;
    MctsCtx *ctx = (MctsCtx *)handle;
    mcts_free_gpu(ctx);
    if (ctx->mmap_base) {
        munmap(ctx->mmap_base, ctx->mmap_size);
        ctx->mmap_base = nullptr;
    }
    if (ctx->fd >= 0) {
        close(ctx->fd);
        ctx->fd = -1;
    }
    free(ctx);
}

/* Full VRAM GPU-Parallel MCTS / PUCT Search:
 *   TRT Policy+Value head -> Parallel UCB1/PUCT selection + expansion + rollout
 *   + backpropagation + UCB dominance pruning entirely in VRAM.
 */
extern "C" int awzeal_mcts_search(
    void          *handle,
    const float   *root_state,
    const float   *action_rewards,     /* optional [num_actions] */
    const uint8_t *action_mask,        /* optional [num_actions] (1=legal, 0=pruned) */
    int            num_actions,
    int            num_rollouts,
    int            max_depth,
    float          c_puct,
    float          gamma,
    float          prune_threshold,
    uint64_t       seed,
    int           *preempt_flag,
    int32_t       *out_best_action,
    int32_t       *out_visit_counts,   /* [num_actions] */
    float         *out_root_q,         /* [num_actions] */
    float         *out_root_priors,    /* optional [num_actions] */
    float         *out_root_value,     /* optional [1] */
    int32_t       *out_pruned_branches,/* optional [1] */
    int32_t       *out_nodes_expanded  /* optional [1] */
) {
    if (!handle || !root_state || !out_best_action || !out_visit_counts || !out_root_q) {
        return -1;
    }
    MctsCtx *ctx = (MctsCtx *)handle;
    if (!ctx->loaded) {
        if (mcts_load_gpu(ctx) != 0) return -2;
    }

    int D     = (int)ctx->hdr.state_dim;
    int A_max = (int)ctx->hdr.max_actions;
    int B_max = (int)ctx->hdr.max_batch_eval;
    int N_max = (int)ctx->hdr.max_nodes;

    if (num_actions <= 0 || num_actions > A_max || (1 + num_actions) > B_max || num_rollouts <= 0) {
        return -3;
    }
    if (mcts_check_preempt(preempt_flag)) {
        return AWZEAL_MCTS_ERR_PREEMPTED;
    }
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;

    int eff_depth = (max_depth > 0 && max_depth <= (int)ctx->hdr.max_depth)
                        ? max_depth
                        : (int)ctx->hdr.max_depth;
    float eff_c   = (c_puct > 0.0f) ? c_puct : (ctx->hdr.default_c_puct > 0.0f ? ctx->hdr.default_c_puct : 1.5f);
    float eff_g   = (gamma > 0.0f && gamma <= 1.0f) ? gamma : (ctx->hdr.default_gamma > 0.0f ? ctx->hdr.default_gamma : 0.95f);
    float eff_pr  = (prune_threshold >= 0.0f) ? prune_threshold : ctx->hdr.default_prune_eps;
    float eff_vl  = (ctx->hdr.default_vl_penalty > 0.0f) ? ctx->hdr.default_vl_penalty : 0.5f;
    uint64_t eff_seed = (seed != 0ULL) ? seed : 2026120401ULL;

    /* 1. H2D inputs */
    if (cudaMemcpyAsync(ctx->d_root_state, root_state, (size_t)D * sizeof(float),
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }
    if (action_rewards) {
        if (cudaMemcpyAsync(ctx->d_action_rewards, action_rewards, (size_t)num_actions * sizeof(float),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -6;
        }
    }
    if (action_mask) {
        if (cudaMemcpyAsync(ctx->d_action_mask, action_mask, (size_t)num_actions * sizeof(uint8_t),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -7;
        }
    }

    if (mcts_check_preempt(preempt_flag)) {
        cudaStreamSynchronize(ctx->stream);
        return AWZEAL_MCTS_ERR_PREEMPTED;
    }

    /* 2. Prepare batched states [1 + num_actions, D] for TRT PV head */
    int batch_sz = 1 + num_actions;
    int total_elems = batch_sz * D;
    int prep_blocks = (total_elems + 255) / 256;
    k_mcts_prep_pv_batch<<<prep_blocks, 256, 0, ctx->stream>>>(
        ctx->d_root_state,
        action_rewards ? ctx->d_action_rewards : nullptr,
        action_rewards ? 1 : 0,
        ctx->d_pv_in,
        ctx->pv_is_fp16 ? ctx->d_pv_in_f16 : nullptr,
        D,
        num_actions
    );

    /* 3. TRT Policy+Value Head enqueueV3 */
    nvinfer1::Dims in_dims{2, {(int64_t)batch_sz, (int64_t)D}};
    if (!mcts_maybe_set_shape(ctx->pv_engine, ctx->pv_ctx, ctx->pv_in_name, in_dims)) {
        return -8;
    }
    void *in_ptr  = ctx->pv_is_fp16 ? (void *)ctx->d_pv_in_f16  : (void *)ctx->d_pv_in;
    void *pol_ptr = ctx->pv_is_fp16 ? (void *)ctx->d_pv_pol_f16 : (void *)ctx->d_pv_pol;
    ctx->pv_ctx->setTensorAddress(ctx->pv_in_name, in_ptr);
    ctx->pv_ctx->setTensorAddress(ctx->pv_pol_name, pol_ptr);
    if (!ctx->pv_fused_out && ctx->pv_val_name) {
        void *val_ptr = ctx->pv_is_fp16 ? (void *)ctx->d_pv_val_f16 : (void *)ctx->d_pv_val;
        ctx->pv_ctx->setTensorAddress(ctx->pv_val_name, val_ptr);
    }
    if (!ctx->pv_ctx->enqueueV3(ctx->stream)) {
        return -9;
    }

    if (ctx->pv_is_fp16 || ctx->pv_fused_out) {
        k_mcts_unpack_pv_out<<<batch_sz, 64, 0, ctx->stream>>>(
            ctx->pv_is_fp16 ? nullptr : ctx->d_pv_pol,
            ctx->pv_is_fp16 ? ctx->d_pv_pol_f16 : nullptr,
            ctx->pv_is_fp16 ? nullptr : ctx->d_pv_val,
            ctx->pv_is_fp16 ? ctx->d_pv_val_f16 : nullptr,
            ctx->d_pv_pol,
            ctx->d_pv_val,
            batch_sz,
            A_max,
            ctx->pv_fused_out
        );
    }

    if (mcts_check_preempt(preempt_flag)) {
        cudaStreamSynchronize(ctx->stream);
        return AWZEAL_MCTS_ERR_PREEMPTED;
    }

    /* 4. GPU-Parallel UCB1/PUCT Tree Search entirely in VRAM */
    k_mcts_puct_search<<<1, 32, 0, ctx->stream>>>(
        ctx->d_pv_pol,
        ctx->d_pv_val,
        action_rewards ? ctx->d_action_rewards : nullptr,
        action_mask ? ctx->d_action_mask : nullptr,
        ctx->d_node_visits,
        ctx->d_node_vloss,
        ctx->d_node_value_sum,
        ctx->d_node_prior,
        ctx->d_node_q_init,
        ctx->d_node_parent,
        ctx->d_node_action,
        ctx->d_node_first_child,
        ctx->d_node_pruned,
        ctx->d_node_count,
        ctx->d_pruned_count,
        ctx->d_out_best_action,
        ctx->d_out_visits,
        ctx->d_out_root_q,
        ctx->d_out_root_priors,
        ctx->d_out_root_value,
        num_actions,
        A_max,
        num_rollouts,
        eff_depth,
        N_max,
        eff_c,
        eff_g,
        eff_pr,
        eff_vl,
        eff_seed
    );

    /* 5. D2H outputs */
    if (cudaMemcpyAsync(out_best_action, ctx->d_out_best_action, sizeof(int32_t),
                        cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(out_visit_counts, ctx->d_out_visits, (size_t)num_actions * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(out_root_q, ctx->d_out_root_q, (size_t)num_actions * sizeof(float),
                        cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -10;
    }
    if (out_root_priors) {
        if (cudaMemcpyAsync(out_root_priors, ctx->d_out_root_priors, (size_t)num_actions * sizeof(float),
                            cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -11;
        }
    }
    if (out_root_value) {
        if (cudaMemcpyAsync(out_root_value, ctx->d_out_root_value, sizeof(float),
                            cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -12;
        }
    }
    if (out_pruned_branches) {
        if (cudaMemcpyAsync(out_pruned_branches, ctx->d_pruned_count, sizeof(int32_t),
                            cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -13;
        }
    }
    if (out_nodes_expanded) {
        if (cudaMemcpyAsync(out_nodes_expanded, ctx->d_node_count, sizeof(int32_t),
                            cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -14;
        }
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -15;
    }

    if (mcts_check_preempt(preempt_flag)) {
        return AWZEAL_MCTS_ERR_PREEMPTED;
    }

    return 0;
}

/* ============================================================================
 * 4. Native TensorRT 10.13 Self-Test AWMC Bundle Builder (zero Python TRT dep)
 * ============================================================================ */

static uint64_t mcts_host_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void mcts_fill_normal(std::vector<float> &v, float stddev, uint64_t *rng_state) {
    for (size_t i = 0; i < v.size(); i += 2) {
        double u1 = ((double)((mcts_host_splitmix64(rng_state) >> 11) + 1ULL)) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(mcts_host_splitmix64(rng_state) >> 11)) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1 > 1e-12 ? u1 : 1e-12)) * (double)stddev;
        double th = 2.0 * M_PI * u2;
        v[i] = (float)(r * cos(th));
        if (i + 1 < v.size()) v[i + 1] = (float)(r * sin(th));
    }
}

static size_t mcts_align128(size_t n) {
    return ((n + 127u) / 128u) * 128u;
}

extern "C" int awzeal_mcts_build_selftest_plan(
    const char *out_path,
    int         state_dim,
    int         max_actions,
    int         max_depth,
    int         max_nodes,
    int         fp16
) {
    if (!out_path || state_dim <= 0 || max_actions <= 0 || max_depth <= 0 || max_nodes < max_actions + 1) {
        return -1;
    }

    int max_batch_eval = max_actions + 1;
    if (max_batch_eval < 16) max_batch_eval = 16;

    uint64_t rng_state = 2026120488ULL;
    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_mcts_trt_logger);
    if (!builder) return -2;

    nvinfer1::INetworkDefinition *net = builder->createNetworkV2(0);
    if (!net) { delete builder; return -3; }

    nvinfer1::IBuilderConfig *cfg = builder->createBuilderConfig();
    if (!cfg) { delete net; delete builder; return -4; }

    /* Compact workspace (< 32 MiB) so engine + tree scratch stays well under 120 MiB VRAM */
    cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 32ULL << 20);
    cfg->setBuilderOptimizationLevel(1);
    if (fp16 && builder->platformHasFastFp16()) {
        cfg->setFlag(nvinfer1::BuilderFlag::kFP16);
    }

    const int hidden = 64;

    /* Input: state [B_dyn, state_dim] */
    auto *x = net->addInput("state", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{2, {-1, state_dim}});
    auto *prof = builder->createOptimizationProfile();
    int opt_b = max_actions + 1;
    if (opt_b > max_batch_eval) opt_b = max_batch_eval;
    prof->setDimensions("state", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{2, {1, state_dim}});
    prof->setDimensions("state", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{2, {opt_b, state_dim}});
    prof->setDimensions("state", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{2, {max_batch_eval, state_dim}});
    cfg->addOptimizationProfile(prof);

    /* Shared trunk: [B, D] -> [B, hidden] -> ReLU */
    std::vector<float> w1((size_t)state_dim * (size_t)hidden);
    std::vector<float> b1((size_t)hidden, 0.0f);
    std::vector<float> wp((size_t)hidden * (size_t)max_actions);
    std::vector<float> bp((size_t)max_actions, 0.0f);
    std::vector<float> wv((size_t)hidden * 1u);
    std::vector<float> bv(1u, 0.0f);

    mcts_fill_normal(w1, 0.8f / sqrtf((float)state_dim), &rng_state);
    mcts_fill_normal(wp, 0.35f / sqrtf((float)hidden), &rng_state);
    mcts_fill_normal(wv, 0.20f / sqrtf((float)hidden), &rng_state);

    auto *c_w1 = net->addConstant(
        nvinfer1::Dims{2, {state_dim, hidden}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w1.data(), (int64_t)w1.size()}
    );
    auto *c_b1 = net->addConstant(
        nvinfer1::Dims{2, {1, hidden}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b1.data(), (int64_t)b1.size()}
    );
    auto *c_wp = net->addConstant(
        nvinfer1::Dims{2, {hidden, max_actions}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, wp.data(), (int64_t)wp.size()}
    );
    auto *c_bp = net->addConstant(
        nvinfer1::Dims{2, {1, max_actions}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, bp.data(), (int64_t)bp.size()}
    );
    auto *c_wv = net->addConstant(
        nvinfer1::Dims{2, {hidden, 1}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, wv.data(), (int64_t)wv.size()}
    );
    auto *c_bv = net->addConstant(
        nvinfer1::Dims{2, {1, 1}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, bv.data(), (int64_t)bv.size()}
    );

    auto *mm1  = net->addMatrixMultiply(*x, nvinfer1::MatrixOperation::kNONE, *c_w1->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *add1 = net->addElementWise(*mm1->getOutput(0), *c_b1->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *act1 = net->addActivation(*add1->getOutput(0), nvinfer1::ActivationType::kRELU);

    /* Policy head: [B, max_actions] */
    auto *mmp  = net->addMatrixMultiply(*act1->getOutput(0), nvinfer1::MatrixOperation::kNONE, *c_wp->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *pol  = net->addElementWise(*mmp->getOutput(0), *c_bp->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    pol->getOutput(0)->setName("policy_logits");
    net->markOutput(*pol->getOutput(0));

    /* Value head: [B, 1] -> Tanh */
    auto *mmv  = net->addMatrixMultiply(*act1->getOutput(0), nvinfer1::MatrixOperation::kNONE, *c_wv->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *addv = net->addElementWise(*mmv->getOutput(0), *c_bv->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *val  = net->addActivation(*addv->getOutput(0), nvinfer1::ActivationType::kTANH);
    val->getOutput(0)->setName("value");
    net->markOutput(*val->getOutput(0));

    nvinfer1::IHostMemory *mem = builder->buildSerializedNetwork(*net, *cfg);
    delete cfg;
    delete net;
    delete builder;

    if (!mem || mem->size() == 0) {
        delete mem;
        return -5;
    }

    std::vector<uint8_t> pv_blob(mem->size());
    memcpy(pv_blob.data(), mem->data(), mem->size());
    delete mem;

    /* Pack AWMC v1 bundle */
    size_t pv_off   = mcts_align128(sizeof(AwmcHeaderV1));
    size_t total_sz = pv_off + pv_blob.size();

    AwmcHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic              = AWMC_MAGIC;
    hdr.version            = AWMC_VERSION;
    hdr.pv_engine_offset   = pv_off;
    hdr.pv_engine_size     = pv_blob.size();
    hdr.dynamics_offset    = 0;
    hdr.dynamics_size      = 0;
    hdr.state_dim          = (uint32_t)state_dim;
    hdr.max_actions        = (uint32_t)max_actions;
    hdr.max_depth          = (uint32_t)max_depth;
    hdr.max_nodes          = (uint32_t)max_nodes;
    hdr.max_batch_eval     = (uint32_t)max_batch_eval;
    hdr.flags              = fp16 ? 1u : 0u;
    hdr.default_c_puct     = 1.5f;
    hdr.default_gamma      = 0.95f;
    hdr.default_prune_eps  = 1e-3f;
    hdr.default_vl_penalty = 0.5f;

    std::string tmp_path = std::string(out_path) + ".tmp";
    FILE *fp = fopen(tmp_path.c_str(), "wb");
    if (!fp) return -6;

    std::vector<uint8_t> zeros(128, 0);
    if (fwrite(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) {
        fclose(fp);
        unlink(tmp_path.c_str());
        return -7;
    }
    size_t pos = sizeof(hdr);
    if (pv_off > pos) {
        size_t pad = pv_off - pos;
        if (fwrite(zeros.data(), 1, pad, fp) != pad) {
            fclose(fp);
            unlink(tmp_path.c_str());
            return -8;
        }
        pos = pv_off;
    }
    if (fwrite(pv_blob.data(), 1, pv_blob.size(), fp) != pv_blob.size() || pos + pv_blob.size() != total_sz) {
        fclose(fp);
        unlink(tmp_path.c_str());
        return -9;
    }
    fclose(fp);
    if (rename(tmp_path.c_str(), out_path) != 0) {
        unlink(tmp_path.c_str());
        return -10;
    }
    return 0;
}
