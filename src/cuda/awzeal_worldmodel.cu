/* awzeal_worldmodel.cu -- Native CUDA World Model (AgentConditionedDynamics) for awzeal
 *
 * Runs batched single-step predictions and multi-step MCTS rollouts of
 * AgentConditionedDynamics:
 *     x_{t+1} = x_t + W3 * SiLU(W2 * SiLU(W1 * cat[x_t, action_emb(a), agent_emb(g)] + b1) + b2) + b3
 *
 * Entire 3-layer residual MLP executes in SM shared memory (1 block per rollout branch),
 * evaluating K=64+ branches x H steps in a single GPU launch (<0.5 ms).
 */

#include "awzeal_hip_compat.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct WmCtx {
    int ready;
    int state_dim;
    int n_actions;
    int n_agents;
    int a_emb;
    int g_emb;
    int hidden;

    float *d_action_emb; /* [n_actions, a_emb] */
    float *d_agent_emb;  /* [n_agents,  g_emb] */
    float *d_w1;         /* [hidden, in_dim]   */
    float *d_b1;         /* [hidden]           */
    float *d_w2;         /* [hidden, hidden]   */
    float *d_b2;         /* [hidden]           */
    float *d_w3;         /* [state_dim, hidden] */
    float *d_b3;         /* [state_dim]        */

    /* Reusable scratch for batched rollouts */
    float   *d_x_in;
    float   *d_x_out;
    int32_t *d_actions;
    int32_t *d_agents;
    int      cap_b;
    int      cap_b_steps;

    cudaStream_t stream;
    int          own_stream;
};

static WmCtx *g_wm = NULL;

__device__ __forceinline__ float wm_silu(float x) {
    return x / (1.0f + expf(-x));
}

/* 1 block per rollout branch (blockIdx.x in 0..B-1), blockDim.x = 128.
 * Shared memory layout:
 *   s_x   [D]
 *   s_in  [D + a_emb + g_emb]
 *   s_h1  [H]
 *   s_h2  [H]
 */
__global__ void k_wm_dynamics_rollout(
    const float   * __restrict__ x_init,     /* [B, D] */
    const int32_t * __restrict__ action_seq, /* [B, steps] */
    const int32_t * __restrict__ agent_ids,  /* [B] */
    float         * __restrict__ x_out,      /* [B, D] */
    const float   * __restrict__ action_emb,
    const float   * __restrict__ agent_emb,
    const float   * __restrict__ w1, const float * __restrict__ b1,
    const float   * __restrict__ w2, const float * __restrict__ b2,
    const float   * __restrict__ w3, const float * __restrict__ b3,
    int B, int steps, int D, int a_emb, int g_emb, int H, int n_actions, int n_agents
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    int in_dim = D + a_emb + g_emb;

    extern __shared__ float smem[];
    float *s_x  = smem;
    float *s_in = s_x + D;
    float *s_h1 = s_in + in_dim;
    float *s_h2 = s_h1 + H;

    /* Load initial state into s_x */
    const float *x0 = x_init + (size_t)b * D;
    for (int d = tid; d < D; d += blockDim.x) {
        s_x[d] = x0[d];
    }

    int g_id = agent_ids[b];
    if (g_id < 0 || g_id >= n_agents) g_id = 0;
    const float *g_vec = agent_emb + (size_t)g_id * g_emb;
    for (int j = tid; j < g_emb; j += blockDim.x) {
        s_in[D + a_emb + j] = g_vec[j];
    }
    __syncthreads();

    for (int st = 0; st < steps; st++) {
        int a_id = action_seq[(size_t)b * steps + st];
        if (a_id < 0 || a_id >= n_actions) a_id = 0;
        const float *a_vec = action_emb + (size_t)a_id * a_emb;

        for (int d = tid; d < D; d += blockDim.x) s_in[d] = s_x[d];
        for (int j = tid; j < a_emb; j += blockDim.x) s_in[D + j] = a_vec[j];
        __syncthreads();

        /* Layer 1: s_h1[H] = SiLU(W1[H, in_dim] @ s_in + b1) */
        for (int h = tid; h < H; h += blockDim.x) {
            const float *row = w1 + (size_t)h * in_dim;
            float acc = b1[h];
            for (int k = 0; k < in_dim; k++) acc += row[k] * s_in[k];
            s_h1[h] = wm_silu(acc);
        }
        __syncthreads();

        /* Layer 2: s_h2[H] = SiLU(W2[H, H] @ s_h1 + b2) */
        for (int h = tid; h < H; h += blockDim.x) {
            const float *row = w2 + (size_t)h * H;
            float acc = b2[h];
            for (int k = 0; k < H; k++) acc += row[k] * s_h1[k];
            s_h2[h] = wm_silu(acc);
        }
        __syncthreads();

        /* Layer 3 + residual: s_x[D] += W3[D, H] @ s_h2 + b3 */
        for (int d = tid; d < D; d += blockDim.x) {
            const float *row = w3 + (size_t)d * H;
            float acc = b3[d];
            for (int k = 0; k < H; k++) acc += row[k] * s_h2[k];
            s_x[d] += acc;
        }
        __syncthreads();
    }

    float *xo = x_out + (size_t)b * D;
    for (int d = tid; d < D; d += blockDim.x) {
        xo[d] = s_x[d];
    }
}

extern "C" void awzeal_wm_free(void) {
    if (!g_wm) return;
    WmCtx *w = g_wm;
    if (w->d_action_emb) cudaFree(w->d_action_emb);
    if (w->d_agent_emb)  cudaFree(w->d_agent_emb);
    if (w->d_w1)         cudaFree(w->d_w1);
    if (w->d_b1)         cudaFree(w->d_b1);
    if (w->d_w2)         cudaFree(w->d_w2);
    if (w->d_b2)         cudaFree(w->d_b2);
    if (w->d_w3)         cudaFree(w->d_w3);
    if (w->d_b3)         cudaFree(w->d_b3);
    if (w->d_x_in)       cudaFree(w->d_x_in);
    if (w->d_x_out)      cudaFree(w->d_x_out);
    if (w->d_actions)    cudaFree(w->d_actions);
    if (w->d_agents)     cudaFree(w->d_agents);
    if (w->own_stream && w->stream) cudaStreamDestroy(w->stream);
    free(w);
    g_wm = NULL;
}

static int wm_upload_f32(const float *src, size_t n, float **dst) {
    size_t bytes = n * sizeof(float);
    if (cudaMalloc(dst, bytes) != cudaSuccess) return -1;
    if (cudaMemcpy(*dst, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -2;
    return 0;
}

extern "C" int awzeal_wm_load(
    int state_dim, int n_actions, int n_agents, int a_emb, int g_emb, int hidden,
    const float *action_emb, const float *agent_emb,
    const float *w1, const float *b1,
    const float *w2, const float *b2,
    const float *w3, const float *b3
) {
    if (state_dim <= 0 || n_actions <= 0 || n_agents <= 0 || a_emb <= 0 || g_emb <= 0 || hidden <= 0) return -1;
    if (!action_emb || !agent_emb || !w1 || !b1 || !w2 || !b2 || !w3 || !b3) return -2;
    if (g_wm) awzeal_wm_free();

    WmCtx *w = (WmCtx *)calloc(1, sizeof(WmCtx));
    if (!w) return -3;
    w->state_dim = state_dim;
    w->n_actions = n_actions;
    w->n_agents  = n_agents;
    w->a_emb     = a_emb;
    w->g_emb     = g_emb;
    w->hidden    = hidden;

    if (g_gpu_model && g_gpu_model->ready) {
        w->stream     = g_gpu_model->stream;
        w->own_stream = 0;
    } else {
        cudaStreamCreate(&w->stream);
        w->own_stream = 1;
    }

    int in_dim = state_dim + a_emb + g_emb;
    int rc = 0;
    rc |= wm_upload_f32(action_emb, (size_t)n_actions * a_emb,  &w->d_action_emb);
    rc |= wm_upload_f32(agent_emb,  (size_t)n_agents  * g_emb,  &w->d_agent_emb);
    rc |= wm_upload_f32(w1,         (size_t)hidden    * in_dim, &w->d_w1);
    rc |= wm_upload_f32(b1,         (size_t)hidden,             &w->d_b1);
    rc |= wm_upload_f32(w2,         (size_t)hidden    * hidden, &w->d_w2);
    rc |= wm_upload_f32(b2,         (size_t)hidden,             &w->d_b2);
    rc |= wm_upload_f32(w3,         (size_t)state_dim * hidden, &w->d_w3);
    rc |= wm_upload_f32(b3,         (size_t)state_dim,          &w->d_b3);
    if (rc != 0) {
        g_wm = w;
        awzeal_wm_free();
        return -4;
    }

    w->ready = 1;
    g_wm = w;
    size_t kb = ((size_t)n_actions * a_emb + (size_t)n_agents * g_emb +
                 (size_t)hidden * in_dim + (size_t)hidden * hidden +
                 (size_t)state_dim * hidden + 2u * hidden + state_dim) * 4u / 1024u;
    fprintf(stderr, "[awzeal-wm] loaded AgentConditionedDynamics: D=%d, actions=%d(%d), agents=%d(%d), H=%d (%zu KiB VRAM)\n",
            state_dim, n_actions, a_emb, n_agents, g_emb, hidden, kb);
    return 0;
}

extern "C" int awzeal_wm_rollout(
    const float *x_in, const int32_t *action_seq, const int32_t *agent_ids,
    int B, int steps, float *x_out
) {
    if (!g_wm || !g_wm->ready || !x_in || !action_seq || !agent_ids || !x_out || B <= 0 || steps <= 0) return -1;
    WmCtx *w = g_wm;
    int D = w->state_dim;

    if (B > w->cap_b) {
        if (w->d_x_in)   cudaFree(w->d_x_in);
        if (w->d_x_out)  cudaFree(w->d_x_out);
        if (w->d_agents) cudaFree(w->d_agents);
        if (cudaMalloc(&w->d_x_in,   (size_t)B * D * sizeof(float)) != cudaSuccess) return -2;
        if (cudaMalloc(&w->d_x_out,  (size_t)B * D * sizeof(float)) != cudaSuccess) return -3;
        if (cudaMalloc(&w->d_agents, (size_t)B * sizeof(int32_t))   != cudaSuccess) return -4;
        w->cap_b = B;
    }
    int bs = B * steps;
    if (bs > w->cap_b_steps) {
        if (w->d_actions) cudaFree(w->d_actions);
        if (cudaMalloc(&w->d_actions, (size_t)bs * sizeof(int32_t)) != cudaSuccess) return -5;
        w->cap_b_steps = bs;
    }

    cudaStream_t st = w->stream;
    cudaMemcpyAsync(w->d_x_in,    x_in,       (size_t)B * D * sizeof(float), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w->d_actions, action_seq, (size_t)bs    * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w->d_agents,  agent_ids,  (size_t)B     * sizeof(int32_t), cudaMemcpyHostToDevice, st);

    size_t shmem = (size_t)(D + (D + w->a_emb + w->g_emb) + 2 * w->hidden) * sizeof(float);
    k_wm_dynamics_rollout<<<B, 128, shmem, st>>>(
        w->d_x_in, w->d_actions, w->d_agents, w->d_x_out,
        w->d_action_emb, w->d_agent_emb,
        w->d_w1, w->d_b1, w->d_w2, w->d_b2, w->d_w3, w->d_b3,
        B, steps, D, w->a_emb, w->g_emb, w->hidden, w->n_actions, w->n_agents
    );

    cudaMemcpyAsync(x_out, w->d_x_out, (size_t)B * D * sizeof(float), cudaMemcpyDeviceToHost, st);
    return (cudaStreamSynchronize(st) == cudaSuccess) ? 0 : -6;
}
