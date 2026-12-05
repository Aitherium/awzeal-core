/* awzeal_gnn.cu -- Plane 1 Native TensorRT 10.13 + CUDA Graph / Network-Flow
 * & Code-Topology GNN Engine (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap.
 *   - Zero PyTorch, zero onnxruntime, zero external ML libs at inference time.
 *
 * Single bundled `.plan` file ("AWGN" v1):
 *   128-byte header (magic="AWGN", version=1, required node_head + optional
 *                    edge_head engine offset/size pairs, graph capacity
 *                    geometry [max_nodes, max_edges, feat_dim, embed_dim],
 *                    num_hops, domain_flags, anomaly/blast-radius thresholds)
 *   + Engine 0: node_head (required TRT node embedding & anomaly scoring head:
 *                          h_in [1, N_dyn, 2*F + 4] ->
 *                          embeddings [1, N_dyn, D_emb],
 *                          anomaly_logits [1, N_dyn, 1])
 *   + Engine 1: edge_head (optional TRT edge scoring head:
 *                          edge_in [1, E_dyn, 2*D_emb + 1] ->
 *                          edge_logits [1, E_dyn, 1])
 *
 * Pipeline in VRAM (ZERO host round-trips between CSR MP, TRT, and blast-radius):
 *   1. H2D copy node_feats [N, F], CSR row_ptr [N+1], col_idx [E], edge_weights [E]
 *   2. CUDA k_gnn_csr_degree -> weighted degree, log1p(deg), inv_sqrt_deg
 *   3. CUDA k_gnn_csr_mp (1-hop & optional 2-hop symmetric degree-normalized
 *      sparse CSR edge message passing: D^{-1/2} A D^{-1/2} X)
 *   4. CUDA k_gnn_feat_mean + k_gnn_node_raw_stats + k_gnn_stat_moments
 *      (2.5-sigma-clipped graph baseline stats) + k_gnn_pack_aggr
 *      -> h_in [1, N, 2*F + 4] (FP32 / FP16)
 *   5. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   6. TRT node_head(h_in) -> embeddings [1, N, D_emb] + anomaly_logits [1, N, 1]
 *   7. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   8. CUDA k_gnn_postprocess_anomaly -> sigmoid anomaly scores in [0, 1]
 *   9. CUDA k_gnn_blast_radius -> 2-hop CSR blast-radius impact scores in [0, 1]
 *  10. Optional TRT edge_head or CUDA k_gnn_edge_scores_cuda -> edge scores [0, 1]
 *  11. D2H copy outputs + top-k blast-radius node selection
 *
 * Supported graph / topology domains:
 *   - AWGN_DOMAIN_FIREWALL    (1): AitherFirewall packet-flow intrusion detection
 *   - AWGN_DOMAIN_CODEGRAPH   (2): aither-codegraph blast-radius scoring
 *   - AWGN_DOMAIN_KNOWLEDGE_GRAPH (3): knowledge-graph knowledge-graph anomalies
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/opt/awzeal/trtinc \
 *     src/cuda/awzeal_gnn.cu /opt/awzeal/trtlibs/tensorrt_libs/libnvinfer.so.10 \
 *     -o build/libawzeal_gnn.so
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

#include <algorithm>
#include <numeric>
#include <string>
#include <vector>

#define AWGN_MAGIC 0x4E475741u /* "AWGN" little-endian */
#define AWGN_VERSION 1u
#define AWZEAL_GNN_ERR_PREEMPTED (-100)

#define AWGN_DOMAIN_GENERIC      0u
#define AWGN_DOMAIN_FIREWALL     1u
#define AWGN_DOMAIN_CODEGRAPH    2u
#define AWGN_DOMAIN_KNOWLEDGE_GRAPH  3u

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger & AWGN v1 128-Byte Bundle Header
 * ============================================================================ */

class AwzealGnnTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_gnn TRT ERR] %s\n", msg);
        }
    }
};

static AwzealGnnTrtLogger g_gnn_trt_logger;

struct AwgnHeaderV1 {
    uint32_t magic;            /* 0x4E475741 ("AWGN") */
    uint32_t version;          /* 1 */
    uint64_t node_head_offset; /* Engine 0: required TRT node head */
    uint64_t node_head_size;
    uint64_t edge_head_offset; /* Engine 1: optional TRT edge head */
    uint64_t edge_head_size;
    uint32_t max_nodes;        /* N_max */
    uint32_t max_edges;        /* E_max */
    uint32_t feat_dim;         /* F_in */
    uint32_t embed_dim;        /* D_emb */
    uint32_t num_hops;         /* CSR message-passing hops (1 or 2) */
    uint32_t domain_flags;     /* AWGN_DOMAIN_* */
    uint32_t flags;            /* bit 0: fp16 */
    float    anomaly_thresh;   /* default 0.5f */
    float    blast_alpha;      /* 1-hop reach weight (default 0.5f) */
    float    blast_beta;       /* 2-hop reach weight (default 0.25f) */
    float    norm_eps;         /* default 1e-5f */
    uint8_t  reserved[44];
};

static_assert(sizeof(AwgnHeaderV1) == 128, "AwgnHeaderV1 must be 128 bytes");

struct GnnCtx {
    int          fd;
    int          device_id;
    void        *mmap_base;
    size_t       mmap_size;
    AwgnHeaderV1 hdr;

    int                          loaded;
    int                          has_edge_head;
    int                          node_is_fp16;
    int                          edge_is_fp16;
    const char                  *node_in_name;
    const char                  *node_emb_name;
    const char                  *node_anom_name;
    const char                  *edge_in_name;
    const char                  *edge_out_name;
    cudaStream_t                 stream;
    nvinfer1::IRuntime          *runtime;
    nvinfer1::ICudaEngine       *node_engine;
    nvinfer1::IExecutionContext *node_ctx;
    nvinfer1::ICudaEngine       *edge_engine;
    nvinfer1::IExecutionContext *edge_ctx;

    size_t engine_vram_bytes;
    size_t scratch_vram_bytes;

    /* GPU scratch buffers (allocated on load, freed on unload -> 0 MiB idle) */
    float   *d_node_feats;     /* [max_nodes, feat_dim] */
    int32_t *d_row_ptr;        /* [max_nodes + 1] */
    int32_t *d_col_idx;        /* [max_edges] */
    float   *d_edge_weights;   /* [max_edges] */
    float   *d_deg;            /* [max_nodes] */
    float   *d_log_deg;        /* [max_nodes] */
    float   *d_inv_sqrt_deg;   /* [max_nodes] */
    float   *d_mp1;            /* [max_nodes, feat_dim] */
    float   *d_mp2;            /* [max_nodes, feat_dim] */
    float   *d_feat_mean;      /* [feat_dim] */
    float   *d_raw_stats;      /* [max_nodes, 4] */
    float   *d_stat_mean;      /* [4] */
    float   *d_stat_std;       /* [4] */
    float   *d_aggr_in;        /* [max_nodes, 2*feat_dim + 4] */
    __half  *d_aggr_in_f16;    /* [max_nodes, 2*feat_dim + 4] (if fp16) */
    float   *d_emb_out;        /* [max_nodes, embed_dim] */
    __half  *d_emb_out_f16;    /* [max_nodes, embed_dim] (if fp16) */
    float   *d_anom_raw;       /* [max_nodes] */
    __half  *d_anom_raw_f16;   /* [max_nodes] (if fp16) */
    float   *d_anom_out;       /* [max_nodes] in [0, 1] */
    float   *d_blast_out;      /* [max_nodes] in [0, 1] */
    float   *d_edge_scores;    /* [max_edges] in [0, 1] */
    float   *d_edge_in;        /* [max_edges, 2*embed_dim + 1] (if has_edge_head) */
    __half  *d_edge_in_f16;    /* [max_edges, 2*embed_dim + 1] (if has_edge_head && fp16) */
    float   *d_edge_raw;       /* [max_edges] (if has_edge_head) */
    __half  *d_edge_raw_f16;   /* [max_edges] (if has_edge_head && fp16) */
};

/* ============================================================================
 * 1. CUDA Kernels (CSR Degree, Symmetric Degree-Normalized Message Passing,
 *    Graph Baseline Stats, Anomaly Sigmoid, 2-Hop Blast Radius, Edge Scoring)
 * ============================================================================ */

/* Compute per-node weighted degree, log1p(degree), and D^{-1/2} in VRAM. */
__global__ void k_gnn_csr_degree(
    const int32_t *__restrict__ d_row_ptr,      /* [N + 1] */
    const float   *__restrict__ d_edge_weights, /* optional [E] */
    float         *__restrict__ d_deg,          /* [N] */
    float         *__restrict__ d_log_deg,      /* [N] */
    float         *__restrict__ d_inv_sqrt_deg, /* [N] */
    int            num_nodes,
    int            num_edges
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= num_nodes) return;

    int start = d_row_ptr[i];
    int end   = d_row_ptr[i + 1];
    if (start < 0) start = 0;
    if (end > num_edges) end = num_edges;
    if (end < start) end = start;

    float wsum = 0.0f;
    if (d_edge_weights) {
        for (int e = start; e < end; e++) {
            float w = d_edge_weights[e];
            if (w == w) wsum += fabsf(w);
        }
    } else {
        wsum = (float)(end - start);
    }

    d_deg[i]          = wsum;
    d_log_deg[i]      = log1pf(wsum);
    d_inv_sqrt_deg[i] = rsqrtf(wsum + 1.0f);
}

/* Symmetric degree-normalized CSR sparse edge message-passing kernel:
 *   out[i, f] = sum_{j in N(i)} (w_ij * inv_sqrt_deg[i] * inv_sqrt_deg[j]) * in[j, f]
 */
__global__ void k_gnn_csr_mp(
    const float   *__restrict__ d_in,           /* [N, F] */
    const int32_t *__restrict__ d_row_ptr,      /* [N + 1] */
    const int32_t *__restrict__ d_col_idx,      /* [E] */
    const float   *__restrict__ d_edge_weights, /* optional [E] */
    const float   *__restrict__ d_inv_sqrt_deg, /* [N] */
    float         *__restrict__ d_out,          /* [N, F] */
    int            num_nodes,
    int            num_edges,
    int            feat_dim
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = (size_t)num_nodes * (size_t)feat_dim;
    if (idx >= total) return;

    int i = (int)(idx / (size_t)feat_dim);
    int f = (int)(idx % (size_t)feat_dim);

    int start = d_row_ptr[i];
    int end   = d_row_ptr[i + 1];
    if (start < 0) start = 0;
    if (end > num_edges) end = num_edges;

    float inv_di = d_inv_sqrt_deg[i];
    float acc = 0.0f;
    for (int e = start; e < end; e++) {
        int j = d_col_idx[e];
        if (j >= 0 && j < num_nodes) {
            float w = d_edge_weights ? d_edge_weights[e] : 1.0f;
            if (!(w == w)) w = 1.0f;
            float norm_w = w * inv_di * d_inv_sqrt_deg[j];
            float xj = d_in[(size_t)j * (size_t)feat_dim + (size_t)f];
            if (xj == xj) acc += norm_w * xj;
        }
    }
    d_out[idx] = acc;
}

/* Per-feature graph mean over all N nodes. Grid: (feat_dim,), Block: (256,). */
__global__ void k_gnn_feat_mean(
    const float *__restrict__ d_node_feats, /* [N, F] */
    float       *__restrict__ d_feat_mean,  /* [F] */
    int          num_nodes,
    int          feat_dim
) {
    int f = (int)blockIdx.x;
    if (f >= feat_dim) return;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;

    __shared__ float s_sum[256];
    float lsum = 0.0f;
    for (int i = tid; i < num_nodes; i += bdim) {
        float v = d_node_feats[(size_t)i * (size_t)feat_dim + (size_t)f];
        if (v == v) lsum += v;
    }
    s_sum[tid] = lsum;
    __syncthreads();

    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        d_feat_mean[f] = s_sum[0] / (float)(num_nodes > 0 ? num_nodes : 1);
    }
}

/* Compute 4 raw structural topology & feature-deviation signals per node:
 *   s0 = log1p(weighted_degree)
 *   s1 = RMS feature deviation from graph centroid ||x_i - mu_x||_2 / sqrt(F)
 *   s2 = RMS neighborhood homophily mismatch ||x_i - m1_i||_2 / sqrt(F)
 *   s3 = weighted_degree
 */
__global__ void k_gnn_node_raw_stats(
    const float *__restrict__ d_node_feats, /* [N, F] */
    const float *__restrict__ d_mp1,        /* [N, F] */
    const float *__restrict__ d_feat_mean,  /* [F] */
    const float *__restrict__ d_deg,        /* [N] */
    const float *__restrict__ d_log_deg,    /* [N] */
    float       *__restrict__ d_raw_stats,  /* [N, 4] */
    int          num_nodes,
    int          feat_dim
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= num_nodes) return;

    const float *xi = d_node_feats + (size_t)i * (size_t)feat_dim;
    const float *mi = d_mp1 + (size_t)i * (size_t)feat_dim;

    float d_cent = 0.0f;
    float d_nbr  = 0.0f;
    for (int f = 0; f < feat_dim; f++) {
        float v = xi[f];
        if (!(v == v)) v = 0.0f;
        float dc = v - d_feat_mean[f];
        float dm = v - mi[f];
        d_cent += dc * dc;
        d_nbr  += dm * dm;
    }
    float inv_f = 1.0f / (float)(feat_dim > 0 ? feat_dim : 1);
    size_t base = (size_t)i * 4u;
    d_raw_stats[base + 0u] = d_log_deg[i];
    d_raw_stats[base + 1u] = sqrtf(d_cent * inv_f);
    d_raw_stats[base + 2u] = sqrtf(d_nbr * inv_f);
    d_raw_stats[base + 3u] = d_deg[i];
}

/* Compute 2.5-sigma-clipped baseline (mean, std) for each of the 4 structural
 * signals across all N nodes so an anomalous hub cannot inflate the baseline
 * variance and mask itself. Grid: (4,), Block: (256,).
 */
__global__ void k_gnn_stat_moments(
    const float *__restrict__ d_raw_stats, /* [N, 4] */
    float       *__restrict__ d_stat_mean, /* [4] */
    float       *__restrict__ d_stat_std,  /* [4] */
    int          num_nodes,
    float        eps
) {
    int k = (int)blockIdx.x;
    if (k >= 4) return;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;

    __shared__ float s_sum[256];
    __shared__ float s_sq[256];
    __shared__ int   s_cnt[256];

    float lsum = 0.0f;
    float lsq  = 0.0f;
    for (int i = tid; i < num_nodes; i += bdim) {
        float v = d_raw_stats[(size_t)i * 4u + (size_t)k];
        if (!(v == v)) v = 0.0f;
        lsum += v;
        lsq  += v * v;
    }
    s_sum[tid] = lsum;
    s_sq[tid]  = lsq;
    __syncthreads();

    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_sq[tid]  += s_sq[tid + s];
        }
        __syncthreads();
    }

    float inv_n = 1.0f / (float)(num_nodes > 0 ? num_nodes : 1);
    float mu = s_sum[0] * inv_n;
    float var = fmaxf(s_sq[0] * inv_n - mu * mu, 0.0f);
    float sigma = sqrtf(var + eps);

    float clip_lo = mu - 2.5f * sigma;
    float clip_hi = mu + 2.5f * sigma;
    float rsum = 0.0f;
    float rsq  = 0.0f;
    int   rcnt = 0;
    for (int i = tid; i < num_nodes; i += bdim) {
        float v = d_raw_stats[(size_t)i * 4u + (size_t)k];
        if (!(v == v)) v = mu;
        if (v >= clip_lo && v <= clip_hi) {
            rsum += v;
            rsq  += v * v;
            rcnt += 1;
        }
    }
    s_sum[tid] = rsum;
    s_sq[tid]  = rsq;
    s_cnt[tid] = rcnt;
    __syncthreads();

    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_sq[tid]  += s_sq[tid + s];
            s_cnt[tid] += s_cnt[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        int tot = s_cnt[0];
        if (tot >= 4) {
            float rmu = s_sum[0] / (float)tot;
            float rvar = fmaxf(s_sq[0] / (float)tot - rmu * rmu, 0.0f);
            d_stat_mean[k] = rmu;
            d_stat_std[k]  = sqrtf(rvar + eps);
        } else {
            d_stat_mean[k] = mu;
            d_stat_std[k]  = sigma;
        }
    }
}

/* Pack TRT node_head input tensor h_in [N, 2*F + 4]:
 *   [x_i (F), multi_hop_aggr_i (F), z_stats_i (4)]
 */
__global__ void k_gnn_pack_aggr(
    const float *__restrict__ d_node_feats,  /* [N, F] */
    const float *__restrict__ d_mp1,         /* [N, F] */
    const float *__restrict__ d_mp2,         /* optional [N, F] (if num_hops >= 2) */
    const float *__restrict__ d_raw_stats,   /* [N, 4] */
    const float *__restrict__ d_stat_mean,   /* [4] */
    const float *__restrict__ d_stat_std,    /* [4] */
    float       *__restrict__ d_aggr_in,     /* [N, 2*F + 4] */
    __half      *__restrict__ d_aggr_in_f16, /* optional [N, 2*F + 4] */
    int          num_nodes,
    int          feat_dim,
    float        eps
) {
    int aggr_dim = 2 * feat_dim + 4;
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = (size_t)num_nodes * (size_t)aggr_dim;
    if (idx >= total) return;

    int i = (int)(idx / (size_t)aggr_dim);
    int c = (int)(idx % (size_t)aggr_dim);

    float val = 0.0f;
    if (c < feat_dim) {
        val = d_node_feats[(size_t)i * (size_t)feat_dim + (size_t)c];
        if (!(val == val)) val = 0.0f;
    } else if (c < 2 * feat_dim) {
        int f = c - feat_dim;
        float m1 = d_mp1[(size_t)i * (size_t)feat_dim + (size_t)f];
        if (d_mp2) {
            float m2 = d_mp2[(size_t)i * (size_t)feat_dim + (size_t)f];
            val = 0.7f * m1 + 0.3f * m2;
        } else {
            val = m1;
        }
        if (!(val == val)) val = 0.0f;
    } else {
        int k = c - 2 * feat_dim;
        float raw = d_raw_stats[(size_t)i * 4u + (size_t)k];
        float mu  = d_stat_mean[k];
        float sig = fmaxf(d_stat_std[k], eps);
        val = (raw - mu) / sig;
        if (!(val == val)) val = 0.0f;
        val = fminf(fmaxf(val, -10.0f), 10.0f);
    }

    d_aggr_in[idx] = val;
    if (d_aggr_in_f16) {
        d_aggr_in_f16[idx] = __float2half(val);
    }
}

/* Post-process TRT node_head outputs:
 *   - Sigmoid anomaly_logits -> d_anom_out strictly in [0.0f, 1.0f]
 *   - Optional FP16 -> FP32 embedding conversion
 */
__global__ void k_gnn_postprocess_anomaly(
    const float  *__restrict__ d_anom_f32, /* non-null if FP32 */
    const __half *__restrict__ d_anom_f16, /* non-null if FP16 */
    float        *__restrict__ d_anom_out, /* [N] in [0, 1] */
    int           num_nodes
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= num_nodes) return;

    float logit = d_anom_f16 ? __half2float(d_anom_f16[i]) : d_anom_f32[i];
    if (!(logit == logit)) logit = 0.0f;
    logit = fminf(fmaxf(logit, -20.0f), 20.0f);
    float prob = 1.0f / (1.0f + expf(-logit));
    d_anom_out[i] = fminf(fmaxf(prob, 0.0f), 1.0f);
}

__global__ void k_gnn_half_to_float(
    const __half *__restrict__ src,
    float        *__restrict__ dst,
    size_t        n
) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i >= n) return;
    float v = __half2float(src[i]);
    dst[i] = (v == v) ? v : 0.0f;
}

/* Compute per-node 2-hop CSR blast-radius impact score in [0, 1].
 * Nodes with high anomaly score AND large 1-hop / 2-hop topological reach
 * receive the highest blast-radius scores.
 */
__global__ void k_gnn_blast_radius(
    const int32_t *__restrict__ d_row_ptr,      /* [N + 1] */
    const int32_t *__restrict__ d_col_idx,      /* [E] */
    const float   *__restrict__ d_edge_weights, /* optional [E] */
    const float   *__restrict__ d_deg,          /* [N] */
    const float   *__restrict__ d_anom_out,     /* [N] in [0, 1] */
    float         *__restrict__ d_blast_out,    /* [N] in [0, 1] */
    int            num_nodes,
    int            num_edges,
    float          alpha,
    float          beta
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= num_nodes) return;

    int start = d_row_ptr[i];
    int end   = d_row_ptr[i + 1];
    if (start < 0) start = 0;
    if (end > num_edges) end = num_edges;

    float reach2 = 0.0f;
    float nbr_anom_sum = 0.0f;
    float w_sum = 0.0f;
    for (int e = start; e < end; e++) {
        int j = d_col_idx[e];
        if (j >= 0 && j < num_nodes) {
            float w = d_edge_weights ? fabsf(d_edge_weights[e]) : 1.0f;
            if (!(w == w)) w = 1.0f;
            reach2 += w * d_deg[j];
            nbr_anom_sum += w * d_anom_out[j];
            w_sum += w;
        }
    }

    float deg_i = d_deg[i];
    float anom_i = d_anom_out[i];
    float nbr_anom_avg = nbr_anom_sum / (w_sum + 1e-6f);
    float raw = anom_i * (1.0f + alpha * log1pf(deg_i) + beta * log1pf(reach2))
              + 0.25f * nbr_anom_avg * log1pf(deg_i);
    float score = 1.0f - expf(-0.45f * fmaxf(raw, 0.0f));
    d_blast_out[i] = fminf(fmaxf(score, 0.0f), 1.0f);
}

/* Pack edge_head TRT inputs [E, 2*D_emb + 1]: [emb[u], emb[v], w_uv] */
__global__ void k_gnn_pack_edge_in(
    const int32_t *__restrict__ d_row_ptr,      /* [N + 1] */
    const int32_t *__restrict__ d_col_idx,      /* [E] */
    const float   *__restrict__ d_edge_weights, /* optional [E] */
    const float   *__restrict__ d_emb_out,      /* [N, D_emb] */
    float         *__restrict__ d_edge_in,      /* [E, 2*D_emb + 1] */
    __half        *__restrict__ d_edge_in_f16,  /* optional */
    int            num_nodes,
    int            num_edges,
    int            embed_dim
) {
    int u = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (u >= num_nodes) return;

    int start = d_row_ptr[u];
    int end   = d_row_ptr[u + 1];
    if (start < 0) start = 0;
    if (end > num_edges) end = num_edges;

    int stride = 2 * embed_dim + 1;
    const float *eu = d_emb_out + (size_t)u * (size_t)embed_dim;

    for (int e = start; e < end; e++) {
        int v = d_col_idx[e];
        if (v < 0 || v >= num_nodes) v = u;
        const float *ev = d_emb_out + (size_t)v * (size_t)embed_dim;
        float w = d_edge_weights ? d_edge_weights[e] : 1.0f;
        if (!(w == w)) w = 1.0f;

        size_t base = (size_t)e * (size_t)stride;
        for (int d = 0; d < embed_dim; d++) {
            float a = eu[d];
            float b = ev[d];
            d_edge_in[base + (size_t)d] = a;
            d_edge_in[base + (size_t)(embed_dim + d)] = b;
            if (d_edge_in_f16) {
                d_edge_in_f16[base + (size_t)d] = __float2half(a);
                d_edge_in_f16[base + (size_t)(embed_dim + d)] = __float2half(b);
            }
        }
        d_edge_in[base + (size_t)(2 * embed_dim)] = w;
        if (d_edge_in_f16) {
            d_edge_in_f16[base + (size_t)(2 * embed_dim)] = __float2half(w);
        }
    }
}

/* Native CUDA edge risk/anomaly scoring fallback when no separate edge_head TRT
 * engine is packed in the bundle: combines endpoint anomaly scores with
 * embedding cosine dissimilarity in [0, 1].
 */
__global__ void k_gnn_edge_scores_cuda(
    const int32_t *__restrict__ d_row_ptr,    /* [N + 1] */
    const int32_t *__restrict__ d_col_idx,    /* [E] */
    const float   *__restrict__ d_emb_out,    /* [N, D_emb] */
    const float   *__restrict__ d_anom_out,   /* [N] */
    float         *__restrict__ d_edge_scores,/* [E] */
    int            num_nodes,
    int            num_edges,
    int            embed_dim
) {
    int u = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (u >= num_nodes) return;

    int start = d_row_ptr[u];
    int end   = d_row_ptr[u + 1];
    if (start < 0) start = 0;
    if (end > num_edges) end = num_edges;

    const float *eu = d_emb_out + (size_t)u * (size_t)embed_dim;
    float au = d_anom_out[u];

    float nu = 0.0f;
    for (int d = 0; d < embed_dim; d++) nu += eu[d] * eu[d];
    nu = sqrtf(nu + 1e-8f);

    for (int e = start; e < end; e++) {
        int v = d_col_idx[e];
        if (v < 0 || v >= num_nodes) {
            d_edge_scores[e] = au;
            continue;
        }
        const float *ev = d_emb_out + (size_t)v * (size_t)embed_dim;
        float av = d_anom_out[v];
        float dot = 0.0f;
        float nv = 0.0f;
        for (int d = 0; d < embed_dim; d++) {
            dot += eu[d] * ev[d];
            nv  += ev[d] * ev[d];
        }
        float cos_sim = dot / (nu * sqrtf(nv + 1e-8f));
        float dissim  = 0.5f * (1.0f - fminf(fmaxf(cos_sim, -1.0f), 1.0f));
        float score   = 0.7f * (0.5f * (au + av)) + 0.3f * dissim;
        d_edge_scores[e] = fminf(fmaxf(score, 0.0f), 1.0f);
    }
}

/* ============================================================================
 * 2. TRT Helpers, Lifecycle & On-Demand VRAM Management
 * ============================================================================ */

static int gnn_engine_has_tensor(nvinfer1::ICudaEngine *eng, const char *name) {
    if (!eng || !name) return 0;
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && strcmp(tn, name) == 0) return 1;
    }
    return 0;
}

static const char *gnn_find_io_tensor(
    nvinfer1::ICudaEngine *eng,
    nvinfer1::TensorIOMode mode,
    const char            *preferred,
    const char            *exclude
) {
    if (!eng) return nullptr;
    if (preferred && gnn_engine_has_tensor(eng, preferred) &&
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

static int gnn_maybe_set_shape(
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

static inline int gnn_check_preempt(const int *preempt_flag) {
    if (!preempt_flag) return 0;
    return __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0 ? 1 : 0;
}

static void gnn_free_gpu(GnnCtx *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->d_node_feats)   { cudaFree(ctx->d_node_feats);   ctx->d_node_feats = nullptr; }
    if (ctx->d_row_ptr)      { cudaFree(ctx->d_row_ptr);      ctx->d_row_ptr = nullptr; }
    if (ctx->d_col_idx)      { cudaFree(ctx->d_col_idx);      ctx->d_col_idx = nullptr; }
    if (ctx->d_edge_weights) { cudaFree(ctx->d_edge_weights); ctx->d_edge_weights = nullptr; }
    if (ctx->d_deg)          { cudaFree(ctx->d_deg);          ctx->d_deg = nullptr; }
    if (ctx->d_log_deg)      { cudaFree(ctx->d_log_deg);      ctx->d_log_deg = nullptr; }
    if (ctx->d_inv_sqrt_deg) { cudaFree(ctx->d_inv_sqrt_deg); ctx->d_inv_sqrt_deg = nullptr; }
    if (ctx->d_mp1)          { cudaFree(ctx->d_mp1);          ctx->d_mp1 = nullptr; }
    if (ctx->d_mp2)          { cudaFree(ctx->d_mp2);          ctx->d_mp2 = nullptr; }
    if (ctx->d_feat_mean)    { cudaFree(ctx->d_feat_mean);    ctx->d_feat_mean = nullptr; }
    if (ctx->d_raw_stats)    { cudaFree(ctx->d_raw_stats);    ctx->d_raw_stats = nullptr; }
    if (ctx->d_stat_mean)    { cudaFree(ctx->d_stat_mean);    ctx->d_stat_mean = nullptr; }
    if (ctx->d_stat_std)     { cudaFree(ctx->d_stat_std);     ctx->d_stat_std = nullptr; }
    if (ctx->d_aggr_in)      { cudaFree(ctx->d_aggr_in);      ctx->d_aggr_in = nullptr; }
    if (ctx->d_aggr_in_f16)  { cudaFree(ctx->d_aggr_in_f16);  ctx->d_aggr_in_f16 = nullptr; }
    if (ctx->d_emb_out)      { cudaFree(ctx->d_emb_out);      ctx->d_emb_out = nullptr; }
    if (ctx->d_emb_out_f16)  { cudaFree(ctx->d_emb_out_f16);  ctx->d_emb_out_f16 = nullptr; }
    if (ctx->d_anom_raw)     { cudaFree(ctx->d_anom_raw);     ctx->d_anom_raw = nullptr; }
    if (ctx->d_anom_raw_f16) { cudaFree(ctx->d_anom_raw_f16); ctx->d_anom_raw_f16 = nullptr; }
    if (ctx->d_anom_out)     { cudaFree(ctx->d_anom_out);     ctx->d_anom_out = nullptr; }
    if (ctx->d_blast_out)    { cudaFree(ctx->d_blast_out);    ctx->d_blast_out = nullptr; }
    if (ctx->d_edge_scores)  { cudaFree(ctx->d_edge_scores);  ctx->d_edge_scores = nullptr; }
    if (ctx->d_edge_in)      { cudaFree(ctx->d_edge_in);      ctx->d_edge_in = nullptr; }
    if (ctx->d_edge_in_f16)  { cudaFree(ctx->d_edge_in_f16);  ctx->d_edge_in_f16 = nullptr; }
    if (ctx->d_edge_raw)     { cudaFree(ctx->d_edge_raw);     ctx->d_edge_raw = nullptr; }
    if (ctx->d_edge_raw_f16) { cudaFree(ctx->d_edge_raw_f16); ctx->d_edge_raw_f16 = nullptr; }

    delete ctx->edge_ctx;    ctx->edge_ctx = nullptr;
    delete ctx->edge_engine; ctx->edge_engine = nullptr;
    delete ctx->node_ctx;    ctx->node_ctx = nullptr;
    delete ctx->node_engine; ctx->node_engine = nullptr;
    delete ctx->runtime;     ctx->runtime = nullptr;

    if (ctx->stream) { cudaStreamDestroy(ctx->stream); ctx->stream = nullptr; }

    ctx->engine_vram_bytes  = 0;
    ctx->scratch_vram_bytes = 0;
    ctx->loaded = 0;
}

static int gnn_load_gpu(GnnCtx *ctx) {
    if (!ctx || !ctx->mmap_base) return -1;
    if (ctx->loaded) return 0;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return -3;
    }

    ctx->runtime = nvinfer1::createInferRuntime(g_gnn_trt_logger);
    if (!ctx->runtime) {
        gnn_free_gpu(ctx);
        return -4;
    }

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;

    /* Engine 0: required TRT node scoring & embedding head */
    ctx->node_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.node_head_offset, (size_t)ctx->hdr.node_head_size
    );
    if (!ctx->node_engine) { gnn_free_gpu(ctx); return -5; }
    ctx->node_ctx = ctx->node_engine->createExecutionContext();
    if (!ctx->node_ctx) { gnn_free_gpu(ctx); return -6; }

    ctx->node_in_name   = gnn_find_io_tensor(ctx->node_engine, nvinfer1::TensorIOMode::kINPUT,  "h_in", nullptr);
    ctx->node_emb_name  = gnn_find_io_tensor(ctx->node_engine, nvinfer1::TensorIOMode::kOUTPUT, "embeddings", nullptr);
    ctx->node_anom_name = gnn_find_io_tensor(ctx->node_engine, nvinfer1::TensorIOMode::kOUTPUT, "anomaly_logits", ctx->node_emb_name);
    if (!ctx->node_in_name || !ctx->node_emb_name || !ctx->node_anom_name) {
        gnn_free_gpu(ctx);
        return -7;
    }
    ctx->node_is_fp16 = (ctx->node_engine->getTensorDataType(ctx->node_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Engine 1: optional TRT edge scoring head */
    ctx->has_edge_head = 0;
    ctx->edge_is_fp16  = 0;
    if (ctx->hdr.edge_head_size > 0) {
        ctx->edge_engine = ctx->runtime->deserializeCudaEngine(
            base + ctx->hdr.edge_head_offset, (size_t)ctx->hdr.edge_head_size
        );
        if (!ctx->edge_engine) { gnn_free_gpu(ctx); return -8; }
        ctx->edge_ctx = ctx->edge_engine->createExecutionContext();
        if (!ctx->edge_ctx) { gnn_free_gpu(ctx); return -9; }
        ctx->edge_in_name  = gnn_find_io_tensor(ctx->edge_engine, nvinfer1::TensorIOMode::kINPUT,  "edge_in", nullptr);
        ctx->edge_out_name = gnn_find_io_tensor(ctx->edge_engine, nvinfer1::TensorIOMode::kOUTPUT, "edge_logits", nullptr);
        if (!ctx->edge_in_name || !ctx->edge_out_name) { gnn_free_gpu(ctx); return -10; }
        ctx->edge_is_fp16 = (ctx->edge_engine->getTensorDataType(ctx->edge_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
        ctx->has_edge_head = 1;
    }

    /* Allocate GPU scratch buffers */
    size_t N = (size_t)ctx->hdr.max_nodes;
    size_t E = (size_t)ctx->hdr.max_edges;
    size_t F = (size_t)ctx->hdr.feat_dim;
    size_t D = (size_t)ctx->hdr.embed_dim;
    size_t A = 2u * F + 4u;

    size_t nf_f32    = N * F * sizeof(float);
    size_t n1_i32    = (N + 1u) * sizeof(int32_t);
    size_t e_i32     = E * sizeof(int32_t);
    size_t e_f32     = E * sizeof(float);
    size_t n_f32     = N * sizeof(float);
    size_t n4_f32    = N * 4u * sizeof(float);
    size_t na_f32    = N * A * sizeof(float);
    size_t na_f16    = N * A * sizeof(__half);
    size_t nd_f32    = N * D * sizeof(float);
    size_t nd_f16    = N * D * sizeof(__half);
    size_t n_f16     = N * sizeof(__half);
    size_t f_f32     = F * sizeof(float);
    size_t four_f32  = 4u * sizeof(float);

    if (cudaMalloc(&ctx->d_node_feats,   nf_f32)   != cudaSuccess ||
        cudaMalloc(&ctx->d_row_ptr,      n1_i32)   != cudaSuccess ||
        cudaMalloc(&ctx->d_col_idx,      e_i32)    != cudaSuccess ||
        cudaMalloc(&ctx->d_edge_weights, e_f32)    != cudaSuccess ||
        cudaMalloc(&ctx->d_deg,          n_f32)    != cudaSuccess ||
        cudaMalloc(&ctx->d_log_deg,      n_f32)    != cudaSuccess ||
        cudaMalloc(&ctx->d_inv_sqrt_deg, n_f32)    != cudaSuccess ||
        cudaMalloc(&ctx->d_mp1,          nf_f32)   != cudaSuccess ||
        cudaMalloc(&ctx->d_mp2,          nf_f32)   != cudaSuccess ||
        cudaMalloc(&ctx->d_feat_mean,    f_f32)    != cudaSuccess ||
        cudaMalloc(&ctx->d_raw_stats,    n4_f32)   != cudaSuccess ||
        cudaMalloc(&ctx->d_stat_mean,    four_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_stat_std,     four_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_aggr_in,      na_f32)   != cudaSuccess ||
        cudaMalloc(&ctx->d_emb_out,      nd_f32)   != cudaSuccess ||
        cudaMalloc(&ctx->d_anom_raw,     n_f32)    != cudaSuccess ||
        cudaMalloc(&ctx->d_anom_out,     n_f32)    != cudaSuccess ||
        cudaMalloc(&ctx->d_blast_out,    n_f32)    != cudaSuccess ||
        cudaMalloc(&ctx->d_edge_scores,  e_f32)    != cudaSuccess) {
        gnn_free_gpu(ctx);
        return -11;
    }

    size_t scratch = 3u * nf_f32 + n1_i32 + e_i32 + 2u * e_f32 + 6u * n_f32
                   + f_f32 + n4_f32 + 2u * four_f32 + na_f32 + nd_f32;

    if (ctx->node_is_fp16) {
        if (cudaMalloc(&ctx->d_aggr_in_f16,  na_f16) != cudaSuccess ||
            cudaMalloc(&ctx->d_emb_out_f16,  nd_f16) != cudaSuccess ||
            cudaMalloc(&ctx->d_anom_raw_f16, n_f16)  != cudaSuccess) {
            gnn_free_gpu(ctx);
            return -12;
        }
        scratch += na_f16 + nd_f16 + n_f16;
    }

    if (ctx->has_edge_head) {
        size_t e_in_f32 = E * (2u * D + 1u) * sizeof(float);
        size_t e_in_f16 = E * (2u * D + 1u) * sizeof(__half);
        size_t e_f16    = E * sizeof(__half);
        if (cudaMalloc(&ctx->d_edge_in,  e_in_f32) != cudaSuccess ||
            cudaMalloc(&ctx->d_edge_raw, e_f32)    != cudaSuccess) {
            gnn_free_gpu(ctx);
            return -13;
        }
        scratch += e_in_f32 + e_f32;
        if (ctx->edge_is_fp16) {
            if (cudaMalloc(&ctx->d_edge_in_f16,  e_in_f16) != cudaSuccess ||
                cudaMalloc(&ctx->d_edge_raw_f16, e_f16)    != cudaSuccess) {
                gnn_free_gpu(ctx);
                return -14;
            }
            scratch += e_in_f16 + e_f16;
        }
    }

    ctx->scratch_vram_bytes = scratch;

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_mem);
    size_t delta = (free_before > free_after) ? (free_before - free_after) : 0;
    size_t est = (size_t)ctx->node_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.node_head_size
               + (ctx->edge_engine ? (size_t)ctx->edge_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.edge_head_size : 0u);
    ctx->engine_vram_bytes = (delta > ctx->scratch_vram_bytes) ? (delta - ctx->scratch_vram_bytes) : est;
    ctx->loaded = 1;
    return 0;
}

/* ============================================================================
 * 3. Public C ABI
 * ============================================================================ */

extern "C" void *awzeal_gnn_load(const char *plan_path, int device_id) {
    if (!plan_path) return nullptr;

    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwgnHeaderV1)) {
        close(fd);
        return nullptr;
    }

    size_t fsz = (size_t)st.st_size;
    void *base = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    AwgnHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(AwgnHeaderV1));
    if (hdr.magic != AWGN_MAGIC || hdr.version != AWGN_VERSION ||
        hdr.node_head_size == 0 ||
        hdr.node_head_offset + hdr.node_head_size > fsz ||
        (hdr.edge_head_size > 0 && hdr.edge_head_offset + hdr.edge_head_size > fsz) ||
        hdr.max_nodes == 0 || hdr.max_edges == 0 ||
        hdr.feat_dim == 0 || hdr.embed_dim == 0) {
        munmap(base, fsz);
        close(fd);
        return nullptr;
    }

    GnnCtx *ctx = (GnnCtx *)calloc(1, sizeof(GnnCtx));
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

    if (gnn_load_gpu(ctx) != 0) {
        munmap(base, fsz);
        close(fd);
        free(ctx);
        return nullptr;
    }

    return (void *)ctx;
}

extern "C" int awzeal_gnn_reload(void *handle) {
    if (!handle) return -1;
    return gnn_load_gpu((GnnCtx *)handle);
}

extern "C" int awzeal_gnn_is_loaded(void *handle) {
    if (!handle) return 0;
    return ((GnnCtx *)handle)->loaded;
}

extern "C" size_t awzeal_gnn_vram_bytes(void *handle) {
    if (!handle) return 0;
    GnnCtx *ctx = (GnnCtx *)handle;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" int awzeal_gnn_get_dims(
    void  *handle,
    int   *out_max_nodes,
    int   *out_max_edges,
    int   *out_feat_dim,
    int   *out_embed_dim,
    int   *out_num_hops,
    int   *out_domain_flags,
    float *out_anomaly_thresh
) {
    if (!handle) return -1;
    GnnCtx *ctx = (GnnCtx *)handle;
    if (out_max_nodes)      *out_max_nodes      = (int)ctx->hdr.max_nodes;
    if (out_max_edges)      *out_max_edges      = (int)ctx->hdr.max_edges;
    if (out_feat_dim)       *out_feat_dim       = (int)ctx->hdr.feat_dim;
    if (out_embed_dim)      *out_embed_dim      = (int)ctx->hdr.embed_dim;
    if (out_num_hops)       *out_num_hops       = (int)(ctx->hdr.num_hops > 0 ? ctx->hdr.num_hops : 2u);
    if (out_domain_flags)   *out_domain_flags   = (int)ctx->hdr.domain_flags;
    if (out_anomaly_thresh) *out_anomaly_thresh = ctx->hdr.anomaly_thresh > 0.0f ? ctx->hdr.anomaly_thresh : 0.5f;
    return 0;
}

extern "C" void awzeal_gnn_unload(void *handle) {
    if (!handle) return;
    gnn_free_gpu((GnnCtx *)handle);
}

extern "C" void awzeal_gnn_close(void *handle) {
    if (!handle) return;
    GnnCtx *ctx = (GnnCtx *)handle;
    gnn_free_gpu(ctx);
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

/* Full VRAM GNN pipeline:
 *   CSR degree-normalized message passing (1-2 hops) -> structural baseline stats
 *   -> TRT node_head -> anomaly scores [0, 1] + per-node embeddings
 *   -> 2-hop CSR blast-radius scoring -> top-k blast-radius nodes + optional edge scores.
 */
extern "C" int awzeal_gnn_infer(
    void          *handle,
    const float   *node_feats,
    const int32_t *row_ptr,
    const int32_t *col_idx,
    const float   *edge_weights,
    int            num_nodes,
    int            num_edges,
    int            top_k,
    int           *preempt_flag,
    float         *out_embeddings,
    float         *out_anomaly,
    float         *out_blast_scores,
    int32_t       *out_topk_nodes,
    float         *out_topk_scores,
    float         *out_edge_scores
) {
    if (!handle || !node_feats || !row_ptr || !out_anomaly) return -1;
    if (num_edges > 0 && !col_idx) return -1;

    GnnCtx *ctx = (GnnCtx *)handle;
    if (!ctx->loaded) {
        if (gnn_load_gpu(ctx) != 0) return -2;
    }

    int N_max = (int)ctx->hdr.max_nodes;
    int E_max = (int)ctx->hdr.max_edges;
    int F     = (int)ctx->hdr.feat_dim;
    int D     = (int)ctx->hdr.embed_dim;
    int hops  = (ctx->hdr.num_hops >= 1u) ? (int)ctx->hdr.num_hops : 2;
    int A     = 2 * F + 4;

    if (num_nodes <= 0 || num_nodes > N_max || num_edges < 0 || num_edges > E_max) {
        return -3;
    }
    if (gnn_check_preempt(preempt_flag)) {
        return AWZEAL_GNN_ERR_PREEMPTED;
    }
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;

    float eps   = ctx->hdr.norm_eps > 0.0f ? ctx->hdr.norm_eps : 1e-5f;
    float alpha = ctx->hdr.blast_alpha > 0.0f ? ctx->hdr.blast_alpha : 0.5f;
    float beta  = ctx->hdr.blast_beta > 0.0f ? ctx->hdr.blast_beta : 0.25f;

    /* 1. H2D copy graph features & CSR topology */
    size_t nf_bytes = (size_t)num_nodes * (size_t)F * sizeof(float);
    size_t rp_bytes = (size_t)(num_nodes + 1) * sizeof(int32_t);
    if (cudaMemcpyAsync(ctx->d_node_feats, node_feats, nf_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_row_ptr, row_ptr, rp_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }
    if (num_edges > 0) {
        if (cudaMemcpyAsync(ctx->d_col_idx, col_idx, (size_t)num_edges * sizeof(int32_t), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -5;
        }
        if (edge_weights) {
            if (cudaMemcpyAsync(ctx->d_edge_weights, edge_weights, (size_t)num_edges * sizeof(float), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
                return -5;
            }
        }
    }
    const float *d_ew = (edge_weights && num_edges > 0) ? ctx->d_edge_weights : nullptr;

    /* 2. CSR degree + 1-hop & 2-hop symmetric degree-normalized message passing */
    int n_blocks = (num_nodes + 255) / 256;
    k_gnn_csr_degree<<<n_blocks, 256, 0, ctx->stream>>>(
        ctx->d_row_ptr, d_ew, ctx->d_deg, ctx->d_log_deg, ctx->d_inv_sqrt_deg,
        num_nodes, num_edges
    );

    size_t nf_total = (size_t)num_nodes * (size_t)F;
    int nf_blocks = (int)((nf_total + 255u) / 256u);
    k_gnn_csr_mp<<<nf_blocks, 256, 0, ctx->stream>>>(
        ctx->d_node_feats, ctx->d_row_ptr, ctx->d_col_idx, d_ew, ctx->d_inv_sqrt_deg,
        ctx->d_mp1, num_nodes, num_edges, F
    );

    const float *d_mp2_ptr = nullptr;
    if (hops >= 2) {
        k_gnn_csr_mp<<<nf_blocks, 256, 0, ctx->stream>>>(
            ctx->d_mp1, ctx->d_row_ptr, ctx->d_col_idx, d_ew, ctx->d_inv_sqrt_deg,
            ctx->d_mp2, num_nodes, num_edges, F
        );
        d_mp2_ptr = ctx->d_mp2;
    }

    /* 3. Graph baseline structural stats + pack TRT node_head input [1, N, 2*F+4] */
    k_gnn_feat_mean<<<F, 256, 0, ctx->stream>>>(
        ctx->d_node_feats, ctx->d_feat_mean, num_nodes, F
    );
    k_gnn_node_raw_stats<<<n_blocks, 256, 0, ctx->stream>>>(
        ctx->d_node_feats, ctx->d_mp1, ctx->d_feat_mean, ctx->d_deg, ctx->d_log_deg,
        ctx->d_raw_stats, num_nodes, F
    );
    k_gnn_stat_moments<<<4, 256, 0, ctx->stream>>>(
        ctx->d_raw_stats, ctx->d_stat_mean, ctx->d_stat_std, num_nodes, eps
    );

    size_t na_total = (size_t)num_nodes * (size_t)A;
    int na_blocks = (int)((na_total + 255u) / 256u);
    k_gnn_pack_aggr<<<na_blocks, 256, 0, ctx->stream>>>(
        ctx->d_node_feats, ctx->d_mp1, d_mp2_ptr,
        ctx->d_raw_stats, ctx->d_stat_mean, ctx->d_stat_std,
        ctx->d_aggr_in,
        ctx->node_is_fp16 ? ctx->d_aggr_in_f16 : nullptr,
        num_nodes, F, eps
    );

    if (gnn_check_preempt(preempt_flag)) {
        cudaStreamSynchronize(ctx->stream);
        return AWZEAL_GNN_ERR_PREEMPTED;
    }

    /* 4. TRT node_head execution */
    nvinfer1::Dims node_in_dims{3, {1, (int64_t)num_nodes, (int64_t)A}};
    if (!gnn_maybe_set_shape(ctx->node_engine, ctx->node_ctx, ctx->node_in_name, node_in_dims)) {
        return -6;
    }
    void *n_in   = ctx->node_is_fp16 ? (void *)ctx->d_aggr_in_f16  : (void *)ctx->d_aggr_in;
    void *n_emb  = ctx->node_is_fp16 ? (void *)ctx->d_emb_out_f16  : (void *)ctx->d_emb_out;
    void *n_anom = ctx->node_is_fp16 ? (void *)ctx->d_anom_raw_f16 : (void *)ctx->d_anom_raw;
    ctx->node_ctx->setTensorAddress(ctx->node_in_name,   n_in);
    ctx->node_ctx->setTensorAddress(ctx->node_emb_name,  n_emb);
    ctx->node_ctx->setTensorAddress(ctx->node_anom_name, n_anom);
    if (!ctx->node_ctx->enqueueV3(ctx->stream)) {
        return -7;
    }

    if (gnn_check_preempt(preempt_flag)) {
        cudaStreamSynchronize(ctx->stream);
        return AWZEAL_GNN_ERR_PREEMPTED;
    }

    /* 5. Post-process embeddings (if FP16) + sigmoid anomaly scores [0, 1] */
    if (ctx->node_is_fp16) {
        size_t nd_total = (size_t)num_nodes * (size_t)D;
        int nd_blocks = (int)((nd_total + 255u) / 256u);
        k_gnn_half_to_float<<<nd_blocks, 256, 0, ctx->stream>>>(
            ctx->d_emb_out_f16, ctx->d_emb_out, nd_total
        );
    }
    k_gnn_postprocess_anomaly<<<n_blocks, 256, 0, ctx->stream>>>(
        ctx->node_is_fp16 ? nullptr : ctx->d_anom_raw,
        ctx->node_is_fp16 ? ctx->d_anom_raw_f16 : nullptr,
        ctx->d_anom_out,
        num_nodes
    );

    /* 6. 2-hop CSR blast-radius scoring in VRAM */
    k_gnn_blast_radius<<<n_blocks, 256, 0, ctx->stream>>>(
        ctx->d_row_ptr, ctx->d_col_idx, d_ew, ctx->d_deg, ctx->d_anom_out,
        ctx->d_blast_out, num_nodes, num_edges, alpha, beta
    );

    /* 7. Optional edge scoring (TRT edge_head or native CUDA fallback) */
    if (out_edge_scores && num_edges > 0) {
        if (ctx->has_edge_head) {
            k_gnn_pack_edge_in<<<n_blocks, 256, 0, ctx->stream>>>(
                ctx->d_row_ptr, ctx->d_col_idx, d_ew, ctx->d_emb_out,
                ctx->d_edge_in,
                ctx->edge_is_fp16 ? ctx->d_edge_in_f16 : nullptr,
                num_nodes, num_edges, D
            );
            nvinfer1::Dims edge_in_dims{3, {1, (int64_t)num_edges, (int64_t)(2 * D + 1)}};
            if (!gnn_maybe_set_shape(ctx->edge_engine, ctx->edge_ctx, ctx->edge_in_name, edge_in_dims)) {
                return -8;
            }
            void *e_in  = ctx->edge_is_fp16 ? (void *)ctx->d_edge_in_f16  : (void *)ctx->d_edge_in;
            void *e_out = ctx->edge_is_fp16 ? (void *)ctx->d_edge_raw_f16 : (void *)ctx->d_edge_raw;
            ctx->edge_ctx->setTensorAddress(ctx->edge_in_name, e_in);
            ctx->edge_ctx->setTensorAddress(ctx->edge_out_name, e_out);
            if (!ctx->edge_ctx->enqueueV3(ctx->stream)) {
                return -9;
            }
            int e_blocks = (num_edges + 255) / 256;
            k_gnn_postprocess_anomaly<<<e_blocks, 256, 0, ctx->stream>>>(
                ctx->edge_is_fp16 ? nullptr : ctx->d_edge_raw,
                ctx->edge_is_fp16 ? ctx->d_edge_raw_f16 : nullptr,
                ctx->d_edge_scores,
                num_edges
            );
        } else {
            k_gnn_edge_scores_cuda<<<n_blocks, 256, 0, ctx->stream>>>(
                ctx->d_row_ptr, ctx->d_col_idx, ctx->d_emb_out, ctx->d_anom_out,
                ctx->d_edge_scores, num_nodes, num_edges, D
            );
        }
    }

    /* 8. D2H copies */
    std::vector<float> tmp_blast;
    float *blast_host = out_blast_scores;
    if (!blast_host && top_k > 0 && (out_topk_nodes || out_topk_scores)) {
        tmp_blast.resize((size_t)num_nodes);
        blast_host = tmp_blast.data();
    }

    if (cudaMemcpyAsync(out_anomaly, ctx->d_anom_out, (size_t)num_nodes * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -10;
    }
    if (out_embeddings) {
        if (cudaMemcpyAsync(out_embeddings, ctx->d_emb_out, (size_t)num_nodes * (size_t)D * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -11;
        }
    }
    if (blast_host) {
        if (cudaMemcpyAsync(blast_host, ctx->d_blast_out, (size_t)num_nodes * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -12;
        }
    }
    if (out_edge_scores && num_edges > 0) {
        if (cudaMemcpyAsync(out_edge_scores, ctx->d_edge_scores, (size_t)num_edges * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -13;
        }
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -14;
    }

    if (gnn_check_preempt(preempt_flag)) {
        return AWZEAL_GNN_ERR_PREEMPTED;
    }

    /* 9. Top-k blast-radius nodes (descending blast score, tie-break by node id) */
    int k = top_k;
    if (k > num_nodes) k = num_nodes;
    if (k > 0 && blast_host && (out_topk_nodes || out_topk_scores)) {
        std::vector<int32_t> order((size_t)num_nodes);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(
            order.begin(),
            order.begin() + k,
            order.end(),
            [blast_host](int32_t a, int32_t b) {
                float sa = blast_host[a];
                float sb = blast_host[b];
                if (sa != sb) return sa > sb;
                return a < b;
            }
        );
        for (int i = 0; i < k; i++) {
            int32_t nid = order[(size_t)i];
            if (out_topk_nodes)  out_topk_nodes[i]  = nid;
            if (out_topk_scores) out_topk_scores[i] = blast_host[nid];
        }
    }

    return 0;
}

/* Fast CUDA-only CSR degree-normalized message passing (no TRT invocation). */
extern "C" int awzeal_gnn_csr_message_pass(
    void          *handle,
    const float   *node_feats,
    const int32_t *row_ptr,
    const int32_t *col_idx,
    const float   *edge_weights,
    int            num_nodes,
    int            num_edges,
    int            num_hops,
    int           *preempt_flag,
    float         *out_aggr_feats
) {
    if (!handle || !node_feats || !row_ptr || !out_aggr_feats) return -1;
    if (num_edges > 0 && !col_idx) return -1;

    GnnCtx *ctx = (GnnCtx *)handle;
    if (!ctx->loaded) {
        if (gnn_load_gpu(ctx) != 0) return -2;
    }

    int N_max = (int)ctx->hdr.max_nodes;
    int E_max = (int)ctx->hdr.max_edges;
    int F     = (int)ctx->hdr.feat_dim;
    if (num_nodes <= 0 || num_nodes > N_max || num_edges < 0 || num_edges > E_max) {
        return -3;
    }
    if (num_hops < 1) num_hops = 1;
    if (num_hops > 4) num_hops = 4;

    if (gnn_check_preempt(preempt_flag)) {
        return AWZEAL_GNN_ERR_PREEMPTED;
    }
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;

    size_t nf_bytes = (size_t)num_nodes * (size_t)F * sizeof(float);
    size_t rp_bytes = (size_t)(num_nodes + 1) * sizeof(int32_t);
    if (cudaMemcpyAsync(ctx->d_node_feats, node_feats, nf_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_row_ptr, row_ptr, rp_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }
    if (num_edges > 0) {
        if (cudaMemcpyAsync(ctx->d_col_idx, col_idx, (size_t)num_edges * sizeof(int32_t), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -5;
        }
        if (edge_weights) {
            if (cudaMemcpyAsync(ctx->d_edge_weights, edge_weights, (size_t)num_edges * sizeof(float), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
                return -5;
            }
        }
    }
    const float *d_ew = (edge_weights && num_edges > 0) ? ctx->d_edge_weights : nullptr;

    int n_blocks = (num_nodes + 255) / 256;
    k_gnn_csr_degree<<<n_blocks, 256, 0, ctx->stream>>>(
        ctx->d_row_ptr, d_ew, ctx->d_deg, ctx->d_log_deg, ctx->d_inv_sqrt_deg,
        num_nodes, num_edges
    );

    size_t nf_total = (size_t)num_nodes * (size_t)F;
    int nf_blocks = (int)((nf_total + 255u) / 256u);

    const float *cur_in = ctx->d_node_feats;
    float *cur_out = ctx->d_mp1;
    for (int h = 0; h < num_hops; h++) {
        k_gnn_csr_mp<<<nf_blocks, 256, 0, ctx->stream>>>(
            cur_in, ctx->d_row_ptr, ctx->d_col_idx, d_ew, ctx->d_inv_sqrt_deg,
            cur_out, num_nodes, num_edges, F
        );
        cur_in = cur_out;
        cur_out = (cur_out == ctx->d_mp1) ? ctx->d_mp2 : ctx->d_mp1;
    }

    if (cudaMemcpyAsync(out_aggr_feats, cur_in, nf_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -6;
    }
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -7;
    }
    if (gnn_check_preempt(preempt_flag)) {
        return AWZEAL_GNN_ERR_PREEMPTED;
    }
    return 0;
}

/* ============================================================================
 * 4. Native TensorRT 10.13 Self-Test AWGN Bundle Builder (zero Python TRT dep)
 * ============================================================================ */

static uint64_t gnn_host_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void gnn_fill_normal(std::vector<float> &v, float stddev, uint64_t *rng_state) {
    for (size_t i = 0; i < v.size(); i += 2) {
        double u1 = ((double)((gnn_host_splitmix64(rng_state) >> 11) + 1ULL)) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(gnn_host_splitmix64(rng_state) >> 11)) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1 > 1e-12 ? u1 : 1e-12)) * (double)stddev;
        double th = 2.0 * M_PI * u2;
        v[i] = (float)(r * cos(th));
        if (i + 1 < v.size()) v[i + 1] = (float)(r * sin(th));
    }
}

static size_t gnn_align128(size_t n) {
    return ((n + 127u) / 128u) * 128u;
}

extern "C" int awzeal_gnn_build_selftest_plan(
    const char *out_path,
    int         max_nodes,
    int         max_edges,
    int         feat_dim,
    int         embed_dim,
    int         domain_flags,
    int         fp16
) {
    if (!out_path || max_nodes <= 0 || max_edges <= 0 || feat_dim <= 0 || embed_dim <= 0) {
        return -1;
    }

    uint64_t rng_state = 2026120399ULL;
    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_gnn_trt_logger);
    if (!builder) return -2;

    nvinfer1::INetworkDefinition *net = builder->createNetworkV2(0);
    if (!net) { delete builder; return -3; }

    nvinfer1::IBuilderConfig *cfg = builder->createBuilderConfig();
    if (!cfg) { delete net; delete builder; return -4; }

    /* Compact workspace (32 MiB) so engine + scratch stays well under 120 MiB VRAM */
    cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 32ULL << 20);
    cfg->setBuilderOptimizationLevel(1);
    if (fp16 && builder->platformHasFastFp16()) {
        cfg->setFlag(nvinfer1::BuilderFlag::kFP16);
    }

    const int aggr_dim = 2 * feat_dim + 4;
    const int hidden   = 64;

    /* Input: h_in [1, N_dyn, aggr_dim] */
    auto *h_in = net->addInput("h_in", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{3, {1, -1, aggr_dim}});
    auto *prof = builder->createOptimizationProfile();
    int opt_n = (max_nodes >= 128) ? (max_nodes / 4) : max_nodes;
    if (opt_n < 1) opt_n = 1;
    prof->setDimensions("h_in", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{3, {1, 1, aggr_dim}});
    prof->setDimensions("h_in", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{3, {1, opt_n, aggr_dim}});
    prof->setDimensions("h_in", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{3, {1, max_nodes, aggr_dim}});
    cfg->addOptimizationProfile(prof);

    /* Layer 1: [1, N, aggr_dim] -> [1, N, hidden] -> Tanh */
    std::vector<float> w1((size_t)aggr_dim * (size_t)hidden);
    std::vector<float> b1((size_t)hidden, 0.0f);
    std::vector<float> w_emb((size_t)hidden * (size_t)embed_dim);
    std::vector<float> b_emb((size_t)embed_dim, 0.0f);
    std::vector<float> w_anom((size_t)hidden);
    std::vector<float> w_struct((size_t)aggr_dim, 0.0f);
    std::vector<float> b_anom(1, -3.8f);

    gnn_fill_normal(w1,     1.0f / sqrtf((float)aggr_dim), &rng_state);
    gnn_fill_normal(w_emb,  1.0f / sqrtf((float)hidden),   &rng_state);
    gnn_fill_normal(w_anom, 0.08f / sqrtf((float)hidden),  &rng_state);

    /* Calibrated structural skip weights on the 4 standardized topology/deviation
     * signals [z(log_deg), z(feat_dev), z(nbr_mismatch), z(w_deg)] so anomalous
     * hubs and feature outliers score near 1.0 while clean regular graphs stay < 0.5.
     */
    w_struct[(size_t)(2 * feat_dim + 0)] = 0.75f;
    w_struct[(size_t)(2 * feat_dim + 1)] = 0.70f;
    w_struct[(size_t)(2 * feat_dim + 2)] = 0.55f;
    w_struct[(size_t)(2 * feat_dim + 3)] = 0.65f;

    auto *c_w1 = net->addConstant(
        nvinfer1::Dims{3, {1, aggr_dim, hidden}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w1.data(), (int64_t)w1.size()}
    );
    auto *c_b1 = net->addConstant(
        nvinfer1::Dims{3, {1, 1, hidden}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b1.data(), (int64_t)b1.size()}
    );
    auto *c_wemb = net->addConstant(
        nvinfer1::Dims{3, {1, hidden, embed_dim}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w_emb.data(), (int64_t)w_emb.size()}
    );
    auto *c_bemb = net->addConstant(
        nvinfer1::Dims{3, {1, 1, embed_dim}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b_emb.data(), (int64_t)b_emb.size()}
    );
    auto *c_wanom = net->addConstant(
        nvinfer1::Dims{3, {1, hidden, 1}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w_anom.data(), (int64_t)w_anom.size()}
    );
    auto *c_wstruct = net->addConstant(
        nvinfer1::Dims{3, {1, aggr_dim, 1}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w_struct.data(), (int64_t)w_struct.size()}
    );
    auto *c_banom = net->addConstant(
        nvinfer1::Dims{3, {1, 1, 1}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b_anom.data(), (int64_t)b_anom.size()}
    );

    auto *mm1   = net->addMatrixMultiply(*h_in, nvinfer1::MatrixOperation::kNONE, *c_w1->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *add1  = net->addElementWise(*mm1->getOutput(0), *c_b1->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *act1  = net->addActivation(*add1->getOutput(0), nvinfer1::ActivationType::kTANH);

    /* Output 0: embeddings [1, N_dyn, embed_dim] */
    auto *mm_emb  = net->addMatrixMultiply(*act1->getOutput(0), nvinfer1::MatrixOperation::kNONE, *c_wemb->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *out_emb = net->addElementWise(*mm_emb->getOutput(0), *c_bemb->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    out_emb->getOutput(0)->setName("embeddings");
    net->markOutput(*out_emb->getOutput(0));

    /* Output 1: anomaly_logits [1, N_dyn, 1] */
    auto *mm_anom   = net->addMatrixMultiply(*act1->getOutput(0), nvinfer1::MatrixOperation::kNONE, *c_wanom->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *mm_struct = net->addMatrixMultiply(*h_in, nvinfer1::MatrixOperation::kNONE, *c_wstruct->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *sum_anom  = net->addElementWise(*mm_anom->getOutput(0), *mm_struct->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *out_anom  = net->addElementWise(*sum_anom->getOutput(0), *c_banom->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    out_anom->getOutput(0)->setName("anomaly_logits");
    net->markOutput(*out_anom->getOutput(0));

    nvinfer1::IHostMemory *mem = builder->buildSerializedNetwork(*net, *cfg);
    delete cfg;
    delete net;
    delete builder;

    if (!mem || mem->size() == 0) {
        delete mem;
        return -5;
    }

    std::vector<uint8_t> node_blob(mem->size());
    memcpy(node_blob.data(), mem->data(), mem->size());
    delete mem;

    /* Pack AWGN v1 bundle */
    size_t nh_off = gnn_align128(sizeof(AwgnHeaderV1));
    size_t total_sz = nh_off + node_blob.size();

    AwgnHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic            = AWGN_MAGIC;
    hdr.version          = AWGN_VERSION;
    hdr.node_head_offset = nh_off;
    hdr.node_head_size   = node_blob.size();
    hdr.edge_head_offset = 0;
    hdr.edge_head_size   = 0;
    hdr.max_nodes        = (uint32_t)max_nodes;
    hdr.max_edges        = (uint32_t)max_edges;
    hdr.feat_dim         = (uint32_t)feat_dim;
    hdr.embed_dim        = (uint32_t)embed_dim;
    hdr.num_hops         = 2u;
    hdr.domain_flags     = (uint32_t)(domain_flags >= 0 ? domain_flags : 0);
    hdr.flags            = fp16 ? 1u : 0u;
    hdr.anomaly_thresh   = 0.5f;
    hdr.blast_alpha      = 0.5f;
    hdr.blast_beta       = 0.25f;
    hdr.norm_eps         = 1e-5f;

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
    if (nh_off > pos) {
        size_t pad = nh_off - pos;
        if (fwrite(zeros.data(), 1, pad, fp) != pad) {
            fclose(fp);
            unlink(tmp_path.c_str());
            return -8;
        }
        pos = nh_off;
    }
    if (fwrite(node_blob.data(), 1, node_blob.size(), fp) != node_blob.size() || pos + node_blob.size() != total_sz) {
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
