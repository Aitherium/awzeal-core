// Copyright Aitherium, LLC.
// awzeal_lb2.cu: native TYPE_LB2_BIN (ggml type 150) sub-1-bit binary low-rank matvec for awzeal.
//
// Clean-room: our own kernel for our own record format (see lb2_export.py). No SamsungLabs/LittleBit
// code or paper listing content used.
//
//   y = h * (U_b @ (l * (V_b^T @ (g * x))))      U_b in {-1,+1}^{n_out x r}, V_b in {-1,+1}^{n_in x r}
//
// Record (one per matrix / per expert), little-endian, header 64 B:
//   u32 magic 'LB2B', n_out, n_in, r, off_h, off_g, off_l, off_vt, off_u, rec_bytes, version, flags
//   h fp16[n_out], g fp16[n_in], l fp16[r], Vt u32[r][n_in/32], U u32[n_out][r/32]
//   bit b of word w of a row = element 32w+b, 1 -> +1, 0 -> -1.
//
// Layouts supported (100% backward-compatible):
//   * v1/v2 fixed-stride (version < 3, rec_bytes > 0): records back-to-back at base + e * rec_bytes, all
//     sharing record 0's rank r and field offsets. Executed by the untouched v1/v2 kernels (bit-exact).
//   * v3 variable-rank (version == 3, rec_bytes == 0 passed to awzeal_lb2_gemv): 64 B lb2_v3_dir at
//     offset 0 followed by uint64_t rec_offsets[E], uint32_t rec_ranks[E] (and optional int32_t
//     dense_slots[E] when LB2_FLAG_HYBRID_SPARSE is set), then 64 B-aligned variable-rank LB2B records.
//     Experts with rec_ranks[e] == 0 (served by PTQ1_0 / dense companion in hybrid MoE) exit cleanly
//     without touching output rows.
//
// Two paths (for both v1/v2 and v3):
//   * 2-pass (k_lb2_[v3_]pass1 + k_lb2_[v3_]pass2): many blocks per matrix; best for batch-1 decode.
//   * fused  (k_lb2_[v3_]fused): one block per (row of x, record); g*x and z stay in shared memory.
//
// Zero libc: only the CUDA runtime, cuda_fp16.h and stdint.h.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

#define LB2_MAGIC              0x4232424Cu
#define LB2_VER_V1             1u
#define LB2_VER_V3             3u
#define LB2_FLAG_VAR_RANK      1u
#define LB2_FLAG_HYBRID_SPARSE 2u
#define LB2_NO_OFFSET          0xffffffffffffffffULL
#define LB2_WARPS              8
#define LB2_THREADS            (LB2_WARPS * 32)

struct lb2_hdr {
    uint32_t magic, n_out, n_in, r, off_h, off_g, off_l, off_vt, off_u, rec_bytes, version, flags;
};

struct lb2_v3_dir {
    uint32_t magic;            /* 0x4232424C ("LB2B") */
    uint32_t n_out;            /* logical rows of W */
    uint32_t n_in;             /* logical cols of W (multiple of 32) */
    uint32_t r_max;            /* max_e rec_ranks[e] across LB2 experts (multiple of 32) */
    uint32_t n_experts;        /* E (logical routed experts in layer) */
    uint32_t off_offsets;      /* byte offset of uint64_t rec_offsets[E] (= 64) */
    uint32_t off_ranks;        /* byte offset of uint32_t rec_ranks[E]   (= 64 + 8*E) */
    uint32_t off_records;      /* byte offset of first 64B-aligned LB2B record */
    uint32_t n_lb2_recs;       /* count of experts with rec_ranks[e] > 0 */
    uint32_t off_dense_slots;  /* byte offset of int32_t dense_slots[E] when HYBRID_SPARSE, else 0 */
    uint32_t version;          /* 3 (LB2_VER_V3) */
    uint32_t flags;            /* LB2_FLAG_VAR_RANK [| LB2_FLAG_HYBRID_SPARSE] */
    uint64_t total_bytes;      /* total byte length of tensor (multiple of 64) */
    uint64_t reserved;         /* 0 (pads directory header to 64 B) */
};

__device__ __forceinline__ float lb2_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// sum_k s_k * v[k] over one packed sign row of nw words; v in shared memory, lane owns element 32w+lane.
// Lanes load 32 consecutive words at once (one coalesced 128 B transaction) and broadcast them by shuffle.
__device__ __forceinline__ float lb2_signed_dot(const uint32_t * __restrict__ row, int nw,
                                                const float * __restrict__ v, int lane) {
    float acc = 0.0f;
    for (int base = 0; base < nw; base += 32) {
        const int cnt = min(32, nw - base);
        const uint32_t mine = (lane < cnt) ? __ldg(row + base + lane) : 0u;
        const float *vb = v + (base << 5) + lane;
#pragma unroll 8
        for (int k = 0; k < cnt; k++) {
            const uint32_t w = __shfl_sync(0xffffffffu, mine, k);
            const float x = vb[k << 5];
            acc += ((w >> lane) & 1u) ? x : -x;
        }
    }
    return lb2_warp_sum(acc);
}

__device__ __forceinline__ const uint8_t *lb2_rec(const uint8_t *base, uint64_t rec_bytes,
                                                  const int32_t *ids, int p) {
    return base + (uint64_t)(ids ? ids[p] : 0) * rec_bytes;
}

/* =========================== v1 / v2 Fixed-Stride Kernels (untouched, bit-exact) =========================== */

// pass 1: z[p, j] = l[j] * sum_i Vt_b[j, i] * g[i] * x[i]
__global__ void k_lb2_pass1(const uint8_t * __restrict__ base, uint64_t rec_bytes,
                            const int32_t * __restrict__ ids, const float * __restrict__ x, int x_stride,
                            int x_div, float * __restrict__ z) {
    extern __shared__ float s_xg[];
    const lb2_hdr hd = *(const lb2_hdr *)base;
    const int p = blockIdx.y;
    const uint8_t *rec = lb2_rec(base, rec_bytes, ids, p);
    const __half *g = (const __half *)(rec + hd.off_g);
    const float *xr = x + (size_t)(p / x_div) * x_stride;
    for (int i = threadIdx.x; i < (int)hd.n_in; i += blockDim.x) s_xg[i] = __half2float(g[i]) * xr[i];
    __syncthreads();
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = blockIdx.x * LB2_WARPS + wid;
    if (j >= (int)hd.r) return;
    const int nw = hd.n_in >> 5;
    const uint32_t *vt = (const uint32_t *)(rec + hd.off_vt) + (size_t)j * nw;
    const float acc = lb2_signed_dot(vt, nw, s_xg, lane);
    if (lane == 0) z[(size_t)p * hd.r + j] = acc * __half2float(((const __half *)(rec + hd.off_l))[j]);
}

// pass 2: y[p, o] = h[o] * sum_j U_b[o, j] * z[p, j]
__global__ void k_lb2_pass2(const uint8_t * __restrict__ base, uint64_t rec_bytes,
                            const int32_t * __restrict__ ids, const float * __restrict__ z,
                            float * __restrict__ y, int y_stride) {
    extern __shared__ float s_z[];
    const lb2_hdr hd = *(const lb2_hdr *)base;
    const int p = blockIdx.y;
    const uint8_t *rec = lb2_rec(base, rec_bytes, ids, p);
    const float *zr = z + (size_t)p * hd.r;
    for (int j = threadIdx.x; j < (int)hd.r; j += blockDim.x) s_z[j] = zr[j];
    __syncthreads();
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int o = blockIdx.x * LB2_WARPS + wid;
    if (o >= (int)hd.n_out) return;
    const int nw = hd.r >> 5;
    const uint32_t *u = (const uint32_t *)(rec + hd.off_u) + (size_t)o * nw;
    const float acc = lb2_signed_dot(u, nw, s_z, lane);
    if (lane == 0) y[(size_t)p * y_stride + o] = acc * __half2float(((const __half *)(rec + hd.off_h))[o]);
}

// fused: one block computes the whole record for one batch row; z never leaves shared memory.
__global__ void k_lb2_fused(const uint8_t * __restrict__ base, uint64_t rec_bytes,
                            const int32_t * __restrict__ ids, const float * __restrict__ x, int x_stride,
                            int x_div, float * __restrict__ y, int y_stride) {
    extern __shared__ float s_buf[];
    const lb2_hdr hd = *(const lb2_hdr *)base;
    const int p = blockIdx.x;
    const uint8_t *rec = lb2_rec(base, rec_bytes, ids, p);
    float *s_xg = s_buf;
    float *s_z = s_buf + hd.n_in;
    const __half *g = (const __half *)(rec + hd.off_g);
    const __half *l = (const __half *)(rec + hd.off_l);
    const __half *h = (const __half *)(rec + hd.off_h);
    const float *xr = x + (size_t)(p / x_div) * x_stride;
    for (int i = threadIdx.x; i < (int)hd.n_in; i += blockDim.x) s_xg[i] = __half2float(g[i]) * xr[i];
    __syncthreads();
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
    const int nw_in = hd.n_in >> 5, nw_r = hd.r >> 5;
    const uint32_t *vt = (const uint32_t *)(rec + hd.off_vt);
    for (int j = wid; j < (int)hd.r; j += nwarps) {
        const float acc = lb2_signed_dot(vt + (size_t)j * nw_in, nw_in, s_xg, lane);
        if (lane == 0) s_z[j] = acc * __half2float(l[j]);
    }
    __syncthreads();
    const uint32_t *u = (const uint32_t *)(rec + hd.off_u);
    float *yr = y + (size_t)p * y_stride;
    for (int o = wid; o < (int)hd.n_out; o += nwarps) {
        const float acc = lb2_signed_dot(u + (size_t)o * nw_r, nw_r, s_z, lane);
        if (lane == 0) yr[o] = acc * __half2float(h[o]);
    }
}

/* =========================== v3 Variable-Rank Indirection Kernels (rec_offsets[E] + rec_ranks[E]) =========================== */

__global__ void k_lb2_v3_pass1(const uint8_t * __restrict__ base,
                               const int32_t * __restrict__ ids, const float * __restrict__ x, int x_stride,
                               int x_div, float * __restrict__ z) {
    extern __shared__ float s_xg[];
    const lb2_v3_dir dir = *(const lb2_v3_dir *)base;
    const int p = blockIdx.y;
    const int eid = ids ? ids[p] : 0;
    if ((uint32_t)eid >= dir.n_experts) return;
    const uint32_t r_e = __ldg(((const uint32_t *)(base + dir.off_ranks)) + eid);
    /* CTA-uniform early exit: skips shared-mem load & work for hybrid PTQ1_0 slots (r_e==0) and rank blocks >= r_e */
    if (r_e == 0u || blockIdx.x * LB2_WARPS >= (int)r_e) return;
    const uint64_t roff = __ldg(((const uint64_t *)(base + dir.off_offsets)) + eid);
    const uint8_t *rec = base + roff;
    const lb2_hdr hd = *(const lb2_hdr *)rec;
    const __half *g = (const __half *)(rec + hd.off_g);
    const float *xr = x + (size_t)(p / x_div) * x_stride;
    for (int i = threadIdx.x; i < (int)hd.n_in; i += blockDim.x) s_xg[i] = __half2float(g[i]) * xr[i];
    __syncthreads();
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = blockIdx.x * LB2_WARPS + wid;
    if (j >= (int)r_e) return;
    const int nw = hd.n_in >> 5;
    const uint32_t *vt = (const uint32_t *)(rec + hd.off_vt) + (size_t)j * nw;
    const float acc = lb2_signed_dot(vt, nw, s_xg, lane);
    if (lane == 0) z[(size_t)p * dir.r_max + j] = acc * __half2float(((const __half *)(rec + hd.off_l))[j]);
}

__global__ void k_lb2_v3_pass2(const uint8_t * __restrict__ base,
                               const int32_t * __restrict__ ids, const float * __restrict__ z,
                               float * __restrict__ y, int y_stride) {
    extern __shared__ float s_z[];
    const lb2_v3_dir dir = *(const lb2_v3_dir *)base;
    const int p = blockIdx.y;
    const int eid = ids ? ids[p] : 0;
    if ((uint32_t)eid >= dir.n_experts) return;
    const uint32_t r_e = __ldg(((const uint32_t *)(base + dir.off_ranks)) + eid);
    if (r_e == 0u) return; /* hybrid sparse: companion PTQ1_0/dense expert owns output row p */
    const uint64_t roff = __ldg(((const uint64_t *)(base + dir.off_offsets)) + eid);
    const uint8_t *rec = base + roff;
    const lb2_hdr hd = *(const lb2_hdr *)rec;
    const float *zr = z + (size_t)p * dir.r_max;
    for (int j = threadIdx.x; j < (int)r_e; j += blockDim.x) s_z[j] = zr[j];
    __syncthreads();
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int o = blockIdx.x * LB2_WARPS + wid;
    if (o >= (int)hd.n_out) return;
    const int nw = r_e >> 5;
    const uint32_t *u = (const uint32_t *)(rec + hd.off_u) + (size_t)o * nw;
    const float acc = lb2_signed_dot(u, nw, s_z, lane);
    if (lane == 0) y[(size_t)p * y_stride + o] = acc * __half2float(((const __half *)(rec + hd.off_h))[o]);
}

__global__ void k_lb2_v3_fused(const uint8_t * __restrict__ base,
                               const int32_t * __restrict__ ids, const float * __restrict__ x, int x_stride,
                               int x_div, float * __restrict__ y, int y_stride) {
    extern __shared__ float s_buf[];
    const lb2_v3_dir dir = *(const lb2_v3_dir *)base;
    const int p = blockIdx.x;
    const int eid = ids ? ids[p] : 0;
    if ((uint32_t)eid >= dir.n_experts) return;
    const uint32_t r_e = __ldg(((const uint32_t *)(base + dir.off_ranks)) + eid);
    if (r_e == 0u) return;
    const uint64_t roff = __ldg(((const uint64_t *)(base + dir.off_offsets)) + eid);
    const uint8_t *rec = base + roff;
    const lb2_hdr hd = *(const lb2_hdr *)rec;
    float *s_xg = s_buf;
    float *s_z = s_buf + hd.n_in;
    const __half *g = (const __half *)(rec + hd.off_g);
    const __half *l = (const __half *)(rec + hd.off_l);
    const __half *h = (const __half *)(rec + hd.off_h);
    const float *xr = x + (size_t)(p / x_div) * x_stride;
    for (int i = threadIdx.x; i < (int)hd.n_in; i += blockDim.x) s_xg[i] = __half2float(g[i]) * xr[i];
    __syncthreads();
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
    const int nw_in = hd.n_in >> 5, nw_r = r_e >> 5;
    const uint32_t *vt = (const uint32_t *)(rec + hd.off_vt);
    for (int j = wid; j < (int)r_e; j += nwarps) {
        const float acc = lb2_signed_dot(vt + (size_t)j * nw_in, nw_in, s_xg, lane);
        if (lane == 0) s_z[j] = acc * __half2float(l[j]);
    }
    __syncthreads();
    const uint32_t *u = (const uint32_t *)(rec + hd.off_u);
    float *yr = y + (size_t)p * y_stride;
    for (int o = wid; o < (int)hd.n_out; o += nwarps) {
        const float acc = lb2_signed_dot(u + (size_t)o * nw_r, nw_r, s_z, lane);
        if (lane == 0) yr[o] = acc * __half2float(h[o]);
    }
}

extern "C" {

// Validate a single v1/v2 record header copied to host memory. Returns 0 if it matches (n_out, n_in, r).
int awzeal_lb2_check_header(const void *h_hdr, int n_out, int n_in, int r) {
    const lb2_hdr *hd = (const lb2_hdr *)h_hdr;
    if (hd->magic != LB2_MAGIC) return 1;
    if ((int)hd->n_out != n_out || (int)hd->n_in != n_in || (int)hd->r != r) return 2;
    if ((hd->n_in & 31u) || (hd->r & 31u)) return 3;
    if (hd->rec_bytes & 63u) return 4;
    return 0;
}

int awzeal_lb2_is_v3(const void *h_hdr) {
    if (!h_hdr) return 0;
    const lb2_hdr *hd = (const lb2_hdr *)h_hdr;
    return (hd->magic == LB2_MAGIC && hd->version == LB2_VER_V3) ? 1 : 0;
}

// Validate a complete v3 variable-rank (and optional hybrid-sparse) LB2B tensor in host memory.
// Checks the 64 B directory header, rec_offsets[E], rec_ranks[E], optional dense_slots[E], and every packed record.
int awzeal_lb2_check_v3(const void *h_data, uint64_t nbytes, int n_out, int n_in,
                        int *out_n_exp, int *out_r_max, int *out_n_dense) {
    if (!h_data || nbytes < sizeof(lb2_v3_dir)) return 1;
    const lb2_v3_dir *dir = (const lb2_v3_dir *)h_data;
    if (dir->magic != LB2_MAGIC || dir->version != LB2_VER_V3) return 1;
    if ((int)dir->n_out != n_out || (int)dir->n_in != n_in) return 2;
    if ((dir->n_in & 31u) || (dir->r_max & 31u)) return 3;
    if (dir->total_bytes != nbytes || (nbytes & 63ULL)) return 4;
    const uint32_t E = dir->n_experts;
    if (E == 0u || E > 4096u) return 5;
    if (dir->off_offsets != 64u || dir->off_ranks != 64u + 8u * E) return 6;
    const int is_hybrid = (dir->flags & LB2_FLAG_HYBRID_SPARSE) != 0u;
    const uint32_t end_tables = is_hybrid ? (dir->off_ranks + 8u * E) : (dir->off_ranks + 4u * E);
    if (is_hybrid && dir->off_dense_slots != dir->off_ranks + 4u * E) return 6;
    if (!is_hybrid && dir->off_dense_slots != 0u) return 6;
    if ((dir->off_records & 63u) || dir->off_records < end_tables || dir->off_records > nbytes) return 6;

    const uint8_t  *base    = (const uint8_t *)h_data;
    const uint64_t *offsets = (const uint64_t *)(base + dir->off_offsets);
    const uint32_t *ranks   = (const uint32_t *)(base + dir->off_ranks);
    const int32_t  *dslots  = is_hybrid ? (const int32_t *)(base + dir->off_dense_slots) : (const int32_t *)0;

    uint32_t n_lb2 = 0u, n_dense = 0u, obs_rmax = 0u;
    int32_t max_dslot = -1;
    for (uint32_t e = 0; e < E; e++) {
        const uint32_t re = ranks[e];
        const uint64_t ro = offsets[e];
        if (re > 0u) {
            if ((re & 31u) || re > dir->r_max) return 7;
            if (is_hybrid && dslots[e] != -1) return 8;
            if (ro < dir->off_records || (ro & 63ULL) || ro + sizeof(lb2_hdr) > nbytes) return 9;
            const lb2_hdr *rh = (const lb2_hdr *)(base + ro);
            if (awzeal_lb2_check_header(rh, n_out, n_in, (int)re) != 0) return 10;
            if (rh->rec_bytes < sizeof(lb2_hdr) || ro + rh->rec_bytes > nbytes) return 11;
            n_lb2++;
            if (re > obs_rmax) obs_rmax = re;
        } else {
            if (!is_hybrid || ro != LB2_NO_OFFSET || dslots[e] < 0) return 12;
            if (dslots[e] > max_dslot) max_dslot = dslots[e];
            n_dense++;
        }
    }
    if (n_lb2 != dir->n_lb2_recs || obs_rmax != dir->r_max) return 13;
    if (is_hybrid && n_dense > 0u && (uint32_t)(max_dslot + 1) > E) return 14;
    if (out_n_exp)   *out_n_exp   = (int)E;
    if (out_r_max)   *out_r_max   = (int)dir->r_max;
    if (out_n_dense) *out_n_dense = (is_hybrid && n_dense > 0u) ? (int)(max_dslot + 1) : 0;
    return 0;
}

// y[p] = W_{rec_ids[p]} x[p / x_div] for p in [0, nb).
//   d_tensor: device pointer to the TYPE_LB2_BIN tensor data
//   rec_bytes: > 0 for v1/v2 fixed-stride records (r = uniform rank); 0 for v3 variable-rank (r = dir.r_max)
//   d_z: scratch [nb, r] floats (2-pass only; may be NULL when fused = 1)
//   fused: 0 = 2-pass multi-block, 1 = fused single block per row
// Returns a cudaError_t value (0 = launched).
int awzeal_lb2_gemv(const void *d_tensor, uint64_t rec_bytes, int n_out, int n_in, int r,
                    const int32_t *d_rec_ids, const float *d_x, int x_stride, int x_div,
                    float *d_z, float *d_y, int y_stride, int nb, int fused, void *stream) {
    if (nb <= 0) return 0;
    if (rec_bytes == 0ULL && r == 0) return 0; /* v3 hybrid tensor with 0 LB2 records */
    if ((n_in & 31) || (r & 31) || r <= 0 || x_div <= 0) return (int)cudaErrorInvalidValue;
    cudaStream_t s = (cudaStream_t)stream;
    const uint8_t *base = (const uint8_t *)d_tensor;
    if (rec_bytes > 0ULL) {
        if (fused) {
            const size_t smem = (size_t)(n_in + r) * sizeof(float);
            if (smem > 48 * 1024) {
                cudaError_t e = cudaFuncSetAttribute(k_lb2_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                if (e != cudaSuccess) return (int)e;
            }
            k_lb2_fused<<<nb, 512, smem, s>>>(base, rec_bytes, d_rec_ids, d_x, x_stride, x_div, d_y, y_stride);
        } else {
            if (!d_z) return (int)cudaErrorInvalidValue;
            const size_t smem1 = (size_t)n_in * sizeof(float);
            if (smem1 > 48 * 1024) {
                cudaError_t e = cudaFuncSetAttribute(k_lb2_pass1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem1);
                if (e != cudaSuccess) return (int)e;
            }
            dim3 g1((r + LB2_WARPS - 1) / LB2_WARPS, nb);
            k_lb2_pass1<<<g1, LB2_THREADS, smem1, s>>>(base, rec_bytes, d_rec_ids, d_x, x_stride, x_div, d_z);
            dim3 g2((n_out + LB2_WARPS - 1) / LB2_WARPS, nb);
            k_lb2_pass2<<<g2, LB2_THREADS, (size_t)r * sizeof(float), s>>>(base, rec_bytes, d_rec_ids, d_z, d_y, y_stride);
        }
    } else {
        if (fused) {
            const size_t smem = (size_t)(n_in + r) * sizeof(float);
            if (smem > 48 * 1024) {
                cudaError_t e = cudaFuncSetAttribute(k_lb2_v3_fused, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
                if (e != cudaSuccess) return (int)e;
            }
            k_lb2_v3_fused<<<nb, 512, smem, s>>>(base, d_rec_ids, d_x, x_stride, x_div, d_y, y_stride);
        } else {
            if (!d_z) return (int)cudaErrorInvalidValue;
            const size_t smem1 = (size_t)n_in * sizeof(float);
            if (smem1 > 48 * 1024) {
                cudaError_t e = cudaFuncSetAttribute(k_lb2_v3_pass1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem1);
                if (e != cudaSuccess) return (int)e;
            }
            const size_t smem2 = (size_t)r * sizeof(float);
            if (smem2 > 48 * 1024) {
                cudaError_t e = cudaFuncSetAttribute(k_lb2_v3_pass2, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem2);
                if (e != cudaSuccess) return (int)e;
            }
            dim3 g1((r + LB2_WARPS - 1) / LB2_WARPS, nb);
            k_lb2_v3_pass1<<<g1, LB2_THREADS, smem1, s>>>(base, d_rec_ids, d_x, x_stride, x_div, d_z);
            dim3 g2((n_out + LB2_WARPS - 1) / LB2_WARPS, nb);
            k_lb2_v3_pass2<<<g2, LB2_THREADS, smem2, s>>>(base, d_rec_ids, d_z, d_y, y_stride);
        }
    }
    return (int)cudaGetLastError();
}

int awzeal_lb2_sync(void) { return (int)cudaDeviceSynchronize(); }

}  // extern "C"
