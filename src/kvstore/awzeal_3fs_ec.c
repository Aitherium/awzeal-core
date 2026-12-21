/* awzeal_3fs_ec.c — Pure C11 Castagnoli CRC32C, Cauchy GF(2^8) Reed-Solomon RS(k,m),
 * ETag-guarded reconstructOnRead safety check, and (root, depth) chain placement.
 */
#include "awzeal_3fs_ec.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#if defined(__SSE4_2__) && (defined(__x86_64__) || defined(_M_X64))
#  include <nmmintrin.h>
#  define AWZEAL_HAS_SSE42_CRC32 1
#else
#  define AWZEAL_HAS_SSE42_CRC32 0
#endif

#if defined(__ARM_FEATURE_CRC32) && defined(__aarch64__)
#  include <arm_acle.h>
#  define AWZEAL_HAS_ARM_CRC32 1
#else
#  define AWZEAL_HAS_ARM_CRC32 0
#endif

/* ── Castagnoli CRC32C (polynomial 0x82F63B78 reversed) ─────────────────── */

static uint32_t g_crc32c_tab[256];
static uint8_t  g_gf_exp[512];
static uint8_t  g_gf_log[256];
static uint8_t  g_gf_mul[256][256];
static pthread_once_t g_ec_tables_once = PTHREAD_ONCE_INIT;

static void awzeal_3fs_ec_init_tables(void) {
    /* 1. Castagnoli CRC32C lookup table */
    for (uint32_t i = 0; i < 256u; i++) {
        uint32_t c = i;
        for (int b = 0; b < 8; b++) {
            c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
        }
        g_crc32c_tab[i] = c;
    }

    /* 2. GF(2^8) log/antilog with primitive polynomial 0x11D (x^8+x^4+x^3+x^2+1) */
    uint32_t x = 1u;
    g_gf_log[0] = 0u;
    for (int i = 0; i < 255; i++) {
        g_gf_exp[i] = (uint8_t)x;
        g_gf_exp[i + 255] = (uint8_t)x;
        g_gf_log[x] = (uint8_t)i;
        x <<= 1;
        if (x & 0x100u) x ^= 0x11Du;
    }
    g_gf_exp[510] = g_gf_exp[0];
    g_gf_exp[511] = g_gf_exp[1];

    /* 3. Precomputed 64 KiB GF(2^8) multiplication table for branchless region ops */
    memset(g_gf_mul, 0, sizeof(g_gf_mul));
    for (int a = 1; a < 256; a++) {
        int la = g_gf_log[a];
        for (int b = 1; b < 256; b++) {
            g_gf_mul[a][b] = g_gf_exp[la + g_gf_log[b]];
        }
    }
}

static inline void awzeal_3fs_ensure_tables(void) {
    pthread_once(&g_ec_tables_once, awzeal_3fs_ec_init_tables);
}

uint32_t awzeal_3fs_crc32c(uint32_t init_crc, const void *data, size_t len) {
    if (!data || len == 0) return init_crc;
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = ~init_crc;

#if AWZEAL_HAS_SSE42_CRC32
    while (len >= 8u && (((uintptr_t)p & 7u) != 0u)) {
        crc = _mm_crc32_u8(crc, *p++);
        len--;
    }
    uint64_t crc64 = (uint64_t)crc;
    while (len >= 8u) {
        uint64_t v;
        memcpy(&v, p, sizeof(v));
        crc64 = _mm_crc32_u64(crc64, v);
        p += 8;
        len -= 8;
    }
    crc = (uint32_t)crc64;
    while (len > 0u) {
        crc = _mm_crc32_u8(crc, *p++);
        len--;
    }
    return ~crc;
#elif AWZEAL_HAS_ARM_CRC32
    while (len >= 8u) {
        uint64_t v;
        memcpy(&v, p, sizeof(v));
        crc = __crc32cd(crc, v);
        p += 8;
        len -= 8;
    }
    while (len > 0u) {
        crc = __crc32cb(crc, *p++);
        len--;
    }
    return ~crc;
#else
    awzeal_3fs_ensure_tables();
    for (size_t i = 0; i < len; i++) {
        crc = g_crc32c_tab[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    return ~crc;
#endif
}

uint64_t awzeal_3fs_hash64(const void *data, size_t len, uint64_t seed) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 0xCBF29CE484222325ULL ^ seed;
    if (p && len > 0) {
        size_t i = 0;
        for (; i + 8u <= len; i += 8u) {
            uint64_t v;
            memcpy(&v, p + i, 8u);
            h ^= v;
            h *= 0x100000001B3ULL;
            h ^= h >> 31;
        }
        for (; i < len; i++) {
            h ^= (uint64_t)p[i];
            h *= 0x100000001B3ULL;
        }
    }
    /* SplitMix64 finalizer */
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return h;
}

/* ── GF(2^8) arithmetic & Cauchy RS(k,m) ─────────────────────────────────── */

static inline uint8_t gf_inv(uint8_t a) {
    if (a == 0u) return 0u;
    return g_gf_exp[255 - g_gf_log[a]];
}

static inline uint8_t gf_mul(uint8_t a, uint8_t b) {
    return g_gf_mul[a][b];
}

static void gf_mul_add_region(uint8_t *dst, const uint8_t *src, uint8_t coeff, size_t n) {
    if (coeff == 0u || n == 0u) return;
    if (coeff == 1u) {
        size_t i = 0;
        for (; i + 8u <= n; i += 8u) {
            uint64_t a, b;
            memcpy(&a, dst + i, 8u);
            memcpy(&b, src + i, 8u);
            a ^= b;
            memcpy(dst + i, &a, 8u);
        }
        for (; i < n; i++) dst[i] ^= src[i];
        return;
    }
    const uint8_t *row = g_gf_mul[coeff];
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        dst[i + 0] ^= row[src[i + 0]];
        dst[i + 1] ^= row[src[i + 1]];
        dst[i + 2] ^= row[src[i + 2]];
        dst[i + 3] ^= row[src[i + 3]];
        dst[i + 4] ^= row[src[i + 4]];
        dst[i + 5] ^= row[src[i + 5]];
        dst[i + 6] ^= row[src[i + 6]];
        dst[i + 7] ^= row[src[i + 7]];
    }
    for (; i < n; i++) {
        dst[i] ^= row[src[i]];
    }
}

/* Systematic generator matrix G[(k+m) x k]:
 *   rows 0..k-1:   Identity I_k
 *   rows k..k+m-1: Cauchy C[r][c] = inv(r ^ (m + c)), always MDS (every k x k submatrix invertible). */
static void build_cauchy_gen(uint32_t k, uint32_t m, uint8_t G[AWZEAL_3FS_EC_MAX_TOTAL][AWZEAL_3FS_EC_MAX_K]) {
    memset(G, 0, sizeof(uint8_t) * AWZEAL_3FS_EC_MAX_TOTAL * AWZEAL_3FS_EC_MAX_K);
    for (uint32_t i = 0; i < k; i++) {
        G[i][i] = 1u;
    }
    for (uint32_t r = 0; r < m; r++) {
        for (uint32_t c = 0; c < k; c++) {
            uint8_t xr = (uint8_t)r;
            uint8_t yc = (uint8_t)(m + c);
            G[k + r][c] = gf_inv((uint8_t)(xr ^ yc));
        }
    }
}

/* Invert k x k matrix A in GF(2^8) into inv_out via Gauss-Jordan elimination. */
static int gf_invert_matrix(
    uint32_t k,
    uint8_t  A[AWZEAL_3FS_EC_MAX_K][AWZEAL_3FS_EC_MAX_K],
    uint8_t  inv_out[AWZEAL_3FS_EC_MAX_K][AWZEAL_3FS_EC_MAX_K]
) {
    memset(inv_out, 0, sizeof(uint8_t) * AWZEAL_3FS_EC_MAX_K * AWZEAL_3FS_EC_MAX_K);
    for (uint32_t i = 0; i < k; i++) inv_out[i][i] = 1u;

    for (uint32_t col = 0; col < k; col++) {
        uint32_t pivot = col;
        while (pivot < k && A[pivot][col] == 0u) pivot++;
        if (pivot == k) return AWZEAL_3FS_ERR_UNRECOV;
        if (pivot != col) {
            for (uint32_t j = 0; j < k; j++) {
                uint8_t t = A[col][j]; A[col][j] = A[pivot][j]; A[pivot][j] = t;
                t = inv_out[col][j]; inv_out[col][j] = inv_out[pivot][j]; inv_out[pivot][j] = t;
            }
        }
        uint8_t inv_p = gf_inv(A[col][col]);
        if (inv_p != 1u) {
            for (uint32_t j = 0; j < k; j++) {
                A[col][j] = gf_mul(A[col][j], inv_p);
                inv_out[col][j] = gf_mul(inv_out[col][j], inv_p);
            }
        }
        for (uint32_t row = 0; row < k; row++) {
            if (row == col) continue;
            uint8_t factor = A[row][col];
            if (factor == 0u) continue;
            for (uint32_t j = 0; j < k; j++) {
                A[row][j] ^= gf_mul(factor, A[col][j]);
                inv_out[row][j] ^= gf_mul(factor, inv_out[col][j]);
            }
        }
    }
    return AWZEAL_3FS_OK;
}

size_t awzeal_3fs_ec_shard_len(size_t data_len, uint32_t k, size_t align) {
    if (k == 0u || k > AWZEAL_3FS_EC_MAX_K) return 0u;
    if (align == 0u) align = 64u;
    if ((align & (align - 1u)) != 0u) return 0u;
    size_t raw = (data_len + (size_t)k - 1u) / (size_t)k;
    if (raw == 0u) raw = align;
    return (raw + align - 1u) & ~(align - 1u);
}

int awzeal_3fs_ec_encode(
    uint32_t       k,
    uint32_t       m,
    const uint8_t *data,
    size_t         data_len,
    uint8_t      **shards_out,
    size_t         shard_len
) {
    if (k == 0u || k > AWZEAL_3FS_EC_MAX_K || m == 0u || m > AWZEAL_3FS_EC_MAX_M) {
        return AWZEAL_3FS_ERR_INVAL;
    }
    if (!shards_out || shard_len == 0u) return AWZEAL_3FS_ERR_INVAL;
    if (data_len > 0u && !data) return AWZEAL_3FS_ERR_INVAL;
    if ((size_t)k * shard_len < data_len) return AWZEAL_3FS_ERR_INVAL;
    for (uint32_t i = 0; i < k + m; i++) {
        if (!shards_out[i]) return AWZEAL_3FS_ERR_INVAL;
    }

    awzeal_3fs_ensure_tables();
    uint8_t G[AWZEAL_3FS_EC_MAX_TOTAL][AWZEAL_3FS_EC_MAX_K];
    build_cauchy_gen(k, m, G);

    /* Systematic data shards 0..k-1 with zero padding */
    for (uint32_t i = 0; i < k; i++) {
        size_t off = (size_t)i * shard_len;
        if (off >= data_len) {
            memset(shards_out[i], 0, shard_len);
        } else {
            size_t avail = data_len - off;
            size_t cp = avail < shard_len ? avail : shard_len;
            memcpy(shards_out[i], data + off, cp);
            if (cp < shard_len) {
                memset(shards_out[i] + cp, 0, shard_len - cp);
            }
        }
    }

    /* Parity shards k..k+m-1 */
    for (uint32_t r = 0; r < m; r++) {
        uint8_t *pbuf = shards_out[k + r];
        memset(pbuf, 0, shard_len);
        for (uint32_t c = 0; c < k; c++) {
            gf_mul_add_region(pbuf, shards_out[c], G[k + r][c], shard_len);
        }
    }
    return AWZEAL_3FS_OK;
}

int awzeal_3fs_ec_decode(
    uint32_t              k,
    uint32_t              m,
    const uint8_t *const *shards_in,
    const uint8_t        *present,
    size_t                shard_len,
    size_t                orig_len,
    uint8_t              *data_out
) {
    if (k == 0u || k > AWZEAL_3FS_EC_MAX_K || m == 0u || m > AWZEAL_3FS_EC_MAX_M) {
        return AWZEAL_3FS_ERR_INVAL;
    }
    if (!shards_in || !present || shard_len == 0u) return AWZEAL_3FS_ERR_INVAL;
    if (orig_len > 0u && !data_out) return AWZEAL_3FS_ERR_INVAL;
    if (orig_len > (size_t)k * shard_len) return AWZEAL_3FS_ERR_INVAL;

    /* Fast path: all k systematic data shards present -> direct zero-math copy */
    int all_data_ok = 1;
    for (uint32_t i = 0; i < k; i++) {
        if (!present[i] || !shards_in[i]) { all_data_ok = 0; break; }
    }
    if (all_data_ok) {
        for (uint32_t i = 0; i < k; i++) {
            size_t off = (size_t)i * shard_len;
            if (off >= orig_len) break;
            size_t cp = (orig_len - off < shard_len) ? (orig_len - off) : shard_len;
            memcpy(data_out + off, shards_in[i], cp);
        }
        return AWZEAL_3FS_OK;
    }

    awzeal_3fs_ensure_tables();
    uint32_t picked[AWZEAL_3FS_EC_MAX_K];
    uint32_t n_picked = 0u;
    for (uint32_t i = 0; i < k + m && n_picked < k; i++) {
        if (present[i] && shards_in[i]) {
            picked[n_picked++] = i;
        }
    }
    if (n_picked < k) return AWZEAL_3FS_ERR_UNRECOV;

    uint8_t G[AWZEAL_3FS_EC_MAX_TOTAL][AWZEAL_3FS_EC_MAX_K];
    build_cauchy_gen(k, m, G);

    uint8_t sub[AWZEAL_3FS_EC_MAX_K][AWZEAL_3FS_EC_MAX_K];
    uint8_t inv[AWZEAL_3FS_EC_MAX_K][AWZEAL_3FS_EC_MAX_K];
    for (uint32_t r = 0; r < k; r++) {
        memcpy(sub[r], G[picked[r]], k);
    }
    int rc = gf_invert_matrix(k, sub, inv);
    if (rc != AWZEAL_3FS_OK) return rc;

    uint8_t *tmp = (uint8_t *)malloc(shard_len);
    if (!tmp) return AWZEAL_3FS_ERR_NOMEM;

    for (uint32_t d = 0; d < k; d++) {
        size_t off = (size_t)d * shard_len;
        if (off >= orig_len) break;
        size_t cp = (orig_len - off < shard_len) ? (orig_len - off) : shard_len;
        if (present[d] && shards_in[d]) {
            memcpy(data_out + off, shards_in[d], cp);
        } else {
            memset(tmp, 0, cp);
            for (uint32_t j = 0; j < k; j++) {
                gf_mul_add_region(tmp, shards_in[picked[j]], inv[d][j], cp);
            }
            memcpy(data_out + off, tmp, cp);
        }
    }
    free(tmp);
    return AWZEAL_3FS_OK;
}

int awzeal_3fs_ec_reconstruct_missing(
    uint32_t       k,
    uint32_t       m,
    uint8_t      **shards_inout,
    const uint8_t *present,
    size_t         shard_len
) {
    if (k == 0u || k > AWZEAL_3FS_EC_MAX_K || m == 0u || m > AWZEAL_3FS_EC_MAX_M) {
        return AWZEAL_3FS_ERR_INVAL;
    }
    if (!shards_inout || !present || shard_len == 0u) return AWZEAL_3FS_ERR_INVAL;
    for (uint32_t i = 0; i < k + m; i++) {
        if (!shards_inout[i]) return AWZEAL_3FS_ERR_INVAL;
    }

    uint32_t missing_cnt = 0u;
    for (uint32_t i = 0; i < k + m; i++) {
        if (!present[i]) missing_cnt++;
    }
    if (missing_cnt == 0u) return 0;

    awzeal_3fs_ensure_tables();
    uint32_t picked[AWZEAL_3FS_EC_MAX_K];
    uint32_t n_picked = 0u;
    for (uint32_t i = 0; i < k + m && n_picked < k; i++) {
        if (present[i]) picked[n_picked++] = i;
    }
    if (n_picked < k) return AWZEAL_3FS_ERR_UNRECOV;

    uint8_t G[AWZEAL_3FS_EC_MAX_TOTAL][AWZEAL_3FS_EC_MAX_K];
    build_cauchy_gen(k, m, G);

    uint8_t sub[AWZEAL_3FS_EC_MAX_K][AWZEAL_3FS_EC_MAX_K];
    uint8_t inv[AWZEAL_3FS_EC_MAX_K][AWZEAL_3FS_EC_MAX_K];
    for (uint32_t r = 0; r < k; r++) {
        memcpy(sub[r], G[picked[r]], k);
    }
    int rc = gf_invert_matrix(k, sub, inv);
    if (rc != AWZEAL_3FS_OK) return rc;

    /* 1. Reconstruct any missing systematic data shards 0..k-1 */
    for (uint32_t d = 0; d < k; d++) {
        if (present[d]) continue;
        memset(shards_inout[d], 0, shard_len);
        for (uint32_t j = 0; j < k; j++) {
            gf_mul_add_region(shards_inout[d], shards_inout[picked[j]], inv[d][j], shard_len);
        }
    }
    /* 2. Reconstruct any missing parity shards k..k+m-1 from complete data shards */
    for (uint32_t r = 0; r < m; r++) {
        if (present[k + r]) continue;
        memset(shards_inout[k + r], 0, shard_len);
        for (uint32_t c = 0; c < k; c++) {
            gf_mul_add_region(shards_inout[k + r], shards_inout[c], G[k + r][c], shard_len);
        }
    }
    return (int)missing_cnt;
}

int awzeal_3fs_ec_check_repair_etag(
    int      meta_exists,
    uint64_t current_meta_etag,
    uint64_t expected_etag
) {
    if (!meta_exists || expected_etag == 0u || current_meta_etag != expected_etag) {
        return AWZEAL_3FS_ERR_ETAG_RACE;
    }
    return AWZEAL_3FS_OK;
}

int awzeal_3fs_chain_select(
    const void              *root,
    size_t                   root_len,
    uint32_t                 depth,
    uint32_t                 n_targets,
    uint32_t                 stripe_width,
    Awzeal3FSChainSelection *out
) {
    if (!out || n_targets == 0u) return AWZEAL_3FS_ERR_INVAL;
    if (stripe_width == 0u) stripe_width = 1u;
    uint64_t h_root = awzeal_3fs_hash64(root, root_len, 0x3F5C0DE1ULL);
    uint64_t h_mix  = h_root ^ ((uint64_t)depth * 0x9E3779B97F4A7C15ULL);
    h_mix ^= h_mix >> 30;
    h_mix *= 0xBF58476D1CE4E5B9ULL;
    h_mix ^= h_mix >> 27;

    memset(out, 0, sizeof(*out));
    out->primary_target = (uint32_t)(h_mix % (uint64_t)n_targets);
    out->ec_group_id    = (uint32_t)((h_root >> 16) % (uint64_t)((n_targets + stripe_width - 1u) / stripe_width));
    out->ec_offset      = (uint8_t)((h_mix >> 8) % (uint64_t)stripe_width);
    return AWZEAL_3FS_OK;
}

uint32_t awzeal_3fs_ec_fragment_target(
    const Awzeal3FSChainSelection *sel,
    uint32_t                       frag_idx,
    uint32_t                       stripe_width,
    uint32_t                       n_targets
) {
    if (!sel || n_targets == 0u) return 0u;
    if (stripe_width == 0u) stripe_width = 1u;
    uint32_t base = (sel->ec_group_id * stripe_width) % n_targets;
    uint32_t rot  = (frag_idx + (uint32_t)sel->ec_offset) % stripe_width;
    return (base + rot) % n_targets;
}
