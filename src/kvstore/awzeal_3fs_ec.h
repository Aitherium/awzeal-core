/* awzeal_3fs_ec.h — Clean-room C11 CRC32C, Cauchy GF(2^8) Reed-Solomon RS(k,m)
 * Erasure Coding, ETag-guarded reconstructOnRead, and (root, depth) Chain Mapping.
 *
 * Adapted clean-room for Aitherium/awzeal-core from architectural patterns in
 * deepseek-ai/3FS vnext (MIT):
 *   - KvCacheBlobMeta.h / KvCacheReconstruct.cc (RS(k,m) + ETag CAS repair)
 *   - KvCacheChainMapping.h ((root, depth) deterministic placement & rotation)
 */
#ifndef AWZEAL_3FS_EC_H
#define AWZEAL_3FS_EC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AWZEAL_3FS_EC_MAX_K     16u
#define AWZEAL_3FS_EC_MAX_M     8u
#define AWZEAL_3FS_EC_MAX_TOTAL (AWZEAL_3FS_EC_MAX_K + AWZEAL_3FS_EC_MAX_M)

/* Status codes shared across awzeal_3fs_* modules */
#define AWZEAL_3FS_OK              0
#define AWZEAL_3FS_ERR_INVAL      -1
#define AWZEAL_3FS_ERR_NOMEM      -2
#define AWZEAL_3FS_ERR_IO         -3
#define AWZEAL_3FS_ERR_NOTFOUND   -4
#define AWZEAL_3FS_ERR_CRC        -5
#define AWZEAL_3FS_ERR_FULL       -6
#define AWZEAL_3FS_ERR_ETAG_RACE  -7
#define AWZEAL_3FS_ERR_UNRECOV    -8
#define AWZEAL_3FS_ERR_EXIST      -9
#define AWZEAL_3FS_ERR_UNSUPP     -10

/* Deterministic chain/target selection mirroring 3FS KvCacheChainMapping.h */
typedef struct {
    uint32_t primary_target; /* target index in [0, n_targets) */
    uint32_t ec_group_id;    /* EC stripe group identifier */
    uint8_t  ec_offset;      /* rotation offset within k+m targets: frag i -> (i + ec_offset) % (k + m) */
    uint8_t  _pad[3];
} Awzeal3FSChainSelection;

/* Castagnoli CRC32C (hardware SSE4.2 / ARMv8 CRC32 when available, exact table fallback). */
uint32_t awzeal_3fs_crc32c(uint32_t init_crc, const void *data, size_t len);

/* Deterministic 64-bit SplitMix/FNV hash for keys and roots. */
uint64_t awzeal_3fs_hash64(const void *data, size_t len, uint64_t seed);

/* Compute required per-shard byte length for `data_len` split across `k` data shards
 * (rounded up to `align` bytes, default 64 if align == 0). Returns 0 on invalid args. */
size_t awzeal_3fs_ec_shard_len(size_t data_len, uint32_t k, size_t align);

/* Encode `data[0..data_len)` into `k + m` shards (`shards_out[0..k+m-1]`), each of length
 * `shard_len` (>= ceil(data_len / k)). Shards 0..k-1 hold systematic data (zero-padded);
 * shards k..k+m-1 hold Cauchy RS parity over GF(2^8). Returns AWZEAL_3FS_OK or < 0. */
int awzeal_3fs_ec_encode(
    uint32_t       k,
    uint32_t       m,
    const uint8_t *data,
    size_t         data_len,
    uint8_t      **shards_out,
    size_t         shard_len
);

/* Decode original `data_out[0..orig_len)` from ANY `>= k` surviving shards in
 * `shards_in[0..k+m-1]` where `present[i] != 0` marks available valid shards.
 * Returns AWZEAL_3FS_OK, AWZEAL_3FS_ERR_UNRECOV (if < k present), or < 0. */
int awzeal_3fs_ec_decode(
    uint32_t              k,
    uint32_t              m,
    const uint8_t *const *shards_in,
    const uint8_t        *present,
    size_t                shard_len,
    size_t                orig_len,
    uint8_t              *data_out
);

/* Reconstruct ALL missing shards (`present[i] == 0`) in-place inside `shards_inout[0..k+m-1]`.
 * Caller provides valid buffers for all `k + m` slots; missing slots are overwritten with
 * exact reconstructed data/parity bytes. Returns count of repaired shards (>= 0) or < 0. */
int awzeal_3fs_ec_reconstruct_missing(
    uint32_t       k,
    uint32_t       m,
    uint8_t      **shards_inout,
    const uint8_t *present,
    size_t         shard_len
);

/* ETag-guarded reconstructOnRead gate (3FS KvCacheReconstruct.cc invariant):
 * Before writing repaired shards back to storage, verify that the metadata record still
 * exists (`meta_exists != 0`) and its current ETag matches `expected_etag`.
 * Returns AWZEAL_3FS_OK if safe to repair, AWZEAL_3FS_ERR_ETAG_RACE if a concurrent
 * overwrite/delete occurred (caller MUST abort repair). */
int awzeal_3fs_ec_check_repair_etag(
    int      meta_exists,
    uint64_t current_meta_etag,
    uint64_t expected_etag
);

/* Deterministic (root, depth) target & EC stripe rotation selection (3FS KvCacheChainMapping.h). */
int awzeal_3fs_chain_select(
    const void              *root,
    size_t                   root_len,
    uint32_t                 depth,
    uint32_t                 n_targets,
    uint32_t                 stripe_width,
    Awzeal3FSChainSelection *out
);

/* Map fragment index `frag_idx` in `[0, k+m)` to physical target index in `[0, n_targets)`. */
uint32_t awzeal_3fs_ec_fragment_target(
    const Awzeal3FSChainSelection *sel,
    uint32_t                       frag_idx,
    uint32_t                       stripe_width,
    uint32_t                       n_targets
);

#ifdef __cplusplus
}
#endif

#endif /* AWZEAL_3FS_EC_H */
