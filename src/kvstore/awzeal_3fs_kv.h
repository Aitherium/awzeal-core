/* awzeal_3fs_kv.h — Clean-room C11 3FS-Compatible Local/Tiered Chunk KV Engine.
 *
 * Adapts deepseek-ai/3FS vnext (MIT) core architectural patterns directly onto
 * awzeal-core's zero-dependency C11 + raw-syscall io_uring + O_DIRECT stack:
 *   1. Prefix-tree-aware BlobKey { key, root, depth, lora_key } (KvCacheLib.h)
 *   2. ReadMode::NORMAL vs ReadMode::WITHOUT_TOUCH (offline evals never pollute LRU)
 *   3. 256-block group bitset slab allocator (4 x uint64_t, __builtin_ctzll) +
 *      refcounted extent pinning (Arc<Chunk> conflict-free reads during eviction)
 *   4. Parquet-style self-describing ChunkFooter ("AW3FSKV1" tail anchor + CRC32C)
 *   5. ReadBinPacker: sorts & merges adjacent reads within `merge_gap_bytes` into
 *      coalesced io_uring / O_DIRECT batch I/Os
 *   6. Pre-registered 4 KiB-aligned IoBuf + zero-cost sub_slice()
 */
#ifndef AWZEAL_3FS_KV_H
#define AWZEAL_3FS_KV_H

#include <stddef.h>
#include <stdint.h>

#include "awzeal_3fs_ec.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AWZEAL_3FS_BLOCK_BYTES         4096u
#define AWZEAL_3FS_GROUP_BLOCKS        256u  /* 256 x 4 KiB = 1 MiB per allocator group */
#define AWZEAL_3FS_MAX_KEY_BYTES       256u
#define AWZEAL_3FS_FOOTER_MAGIC        "AW3FSKV1"
#define AWZEAL_3FS_FOOTER_VERSION      1u
#define AWZEAL_3FS_FOOTER_TRAILER_LEN  26u   /* u32 body_len + u32 crc + u64 flags + u16 ver + 8B magic */
#define AWZEAL_3FS_EXTENT_MAGIC        0x45534633u /* "3FSE" */

/* Open/creation flags */
#define AWZEAL_3FS_FLAG_NONE           0u
#define AWZEAL_3FS_FLAG_DISABLE_URING  (1u << 0)
#define AWZEAL_3FS_FLAG_DISABLE_DIRECT (1u << 1)
#define AWZEAL_3FS_FLAG_IN_MEMORY      (1u << 2) /* KvCacheLibInMemoryClient mode for fast tests */
#define AWZEAL_3FS_FLAG_SYNC_ON_WRITE  (1u << 3) /* persist manifest ChunkFooter after every write batch */

/* Cache access-tracking mode mirroring 3FS KvCacheLib.h ReadMode */
typedef enum {
    AWZEAL_3FS_READ_NORMAL        = 0, /* updates LRU timestamp & hit counter */
    AWZEAL_3FS_READ_WITHOUT_TOUCH = 1  /* reads bytes without updating LRU (eval / replay) */
} Awzeal3FSReadMode;

/* Store configuration */
typedef struct {
    const char *dir_path;         /* storage directory (ignored when FLAG_IN_MEMORY) */
    uint64_t    max_disk_bytes;   /* slab capacity cap in bytes (default 4 GiB) */
    uint32_t    queue_depth;      /* io_uring SQ/CQ depth (default 64, max 1024) */
    uint32_t    merge_gap_bytes;  /* ReadBinPacker max gap to coalesce (default 65536) */
    uint32_t    max_merged_bytes; /* ReadBinPacker max merged I/O span (default 4 MiB) */
    uint32_t    flags;            /* AWZEAL_3FS_FLAG_* */
} Awzeal3FSConfig;

/* Prefix-tree-aware BlobKey (3FS KvCacheLib.h + awzeal LoRA/MoE isolation key) */
typedef struct {
    const uint8_t *key;
    uint32_t       key_len;
    const uint8_t *root;     /* optional root prefix hash (may be NULL -> defaults to key) */
    uint32_t       root_len;
    uint32_t       depth;    /* prefix tree depth (0 = root) */
    uint32_t       _pad;
    uint64_t       lora_key; /* 0 = base model; non-zero = active LoRA/MoE fingerprint */
} Awzeal3FSBlobKey;

/* Pre-registered 4 KiB-aligned I/O buffer (3FS register_io_buf / sub_slice) */
typedef struct {
    uint8_t *base;
    size_t   size;
    size_t   offset; /* sub-slice offset inside parent allocation */
    int      owns_mem;
} Awzeal3FSIoBuf;

/* Batch write request */
typedef struct {
    Awzeal3FSBlobKey key;
    const void      *data;
    uint64_t         data_len;
    uint32_t         flags;
    uint32_t         _pad;
} Awzeal3FSWriteReq;

typedef struct {
    int32_t  status;      /* AWZEAL_3FS_OK or negative error */
    uint32_t crc32c;
    uint64_t etag;        /* assigned monotonic ETag */
    uint64_t bytes_written;
} Awzeal3FSWriteRes;

/* Batch read request */
typedef struct {
    Awzeal3FSBlobKey key;
    void            *dst;
    uint64_t         dst_cap;
} Awzeal3FSReadReq;

typedef struct {
    int32_t  status;      /* AWZEAL_3FS_OK, AWZEAL_3FS_ERR_NOTFOUND, AWZEAL_3FS_ERR_CRC, ... */
    uint32_t crc32c;
    uint64_t data_len;    /* exact logical blob bytes (even if dst_cap was smaller -> ERR_INVAL) */
    uint64_t etag;
    uint64_t create_ts_us;
} Awzeal3FSReadRes;

/* Metadata check result */
typedef struct {
    int32_t  exists;      /* 1 if found, 0 if absent */
    uint32_t crc32c;
    uint64_t data_len;
    uint64_t etag;
    uint64_t create_ts_us;
    uint64_t lru_tick;
} Awzeal3FSCheckRes;

/* Store runtime telemetry */
typedef struct {
    uint64_t hits;
    uint64_t misses;
    uint64_t without_touch_reads;
    uint64_t writes;
    uint64_t overwrites;
    uint64_t removes;
    uint64_t evictions;
    uint64_t crc_errors;
    uint64_t binpack_requests;
    uint64_t binpack_merged_ios;
    uint64_t bytes_read;
    uint64_t bytes_written;
    uint64_t bytes_disk_read;
    uint64_t bytes_disk_written;
    uint64_t active_entries;
    uint64_t used_blocks;
    uint64_t total_blocks;
    uint32_t iouring_active;
    uint32_t odirect_active;
    uint32_t in_memory;
    uint32_t queue_depth;
} Awzeal3FSStats;

typedef struct Awzeal3FSKVStore Awzeal3FSKVStore;

/* Fill `cfg` with sensible defaults (4 GiB cap, QD=64, 64 KiB ReadBinPacker gap). */
void awzeal_3fs_config_default(Awzeal3FSConfig *cfg, const char *dir_path);

/* Pre-registered 4 KiB-aligned I/O buffer lifecycle */
int  awzeal_3fs_iobuf_alloc(Awzeal3FSIoBuf *buf, size_t size);
int  awzeal_3fs_iobuf_slice(const Awzeal3FSIoBuf *parent, size_t offset, size_t len, Awzeal3FSIoBuf *out);
void awzeal_3fs_iobuf_free(Awzeal3FSIoBuf *buf);

/* Open (or create + recover from ChunkFooter / slab scan) a 3FS-compatible KV chunk store. */
Awzeal3FSKVStore *awzeal_3fs_kv_open(const Awzeal3FSConfig *cfg);

/* Seal Parquet-style AW3FSKV1 ChunkFooter to manifest, flush rings, and free resources. */
void awzeal_3fs_kv_close(Awzeal3FSKVStore *s);

/* Explicitly persist Parquet-style AW3FSKV1 ChunkFooter (crash-safe atomic rename). */
int awzeal_3fs_kv_sync_footer(Awzeal3FSKVStore *s);

/* Batch write `n` blobs via 256-bit group bitset allocator + io_uring/O_DIRECT. */
int awzeal_3fs_kv_write_batch(
    Awzeal3FSKVStore        *s,
    const Awzeal3FSWriteReq *reqs,
    uint32_t                 n,
    Awzeal3FSWriteRes       *res_out
);

/* Batch read `n` blobs via ReadBinPacker coalescing + io_uring/O_DIRECT + CRC32C check. */
int awzeal_3fs_kv_read_batch(
    Awzeal3FSKVStore       *s,
    const Awzeal3FSReadReq *reqs,
    uint32_t                n,
    Awzeal3FSReadMode       mode,
    Awzeal3FSReadRes       *res_out
);

/* Batch metadata check (zero disk I/O). */
int awzeal_3fs_kv_check_batch(
    Awzeal3FSKVStore       *s,
    const Awzeal3FSBlobKey *keys,
    uint32_t                n,
    Awzeal3FSCheckRes      *res_out
);

/* Batch remove (reclaims slab blocks as soon as pin_count == 0). */
int awzeal_3fs_kv_remove_batch(
    Awzeal3FSKVStore       *s,
    const Awzeal3FSBlobKey *keys,
    uint32_t                n,
    int32_t                *status_out
);

/* Single-item convenience wrappers (handy for Python ctypes & Rust FFI). */
int awzeal_3fs_kv_put(
    Awzeal3FSKVStore *s,
    const uint8_t *key, uint32_t key_len,
    const uint8_t *root, uint32_t root_len,
    uint32_t depth, uint64_t lora_key,
    const void *data, uint64_t data_len,
    uint64_t *out_etag
);

int awzeal_3fs_kv_get(
    Awzeal3FSKVStore *s,
    const uint8_t *key, uint32_t key_len,
    uint64_t lora_key,
    Awzeal3FSReadMode mode,
    void *dst, uint64_t dst_cap,
    uint64_t *out_len, uint64_t *out_etag
);

int awzeal_3fs_kv_exists(
    Awzeal3FSKVStore *s,
    const uint8_t *key, uint32_t key_len,
    uint64_t lora_key,
    uint64_t *out_len, uint64_t *out_etag
);

int awzeal_3fs_kv_delete(
    Awzeal3FSKVStore *s,
    const uint8_t *key, uint32_t key_len,
    uint64_t lora_key
);

/* Copy live store telemetry into `*out`. */
void awzeal_3fs_kv_stats(Awzeal3FSKVStore *s, Awzeal3FSStats *out);

#ifdef __cplusplus
}
#endif

#endif /* AWZEAL_3FS_KV_H */
