/* awzeal_3fs_kv.c — Clean-room C11 3FS-Compatible Chunk KV Engine.
 *
 * Implements:
 *   - Raw zero-liburing Linux io_uring batch READ + WRITE with O_DIRECT 4 KiB
 *     bounce alignment and transparent pread/pwrite (+ macOS F_NOCACHE) fallback.
 *   - 3FS ChunkEngine 256-block group bitset allocator (4 x uint64_t, __builtin_ctzll)
 *     for O(1) contiguous extent allocation and reclamation.
 *   - Refcounted extent pinning so concurrent eviction never overwrites active readers.
 *   - 3FS BlobKV ReadBinPacker: sorts & merges adjacent disk reads within `merge_gap_bytes`.
 *   - 3FS BlobKV Parquet-style AW3FSKV1 ChunkFooter with backwards tail-anchor verification
 *     + slab extent-header scan crash recovery.
 *   - 3FS KvCacheLib ReadMode::WITHOUT_TOUCH so offline evals never pollute hot LRU.
 */
#ifndef _GNU_SOURCE
#  define _GNU_SOURCE
#endif
#ifndef _FILE_OFFSET_BITS
#  define _FILE_OFFSET_BITS 64
#endif

#include "awzeal_3fs_kv.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#if defined(__linux__)
#  if defined(__has_include)
#    if __has_include(<linux/io_uring.h>)
#      include <linux/io_uring.h>
#      include <sys/mman.h>
#      include <sys/syscall.h>
#      if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
#        define AWZEAL_3FS_HAS_IO_URING 1
#      endif
#    endif
#  endif
#endif
#ifndef AWZEAL_3FS_HAS_IO_URING
#  define AWZEAL_3FS_HAS_IO_URING 0
#endif

/* ── Helpers ──────────────────────────────────────────────────────────────── */

static uint64_t now_us(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (uint64_t)tv.tv_sec * 1000000ULL + (uint64_t)tv.tv_usec;
}

static inline size_t align_up_sz(size_t v, size_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
}

static inline uint32_t align_up_u32(uint32_t v, uint32_t a) {
    return (v + (a - 1u)) & ~(a - 1u);
}

static void *alloc_aligned_4k(size_t n) {
    size_t sz = align_up_sz(n == 0u ? AWZEAL_3FS_BLOCK_BYTES : n, AWZEAL_3FS_BLOCK_BYTES);
    void *p = NULL;
    if (posix_memalign(&p, AWZEAL_3FS_BLOCK_BYTES, sz) != 0) return NULL;
    return p;
}

static void put_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}
static void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}
static void put_u64_le(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
}
static uint16_t get_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
static uint32_t get_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t get_u64_le(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= ((uint64_t)p[i]) << (i * 8);
    return v;
}

/* ── On-disk 64-byte extent header (at start of every 4 KiB-aligned extent) ─ */

typedef struct {
    uint32_t magic;          /* AWZEAL_3FS_EXTENT_MAGIC ("3FSE") */
    uint32_t flags;
    uint32_t key_len;
    uint32_t root_len;
    uint32_t depth;
    uint32_t header_crc32c;  /* CRC32C of bytes [0..64) with header_crc32c field zeroed */
    uint64_t payload_len;
    uint64_t etag;
    uint64_t lora_key;
    uint64_t create_ts_us;
    uint32_t payload_crc32c;
    uint32_t ext_blocks;
} Awzeal3FSExtentHdr;

_Static_assert(sizeof(Awzeal3FSExtentHdr) == 64u, "Awzeal3FSExtentHdr must be 64 bytes");

static uint32_t compute_extent_hdr_crc(const Awzeal3FSExtentHdr *h) {
    Awzeal3FSExtentHdr tmp = *h;
    tmp.header_crc32c = 0u;
    return awzeal_3fs_crc32c(0u, &tmp, sizeof(tmp));
}

/* ── Raw-syscall io_uring RW ring (zero liburing dependency) ──────────────── */

typedef struct {
    int      active;
    uint32_t qd;
#if AWZEAL_3FS_HAS_IO_URING
    int                  ring_fd;
    void                *sq_ptr;
    void                *cq_ptr;
    struct io_uring_sqe *sqes;
    size_t               sq_size;
    size_t               cq_size;
    size_t               sqes_size;
    uint32_t            *sq_tail;
    uint32_t            *sq_mask;
    uint32_t            *sq_array;
    uint32_t            *cq_head;
    uint32_t            *cq_tail;
    uint32_t            *cq_mask;
    struct io_uring_cqe *cqes;
    uint32_t             sq_entries;
    uint32_t             sq_shadow_tail;
#endif
} Awzeal3FSRing;

static int ring_init(Awzeal3FSRing *r, uint32_t qd) {
    memset(r, 0, sizeof(*r));
    r->qd = qd;
#if AWZEAL_3FS_HAS_IO_URING
    r->ring_fd = -1;
    uint32_t entries = 8u;
    while (entries < qd && entries < 1024u) entries <<= 1;
    struct io_uring_params p;
    memset(&p, 0, sizeof(p));
    long fd = syscall(__NR_io_uring_setup, entries, &p);
    if (fd < 0) return -1;
    r->ring_fd = (int)fd;
    r->sq_entries = p.sq_entries;

    size_t sq_sz = (size_t)p.sq_off.array + (size_t)p.sq_entries * sizeof(uint32_t);
    size_t cq_sz = (size_t)p.cq_off.cqes + (size_t)p.cq_entries * sizeof(struct io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        if (cq_sz > sq_sz) sq_sz = cq_sz;
        cq_sz = sq_sz;
    }
    void *sq_ptr = mmap(NULL, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                        r->ring_fd, IORING_OFF_SQ_RING);
    if (sq_ptr == MAP_FAILED) { close(r->ring_fd); r->ring_fd = -1; return -1; }
    void *cq_ptr = sq_ptr;
    if (!(p.features & IORING_FEAT_SINGLE_MMAP)) {
        cq_ptr = mmap(NULL, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
                      r->ring_fd, IORING_OFF_CQ_RING);
        if (cq_ptr == MAP_FAILED) {
            munmap(sq_ptr, sq_sz);
            close(r->ring_fd);
            r->ring_fd = -1;
            return -1;
        }
    }
    size_t sqes_sz = (size_t)p.sq_entries * sizeof(struct io_uring_sqe);
    struct io_uring_sqe *sqes = (struct io_uring_sqe *)mmap(
        NULL, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE,
        r->ring_fd, IORING_OFF_SQES);
    if (sqes == MAP_FAILED) {
        if (cq_ptr != sq_ptr) munmap(cq_ptr, cq_sz);
        munmap(sq_ptr, sq_sz);
        close(r->ring_fd);
        r->ring_fd = -1;
        return -1;
    }
    r->sq_ptr   = sq_ptr;
    r->cq_ptr   = cq_ptr;
    r->sqes     = sqes;
    r->sq_size  = sq_sz;
    r->cq_size  = cq_sz;
    r->sqes_size = sqes_sz;
    r->sq_tail  = (uint32_t *)((uint8_t *)sq_ptr + p.sq_off.tail);
    r->sq_mask  = (uint32_t *)((uint8_t *)sq_ptr + p.sq_off.ring_mask);
    r->sq_array = (uint32_t *)((uint8_t *)sq_ptr + p.sq_off.array);
    r->cq_head  = (uint32_t *)((uint8_t *)cq_ptr + p.cq_off.head);
    r->cq_tail  = (uint32_t *)((uint8_t *)cq_ptr + p.cq_off.tail);
    r->cq_mask  = (uint32_t *)((uint8_t *)cq_ptr + p.cq_off.ring_mask);
    r->cqes     = (struct io_uring_cqe *)((uint8_t *)cq_ptr + p.cq_off.cqes);
    r->sq_shadow_tail = *r->sq_tail;
    r->active = 1;
    return 0;
#else
    return -1;
#endif
}

static void ring_destroy(Awzeal3FSRing *r) {
#if AWZEAL_3FS_HAS_IO_URING
    if (r->active) {
        if (r->sqes) munmap(r->sqes, r->sqes_size);
        if (r->cq_ptr && r->cq_ptr != r->sq_ptr) munmap(r->cq_ptr, r->cq_size);
        if (r->sq_ptr) munmap(r->sq_ptr, r->sq_size);
        if (r->ring_fd >= 0) close(r->ring_fd);
    }
#endif
    memset(r, 0, sizeof(*r));
}

typedef struct {
    int      is_write;
    uint64_t off;
    uint32_t len;
    void    *buf;
    int32_t  res;
} Awzeal3FSIoOp;

static int pwrite_all(int fd, const void *buf, size_t len, uint64_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = pwrite(fd, p + done, len - done, (off_t)(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (n == 0) return -EIO;
        done += (size_t)n;
    }
    return (int)done;
}

static int pread_all(int fd, void *buf, size_t len, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t n = pread(fd, p + done, len - done, (off_t)(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (n == 0) break;
        done += (size_t)n;
    }
    return (int)done;
}

/* Execute a batch of aligned I/O ops via raw io_uring (or pread/pwrite fallback).
 * Caller holds ring lock if shared across threads. */
static int ring_exec_batch(Awzeal3FSRing *r, int fd, Awzeal3FSIoOp *ops, uint32_t n) {
    if (n == 0u) return AWZEAL_3FS_OK;
#if AWZEAL_3FS_HAS_IO_URING
    if (r->active) {
        uint32_t submitted_total = 0u;
        uint32_t mask = *r->sq_mask;
        uint32_t cq_mask = *r->cq_mask;
        while (submitted_total < n) {
            uint32_t chunk = n - submitted_total;
            if (chunk > r->sq_entries) chunk = r->sq_entries;
            for (uint32_t i = 0; i < chunk; i++) {
                uint32_t idx = submitted_total + i;
                uint32_t sqi = r->sq_shadow_tail & mask;
                struct io_uring_sqe *sqe = &r->sqes[sqi];
                memset(sqe, 0, sizeof(*sqe));
                sqe->opcode    = ops[idx].is_write ? IORING_OP_WRITE : IORING_OP_READ;
                sqe->fd        = fd;
                sqe->off       = ops[idx].off;
                sqe->addr      = (uint64_t)(uintptr_t)ops[idx].buf;
                sqe->len       = ops[idx].len;
                sqe->user_data = (uint64_t)idx;
                r->sq_array[sqi] = sqi;
                r->sq_shadow_tail++;
            }
            __atomic_store_n(r->sq_tail, r->sq_shadow_tail, __ATOMIC_RELEASE);
            uint32_t need = chunk;
            uint32_t to_sub = chunk;
            while (need > 0u) {
                long rc = syscall(__NR_io_uring_enter, r->ring_fd, to_sub, need,
                                  IORING_ENTER_GETEVENTS, NULL, 0);
                if (rc < 0) {
                    if (errno == EINTR) { to_sub = 0u; continue; }
                    /* Fall back cleanly to pread/pwrite for remaining ops */
                    for (uint32_t k = submitted_total; k < n; k++) {
                        ops[k].res = ops[k].is_write
                            ? pwrite_all(fd, ops[k].buf, ops[k].len, ops[k].off)
                            : pread_all(fd, ops[k].buf, ops[k].len, ops[k].off);
                    }
                    return AWZEAL_3FS_OK;
                }
                to_sub = 0u;
                uint32_t head = __atomic_load_n(r->cq_head, __ATOMIC_RELAXED);
                uint32_t tail = __atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE);
                while (head != tail) {
                    struct io_uring_cqe *cqe = &r->cqes[head & cq_mask];
                    uint32_t idx = (uint32_t)cqe->user_data;
                    if (idx < n) ops[idx].res = cqe->res;
                    head++;
                    if (need > 0u) need--;
                }
                __atomic_store_n(r->cq_head, head, __ATOMIC_RELEASE);
            }
            submitted_total += chunk;
        }
        return AWZEAL_3FS_OK;
    }
#endif
    for (uint32_t i = 0; i < n; i++) {
        ops[i].res = ops[i].is_write
            ? pwrite_all(fd, ops[i].buf, ops[i].len, ops[i].off)
            : pread_all(fd, ops[i].buf, ops[i].len, ops[i].off);
    }
    return AWZEAL_3FS_OK;
}

/* ── 3FS ChunkEngine 256-Block Group Bitset Allocator ─────────────────────── */

typedef struct {
    uint64_t bits[4]; /* 256 bits: 1 = allocated, 0 = free */
    uint16_t free_cnt;
    uint16_t _pad;
} AllocGroup;

typedef struct {
    AllocGroup *groups;
    uint32_t    n_groups;
    uint32_t    total_blocks;
    uint32_t    used_blocks;
    uint32_t    scan_cursor; /* next-fit group hint */
} SlabAllocator;

static int alloc_init(SlabAllocator *a, uint32_t total_blocks) {
    memset(a, 0, sizeof(*a));
    if (total_blocks < AWZEAL_3FS_GROUP_BLOCKS) total_blocks = AWZEAL_3FS_GROUP_BLOCKS;
    uint32_t ng = (total_blocks + AWZEAL_3FS_GROUP_BLOCKS - 1u) / AWZEAL_3FS_GROUP_BLOCKS;
    a->groups = (AllocGroup *)calloc(ng, sizeof(AllocGroup));
    if (!a->groups) return AWZEAL_3FS_ERR_NOMEM;
    a->n_groups = ng;
    a->total_blocks = ng * AWZEAL_3FS_GROUP_BLOCKS;
    for (uint32_t g = 0; g < ng; g++) {
        a->groups[g].free_cnt = AWZEAL_3FS_GROUP_BLOCKS;
    }
    return AWZEAL_3FS_OK;
}

static void alloc_destroy(SlabAllocator *a) {
    free(a->groups);
    memset(a, 0, sizeof(*a));
}

static inline int alloc_bit_is_set(const SlabAllocator *a, uint32_t blk) {
    uint32_t g = blk >> 8;
    uint32_t b = blk & 255u;
    return (int)((a->groups[g].bits[b >> 6] >> (b & 63u)) & 1ULL);
}

static void alloc_mark_range(SlabAllocator *a, uint32_t start, uint32_t count, int set_used) {
    for (uint32_t i = 0; i < count; i++) {
        uint32_t blk = start + i;
        if (blk >= a->total_blocks) break;
        uint32_t g = blk >> 8;
        uint32_t w = (blk & 255u) >> 6;
        uint64_t m = 1ULL << (blk & 63u);
        if (set_used) {
            if (!(a->groups[g].bits[w] & m)) {
                a->groups[g].bits[w] |= m;
                a->groups[g].free_cnt--;
                a->used_blocks++;
            }
        } else {
            if (a->groups[g].bits[w] & m) {
                a->groups[g].bits[w] &= ~m;
                a->groups[g].free_cnt++;
                a->used_blocks--;
            }
        }
    }
}

/* Allocate `need_blocks` contiguous 4 KiB blocks using 256-bit group bitsets + __builtin_ctzll. */
static int alloc_contiguous(SlabAllocator *a, uint32_t need_blocks, uint32_t *out_start) {
    if (need_blocks == 0u || need_blocks > a->total_blocks) return AWZEAL_3FS_ERR_FULL;
    if (a->total_blocks - a->used_blocks < need_blocks) return AWZEAL_3FS_ERR_FULL;

    /* Fast path for single-block allocation using __builtin_ctzll directly on 64-bit words */
    if (need_blocks == 1u) {
        for (uint32_t step = 0; step < a->n_groups; step++) {
            uint32_t g = (a->scan_cursor + step) % a->n_groups;
            if (a->groups[g].free_cnt == 0u) continue;
            for (uint32_t w = 0; w < 4u; w++) {
                uint64_t inv = ~a->groups[g].bits[w];
                if (inv != 0ULL) {
                    uint32_t bit = (uint32_t)__builtin_ctzll(inv);
                    uint32_t blk = (g << 8) | (w << 6) | bit;
                    alloc_mark_range(a, blk, 1u, 1);
                    a->scan_cursor = g;
                    *out_start = blk;
                    return AWZEAL_3FS_OK;
                }
            }
        }
        return AWZEAL_3FS_ERR_FULL;
    }

    /* Multi-block contiguous run scan across groups (skipping completely full groups fast) */
    uint32_t start_g = a->scan_cursor % a->n_groups;
    for (int pass = 0; pass < 2; pass++) {
        uint32_t g_begin = (pass == 0) ? start_g : 0u;
        uint32_t g_end   = (pass == 0) ? a->n_groups : start_g;
        uint32_t run_start = 0u;
        uint32_t run_len   = 0u;
        for (uint32_t g = g_begin; g < g_end; g++) {
            if (a->groups[g].free_cnt == 0u) {
                run_len = 0u;
                continue;
            }
            if (a->groups[g].free_cnt == AWZEAL_3FS_GROUP_BLOCKS) {
                if (run_len == 0u) run_start = g << 8;
                run_len += AWZEAL_3FS_GROUP_BLOCKS;
                if (run_len >= need_blocks) {
                    alloc_mark_range(a, run_start, need_blocks, 1);
                    a->scan_cursor = (run_start + need_blocks) >> 8;
                    if (a->scan_cursor >= a->n_groups) a->scan_cursor = 0u;
                    *out_start = run_start;
                    return AWZEAL_3FS_OK;
                }
                continue;
            }
            for (uint32_t b = 0; b < AWZEAL_3FS_GROUP_BLOCKS; b++) {
                uint32_t blk = (g << 8) | b;
                if (!alloc_bit_is_set(a, blk)) {
                    if (run_len == 0u) run_start = blk;
                    run_len++;
                    if (run_len >= need_blocks) {
                        alloc_mark_range(a, run_start, need_blocks, 1);
                        a->scan_cursor = (run_start + need_blocks) >> 8;
                        if (a->scan_cursor >= a->n_groups) a->scan_cursor = 0u;
                        *out_start = run_start;
                        return AWZEAL_3FS_OK;
                    }
                } else {
                    run_len = 0u;
                }
            }
        }
    }
    return AWZEAL_3FS_ERR_FULL;
}

/* ── Index Entry & Hash Table ─────────────────────────────────────────────── */

typedef struct KVEntry {
    uint8_t         key[AWZEAL_3FS_MAX_KEY_BYTES];
    uint8_t         root[AWZEAL_3FS_MAX_KEY_BYTES];
    uint32_t        key_len;
    uint32_t        root_len;
    uint32_t        depth;
    uint32_t        flags;
    uint64_t        lora_key;
    uint64_t        key_hash;
    uint64_t        etag;
    uint64_t        create_ts_us;
    uint64_t        lru_tick;
    uint64_t        payload_len;
    uint32_t        payload_crc32c;
    uint32_t        block_start;
    uint32_t        ext_blocks;
    uint32_t        payload_off;  /* offset of payload inside extent (aligned to 64) */
    uint8_t        *mem_payload;  /* non-NULL only in FLAG_IN_MEMORY mode */
    _Atomic int32_t pin_count;    /* Arc-style read pin preventing reuse while I/O in flight */
    int             deleted;      /* 1 if unlinked from hash table awaiting last pin release */
    struct KVEntry *ht_next;
    struct KVEntry *lru_prev;
    struct KVEntry *lru_next;
} KVEntry;

struct Awzeal3FSKVStore {
    Awzeal3FSConfig  cfg;
    char             dir_path[512];
    char             slab_path[600];
    char             manifest_path[600];
    int              slab_fd;
    int              odirect_active;
    Awzeal3FSRing    ring;
    pthread_mutex_t  ring_mu;
    pthread_rwlock_t idx_rw;

    SlabAllocator    alloc;
    KVEntry        **buckets;
    uint32_t         n_buckets;
    KVEntry         *lru_head; /* MRU */
    KVEntry         *lru_tail; /* LRU victim */
    uint64_t         next_etag;
    uint64_t         lru_clock;
    uint64_t         mem_used_bytes;

    Awzeal3FSStats   stats;
};

static uint64_t hash_blob_key(const uint8_t *key, uint32_t key_len, uint64_t lora_key) {
    return awzeal_3fs_hash64(key, key_len, lora_key ^ 0xA17B3F51ULL);
}

static void lru_unlink(Awzeal3FSKVStore *s, KVEntry *e) {
    if (e->lru_prev) e->lru_prev->lru_next = e->lru_next;
    else if (s->lru_head == e) s->lru_head = e->lru_next;
    if (e->lru_next) e->lru_next->lru_prev = e->lru_prev;
    else if (s->lru_tail == e) s->lru_tail = e->lru_prev;
    e->lru_prev = e->lru_next = NULL;
}

static void lru_push_front(Awzeal3FSKVStore *s, KVEntry *e) {
    e->lru_prev = NULL;
    e->lru_next = s->lru_head;
    if (s->lru_head) s->lru_head->lru_prev = e;
    else s->lru_tail = e;
    s->lru_head = e;
}

static KVEntry *ht_find_locked(Awzeal3FSKVStore *s, const uint8_t *key, uint32_t key_len, uint64_t lora_key) {
    uint64_t h = hash_blob_key(key, key_len, lora_key);
    KVEntry *cur = s->buckets[h & (s->n_buckets - 1u)];
    while (cur) {
        if (cur->key_hash == h && cur->lora_key == lora_key &&
            cur->key_len == key_len && memcmp(cur->key, key, key_len) == 0) {
            return cur;
        }
        cur = cur->ht_next;
    }
    return NULL;
}

static void entry_release_locked(Awzeal3FSKVStore *s, KVEntry *e) {
    if (atomic_load(&e->pin_count) > 0) {
        e->deleted = 1;
        return;
    }
    if (!s->stats.in_memory && e->ext_blocks > 0u) {
        alloc_mark_range(&s->alloc, e->block_start, e->ext_blocks, 0);
    }
    if (e->mem_payload) {
        s->mem_used_bytes -= e->payload_len;
        free(e->mem_payload);
    }
    free(e);
}

static int ht_remove_locked(Awzeal3FSKVStore *s, const uint8_t *key, uint32_t key_len, uint64_t lora_key) {
    uint64_t h = hash_blob_key(key, key_len, lora_key);
    uint32_t bi = (uint32_t)(h & (s->n_buckets - 1u));
    KVEntry **pp = &s->buckets[bi];
    while (*pp) {
        KVEntry *cur = *pp;
        if (cur->key_hash == h && cur->lora_key == lora_key &&
            cur->key_len == key_len && memcmp(cur->key, key, key_len) == 0) {
            *pp = cur->ht_next;
            lru_unlink(s, cur);
            s->stats.active_entries--;
            entry_release_locked(s, cur);
            return 1;
        }
        pp = &cur->ht_next;
    }
    return 0;
}

static void ht_insert_locked(Awzeal3FSKVStore *s, KVEntry *e) {
    uint32_t bi = (uint32_t)(e->key_hash & (s->n_buckets - 1u));
    e->ht_next = s->buckets[bi];
    s->buckets[bi] = e;
    lru_push_front(s, e);
    s->stats.active_entries++;
}

static int evict_one_lru_locked(Awzeal3FSKVStore *s) {
    KVEntry *vic = s->lru_tail;
    while (vic && atomic_load(&vic->pin_count) > 0) {
        vic = vic->lru_prev;
    }
    if (!vic) return 0;
    ht_remove_locked(s, vic->key, vic->key_len, vic->lora_key);
    s->stats.evictions++;
    return 1;
}

/* ── Parquet-Style AW3FSKV1 ChunkFooter Persistence & Recovery ────────────── */

static int load_manifest_footer(Awzeal3FSKVStore *s) {
    int fd = open(s->manifest_path, O_RDONLY);
    if (fd < 0) return AWZEAL_3FS_ERR_NOTFOUND;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)AWZEAL_3FS_FOOTER_TRAILER_LEN) {
        close(fd);
        return AWZEAL_3FS_ERR_CRC;
    }
    size_t fsz = (size_t)st.st_size;
    uint8_t *buf = (uint8_t *)malloc(fsz);
    if (!buf) { close(fd); return AWZEAL_3FS_ERR_NOMEM; }
    int n = pread_all(fd, buf, fsz, 0);
    close(fd);
    if (n != (int)fsz) { free(buf); return AWZEAL_3FS_ERR_IO; }

    /* Verify immutable 10-byte tail anchor: [version u16][magic 8B "AW3FSKV1"] */
    const uint8_t *tr = buf + fsz - AWZEAL_3FS_FOOTER_TRAILER_LEN;
    uint32_t body_len = get_u32_le(tr + 0);
    uint32_t body_crc = get_u32_le(tr + 4);
    uint64_t tr_flags = get_u64_le(tr + 8);
    uint16_t ver      = get_u16_le(tr + 16);
    if (memcmp(tr + 18, AWZEAL_3FS_FOOTER_MAGIC, 8u) != 0 ||
        ver != AWZEAL_3FS_FOOTER_VERSION || tr_flags != 0ULL) {
        free(buf);
        return AWZEAL_3FS_ERR_CRC;
    }
    if ((size_t)body_len + AWZEAL_3FS_FOOTER_TRAILER_LEN > fsz) {
        free(buf);
        return AWZEAL_3FS_ERR_CRC;
    }
    const uint8_t *body = buf + (fsz - AWZEAL_3FS_FOOTER_TRAILER_LEN - body_len);
    if (awzeal_3fs_crc32c(0u, body, body_len) != body_crc) {
        free(buf);
        return AWZEAL_3FS_ERR_CRC;
    }
    if (body_len < 20u) { free(buf); return AWZEAL_3FS_ERR_CRC; }

    size_t pos = 0;
    /* [create_ts_us u64][entry_count u32][block_bytes u32][total_blocks u32] */
    (void)get_u64_le(body + pos); pos += 8u;
    uint32_t count = get_u32_le(body + pos); pos += 4u;
    uint32_t blk_b = get_u32_le(body + pos); pos += 4u;
    (void)get_u32_le(body + pos); pos += 4u;
    if (blk_b != AWZEAL_3FS_BLOCK_BYTES) { free(buf); return AWZEAL_3FS_ERR_CRC; }

    for (uint32_t i = 0; i < count; i++) {
        if (pos + 2u > body_len) { free(buf); return AWZEAL_3FS_ERR_CRC; }
        uint16_t klen = get_u16_le(body + pos); pos += 2u;
        if (klen == 0u || klen > AWZEAL_3FS_MAX_KEY_BYTES || pos + klen + 2u > body_len) {
            free(buf); return AWZEAL_3FS_ERR_CRC;
        }
        const uint8_t *kptr = body + pos; pos += klen;
        uint16_t rlen = get_u16_le(body + pos); pos += 2u;
        if (rlen > AWZEAL_3FS_MAX_KEY_BYTES || pos + rlen + 56u > body_len) {
            free(buf); return AWZEAL_3FS_ERR_CRC;
        }
        const uint8_t *rptr = body + pos; pos += rlen;
        uint32_t depth    = get_u32_le(body + pos); pos += 4u;
        uint32_t bstart   = get_u32_le(body + pos); pos += 4u;
        uint32_t eblocks  = get_u32_le(body + pos); pos += 4u;
        uint32_t poff     = get_u32_le(body + pos); pos += 4u;
        uint64_t plen     = get_u64_le(body + pos); pos += 8u;
        uint64_t etag     = get_u64_le(body + pos); pos += 8u;
        uint64_t lora_key = get_u64_le(body + pos); pos += 8u;
        uint64_t cts      = get_u64_le(body + pos); pos += 8u;
        uint32_t pcrc     = get_u32_le(body + pos); pos += 4u;
        uint32_t eflags   = get_u32_le(body + pos); pos += 4u;

        if (eblocks == 0u || bstart + eblocks > s->alloc.total_blocks) continue;
        KVEntry *e = (KVEntry *)calloc(1, sizeof(KVEntry));
        if (!e) { free(buf); return AWZEAL_3FS_ERR_NOMEM; }
        memcpy(e->key, kptr, klen);
        e->key_len = klen;
        if (rlen > 0u) memcpy(e->root, rptr, rlen);
        e->root_len = rlen;
        e->depth = depth;
        e->flags = eflags;
        e->lora_key = lora_key;
        e->key_hash = hash_blob_key(e->key, e->key_len, e->lora_key);
        e->etag = etag;
        e->create_ts_us = cts;
        e->lru_tick = ++s->lru_clock;
        e->payload_len = plen;
        e->payload_crc32c = pcrc;
        e->block_start = bstart;
        e->ext_blocks = eblocks;
        e->payload_off = poff;
        if (etag >= s->next_etag) s->next_etag = etag + 1u;
        alloc_mark_range(&s->alloc, bstart, eblocks, 1);
        ht_insert_locked(s, e);
    }
    free(buf);
    return AWZEAL_3FS_OK;
}

/* Crash-recovery fallback: scan slab.aw3fs 4 KiB blocks for valid CRC-verified "3FSE" headers. */
static void recover_from_slab_scan(Awzeal3FSKVStore *s) {
    struct stat st;
    if (fstat(s->slab_fd, &st) != 0 || st.st_size < (off_t)AWZEAL_3FS_BLOCK_BYTES) return;
    uint32_t max_blk = (uint32_t)((uint64_t)st.st_size / AWZEAL_3FS_BLOCK_BYTES);
    if (max_blk > s->alloc.total_blocks) max_blk = s->alloc.total_blocks;
    uint8_t *blk_buf = (uint8_t *)alloc_aligned_4k(AWZEAL_3FS_BLOCK_BYTES);
    if (!blk_buf) return;

    uint32_t blk = 0u;
    while (blk < max_blk) {
        if (pread_all(s->slab_fd, blk_buf, AWZEAL_3FS_BLOCK_BYTES,
                      (uint64_t)blk * AWZEAL_3FS_BLOCK_BYTES) != (int)AWZEAL_3FS_BLOCK_BYTES) {
            break;
        }
        Awzeal3FSExtentHdr h;
        memcpy(&h, blk_buf, sizeof(h));
        if (h.magic != AWZEAL_3FS_EXTENT_MAGIC ||
            h.key_len == 0u || h.key_len > AWZEAL_3FS_MAX_KEY_BYTES ||
            h.root_len > AWZEAL_3FS_MAX_KEY_BYTES ||
            h.ext_blocks == 0u || blk + h.ext_blocks > max_blk ||
            compute_extent_hdr_crc(&h) != h.header_crc32c) {
            blk++;
            continue;
        }
        uint32_t poff = align_up_u32((uint32_t)sizeof(h) + h.key_len + h.root_len, 64u);
        if ((uint64_t)poff + h.payload_len > (uint64_t)h.ext_blocks * AWZEAL_3FS_BLOCK_BYTES) {
            blk++;
            continue;
        }
        const uint8_t *kptr = blk_buf + sizeof(h);
        const uint8_t *rptr = kptr + h.key_len;
        /* Keep latest ETag if duplicate key survived crash */
        KVEntry *existing = ht_find_locked(s, kptr, h.key_len, h.lora_key);
        if (existing) {
            if (existing->etag >= h.etag) {
                blk += h.ext_blocks;
                continue;
            }
            ht_remove_locked(s, kptr, h.key_len, h.lora_key);
        }
        KVEntry *e = (KVEntry *)calloc(1, sizeof(KVEntry));
        if (!e) break;
        memcpy(e->key, kptr, h.key_len);
        e->key_len = h.key_len;
        if (h.root_len > 0u) memcpy(e->root, rptr, h.root_len);
        e->root_len = h.root_len;
        e->depth = h.depth;
        e->flags = h.flags;
        e->lora_key = h.lora_key;
        e->key_hash = hash_blob_key(e->key, e->key_len, e->lora_key);
        e->etag = h.etag;
        e->create_ts_us = h.create_ts_us;
        e->lru_tick = ++s->lru_clock;
        e->payload_len = h.payload_len;
        e->payload_crc32c = h.payload_crc32c;
        e->block_start = blk;
        e->ext_blocks = h.ext_blocks;
        e->payload_off = poff;
        if (h.etag >= s->next_etag) s->next_etag = h.etag + 1u;
        alloc_mark_range(&s->alloc, blk, h.ext_blocks, 1);
        ht_insert_locked(s, e);
        blk += h.ext_blocks;
    }
    free(blk_buf);
}

int awzeal_3fs_kv_sync_footer(Awzeal3FSKVStore *s) {
    if (!s) return AWZEAL_3FS_ERR_INVAL;
    if (s->stats.in_memory) return AWZEAL_3FS_OK;

    pthread_rwlock_rdlock(&s->idx_rw);
    size_t body_cap = 20u;
    uint32_t count = 0u;
    for (KVEntry *e = s->lru_tail; e; e = e->lru_prev) {
        if (e->deleted) continue;
        body_cap += 2u + e->key_len + 2u + e->root_len + 56u;
        count++;
    }
    size_t total_len = body_cap + AWZEAL_3FS_FOOTER_TRAILER_LEN;
    uint8_t *buf = (uint8_t *)malloc(total_len);
    if (!buf) {
        pthread_rwlock_unlock(&s->idx_rw);
        return AWZEAL_3FS_ERR_NOMEM;
    }

    size_t pos = 0;
    put_u64_le(buf + pos, now_us()); pos += 8u;
    put_u32_le(buf + pos, count); pos += 4u;
    put_u32_le(buf + pos, AWZEAL_3FS_BLOCK_BYTES); pos += 4u;
    put_u32_le(buf + pos, s->alloc.total_blocks); pos += 4u;
    for (KVEntry *e = s->lru_tail; e; e = e->lru_prev) {
        if (e->deleted) continue;
        put_u16_le(buf + pos, (uint16_t)e->key_len); pos += 2u;
        memcpy(buf + pos, e->key, e->key_len); pos += e->key_len;
        put_u16_le(buf + pos, (uint16_t)e->root_len); pos += 2u;
        if (e->root_len > 0u) { memcpy(buf + pos, e->root, e->root_len); pos += e->root_len; }
        put_u32_le(buf + pos, e->depth); pos += 4u;
        put_u32_le(buf + pos, e->block_start); pos += 4u;
        put_u32_le(buf + pos, e->ext_blocks); pos += 4u;
        put_u32_le(buf + pos, e->payload_off); pos += 4u;
        put_u64_le(buf + pos, e->payload_len); pos += 8u;
        put_u64_le(buf + pos, e->etag); pos += 8u;
        put_u64_le(buf + pos, e->lora_key); pos += 8u;
        put_u64_le(buf + pos, e->create_ts_us); pos += 8u;
        put_u32_le(buf + pos, e->payload_crc32c); pos += 4u;
        put_u32_le(buf + pos, e->flags); pos += 4u;
    }
    pthread_rwlock_unlock(&s->idx_rw);

    uint32_t body_crc = awzeal_3fs_crc32c(0u, buf, pos);
    put_u32_le(buf + pos, (uint32_t)pos); pos += 4u;
    put_u32_le(buf + pos, body_crc); pos += 4u;
    put_u64_le(buf + pos, 0ULL); pos += 8u;
    put_u16_le(buf + pos, (uint16_t)AWZEAL_3FS_FOOTER_VERSION); pos += 2u;
    memcpy(buf + pos, AWZEAL_3FS_FOOTER_MAGIC, 8u); pos += 8u;

    char tmp_path[640];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", s->manifest_path, (int)getpid());
    int fd = open(tmp_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { free(buf); return AWZEAL_3FS_ERR_IO; }
    int wrc = pwrite_all(fd, buf, pos, 0);
    int src = (wrc == (int)pos) ? fsync(fd) : -1;
    close(fd);
    free(buf);
    if (wrc != (int)pos || src != 0) {
        unlink(tmp_path);
        return AWZEAL_3FS_ERR_IO;
    }
    if (rename(tmp_path, s->manifest_path) != 0) {
        unlink(tmp_path);
        return AWZEAL_3FS_ERR_IO;
    }
    return AWZEAL_3FS_OK;
}

/* ── Public API: Config & IoBuf ───────────────────────────────────────────── */

void awzeal_3fs_config_default(Awzeal3FSConfig *cfg, const char *dir_path) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->dir_path         = dir_path;
    cfg->max_disk_bytes   = 4ULL * 1024ULL * 1024ULL * 1024ULL; /* 4 GiB */
    cfg->queue_depth      = 64u;
    cfg->merge_gap_bytes  = 65536u;       /* 64 KiB ReadBinPacker gap */
    cfg->max_merged_bytes = 4u * 1024u * 1024u;
    cfg->flags            = AWZEAL_3FS_FLAG_NONE;
}

int awzeal_3fs_iobuf_alloc(Awzeal3FSIoBuf *buf, size_t size) {
    if (!buf || size == 0u) return AWZEAL_3FS_ERR_INVAL;
    memset(buf, 0, sizeof(*buf));
    uint8_t *p = (uint8_t *)alloc_aligned_4k(size);
    if (!p) return AWZEAL_3FS_ERR_NOMEM;
    buf->base = p;
    buf->size = size;
    buf->offset = 0u;
    buf->owns_mem = 1;
    return AWZEAL_3FS_OK;
}

int awzeal_3fs_iobuf_slice(const Awzeal3FSIoBuf *parent, size_t offset, size_t len, Awzeal3FSIoBuf *out) {
    if (!parent || !parent->base || !out) return AWZEAL_3FS_ERR_INVAL;
    if (offset > parent->size || len > parent->size - offset) return AWZEAL_3FS_ERR_INVAL;
    out->base     = parent->base + offset;
    out->size     = len;
    out->offset   = parent->offset + offset;
    out->owns_mem = 0;
    return AWZEAL_3FS_OK;
}

void awzeal_3fs_iobuf_free(Awzeal3FSIoBuf *buf) {
    if (!buf) return;
    if (buf->owns_mem && buf->base) free(buf->base);
    memset(buf, 0, sizeof(*buf));
}

/* ── Open & Close ─────────────────────────────────────────────────────────── */

static int mkdir_p(const char *path) {
    char tmp[512];
    size_t len = strlen(path);
    if (len == 0u || len >= sizeof(tmp)) return -1;
    memcpy(tmp, path, len + 1u);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            (void)mkdir(tmp, 0755);
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

Awzeal3FSKVStore *awzeal_3fs_kv_open(const Awzeal3FSConfig *cfg_in) {
    Awzeal3FSConfig cfg;
    if (cfg_in) cfg = *cfg_in;
    else awzeal_3fs_config_default(&cfg, NULL);
    if (cfg.max_disk_bytes == 0u) cfg.max_disk_bytes = 256ULL * 1024ULL * 1024ULL;
    if (cfg.queue_depth == 0u) cfg.queue_depth = 64u;
    if (cfg.queue_depth > 1024u) cfg.queue_depth = 1024u;
    if (cfg.merge_gap_bytes == 0u) cfg.merge_gap_bytes = 65536u;
    if (cfg.max_merged_bytes == 0u) cfg.max_merged_bytes = 4u * 1024u * 1024u;

    int in_mem = (cfg.flags & AWZEAL_3FS_FLAG_IN_MEMORY) || !cfg.dir_path || !cfg.dir_path[0];

    Awzeal3FSKVStore *s = (Awzeal3FSKVStore *)calloc(1, sizeof(Awzeal3FSKVStore));
    if (!s) return NULL;
    s->cfg = cfg;
    s->slab_fd = -1;
    s->next_etag = 1u;
    s->n_buckets = 16384u;
    s->buckets = (KVEntry **)calloc(s->n_buckets, sizeof(KVEntry *));
    if (!s->buckets) { free(s); return NULL; }
    pthread_mutex_init(&s->ring_mu, NULL);
    pthread_rwlock_init(&s->idx_rw, NULL);

    uint32_t total_blocks = (uint32_t)(cfg.max_disk_bytes / AWZEAL_3FS_BLOCK_BYTES);
    if (alloc_init(&s->alloc, total_blocks) != AWZEAL_3FS_OK) {
        free(s->buckets);
        free(s);
        return NULL;
    }
    s->stats.total_blocks = s->alloc.total_blocks;
    s->stats.queue_depth  = cfg.queue_depth;
    s->stats.in_memory    = in_mem ? 1u : 0u;

    if (in_mem) {
        return s;
    }

    if (mkdir_p(cfg.dir_path) != 0) {
        alloc_destroy(&s->alloc);
        free(s->buckets);
        free(s);
        return NULL;
    }
    snprintf(s->dir_path, sizeof(s->dir_path), "%s", cfg.dir_path);
    snprintf(s->slab_path, sizeof(s->slab_path), "%s/slab.aw3fs", s->dir_path);
    snprintf(s->manifest_path, sizeof(s->manifest_path), "%s/manifest.aw3fs", s->dir_path);

    int open_flags = O_RDWR | O_CREAT;
#if defined(__linux__) && defined(O_DIRECT)
    if (!(cfg.flags & AWZEAL_3FS_FLAG_DISABLE_DIRECT)) {
        int fd = open(s->slab_path, open_flags | O_DIRECT, 0644);
        if (fd >= 0) {
            /* Probe O_DIRECT with a 4 KiB read/write check */
            void *probe = alloc_aligned_4k(AWZEAL_3FS_BLOCK_BYTES);
            if (probe) {
                memset(probe, 0, AWZEAL_3FS_BLOCK_BYTES);
                struct stat st;
                int ok = 1;
                if (fstat(fd, &st) == 0 && st.st_size >= (off_t)AWZEAL_3FS_BLOCK_BYTES) {
                    if (pread(fd, probe, AWZEAL_3FS_BLOCK_BYTES, 0) < 0 && errno == EINVAL) ok = 0;
                } else {
                    if (pwrite(fd, probe, AWZEAL_3FS_BLOCK_BYTES, 0) < 0 && errno == EINVAL) ok = 0;
                }
                free(probe);
                if (ok) {
                    s->slab_fd = fd;
                    s->odirect_active = 1;
                } else {
                    close(fd);
                }
            } else {
                close(fd);
            }
        }
    }
#endif
    if (s->slab_fd < 0) {
        s->slab_fd = open(s->slab_path, open_flags, 0644);
        if (s->slab_fd < 0) {
            alloc_destroy(&s->alloc);
            free(s->buckets);
            free(s);
            return NULL;
        }
#if defined(__APPLE__) && defined(F_NOCACHE)
        if (!(cfg.flags & AWZEAL_3FS_FLAG_DISABLE_DIRECT)) {
            if (fcntl(s->slab_fd, F_NOCACHE, 1) == 0) {
                s->odirect_active = 1;
            }
        }
#endif
    }

    if (!(cfg.flags & AWZEAL_3FS_FLAG_DISABLE_URING)) {
        (void)ring_init(&s->ring, cfg.queue_depth);
    }
    s->stats.iouring_active = (uint32_t)s->ring.active;
    s->stats.odirect_active = (uint32_t)s->odirect_active;

    /* Recover existing index from Parquet-style ChunkFooter, or crash-scan slab */
    if (load_manifest_footer(s) != AWZEAL_3FS_OK) {
        recover_from_slab_scan(s);
    }
    s->stats.used_blocks = s->alloc.used_blocks;
    return s;
}

void awzeal_3fs_kv_close(Awzeal3FSKVStore *s) {
    if (!s) return;
    if (!s->stats.in_memory) {
        (void)awzeal_3fs_kv_sync_footer(s);
    }
    ring_destroy(&s->ring);
    if (s->slab_fd >= 0) close(s->slab_fd);
    for (uint32_t i = 0; i < s->n_buckets; i++) {
        KVEntry *e = s->buckets[i];
        while (e) {
            KVEntry *nxt = e->ht_next;
            free(e->mem_payload);
            free(e);
            e = nxt;
        }
    }
    free(s->buckets);
    alloc_destroy(&s->alloc);
    pthread_mutex_destroy(&s->ring_mu);
    pthread_rwlock_destroy(&s->idx_rw);
    free(s);
}

/* ── Batch Write ──────────────────────────────────────────────────────────── */

int awzeal_3fs_kv_write_batch(
    Awzeal3FSKVStore        *s,
    const Awzeal3FSWriteReq *reqs,
    uint32_t                 n,
    Awzeal3FSWriteRes       *res_out
) {
    if (!s || (!reqs && n > 0u)) return AWZEAL_3FS_ERR_INVAL;
    if (n == 0u) return AWZEAL_3FS_OK;

    if (s->stats.in_memory) {
        pthread_rwlock_wrlock(&s->idx_rw);
        for (uint32_t i = 0; i < n; i++) {
            const Awzeal3FSWriteReq *req = &reqs[i];
            Awzeal3FSWriteRes r;
            memset(&r, 0, sizeof(r));
            if (!req->key.key || req->key.key_len == 0u || req->key.key_len > AWZEAL_3FS_MAX_KEY_BYTES ||
                (req->data_len > 0u && !req->data) || req->data_len > s->cfg.max_disk_bytes) {
                r.status = AWZEAL_3FS_ERR_INVAL;
                if (res_out) res_out[i] = r;
                continue;
            }
            if (ht_remove_locked(s, req->key.key, req->key.key_len, req->key.lora_key)) {
                s->stats.overwrites++;
            }
            while (s->mem_used_bytes + req->data_len > s->cfg.max_disk_bytes) {
                if (!evict_one_lru_locked(s)) break;
            }
            if (s->mem_used_bytes + req->data_len > s->cfg.max_disk_bytes) {
                r.status = AWZEAL_3FS_ERR_FULL;
                if (res_out) res_out[i] = r;
                continue;
            }
            KVEntry *e = (KVEntry *)calloc(1, sizeof(KVEntry));
            uint8_t *cp = req->data_len > 0u ? (uint8_t *)malloc((size_t)req->data_len) : NULL;
            if (!e || (req->data_len > 0u && !cp)) {
                free(e); free(cp);
                r.status = AWZEAL_3FS_ERR_NOMEM;
                if (res_out) res_out[i] = r;
                continue;
            }
            if (req->data_len > 0u) memcpy(cp, req->data, (size_t)req->data_len);
            memcpy(e->key, req->key.key, req->key.key_len);
            e->key_len = req->key.key_len;
            if (req->key.root && req->key.root_len > 0u && req->key.root_len <= AWZEAL_3FS_MAX_KEY_BYTES) {
                memcpy(e->root, req->key.root, req->key.root_len);
                e->root_len = req->key.root_len;
            } else {
                memcpy(e->root, req->key.key, req->key.key_len);
                e->root_len = req->key.key_len;
            }
            e->depth = req->key.depth;
            e->flags = req->flags;
            e->lora_key = req->key.lora_key;
            e->key_hash = hash_blob_key(e->key, e->key_len, e->lora_key);
            e->etag = s->next_etag++;
            e->create_ts_us = now_us();
            e->lru_tick = ++s->lru_clock;
            e->payload_len = req->data_len;
            e->payload_crc32c = awzeal_3fs_crc32c(0u, req->data, (size_t)req->data_len);
            e->mem_payload = cp;
            s->mem_used_bytes += req->data_len;
            ht_insert_locked(s, e);
            s->stats.writes++;
            s->stats.bytes_written += req->data_len;
            r.status = AWZEAL_3FS_OK;
            r.crc32c = e->payload_crc32c;
            r.etag = e->etag;
            r.bytes_written = req->data_len;
            if (res_out) res_out[i] = r;
        }
        pthread_rwlock_unlock(&s->idx_rw);
        return AWZEAL_3FS_OK;
    }

    /* Disk-backed mode: prepare aligned extent buffers, allocate slab extents,
     * execute ALL writes in ONE io_uring batch, then commit metadata atomically! */
    typedef struct {
        uint32_t req_idx;
        uint32_t block_start;
        uint32_t ext_blocks;
        uint32_t payload_off;
        uint32_t aligned_len;
        uint32_t payload_crc;
        uint64_t etag;
        uint64_t ts_us;
        uint8_t *io_buf;
    } StagedWrite;

    StagedWrite *staged = (StagedWrite *)calloc(n, sizeof(StagedWrite));
    Awzeal3FSIoOp *ops  = (Awzeal3FSIoOp *)calloc(n, sizeof(Awzeal3FSIoOp));
    if (!staged || !ops) { free(staged); free(ops); return AWZEAL_3FS_ERR_NOMEM; }

    uint32_t n_staged = 0u;
    uint64_t batch_ts = now_us();

    /* Phase 1: Reserve slab blocks & build aligned buffers (old entries stay readable until commit) */
    pthread_rwlock_wrlock(&s->idx_rw);
    for (uint32_t i = 0; i < n; i++) {
        const Awzeal3FSWriteReq *req = &reqs[i];
        Awzeal3FSWriteRes r;
        memset(&r, 0, sizeof(r));
        if (!req->key.key || req->key.key_len == 0u || req->key.key_len > AWZEAL_3FS_MAX_KEY_BYTES ||
            (req->key.root && req->key.root_len > AWZEAL_3FS_MAX_KEY_BYTES) ||
            (req->data_len > 0u && !req->data)) {
            r.status = AWZEAL_3FS_ERR_INVAL;
            if (res_out) res_out[i] = r;
            continue;
        }
        uint32_t rlen = (req->key.root && req->key.root_len > 0u) ? req->key.root_len : req->key.key_len;
        uint32_t poff = align_up_u32((uint32_t)sizeof(Awzeal3FSExtentHdr) + req->key.key_len + rlen, 64u);
        uint64_t total_b = (uint64_t)poff + req->data_len;
        uint32_t need_blk = (uint32_t)((total_b + AWZEAL_3FS_BLOCK_BYTES - 1ULL) / AWZEAL_3FS_BLOCK_BYTES);
        if (need_blk == 0u) need_blk = 1u;
        if (need_blk > s->alloc.total_blocks) {
            r.status = AWZEAL_3FS_ERR_FULL;
            if (res_out) res_out[i] = r;
            continue;
        }
        uint32_t bstart = 0u;
        while (alloc_contiguous(&s->alloc, need_blk, &bstart) != AWZEAL_3FS_OK) {
            if (!evict_one_lru_locked(s)) {
                bstart = UINT32_MAX;
                break;
            }
        }
        if (bstart == UINT32_MAX) {
            r.status = AWZEAL_3FS_ERR_FULL;
            if (res_out) res_out[i] = r;
            continue;
        }
        uint32_t aligned_len = need_blk * AWZEAL_3FS_BLOCK_BYTES;
        uint8_t *buf = (uint8_t *)alloc_aligned_4k(aligned_len);
        if (!buf) {
            alloc_mark_range(&s->alloc, bstart, need_blk, 0);
            r.status = AWZEAL_3FS_ERR_NOMEM;
            if (res_out) res_out[i] = r;
            continue;
        }
        uint32_t pcrc = awzeal_3fs_crc32c(0u, req->data, (size_t)req->data_len);
        uint64_t etag = s->next_etag++;

        Awzeal3FSExtentHdr h;
        memset(&h, 0, sizeof(h));
        h.magic          = AWZEAL_3FS_EXTENT_MAGIC;
        h.flags          = req->flags;
        h.key_len        = req->key.key_len;
        h.root_len       = rlen;
        h.depth          = req->key.depth;
        h.payload_len    = req->data_len;
        h.etag           = etag;
        h.lora_key       = req->key.lora_key;
        h.create_ts_us   = batch_ts;
        h.payload_crc32c = pcrc;
        h.ext_blocks     = need_blk;
        h.header_crc32c  = compute_extent_hdr_crc(&h);

        memcpy(buf, &h, sizeof(h));
        memcpy(buf + sizeof(h), req->key.key, req->key.key_len);
        const uint8_t *rptr = (req->key.root && req->key.root_len > 0u) ? req->key.root : req->key.key;
        memcpy(buf + sizeof(h) + req->key.key_len, rptr, rlen);
        if (poff > sizeof(h) + req->key.key_len + rlen) {
            memset(buf + sizeof(h) + req->key.key_len + rlen, 0,
                   poff - (sizeof(h) + req->key.key_len + rlen));
        }
        if (req->data_len > 0u) memcpy(buf + poff, req->data, (size_t)req->data_len);
        if (aligned_len > total_b) {
            memset(buf + total_b, 0, aligned_len - (size_t)total_b);
        }

        StagedWrite *sw = &staged[n_staged];
        sw->req_idx     = i;
        sw->block_start = bstart;
        sw->ext_blocks  = need_blk;
        sw->payload_off = poff;
        sw->aligned_len = aligned_len;
        sw->payload_crc = pcrc;
        sw->etag        = etag;
        sw->ts_us       = batch_ts;
        sw->io_buf      = buf;

        ops[n_staged].is_write = 1;
        ops[n_staged].off      = (uint64_t)bstart * AWZEAL_3FS_BLOCK_BYTES;
        ops[n_staged].len      = aligned_len;
        ops[n_staged].buf      = buf;
        ops[n_staged].res      = 0;
        n_staged++;
    }
    pthread_rwlock_unlock(&s->idx_rw);

    /* Phase 2: Submit ALL writes in a single batched io_uring/O_DIRECT call (index unlocked!) */
    if (n_staged > 0u) {
        pthread_mutex_lock(&s->ring_mu);
        (void)ring_exec_batch(&s->ring, s->slab_fd, ops, n_staged);
        pthread_mutex_unlock(&s->ring_mu);
    }

    /* Phase 3: Atomically commit successful writes into index (rollback failed allocations) */
    pthread_rwlock_wrlock(&s->idx_rw);
    for (uint32_t j = 0; j < n_staged; j++) {
        StagedWrite *sw = &staged[j];
        const Awzeal3FSWriteReq *req = &reqs[sw->req_idx];
        Awzeal3FSWriteRes r;
        memset(&r, 0, sizeof(r));
        if (ops[j].res != (int32_t)sw->aligned_len) {
            alloc_mark_range(&s->alloc, sw->block_start, sw->ext_blocks, 0);
            r.status = AWZEAL_3FS_ERR_IO;
        } else {
            if (ht_remove_locked(s, req->key.key, req->key.key_len, req->key.lora_key)) {
                s->stats.overwrites++;
            }
            KVEntry *e = (KVEntry *)calloc(1, sizeof(KVEntry));
            if (!e) {
                alloc_mark_range(&s->alloc, sw->block_start, sw->ext_blocks, 0);
                r.status = AWZEAL_3FS_ERR_NOMEM;
            } else {
                memcpy(e->key, req->key.key, req->key.key_len);
                e->key_len = req->key.key_len;
                const uint8_t *rptr = (req->key.root && req->key.root_len > 0u) ? req->key.root : req->key.key;
                uint32_t rlen = (req->key.root && req->key.root_len > 0u) ? req->key.root_len : req->key.key_len;
                memcpy(e->root, rptr, rlen);
                e->root_len       = rlen;
                e->depth          = req->key.depth;
                e->flags          = req->flags;
                e->lora_key       = req->key.lora_key;
                e->key_hash       = hash_blob_key(e->key, e->key_len, e->lora_key);
                e->etag           = sw->etag;
                e->create_ts_us   = sw->ts_us;
                e->lru_tick       = ++s->lru_clock;
                e->payload_len    = req->data_len;
                e->payload_crc32c = sw->payload_crc;
                e->block_start    = sw->block_start;
                e->ext_blocks     = sw->ext_blocks;
                e->payload_off    = sw->payload_off;
                ht_insert_locked(s, e);
                s->stats.writes++;
                s->stats.bytes_written += req->data_len;
                s->stats.bytes_disk_written += sw->aligned_len;
                r.status        = AWZEAL_3FS_OK;
                r.crc32c        = sw->payload_crc;
                r.etag          = sw->etag;
                r.bytes_written = req->data_len;
            }
        }
        free(sw->io_buf);
        if (res_out) res_out[sw->req_idx] = r;
    }
    s->stats.used_blocks = s->alloc.used_blocks;
    pthread_rwlock_unlock(&s->idx_rw);

    free(staged);
    free(ops);

    if (s->cfg.flags & AWZEAL_3FS_FLAG_SYNC_ON_WRITE) {
        (void)awzeal_3fs_kv_sync_footer(s);
    }
    return AWZEAL_3FS_OK;
}

/* ── Batch Read with 3FS ReadBinPacker Coalescing & WITHOUT_TOUCH ─────────── */

typedef struct {
    uint32_t req_idx;
    KVEntry *entry;
    uint64_t ext_byte_off;
    uint64_t ext_byte_end;
    uint32_t payload_off;
    uint64_t payload_len;
    uint32_t payload_crc;
    uint64_t etag;
    uint64_t create_ts_us;
} PlannedRead;

static int cmp_planned_read(const void *a, const void *b) {
    const PlannedRead *pa = (const PlannedRead *)a;
    const PlannedRead *pb = (const PlannedRead *)b;
    if (pa->ext_byte_off < pb->ext_byte_off) return -1;
    if (pa->ext_byte_off > pb->ext_byte_off) return 1;
    return 0;
}

int awzeal_3fs_kv_read_batch(
    Awzeal3FSKVStore       *s,
    const Awzeal3FSReadReq *reqs,
    uint32_t                n,
    Awzeal3FSReadMode       mode,
    Awzeal3FSReadRes       *res_out
) {
    if (!s || (!reqs && n > 0u)) return AWZEAL_3FS_ERR_INVAL;
    if (n == 0u) return AWZEAL_3FS_OK;

    if (s->stats.in_memory) {
        if (mode == AWZEAL_3FS_READ_NORMAL) pthread_rwlock_wrlock(&s->idx_rw);
        else pthread_rwlock_rdlock(&s->idx_rw);
        for (uint32_t i = 0; i < n; i++) {
            Awzeal3FSReadRes r;
            memset(&r, 0, sizeof(r));
            const Awzeal3FSReadReq *req = &reqs[i];
            if (!req->key.key || req->key.key_len == 0u) {
                r.status = AWZEAL_3FS_ERR_INVAL;
                if (res_out) res_out[i] = r;
                continue;
            }
            KVEntry *e = ht_find_locked(s, req->key.key, req->key.key_len, req->key.lora_key);
            if (!e) {
                r.status = AWZEAL_3FS_ERR_NOTFOUND;
                s->stats.misses++;
                if (res_out) res_out[i] = r;
                continue;
            }
            r.data_len     = e->payload_len;
            r.crc32c       = e->payload_crc32c;
            r.etag         = e->etag;
            r.create_ts_us = e->create_ts_us;
            if (req->dst_cap < e->payload_len || (e->payload_len > 0u && !req->dst)) {
                r.status = AWZEAL_3FS_ERR_INVAL;
                if (res_out) res_out[i] = r;
                continue;
            }
            if (e->payload_len > 0u) memcpy(req->dst, e->mem_payload, (size_t)e->payload_len);
            if (mode == AWZEAL_3FS_READ_NORMAL) {
                lru_unlink(s, e);
                lru_push_front(s, e);
                e->lru_tick = ++s->lru_clock;
                s->stats.hits++;
            } else {
                s->stats.without_touch_reads++;
            }
            s->stats.bytes_read += e->payload_len;
            r.status = AWZEAL_3FS_OK;
            if (res_out) res_out[i] = r;
        }
        pthread_rwlock_unlock(&s->idx_rw);
        return AWZEAL_3FS_OK;
    }

    /* Disk-backed mode: pin hits under lock -> ReadBinPacker coalesce -> batched io_uring -> CRC check */
    PlannedRead *planned = (PlannedRead *)calloc(n, sizeof(PlannedRead));
    if (!planned) return AWZEAL_3FS_ERR_NOMEM;
    uint32_t n_plan = 0u;

    if (mode == AWZEAL_3FS_READ_NORMAL) pthread_rwlock_wrlock(&s->idx_rw);
    else pthread_rwlock_rdlock(&s->idx_rw);

    for (uint32_t i = 0; i < n; i++) {
        Awzeal3FSReadRes r;
        memset(&r, 0, sizeof(r));
        const Awzeal3FSReadReq *req = &reqs[i];
        if (!req->key.key || req->key.key_len == 0u) {
            r.status = AWZEAL_3FS_ERR_INVAL;
            if (res_out) res_out[i] = r;
            continue;
        }
        KVEntry *e = ht_find_locked(s, req->key.key, req->key.key_len, req->key.lora_key);
        if (!e) {
            r.status = AWZEAL_3FS_ERR_NOTFOUND;
            s->stats.misses++;
            if (res_out) res_out[i] = r;
            continue;
        }
        r.data_len     = e->payload_len;
        r.crc32c       = e->payload_crc32c;
        r.etag         = e->etag;
        r.create_ts_us = e->create_ts_us;
        if (req->dst_cap < e->payload_len || (e->payload_len > 0u && !req->dst)) {
            r.status = AWZEAL_3FS_ERR_INVAL;
            if (res_out) res_out[i] = r;
            continue;
        }
        /* Pin entry against concurrent eviction while DMA/io_uring is in flight */
        atomic_fetch_add(&e->pin_count, 1);
        if (mode == AWZEAL_3FS_READ_NORMAL) {
            lru_unlink(s, e);
            lru_push_front(s, e);
            e->lru_tick = ++s->lru_clock;
        }
        PlannedRead *pr  = &planned[n_plan++];
        pr->req_idx      = i;
        pr->entry        = e;
        pr->ext_byte_off = (uint64_t)e->block_start * AWZEAL_3FS_BLOCK_BYTES;
        pr->ext_byte_end = pr->ext_byte_off + (uint64_t)e->ext_blocks * AWZEAL_3FS_BLOCK_BYTES;
        pr->payload_off  = e->payload_off;
        pr->payload_len  = e->payload_len;
        pr->payload_crc  = e->payload_crc32c;
        pr->etag         = e->etag;
        pr->create_ts_us = e->create_ts_us;
    }
    pthread_rwlock_unlock(&s->idx_rw);

    if (n_plan == 0u) {
        free(planned);
        return AWZEAL_3FS_OK;
    }

    /* 3FS ReadBinPacker: sort by disk offset & coalesce adjacent reads within merge_gap_bytes */
    if (n_plan > 1u) {
        qsort(planned, n_plan, sizeof(PlannedRead), cmp_planned_read);
    }

    typedef struct {
        uint32_t plan_lo;
        uint32_t plan_hi; /* exclusive */
        uint64_t off;
        uint64_t end;
        uint8_t *buf;
    } MergedSpan;

    MergedSpan *spans = (MergedSpan *)calloc(n_plan, sizeof(MergedSpan));
    Awzeal3FSIoOp *ops = (Awzeal3FSIoOp *)calloc(n_plan, sizeof(Awzeal3FSIoOp));
    if (!spans || !ops) {
        for (uint32_t k = 0; k < n_plan; k++) atomic_fetch_sub(&planned[k].entry->pin_count, 1);
        free(spans); free(ops); free(planned);
        return AWZEAL_3FS_ERR_NOMEM;
    }

    uint32_t n_spans = 0u;
    uint32_t idx = 0u;
    while (idx < n_plan) {
        uint64_t span_off = planned[idx].ext_byte_off;
        uint64_t span_end = planned[idx].ext_byte_end;
        uint32_t lo = idx;
        idx++;
        while (idx < n_plan) {
            uint64_t next_off = planned[idx].ext_byte_off;
            uint64_t next_end = planned[idx].ext_byte_end;
            uint64_t new_end  = next_end > span_end ? next_end : span_end;
            uint64_t gap      = next_off > span_end ? (next_off - span_end) : 0ULL;
            if (gap <= (uint64_t)s->cfg.merge_gap_bytes &&
                (new_end - span_off) <= (uint64_t)s->cfg.max_merged_bytes) {
                span_end = new_end;
                idx++;
            } else {
                break;
            }
        }
        uint64_t span_len = span_end - span_off;
        uint8_t *buf = (uint8_t *)alloc_aligned_4k((size_t)span_len);
        spans[n_spans].plan_lo = lo;
        spans[n_spans].plan_hi = idx;
        spans[n_spans].off     = span_off;
        spans[n_spans].end     = span_end;
        spans[n_spans].buf     = buf;
        ops[n_spans].is_write  = 0;
        ops[n_spans].off       = span_off;
        ops[n_spans].len       = (uint32_t)span_len;
        ops[n_spans].buf       = buf;
        ops[n_spans].res       = buf ? 0 : -ENOMEM;
        n_spans++;
    }

    /* Execute coalesced batch via io_uring / O_DIRECT */
    pthread_mutex_lock(&s->ring_mu);
    (void)ring_exec_batch(&s->ring, s->slab_fd, ops, n_spans);
    pthread_mutex_unlock(&s->ring_mu);

    /* Scatter slices, verify CRC32C (fail closed!), unpin entries & collect deferred frees */
    uint64_t bytes_read_ok = 0u, bytes_disk_ok = 0u, hits_ok = 0u, crc_errs = 0u;
    for (uint32_t sp = 0; sp < n_spans; sp++) {
        uint64_t expected_len = spans[sp].end - spans[sp].off;
        int io_ok = (spans[sp].buf != NULL && ops[sp].res >= (int32_t)expected_len);
        if (io_ok) bytes_disk_ok += expected_len;
        for (uint32_t k = spans[sp].plan_lo; k < spans[sp].plan_hi; k++) {
            PlannedRead *pr = &planned[k];
            const Awzeal3FSReadReq *req = &reqs[pr->req_idx];
            Awzeal3FSReadRes r;
            memset(&r, 0, sizeof(r));
            r.data_len     = pr->payload_len;
            r.crc32c       = pr->payload_crc;
            r.etag         = pr->etag;
            r.create_ts_us = pr->create_ts_us;
            if (!io_ok) {
                r.status = AWZEAL_3FS_ERR_IO;
            } else {
                size_t rel = (size_t)(pr->ext_byte_off - spans[sp].off) + (size_t)pr->payload_off;
                const uint8_t *payload_ptr = spans[sp].buf + rel;
                uint32_t actual_crc = awzeal_3fs_crc32c(0u, payload_ptr, (size_t)pr->payload_len);
                if (actual_crc != pr->payload_crc) {
                    r.status = AWZEAL_3FS_ERR_CRC;
                    crc_errs++;
                } else {
                    if (pr->payload_len > 0u) memcpy(req->dst, payload_ptr, (size_t)pr->payload_len);
                    r.status = AWZEAL_3FS_OK;
                    bytes_read_ok += pr->payload_len;
                    hits_ok++;
                }
            }
            if (res_out) res_out[pr->req_idx] = r;
        }
        free(spans[sp].buf);
    }

    /* Unpin & update stats */
    pthread_rwlock_wrlock(&s->idx_rw);
    for (uint32_t k = 0; k < n_plan; k++) {
        KVEntry *e = planned[k].entry;
        int prev = atomic_fetch_sub(&e->pin_count, 1);
        if (prev == 1 && e->deleted) {
            entry_release_locked(s, e);
        }
    }
    if (mode == AWZEAL_3FS_READ_NORMAL) s->stats.hits += hits_ok;
    else s->stats.without_touch_reads += hits_ok;
    s->stats.crc_errors         += crc_errs;
    s->stats.binpack_requests   += n_plan;
    s->stats.binpack_merged_ios += n_spans;
    s->stats.bytes_read         += bytes_read_ok;
    s->stats.bytes_disk_read    += bytes_disk_ok;
    s->stats.used_blocks         = s->alloc.used_blocks;
    pthread_rwlock_unlock(&s->idx_rw);

    free(spans);
    free(ops);
    free(planned);
    return AWZEAL_3FS_OK;
}

/* ── Check, Remove, Convenience Wrappers & Stats ──────────────────────────── */

int awzeal_3fs_kv_check_batch(
    Awzeal3FSKVStore       *s,
    const Awzeal3FSBlobKey *keys,
    uint32_t                n,
    Awzeal3FSCheckRes      *res_out
) {
    if (!s || (!keys && n > 0u) || (!res_out && n > 0u)) return AWZEAL_3FS_ERR_INVAL;
    pthread_rwlock_rdlock(&s->idx_rw);
    for (uint32_t i = 0; i < n; i++) {
        memset(&res_out[i], 0, sizeof(res_out[i]));
        if (!keys[i].key || keys[i].key_len == 0u) continue;
        KVEntry *e = ht_find_locked(s, keys[i].key, keys[i].key_len, keys[i].lora_key);
        if (e) {
            res_out[i].exists       = 1;
            res_out[i].crc32c       = e->payload_crc32c;
            res_out[i].data_len     = e->payload_len;
            res_out[i].etag         = e->etag;
            res_out[i].create_ts_us = e->create_ts_us;
            res_out[i].lru_tick     = e->lru_tick;
        }
    }
    pthread_rwlock_unlock(&s->idx_rw);
    return AWZEAL_3FS_OK;
}

int awzeal_3fs_kv_remove_batch(
    Awzeal3FSKVStore       *s,
    const Awzeal3FSBlobKey *keys,
    uint32_t                n,
    int32_t                *status_out
) {
    if (!s || (!keys && n > 0u)) return AWZEAL_3FS_ERR_INVAL;
    pthread_rwlock_wrlock(&s->idx_rw);
    for (uint32_t i = 0; i < n; i++) {
        int32_t st = AWZEAL_3FS_ERR_NOTFOUND;
        if (keys[i].key && keys[i].key_len > 0u) {
            if (ht_remove_locked(s, keys[i].key, keys[i].key_len, keys[i].lora_key)) {
                s->stats.removes++;
                st = AWZEAL_3FS_OK;
            }
        } else {
            st = AWZEAL_3FS_ERR_INVAL;
        }
        if (status_out) status_out[i] = st;
    }
    s->stats.used_blocks = s->alloc.used_blocks;
    pthread_rwlock_unlock(&s->idx_rw);
    return AWZEAL_3FS_OK;
}

int awzeal_3fs_kv_put(
    Awzeal3FSKVStore *s,
    const uint8_t *key, uint32_t key_len,
    const uint8_t *root, uint32_t root_len,
    uint32_t depth, uint64_t lora_key,
    const void *data, uint64_t data_len,
    uint64_t *out_etag
) {
    Awzeal3FSWriteReq req;
    memset(&req, 0, sizeof(req));
    req.key.key      = key;
    req.key.key_len  = key_len;
    req.key.root     = root;
    req.key.root_len = root_len;
    req.key.depth    = depth;
    req.key.lora_key = lora_key;
    req.data         = data;
    req.data_len     = data_len;
    Awzeal3FSWriteRes res;
    int rc = awzeal_3fs_kv_write_batch(s, &req, 1u, &res);
    if (rc != AWZEAL_3FS_OK) return rc;
    if (out_etag) *out_etag = res.etag;
    return res.status;
}

int awzeal_3fs_kv_get(
    Awzeal3FSKVStore *s,
    const uint8_t *key, uint32_t key_len,
    uint64_t lora_key,
    Awzeal3FSReadMode mode,
    void *dst, uint64_t dst_cap,
    uint64_t *out_len, uint64_t *out_etag
) {
    Awzeal3FSReadReq req;
    memset(&req, 0, sizeof(req));
    req.key.key      = key;
    req.key.key_len  = key_len;
    req.key.lora_key = lora_key;
    req.dst          = dst;
    req.dst_cap      = dst_cap;
    Awzeal3FSReadRes res;
    int rc = awzeal_3fs_kv_read_batch(s, &req, 1u, mode, &res);
    if (rc != AWZEAL_3FS_OK) return rc;
    if (out_len)  *out_len  = res.data_len;
    if (out_etag) *out_etag = res.etag;
    return res.status;
}

int awzeal_3fs_kv_exists(
    Awzeal3FSKVStore *s,
    const uint8_t *key, uint32_t key_len,
    uint64_t lora_key,
    uint64_t *out_len, uint64_t *out_etag
) {
    Awzeal3FSBlobKey bk;
    memset(&bk, 0, sizeof(bk));
    bk.key      = key;
    bk.key_len  = key_len;
    bk.lora_key = lora_key;
    Awzeal3FSCheckRes res;
    int rc = awzeal_3fs_kv_check_batch(s, &bk, 1u, &res);
    if (rc != AWZEAL_3FS_OK) return rc;
    if (out_len)  *out_len  = res.data_len;
    if (out_etag) *out_etag = res.etag;
    return res.exists;
}

int awzeal_3fs_kv_delete(
    Awzeal3FSKVStore *s,
    const uint8_t *key, uint32_t key_len,
    uint64_t lora_key
) {
    Awzeal3FSBlobKey bk;
    memset(&bk, 0, sizeof(bk));
    bk.key      = key;
    bk.key_len  = key_len;
    bk.lora_key = lora_key;
    int32_t st = AWZEAL_3FS_ERR_NOTFOUND;
    int rc = awzeal_3fs_kv_remove_batch(s, &bk, 1u, &st);
    return rc != AWZEAL_3FS_OK ? rc : st;
}

void awzeal_3fs_kv_stats(Awzeal3FSKVStore *s, Awzeal3FSStats *out) {
    if (!s || !out) return;
    pthread_rwlock_rdlock(&s->idx_rw);
    *out = s->stats;
    out->used_blocks = s->alloc.used_blocks;
    pthread_rwlock_unlock(&s->idx_rw);
}
