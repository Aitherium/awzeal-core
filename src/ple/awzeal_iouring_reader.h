/* awzeal_iouring_reader.h — Zero-liburing raw-syscall io_uring + O_DIRECT
 * 4 KiB bounce-slot batch reader with in-batch duplicate row deduplication
 * and transparent pread() fallback.
 *
 * Adapted clean-room in pure C11 for Aitherium/awzeal-core & AitherOS PLE/Engram I/O.
 */
#ifndef AWZEAL_IOURING_READER_H
#define AWZEAL_IOURING_READER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Linkage qualifier: strong external linkage when compiled as its own TU,
 * weak external linkage when embedded into awzeal_ple_cache.c so single-TU
 * builds (Makefile / Python ctypes) and multi-TU builds both link cleanly. */
#ifndef AWZEAL_IOURING_API
#  ifdef AWZEAL_IOURING_EMBEDDED
#    if defined(__GNUC__) || defined(__clang__)
#      define AWZEAL_IOURING_API __attribute__((weak))
#    else
#      define AWZEAL_IOURING_API static
#    endif
#  else
#    define AWZEAL_IOURING_API
#  endif
#endif

#define AWZEAL_IOURING_DEFAULT_QD      64u
#define AWZEAL_IOURING_MAX_QD          1024u
#define AWZEAL_IOURING_ALIGN_BYTES     4096u

/* Creation option flags */
#define AWZEAL_IOURING_FLAG_NONE           0u
#define AWZEAL_IOURING_FLAG_DISABLE_URING  (1u << 0) /* force pread() fallback */
#define AWZEAL_IOURING_FLAG_DISABLE_DIRECT (1u << 1) /* force buffered I/O (no O_DIRECT) */
#define AWZEAL_IOURING_FLAG_DONTNEED       (1u << 2) /* POSIX_FADV_DONTNEED when buffered */

/* Single logical read request (arbitrary unaligned file offset, length, and dst). */
typedef struct {
    uint64_t file_off;
    uint32_t length;
    uint32_t _reserved;
    void    *dst;
} AwzealIoReq;

/* Telemetry snapshot for AwzealIoUringReader (96 bytes, no implicit padding). */
typedef struct {
    uint64_t iouring_reads;     /* unique NVMe/kernel reads completed via io_uring */
    uint64_t pread_reads;       /* unique reads completed via pread() fallback */
    uint64_t bytes_requested;   /* total logical bytes delivered to callers (incl. dedup fan-out) */
    uint64_t bytes_disk_read;   /* total aligned bytes issued to the kernel */
    uint64_t dedup_saved;       /* duplicate in-batch requests satisfied via bounce fan-out */
    uint64_t batches_submitted; /* non-empty read_batch() calls completed */
    uint64_t syscalls_enter;    /* raw io_uring_enter syscalls issued */
    uint64_t errors;            /* failed read operations */
    uint32_t odirect_active;    /* 1 if O_DIRECT is active, 0 if buffered fallback */
    uint32_t iouring_active;    /* 1 if raw io_uring ring is active, 0 if pread() fallback */
    uint32_t queue_depth;       /* effective submission queue / bounce slot depth */
    uint32_t bounce_slot_bytes; /* 4 KiB-aligned byte size per bounce slot */
} AwzealIoUringStats;

typedef struct AwzealIoUringReader AwzealIoUringReader;

/* Open `path` directly (trying O_DIRECT first, falling back cleanly to buffered I/O)
 * and initialize raw Linux io_uring rings (falling back cleanly to pread()). */
AWZEAL_IOURING_API AwzealIoUringReader *awzeal_iouring_reader_open(
    const char *path,
    uint32_t    queue_depth,
    uint32_t    max_row_bytes,
    uint32_t    flags
);

/* Create a reader from an already-open file descriptor `fd` without altering `fd`'s
 * file status flags (opens an independent O_DIRECT handle via /proc/self/fd/<fd> on
 * Linux, falling back cleanly to a buffered dup(fd) when O_DIRECT is unsupported). */
AWZEAL_IOURING_API AwzealIoUringReader *awzeal_iouring_reader_create_from_fd(
    int      fd,
    uint32_t queue_depth,
    uint32_t max_row_bytes,
    uint32_t flags
);

/* Destroy reader, unmap io_uring rings, close owned fd(s), and free bounce memory. */
AWZEAL_IOURING_API void awzeal_iouring_reader_destroy(AwzealIoUringReader *r);

/* Execute a batch of `n_reqs` reads with in-batch duplicate (file_off, length)
 * deduplication, 4 KiB O_DIRECT bounce alignment, and QD-pipelined io_uring
 * (or transparent pread() fallback). Returns 0 on success, < 0 on error. */
AWZEAL_IOURING_API int awzeal_iouring_read_batch(
    AwzealIoUringReader *r,
    const AwzealIoReq   *reqs,
    uint32_t             n_reqs
);

/* Copy current reader telemetry into `*out`. */
AWZEAL_IOURING_API void awzeal_iouring_reader_stats(
    const AwzealIoUringReader *r,
    AwzealIoUringStats        *out
);

/* Quick query helpers (useful for ctypes & diagnostics). */
AWZEAL_IOURING_API int awzeal_iouring_is_active(const AwzealIoUringReader *r);
AWZEAL_IOURING_API int awzeal_iouring_is_odirect(const AwzealIoUringReader *r);

/* ── AwzealPleCache Public C ABI (existing + batched/io_uring extensions) ─── */

typedef struct AwzealPleCache AwzealPleCache;

/* Extended PLE cache telemetry (112 bytes, no implicit padding). */
typedef struct {
    uint64_t lru_hits;        /* 4-way set-associative RAM cache hits */
    uint64_t lru_misses;      /* cold misses served via io_uring/O_DIRECT or pread */
    uint64_t iouring_reads;   /* unique NVMe reads completed via raw io_uring */
    uint64_t pread_reads;     /* unique reads completed via pread() fallback */
    uint64_t dedup_saved;     /* in-batch duplicate row reads eliminated */
    uint64_t overflows;       /* pinned-set overflow ring allocations */
    uint64_t evictions;       /* LRU victim evictions */
    uint64_t fadvise_drops;   /* periodic POSIX_FADV_DONTNEED drops (buffered mode) */
    uint64_t ram_bytes;       /* total RAM occupied by cache table + metadata */
    uint64_t bytes_disk_read; /* total aligned bytes read from storage */
    uint32_t odirect_active;  /* 1 if O_DIRECT is active underneath LRU cache */
    uint32_t iouring_active;  /* 1 if raw io_uring is active underneath LRU cache */
    uint32_t capacity_slots;  /* main 4-way associative cache slots */
    uint32_t queue_depth;     /* effective io_uring queue depth (default 64) */
} AwzealPleCacheIoStats;

AwzealPleCache *ple_cache_create(
    int      fd,
    int      dup_fd,
    uint64_t ple_file_off,
    uint64_t ple_nbytes,
    uint32_t row_bytes,
    uint64_t cache_bytes,
    uint32_t pin_window,
    uint64_t dontneed_every
);

AwzealPleCache *ple_cache_create_ex(
    int      fd,
    int      dup_fd,
    uint64_t ple_file_off,
    uint64_t ple_nbytes,
    uint32_t row_bytes,
    uint64_t cache_bytes,
    uint32_t pin_window,
    uint64_t dontneed_every,
    uint32_t queue_depth,
    uint32_t io_flags
);

void     ple_cache_destroy(AwzealPleCache *c);
void    *ple_cache_data_ptr(AwzealPleCache *c);
uint32_t ple_cache_total_slots(AwzealPleCache *c);
int      ple_cache_remap(AwzealPleCache *c, const int32_t *raw_ids, int n, int32_t *out_slots);

void ple_cache_stats(
    AwzealPleCache *c,
    uint64_t       *hits,
    uint64_t       *misses,
    uint64_t       *overflows,
    uint64_t       *evictions,
    uint64_t       *fadvise_drops,
    uint64_t       *ram_bytes,
    uint32_t       *capacity_slots
);

/* Batched PLE gather through 4-way LRU RAM cache + raw io_uring/O_DIRECT miss engine.
 * - `out_rows` (optional): destination buffer receiving `n` rows spaced by `out_stride`
 *   (or tightly packed `row_bytes` when `out_stride == 0`).
 * - `out_slots` (optional): receives remapped cache slot index for each row (may alias `raw_ids`).
 * Returns 0 on success, < 0 on error. */
int awzeal_ple_cache_get_batch(
    AwzealPleCache *c,
    const int32_t  *raw_ids,
    int             n,
    void           *out_rows,
    uint32_t        out_stride,
    int32_t        *out_slots
);

/* Copy combined LRU + io_uring/O_DIRECT + dedup stats into `*out`. */
void awzeal_ple_cache_io_stats(AwzealPleCache *c, AwzealPleCacheIoStats *out);

#ifdef __cplusplus
}
#endif

#endif /* AWZEAL_IOURING_READER_H */
