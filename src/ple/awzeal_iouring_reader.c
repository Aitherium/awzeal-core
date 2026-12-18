/* awzeal_iouring_reader.c — Pure C11 zero-liburing raw-syscall io_uring + O_DIRECT
 * 4 KiB bounce-slot batch reader with in-batch duplicate row deduplication and
 * transparent pread() fallback.
 *
 * Design highlights:
 *   1. ZERO liburing dependency: talks directly to the Linux kernel via raw
 *      `syscall(__NR_io_uring_setup / __NR_io_uring_enter)` + `<linux/io_uring.h>`
 *      mmap SQ/CQ rings (supporting both IORING_FEAT_SINGLE_MMAP and split rings).
 *   2. `O_DIRECT` + `posix_memalign(4096)` 4 KiB-aligned bounce buffers handling
 *      arbitrary unaligned file offsets, arbitrary unaligned lengths (including
 *      multi-page and EOF-straddling rows), and arbitrary user dst pointers with
 *      ZERO OS page-cache pollution.
 *   3. QD=64 (configurable up to 1024) pipelined submission & completion: batches
 *      <= QD finish in a single `io_uring_enter` syscall; larger batches stay
 *      pipelined at full QD.
 *   4. O(N) zero-malloc-steady-state in-batch deduplication on `(file_off, length)`:
 *      repeated token/row IDs issue only ONE NVMe read and fan out from the bounce
 *      slot via `memcpy`.
 *   5. Automatic transparent fallback:
 *      - If `io_uring_setup` or `io_uring_enter` fails (`ENOSYS`, `EPERM`, `EACCES`,
 *        `ENOMEM`, or non-Linux), transparently falls back to `pread()`.
 *      - If `O_DIRECT` fails on `open()` or the startup 4 KiB read probe (`EINVAL`
 *        on tmpfs/FUSE/unsupported FS), transparently falls back to buffered I/O +
 *        `POSIX_FADV_RANDOM`.
 */
#ifndef _GNU_SOURCE
#  define _GNU_SOURCE
#endif
#ifndef _FILE_OFFSET_BITS
#  define _FILE_OFFSET_BITS 64
#endif

#include "awzeal_iouring_reader.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__linux__)
#  if defined(__has_include)
#    if __has_include(<linux/io_uring.h>)
#      include <linux/io_uring.h>
#      include <sys/mman.h>
#      include <sys/syscall.h>
#      if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter)
#        define AWZEAL_HAS_IO_URING 1
#      endif
#    endif
#  endif
#endif
#ifndef AWZEAL_HAS_IO_URING
#  define AWZEAL_HAS_IO_URING 0
#endif

#ifdef O_DIRECT
#  define AWZEAL_HAS_ODIRECT 1
#else
#  define AWZEAL_HAS_ODIRECT 0
#endif

/* Maximum single aligned read length safe for io_uring_sqe.len (uint32_t) */
#define AWZEAL_IOURING_MAX_READ_LEN 0x7FFFF000u

typedef struct {
    uint64_t file_off;   /* original unaligned offset */
    uint64_t read_off;   /* 4 KiB-aligned offset (when O_DIRECT) or file_off */
    uint32_t length;     /* original logical byte length */
    uint32_t read_len;   /* 4 KiB-aligned read span (when O_DIRECT) or length */
    uint32_t head_pad;   /* file_off - read_off */
    uint32_t first_req;  /* head index into caller's reqs[] */
    uint32_t last_req;   /* tail index into caller's reqs[] */
} AwzealUniqueJob;

struct AwzealIoUringReader {
    int       io_fd;
    int       owns_fd;
    int       odirect_active;
    int       iouring_active;
    uint32_t  flags;
    uint32_t  queue_depth;
    uint32_t  bounce_slot_bytes;
    uint8_t  *bounce_buf; /* 4 KiB-aligned: queue_depth * bounce_slot_bytes */

#if AWZEAL_HAS_IO_URING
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
    uint32_t            *slot_to_job; /* [queue_depth] maps bounce tag -> unique_jobs index */
#endif

    /* Reusable scratch buffers for zero-malloc steady-state deduplication */
    AwzealUniqueJob *unique_jobs;
    uint32_t         unique_cap;
    uint32_t        *next_dup;
    uint32_t         next_dup_cap;
    uint32_t        *ht_slots;
    uint32_t         ht_cap;

    AwzealIoUringStats stats;
};

/* ── Internal helpers ──────────────────────────────────────────────────────── */

static inline uint32_t awzeal_iour_align_up_u32(uint32_t v, uint32_t align) {
    uint32_t mask = align - 1u;
    if (v > UINT32_MAX - mask) return UINT32_MAX & ~mask;
    return (v + mask) & ~mask;
}

static inline uint64_t awzeal_iour_align_up_u64(uint64_t v, uint64_t align) {
    uint64_t mask = align - 1u;
    return (v + mask) & ~mask;
}

static inline uint32_t awzeal_iour_next_pow2_u32(uint32_t v) {
    if (v <= 1u) return 1u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static inline uint64_t awzeal_iour_hash_key(uint64_t off, uint32_t len) {
    uint64_t x = off ^ ((uint64_t)len * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

static int awzeal_iour_env_enabled(const char *name, int default_val) {
    const char *v = getenv(name);
    if (!v || !v[0]) return default_val;
    if (strcmp(v, "0") == 0 || strcmp(v, "false") == 0 || strcmp(v, "FALSE") == 0 ||
        strcmp(v, "off") == 0 || strcmp(v, "OFF") == 0 || strcmp(v, "no") == 0 ||
        strcmp(v, "NO") == 0) {
        return 0;
    }
    return 1;
}

static int awzeal_iour_alloc_bounce(AwzealIoUringReader *r, uint32_t slot_bytes) {
    uint32_t aligned_slot = awzeal_iour_align_up_u32(
        slot_bytes < (2u * AWZEAL_IOURING_ALIGN_BYTES)
            ? (2u * AWZEAL_IOURING_ALIGN_BYTES)
            : slot_bytes,
        AWZEAL_IOURING_ALIGN_BYTES
    );
    size_t total = (size_t)r->queue_depth * (size_t)aligned_slot;
    void *buf = NULL;
    if (posix_memalign(&buf, AWZEAL_IOURING_ALIGN_BYTES, total) != 0 || !buf) {
        return -1;
    }
    free(r->bounce_buf);
    r->bounce_buf        = (uint8_t *)buf;
    r->bounce_slot_bytes = aligned_slot;
    r->stats.bounce_slot_bytes = aligned_slot;
    return 0;
}

/* Read at least `need` bytes using aligned `read_len` span (O_DIRECT EOF-safe).
 * Returns bytes read (>= need) on success, or -1 (with errno set) on error/short EOF. */
static ssize_t awzeal_iour_pread_min(int fd, uint8_t *buf, uint32_t read_len,
                                     uint32_t need, uint64_t read_off) {
    uint32_t done = 0;
    while (done < need) {
        ssize_t got = pread(fd, buf + done, (size_t)(read_len - done),
                            (off_t)(read_off + (uint64_t)done));
        if (got < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (got == 0) {
            errno = EIO;
            return -1;
        }
        done += (uint32_t)got;
    }
    return (ssize_t)done;
}

/* Verify that an O_DIRECT fd actually supports 4 KiB aligned reads on this FS. */
static int awzeal_iour_probe_odirect(int fd, uint8_t *aligned_4k_buf) {
    struct stat st;
    if (fstat(fd, &st) != 0) return 0;
    if (!S_ISREG(st.st_mode)) return 0;
    if (st.st_size == 0) return 1;

    for (;;) {
        ssize_t got = pread(fd, aligned_4k_buf, AWZEAL_IOURING_ALIGN_BYTES, 0);
        if (got < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        return (got > 0) ? 1 : 0;
    }
}

static void awzeal_iour_apply_fadv_random(int fd) {
#ifdef POSIX_FADV_RANDOM
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#elif defined(F_RDAHEAD)
    (void)fcntl(fd, F_RDAHEAD, 0);
#else
    (void)fd;
#endif
}

/* Attempt runtime downgrade from O_DIRECT to buffered fd on unexpected EINVAL.
 * Uses dup2() when possible so r->io_fd retains the exact same fd number for
 * any SQEs already queued in the ring. */
static int awzeal_iour_downgrade_to_buffered(AwzealIoUringReader *r) {
    if (!r || !r->odirect_active) return 0;
#if defined(__linux__)
    char proc_path[64];
    snprintf(proc_path, sizeof(proc_path), "/proc/self/fd/%d", r->io_fd);
    int bfd = open(proc_path, O_RDONLY | O_CLOEXEC);
    if (bfd >= 0) {
        if (r->owns_fd && dup2(bfd, r->io_fd) >= 0) {
            close(bfd);
        } else {
            if (r->owns_fd) close(r->io_fd);
            r->io_fd = bfd;
            r->owns_fd = 1;
        }
        r->odirect_active = 0;
        r->stats.odirect_active = 0;
        awzeal_iour_apply_fadv_random(r->io_fd);
        return 1;
    }
#endif
    /* Last resort: clear O_DIRECT flag on our owned fd */
#if AWZEAL_HAS_ODIRECT
    int fl = fcntl(r->io_fd, F_GETFL);
    if (fl >= 0 && (fl & O_DIRECT)) {
        if (fcntl(r->io_fd, F_SETFL, fl & ~O_DIRECT) == 0) {
            r->odirect_active = 0;
            r->stats.odirect_active = 0;
            awzeal_iour_apply_fadv_random(r->io_fd);
            return 1;
        }
    }
#endif
    return 0;
}

#if AWZEAL_HAS_IO_URING
static void awzeal_iour_teardown_ring(AwzealIoUringReader *r) {
    if (r->sqes && r->sqes != MAP_FAILED) {
        munmap(r->sqes, r->sqes_size);
        r->sqes = NULL;
    }
    if (r->cq_ptr && r->cq_ptr != MAP_FAILED && r->cq_ptr != r->sq_ptr) {
        munmap(r->cq_ptr, r->cq_size);
    }
    r->cq_ptr = NULL;
    if (r->sq_ptr && r->sq_ptr != MAP_FAILED) {
        munmap(r->sq_ptr, r->sq_size);
        r->sq_ptr = NULL;
    }
    if (r->ring_fd >= 0) {
        close(r->ring_fd);
        r->ring_fd = -1;
    }
    free(r->slot_to_job);
    r->slot_to_job = NULL;
    r->iouring_active = 0;
    r->stats.iouring_active = 0;
}

static int awzeal_iour_init_ring(AwzealIoUringReader *r, uint32_t qd) {
    struct io_uring_params p;
    memset(&p, 0, sizeof(p));

    int rfd = (int)syscall(__NR_io_uring_setup, (unsigned)qd, &p);
    if (rfd < 0) {
        /* ENOSYS / EPERM / EACCES / ENOMEM -> transparent pread() fallback */
        return 0;
    }
    if (p.sq_entries == 0 || p.cq_entries == 0) {
        close(rfd);
        return 0;
    }

    size_t sq_size = (size_t)p.sq_off.array + (size_t)p.sq_entries * sizeof(uint32_t);
    size_t cq_size = (size_t)p.cq_off.cqes + (size_t)p.cq_entries * sizeof(struct io_uring_cqe);
    if (p.features & IORING_FEAT_SINGLE_MMAP) {
        if (cq_size > sq_size) sq_size = cq_size;
        cq_size = sq_size;
    }

    void *sq_ptr = mmap(NULL, sq_size, PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQ_RING);
    if (sq_ptr == MAP_FAILED) {
        close(rfd);
        return 0;
    }

    void *cq_ptr = (p.features & IORING_FEAT_SINGLE_MMAP)
        ? sq_ptr
        : mmap(NULL, cq_size, PROT_READ | PROT_WRITE,
               MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_CQ_RING);
    if (cq_ptr == MAP_FAILED) {
        munmap(sq_ptr, sq_size);
        close(rfd);
        return 0;
    }

    size_t sqes_size = (size_t)p.sq_entries * sizeof(struct io_uring_sqe);
    struct io_uring_sqe *sqes = (struct io_uring_sqe *)mmap(
        NULL, sqes_size, PROT_READ | PROT_WRITE,
        MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES
    );
    if (sqes == MAP_FAILED) {
        if (cq_ptr != sq_ptr) munmap(cq_ptr, cq_size);
        munmap(sq_ptr, sq_size);
        close(rfd);
        return 0;
    }

    /* Probe zero-work io_uring_enter to catch seccomp/container policies that
     * permit io_uring_setup but deny io_uring_enter. */
    long enter_probe;
    do {
        enter_probe = syscall(__NR_io_uring_enter, rfd, 0u, 0u, 0u, NULL, 0u);
    } while (enter_probe < 0 && errno == EINTR);
    if (enter_probe < 0) {
        munmap(sqes, sqes_size);
        if (cq_ptr != sq_ptr) munmap(cq_ptr, cq_size);
        munmap(sq_ptr, sq_size);
        close(rfd);
        return 0;
    }

    uint32_t eff_qd = (p.sq_entries < qd) ? p.sq_entries : qd;
    uint32_t *slot_to_job = (uint32_t *)calloc(eff_qd, sizeof(uint32_t));
    if (!slot_to_job) {
        munmap(sqes, sqes_size);
        if (cq_ptr != sq_ptr) munmap(cq_ptr, cq_size);
        munmap(sq_ptr, sq_size);
        close(rfd);
        return 0;
    }

    r->ring_fd        = rfd;
    r->sq_ptr         = sq_ptr;
    r->cq_ptr         = cq_ptr;
    r->sqes           = sqes;
    r->sq_size        = sq_size;
    r->cq_size        = cq_size;
    r->sqes_size      = sqes_size;
    r->sq_tail        = (uint32_t *)((uint8_t *)sq_ptr + p.sq_off.tail);
    r->sq_mask        = (uint32_t *)((uint8_t *)sq_ptr + p.sq_off.ring_mask);
    r->sq_array       = (uint32_t *)((uint8_t *)sq_ptr + p.sq_off.array);
    r->cq_head        = (uint32_t *)((uint8_t *)cq_ptr + p.cq_off.head);
    r->cq_tail        = (uint32_t *)((uint8_t *)cq_ptr + p.cq_off.tail);
    r->cq_mask        = (uint32_t *)((uint8_t *)cq_ptr + p.cq_off.ring_mask);
    r->cqes           = (struct io_uring_cqe *)((uint8_t *)cq_ptr + p.cq_off.cqes);
    r->sq_entries     = p.sq_entries;
    r->sq_shadow_tail = *r->sq_tail;
    r->slot_to_job    = slot_to_job;
    r->queue_depth    = eff_qd;
    r->iouring_active = 1;
    r->stats.iouring_active = 1;
    r->stats.queue_depth    = eff_qd;
    return 1;
}
#endif

static AwzealIoUringReader *awzeal_iour_finish_init(
    int      io_fd,
    int      owns_fd,
    int      odirect_active,
    uint32_t queue_depth,
    uint32_t max_row_bytes,
    uint32_t flags
) {
    AwzealIoUringReader *r = (AwzealIoUringReader *)calloc(1, sizeof(AwzealIoUringReader));
    if (!r) {
        if (owns_fd && io_fd >= 0) close(io_fd);
        return NULL;
    }

    uint32_t qd = (queue_depth == 0) ? AWZEAL_IOURING_DEFAULT_QD : queue_depth;
    if (qd > AWZEAL_IOURING_MAX_QD) qd = AWZEAL_IOURING_MAX_QD;
    qd = awzeal_iour_next_pow2_u32(qd);

    r->io_fd          = io_fd;
    r->owns_fd        = owns_fd;
    r->odirect_active = odirect_active ? 1 : 0;
    r->flags          = flags;
    r->queue_depth    = qd;
#if AWZEAL_HAS_IO_URING
    r->ring_fd        = -1;
#endif
    r->stats.odirect_active = (uint32_t)r->odirect_active;
    r->stats.queue_depth    = qd;

    /* Compute initial bounce slot size: >= 8 KiB so any <=4 KiB row at an
     * arbitrary unaligned offset spanning two pages fits with zero reallocation. */
    uint32_t min_slot = max_row_bytes + AWZEAL_IOURING_ALIGN_BYTES;
    if (min_slot < 2u * AWZEAL_IOURING_ALIGN_BYTES) {
        min_slot = 2u * AWZEAL_IOURING_ALIGN_BYTES;
    }

#if AWZEAL_HAS_IO_URING
    int want_uring = ((flags & AWZEAL_IOURING_FLAG_DISABLE_URING) == 0u) &&
                     awzeal_iour_env_enabled("AWZEAL_PLE_IOURING", 1);
    if (want_uring) {
        (void)awzeal_iour_init_ring(r, qd);
    }
#endif

    if (awzeal_iour_alloc_bounce(r, min_slot) != 0) {
        awzeal_iouring_reader_destroy(r);
        return NULL;
    }

    if (!r->odirect_active) {
        awzeal_iour_apply_fadv_random(r->io_fd);
    }
    return r;
}

/* ── Public Constructors / Destructor ─────────────────────────────────────── */

AWZEAL_IOURING_API AwzealIoUringReader *awzeal_iouring_reader_open(
    const char *path,
    uint32_t    queue_depth,
    uint32_t    max_row_bytes,
    uint32_t    flags
) {
    if (!path || !path[0]) return NULL;

    int want_direct = ((flags & AWZEAL_IOURING_FLAG_DISABLE_DIRECT) == 0u) &&
                      awzeal_iour_env_enabled("AWZEAL_PLE_ODIRECT", 1);
    int fd = -1;
    int odirect_ok = 0;

#if AWZEAL_HAS_ODIRECT
    if (want_direct) {
        fd = open(path, O_RDONLY | O_CLOEXEC | O_DIRECT);
        if (fd >= 0) {
            void *probe_buf = NULL;
            if (posix_memalign(&probe_buf, AWZEAL_IOURING_ALIGN_BYTES,
                               AWZEAL_IOURING_ALIGN_BYTES) == 0 && probe_buf) {
                odirect_ok = awzeal_iour_probe_odirect(fd, (uint8_t *)probe_buf);
                free(probe_buf);
            }
            if (!odirect_ok) {
                close(fd);
                fd = -1;
            }
        }
    }
#else
    (void)want_direct;
#endif

    if (fd < 0) {
        fd = open(path, O_RDONLY | O_CLOEXEC);
        if (fd < 0) return NULL;
        odirect_ok = 0;
    }

    return awzeal_iour_finish_init(fd, 1, odirect_ok, queue_depth, max_row_bytes, flags);
}

AWZEAL_IOURING_API AwzealIoUringReader *awzeal_iouring_reader_create_from_fd(
    int      fd,
    uint32_t queue_depth,
    uint32_t max_row_bytes,
    uint32_t flags
) {
    if (fd < 0) return NULL;

    int want_direct = ((flags & AWZEAL_IOURING_FLAG_DISABLE_DIRECT) == 0u) &&
                      awzeal_iour_env_enabled("AWZEAL_PLE_ODIRECT", 1);
    int io_fd = -1;
    int odirect_ok = 0;

#if AWZEAL_HAS_ODIRECT
    if (want_direct) {
        void *probe_buf = NULL;
        if (posix_memalign(&probe_buf, AWZEAL_IOURING_ALIGN_BYTES,
                           AWZEAL_IOURING_ALIGN_BYTES) == 0 && probe_buf) {
#if defined(__linux__)
            /* Open an independent open file description via /proc/self/fd/<fd>
             * so O_DIRECT does NOT mutate the caller's original buffered fd. */
            char proc_path[64];
            snprintf(proc_path, sizeof(proc_path), "/proc/self/fd/%d", fd);
            int dfd = open(proc_path, O_RDONLY | O_CLOEXEC | O_DIRECT);
            if (dfd >= 0) {
                if (awzeal_iour_probe_odirect(dfd, (uint8_t *)probe_buf)) {
                    io_fd = dfd;
                    odirect_ok = 1;
                } else {
                    close(dfd);
                }
            }
#endif
            /* If /proc/self/fd failed but caller already opened fd with O_DIRECT, reuse it. */
            if (io_fd < 0) {
                int fl = fcntl(fd, F_GETFL);
                if (fl >= 0 && (fl & O_DIRECT)) {
                    int duped = dup(fd);
                    if (duped >= 0) {
                        if (awzeal_iour_probe_odirect(duped, (uint8_t *)probe_buf)) {
                            io_fd = duped;
                            odirect_ok = 1;
                        } else {
                            close(duped);
                        }
                    }
                }
            }
            free(probe_buf);
        }
    }
#else
    (void)want_direct;
#endif

    if (io_fd < 0) {
#if defined(__linux__)
        /* Prefer an independent buffered fd if available so fadvise stays isolated. */
        char proc_path[64];
        snprintf(proc_path, sizeof(proc_path), "/proc/self/fd/%d", fd);
        io_fd = open(proc_path, O_RDONLY | O_CLOEXEC);
#endif
        if (io_fd < 0) {
            io_fd = dup(fd);
            if (io_fd < 0) return NULL;
        }
        odirect_ok = 0;
    }

    return awzeal_iour_finish_init(io_fd, 1, odirect_ok, queue_depth, max_row_bytes, flags);
}

AWZEAL_IOURING_API void awzeal_iouring_reader_destroy(AwzealIoUringReader *r) {
    if (!r) return;
#if AWZEAL_HAS_IO_URING
    awzeal_iour_teardown_ring(r);
#endif
    if (r->owns_fd && r->io_fd >= 0) {
        close(r->io_fd);
        r->io_fd = -1;
    }
    free(r->bounce_buf);
    free(r->unique_jobs);
    free(r->next_dup);
    free(r->ht_slots);
    free(r);
}

/* ── Batch Execution Engine ───────────────────────────────────────────────── */

static int awzeal_iour_ensure_scratch(AwzealIoUringReader *r, uint32_t n_reqs) {
    if (n_reqs > r->unique_cap) {
        uint32_t ncap = (n_reqs < 64u) ? 64u : n_reqs;
        AwzealUniqueJob *nj = (AwzealUniqueJob *)realloc(
            r->unique_jobs, (size_t)ncap * sizeof(AwzealUniqueJob)
        );
        if (!nj) return -1;
        r->unique_jobs = nj;
        r->unique_cap  = ncap;
    }
    if (n_reqs > r->next_dup_cap) {
        uint32_t ncap = (n_reqs < 64u) ? 64u : n_reqs;
        uint32_t *nd = (uint32_t *)realloc(r->next_dup, (size_t)ncap * sizeof(uint32_t));
        if (!nd) return -1;
        r->next_dup     = nd;
        r->next_dup_cap = ncap;
    }
    uint32_t need_ht = awzeal_iour_next_pow2_u32(n_reqs < 16u ? 32u : (n_reqs * 2u));
    if (need_ht > r->ht_cap) {
        uint32_t *nht = (uint32_t *)realloc(r->ht_slots, (size_t)need_ht * sizeof(uint32_t));
        if (!nht) return -1;
        r->ht_slots = nht;
        r->ht_cap   = need_ht;
    }
    return 0;
}

static inline void awzeal_iour_fanout_job(
    const AwzealIoUringReader *r,
    const AwzealUniqueJob     *job,
    const AwzealIoReq         *reqs,
    const uint8_t             *bounce_slot
) {
    const uint8_t *payload = bounce_slot + job->head_pad;
    void *first_dst = reqs[job->first_req].dst;
    memcpy(first_dst, payload, job->length);

    uint32_t ri = r->next_dup[job->first_req];
    while (ri != UINT32_MAX) {
        void *dst = reqs[ri].dst;
        if (dst != first_dst) {
            memcpy(dst, payload, job->length);
        }
        ri = r->next_dup[ri];
    }
}

static int awzeal_iour_exec_pread(
    AwzealIoUringReader *r,
    const AwzealIoReq   *reqs,
    uint32_t             n_unique
) {
    uint8_t *slot = r->bounce_buf;
    for (uint32_t u = 0; u < n_unique; u++) {
        AwzealUniqueJob *job = &r->unique_jobs[u];
        uint32_t need = job->head_pad + job->length;
        ssize_t got = awzeal_iour_pread_min(
            r->io_fd, slot, job->read_len, need, job->read_off
        );
        if (got < 0 && errno == EINVAL && r->odirect_active) {
            if (awzeal_iour_downgrade_to_buffered(r)) {
                job->read_off = job->file_off;
                job->read_len = job->length;
                job->head_pad = 0;
                need = job->length;
                got = awzeal_iour_pread_min(
                    r->io_fd, slot, job->read_len, need, job->read_off
                );
            }
        }
        if (got < 0) {
            r->stats.errors++;
            return -1;
        }
        awzeal_iour_fanout_job(r, job, reqs, slot);
        r->stats.pread_reads++;
        r->stats.bytes_disk_read += (uint64_t)job->read_len;

#ifdef POSIX_FADV_DONTNEED
        if (!r->odirect_active && (r->flags & AWZEAL_IOURING_FLAG_DONTNEED)) {
            (void)posix_fadvise(r->io_fd, (off_t)job->read_off,
                                (off_t)job->read_len, POSIX_FADV_DONTNEED);
        }
#endif
    }
    return 0;
}

#if AWZEAL_HAS_IO_URING
static void awzeal_iour_submit_sqe(
    AwzealIoUringReader *r,
    uint32_t             tag,
    uint32_t             job_idx
) {
    const AwzealUniqueJob *job = &r->unique_jobs[job_idx];
    uint8_t *slot = r->bounce_buf + (size_t)tag * (size_t)r->bounce_slot_bytes;
    uint32_t idx = r->sq_shadow_tail & *r->sq_mask;
    struct io_uring_sqe *sqe = &r->sqes[idx];

    memset(sqe, 0, sizeof(*sqe));
    sqe->opcode    = IORING_OP_READ;
    sqe->fd        = r->io_fd;
    sqe->off       = job->read_off;
    sqe->addr      = (uint64_t)(uintptr_t)slot;
    sqe->len       = job->read_len;
    sqe->user_data = (uint64_t)tag;

    r->sq_array[idx] = idx;
    r->sq_shadow_tail++;
    r->slot_to_job[tag] = job_idx;
}

static void awzeal_iour_drain_inflight(
    AwzealIoUringReader *r,
    uint32_t             to_submit,
    uint32_t             in_flight
) {
    while (in_flight > 0) {
        uint32_t head  = *r->cq_head;
        uint32_t ctail = __atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE);
        if (head != ctail) {
            __atomic_store_n(r->cq_head, head + 1u, __ATOMIC_RELEASE);
            in_flight--;
            continue;
        }
        if (to_submit > 0) {
            __atomic_store_n(r->sq_tail, r->sq_shadow_tail, __ATOMIC_RELEASE);
        }
        long rc = syscall(__NR_io_uring_enter, r->ring_fd, to_submit, 1u,
                          IORING_ENTER_GETEVENTS, NULL, 0u);
        if (rc < 0) {
            if (errno == EINTR) continue;
            return;
        }
        r->stats.syscalls_enter++;
        if ((uint32_t)rc <= to_submit) {
            to_submit -= (uint32_t)rc;
        } else {
            to_submit = 0;
        }
    }
}

static int awzeal_iour_exec_uring(
    AwzealIoUringReader *r,
    const AwzealIoReq   *reqs,
    uint32_t             n_unique
) {
    const uint32_t cap = r->queue_depth;
    uint32_t next_job  = 0;
    uint32_t completed = 0;
    uint32_t to_submit = 0;
    uint32_t in_flight = 0;

    /* Fill initial pipeline up to QD (e.g. 64 concurrent NVMe reads). */
    uint32_t init_n = (n_unique < cap) ? n_unique : cap;
    for (uint32_t tag = 0; tag < init_n; tag++) {
        awzeal_iour_submit_sqe(r, tag, next_job++);
        to_submit++;
        in_flight++;
    }

    int batch_err = 0;
    int downgraded_in_batch = 0;
    while (completed < n_unique) {
        /* Publish any newly filled SQEs and enter the kernel when we either
         * have pending submissions or zero ready CQEs. */
        uint32_t head  = *r->cq_head;
        uint32_t ctail = __atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE);
        if (to_submit > 0 || head == ctail) {
            if (to_submit > 0) {
                __atomic_store_n(r->sq_tail, r->sq_shadow_tail, __ATOMIC_RELEASE);
            }
            /* When all unique jobs are already queued, wait for all remaining
             * in-flight completions so batches <= QD finish in ONE syscall. */
            uint32_t min_wait = (next_job == n_unique && !batch_err) ? in_flight : 1u;
            if (head != ctail && to_submit > 0) {
                /* Some CQEs are already ready; submit new SQEs without blocking. */
                min_wait = 0u;
            }
            unsigned enter_flags = (min_wait > 0u) ? IORING_ENTER_GETEVENTS : 0u;
            long rc = syscall(__NR_io_uring_enter, r->ring_fd, to_submit,
                              min_wait, enter_flags, NULL, 0u);
            if (rc < 0) {
                if (errno == EINTR) continue;
                r->stats.errors++;
                awzeal_iour_drain_inflight(r, to_submit, in_flight);
                return -1;
            }
            r->stats.syscalls_enter++;
            if ((uint32_t)rc <= to_submit) {
                to_submit -= (uint32_t)rc;
            } else {
                to_submit = 0;
            }
        }

        /* Drain every ready CQE and immediately pipeline freed bounce slots. */
        head  = *r->cq_head;
        ctail = __atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE);
        while (head != ctail) {
            const struct io_uring_cqe *cqe = &r->cqes[head & *r->cq_mask];
            uint32_t tag = (uint32_t)cqe->user_data;
            int32_t  res = cqe->res;
            head++;
            __atomic_store_n(r->cq_head, head, __ATOMIC_RELEASE);
            in_flight--;
            completed++;

            if (batch_err == 0) {
                uint32_t job_idx = r->slot_to_job[tag];
                AwzealUniqueJob *job = &r->unique_jobs[job_idx];
                uint8_t *slot = r->bounce_buf + (size_t)tag * (size_t)r->bounce_slot_bytes;
                uint32_t need = job->head_pad + job->length;

                int job_ok = 0;
                if (res >= 0 && (uint32_t)res >= need) {
                    job_ok = 1;
                    r->stats.iouring_reads++;
                    r->stats.bytes_disk_read += (uint64_t)job->read_len;
                } else if (res == -EINVAL &&
                           (downgraded_in_batch ||
                            (r->odirect_active && awzeal_iour_downgrade_to_buffered(r)))) {
                    /* Dynamic fallback if FS unexpectedly rejected O_DIRECT mid-run. */
                    downgraded_in_batch = 1;
                    job->read_off = job->file_off;
                    job->read_len = job->length;
                    job->head_pad = 0;
                    if (awzeal_iour_pread_min(r->io_fd, slot, job->length,
                                              job->length, job->file_off) >= 0) {
                        job_ok = 1;
                        r->stats.pread_reads++;
                        r->stats.bytes_disk_read += (uint64_t)job->length;
                    }
                } else if (res > 0 && (uint32_t)res < need) {
                    /* Complete short read tail via pread (or fail on real EOF). */
                    uint32_t got = (uint32_t)res;
                    if (awzeal_iour_pread_min(
                            r->io_fd, slot + got, job->read_len - got,
                            need - got, job->read_off + (uint64_t)got) >= 0) {
                        job_ok = 1;
                        r->stats.iouring_reads++;
                        r->stats.bytes_disk_read += (uint64_t)job->read_len;
                    }
                }

                if (job_ok) {
                    awzeal_iour_fanout_job(r, job, reqs, slot);
#ifdef POSIX_FADV_DONTNEED
                    if (!r->odirect_active && (r->flags & AWZEAL_IOURING_FLAG_DONTNEED)) {
                        (void)posix_fadvise(r->io_fd, (off_t)job->read_off,
                                            (off_t)job->read_len, POSIX_FADV_DONTNEED);
                    }
#endif
                } else {
                    r->stats.errors++;
                    batch_err = -1;
                }
            }

            if (batch_err == 0 && next_job < n_unique) {
                awzeal_iour_submit_sqe(r, tag, next_job++);
                to_submit++;
                in_flight++;
            }
        }

        if (batch_err != 0) {
            if (in_flight > 0) {
                awzeal_iour_drain_inflight(r, to_submit, in_flight);
            }
            return -1;
        }
    }
    return 0;
}
#endif

AWZEAL_IOURING_API int awzeal_iouring_read_batch(
    AwzealIoUringReader *r,
    const AwzealIoReq   *reqs,
    uint32_t             n_reqs
) {
    if (!r) return -1;
    if (n_reqs == 0) return 0;
    if (!reqs) return -1;

    if (awzeal_iour_ensure_scratch(r, n_reqs) != 0) {
        r->stats.errors++;
        return -1;
    }

    /* Size hash table to next pow2 >= max(32, 2 * n_reqs) and clear active slice. */
    uint32_t ht_n = awzeal_iour_next_pow2_u32(n_reqs < 16u ? 32u : (n_reqs * 2u));
    uint32_t ht_mask = ht_n - 1u;
    memset(r->ht_slots, 0xFF, (size_t)ht_n * sizeof(uint32_t));

    const uint64_t align_mask = (uint64_t)(AWZEAL_IOURING_ALIGN_BYTES - 1u);
    uint32_t n_unique = 0;
    uint32_t dedup_in_batch = 0;
    uint32_t max_read_len = 0;
    uint64_t logical_bytes = 0;

    for (uint32_t i = 0; i < n_reqs; i++) {
        uint32_t len = reqs[i].length;
        if (len == 0) continue;
        if (!reqs[i].dst || len > AWZEAL_IOURING_MAX_READ_LEN) {
            r->stats.errors++;
            return -1;
        }

        uint64_t off = reqs[i].file_off;
        logical_bytes += (uint64_t)len;

        /* In-batch dedup lookup on (file_off, length) */
        uint32_t slot = (uint32_t)awzeal_iour_hash_key(off, len) & ht_mask;
        uint32_t found = UINT32_MAX;
        for (;;) {
            uint32_t existing = r->ht_slots[slot];
            if (existing == UINT32_MAX) break;
            if (r->unique_jobs[existing].file_off == off &&
                r->unique_jobs[existing].length == len) {
                found = existing;
                break;
            }
            slot = (slot + 1u) & ht_mask;
        }

        if (found != UINT32_MAX) {
            AwzealUniqueJob *uj = &r->unique_jobs[found];
            r->next_dup[uj->last_req] = i;
            r->next_dup[i] = UINT32_MAX;
            uj->last_req = i;
            dedup_in_batch++;
            continue;
        }

        uint64_t read_off;
        uint64_t read_len64;
        uint32_t head_pad;
        if (r->odirect_active) {
            read_off = off & ~align_mask;
            head_pad = (uint32_t)(off - read_off);
            uint64_t aligned_end = awzeal_iour_align_up_u64(
                off + (uint64_t)len, AWZEAL_IOURING_ALIGN_BYTES
            );
            read_len64 = aligned_end - read_off;
        } else {
            read_off   = off;
            head_pad   = 0u;
            read_len64 = (uint64_t)len;
        }
        if (read_len64 > AWZEAL_IOURING_MAX_READ_LEN) {
            r->stats.errors++;
            return -1;
        }
        uint32_t read_len = (uint32_t)read_len64;
        if (read_len > max_read_len) max_read_len = read_len;

        uint32_t uidx = n_unique++;
        AwzealUniqueJob *uj = &r->unique_jobs[uidx];
        uj->file_off  = off;
        uj->read_off  = read_off;
        uj->length    = len;
        uj->read_len  = read_len;
        uj->head_pad  = head_pad;
        uj->first_req = i;
        uj->last_req  = i;
        r->next_dup[i]  = UINT32_MAX;
        r->ht_slots[slot] = uidx;
    }

    if (n_unique == 0) return 0;

    /* Grow 4 KiB-aligned bounce slots transparently if an oversized row arrives. */
    if (max_read_len > r->bounce_slot_bytes) {
        if (awzeal_iour_alloc_bounce(r, max_read_len) != 0) {
            r->stats.errors++;
            return -1;
        }
    }

    int rc;
#if AWZEAL_HAS_IO_URING
    if (r->iouring_active) {
        rc = awzeal_iour_exec_uring(r, reqs, n_unique);
    } else {
        rc = awzeal_iour_exec_pread(r, reqs, n_unique);
    }
#else
    rc = awzeal_iour_exec_pread(r, reqs, n_unique);
#endif

    if (rc == 0) {
        r->stats.batches_submitted++;
        r->stats.dedup_saved     += (uint64_t)dedup_in_batch;
        r->stats.bytes_requested += logical_bytes;
    }
    return rc;
}

AWZEAL_IOURING_API void awzeal_iouring_reader_stats(
    const AwzealIoUringReader *r,
    AwzealIoUringStats        *out
) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!r) return;
    *out = r->stats;
    out->odirect_active    = (uint32_t)r->odirect_active;
    out->iouring_active    = (uint32_t)r->iouring_active;
    out->queue_depth       = r->queue_depth;
    out->bounce_slot_bytes = r->bounce_slot_bytes;
}

AWZEAL_IOURING_API int awzeal_iouring_is_active(const AwzealIoUringReader *r) {
    return (r && r->iouring_active) ? 1 : 0;
}

AWZEAL_IOURING_API int awzeal_iouring_is_odirect(const AwzealIoUringReader *r) {
    return (r && r->odirect_active) ? 1 : 0;
}
