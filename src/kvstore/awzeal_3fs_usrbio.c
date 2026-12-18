/* awzeal_3fs_usrbio.c — Wire-Exact 3FS USRBIO Ring & Native hf3fs Mount Detector. */
#ifndef _GNU_SOURCE
#  define _GNU_SOURCE
#endif

#include "awzeal_3fs_usrbio.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifndef MAP_ANONYMOUS
#  define MAP_ANONYMOUS MAP_ANON
#endif

#if defined(__linux__)
#  include <sys/vfs.h>
#  if defined(__has_include)
#    if __has_include(<linux/io_uring.h>)
#      include <linux/io_uring.h>
#      include <sys/syscall.h>
#      if defined(__NR_io_uring_setup)
#        define AWZEAL_USRBIO_CAN_PROBE_URING 1
#      endif
#    endif
#  endif
#elif defined(__APPLE__)
#  include <sys/mount.h>
#  include <sys/param.h>
#endif

#ifndef AWZEAL_USRBIO_CAN_PROBE_URING
#  define AWZEAL_USRBIO_CAN_PROBE_URING 0
#endif

static int probe_dlopen_symbol(const char *const *names, const char *sym) {
    for (int i = 0; names[i] != NULL; i++) {
        void *h = dlopen(names[i], RTLD_LAZY | RTLD_LOCAL);
        if (h) {
            int ok = (sym == NULL) || (dlsym(h, sym) != NULL);
            dlclose(h);
            if (ok) return 1;
        }
    }
    return 0;
}

int awzeal_3fs_detect_mount(const char *path, Awzeal3FSDetectInfo *out) {
    if (!out) return AWZEAL_3FS_ERR_INVAL;
    memset(out, 0, sizeof(*out));
    out->caps = AWZEAL_3FS_CAP_LOCAL_CHUNK_KV | AWZEAL_3FS_CAP_SHM_USRBIO_RING;

#if defined(__linux__) && defined(O_DIRECT)
    out->caps |= AWZEAL_3FS_CAP_LOCAL_ODIRECT;
#elif defined(__APPLE__) && defined(F_NOCACHE)
    out->caps |= AWZEAL_3FS_CAP_LOCAL_ODIRECT;
#endif

#if AWZEAL_USRBIO_CAN_PROBE_URING
    {
        struct io_uring_params p;
        memset(&p, 0, sizeof(p));
        long fd = syscall(__NR_io_uring_setup, 4u, &p);
        if (fd >= 0) {
            close((int)fd);
            out->caps |= AWZEAL_3FS_CAP_LOCAL_IOURING;
        }
    }
#endif

    if (path && path[0]) {
        struct statfs sfs;
        if (statfs(path, &sfs) == 0) {
            out->fs_magic = (uint32_t)sfs.f_type;
            if ((uint32_t)sfs.f_type == AWZEAL_HF3FS_SUPER_MAGIC) {
                out->is_native_3fs_mount = 1;
                out->caps |= AWZEAL_3FS_CAP_NATIVE_MOUNT;
            }
        }
        char ctrl[640];
        snprintf(ctrl, sizeof(ctrl), "%s/%s", path, AWZEAL_HF3FS_BLOB_USRBIO_NAME);
        struct stat st;
        if (stat(ctrl, &st) == 0) {
            out->has_blob_usrbio_ctrl = 1;
            out->caps |= AWZEAL_3FS_CAP_BLOB_CTRL_FILE;
        }
    }

    const char *usrbio_libs[] = {
        "libhf3fs_api_shared.so",
        "/usr/lib/libhf3fs_api_shared.so",
        "/usr/local/lib/libhf3fs_api_shared.so",
        "/opt/3fs/lib/libhf3fs_api_shared.so",
        NULL
    };
    const char *kvcache_libs[] = {
        "libhf3fs_kvcache.so",
        "/usr/lib/libhf3fs_kvcache.so",
        "/usr/local/lib/libhf3fs_kvcache.so",
        "/opt/3fs/lib/libhf3fs_kvcache.so",
        NULL
    };

    if (probe_dlopen_symbol(usrbio_libs, "hf3fs_iovcreate")) {
        out->has_lib_usrbio = 1;
        out->caps |= AWZEAL_3FS_CAP_LIB_USRBIO;
    }
    if (probe_dlopen_symbol(kvcache_libs, NULL)) {
        out->has_lib_kvcache = 1;
        out->caps |= AWZEAL_3FS_CAP_LIB_KVCACHE;
    }

    if (out->has_lib_kvcache && out->is_native_3fs_mount) {
        snprintf(out->resolved_backend, sizeof(out->resolved_backend), "native-hf3fs-kvcache");
    } else if (out->has_lib_usrbio && (out->is_native_3fs_mount || out->has_blob_usrbio_ctrl)) {
        snprintf(out->resolved_backend, sizeof(out->resolved_backend), "native-hf3fs-usrbio");
    } else {
        snprintf(out->resolved_backend, sizeof(out->resolved_backend), "local-awzeal-3fs-kv");
    }
    return AWZEAL_3FS_OK;
}

/* ── Shared-Memory Lock-Free USRBIO Submission / Completion Ring ──────────── */

typedef struct {
    size_t   iov_off;
    size_t   record_len;
    uint64_t blob_off;
    uint64_t lora_key;
    uint64_t userdata;
    int32_t  slot_idx;
    int32_t  _pad;
} UsrbioSqe;

typedef struct {
    _Atomic uint32_t sq_head;
    _Atomic uint32_t sq_tail;
    _Atomic uint32_t cq_head;
    _Atomic uint32_t cq_tail;
    uint32_t         mask;
    uint32_t         capacity;
    size_t           iov_bytes;
} UsrbioRingHdr;

struct AwzealUsrbioRing {
    void           *shm_base;
    size_t          shm_total;
    UsrbioRingHdr  *hdr;
    UsrbioSqe      *sqes;
    AwzealUsrbioCqe *cqes;
    uint8_t        *iov;
};

static uint32_t next_pow2_u32(uint32_t v) {
    if (v <= 8u) return 8u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

AwzealUsrbioRing *awzeal_usrbio_ring_create(uint32_t capacity, size_t iov_bytes) {
    if (iov_bytes < AWZEAL_3FS_BLOCK_BYTES) iov_bytes = AWZEAL_3FS_BLOCK_BYTES;
    uint32_t cap = next_pow2_u32(capacity);
    if (cap > 4096u) cap = 4096u;
    size_t iov_aligned = (iov_bytes + 4095u) & ~((size_t)4095u);

    size_t hdr_sz = (sizeof(UsrbioRingHdr) + 63u) & ~((size_t)63u);
    size_t sq_sz  = ((size_t)cap * sizeof(UsrbioSqe) + 63u) & ~((size_t)63u);
    size_t cq_sz  = ((size_t)cap * sizeof(AwzealUsrbioCqe) + 63u) & ~((size_t)63u);
    size_t meta_sz = (hdr_sz + sq_sz + cq_sz + 4095u) & ~((size_t)4095u);
    size_t total = meta_sz + iov_aligned;

    void *mem = mmap(NULL, total, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return NULL;
    memset(mem, 0, meta_sz);

    AwzealUsrbioRing *r = (AwzealUsrbioRing *)calloc(1, sizeof(AwzealUsrbioRing));
    if (!r) { munmap(mem, total); return NULL; }
    r->shm_base  = mem;
    r->shm_total = total;
    r->hdr       = (UsrbioRingHdr *)mem;
    r->sqes      = (UsrbioSqe *)((uint8_t *)mem + hdr_sz);
    r->cqes      = (AwzealUsrbioCqe *)((uint8_t *)mem + hdr_sz + sq_sz);
    r->iov       = (uint8_t *)mem + meta_sz;

    atomic_init(&r->hdr->sq_head, 0u);
    atomic_init(&r->hdr->sq_tail, 0u);
    atomic_init(&r->hdr->cq_head, 0u);
    atomic_init(&r->hdr->cq_tail, 0u);
    r->hdr->mask      = cap - 1u;
    r->hdr->capacity  = cap;
    r->hdr->iov_bytes = iov_aligned;
    return r;
}

void awzeal_usrbio_ring_destroy(AwzealUsrbioRing *ring) {
    if (!ring) return;
    if (ring->shm_base && ring->shm_total > 0u) {
        munmap(ring->shm_base, ring->shm_total);
    }
    free(ring);
}

uint8_t *awzeal_usrbio_ring_iov(AwzealUsrbioRing *ring, size_t *out_bytes) {
    if (!ring || !ring->hdr) return NULL;
    if (out_bytes) *out_bytes = ring->hdr->iov_bytes;
    return ring->iov;
}

int awzeal_usrbio_ring_prep(
    AwzealUsrbioRing *ring,
    size_t            iov_off,
    size_t            record_len,
    uint64_t          blob_off,
    uint64_t          lora_key,
    uint64_t          userdata
) {
    if (!ring || !ring->hdr) return AWZEAL_3FS_ERR_INVAL;
    if (record_len < AWZEAL_HF3FS_BLOB_IO_HDR_SIZE ||
        iov_off > ring->hdr->iov_bytes ||
        record_len > ring->hdr->iov_bytes - iov_off) {
        return AWZEAL_3FS_ERR_INVAL;
    }
    uint32_t head = atomic_load_explicit(&ring->hdr->sq_head, memory_order_acquire);
    uint32_t tail = atomic_load_explicit(&ring->hdr->sq_tail, memory_order_relaxed);
    if (tail - head >= ring->hdr->capacity) {
        return AWZEAL_3FS_ERR_FULL;
    }
    uint32_t slot = tail & ring->hdr->mask;
    UsrbioSqe *sqe = &ring->sqes[slot];
    sqe->iov_off    = iov_off;
    sqe->record_len = record_len;
    sqe->blob_off   = blob_off;
    sqe->lora_key   = lora_key;
    sqe->userdata   = userdata;
    sqe->slot_idx   = (int32_t)slot;
    atomic_store_explicit(&ring->hdr->sq_tail, tail + 1u, memory_order_release);
    return (int)slot;
}

static void push_cqe(AwzealUsrbioRing *ring, int32_t idx, int64_t result, uint64_t userdata) {
    uint32_t tail = atomic_load_explicit(&ring->hdr->cq_tail, memory_order_relaxed);
    uint32_t slot = tail & ring->hdr->mask;
    ring->cqes[slot].index    = idx;
    ring->cqes[slot].reserved = 0;
    ring->cqes[slot].result   = result;
    ring->cqes[slot].userdata = userdata;
    atomic_store_explicit(&ring->hdr->cq_tail, tail + 1u, memory_order_release);
}

int awzeal_usrbio_ring_submit_and_process(
    AwzealUsrbioRing  *ring,
    Awzeal3FSKVStore  *store,
    Awzeal3FSReadMode  read_mode
) {
    if (!ring || !ring->hdr || !store) return AWZEAL_3FS_ERR_INVAL;
    uint32_t head = atomic_load_explicit(&ring->hdr->sq_head, memory_order_relaxed);
    uint32_t tail = atomic_load_explicit(&ring->hdr->sq_tail, memory_order_acquire);
    uint32_t count = tail - head;
    if (count == 0u) return 0;

    /* Separate batched READs (for ReadBinPacker coalescing!) from PUT/DELETE ops */
    Awzeal3FSReadReq *r_reqs = (Awzeal3FSReadReq *)calloc(count, sizeof(Awzeal3FSReadReq));
    Awzeal3FSReadRes *r_res  = (Awzeal3FSReadRes *)calloc(count, sizeof(Awzeal3FSReadRes));
    uint32_t         *r_map  = (uint32_t *)calloc(count, sizeof(uint32_t));
    uint32_t          n_reads = 0u;

    Awzeal3FSWriteReq *w_reqs = (Awzeal3FSWriteReq *)calloc(count, sizeof(Awzeal3FSWriteReq));
    Awzeal3FSWriteRes *w_res  = (Awzeal3FSWriteRes *)calloc(count, sizeof(Awzeal3FSWriteRes));
    uint32_t          *w_map  = (uint32_t *)calloc(count, sizeof(uint32_t));
    uint32_t           n_writes = 0u;

    if (!r_reqs || !r_res || !r_map || !w_reqs || !w_res || !w_map) {
        free(r_reqs); free(r_res); free(r_map);
        free(w_reqs); free(w_res); free(w_map);
        return AWZEAL_3FS_ERR_NOMEM;
    }

    for (uint32_t i = 0; i < count; i++) {
        UsrbioSqe *sqe = &ring->sqes[(head + i) & ring->hdr->mask];
        AwzealHf3fsBlobIo *bio = (AwzealHf3fsBlobIo *)(ring->iov + sqe->iov_off);
        uint32_t doff = bio->data_off == 0u ? AWZEAL_HF3FS_BLOB_IO_HDR_SIZE : bio->data_off;
        if (bio->name_len == 0u || bio->name_len > AWZEAL_HF3FS_BLOB_IO_NAME_MAX ||
            doff < AWZEAL_HF3FS_BLOB_IO_HDR_SIZE || doff > sqe->record_len) {
            push_cqe(ring, sqe->slot_idx, -EINVAL, sqe->userdata);
            continue;
        }
        uint8_t *data_ptr = ring->iov + sqe->iov_off + doff;
        size_t   data_len = sqe->record_len - doff;

        if (bio->op == AWZEAL_HF3FS_BLOB_IO_READ) {
            if (sqe->blob_off == 0u) {
                r_reqs[n_reads].key.key      = (const uint8_t *)bio->name;
                r_reqs[n_reads].key.key_len  = bio->name_len;
                r_reqs[n_reads].key.lora_key = sqe->lora_key;
                r_reqs[n_reads].dst          = data_ptr;
                r_reqs[n_reads].dst_cap      = data_len;
                r_map[n_reads] = i;
                n_reads++;
            } else {
                /* Sub-range read inside blob: read full blob into temp and slice */
                uint64_t full_len = 0u, etag = 0u;
                int ex = awzeal_3fs_kv_exists(store, (const uint8_t *)bio->name, bio->name_len,
                                              sqe->lora_key, &full_len, &etag);
                if (ex <= 0) {
                    push_cqe(ring, sqe->slot_idx, -ENOENT, sqe->userdata);
                } else {
                    bio->blob_len = (uint32_t)(full_len > UINT32_MAX ? UINT32_MAX : full_len);
                    if (sqe->blob_off >= full_len) {
                        push_cqe(ring, sqe->slot_idx, 0, sqe->userdata);
                    } else {
                        uint8_t *tmp = (uint8_t *)malloc((size_t)full_len);
                        if (!tmp) {
                            push_cqe(ring, sqe->slot_idx, -ENOMEM, sqe->userdata);
                        } else {
                            int rc = awzeal_3fs_kv_get(store, (const uint8_t *)bio->name, bio->name_len,
                                                       sqe->lora_key, read_mode, tmp, full_len, &full_len, &etag);
                            if (rc != AWZEAL_3FS_OK) {
                                push_cqe(ring, sqe->slot_idx, -EIO, sqe->userdata);
                            } else {
                                size_t avail = (size_t)(full_len - sqe->blob_off);
                                size_t cp = avail < data_len ? avail : data_len;
                                memcpy(data_ptr, tmp + sqe->blob_off, cp);
                                push_cqe(ring, sqe->slot_idx, (int64_t)cp, sqe->userdata);
                            }
                            free(tmp);
                        }
                    }
                }
            }
        } else if (bio->op == AWZEAL_HF3FS_BLOB_IO_PUT || bio->op == AWZEAL_HF3FS_BLOB_IO_PUT_EXCL) {
            if (sqe->blob_off != 0u) {
                push_cqe(ring, sqe->slot_idx, -EINVAL, sqe->userdata);
                continue;
            }
            if (bio->op == AWZEAL_HF3FS_BLOB_IO_PUT_EXCL) {
                if (awzeal_3fs_kv_exists(store, (const uint8_t *)bio->name, bio->name_len,
                                         sqe->lora_key, NULL, NULL) > 0) {
                    push_cqe(ring, sqe->slot_idx, -EEXIST, sqe->userdata);
                    continue;
                }
            }
            w_reqs[n_writes].key.key      = (const uint8_t *)bio->name;
            w_reqs[n_writes].key.key_len  = bio->name_len;
            w_reqs[n_writes].key.lora_key = sqe->lora_key;
            w_reqs[n_writes].data         = data_ptr;
            w_reqs[n_writes].data_len     = data_len;
            w_map[n_writes] = i;
            n_writes++;
        } else if (bio->op == AWZEAL_HF3FS_BLOB_IO_DELETE) {
            int rc = awzeal_3fs_kv_delete(store, (const uint8_t *)bio->name, bio->name_len, sqe->lora_key);
            push_cqe(ring, sqe->slot_idx, rc == AWZEAL_3FS_OK ? 0 : -ENOENT, sqe->userdata);
        } else {
            push_cqe(ring, sqe->slot_idx, -EINVAL, sqe->userdata);
        }
    }

    if (n_writes > 0u) {
        (void)awzeal_3fs_kv_write_batch(store, w_reqs, n_writes, w_res);
        for (uint32_t j = 0; j < n_writes; j++) {
            UsrbioSqe *sqe = &ring->sqes[(head + w_map[j]) & ring->hdr->mask];
            int64_t res = (w_res[j].status == AWZEAL_3FS_OK) ? (int64_t)w_res[j].bytes_written : -EIO;
            push_cqe(ring, sqe->slot_idx, res, sqe->userdata);
        }
    }

    if (n_reads > 0u) {
        (void)awzeal_3fs_kv_read_batch(store, r_reqs, n_reads, read_mode, r_res);
        for (uint32_t j = 0; j < n_reads; j++) {
            UsrbioSqe *sqe = &ring->sqes[(head + r_map[j]) & ring->hdr->mask];
            AwzealHf3fsBlobIo *bio = (AwzealHf3fsBlobIo *)(ring->iov + sqe->iov_off);
            if (r_res[j].status == AWZEAL_3FS_OK) {
                bio->blob_len = (uint32_t)(r_res[j].data_len > UINT32_MAX ? UINT32_MAX : r_res[j].data_len);
                push_cqe(ring, sqe->slot_idx, (int64_t)r_res[j].data_len, sqe->userdata);
            } else if (r_res[j].status == AWZEAL_3FS_ERR_NOTFOUND) {
                push_cqe(ring, sqe->slot_idx, -ENOENT, sqe->userdata);
            } else {
                push_cqe(ring, sqe->slot_idx, -EIO, sqe->userdata);
            }
        }
    }

    atomic_store_explicit(&ring->hdr->sq_head, tail, memory_order_release);
    free(r_reqs); free(r_res); free(r_map);
    free(w_reqs); free(w_res); free(w_map);
    return (int)count;
}

uint32_t awzeal_usrbio_ring_reap(
    AwzealUsrbioRing *ring,
    AwzealUsrbioCqe  *out,
    uint32_t          max_cqes
) {
    if (!ring || !ring->hdr || !out || max_cqes == 0u) return 0u;
    uint32_t head = atomic_load_explicit(&ring->hdr->cq_head, memory_order_relaxed);
    uint32_t tail = atomic_load_explicit(&ring->hdr->cq_tail, memory_order_acquire);
    uint32_t avail = tail - head;
    if (avail > max_cqes) avail = max_cqes;
    for (uint32_t i = 0; i < avail; i++) {
        out[i] = ring->cqes[(head + i) & ring->hdr->mask];
    }
    atomic_store_explicit(&ring->hdr->cq_head, head + avail, memory_order_release);
    return avail;
}
