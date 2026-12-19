/* awzeal_3fs_usrbio.h — Wire-Exact 3FS USRBIO & Native hf3fs Cluster Bridge.
 *
 * Implements:
 *   1. Exact 272-byte `AwzealHf3fsBlobIo` wire layout matching deepseek-ai/3FS
 *      `src/lib/api/hf3fs_blob_usrbio.h` (`HF3FS_BLOB_IO_HDR_SIZE == 272`).
 *   2. Runtime native 3FS cluster detection (`statfs().f_type == 0x8f3f5fff`,
 *      `.hf3fs_usrbio` control file probe, and zero-hard-dep `dlopen` of
 *      `libhf3fs_api_shared.so` / `libhf3fs_kvcache.so`).
 *   3. Local zero-copy shared-memory USRBIO ring (`AwzealUsrbioRing`) allowing
 *      inference workers to submit batched KV READ/PUT/PUT_EXCL/DELETE records
 *      into an `Awzeal3FSKVStore` (or native 3FS mount) with zero syscalls per op.
 */
#ifndef AWZEAL_3FS_USRBIO_H
#define AWZEAL_3FS_USRBIO_H

#include <stddef.h>
#include <stdint.h>

#include "awzeal_3fs_kv.h"

#ifdef __cplusplus
extern "C" {
#endif

#define AWZEAL_HF3FS_SUPER_MAGIC       0x8F3F5FFFU
#define AWZEAL_HF3FS_BLOB_USRBIO_NAME  ".hf3fs_usrbio"
#define AWZEAL_HF3FS_BLOB_IO_NAME_MAX  255u
#define AWZEAL_HF3FS_BLOB_IO_HDR_SIZE  272u

typedef enum {
    AWZEAL_HF3FS_BLOB_IO_READ     = 1,
    AWZEAL_HF3FS_BLOB_IO_PUT      = 2, /* create or replace */
    AWZEAL_HF3FS_BLOB_IO_PUT_EXCL = 3, /* create only (-EEXIST if present) */
    AWZEAL_HF3FS_BLOB_IO_DELETE   = 4
} AwzealHf3fsBlobIoOp;

/* Fixed 272-byte wire header matching deepseek-ai/3FS `struct hf3fs_blob_io`. */
typedef struct {
    uint32_t op;       /* AwzealHf3fsBlobIoOp */
    uint32_t name_len; /* 1..255 bytes */
    uint32_t data_off; /* data offset from record start; 0 == 272 */
    uint32_t blob_len; /* READ output: full logical length of blob read */
    char     name[AWZEAL_HF3FS_BLOB_IO_NAME_MAX + 1u];
} AwzealHf3fsBlobIo;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(AwzealHf3fsBlobIo) == AWZEAL_HF3FS_BLOB_IO_HDR_SIZE,
               "AwzealHf3fsBlobIo must match 3FS 272-byte wire layout");
#endif

/* Capability flags returned by awzeal_3fs_detect_mount() */
#define AWZEAL_3FS_CAP_LOCAL_CHUNK_KV  (1u << 0)
#define AWZEAL_3FS_CAP_LOCAL_IOURING   (1u << 1)
#define AWZEAL_3FS_CAP_LOCAL_ODIRECT   (1u << 2)
#define AWZEAL_3FS_CAP_SHM_USRBIO_RING (1u << 3)
#define AWZEAL_3FS_CAP_NATIVE_MOUNT    (1u << 4) /* statfs f_type == 0x8f3f5fff */
#define AWZEAL_3FS_CAP_BLOB_CTRL_FILE  (1u << 5) /* .hf3fs_usrbio exists in dir */
#define AWZEAL_3FS_CAP_LIB_USRBIO      (1u << 6) /* libhf3fs_api_shared.so dlopen OK */
#define AWZEAL_3FS_CAP_LIB_KVCACHE     (1u << 7) /* libhf3fs_kvcache.so dlopen OK */

typedef struct {
    uint32_t caps;
    uint32_t fs_magic;
    int32_t  is_native_3fs_mount;
    int32_t  has_blob_usrbio_ctrl;
    int32_t  has_lib_usrbio;
    int32_t  has_lib_kvcache;
    char     resolved_backend[64]; /* "native-hf3fs-kvcache", "native-hf3fs-usrbio", or "local-awzeal-3fs-kv" */
} Awzeal3FSDetectInfo;

/* Inspect `path` (mount/directory) and runtime shared libraries without hard deps. */
int awzeal_3fs_detect_mount(const char *path, Awzeal3FSDetectInfo *out);

/* Completion queue entry mirroring `struct hf3fs_cqe` */
typedef struct {
    int32_t  index;
    int32_t  reserved;
    int64_t  result;   /* >= 0 bytes transferred / 0 on delete; < 0 negative errno/error */
    uint64_t userdata;
} AwzealUsrbioCqe;

typedef struct AwzealUsrbioRing AwzealUsrbioRing;

/* Create a local shared-memory USRBIO ring with `capacity` SQ/CQ slots (power of two)
 * and `iov_bytes` aligned shared data arena. */
AwzealUsrbioRing *awzeal_usrbio_ring_create(uint32_t capacity, size_t iov_bytes);
void              awzeal_usrbio_ring_destroy(AwzealUsrbioRing *ring);

/* Access the shared IOV data arena base pointer & byte size. */
uint8_t *awzeal_usrbio_ring_iov(AwzealUsrbioRing *ring, size_t *out_bytes);

/* Enqueue one batched blob I/O record (`iov_off` points to an `AwzealHf3fsBlobIo` header
 * inside the ring's IOV followed by its payload at `data_off`). Returns slot index >= 0 or < 0. */
int awzeal_usrbio_ring_prep(
    AwzealUsrbioRing *ring,
    size_t            iov_off,
    size_t            record_len,
    uint64_t          blob_off,
    uint64_t          lora_key,
    uint64_t          userdata
);

/* Execute all pending SQ entries against `store` and publish CQEs into the ring.
 * Returns number of processed operations (>= 0) or < 0 on invalid arguments. */
int awzeal_usrbio_ring_submit_and_process(
    AwzealUsrbioRing  *ring,
    Awzeal3FSKVStore  *store,
    Awzeal3FSReadMode  read_mode
);

/* Reap up to `max_cqes` completions into `out`. Returns number reaped. */
uint32_t awzeal_usrbio_ring_reap(
    AwzealUsrbioRing *ring,
    AwzealUsrbioCqe  *out,
    uint32_t          max_cqes
);

#ifdef __cplusplus
}
#endif

#endif /* AWZEAL_3FS_USRBIO_H */
