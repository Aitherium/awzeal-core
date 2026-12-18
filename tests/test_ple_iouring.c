/* test_ple_iouring.c — Live NVMe verification suite for Aitherium/awzeal-core
 * raw-syscall io_uring + O_DIRECT 4 KiB bounce reader + in-batch dedup +
 * 4-way set-associative LRU PLE cache.
 *
 * Build & run (compiles cleanly into /tmp so zero stray binaries pollute git):
 *   gcc -O3 -std=c11 -Wall -Wextra -Werror -pthread \
 *       tests/test_ple_iouring.c src/ple/awzeal_ple_cache.c src/ple/awzeal_iouring_reader.c \
 *       -lm -o /tmp/test_ple_iouring && /tmp/test_ple_iouring
 *
 * Also supports single-TU build:
 *   gcc -O3 -std=c11 -Wall -Wextra -Werror -pthread \
 *       tests/test_ple_iouring.c src/ple/awzeal_ple_cache.c \
 *       -lm -o /tmp/test_ple_iouring && /tmp/test_ple_iouring
 */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64

#include "../src/ple/awzeal_iouring_reader.h"

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static inline uint32_t test_mix_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static inline uint32_t test_fast_range_u32(uint32_t h, uint32_t n) {
    return (uint32_t)(((uint64_t)h * (uint64_t)n) >> 32);
}

/* Fill buffer with a deterministic non-periodic byte stream so any 1-byte
 * misalignment or stale-bounce bug immediately fails memcmp(). */
static void fill_pattern(uint8_t *buf, size_t len) {
    uint64_t s = 0xA17AE50512345678ULL;
    size_t i = 0;
    while (i + 8 <= len) {
        s += 0x9E3779B97F4A7C15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        memcpy(buf + i, &z, 8);
        i += 8;
    }
    while (i < len) {
        buf[i] = (uint8_t)((i * 131u + 17u) & 0xFFu);
        i++;
    }
}

/* Create a real on-disk temp file (NOT tmpfs) under /var/tmp or $HOME/.cache. */
static int create_nvme_test_file(char *path_out, size_t path_cap,
                                 const uint8_t *data, size_t len) {
    pid_t pid = getpid();
    const char *dirs[2];
    char home_cache[512];
    const char *home = getenv("HOME");

    dirs[0] = "/var/tmp";
    if (home && home[0]) {
        snprintf(home_cache, sizeof(home_cache), "%s/.cache", home);
        (void)mkdir(home_cache, 0755);
        snprintf(home_cache, sizeof(home_cache), "%s/.cache/awzeal-ple-test", home);
        (void)mkdir(home_cache, 0755);
        dirs[1] = home_cache;
    } else {
        dirs[1] = NULL;
    }

    for (int d = 0; d < 2; d++) {
        if (!dirs[d]) continue;
        snprintf(path_out, path_cap, "%s/awzeal_ple_iouring_test_%ld.bin",
                 dirs[d], (long)pid);
        int fd = open(path_out, O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (fd < 0) continue;

        size_t written = 0;
        while (written < len) {
            ssize_t w = write(fd, data + written, len - written);
            if (w < 0) {
                if (errno == EINTR) continue;
                close(fd);
                unlink(path_out);
                fd = -1;
                break;
            }
            written += (size_t)w;
        }
        if (fd >= 0) {
            (void)fsync(fd);
            close(fd);
            return 0;
        }
    }
    return -1;
}

static int test_unaligned_and_arbitrary_lengths(const char *path,
                                                const uint8_t *truth,
                                                size_t file_len) {
    AwzealIoUringReader *r = awzeal_iouring_reader_open(
        path, AWZEAL_IOURING_DEFAULT_QD, 88u, AWZEAL_IOURING_FLAG_NONE
    );
    CHECK(r != NULL, "awzeal_iouring_reader_open failed on %s", path);

    AwzealIoUringStats st;
    awzeal_iouring_reader_stats(r, &st);
    CHECK(st.iouring_active == 1u, "expected live io_uring active=1, got %u", st.iouring_active);
    CHECK(st.odirect_active == 1u, "expected live O_DIRECT active=1 on %s, got %u", path, st.odirect_active);
    CHECK(st.queue_depth == 64u, "expected QD=64, got %u", st.queue_depth);

    /* Deliberately unaligned offsets, page-straddling spans, multi-page oversized
     * read (>8 KiB), exact non-4KiB-aligned EOF tail, and unaligned dst pointers! */
    struct {
        uint64_t off;
        uint32_t len;
        size_t   dst_align_skew;
    } cases[] = {
        { 0u,                1u,    1u },
        { 13u,               88u,   3u },
        { 4085u,             88u,   5u }, /* straddles 4 KiB page boundary */
        { 4095u,             2u,    7u }, /* 1 byte before + 1 byte after 4 KiB */
        { 4096u,             4096u, 11u },/* exact page read into unaligned dst */
        { 4093u,             9000u, 13u },/* >2-page unaligned read -> bounce growth */
        { file_len - 88u,    88u,   17u },/* exact unaligned EOF tail */
        { file_len - 1u,     1u,    19u },/* final byte of non-4KiB-aligned file */
        { 123456u,           1408u, 23u },/* full 16-head Q5_0 PLE token width */
    };
    const uint32_t n_cases = (uint32_t)(sizeof(cases) / sizeof(cases[0]));

    uint8_t *dst_arena = (uint8_t *)calloc(n_cases, 16384u);
    CHECK(dst_arena != NULL, "oom dst_arena");
    AwzealIoReq reqs[16];
    for (uint32_t i = 0; i < n_cases; i++) {
        reqs[i].file_off  = cases[i].off;
        reqs[i].length    = cases[i].len;
        reqs[i]._reserved = 0u;
        reqs[i].dst       = dst_arena + (size_t)i * 16384u + cases[i].dst_align_skew;
    }

    int rc = awzeal_iouring_read_batch(r, reqs, n_cases);
    CHECK(rc == 0, "awzeal_iouring_read_batch unaligned cases failed rc=%d", rc);

    for (uint32_t i = 0; i < n_cases; i++) {
        CHECK(memcmp(reqs[i].dst, truth + cases[i].off, cases[i].len) == 0,
              "bit mismatch on unaligned case %u (off=%llu len=%u)",
              i, (unsigned long long)cases[i].off, cases[i].len);
    }

    awzeal_iouring_reader_stats(r, &st);
    CHECK(st.iouring_reads == n_cases, "expected iouring_reads=%u, got %llu",
          n_cases, (unsigned long long)st.iouring_reads);
    CHECK(st.pread_reads == 0u, "expected pread_reads=0, got %llu",
          (unsigned long long)st.pread_reads);
    CHECK(st.dedup_saved == 0u, "expected dedup_saved=0 on unique cases, got %llu",
          (unsigned long long)st.dedup_saved);
    CHECK(st.syscalls_enter == 1u, "expected single io_uring_enter syscall for <=QD batch, got %llu",
          (unsigned long long)st.syscalls_enter);
    CHECK(st.bounce_slot_bytes >= 16384u, "expected bounce slot grown >= 16384, got %u",
          st.bounce_slot_bytes);

    printf("  [PASS] test_unaligned_and_arbitrary_lengths "
           "(odirect=%u iouring=%u reads=%llu syscalls=%llu bounce_slot=%u)\n",
           st.odirect_active, st.iouring_active,
           (unsigned long long)st.iouring_reads,
           (unsigned long long)st.syscalls_enter,
           st.bounce_slot_bytes);

    free(dst_arena);
    awzeal_iouring_reader_destroy(r);
    return 0;
}

static int test_qd64_batching_and_dedup(const char *path,
                                        const uint8_t *truth,
                                        size_t file_len) {
    AwzealIoUringReader *r = awzeal_iouring_reader_open(
        path, 64u, 88u, AWZEAL_IOURING_FLAG_NONE
    );
    CHECK(r != NULL, "reader open failed");

    const uint32_t row_bytes = 88u;
    const uint64_t base_off  = 37u; /* deliberately unaligned base offset */
    const uint32_t max_rows  = (uint32_t)((file_len - base_off) / row_bytes);

    /* 1. Exact QD=64 batch: single syscall for 64 unique unaligned rows. */
    uint8_t buf64[64 * 88];
    AwzealIoReq req64[64];
    for (uint32_t i = 0; i < 64u; i++) {
        uint32_t rid = (i * 97u + 11u) % max_rows;
        req64[i].file_off  = base_off + (uint64_t)rid * row_bytes;
        req64[i].length    = row_bytes;
        req64[i]._reserved = 0u;
        req64[i].dst       = buf64 + (size_t)i * row_bytes;
    }
    CHECK(awzeal_iouring_read_batch(r, req64, 64u) == 0, "QD=64 batch failed");
    for (uint32_t i = 0; i < 64u; i++) {
        CHECK(memcmp(req64[i].dst, truth + req64[i].file_off, row_bytes) == 0,
              "QD=64 row %u bit mismatch", i);
    }
    AwzealIoUringStats st;
    awzeal_iouring_reader_stats(r, &st);
    CHECK(st.iouring_reads == 64u, "expected 64 reads, got %llu",
          (unsigned long long)st.iouring_reads);
    CHECK(st.syscalls_enter == 1u, "expected 1 io_uring_enter for QD=64, got %llu",
          (unsigned long long)st.syscalls_enter);

    /* 2. Pipelined >QD batch (256 unique rows = 4x QD=64). */
    uint8_t *buf256 = (uint8_t *)malloc(256u * row_bytes);
    AwzealIoReq req256[256];
    CHECK(buf256 != NULL, "oom buf256");
    for (uint32_t i = 0; i < 256u; i++) {
        uint32_t rid = (i * 31u + 5u) % max_rows;
        req256[i].file_off  = base_off + (uint64_t)rid * row_bytes;
        req256[i].length    = row_bytes;
        req256[i]._reserved = 0u;
        req256[i].dst       = buf256 + (size_t)i * row_bytes;
    }
    CHECK(awzeal_iouring_read_batch(r, req256, 256u) == 0, "256-row pipelined batch failed");
    for (uint32_t i = 0; i < 256u; i++) {
        CHECK(memcmp(req256[i].dst, truth + req256[i].file_off, row_bytes) == 0,
              "256-row pipelined row %u bit mismatch", i);
    }
    awzeal_iouring_reader_stats(r, &st);
    CHECK(st.iouring_reads == 320u, "expected 320 reads, got %llu",
          (unsigned long long)st.iouring_reads);

    /* 3. In-batch duplicate deduplication: 192 requests across 32 unique rows -> 160 saved! */
    uint8_t *buf192 = (uint8_t *)malloc(192u * row_bytes);
    AwzealIoReq req192[192];
    CHECK(buf192 != NULL, "oom buf192");
    for (uint32_t i = 0; i < 192u; i++) {
        uint32_t unique_id = (i % 32u) * 53u + 7u;
        req192[i].file_off  = base_off + (uint64_t)(unique_id % max_rows) * row_bytes;
        req192[i].length    = row_bytes;
        req192[i]._reserved = 0u;
        req192[i].dst       = buf192 + (size_t)i * row_bytes;
    }
    CHECK(awzeal_iouring_read_batch(r, req192, 192u) == 0, "dedup batch failed");
    for (uint32_t i = 0; i < 192u; i++) {
        CHECK(memcmp(req192[i].dst, truth + req192[i].file_off, row_bytes) == 0,
              "dedup fan-out row %u bit mismatch", i);
    }
    awzeal_iouring_reader_stats(r, &st);
    CHECK(st.iouring_reads == 352u, "expected 320+32=352 reads, got %llu",
          (unsigned long long)st.iouring_reads);
    CHECK(st.dedup_saved == 160u, "expected dedup_saved=160, got %llu",
          (unsigned long long)st.dedup_saved);

    /* 4. Error handling: past-EOF read fails cleanly and leaves ring usable. */
    uint8_t bad_dst[88];
    AwzealIoReq bad_req = { file_len + 8192u, 88u, 0u, bad_dst };
    CHECK(awzeal_iouring_read_batch(r, &bad_req, 1u) < 0, "expected past-EOF read to fail");
    awzeal_iouring_reader_stats(r, &st);
    CHECK(st.errors >= 1u, "expected errors >= 1 after past-EOF read");

    /* Verify ring is still completely healthy after draining the error CQE! */
    uint8_t post_ok[88];
    AwzealIoReq good_req = { base_off + 88u, 88u, 0u, post_ok };
    CHECK(awzeal_iouring_read_batch(r, &good_req, 1u) == 0, "post-error read failed");
    CHECK(memcmp(post_ok, truth + base_off + 88u, 88u) == 0, "post-error bit mismatch");

    printf("  [PASS] test_qd64_batching_and_dedup "
           "(iouring_reads=%llu dedup_saved=%llu syscalls=%llu errors_recovered=%llu)\n",
           (unsigned long long)st.iouring_reads + 1ULL,
           (unsigned long long)st.dedup_saved,
           (unsigned long long)st.syscalls_enter,
           (unsigned long long)st.errors);

    free(buf256);
    free(buf192);
    awzeal_iouring_reader_destroy(r);
    return 0;
}

static int test_ple_lru_cache_integration(const char *path,
                                          const uint8_t *truth,
                                          size_t file_len) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    CHECK(fd >= 0, "open %s failed", path);

    const uint64_t ple_off   = 37u; /* unaligned tensor offset */
    const uint32_t row_bytes = 88u;
    const uint64_t ple_bytes = ((file_len - ple_off) / row_bytes) * row_bytes;
    const uint32_t n_rows    = (uint32_t)(ple_bytes / row_bytes);

    AwzealPleCache *cache = ple_cache_create(
        fd, 1, ple_off, ple_bytes, row_bytes,
        2u * 1024u * 1024u, /* 2 MiB bounded cache */
        16u,                /* pin_window */
        0u
    );
    CHECK(cache != NULL, "ple_cache_create failed");

    /* Confirm caller's original buffered fd was NOT mutated with O_DIRECT. */
#ifdef O_DIRECT
    int orig_fl = fcntl(fd, F_GETFL);
    CHECK(orig_fl >= 0 && (orig_fl & O_DIRECT) == 0,
          "caller fd must remain buffered (O_DIRECT leaked onto original fd!)");
#endif

    AwzealPleCacheIoStats ist;
    awzeal_ple_cache_io_stats(cache, &ist);
    CHECK(ist.odirect_active == 1u, "expected cache odirect_active=1, got %u", ist.odirect_active);
    CHECK(ist.iouring_active == 1u, "expected cache iouring_active=1, got %u", ist.iouring_active);
    CHECK(ist.queue_depth == 64u, "expected cache queue_depth=64, got %u", ist.queue_depth);

    /* Batch 1 (cold): 128 requests covering 48 unique rows (80 in-batch duplicates). */
    int32_t ids[128];
    int32_t slots[128];
    const uint32_t stride = 96u; /* padded stride > row_bytes */
    uint8_t out_rows[128 * 96];
    memset(out_rows, 0xCC, sizeof(out_rows));
    for (int i = 0; i < 128; i++) {
        ids[i] = (int32_t)(((uint32_t)(i % 48) * 73u + 9u) % n_rows);
    }

    CHECK(awzeal_ple_cache_get_batch(cache, ids, 128, out_rows, stride, slots) == 0,
          "cold awzeal_ple_cache_get_batch failed");

    const uint8_t *cache_data = (const uint8_t *)ple_cache_data_ptr(cache);
    CHECK(cache_data != NULL, "ple_cache_data_ptr returned NULL");
    for (int i = 0; i < 128; i++) {
        const uint8_t *exp = truth + ple_off + (uint64_t)ids[i] * row_bytes;
        CHECK(memcmp(out_rows + (size_t)i * stride, exp, row_bytes) == 0,
              "cold out_rows[%d] bit mismatch", i);
        CHECK(memcmp(cache_data + (size_t)slots[i] * row_bytes, exp, row_bytes) == 0,
              "cold cache slot[%d] bit mismatch", i);
    }

    awzeal_ple_cache_io_stats(cache, &ist);
    CHECK(ist.lru_misses == 48u, "expected lru_misses=48, got %llu",
          (unsigned long long)ist.lru_misses);
    CHECK(ist.iouring_reads == 48u, "expected iouring_reads=48, got %llu",
          (unsigned long long)ist.iouring_reads);
    CHECK(ist.dedup_saved == 80u, "expected dedup_saved=80, got %llu",
          (unsigned long long)ist.dedup_saved);
    CHECK(ist.lru_hits == 80u, "expected lru_hits=80, got %llu",
          (unsigned long long)ist.lru_hits);

    /* Batch 2 (warm): exact same 128 IDs -> 100% RAM hits, ZERO additional NVMe reads! */
    memset(out_rows, 0x00, sizeof(out_rows));
    CHECK(awzeal_ple_cache_get_batch(cache, ids, 128, out_rows, stride, NULL) == 0,
          "warm awzeal_ple_cache_get_batch failed");
    for (int i = 0; i < 128; i++) {
        const uint8_t *exp = truth + ple_off + (uint64_t)ids[i] * row_bytes;
        CHECK(memcmp(out_rows + (size_t)i * stride, exp, row_bytes) == 0,
              "warm out_rows[%d] bit mismatch", i);
    }

    awzeal_ple_cache_io_stats(cache, &ist);
    CHECK(ist.lru_hits == 208u, "expected lru_hits=80+128=208, got %llu",
          (unsigned long long)ist.lru_hits);
    CHECK(ist.lru_misses == 48u, "expected lru_misses unchanged=48, got %llu",
          (unsigned long long)ist.lru_misses);
    CHECK(ist.iouring_reads == 48u, "expected ZERO new NVMe reads on warm RAM hit, got %llu",
          (unsigned long long)ist.iouring_reads);
    CHECK(ist.dedup_saved == 80u, "expected dedup_saved unchanged=80 on warm RAM hit, got %llu",
          (unsigned long long)ist.dedup_saved);

    /* Legacy ABI check: in-place ple_cache_remap + ple_cache_stats parity */
    int32_t inplace[8] = { ids[0], ids[1], 500, 501, 500, 502, ids[2], 501 };
    int32_t expected_ids[8];
    memcpy(expected_ids, inplace, sizeof(inplace));
    CHECK(ple_cache_remap(cache, inplace, 8, inplace) == 0, "in-place ple_cache_remap failed");
    for (int i = 0; i < 8; i++) {
        const uint8_t *exp = truth + ple_off + (uint64_t)expected_ids[i] * row_bytes;
        CHECK(memcmp(cache_data + (size_t)inplace[i] * row_bytes, exp, row_bytes) == 0,
              "in-place remap slot %d bit mismatch", i);
    }

    uint64_t h = 0, m = 0, ov = 0, ev = 0, fd_drops = 0, ram_b = 0;
    uint32_t cap_s = 0;
    ple_cache_stats(cache, &h, &m, &ov, &ev, &fd_drops, &ram_b, &cap_s);
    awzeal_ple_cache_io_stats(cache, &ist);
    CHECK(h == ist.lru_hits && m == ist.lru_misses && cap_s == ist.capacity_slots,
          "legacy ple_cache_stats diverged from awzeal_ple_cache_io_stats");

    /* Overflow-ring dedup check: find 5 cold row IDs colliding into the SAME 4-way set */
    uint32_t n_sets = cap_s / 4u;
    int32_t same_set[5];
    int found_n = 0;
    uint32_t target_set = test_fast_range_u32(test_mix_u32(9000u), n_sets);
    for (uint32_t rid = 2000u; rid < n_rows && found_n < 5; rid++) {
        if (test_fast_range_u32(test_mix_u32(rid), n_sets) == target_set) {
            same_set[found_n++] = (int32_t)rid;
        }
    }
    if (found_n == 5) {
        int32_t pin_slots[4];
        CHECK(ple_cache_remap(cache, same_set, 4, pin_slots) == 0, "pin 4 ways failed");

        AwzealPleCacheIoStats before_ov;
        awzeal_ple_cache_io_stats(cache, &before_ov);

        /* 5th row in the same pinned set hits overflow ring; repeating it 3x in one batch
         * exercises reader-level in-batch dedup beneath the overflow ring! */
        int32_t ov_ids[3] = { same_set[4], same_set[4], same_set[4] };
        uint8_t ov_rows[3 * 88];
        CHECK(awzeal_ple_cache_get_batch(cache, ov_ids, 3, ov_rows, 0u, NULL) == 0,
              "overflow dedup batch failed");
        const uint8_t *exp5 = truth + ple_off + (uint64_t)same_set[4] * row_bytes;
        for (int k = 0; k < 3; k++) {
            CHECK(memcmp(ov_rows + (size_t)k * row_bytes, exp5, row_bytes) == 0,
                  "overflow dedup copy %d mismatch", k);
        }
        awzeal_ple_cache_io_stats(cache, &ist);
        CHECK(ist.overflows == before_ov.overflows + 3u,
              "expected 3 overflow slot reservations, got delta=%llu",
              (unsigned long long)(ist.overflows - before_ov.overflows));
        CHECK(ist.iouring_reads == before_ov.iouring_reads + 1u,
              "expected ONLY 1 NVMe read for 3 duplicate overflow misses, got delta=%llu",
              (unsigned long long)(ist.iouring_reads - before_ov.iouring_reads));
        CHECK(ist.dedup_saved == before_ov.dedup_saved + 2u,
              "expected reader dedup_saved += 2 on overflow duplicates, got delta=%llu",
              (unsigned long long)(ist.dedup_saved - before_ov.dedup_saved));
    }

    printf("  [PASS] test_ple_lru_cache_integration "
           "(odirect=%u iouring=%u lru_hits=%llu lru_misses=%llu "
           "iouring_reads=%llu dedup_saved=%llu overflows=%llu)\n",
           ist.odirect_active, ist.iouring_active,
           (unsigned long long)ist.lru_hits,
           (unsigned long long)ist.lru_misses,
           (unsigned long long)ist.iouring_reads,
           (unsigned long long)ist.dedup_saved,
           (unsigned long long)ist.overflows);

    ple_cache_destroy(cache);
    close(fd);
    return 0;
}

static int test_pread_and_buffered_fallbacks(const char *path,
                                             const uint8_t *truth,
                                             size_t file_len) {
    /* 1. Direct pread() fallback (simulating io_uring_setup returning ENOSYS/EPERM). */
    AwzealIoUringReader *r_pread = awzeal_iouring_reader_open(
        path, 64u, 88u, AWZEAL_IOURING_FLAG_DISABLE_URING
    );
    CHECK(r_pread != NULL, "pread fallback reader open failed");

    AwzealIoUringStats st;
    awzeal_iouring_reader_stats(r_pread, &st);
    CHECK(st.iouring_active == 0u, "expected iouring_active=0 in pread fallback");
    CHECK(st.odirect_active == 1u, "expected odirect_active=1 in O_DIRECT pread fallback");

    uint8_t dst_buf[64 * 88];
    AwzealIoReq reqs[64];
    for (uint32_t i = 0; i < 64u; i++) {
        uint64_t off = 19u + (uint64_t)(i % 16u) * 257u;
        reqs[i].file_off  = off;
        reqs[i].length    = 88u;
        reqs[i]._reserved = 0u;
        reqs[i].dst       = dst_buf + (size_t)i * 88u;
    }
    CHECK(awzeal_iouring_read_batch(r_pread, reqs, 64u) == 0, "pread fallback batch failed");
    for (uint32_t i = 0; i < 64u; i++) {
        CHECK(memcmp(reqs[i].dst, truth + reqs[i].file_off, 88u) == 0,
              "pread fallback row %u bit mismatch", i);
    }
    awzeal_iouring_reader_stats(r_pread, &st);
    CHECK(st.iouring_reads == 0u, "expected iouring_reads=0 in pread fallback");
    CHECK(st.pread_reads == 16u, "expected pread_reads=16, got %llu",
          (unsigned long long)st.pread_reads);
    CHECK(st.dedup_saved == 48u, "expected dedup_saved=48 in pread fallback, got %llu",
          (unsigned long long)st.dedup_saved);
    awzeal_iouring_reader_destroy(r_pread);

    /* 2. Buffered + pread() fallback through AwzealPleCache (simulating tmpfs/non-O_DIRECT). */
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    CHECK(fd >= 0, "open %s failed", path);
    const uint64_t ple_off   = 51u;
    const uint32_t row_bytes = 88u;
    const uint64_t ple_bytes = ((file_len - ple_off) / row_bytes) * row_bytes;

    AwzealPleCache *cache = ple_cache_create_ex(
        fd, 1, ple_off, ple_bytes, row_bytes,
        1024u * 1024u, 8u, 10u,
        64u,
        AWZEAL_IOURING_FLAG_DISABLE_URING |
        AWZEAL_IOURING_FLAG_DISABLE_DIRECT |
        AWZEAL_IOURING_FLAG_DONTNEED
    );
    CHECK(cache != NULL, "fallback ple_cache_create_ex failed");

    int32_t ids[32];
    uint8_t rows[32 * 88];
    for (int i = 0; i < 32; i++) ids[i] = (i % 16) * 5 + 1;
    CHECK(awzeal_ple_cache_get_batch(cache, ids, 32, rows, 0u, NULL) == 0,
          "fallback ple_cache_get_batch failed");
    for (int i = 0; i < 32; i++) {
        CHECK(memcmp(rows + (size_t)i * 88u, truth + ple_off + (uint64_t)ids[i] * 88u, 88u) == 0,
              "fallback cache row %d bit mismatch", i);
    }

    AwzealPleCacheIoStats ist;
    awzeal_ple_cache_io_stats(cache, &ist);
    CHECK(ist.iouring_active == 0u, "expected fallback iouring_active=0");
    CHECK(ist.odirect_active == 0u, "expected fallback odirect_active=0");
    CHECK(ist.iouring_reads == 0u, "expected fallback iouring_reads=0");
    CHECK(ist.pread_reads == 16u, "expected fallback pread_reads=16, got %llu",
          (unsigned long long)ist.pread_reads);
    CHECK(ist.dedup_saved == 16u, "expected fallback dedup_saved=16, got %llu",
          (unsigned long long)ist.dedup_saved);
    CHECK(ist.fadvise_drops >= 1u, "expected buffered fallback fadvise_drops >= 1");

    printf("  [PASS] test_pread_and_buffered_fallbacks "
           "(pread_reads=%llu dedup_saved=%llu fadvise_drops=%llu)\n",
           (unsigned long long)ist.pread_reads,
           (unsigned long long)ist.dedup_saved,
           (unsigned long long)ist.fadvise_drops);

    ple_cache_destroy(cache);
    close(fd);
    return 0;
}

int main(void) {
    /* 1 MiB + 373 bytes: deliberately NOT 4 KiB-aligned to stress O_DIRECT EOF handling */
    const size_t file_len = 1024u * 1024u + 373u;
    uint8_t *truth = (uint8_t *)malloc(file_len);
    if (!truth) {
        fprintf(stderr, "oom truth buffer\n");
        return 1;
    }
    fill_pattern(truth, file_len);

    char path[512];
    if (create_nvme_test_file(path, sizeof(path), truth, file_len) != 0) {
        fprintf(stderr, "failed to create NVMe test file\n");
        free(truth);
        return 1;
    }

    printf("Running awzeal PLE io_uring + O_DIRECT C11 test suite on %s (%zu bytes)...\n",
           path, file_len);

    int rc = 0;
    if (!rc) rc = test_unaligned_and_arbitrary_lengths(path, truth, file_len);
    if (!rc) rc = test_qd64_batching_and_dedup(path, truth, file_len);
    if (!rc) rc = test_ple_lru_cache_integration(path, truth, file_len);
    if (!rc) rc = test_pread_and_buffered_fallbacks(path, truth, file_len);

    unlink(path);
    free(truth);

    if (rc == 0) {
        printf("ALL 4 PLE io_uring + O_DIRECT + 4-WAY LRU TESTS PASSED!\n");
    }
    return rc;
}
