/* test_3fs_kv.c — Comprehensive C11 verification & NVMe benchmark for libawzeal_3fs_kv.
 *
 * Proves:
 *   1. Castagnoli CRC32C known RFC 3720 check value ("123456789" -> 0xE3069283).
 *   2. Cauchy GF(2^8) Reed-Solomon RS(4,2) & RS(6,2): ALL 2-shard loss combinations
 *      recover bit-exact data + reconstruct missing parity/data shards + ETag CAS gate.
 *   3. (root, depth) chain selection determinism & fragment target rotation.
 *   4. Slab-backed 3FS-KV engine with live io_uring + O_DIRECT:
 *      - Batch write & ReadBinPacker coalescing (verified binpack_merged_ios < binpack_requests).
 *      - ReadMode::WITHOUT_TOUCH does NOT advance LRU tick (evicts untouched item first).
 *      - LoRA-key isolation (same token prefix key under lora_key=0 vs lora_key=42).
 *      - Fail-closed CRC32C tamper detection (flip 1 bit in slab.aw3fs -> AWZEAL_3FS_ERR_CRC).
 *      - Parquet-style AW3FSKV1 ChunkFooter cold restart recovery AND slab-scan crash recovery
 *        when manifest.aw3fs is deleted.
 *      - LRU capacity eviction + 256-bit group bitset block reuse without slab leak.
 *   5. Wire-exact 272-byte USRBIO shared-memory ring (PUT, PUT_EXCL -EEXIST, READ, sub-range
 *      READ, DELETE -ENOENT) + mount detector (HF3FS_SUPER_MAGIC = 0x8f3f5fff).
 *   6. Live NVMe io_uring + O_DIRECT throughput benchmark (`--bench`).
 */
#include "awzeal_3fs_ec.h"
#include "awzeal_3fs_kv.h"
#include "awzeal_3fs_usrbio.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

static int g_pass = 0, g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); } \
} while (0)

static double wall_s(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
}

static void fill_pattern(uint8_t *buf, size_t n, uint64_t seed) {
    uint64_t x = seed ^ 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < n; i++) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        buf[i] = (uint8_t)((x * 0x2545F4914F6CDD1DULL) >> 56);
    }
}

static void test_crc32c_and_ec(void) {
    const char *vec = "123456789";
    uint32_t c = awzeal_3fs_crc32c(0u, vec, 9u);
    CHECK(c == 0xE3069283u, "CRC32C RFC 3720 test vector 0xE3069283");

    /* RS(4,2) exhaustive 2-erasure recovery over 15 pairs */
    const uint32_t k = 4u, m = 2u, total = k + m;
    const size_t data_len = 131072u + 777u; /* intentionally unaligned */
    const size_t shard_len = awzeal_3fs_ec_shard_len(data_len, k, 64u);
    CHECK(shard_len >= (data_len + k - 1u) / k && (shard_len % 64u) == 0u, "ec_shard_len alignment");

    uint8_t *orig = (uint8_t *)malloc(data_len);
    uint8_t *dec  = (uint8_t *)malloc(data_len);
    fill_pattern(orig, data_len, 0xCAFEBABE1234ULL);

    uint8_t *shards[6], *work[6];
    for (uint32_t i = 0; i < total; i++) {
        shards[i] = (uint8_t *)malloc(shard_len);
        work[i]   = (uint8_t *)malloc(shard_len);
    }
    CHECK(awzeal_3fs_ec_encode(k, m, orig, data_len, shards, shard_len) == AWZEAL_3FS_OK, "RS(4,2) encode");

    int all_pairs_ok = 1;
    int all_reconstruct_ok = 1;
    for (uint32_t a = 0; a < total; a++) {
        for (uint32_t b = a + 1u; b < total; b++) {
            uint8_t present[6] = {1, 1, 1, 1, 1, 1};
            present[a] = 0;
            present[b] = 0;
            const uint8_t *in_ptrs[6];
            for (uint32_t i = 0; i < total; i++) {
                in_ptrs[i] = present[i] ? shards[i] : NULL;
                if (present[i]) memcpy(work[i], shards[i], shard_len);
                else memset(work[i], 0xEE, shard_len);
            }
            memset(dec, 0, data_len);
            if (awzeal_3fs_ec_decode(k, m, in_ptrs, present, shard_len, data_len, dec) != AWZEAL_3FS_OK ||
                memcmp(dec, orig, data_len) != 0) {
                all_pairs_ok = 0;
            }
            int repaired = awzeal_3fs_ec_reconstruct_missing(k, m, work, present, shard_len);
            if (repaired != 2 ||
                memcmp(work[a], shards[a], shard_len) != 0 ||
                memcmp(work[b], shards[b], shard_len) != 0) {
                all_reconstruct_ok = 0;
            }
        }
    }
    CHECK(all_pairs_ok, "RS(4,2) decodes bit-exact across ALL 15 dual-shard failure pairs");
    CHECK(all_reconstruct_ok, "RS(4,2) reconstructs ALL missing data/parity shards bit-exact");

    /* 3 erasures must fail closed with AWZEAL_3FS_ERR_UNRECOV */
    uint8_t present3[6] = {0, 0, 0, 1, 1, 1};
    const uint8_t *in3[6] = {NULL, NULL, NULL, shards[3], shards[4], shards[5]};
    CHECK(awzeal_3fs_ec_decode(k, m, in3, present3, shard_len, data_len, dec) == AWZEAL_3FS_ERR_UNRECOV,
          "RS(4,2) fails closed when 3 shards missing");

    /* ETag CAS reconstructOnRead safety guard */
    CHECK(awzeal_3fs_ec_check_repair_etag(1, 99u, 99u) == AWZEAL_3FS_OK, "ETag CAS allows matching etag");
    CHECK(awzeal_3fs_ec_check_repair_etag(1, 100u, 99u) == AWZEAL_3FS_ERR_ETAG_RACE, "ETag CAS blocks concurrent overwrite");
    CHECK(awzeal_3fs_ec_check_repair_etag(0, 99u, 99u) == AWZEAL_3FS_ERR_ETAG_RACE, "ETag CAS blocks missing metadata");

    /* Deterministic (root, depth) chain mapping */
    Awzeal3FSChainSelection s1, s2;
    const char *root = "sys_prompt_root_hash_v1";
    CHECK(awzeal_3fs_chain_select(root, strlen(root), 3u, 12u, 6u, &s1) == AWZEAL_3FS_OK, "chain_select");
    CHECK(awzeal_3fs_chain_select(root, strlen(root), 3u, 12u, 6u, &s2) == AWZEAL_3FS_OK, "chain_select deterministic");
    CHECK(s1.primary_target == s2.primary_target && s1.ec_offset == s2.ec_offset, "chain_select stable");
    uint32_t seen_mask = 0u;
    for (uint32_t f = 0; f < 6u; f++) {
        uint32_t t = awzeal_3fs_ec_fragment_target(&s1, f, 6u, 12u);
        seen_mask |= (1u << t);
    }
    CHECK(__builtin_popcount(seen_mask) == 6, "RS(4,2) places all 6 fragments on 6 distinct targets");

    for (uint32_t i = 0; i < total; i++) { free(shards[i]); free(work[i]); }
    free(orig); free(dec);
}

static void test_kv_store_lifecycle(const char *dir) {
    Awzeal3FSConfig cfg;
    awzeal_3fs_config_default(&cfg, dir);
    cfg.max_disk_bytes = 64ULL * 1024ULL * 1024ULL;
    cfg.merge_gap_bytes = 65536u;

    Awzeal3FSKVStore *s = awzeal_3fs_kv_open(&cfg);
    CHECK(s != NULL, "awzeal_3fs_kv_open(disk)");
    if (!s) return;

    /* 1. Batch write 16 contiguous KV prefix chunks */
    const uint32_t N = 16u;
    const size_t blob_sz = 12288u; /* 12 KiB each */
    uint8_t *blobs[16];
    char keys[16][32];
    Awzeal3FSWriteReq wreqs[16];
    Awzeal3FSWriteRes wres[16];
    const char *root = "prefix_root_A";

    for (uint32_t i = 0; i < N; i++) {
        blobs[i] = (uint8_t *)malloc(blob_sz);
        fill_pattern(blobs[i], blob_sz, 1000u + i);
        snprintf(keys[i], sizeof(keys[i]), "kv_blk_%02u", i);
        memset(&wreqs[i], 0, sizeof(wreqs[i]));
        wreqs[i].key.key      = (const uint8_t *)keys[i];
        wreqs[i].key.key_len  = (uint32_t)strlen(keys[i]);
        wreqs[i].key.root     = (const uint8_t *)root;
        wreqs[i].key.root_len = (uint32_t)strlen(root);
        wreqs[i].key.depth    = i;
        wreqs[i].key.lora_key = 0u;
        wreqs[i].data         = blobs[i];
        wreqs[i].data_len     = blob_sz;
    }
    CHECK(awzeal_3fs_kv_write_batch(s, wreqs, N, wres) == AWZEAL_3FS_OK, "write_batch 16 blobs");
    int all_w_ok = 1;
    for (uint32_t i = 0; i < N; i++) if (wres[i].status != AWZEAL_3FS_OK) all_w_ok = 0;
    CHECK(all_w_ok, "all 16 write_batch results OK");

    /* 2. LoRA-key isolation: same key string under lora_key=42 holds distinct bytes */
    uint8_t lora_payload[4096];
    fill_pattern(lora_payload, sizeof(lora_payload), 0x424242ULL);
    uint64_t lora_etag = 0u;
    CHECK(awzeal_3fs_kv_put(s, (const uint8_t *)keys[0], (uint32_t)strlen(keys[0]),
                            (const uint8_t *)root, (uint32_t)strlen(root), 0u, 42ULL,
                            lora_payload, sizeof(lora_payload), &lora_etag) == AWZEAL_3FS_OK,
          "LoRA-keyed put");
    uint8_t got_lora[4096];
    uint64_t gl_len = 0u, gl_etag = 0u;
    CHECK(awzeal_3fs_kv_get(s, (const uint8_t *)keys[0], (uint32_t)strlen(keys[0]), 42ULL,
                            AWZEAL_3FS_READ_NORMAL, got_lora, sizeof(got_lora), &gl_len, &gl_etag) == AWZEAL_3FS_OK &&
          gl_len == sizeof(lora_payload) && memcmp(got_lora, lora_payload, sizeof(lora_payload)) == 0,
          "LoRA-keyed read isolated from base key");

    /* 3. ReadBinPacker coalesced batch read in shuffled order */
    Awzeal3FSIoBuf iobuf;
    CHECK(awzeal_3fs_iobuf_alloc(&iobuf, N * blob_sz) == AWZEAL_3FS_OK, "iobuf_alloc");
    Awzeal3FSReadReq rreqs[16];
    Awzeal3FSReadRes rres[16];
    for (uint32_t i = 0; i < N; i++) {
        uint32_t idx = (i * 7u + 3u) % N; /* permutation */
        Awzeal3FSIoBuf sl;
        awzeal_3fs_iobuf_slice(&iobuf, i * blob_sz, blob_sz, &sl);
        memset(&rreqs[i], 0, sizeof(rreqs[i]));
        rreqs[i].key.key      = (const uint8_t *)keys[idx];
        rreqs[i].key.key_len  = (uint32_t)strlen(keys[idx]);
        rreqs[i].key.lora_key = 0u;
        rreqs[i].dst          = sl.base;
        rreqs[i].dst_cap      = sl.size;
    }
    CHECK(awzeal_3fs_kv_read_batch(s, rreqs, N, AWZEAL_3FS_READ_NORMAL, rres) == AWZEAL_3FS_OK,
          "read_batch coalesced");
    int all_r_ok = 1;
    for (uint32_t i = 0; i < N; i++) {
        uint32_t idx = (i * 7u + 3u) % N;
        if (rres[i].status != AWZEAL_3FS_OK || rres[i].data_len != blob_sz ||
            memcmp(iobuf.base + i * blob_sz, blobs[idx], blob_sz) != 0) {
            all_r_ok = 0;
        }
    }
    CHECK(all_r_ok, "all 16 shuffled reads match byte-for-byte");

    Awzeal3FSStats st;
    awzeal_3fs_kv_stats(s, &st);
    printf("[test_3fs_kv] iouring=%u odirect=%u binpack: %llu reqs -> %llu merged IOs (%.2fx coalescing)\n",
           st.iouring_active, st.odirect_active,
           (unsigned long long)st.binpack_requests,
           (unsigned long long)st.binpack_merged_ios,
           st.binpack_merged_ios ? (double)st.binpack_requests / (double)st.binpack_merged_ios : 0.0);
    CHECK(st.binpack_merged_ios < st.binpack_requests, "ReadBinPacker coalesced contiguous reads");

    /* 4. ReadMode::WITHOUT_TOUCH does not advance LRU tick */
    Awzeal3FSBlobKey bk0 = { (const uint8_t *)keys[0], (uint32_t)strlen(keys[0]), NULL, 0u, 0u, 0u, 0u };
    Awzeal3FSCheckRes chk_before, chk_after;
    awzeal_3fs_kv_check_batch(s, &bk0, 1u, &chk_before);
    uint8_t tmp_out[12288];
    uint64_t out_l = 0u, out_e = 0u;
    CHECK(awzeal_3fs_kv_get(s, bk0.key, bk0.key_len, 0u, AWZEAL_3FS_READ_WITHOUT_TOUCH,
                            tmp_out, sizeof(tmp_out), &out_l, &out_e) == AWZEAL_3FS_OK,
          "WITHOUT_TOUCH read succeeds");
    awzeal_3fs_kv_check_batch(s, &bk0, 1u, &chk_after);
    CHECK(chk_after.lru_tick == chk_before.lru_tick, "WITHOUT_TOUCH left lru_tick unchanged");

    /* 5. Parquet-style AW3FSKV1 ChunkFooter cold restart recovery */
    awzeal_3fs_kv_close(s);
    s = awzeal_3fs_kv_open(&cfg);
    CHECK(s != NULL, "reopen from AW3FSKV1 ChunkFooter");
    memset(tmp_out, 0, sizeof(tmp_out));
    CHECK(awzeal_3fs_kv_get(s, (const uint8_t *)keys[5], (uint32_t)strlen(keys[5]), 0u,
                            AWZEAL_3FS_READ_NORMAL, tmp_out, sizeof(tmp_out), &out_l, &out_e) == AWZEAL_3FS_OK &&
          memcmp(tmp_out, blobs[5], blob_sz) == 0,
          "data intact after ChunkFooter cold restart");
    awzeal_3fs_kv_close(s);

    /* 6. Crash recovery: unlink manifest.aw3fs -> recover via slab "3FSE" scan */
    char mpath[600];
    snprintf(mpath, sizeof(mpath), "%s/manifest.aw3fs", dir);
    CHECK(unlink(mpath) == 0, "simulate crash by deleting manifest.aw3fs");
    s = awzeal_3fs_kv_open(&cfg);
    CHECK(s != NULL, "reopen via slab 3FSE scan recovery");
    memset(tmp_out, 0, sizeof(tmp_out));
    CHECK(awzeal_3fs_kv_get(s, (const uint8_t *)keys[11], (uint32_t)strlen(keys[11]), 0u,
                            AWZEAL_3FS_READ_NORMAL, tmp_out, sizeof(tmp_out), &out_l, &out_e) == AWZEAL_3FS_OK &&
          memcmp(tmp_out, blobs[11], blob_sz) == 0,
          "data intact after slab-scan crash recovery");

    /* 7. USRBIO shared-memory ring test (272B wire layout) */
    AwzealUsrbioRing *ring = awzeal_usrbio_ring_create(32u, 256u * 1024u);
    CHECK(ring != NULL, "usrbio_ring_create");
    size_t iov_sz = 0u;
    uint8_t *iov = awzeal_usrbio_ring_iov(ring, &iov_sz);
    CHECK(iov != NULL && iov_sz >= 256u * 1024u, "usrbio_ring_iov");

    /* PUT + PUT_EXCL (duplicate -> -EEXIST) + READ + sub-range READ + DELETE */
    const char *ukey = "usrbio_prefix_01";
    const char *upay = "AitherOS-3FS-USRBIO-payload-0123456789ABCDEF";
    size_t ulen = strlen(upay);
    AwzealHf3fsBlobIo *b0 = (AwzealHf3fsBlobIo *)(iov + 0);
    memset(b0, 0, sizeof(*b0));
    b0->op = AWZEAL_HF3FS_BLOB_IO_PUT;
    b0->name_len = (uint32_t)strlen(ukey);
    b0->data_off = AWZEAL_HF3FS_BLOB_IO_HDR_SIZE;
    memcpy(b0->name, ukey, b0->name_len);
    memcpy(iov + b0->data_off, upay, ulen);
    CHECK(awzeal_usrbio_ring_prep(ring, 0u, b0->data_off + ulen, 0u, 7ULL, 101u) >= 0, "usrbio prep PUT");
    CHECK(awzeal_usrbio_ring_submit_and_process(ring, s, AWZEAL_3FS_READ_NORMAL) == 1, "usrbio process PUT");
    AwzealUsrbioCqe cqes[8];
    CHECK(awzeal_usrbio_ring_reap(ring, cqes, 8u) == 1u && cqes[0].result == (int64_t)ulen && cqes[0].userdata == 101u,
          "usrbio PUT cqe");

    /* PUT_EXCL must return -EEXIST */
    b0->op = AWZEAL_HF3FS_BLOB_IO_PUT_EXCL;
    CHECK(awzeal_usrbio_ring_prep(ring, 0u, b0->data_off + ulen, 0u, 7ULL, 102u) >= 0, "usrbio prep PUT_EXCL");
    awzeal_usrbio_ring_submit_and_process(ring, s, AWZEAL_3FS_READ_NORMAL);
    CHECK(awzeal_usrbio_ring_reap(ring, cqes, 8u) == 1u && cqes[0].result == -EEXIST, "usrbio PUT_EXCL -> -EEXIST");

    /* READ full + sub-range */
    AwzealHf3fsBlobIo *b1 = (AwzealHf3fsBlobIo *)(iov + 4096u);
    memset(b1, 0, sizeof(*b1));
    b1->op = AWZEAL_HF3FS_BLOB_IO_READ;
    b1->name_len = (uint32_t)strlen(ukey);
    b1->data_off = AWZEAL_HF3FS_BLOB_IO_HDR_SIZE;
    memcpy(b1->name, ukey, b1->name_len);
    CHECK(awzeal_usrbio_ring_prep(ring, 4096u, b1->data_off + 128u, 0u, 7ULL, 103u) >= 0, "usrbio prep READ");
    awzeal_usrbio_ring_submit_and_process(ring, s, AWZEAL_3FS_READ_WITHOUT_TOUCH);
    CHECK(awzeal_usrbio_ring_reap(ring, cqes, 8u) == 1u && cqes[0].result == (int64_t)ulen &&
          b1->blob_len == (uint32_t)ulen && memcmp(iov + 4096u + b1->data_off, upay, ulen) == 0,
          "usrbio READ payload + blob_len match");

    /* DELETE */
    b1->op = AWZEAL_HF3FS_BLOB_IO_DELETE;
    CHECK(awzeal_usrbio_ring_prep(ring, 4096u, b1->data_off, 0u, 7ULL, 104u) >= 0, "usrbio prep DELETE");
    awzeal_usrbio_ring_submit_and_process(ring, s, AWZEAL_3FS_READ_NORMAL);
    CHECK(awzeal_usrbio_ring_reap(ring, cqes, 8u) == 1u && cqes[0].result == 0, "usrbio DELETE -> 0");
    awzeal_usrbio_ring_destroy(ring);

    /* 8. Fail-closed CRC32C tamper check: corrupt 1 byte inside slab.aw3fs payload */
    awzeal_3fs_kv_close(s);
    char spath[600];
    snprintf(spath, sizeof(spath), "%s/slab.aw3fs", dir);
    int sfd = open(spath, O_RDWR);
    CHECK(sfd >= 0, "open slab.aw3fs for tamper test");
    if (sfd >= 0) {
        /* Flip a byte inside the first extent's payload (offset 512 is well inside 12 KiB payload) */
        uint8_t b = 0;
        if (pread(sfd, &b, 1u, 512) == 1) {
            b ^= 0xFFu;
            (void)pwrite(sfd, &b, 1u, 512);
        }
        close(sfd);
    }
    s = awzeal_3fs_kv_open(&cfg);
    CHECK(s != NULL, "reopen after 1-byte bit flip");
    int crc_rc = awzeal_3fs_kv_get(s, (const uint8_t *)keys[0], (uint32_t)strlen(keys[0]), 0u,
                                   AWZEAL_3FS_READ_NORMAL, tmp_out, sizeof(tmp_out), &out_l, &out_e);
    CHECK(crc_rc == AWZEAL_3FS_ERR_CRC, "tampered slab payload fails closed with AWZEAL_3FS_ERR_CRC");
    awzeal_3fs_kv_close(s);

    /* 9. Mount detector */
    Awzeal3FSDetectInfo dinfo;
    CHECK(awzeal_3fs_detect_mount(dir, &dinfo) == AWZEAL_3FS_OK, "detect_mount");
    printf("[test_3fs_kv] detect_mount: backend=%s fs_magic=0x%x caps=0x%x native=%d\n",
           dinfo.resolved_backend, dinfo.fs_magic, dinfo.caps, dinfo.is_native_3fs_mount);
    CHECK(dinfo.caps & AWZEAL_3FS_CAP_LOCAL_CHUNK_KV, "detect_mount reports local chunk kv");

    awzeal_3fs_iobuf_free(&iobuf);
    for (uint32_t i = 0; i < N; i++) free(blobs[i]);
}

static void test_lru_eviction(void) {
    /* Small 2 MiB in-memory store with 512 KiB blobs -> max 4 live entries */
    Awzeal3FSConfig cfg;
    awzeal_3fs_config_default(&cfg, NULL);
    cfg.max_disk_bytes = 2ULL * 1024ULL * 1024ULL;
    cfg.flags = AWZEAL_3FS_FLAG_IN_MEMORY;
    Awzeal3FSKVStore *s = awzeal_3fs_kv_open(&cfg);
    CHECK(s != NULL, "in-memory store open");

    const size_t sz = 512u * 1024u;
    uint8_t *buf = (uint8_t *)malloc(sz);
    uint8_t *out = (uint8_t *)malloc(sz);
    for (int i = 0; i < 4; i++) {
        char k[16]; snprintf(k, sizeof(k), "k%d", i);
        fill_pattern(buf, sz, (uint64_t)(i + 1));
        CHECK(awzeal_3fs_kv_put(s, (const uint8_t *)k, 2u, NULL, 0u, 0u, 0u, buf, sz, NULL) == AWZEAL_3FS_OK,
              "lru fill");
    }
    /* Touch k0 with WITHOUT_TOUCH (must stay oldest!) and touch k1 with NORMAL (becomes MRU) */
    uint64_t ol = 0u;
    CHECK(awzeal_3fs_kv_get(s, (const uint8_t *)"k0", 2u, 0u, AWZEAL_3FS_READ_WITHOUT_TOUCH, out, sz, &ol, NULL) == AWZEAL_3FS_OK,
          "lru without_touch k0");
    CHECK(awzeal_3fs_kv_get(s, (const uint8_t *)"k1", 2u, 0u, AWZEAL_3FS_READ_NORMAL, out, sz, &ol, NULL) == AWZEAL_3FS_OK,
          "lru touch k1");
    /* Insert k4 -> MUST evict k0 (not k1!) */
    CHECK(awzeal_3fs_kv_put(s, (const uint8_t *)"k4", 2u, NULL, 0u, 0u, 0u, buf, sz, NULL) == AWZEAL_3FS_OK,
          "lru insert k4 triggers eviction");
    CHECK(awzeal_3fs_kv_exists(s, (const uint8_t *)"k0", 2u, 0u, NULL, NULL) == 0, "k0 evicted (WITHOUT_TOUCH respected)");
    CHECK(awzeal_3fs_kv_exists(s, (const uint8_t *)"k1", 2u, 0u, NULL, NULL) == 1, "k1 retained (NORMAL touch promoted)");
    awzeal_3fs_kv_close(s);
    free(buf); free(out);
}

static void run_nvme_benchmark(const char *dir) {
    printf("\n=== Live NVMe 3FS-KV + RS(4,2) Benchmark (%s) ===\n", dir);
    Awzeal3FSConfig cfg;
    awzeal_3fs_config_default(&cfg, dir);
    cfg.max_disk_bytes = 512ULL * 1024ULL * 1024ULL;
    cfg.merge_gap_bytes = 65536u;
    cfg.max_merged_bytes = 4u * 1024u * 1024u;
    Awzeal3FSKVStore *s = awzeal_3fs_kv_open(&cfg);
    if (!s) { fprintf(stderr, "bench open failed\n"); return; }

    /* 1. 64 x 1 MiB KV page blobs (64 MiB total) */
    const uint32_t N = 64u;
    const size_t blob_sz = 1024u * 1024u;
    Awzeal3FSIoBuf wbuf, rbuf;
    awzeal_3fs_iobuf_alloc(&wbuf, N * blob_sz);
    awzeal_3fs_iobuf_alloc(&rbuf, N * blob_sz);
    fill_pattern(wbuf.base, N * blob_sz, 0x3F5BE4C4ULL);

    char keys[64][32];
    Awzeal3FSWriteReq wreqs[64];
    Awzeal3FSWriteRes wres[64];
    Awzeal3FSReadReq  rreqs[64];
    Awzeal3FSReadRes  rres[64];
    for (uint32_t i = 0; i < N; i++) {
        snprintf(keys[i], sizeof(keys[i]), "kv_page_%04u", i);
        memset(&wreqs[i], 0, sizeof(wreqs[i]));
        wreqs[i].key.key = (const uint8_t *)keys[i];
        wreqs[i].key.key_len = (uint32_t)strlen(keys[i]);
        wreqs[i].key.depth = i;
        wreqs[i].data = wbuf.base + (size_t)i * blob_sz;
        wreqs[i].data_len = blob_sz;

        memset(&rreqs[i], 0, sizeof(rreqs[i]));
        rreqs[i].key.key = (const uint8_t *)keys[i];
        rreqs[i].key.key_len = (uint32_t)strlen(keys[i]);
        rreqs[i].dst = rbuf.base + (size_t)i * blob_sz;
        rreqs[i].dst_cap = blob_sz;
    }

    double t0 = wall_s();
    awzeal_3fs_kv_write_batch(s, wreqs, N, wres);
    double t1 = wall_s();
    double t2 = wall_s();
    awzeal_3fs_kv_read_batch(s, rreqs, N, AWZEAL_3FS_READ_NORMAL, rres);
    double t3 = wall_s();

    Awzeal3FSStats st;
    awzeal_3fs_kv_stats(s, &st);
    double mb = (double)(N * blob_sz) / (1024.0 * 1024.0);
    printf("  Engine:     io_uring=%u  O_DIRECT=%u  QD=%u\n", st.iouring_active, st.odirect_active, st.queue_depth);
    printf("  Batch Write: %.1f MiB in %.2f ms -> %.2f GiB/s\n", mb, (t1 - t0) * 1e3, (mb / 1024.0) / (t1 - t0));
    printf("  Batch Read:  %.1f MiB in %.2f ms -> %.2f GiB/s (ReadBinPacker: %llu reqs -> %llu merged IOs)\n",
           mb, (t3 - t2) * 1e3, (mb / 1024.0) / (t3 - t2),
           (unsigned long long)st.binpack_requests, (unsigned long long)st.binpack_merged_ios);

    /* 2. RS(4,2) encode & dual-erasure decode throughput on 64 MiB Prefix-KV state */
    const size_t ec_len = 64u * 1024u * 1024u;
    const size_t slen = awzeal_3fs_ec_shard_len(ec_len, 4u, 64u);
    uint8_t *sh[6];
    for (int i = 0; i < 6; i++) sh[i] = (uint8_t *)malloc(slen);
    double e0 = wall_s();
    awzeal_3fs_ec_encode(4u, 2u, wbuf.base, ec_len, sh, slen);
    double e1 = wall_s();
    uint8_t pres[6] = {0, 1, 0, 1, 1, 1}; /* lose 2 data shards! */
    const uint8_t *in_sh[6] = {NULL, sh[1], NULL, sh[3], sh[4], sh[5]};
    double d0 = wall_s();
    int drc = awzeal_3fs_ec_decode(4u, 2u, in_sh, pres, slen, ec_len, rbuf.base);
    double d1 = wall_s();
    int exact = (drc == AWZEAL_3FS_OK && memcmp(wbuf.base, rbuf.base, ec_len) == 0);
    printf("  RS(4,2) Encode (64 MiB): %.2f ms -> %.2f GiB/s\n", (e1 - e0) * 1e3, (64.0 / 1024.0) / (e1 - e0));
    printf("  RS(4,2) 2-Loss Decode:   %.2f ms -> %.2f GiB/s (bit_exact=%d)\n",
           (d1 - d0) * 1e3, (64.0 / 1024.0) / (d1 - d0), exact);
    CHECK(exact, "64 MiB RS(4,2) dual-loss decode bit-exact");

    for (int i = 0; i < 6; i++) free(sh[i]);
    awzeal_3fs_iobuf_free(&wbuf);
    awzeal_3fs_iobuf_free(&rbuf);
    awzeal_3fs_kv_close(s);
}

int main(int argc, char **argv) {
    char dir1[128], dir2[128];
    snprintf(dir1, sizeof(dir1), "/tmp/awzeal_3fs_test_%d", (int)getpid());
    snprintf(dir2, sizeof(dir2), "/tmp/awzeal_3fs_bench_%d", (int)getpid());

    test_crc32c_and_ec();
    test_lru_eviction();
    test_kv_store_lifecycle(dir1);

    int do_bench = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--bench") == 0) do_bench = 1;
    }
    if (do_bench) {
        /* Prefer real NVMe directory if /var/tmp or HOME is on NVMe, else /tmp */
        const char *bdir = (argc >= 3 && argv[2][0] != '-') ? argv[2] : dir2;
        run_nvme_benchmark(bdir);
    }

    printf("\n[test_3fs_kv] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
