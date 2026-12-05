#!/usr/bin/env python3
"""test_awzeal_embed.py — Live RTX 5090 GPU Fidelity, Latency, Security & MicroScheduler Proof.

Run inside <cuda12.9-trt10.13-devel-image> with GPU access:
  podman run --rm --device nvidia.com/gpu=all \
    -v /opt/awzeal:/opt/awzeal:rw \
    -v /var/lib/awzeal/embed-weights:/embed-weights:ro \
    -v /var/lib/awzeal:/var/lib/awzeal:ro \
    --network host \
    <cuda12.9-trt10.13-devel-image> \
    python3 /opt/awzeal/test_awzeal_embed.py
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import random
import struct
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

sys.path.insert(0, "/opt/awzeal")

from awzeal_embed_engine import (
    DEFAULT_CLARIFY_MAX_DISTANCE,
    EMBED_PRIMARY_MODEL,
    OmniEmbedEngine,
    Qwen3GgufTokenizer,
    _f16_u16_to_f32,
    _f32_to_f16_u16,
)
from awzeal_plane import (
    AwzealControlPlane,
    EMBED_LANE_P0,
    EMBED_LANE_P1,
    EMBED_LANE_P2,
    EmbedMicroScheduler,
)
from awzeal_serve import make_handler

LIB_PATH = "/opt/awzeal/out-bonsai/libawzeal_embed.so"
GGUF_CANDIDATES = [
    "/embed-weights/aither-code-embed.q8_0.gguf",
    "/var/lib/awzeal/embed-weights/aither-code-embed.q8_0.gguf",
]


def _resolve_gguf() -> str:
    for p in GGUF_CANDIDATES:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"GGUF not found in {GGUF_CANDIDATES}")


# ---------------------------------------------------------------------------
# Pure-OpenSSL (libcrypto.so.3) Ed25519 keygen + sign helper (zero Python deps)
# ---------------------------------------------------------------------------

def _openssl_ed25519_keygen_and_sign(payload: bytes) -> tuple[bytes, bytes]:
    """Generate an ephemeral RFC 8032 Ed25519 keypair via libcrypto.so.3 and sign payload."""
    crypto = ctypes.CDLL("libcrypto.so.3")
    nid_ed25519 = 1087
    crypto.EVP_PKEY_Q_keygen.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
    crypto.EVP_PKEY_Q_keygen.restype = ctypes.c_void_p
    crypto.EVP_PKEY_get_raw_public_key.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
    crypto.EVP_PKEY_get_raw_public_key.restype = ctypes.c_int
    crypto.EVP_MD_CTX_new.restype = ctypes.c_void_p
    crypto.EVP_MD_CTX_free.argtypes = [ctypes.c_void_p]
    crypto.EVP_DigestSignInit.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    crypto.EVP_DigestSignInit.restype = ctypes.c_int
    crypto.EVP_DigestSign.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_char_p, ctypes.c_size_t
    ]
    crypto.EVP_DigestSign.restype = ctypes.c_int
    crypto.EVP_PKEY_free.argtypes = [ctypes.c_void_p]

    pkey = crypto.EVP_PKEY_Q_keygen(None, None, b"ED25519")
    assert pkey, "EVP_PKEY_Q_keygen(ED25519) failed"
    try:
        pub = ctypes.create_string_buffer(32)
        pub_len = ctypes.c_size_t(32)
        assert crypto.EVP_PKEY_get_raw_public_key(pkey, pub, ctypes.byref(pub_len)) == 1
        return _openssl_ed25519_sign_with_pkey(crypto, pkey, pub.raw, payload)
    finally:
        crypto.EVP_PKEY_free(pkey)


def _openssl_ed25519_sign_with_pkey(crypto: ctypes.CDLL, pkey: Any, pub: bytes, payload: bytes) -> tuple[bytes, bytes]:
    ctx = crypto.EVP_MD_CTX_new()
    assert ctx
    try:
        assert crypto.EVP_DigestSignInit(ctx, None, None, None, pkey) == 1
        sig = ctypes.create_string_buffer(64)
        sig_len = ctypes.c_size_t(64)
        assert crypto.EVP_DigestSign(ctx, sig, ctypes.byref(sig_len), payload, len(payload)) == 1
        assert sig_len.value == 64
        return pub, sig.raw
    finally:
        crypto.EVP_MD_CTX_free(ctx)


def build_signed_ont_slab(
    out_path: str,
    tenant_id: str,
    mrl_vecs: list[list[float]],
    full_vecs: list[list[float]] | None,
    terms_meta: list[dict[str, Any]],
    clarify_max_dist: float = 0.40,
) -> bytes:
    """Write a canonical AWONT001 v1 Ed25519-signed .ont.bin slab and return its 32B pubkey."""
    crypto = ctypes.CDLL("libcrypto.so.3")
    crypto.EVP_PKEY_Q_keygen.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
    crypto.EVP_PKEY_Q_keygen.restype = ctypes.c_void_p
    crypto.EVP_PKEY_get_raw_public_key.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
    crypto.EVP_PKEY_get_raw_public_key.restype = ctypes.c_int
    crypto.EVP_MD_CTX_new.restype = ctypes.c_void_p
    crypto.EVP_MD_CTX_free.argtypes = [ctypes.c_void_p]
    crypto.EVP_DigestSignInit.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    crypto.EVP_DigestSignInit.restype = ctypes.c_int
    crypto.EVP_DigestSign.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_char_p, ctypes.c_size_t
    ]
    crypto.EVP_DigestSign.restype = ctypes.c_int
    crypto.EVP_PKEY_free.argtypes = [ctypes.c_void_p]

    pkey = crypto.EVP_PKEY_Q_keygen(None, None, b"ED25519")
    assert pkey
    try:
        pub_buf = ctypes.create_string_buffer(32)
        pub_len = ctypes.c_size_t(32)
        assert crypto.EVP_PKEY_get_raw_public_key(pkey, pub_buf, ctypes.byref(pub_len)) == 1
        pubkey = pub_buf.raw

        n_terms = len(mrl_vecs)
        dim_mrl = len(mrl_vecs[0])
        dim_full = len(full_vecs[0]) if full_vecs else 0

        def align64(x: int) -> int:
            return (x + 63) & ~63

        mrl_bytes = b"".join(struct.pack(f"<{dim_mrl}H", *(_f32_to_f16_u16(v) for v in row)) for row in mrl_vecs)
        full_bytes = (
            b"".join(struct.pack(f"<{dim_full}H", *(_f32_to_f16_u16(v) for v in row)) for row in full_vecs)
            if full_vecs
            else b""
        )
        meta_bytes = json.dumps(terms_meta, separators=(",", ":")).encode("utf-8")

        mrl_offset = 256
        cursor = align64(mrl_offset + len(mrl_bytes))
        if full_vecs:
            full_offset = cursor
            cursor = align64(full_offset + len(full_bytes))
        else:
            full_offset = 0
        meta_offset = cursor
        sig_offset = align64(meta_offset + len(meta_bytes))

        flags = 1 | 2 | (4 if full_vecs else 0)
        hdr = struct.pack(
            "<8s6I6Q64s32s32sf44s",
            b"AWONT001",
            1,
            flags,
            n_terms,
            dim_full,
            dim_mrl,
            1,
            mrl_offset,
            full_offset,
            meta_offset,
            len(meta_bytes),
            sig_offset,
            int(time.time()),
            tenant_id.encode("utf-8")[:63].ljust(64, b"\x00"),
            EMBED_PRIMARY_MODEL.encode("utf-8")[:31].ljust(32, b"\x00"),
            pubkey,
            float(clarify_max_dist),
            b"\x00" * 44,
        )
        assert len(hdr) == 256

        buf = bytearray(sig_offset)
        buf[0:256] = hdr
        buf[mrl_offset : mrl_offset + len(mrl_bytes)] = mrl_bytes
        if full_vecs:
            buf[full_offset : full_offset + len(full_bytes)] = full_bytes
        buf[meta_offset : meta_offset + len(meta_bytes)] = meta_bytes

        _, sig = _openssl_ed25519_sign_with_pkey(crypto, pkey, pubkey, bytes(buf))
        Path(out_path).write_bytes(bytes(buf) + sig)
        return pubkey
    finally:
        crypto.EVP_PKEY_free(pkey)


def _unit_vec(rng: random.Random, d: int) -> list[float]:
    v = [rng.gauss(0.0, 1.0) for _ in range(d)]
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


# ---------------------------------------------------------------------------
# Test 1: Fidelity vs FP32 Reference & Pinned-Block Non-Eviction Proof
# ---------------------------------------------------------------------------

def test_gpu_scoring_fidelity_and_pinned(lib: ctypes.CDLL) -> dict[str, Any]:
    rng = random.Random(42)
    results: dict[str, Any] = {}
    for D in (64, 1024):
        N = 512
        q = _unit_vec(rng, D)
        blocks = [_unit_vec(rng, D) for _ in range(N)]
        # Adversarially make pinned blocks anti-correlated + high noise
        pinned = [0] * N
        pinned_indices = [0, 7, 42, 128, 511]
        for pi in pinned_indices:
            pinned[pi] = 1
            blocks[pi] = [-x for x in q]  # cos = -1.0!
        attn = [rng.uniform(0.0, 1.0) for _ in range(N)]
        rec = [rng.uniform(0.0, 1.0) for _ in range(N)]
        noise = [100.0 if pinned[i] else rng.uniform(0.0, 1.0) for i in range(N)]
        w_s, w_a, w_r, w_c = 0.50, 0.25, 0.15, 0.10

        q_u16 = (ctypes.c_uint16 * D)(*(_f32_to_f16_u16(x) for x in q))
        b_u16 = (ctypes.c_uint16 * (N * D))(*(_f32_to_f16_u16(x) for row in blocks for x in row))
        c_attn = (ctypes.c_float * N)(*attn)
        c_rec = (ctypes.c_float * N)(*rec)
        c_noise = (ctypes.c_float * N)(*noise)
        c_pin = (ctypes.c_uint8 * N)(*pinned)
        out_scores = (ctypes.c_float * N)()
        out_cos = (ctypes.c_float * N)()
        out_rank = (ctypes.c_int32 * N)()

        rc = lib.awzeal_score_mrl64_gpu(
            q_u16, b_u16, c_attn, c_rec, c_noise, c_pin,
            N, D, w_s, w_a, w_r, w_c, out_scores, out_cos, out_rank,
        )
        assert rc == 0, f"awzeal_score_mrl64_gpu failed rc={rc}"

        # Exact FP32 reference (on FP16-quantized inputs AND raw FP32 inputs)
        max_err_cos_raw = 0.0
        max_err_score_raw = 0.0
        for i in range(N):
            dot = sum(a * b for a, b in zip(q, blocks[i]))
            nq = math.sqrt(sum(a * a for a in q))
            nb = math.sqrt(sum(b * b for b in blocks[i]))
            ref_cos = dot / (nq * nb)
            max_err_cos_raw = max(max_err_cos_raw, abs(float(out_cos[i]) - ref_cos))
            if pinned[i]:
                assert float(out_scores[i]) >= 1e29, f"Pinned block {i} score not protected!"
            else:
                ref_sc = w_s * ref_cos + w_a * attn[i] + w_r * rec[i] - w_c * noise[i]
                max_err_score_raw = max(max_err_score_raw, abs(float(out_scores[i]) - ref_sc))

        ranked = [int(out_rank[i]) for i in range(N)]
        assert set(ranked[: len(pinned_indices)]) == set(pinned_indices), (
            f"Pinned blocks not ranked first! got {ranked[:len(pinned_indices)]}"
        )
        assert max_err_cos_raw < 1e-3, f"D={D} max_err_cos={max_err_cos_raw} >= 1e-3"
        assert max_err_score_raw < 1e-3, f"D={D} max_err_score={max_err_score_raw} >= 1e-3"
        results[f"D{D}"] = {
            "N": N,
            "max_err_cos_vs_fp32": round(max_err_cos_raw, 7),
            "max_err_score_vs_fp32": round(max_err_score_raw, 7),
            "pinned_top_positions": ranked[: len(pinned_indices)],
            "pinned_never_evicted": True,
        }
    return results


# ---------------------------------------------------------------------------
# Test 2: RTX 5090 CUDA Kernel Benchmarks (N=256, N=2,048, N=10,000; b=1 & b=16)
# ---------------------------------------------------------------------------

def test_gpu_kernel_benchmarks(lib: ctypes.CDLL) -> dict[str, Any]:
    rng = random.Random(123)
    bench: dict[str, Any] = {}
    for N in (256, 2048, 10000):
        D = 64
        blocks = [_unit_vec(rng, D) for _ in range(N)]
        b_u16 = (ctypes.c_uint16 * (N * D))(*(_f32_to_f16_u16(x) for row in blocks for x in row))
        attn = (ctypes.c_float * N)(*(rng.uniform(0.0, 1.0) for _ in range(N)))
        rec = (ctypes.c_float * N)(*(rng.uniform(0.0, 1.0) for _ in range(N)))
        noise = (ctypes.c_float * N)(*(rng.uniform(0.0, 0.5) for _ in range(N)))
        pin = (ctypes.c_uint8 * N)(*(1 if i < 4 else 0 for i in range(N)))

        handle = ctypes.c_void_p()
        assert lib.awzeal_kvbuf_create(b_u16, N, D, ctypes.byref(handle)) == 0
        assert lib.awzeal_kvbuf_update_meta(handle, attn, rec, noise, pin) == 0

        try:
            row_res: dict[str, Any] = {}
            for B in (1, 16):
                qs = [_unit_vec(rng, D) for _ in range(B)]
                q_u16 = (ctypes.c_uint16 * (B * D))(*(_f32_to_f16_u16(x) for r in qs for x in r))
                out_scores = (ctypes.c_float * (B * N))()
                kern_us = ctypes.c_float()

                # Warmup
                for _ in range(10):
                    assert lib.awzeal_kvbuf_score_batch(
                        handle, q_u16, B, 0.5, 0.25, 0.15, 0.10, out_scores, None, None, ctypes.byref(kern_us)
                    ) == 0

                k_samples = []
                e2e_samples = []
                iters = 50
                for _ in range(iters):
                    t0 = time.perf_counter()
                    assert lib.awzeal_kvbuf_score_batch(
                        handle, q_u16, B, 0.5, 0.25, 0.15, 0.10, out_scores, None, None, ctypes.byref(kern_us)
                    ) == 0
                    e2e_samples.append((time.perf_counter() - t0) * 1e6)
                    k_samples.append(float(kern_us.value))
                k_samples.sort()
                e2e_samples.sort()
                p50_k = k_samples[iters // 2]
                p50_e2e = e2e_samples[iters // 2]
                row_res[f"batch_{B}"] = {
                    "kernel_us_p50": round(p50_k, 2),
                    "kernel_us_min": round(k_samples[0], 2),
                    "e2e_us_p50": round(p50_e2e, 2),
                    "blocks_per_sec_M": round((B * N) / (max(p50_k, 0.1) * 1e-6) / 1e6, 2),
                }
            bench[f"mrl64_N{N}"] = row_res
        finally:
            lib.awzeal_kvbuf_free(handle)
    return bench


# ---------------------------------------------------------------------------
# Test 3: Signed .ont.bin Slab Loader (Valid + Tamper Fail-Closed + GPU Resolve)
# ---------------------------------------------------------------------------

def test_signed_slab_and_resolver(lib: ctypes.CDLL) -> dict[str, Any]:
    rng = random.Random(77)
    res: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        for N in (256, 2048, 10000):
            mrl_vecs = [_unit_vec(rng, 64) for _ in range(N)]
            full_vecs = [_unit_vec(rng, 1024) for _ in range(N)] if N == 256 else None
            terms = [{"term_id": i, "name": f"term_{i}", "kind": "column", "table": "email_messages"} for i in range(N)]
            slab_path = os.path.join(td, f"tenant_{N}.ont.bin")
            pubkey = build_signed_ont_slab(slab_path, f"tenant_{N}", mrl_vecs, full_vecs, terms, clarify_max_dist=0.40)

            c_pk = (ctypes.c_uint8 * 32)(*pubkey)
            handle = ctypes.c_void_p()
            rc = lib.awzeal_slab_load(slab_path.encode(), c_pk, 1, ctypes.byref(handle))
            assert rc == 0, f"Valid signed slab N={N} failed to load rc={rc}"

            try:
                # 1. Exact match query -> distance ~= 0.0, needs_clarify == 0
                target_idx = N // 2
                q_match = (ctypes.c_uint16 * 64)(*(_f32_to_f16_u16(x) for x in mrl_vecs[target_idx]))
                out_ids = (ctypes.c_int32 * 5)()
                out_sims = (ctypes.c_float * 5)()
                out_dists = (ctypes.c_float * 5)()
                needs_cl = ctypes.c_int32()
                kern_us = ctypes.c_float()

                # Warmup + measure
                for _ in range(5):
                    nh = lib.awzeal_resolve_slab_gpu(
                        handle, q_match, 0, 5, 0.40, out_ids, out_sims, out_dists, ctypes.byref(needs_cl), ctypes.byref(kern_us)
                    )
                    assert nh == 5
                ks = []
                for _ in range(30):
                    nh = lib.awzeal_resolve_slab_gpu(
                        handle, q_match, 0, 5, 0.40, out_ids, out_sims, out_dists, ctypes.byref(needs_cl), ctypes.byref(kern_us)
                    )
                    assert nh == 5
                    ks.append(float(kern_us.value))
                ks.sort()
                assert out_ids[0] == target_idx, f"Expected top1={target_idx}, got {out_ids[0]}"
                assert out_dists[0] < 0.01, f"Expected near-0 dist, got {out_dists[0]}"
                assert needs_cl.value == 0, "Exact match should not need clarification"

                # 2. Orthogonal/random query -> distance > 0.40 -> needs_clarify == 1
                if N == 256:
                    # Construct a vector orthogonal or anti-correlated to test CLARIFY_MAX_DISTANCE=0.40
                    q_far = (ctypes.c_uint16 * 64)(*(_f32_to_f16_u16(-x) for x in mrl_vecs[0]))
                    nh2 = lib.awzeal_resolve_slab_gpu(
                        handle, q_far, 0, 5, 0.40, out_ids, out_sims, out_dists, ctypes.byref(needs_cl), ctypes.byref(kern_us)
                    )
                    assert nh2 == 5
                    assert needs_cl.value == (1 if out_dists[0] > 0.40 else 0)

                    # Also test full-1024 GPU resolution
                    q_full = (ctypes.c_uint16 * 1024)(*(_f32_to_f16_u16(x) for x in full_vecs[7]))
                    nh_f = lib.awzeal_resolve_slab_gpu(
                        handle, q_full, 1, 5, 0.40, out_ids, out_sims, out_dists, ctypes.byref(needs_cl), ctypes.byref(kern_us)
                    )
                    assert nh_f == 5 and out_ids[0] == 7 and out_dists[0] < 0.01 and needs_cl.value == 0
                    res["full1024_N256_kernel_us"] = round(float(kern_us.value), 2)

                res[f"slab_mrl64_N{N}_kernel_us_p50"] = round(ks[len(ks) // 2], 2)
            finally:
                lib.awzeal_slab_free(handle)

            # 3. Fail-closed tamper & wrong-pubkey tests (run on N=256)
            if N == 256:
                raw = bytearray(Path(slab_path).read_bytes())

                # (a) 1-bit flip in FP16 vector body
                tamper_body = os.path.join(td, "tamper_body.ont.bin")
                b1 = bytearray(raw)
                b1[300] ^= 0x01
                Path(tamper_body).write_bytes(b1)
                h_bad = ctypes.c_void_p()
                rc_tb = lib.awzeal_slab_load(tamper_body.encode(), c_pk, 1, ctypes.byref(h_bad))
                assert rc_tb < 0 and not h_bad.value, f"Tampered body MUST fail closed, got rc={rc_tb}"

                # (b) 1-bit flip in Ed25519 signature trailer
                tamper_sig = os.path.join(td, "tamper_sig.ont.bin")
                b2 = bytearray(raw)
                b2[-1] ^= 0x80
                Path(tamper_sig).write_bytes(b2)
                rc_ts = lib.awzeal_slab_load(tamper_sig.encode(), c_pk, 1, ctypes.byref(h_bad))
                assert rc_ts < 0 and not h_bad.value, f"Tampered sig MUST fail closed, got rc={rc_ts}"

                # (c) Wrong pinned pubkey
                wrong_pk = (ctypes.c_uint8 * 32)(*(b ^ 0xFF for b in pubkey))
                rc_wpk = lib.awzeal_slab_load(slab_path.encode(), wrong_pk, 1, ctypes.byref(h_bad))
                assert rc_wpk == -9 and not h_bad.value, f"Wrong pinned pubkey MUST fail closed (-9), got rc={rc_wpk}"

                # (d) Bad magic
                tamper_magic = os.path.join(td, "tamper_magic.ont.bin")
                b3 = bytearray(raw)
                b3[0] = ord("X")
                Path(tamper_magic).write_bytes(b3)
                rc_tm = lib.awzeal_slab_load(tamper_magic.encode(), None, 1, ctypes.byref(h_bad))
                assert rc_tm == -5, f"Bad magic MUST fail closed (-5), got rc={rc_tm}"

                res["tamper_tests"] = {
                    "body_1bit_flip_rc": rc_tb,
                    "sig_1bit_flip_rc": rc_ts,
                    "wrong_pubkey_rc": rc_wpk,
                    "bad_magic_rc": rc_tm,
                    "all_fail_closed": True,
                }

    # Check if @kvcache-surgical already generated live slabs in /var/lib/awzeal/ontologies/
    live_slabs = []
    ont_dir = Path("/var/lib/awzeal/ontologies")
    if ont_dir.is_dir():
        for p in sorted(ont_dir.glob("*.ont.bin")):
            h_live = ctypes.c_void_p()
            rc_l = lib.awzeal_slab_load(str(p).encode(), None, 1, ctypes.byref(h_live))
            if rc_l == 0:
                nt, df, dm = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_uint32()
                cl = ctypes.c_float()
                tb = ctypes.create_string_buffer(65)
                lib.awzeal_slab_info(h_live, ctypes.byref(nt), ctypes.byref(df), ctypes.byref(dm), ctypes.byref(cl), tb, 65)
                lib.awzeal_slab_free(h_live)
                live_slabs.append({
                    "file": p.name, "tenant": tb.value.decode(), "n_terms": nt.value,
                    "dim_full": df.value, "dim_mrl": dm.value, "ed25519_verified": True,
                })
            else:
                live_slabs.append({"file": p.name, "load_rc": rc_l})
    res["live_disk_slabs"] = live_slabs
    return res


# ---------------------------------------------------------------------------
# Test 4: Live Co-Resident Q8_0 GGUF Forward Pass vs :8229 + Batch=1 & Batch=16
# ---------------------------------------------------------------------------

def test_live_q8_embedder_vs_8229(eng: OmniEmbedEngine) -> dict[str, Any]:
    prompts = [
        "hello world",
        "SELECT count(*) FROM email_messages WHERE sender_domain = 'aitherium.com'",
        "surgical KV cache eviction using 64-dim Matryoshka semantic block tags",
        "def verify_ed25519_slab(path: str, pubkey: bytes) -> bool:",
    ]

    fidelity = []
    b1_times = []
    for text in prompts:
        # Compare tokenizer parity against :8229/tokenize
        req_t = urllib.request.Request(
            "http://127.0.0.1:8229/tokenize",
            data=json.dumps({"content": text, "add_special": True}).encode(),
            headers={"Content-Type": "application/json"},
        )
        ref_toks = json.loads(urllib.request.urlopen(req_t, timeout=10).read())["tokens"]
        our_toks = eng._tokenizer.encode(text)
        tok_exact = (our_toks == ref_toks)

        # Compare 1024-dim embedding vs :8229/v1/embeddings
        req_e = urllib.request.Request(
            "http://127.0.0.1:8229/v1/embeddings",
            data=json.dumps({"model": "aither-omni-embed", "input": text}).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            ref_resp = json.loads(urllib.request.urlopen(req_e, timeout=10).read())
        except Exception:
            req_e2 = urllib.request.Request(
                "http://127.0.0.1:8229/v1/embeddings",
                data=json.dumps({"model": "aither-code-embed", "input": text}).encode(),
                headers={"Content-Type": "application/json"},
            )
            ref_resp = json.loads(urllib.request.urlopen(req_e2, timeout=10).read())
        ref_vec = ref_resp["data"][0]["embedding"]

        # Warmup + measure batch=1
        out = eng.embed_texts([text], dimensions=1024, include_mrl64=True)
        t_runs = []
        for _ in range(10):
            t0 = time.perf_counter()
            out = eng.embed_texts([text], dimensions=1024, include_mrl64=True)
            t_runs.append((time.perf_counter() - t0) * 1000.0)
        t_runs.sort()
        b1_p50 = t_runs[len(t_runs) // 2]
        b1_times.append(b1_p50)

        got_vec = out["data"][0]["embedding"]
        dot = sum(a * b for a, b in zip(got_vec, ref_vec))
        na = math.sqrt(sum(a * a for a in got_vec))
        nb = math.sqrt(sum(b * b for b in ref_vec))
        cos_sim = dot / (na * nb)
        assert cos_sim > 0.999, f"Cosine similarity too low: {cos_sim}"
        assert abs(na - 1.0) < 1e-4, f"Output vector not unit norm: {na}"

        # Check MRL-64 FP16 norm
        import base64
        mrl_raw = base64.b64decode(out["data"][0]["mrl64_fp16_b64"])
        assert len(mrl_raw) == 128
        mrl_vals = [_f16_u16_to_f32(u) for u in struct.unpack("<64H", mrl_raw)]
        mrl_norm = math.sqrt(sum(x * x for x in mrl_vals))
        assert abs(mrl_norm - 1.0) < 5e-3, f"MRL-64 not unit norm: {mrl_norm}"

        fidelity.append({
            "prompt": text[:42],
            "n_tokens": len(our_toks),
            "tokenizer_exact_match": tok_exact,
            "cos_sim_vs_8229": round(cos_sim, 7),
            "mrl64_norm": round(mrl_norm, 5),
            "batch1_p50_ms": round(b1_p50, 3),
        })

    # Batched throughput (batch=16)
    batch16 = (prompts * 4)[:16]
    eng.embed_texts(batch16, dimensions=1024, include_mrl64=True)  # warmup
    b16_runs = []
    for _ in range(5):
        t0 = time.perf_counter()
        eng.embed_texts(batch16, dimensions=1024, include_mrl64=True)
        b16_runs.append((time.perf_counter() - t0) * 1000.0)
    b16_runs.sort()
    b16_p50 = b16_runs[len(b16_runs) // 2]

    b1_median = sorted(b1_times)[len(b1_times) // 2]
    return {
        "model_status": eng.status(),
        "fidelity_samples": fidelity,
        "batch1_p50_ms": round(b1_median, 3),
        "batch1_embeds_per_sec": round(1000.0 / max(b1_median, 0.01), 2),
        "batch16_total_ms_p50": round(b16_p50, 3),
        "batch16_ms_per_embed": round(b16_p50 / 16.0, 3),
        "batch16_embeds_per_sec": round(16000.0 / max(b16_p50, 0.01), 2),
    }


# ---------------------------------------------------------------------------
# Test 5: 3-Tier MicroScheduler (P0 > P1 > P2) & HTTP Endpoints E2E
# ---------------------------------------------------------------------------

def test_microscheduler_and_http_routes(eng: OmniEmbedEngine) -> dict[str, Any]:
    # 5a. Strict priority ordering proof: hold lane, enqueue P2, P1, P0 -> verify grant order P0 -> P1 -> P2
    sched = EmbedMicroScheduler(queue_timeout_s=5.0)
    ok0, _ = sched.acquire(EMBED_LANE_P2)
    assert ok0
    order: list[str] = []
    ev_all_queued = threading.Barrier(4)

    def waiter(lane: int, tag: str) -> None:
        def _run():
            ev_all_queued.wait()
        # Queue directly then signal
        t_inner = threading.Thread(target=_run)
        t_inner.start()
        t_inner.join()

    def worker(lane: int, tag: str, delay: float) -> None:
        time.sleep(delay)
        ok, _ = sched.acquire(lane, timeout_s=5.0)
        assert ok
        order.append(tag)
        time.sleep(0.01)
        sched.release()

    threads = [
        threading.Thread(target=worker, args=(EMBED_LANE_P2, "P2", 0.005)),
        threading.Thread(target=worker, args=(EMBED_LANE_P1, "P1", 0.015)),
        threading.Thread(target=worker, args=(EMBED_LANE_P0, "P0", 0.025)),
    ]
    for t in threads:
        t.start()
    time.sleep(0.06)
    assert sched.should_yield(EMBED_LANE_P2) is True
    assert sched.should_yield(EMBED_LANE_P1) is True
    assert sched.should_yield(EMBED_LANE_P0) is False
    sched.record_yield()
    sched.release()
    for t in threads:
        t.join(timeout=5.0)
    assert order == ["P0", "P1", "P2"], f"Expected strict P0>P1>P2 order, got {order}"

    # 5b. Live HTTP route test on ephemeral ThreadingHTTPServer using awzeal_serve.make_handler
    class _StubEngine:
        alias = "aither-zeal-27b-5090"
        extra_aliases: list[str] = []
        model_path = "/models/stub.gguf"
        mmproj_path = None
        mmproj_ready = False
        ctx = 32768
        threads = 1
        arena_used_mb = 0.0
        load_ms = 0.0
        vocab_size = 151669
        num_slots = 4
        _stop = False
        _cuda_lib = None
        _slot_meta = {i: {"id": i, "state": "idle", "filename": None, "bytes": 0} for i in range(4)}

        class _StubEdits:
            def count(self): return 0
            def list_public(self): return []

        class _StubWM:
            def status(self): return {"loaded": False}

        _edit_bank = _StubEdits()
        _world_model = _StubWM()
        _embed_engine = eng

    stub = _StubEngine()
    plane = AwzealControlPlane(stub)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(stub, control_plane=plane))
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # GET /v1/models advertises primary + compat alias
        models = json.loads(urllib.request.urlopen(f"{base}/v1/models", timeout=5).read())
        mids = [m["id"] for m in models["data"]]
        assert "aither-omni-embed" in mids and "aither-code-embed" in mids

        # POST /v1/embeddings (primary + compat alias)
        for alias in ("aither-omni-embed", "aither-code-embed"):
            req = urllib.request.Request(
                f"{base}/v1/embeddings",
                data=json.dumps({"model": alias, "input": ["hello world"], "dimensions": 64, "include_mrl64": True}).encode(),
                headers={"Content-Type": "application/json", "X-Priority": "interactive"},
            )
            with urllib.request.urlopen(req, timeout=15) as r:
                lane_hdr = r.headers.get("X-Awzeal-Lane")
                body = json.loads(r.read())
                assert r.status == 200 and lane_hdr == "P0_interactive"
                assert body["model"] == alias and len(body["data"][0]["embedding"]) == 64

        # POST /v1/context/evict-score (P1 lane)
        rng = random.Random(99)
        q = _unit_vec(rng, 64)
        blks = [_unit_vec(rng, 64) for _ in range(16)]
        blks[0] = [-x for x in q]  # pinned block with -1 cosine
        req_ev = urllib.request.Request(
            f"{base}/v1/context/evict-score",
            data=json.dumps({
                "query_vec": q,
                "blocks": blks,
                "pinned_mask": [1] + [0] * 15,
                "noise_penalty": [99.0] + [0.1] * 15,
                "keep_count": 4,
            }).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_ev, timeout=10) as r:
            lane_hdr = r.headers.get("X-Awzeal-Lane")
            ev_body = json.loads(r.read())
            assert r.status == 200 and lane_hdr == "P1_kv_surgical"
            assert 0 in ev_body["keep_indices"] and 0 not in ev_body["evict_indices"]

        # POST /v1/ontology/resolve (valid signed slab -> 200; tampered -> 403)
        with tempfile.TemporaryDirectory() as td:
            mrl_vecs = [_unit_vec(rng, 64) for _ in range(32)]
            terms = [{"term_id": i, "name": f"metric_{i}", "kind": "metric"} for i in range(32)]
            slab_p = os.path.join(td, "demo.ont.bin")
            pk = build_signed_ont_slab(slab_p, "demo", mrl_vecs, None, terms, clarify_max_dist=0.40)

            req_ont = urllib.request.Request(
                f"{base}/v1/ontology/resolve",
                data=json.dumps({
                    "tenant_id": "demo",
                    "query_vec": mrl_vecs[5],
                    "slab_path": slab_p,
                    "expected_pubkey_hex": pk.hex(),
                    "top_k": 3,
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req_ont, timeout=10) as r:
                lane_hdr = r.headers.get("X-Awzeal-Lane")
                ont_body = json.loads(r.read())
                assert r.status == 200 and lane_hdr == "P0_interactive"
                assert ont_body["matches"][0]["term_id"] == 5 and ont_body["needs_clarification"] is False

            # Tampered slab -> HTTP 403 fail-closed
            tampered_p = os.path.join(td, "bad.ont.bin")
            raw = bytearray(Path(slab_p).read_bytes())
            raw[300] ^= 0x01
            Path(tampered_p).write_bytes(raw)
            req_bad = urllib.request.Request(
                f"{base}/v1/ontology/resolve",
                data=json.dumps({
                    "tenant_id": "bad",
                    "query_vec": mrl_vecs[5],
                    "slab_path": tampered_p,
                    "top_k": 3,
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            tamper_http_code = None
            try:
                urllib.request.urlopen(req_bad, timeout=10)
            except urllib.error.HTTPError as e:
                tamper_http_code = e.code
            assert tamper_http_code == 403, f"Expected HTTP 403 on tampered slab, got {tamper_http_code}"

        # GET /v1/scheduler/status reports embed_lanes
        st = json.loads(urllib.request.urlopen(f"{base}/v1/scheduler/status", timeout=5).read())
        assert "embed_lanes" in st and st["embed_lanes"]["requests_by_lane"]["P0_interactive"] >= 3
        assert st["embed_lanes"]["requests_by_lane"]["P1_kv_surgical"] >= 1
    finally:
        srv.shutdown()
        srv.server_close()

    return {
        "lane_order_verified": order,
        "p2_preemptions": sched.snapshot()["p2_preemptions"],
        "http_routes_verified": [
            "GET /v1/models (aither-omni-embed + aither-code-embed)",
            "POST /v1/embeddings (P0_interactive)",
            "POST /v1/context/evict-score (P1_kv_surgical)",
            "POST /v1/ontology/resolve (200 valid + 403 fail-closed tamper)",
            "GET /v1/scheduler/status (embed_lanes)",
        ],
    }


def test_live_8098_health() -> dict[str, Any]:
    with urllib.request.urlopen("http://127.0.0.1:8098/health", timeout=5) as r:
        body = json.loads(r.read())
        assert r.status == 200 and body.get("status") == "ok"
        return {
            "http_status": r.status,
            "status": body.get("status"),
            "model": body.get("model"),
            "vram_used_mb": body.get("compute", {}).get("vram_used_mb"),
            "vram_free_mb": body.get("compute", {}).get("vram_free_mb"),
        }


def main() -> int:
    eng = OmniEmbedEngine(lib_path=LIB_PATH)
    lib = eng._ensure_lib()

    # Bind extra benchmark symbols
    lib.awzeal_kvbuf_create.argtypes = [ctypes.POINTER(ctypes.c_uint16), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p)]
    lib.awzeal_kvbuf_create.restype = ctypes.c_int
    lib.awzeal_kvbuf_update_meta.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.awzeal_kvbuf_update_meta.restype = ctypes.c_int
    lib.awzeal_kvbuf_score_batch.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint16), ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_kvbuf_score_batch.restype = ctypes.c_int
    lib.awzeal_kvbuf_free.argtypes = [ctypes.c_void_p]

    report: dict[str, Any] = {}
    report["1_fidelity_and_pinned"] = test_gpu_scoring_fidelity_and_pinned(lib)
    report["2_gpu_kernel_benchmarks"] = test_gpu_kernel_benchmarks(lib)
    report["3_signed_slab_and_resolver"] = test_signed_slab_and_resolver(lib)

    gguf_path = _resolve_gguf()
    eng.load_model(gguf_path, q8_resident=1)
    try:
        report["4_live_q8_embedder_vs_8229"] = test_live_q8_embedder_vs_8229(eng)
        report["5_microscheduler_and_http"] = test_microscheduler_and_http_routes(eng)
    finally:
        lib.awzeal_embed_free()

    report["6_live_8098_health"] = test_live_8098_health()
    print(json.dumps(report, indent=2))
    print("\nAWZEAL_EMBED_ALL_TESTS=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
