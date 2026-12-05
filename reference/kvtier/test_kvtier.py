# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
# Copyright 2026 Aitherium
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kvtier import (MRL_DIM, PINNED, IntegrityError, KVBlock, KVTierStore,  # noqa: E402
                    PinClass, TenantMismatch, rope_rotate, score)

SEQ, HEADS, HD = 16, 2, 32
rng = np.random.default_rng(1234)


def unit(v):
    v = np.asarray(v, np.float64)
    return (v / np.linalg.norm(v)).astype(np.float16)


Q = unit(rng.standard_normal(MRL_DIM))


def tag_with_cos(c):
    """FP16 tag with cosine ~c against Q."""
    r = rng.standard_normal(MRL_DIM)
    q = Q.astype(np.float64)
    r -= (r @ q) / (q @ q) * q
    return unit(c * q / np.linalg.norm(q) + np.sqrt(max(0.0, 1 - c * c)) * r / np.linalg.norm(r))


def make_block(bid, pin=PinClass.NORMAL, tag=None, pos=0, tenant="tenant-a", raw_k=None):
    raw_k = rng.standard_normal((SEQ, HEADS, HD)).astype(np.float32) if raw_k is None else raw_k
    k = rope_rotate(raw_k, pos + np.arange(SEQ))
    v = rng.standard_normal((SEQ, HEADS, HD)).astype(np.float32)
    tag = tag_with_cos(0.0) if tag is None else tag
    return KVBlock(bid, tenant, pos, pos, k, v, tag, pin)


def test_score_vectorised_matches_loop():
    tags = np.stack([tag_with_cos(c) for c in np.linspace(-1, 1, 9)])
    s = score(Q, tags)
    for i, t in enumerate(tags):
        a, b = t.astype(np.float32), Q.astype(np.float32)
        assert s[i] == pytest.approx(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), abs=1e-5)
    assert np.all(np.diff(s) > 0)
    assert tags.dtype == np.float16 and tags[0].nbytes == 128
    assert score(Q, np.zeros((1, MRL_DIM), np.float16))[0] == 0.0


@pytest.mark.parametrize("pressure", [0.95, 1.0])
def test_pinned_survive_pressure(pressure, tmp_path):
    st = KVTierStore(tmp_path)
    for i in range(3):
        st.insert(make_block(f"sys{i}", PinClass.PINNED_SYSTEM, tag_with_cos(-0.9)))
        st.insert(make_block(f"ont{i}", PinClass.PINNED_ONTOLOGY, tag_with_cos(-0.9)))
    for i in range(10):
        st.insert(make_block(f"n{i}", PinClass.NORMAL, tag_with_cos(0.9)))
        st.insert(make_block(f"log{i}", PinClass.EPHEMERAL_LOG))
    tombs = st.evict(pressure, Q, tier="disk")
    assert {b.block_id for b in st.device.values()} == {f"{p}{i}" for p in ("sys", "ont") for i in range(3)}
    assert all(b.pin in PINNED for b in st.device.values())
    assert len(tombs) == 20 and all(t.pin not in PINNED for t in tombs)


def test_low_relevance_logs_demoted_first():
    st = KVTierStore()
    tie = tag_with_cos(0.1)
    st.insert(make_block("normal_hi", PinClass.NORMAL, tag_with_cos(0.95)))
    st.insert(make_block("log_hi", PinClass.EPHEMERAL_LOG, tag_with_cos(0.9)))
    st.insert(make_block("normal_tie", PinClass.NORMAL, tie))
    st.insert(make_block("log_tie", PinClass.EPHEMERAL_LOG, tie.copy()))
    st.insert(make_block("log_lo", PinClass.EPHEMERAL_LOG, tag_with_cos(-0.5)))
    blk = next(iter(st.device.values())).nbytes
    total = st.resident_bytes()
    order = [t.block_id for t in st.evict(3 * blk / total, Q)]
    assert order == ["log_lo", "log_tie", "normal_tie"]       # log wins the tie
    assert set(st.device) == {"normal_hi", "log_hi"}
    assert set(st.host) == set(order)


def test_disk_tamper_rejected(tmp_path):
    st = KVTierStore(tmp_path)
    st.insert(make_block("b", PinClass.NORMAL))
    (t,) = st.evict(1.0, Q, tier="disk")
    f = st._disk_path("b")
    raw = bytearray(f.read_bytes())
    raw[len(raw) // 3] ^= 0x01
    f.write_bytes(bytes(raw))
    with pytest.raises(IntegrityError):
        st.restore("b", t.original_pos, "tenant-a")
    assert "b" not in st.device and "b" in st.tombstones      # failed closed


def test_cross_tenant_restore_rejected(tmp_path):
    st = KVTierStore(tmp_path)
    st.insert(make_block("b", PinClass.NORMAL, tenant="tenant-a"))
    st.evict(1.0, Q, tier="disk")
    with pytest.raises(TenantMismatch):
        st.restore("b", 0, "tenant-b")
    assert "b" not in st.device and st._disk_path("b").exists()
    assert st.restore("b", 0, "tenant-a").tenant_id == "tenant-a"


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("a,b", [(5, 7), (-300, 41), (4096, -4000), (0, 123)])
def test_rope_composition(dtype, a, b):
    k = rng.standard_normal((SEQ, HEADS, HD)).astype(dtype)
    np.testing.assert_allclose(rope_rotate(rope_rotate(k, a), b), rope_rotate(k, a + b), atol=1e-5)
    np.testing.assert_allclose(rope_rotate(rope_rotate(k, a), -a), k, atol=1e-5)
    # rotation is norm-preserving per (token, head)
    np.testing.assert_allclose(np.linalg.norm(rope_rotate(k, a), axis=-1),
                               np.linalg.norm(k, axis=-1), rtol=1e-5)


@pytest.mark.parametrize("tier", ["host", "disk"])
def test_restore_at_new_position_reapplies_rope(tier, tmp_path):
    raw_k = rng.standard_normal((SEQ, HEADS, HD)).astype(np.float32)
    st = KVTierStore(tmp_path)
    blk = make_block("b", pos=100, raw_k=raw_k)
    v0 = blk.v.copy()
    st.insert(blk)
    st.evict(1.0, Q, tier=tier)
    out = st.restore("b", 37, "tenant-a")
    np.testing.assert_allclose(out.k, rope_rotate(raw_k, 37 + np.arange(SEQ)), atol=1e-5)
    assert out.v.tobytes() == v0.tobytes() and out.pos == 37
    assert st.device["b"] is out and "b" not in st.tombstones


@pytest.mark.parametrize("tier", ["host", "disk"])
def test_restore_at_original_position_bit_identical(tier, tmp_path):
    st = KVTierStore(tmp_path)
    blk = make_block("b", PinClass.EPHEMERAL_LOG, pos=512)
    k0, v0, tag0 = blk.k.copy(), blk.v.copy(), blk.tag.copy()
    st.insert(blk)
    (t,) = st.evict(1.0, Q, tier=tier)
    assert (t.seq_start, t.seq_len, t.original_pos, t.tenant_id) == (512, SEQ, 512, "tenant-a")
    assert len(t.sha256) == 64 and len(t.tag) == 128
    out = st.restore("b", 512, "tenant-a")
    assert out.k.tobytes() == k0.tobytes() and out.v.tobytes() == v0.tobytes()
    assert out.tag.tobytes() == tag0.tobytes() and out.pin == PinClass.EPHEMERAL_LOG
    if tier == "disk":
        assert not st._disk_path("b").exists()
