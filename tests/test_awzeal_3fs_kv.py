"""Unit & integration tests for awzeal_3fs_kv.py and PrefixKV L2 3FS-KV spill/restore."""
from __future__ import annotations

import ctypes
import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from awzeal_3fs_kv import (
    AWZEAL_3FS_FLAG_IN_MEMORY,
    AWZEAL_3FS_FLAG_SYNC_ON_WRITE,
    Awzeal3FSKVStore,
    ReadMode,
    ThreeFSECCodec,
    detect_3fs_mount,
    load_3fs_library,
    make_prefix_blob_key,
)
from awzeal_prefix_kv import PAGE, PrefixKV


class _FnWrap:
    """Allows ctypes-style `.argtypes`/`.restype` assignment on fake engine callables."""

    def __init__(self, fn):
        self._fn = fn
        self.argtypes = None
        self.restype = None

    def __call__(self, *args, **kwargs):
        return self._fn(*args, **kwargs)


class _FakeL1EngineLib:
    """In-memory fake of libawzeal_qwen4_v2's Prefix-KV C ABI including L2 export/import."""

    def __init__(self, max_entries: int = 1) -> None:
        self.max_entries = max_entries
        self.entries: dict[int, dict] = {}
        self.next_lru = 1
        self.slot_state: dict[int, dict] = {}
        self.stats = {"inserts": 0, "hits": 0, "misses": 0, "evicts": 0}
        for name in (
            "q4_pkv_enabled",
            "q4_pkv_insert_keyed",
            "q4_pkv_insert",
            "q4_pkv_lookup_keyed",
            "q4_pkv_lookup",
            "q4_pkv_restore",
            "q4_pkv_fork",
            "q4_pkv_stats",
            "q4_pkv_export_entry_size",
            "q4_pkv_export_entry",
            "q4_pkv_import_entry",
        ):
            setattr(self, name, _FnWrap(getattr(self, f"_impl_{name}")))

    def _impl_q4_pkv_enabled(self, _h):
        return 1

    def _pick_slot(self) -> int:
        for i in range(self.max_entries):
            if i not in self.entries:
                return i
        vic = min(self.entries, key=lambda k: self.entries[k]["lru"])
        del self.entries[vic]
        self.stats["evicts"] += 1
        return vic

    def _impl_q4_pkv_insert_keyed(self, _h, slot, arr, p, lora_key):
        toks = [int(arr[i]) for i in range(p)]
        lk = int(lora_key.value if hasattr(lora_key, "value") else lora_key)
        eid = self._pick_slot()
        payload = hashlib.sha256(f"{lk}:{toks}".encode()).digest() * 4  # 128 B deterministic KV state
        self.entries[eid] = {
            "toks": toks,
            "p": p,
            "lora_key": lk,
            "lru": self.next_lru,
            "blob": payload,
        }
        self.next_lru += 1
        self.stats["inserts"] += 1
        return eid

    def _impl_q4_pkv_insert(self, h, slot, arr, p):
        return self._impl_q4_pkv_insert_keyed(h, slot, arr, p, 0)

    def _impl_q4_pkv_lookup_keyed(self, _h, arr, n, max_p, lora_key, out_ent_ptr):
        toks = [int(arr[i]) for i in range(n)]
        lk = int(lora_key.value if hasattr(lora_key, "value") else lora_key)
        best_p, best_e = 0, -1
        for eid, en in self.entries.items():
            if en["lora_key"] == lk and en["p"] <= max_p and en["p"] > best_p:
                if toks[: en["p"]] == en["toks"]:
                    best_p, best_e = en["p"], eid
        if best_e >= 0:
            self.stats["hits"] += 1
        else:
            self.stats["misses"] += 1
        out_ent_ptr._obj.value = best_e
        return best_p

    def _impl_q4_pkv_lookup(self, h, arr, n, max_p, out_ent_ptr):
        return self._impl_q4_pkv_lookup_keyed(h, arr, n, max_p, 0, out_ent_ptr)

    def _impl_q4_pkv_restore(self, _h, ent, dst_slot):
        en = self.entries.get(int(ent))
        if not en:
            return -9
        en["lru"] = self.next_lru
        self.next_lru += 1
        self.slot_state[int(dst_slot)] = dict(en)
        return en["p"]

    def _impl_q4_pkv_fork(self, _h, _s, _d, p):
        return p

    def _impl_q4_pkv_stats(self, _h, buf):
        buf[0] = 1
        buf[1] = self.max_entries
        buf[2] = len(self.entries)
        buf[6] = self.stats["inserts"]
        buf[7] = self.stats["hits"]
        buf[8] = self.stats["misses"]
        buf[9] = self.stats["evicts"]

    def _impl_q4_pkv_export_entry_size(self, _h, ent):
        en = self.entries.get(int(ent))
        if not en:
            return 0
        raw = self._serialize(en)
        return len(raw)

    def _impl_q4_pkv_export_entry(self, _h, ent, dst_buf, cap):
        en = self.entries.get(int(ent))
        if not en:
            return -9
        raw = self._serialize(en)
        if cap < len(raw):
            return -2
        ctypes.memmove(dst_buf, raw, len(raw))
        return len(raw)

    def _impl_q4_pkv_import_entry(self, _h, src_bytes, length):
        raw = bytes(src_bytes[:length])
        parts = raw.split(b"|SEP|", 3)
        if len(parts) != 4 or parts[0] != b"FAKEPKV1":
            return -13
        lk = int(parts[1].decode())
        toks = [int(x) for x in parts[2].decode().split(",")]
        blob = parts[3]
        eid = self._pick_slot()
        self.entries[eid] = {
            "toks": toks,
            "p": len(toks),
            "lora_key": lk,
            "lru": self.next_lru,
            "blob": blob,
        }
        self.next_lru += 1
        self.stats["inserts"] += 1
        return eid

    @staticmethod
    def _serialize(en: dict) -> bytes:
        tok_csv = ",".join(str(t) for t in en["toks"]).encode()
        return b"FAKEPKV1|SEP|" + str(en["lora_key"]).encode() + b"|SEP|" + tok_csv + b"|SEP|" + en["blob"]


def test_3fs_kv_store_disk_roundtrip_and_without_touch(tmp_path: Path):
    d = str(tmp_path / "slab3fs")
    with Awzeal3FSKVStore(d, max_disk_bytes=32 * 1024 * 1024, flags=AWZEAL_3FS_FLAG_SYNC_ON_WRITE) as store:
        payload = os.urandom(24576)
        etag = store.put(b"prefix_k0", payload, root=b"root_0", depth=4, lora_key=9)
        assert etag >= 1
        exists, sz, et2 = store.exists(b"prefix_k0", lora_key=9)
        assert exists and sz == len(payload) and et2 == etag
        # Isolated by lora_key
        assert not store.exists(b"prefix_k0", lora_key=0)[0]

        got = store.get(b"prefix_k0", lora_key=9, mode=ReadMode.WITHOUT_TOUCH)
        assert got == payload
        st = store.stats()
        assert st["without_touch_reads"] == 1
        assert st["hits"] == 0

        got2 = store.get(b"prefix_k0", lora_key=9, mode=ReadMode.NORMAL)
        assert got2 == payload
        assert store.stats()["hits"] == 1

    # Cold restart from AW3FSKV1 ChunkFooter
    if load_3fs_library() is not None:
        with Awzeal3FSKVStore(d, max_disk_bytes=32 * 1024 * 1024) as store2:
            assert store2.get(b"prefix_k0", lora_key=9) == payload


def test_3fs_ec_codec_and_mount_detection(tmp_path: Path):
    info = detect_3fs_mount(str(tmp_path))
    assert "resolved_backend" in info
    if load_3fs_library() is None:
        pytest.skip("libawzeal_3fs_kv not built on this platform")

    ec = ThreeFSECCodec(k=4, m=2)
    raw = os.urandom(65536 + 333)
    stripe = ec.encode(raw)
    assert len(stripe.shards) == 6
    # Drop 2 data shards (0 and 3)
    damaged = [None, stripe.shards[1], stripe.shards[2], None, stripe.shards[4], stripe.shards[5]]
    recovered = ec.decode(damaged, stripe.shard_len, stripe.orig_len)
    assert recovered == raw
    assert ec.check_repair_etag(True, 55, 55) is True
    assert ec.check_repair_etag(True, 56, 55) is False
    assert ec.check_repair_etag(False, 55, 55) is False

    primary, targets = ec.select_targets(b"sys_prompt_root", depth=2, n_targets=12)
    assert 0 <= primary < 12
    assert len(set(targets)) == 6


def test_prefix_kv_l1_eviction_restores_from_l2_3fs(tmp_path: Path):
    """Simulate a 12 GiB laptop GPU with AWZEAL_PKV_MAX_ENTRIES=1:
    Session A inserts -> spills to L2 3FS-KV -> Session B evicts Session A from GPU L1 ->
    Session A returns and restores 256 tokens directly from L2 3FS-KV with ZERO prefill recompute!"""
    fake_lib = _FakeL1EngineLib(max_entries=1)
    l2 = Awzeal3FSKVStore(str(tmp_path / "pkv_l2"), max_disk_bytes=32 * 1024 * 1024)
    try:
        pkv = PrefixKV(fake_lib, handle=1, min_tokens=PAGE, l2_store=l2, model_fp="aitherzeal-35b:tq2")

        ids_a = [100 + i for i in range(300)]
        ids_b = [900 + i for i in range(300)]

        # 1. Session A inserts boundary at 256 -> spills to L2 3FS-KV
        rc_a = pkv.insert(slot=0, ids=ids_a, p=256, lora_key=0)
        assert rc_a == 0
        assert pkv.stats["l2_3fs_spills"] == 1

        # 2. Session B inserts boundary at 256 -> evicts Session A from GPU L1 (max_entries=1)!
        rc_b = pkv.insert(slot=1, ids=ids_b, p=256, lora_key=0)
        assert rc_b == 0
        assert fake_lib.stats["evicts"] == 1
        assert pkv.lookup(ids_a, 299, lora_key=0) == (0, -1)  # Confirm GPU L1 miss!

        # 3. Session A returns with WITHOUT_TOUCH=True -> restores 256 tokens from L2 3FS-KV!
        req_a2 = SimpleNamespace(
            prompt_ids=ids_a,
            prefill_pos=0,
            slot=0,
            lora_key=0,
            hist=[],
            kv_without_touch=True,
        )
        restored = pkv.try_restore(req_a2)
        assert restored == 256
        assert req_a2.prefill_pos == 256
        assert req_a2.pkv_cached_tokens == 256
        assert pkv.stats["l2_3fs_hits"] == 1
        assert pkv.stats["l2_3fs_hit_tokens"] == 256
        assert l2.stats()["without_touch_reads"] == 1

        st = pkv.engine_stats()
        assert "l2_3fs" in st and st["l2_3fs"]["writes"] >= 2
    finally:
        l2.close()
