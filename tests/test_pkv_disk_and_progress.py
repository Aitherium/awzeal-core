"""Unit & native CUDA tests for NVMe Prefix-KV persistence and live SSE prefill progress."""
from __future__ import annotations

import ctypes
import http.client
import json
import os
import struct
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from awzeal_prefix_kv import (  # noqa: E402
    PAGE,
    PKV_DISK_INDEX_FILENAME,
    PrefixKV,
    compute_model_sig,
    compute_prefix_hash,
)
from awzeal_qwen4_v2_serve import (  # noqa: E402
    _GenRequest,
    _make_handler,
    build_prefill_progress_payload,
    build_sse_progress_chunk,
)

MASK64 = (1 << 64) - 1
PKV_DISK_MAGIC = b"AWPKV001"
PKV_DISK_HDR_FMT = "<8sIIQQQiiiiQQII"
assert struct.calcsize(PKV_DISK_HDR_FMT) == 80


def _pkv_mix(h: int, v: int) -> int:
    h = (h ^ ((v + 0x9E3779B97F4A7C15 + ((h << 6) & MASK64) + (h >> 2)) & MASK64)) & MASK64
    h ^= h >> 31
    h = (h * 0xBF58476D1CE4E5B9) & MASK64
    h ^= h >> 27
    h = (h * 0x94D049BB133111EB) & MASK64
    h ^= h >> 33
    return h


def _pkv_hash_block(prev: int, block: List[int]) -> int:
    h = _pkv_mix(prev, 0xA17E5EED)
    for t in block:
        h = _pkv_mix(h, t & 0xFFFFFFFF)
    return h


def _pkv_hash_tail(prev: int, tail: List[int]) -> int:
    h = _pkv_mix(prev, 0xA17EA4C0 ^ len(tail))
    for t in tail:
        h = _pkv_mix(h, t & 0xFFFFFFFF)
    return h


def _pkv_hash_tokens(lora_key: int, toks: List[int]) -> int:
    h = 0 if lora_key == 0 else _pkv_mix(0x4C6F5241504B5601, lora_key)
    n_full = len(toks) // PAGE
    for b in range(n_full):
        h = _pkv_hash_block(h, toks[b * PAGE : (b + 1) * PAGE])
    rem = len(toks) % PAGE
    if rem > 0:
        h = _pkv_hash_tail(h, toks[n_full * PAGE :])
    return h


def _pkv_fnv64_fast(data: bytes) -> int:
    prime = 0x100000001B3
    h0 = 0xCBF29CE484222325
    h1 = 0x9E3779B97F4A7C15
    h2 = 0x517CC1B727220A95
    h3 = 0x2545F4914F6CDD1D
    n = len(data)
    i = 0
    mv = memoryview(data)
    while i + 32 <= n:
        w0, w1, w2, w3 = struct.unpack_from("<QQQQ", mv, i)
        h0 = ((h0 ^ w0) * prime) & MASK64
        h1 = ((h1 ^ w1) * prime) & MASK64
        h2 = ((h2 ^ w2) * prime) & MASK64
        h3 = ((h3 ^ w3) * prime) & MASK64
        i += 32
    h = _pkv_mix(_pkv_mix(h0, h1), _pkv_mix(h2, h3))
    while i + 8 <= n:
        (w,) = struct.unpack_from("<Q", mv, i)
        h = ((h ^ w) * prime) & MASK64
        i += 8
    while i < n:
        h = ((h ^ data[i]) * prime) & MASK64
        i += 1
    return _pkv_mix(h, n)


class _MockCAbiFunc:
    def __init__(self, fn):
        self._fn = fn
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self._fn(*args)


class _FakeDiskPrefixKvLib:
    """In-memory mock of libawzeal_qwen4_v2.so implementing real AWPKV001 disk format & validation."""

    def __init__(
        self,
        max_entries: int = 8,
        kv_quant: int = 1,
        page_bytes: int = 4096,
        state_bytes: int = 2048,
        expose_serialize: bool = True,
    ) -> None:
        self.enabled = True
        self.max_entries = max_entries
        self.kv_quant = kv_quant
        self.page_bytes = page_bytes
        self.state_bytes = state_bytes
        self.entries: List[Optional[Dict[str, Any]]] = [None] * max_entries
        self.tick = 0
        self.slot_states: Dict[int, List[int]] = {}
        self.stats = {
            "inserts": 0,
            "hits": 0,
            "misses": 0,
            "evicts": 0,
            "cow_pages": 0,
            "saved_tokens": 0,
        }

        self.q4_pkv_enabled = _MockCAbiFunc(lambda _h: 1 if self.enabled else 0)
        self.q4_pkv_lookup = _MockCAbiFunc(lambda h, arr, n, mp, oe: self._lookup_keyed(h, arr, n, mp, 0, oe))
        self.q4_pkv_lookup_keyed = _MockCAbiFunc(self._lookup_keyed)
        self.q4_pkv_restore = _MockCAbiFunc(self._restore)
        self.q4_pkv_insert = _MockCAbiFunc(lambda h, sl, arr, p: self._insert_keyed(h, sl, arr, p, 0))
        self.q4_pkv_insert_keyed = _MockCAbiFunc(self._insert_keyed)
        self.q4_pkv_fork = _MockCAbiFunc(lambda h, s, d, p: p // PAGE)
        self.q4_pkv_stats = _MockCAbiFunc(self._stats)
        self.q4_pkv_save_entry = _MockCAbiFunc(self._save_entry)
        self.q4_pkv_load_entry = _MockCAbiFunc(self._load_entry)
        if expose_serialize:
            self.q4_pkv_entry_serialized_size = _MockCAbiFunc(self._entry_serialized_size)
            self.q4_pkv_serialize_entry = _MockCAbiFunc(self._serialize_entry)

    @staticmethod
    def _unpack_int(val: Any) -> int:
        return int(val.value) if hasattr(val, "value") else int(val)

    @staticmethod
    def _unpack_arr(arr: Any, n: int) -> List[int]:
        return [int(arr[i]) for i in range(n)]

    def clear_vram(self) -> None:
        """Simulate full process restart (empty VRAM, preserved NVMe disk)."""
        self.entries = [None] * self.max_entries
        self.slot_states.clear()

    def _insert_entry_data(
        self,
        toks: List[int],
        lora_key: int,
        is_anchor: bool,
        anchor_tok: int,
        kv_blob: Optional[bytes] = None,
        state_blob: Optional[bytes] = None,
    ) -> int:
        p = len(toks)
        if p <= 0:
            return -5
        n_pages = (p + PAGE - 1) // PAGE
        h = _pkv_hash_tokens(lora_key, toks)
        for idx, en in enumerate(self.entries):
            if en is not None and en["P"] == p and en["lora_key"] == lora_key and en["hash"] == h and en["toks"] == toks:
                self.tick += 1
                en["lru"] = self.tick
                return idx
        victim = next((i for i, en in enumerate(self.entries) if en is None), -1)
        if victim < 0:
            victim = min(range(self.max_entries), key=lambda i: self.entries[i]["lru"])
            self.stats["evicts"] += 1
        self.tick += 1
        if kv_blob is None:
            seed = (h & 0xFF) or 1
            kv_blob = bytes([(seed + i) & 0xFF for i in range(n_pages * self.page_bytes)])
        if state_blob is None:
            seed = ((h >> 8) & 0xFF) or 3
            state_blob = bytes([(seed + i * 7) & 0xFF for i in range(self.state_bytes)])
        self.entries[victim] = {
            "P": p,
            "n_pages": n_pages,
            "toks": list(toks),
            "lora_key": lora_key,
            "hash": h,
            "is_anchor": is_anchor,
            "anchor_tok": anchor_tok if is_anchor else -1,
            "lru": self.tick,
            "kv_blob": kv_blob,
            "state_blob": state_blob,
        }
        self.stats["inserts"] += 1
        return victim

    def _insert_keyed(self, _h: Any, _slot: Any, arr: Any, p: Any, lora_key: Any) -> int:
        plen = self._unpack_int(p)
        toks = self._unpack_arr(arr, plen)
        is_anchor = (plen % PAGE) != 0
        return self._insert_entry_data(toks, self._unpack_int(lora_key), is_anchor, toks[-1] if is_anchor else -1)

    def _lookup_keyed(self, _h: Any, arr: Any, n: Any, max_p: Any, lora_key: Any, out_ent: Any) -> int:
        n_int = self._unpack_int(n)
        mp_int = min(self._unpack_int(max_p), n_int)
        lk = self._unpack_int(lora_key)
        toks = self._unpack_arr(arr, n_int)
        best_p, best_i = 0, -1
        for idx, en in enumerate(self.entries):
            if en is None or en["lora_key"] != lk:
                continue
            ep = en["P"]
            if ep <= mp_int and ep > best_p and toks[:ep] == en["toks"]:
                best_p, best_i = ep, idx
        if best_i >= 0:
            self.stats["hits"] += 1
        else:
            self.stats["misses"] += 1
        out_ent._obj.value = best_i
        return best_p

    def _restore(self, _h: Any, entry: Any, slot: Any) -> int:
        idx = self._unpack_int(entry)
        sl = self._unpack_int(slot)
        if idx < 0 or idx >= self.max_entries or self.entries[idx] is None:
            return -9
        en = self.entries[idx]
        self.tick += 1
        en["lru"] = self.tick
        self.slot_states[sl] = list(en["toks"])
        self.stats["saved_tokens"] += en["P"]
        return en["P"]

    def _stats(self, _h: Any, buf: Any) -> None:
        live = sum(1 for en in self.entries if en is not None)
        vals = [
            1 if self.enabled else 0,
            self.max_entries,
            live,
            0,
            0,
            0,
            self.stats["inserts"],
            self.stats["hits"],
            self.stats["misses"],
            self.stats["evicts"],
            self.stats["cow_pages"],
            self.stats["saved_tokens"],
            0,
            0,
            1024,
            self.page_bytes,
        ]
        for i, v in enumerate(vals):
            buf[i] = v

    def _build_blob(self, entry_id: int, model_sig: int) -> Optional[bytes]:
        if entry_id < 0 or entry_id >= self.max_entries or self.entries[entry_id] is None:
            return None
        en = self.entries[entry_id]
        hdr = struct.pack(
            PKV_DISK_HDR_FMT,
            PKV_DISK_MAGIC,
            1,
            self.kv_quant,
            model_sig & MASK64,
            en["lora_key"] & MASK64,
            en["hash"] & MASK64,
            en["P"],
            en["n_pages"],
            1 if en["is_anchor"] else 0,
            en["anchor_tok"],
            self.page_bytes,
            self.state_bytes,
            0,
            0,
        )
        tok_bytes = struct.pack(f"<{en['P']}i", *en["toks"])
        body = hdr + tok_bytes + en["kv_blob"] + en["state_blob"]
        csum = struct.pack("<Q", _pkv_fnv64_fast(body))
        return body + csum

    def _entry_serialized_size(self, _h: Any, entry_id: Any) -> int:
        idx = self._unpack_int(entry_id)
        if idx < 0 or idx >= self.max_entries or self.entries[idx] is None:
            return 0
        en = self.entries[idx]
        return 80 + en["P"] * 4 + en["n_pages"] * self.page_bytes + self.state_bytes + 8

    def _serialize_entry(self, _h: Any, entry_id: Any, model_sig: Any, out_buf: Any, out_cap: Any, out_size: Any) -> int:
        blob = self._build_blob(self._unpack_int(entry_id), self._unpack_int(model_sig))
        if blob is None:
            return -9
        cap = self._unpack_int(out_cap)
        if cap < len(blob):
            return -8
        ctypes.memmove(out_buf, blob, len(blob))
        out_size._obj.value = len(blob)
        return 0

    def _save_entry(self, _h: Any, entry_id: Any, path: Any, model_sig: Any) -> int:
        blob = self._build_blob(self._unpack_int(entry_id), self._unpack_int(model_sig))
        if blob is None:
            return -9
        p_str = path.decode("utf-8") if isinstance(path, bytes) else str(path)
        tmp = p_str + ".tmp"
        with open(tmp, "wb") as fh:
            fh.write(blob)
        os.replace(tmp, p_str)
        return 0

    def _load_entry(self, _h: Any, path: Any, expected_sig: Any, out_ent: Any) -> int:
        out_ent._obj.value = -1
        p_str = path.decode("utf-8") if isinstance(path, bytes) else str(path)
        if not os.path.isfile(p_str):
            return -10
        data = Path(p_str).read_bytes()
        if len(data) < 88:
            return -11
        magic, ver, kvq, msig, lkey, hval, ntok, npages, is_anc, atok, pb, sb, _, _ = struct.unpack_from(
            PKV_DISK_HDR_FMT, data, 0
        )
        if magic != PKV_DISK_MAGIC:
            return -13
        if ver != 1:
            return -14
        if msig != (self._unpack_int(expected_sig) & MASK64):
            return -15
        if kvq != self.kv_quant:
            return -16
        if pb != self.page_bytes:
            return -17
        if sb != self.state_bytes:
            return -18
        if ntok <= 0 or npages != (ntok + PAGE - 1) // PAGE:
            return -19
        expected_len = 80 + ntok * 4 + npages * pb + sb + 8
        if len(data) != expected_len:
            return -20
        (stored_csum,) = struct.unpack_from("<Q", data, len(data) - 8)
        if stored_csum != _pkv_fnv64_fast(data[:-8]):
            return -22
        toks = list(struct.unpack_from(f"<{ntok}i", data, 80))
        if _pkv_hash_tokens(lkey, toks) != hval:
            return -23
        kv_off = 80 + ntok * 4
        st_off = kv_off + npages * pb
        ent = self._insert_entry_data(toks, lkey, bool(is_anc), atok, data[kv_off:st_off], data[st_off : st_off + sb])
        if ent < 0:
            return ent
        out_ent._obj.value = ent
        return ntok


def _make_req(prompt_ids: List[int], slot: int = 0, **kwargs: Any) -> SimpleNamespace:
    return SimpleNamespace(
        req_id=kwargs.get("req_id", "req-test"),
        prompt_ids=list(prompt_ids),
        slot=slot,
        prefill_pos=0,
        hist=[],
        priority=0,
        has_vision=kwargs.get("has_vision", False),
        lora_key=kwargs.get("lora_key", 0),
        pkv_max_snap_len=kwargs.get("pkv_max_snap_len", None),
        pkv_cached_tokens=0,
        prefill_tokens_done=0,
        prefill_gpu_s=0.0,
    )


def test_compute_model_sig_is_deterministic_and_sensitive(tmp_path: Path) -> None:
    gguf_a = tmp_path / "model_a.gguf"
    gguf_b = tmp_path / "model_b.gguf"
    gguf_a.write_bytes(b"A" * 1024)
    gguf_b.write_bytes(b"B" * 2048)

    sig1 = compute_model_sig(str(gguf_a), "tq2", 1048576)
    sig2 = compute_model_sig(str(gguf_a), "tq2", 1048576)
    assert sig1 == sig2 and sig1 != 0
    assert sig1 != compute_model_sig(str(gguf_a), "tq3", 1048576)
    assert sig1 != compute_model_sig(str(gguf_a), "tq2", 262144)
    assert sig1 != compute_model_sig(str(gguf_b), "tq2", 1048576)
    assert compute_prefix_hash([1, 2, 3], 0) == compute_prefix_hash([1, 2, 3], 0)
    assert compute_prefix_hash([1, 2, 3], 0) != compute_prefix_hash([1, 2, 4], 0)


def test_disk_pkv_save_restart_and_restore_roundtrip(tmp_path: Path) -> None:
    cache_dir = tmp_path / "pkv-cache"
    sig = compute_model_sig("/models/aitherzeal.gguf", "tq2", 1048576, gguf_size=5_900_000_000)

    lib1 = _FakeDiskPrefixKvLib(max_entries=4)
    pkv1 = PrefixKV(lib1, ctypes.c_void_p(1), min_tokens=256, disk_dir=str(cache_dir), max_disk_gib=1.0, model_sig=sig)
    try:
        # 1024-token prompt -> boundary at 960 (>= 512 disk threshold)
        prompt = [1000 + (i % 500) for i in range(1024)]
        req1 = _make_req(prompt, slot=0)
        assert pkv1.admit(req1, []) == 0
        assert 960 in req1.pkv_snaps
        req1.prefill_pos = 960
        pkv1.after_chunk(req1)
        assert pkv1.flush_disk_saves(timeout=5.0) is True

        st1 = pkv1.engine_stats()
        assert st1["disk_enabled"] is True
        assert st1["disk_dir"] == str(cache_dir)
        assert st1["disk_saves"] == 1
        assert st1["disk_entries"] == 1
        assert st1["disk_bytes"] > 0
        assert st1["ram_entries"] == 1
        assert (cache_dir / PKV_DISK_INDEX_FILENAME).is_file()
        pkv_files = list(cache_dir.glob("*.pkv"))
        assert len(pkv_files) == 1
        assert pkv_files[0].read_bytes()[:8] == PKV_DISK_MAGIC
    finally:
        pkv1.close()

    # Simulate FULL service restart: brand-new empty VRAM engine + brand-new PrefixKV pointing at same NVMe dir!
    lib2 = _FakeDiskPrefixKvLib(max_entries=4)
    pkv2 = PrefixKV(lib2, ctypes.c_void_p(2), min_tokens=256, disk_dir=str(cache_dir), max_disk_gib=1.0, model_sig=sig)
    try:
        assert pkv2.engine_stats()["ram_entries"] == 0
        assert pkv2.engine_stats()["disk_entries"] == 1

        # Replay exact prefix + new 20-token suffix
        req2 = _make_req(prompt[:960] + [9900 + i for i in range(20)], slot=0)
        restored = pkv2.admit(req2, [])
        assert restored == 960
        assert req2.prefill_pos == 960
        assert req2.pkv_cached_tokens == 960
        assert lib2.slot_states[0] == prompt[:960]

        st2 = pkv2.engine_stats()
        assert st2["disk_hits"] == 1
        assert st2["disk_hit_tokens"] == 960
        assert st2["hits"] >= 1
        assert st2["hit_tokens"] >= 960
        assert st2["ram_entries"] == 1

        # Subsequent replay hits VRAM directly (no redundant disk hit!)
        req3 = _make_req(prompt[:960] + [8800 + i for i in range(10)], slot=1)
        assert pkv2.admit(req3, []) == 960
        assert pkv2.engine_stats()["disk_hits"] == 1
    finally:
        pkv2.close()


def test_disk_pkv_corrupt_and_model_sig_mismatch_fail_closed(tmp_path: Path) -> None:
    cache_dir = tmp_path / "pkv-corrupt"
    sig_good = 0x1122334455667788
    sig_wrong = 0x99AABBCCDDEEFF00

    lib = _FakeDiskPrefixKvLib(max_entries=4)
    pkv = PrefixKV(lib, ctypes.c_void_p(1), min_tokens=256, disk_dir=str(cache_dir), max_disk_gib=1.0, model_sig=sig_good)
    prompt = [200 + i for i in range(700)]
    try:
        ent = pkv.insert(0, prompt, 640)
        assert ent >= 0
        assert pkv.flush_disk_saves(timeout=5.0) is True
        pkv_file = next(cache_dir.glob("*.pkv"))

        # Direct load with wrong model_sig fails closed (-15)
        rc, out_e = pkv.load_entry_from_disk(str(pkv_file), expected_model_sig=sig_wrong)
        assert rc == -15 and out_e == -1
    finally:
        pkv.close()

    # Corrupt 1 byte inside payload -> cold-VRAM PrefixKV must fail closed without crashing!
    raw = bytearray(pkv_file.read_bytes())
    raw[len(raw) // 2] ^= 0x5A
    pkv_file.write_bytes(bytes(raw))

    lib_cold = _FakeDiskPrefixKvLib(max_entries=4)
    pkv_cold = PrefixKV(lib_cold, ctypes.c_void_p(2), min_tokens=256, disk_dir=str(cache_dir), max_disk_gib=1.0, model_sig=sig_good)
    try:
        req = _make_req(prompt, slot=0)
        assert pkv_cold.admit(req, []) == 0  # gracefully misses -> normal prefill
        assert req.prefill_pos == 0
        st = pkv_cold.engine_stats()
        assert st["disk_hits"] == 0
        assert st["disk_load_errors"] == 1
        assert st["disk_entries"] == 0  # corrupt entry quarantined out of index
    finally:
        pkv_cold.close()

    # Restart with wrong model_sig skips incompatible index entries cleanly
    cache_dir2 = tmp_path / "pkv-sig-mismatch"
    lib_a = _FakeDiskPrefixKvLib(max_entries=4)
    pkv_a = PrefixKV(lib_a, ctypes.c_void_p(1), min_tokens=256, disk_dir=str(cache_dir2), max_disk_gib=1.0, model_sig=sig_good)
    try:
        assert pkv_a.insert(0, prompt, 640) >= 0
        assert pkv_a.flush_disk_saves(timeout=5.0) is True
    finally:
        pkv_a.close()

    lib_b = _FakeDiskPrefixKvLib(max_entries=4)
    pkv_b = PrefixKV(lib_b, ctypes.c_void_p(2), min_tokens=256, disk_dir=str(cache_dir2), max_disk_gib=1.0, model_sig=sig_wrong)
    try:
        req = _make_req(prompt, slot=0)
        assert pkv_b.admit(req, []) == 0
        assert pkv_b.engine_stats()["disk_hits"] == 0
    finally:
        pkv_b.close()


def test_disk_pkv_lru_cap_evicts_oldest_by_mtime(tmp_path: Path) -> None:
    cache_dir = tmp_path / "pkv-lru"
    sig = 0xABCDEF1234567890
    # Each 640-token entry = 10 pages * 4096 + 2048 state + 2560 toks + 88 = 45,656 B (~44.6 KiB)
    # Set budget to ~100 KiB -> fits at most 2 entries; saving 3rd evicts oldest!
    max_gib = (100 * 1024) / (1024 ** 3)
    lib = _FakeDiskPrefixKvLib(max_entries=8, page_bytes=4096, state_bytes=2048)
    pkv = PrefixKV(lib, ctypes.c_void_p(1), min_tokens=256, disk_dir=str(cache_dir), max_disk_gib=max_gib, model_sig=sig)
    try:
        p1 = [10000 + i for i in range(640)]
        p2 = [20000 + i for i in range(640)]
        p3 = [30000 + i for i in range(640)]

        assert pkv.insert(0, p1, 640) >= 0
        assert pkv.flush_disk_saves(timeout=5.0) is True
        time.sleep(0.02)

        assert pkv.insert(0, p2, 640) >= 0
        assert pkv.flush_disk_saves(timeout=5.0) is True
        assert pkv.engine_stats()["disk_entries"] == 2
        assert pkv.engine_stats()["disk_evicts"] == 0

        # Touch p1 via a cold-VRAM disk hit so p1 becomes NEWER than p2 -> p2 should be evicted when p3 arrives!
        lib.clear_vram()
        time.sleep(0.02)
        hit_p, hit_ent = pkv.lookup(p1 + [1], 640)
        assert hit_p == 640 and hit_ent >= 0
        time.sleep(0.02)

        assert pkv.insert(0, p3, 640) >= 0
        assert pkv.flush_disk_saves(timeout=5.0) is True

        st = pkv.engine_stats()
        assert st["disk_entries"] == 2
        assert st["disk_evicts"] == 1
        assert st["disk_bytes"] <= pkv.max_disk_bytes

        # Verify p1 and p3 survived while p2 (LRU) was evicted!
        lib.clear_vram()
        assert pkv.lookup(p2 + [1], 640) == (0, -1)
        assert pkv.lookup(p1 + [1], 640)[0] == 640
        assert pkv.lookup(p3 + [1], 640)[0] == 640
    finally:
        pkv.close()


def test_sse_aither_progress_chunk_schema_and_live_http_stream() -> None:
    req = _make_req(list(range(4000)), slot=0, req_id="req-4k")
    req.prefill_pos = 2048
    req.pkv_cached_tokens = 1024
    req.prefill_tokens_done = 1024
    req.prefill_gpu_s = 4.0

    prog = build_prefill_progress_payload(req, last_prefill_tps=250.0)
    assert prog == {
        "phase": "prefill",
        "done": 2048,
        "total": 4000,
        "pct": 51.2,
        "tps": 256.0,
        "pkv_hit": 1024,
    }
    chunk = build_sse_progress_chunk("chatcmpl-test", 1766275000, "aitherzeal-35b-v2-128e", prog)
    assert chunk["id"] == "chatcmpl-test"
    assert chunk["object"] == "chat.completion.chunk"
    assert chunk["choices"] == [{"index": 0, "delta": {}, "finish_reason": None}]
    assert chunk["aither_progress"] == prog

    # End-to-end HTTP test with ThreadingHTTPServer + _make_handler checking SSE progress & GET /health
    fake_pkv_stats = {
        "enabled": 1,
        "ram_entries": 1,
        "hits": 2,
        "hit_tokens": 3968,
        "disk_dir": "/tmp/pkv",
        "disk_entries": 1,
        "disk_bytes": 79245312,
        "disk_hits": 1,
        "disk_hit_tokens": 3968,
        "disk_saves": 1,
    }
    active_prog = [{"slot": 0, "req_id": "req-live", **prog}]

    class _FakeEngine:
        gguf_path = "/models/AitherZeal-35B-v2-128E-PTQ1_0-MoTE.gguf"
        mmproj_ready = False
        mmproj_path = None
        mmproj_vram_bytes = 0
        exp_type = 143
        gpu_exp_layers = 40
        gpu_bytes = 5_900_000_000
        mtp_info = None
        dflash2_info = None
        _ple_buf = b""
        ple_mode = "ssd-lru"
        ple_type = 6
        ple_row_bytes = 88
        ple_is_sidecar = False
        graph_captured = True
        max_ctx = 1048576
        n_ctx_train = 1048576
        n_slots = 2
        kv_quant_str = "tq2"
        kv_bytes_per_page = 209920
        meta: Dict[str, Any] = {}
        lora_supported = False
        logprobs_supported = False
        lib = SimpleNamespace()
        handle = None

        def kv_stats(self):
            return 64, 16384

        def resolve_request_lora(self, _raw):
            return {}

    class _FakeSched:
        engine = _FakeEngine()
        model_id = "aitherzeal-35b-v2-128e"
        extra_aliases: List[str] = []
        started_at = time.time()
        last_single_tps = 50.0
        last_batch_tps = 50.0
        last_batch_size = 1
        requests_served = 3
        _pkv = SimpleNamespace(engine_stats=lambda: dict(fake_pkv_stats))

        def slots_snapshot(self):
            return [{"id": 0, "is_processing": True, "pos": 2048, "n_ctx": 1048576, "state": "prefill", "priority": 0, "n_prompt": 4000}]

        def prefill_progress_snapshot(self):
            return list(active_prog)

        def scheduler_status(self):
            return {"prefix_kv": dict(fake_pkv_stats), "prefill_progress": list(active_prog)}

        def submit(self, prompt_text, max_new_tokens, temperature, top_p, stop, **_kw):
            r = _GenRequest(
                req_id="req-sse",
                priority=0,
                seq_no=1,
                prompt_ids=list(range(4000)),
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                stop_strs=[],
            )

            def _produce():
                r.out_q.put(("progress", {"phase": "prefill", "done": 1024, "total": 4000, "pct": 25.6, "tps": 220.0, "pkv_hit": 0}))
                r.out_q.put(("progress", {"phase": "prefill", "done": 2560, "total": 4000, "pct": 64.0, "tps": 240.0, "pkv_hit": 0}))
                r.out_q.put(("delta", "Hello"))
                r.out_q.put(("delta", " world"))
                r.out_q.put((
                    "done",
                    {
                        "prompt_tokens": 4000,
                        "cached_tokens": 0,
                        "completion_tokens": 2,
                        "prefill_ms": 16000.0,
                        "decode_ms": 40.0,
                        "decode_tps": 50.0,
                        "finish_reason": "stop",
                        "text": "Hello world",
                    },
                ))

            threading.Thread(target=_produce, daemon=True).start()
            return r

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(_FakeSched()))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/health")
        resp = conn.getresponse()
        assert resp.status == 200
        health = json.loads(resp.read().decode("utf-8"))
        for k in ("enabled", "ram_entries", "hits", "hit_tokens", "disk_dir", "disk_entries", "disk_bytes", "disk_hits", "disk_hit_tokens", "disk_saves"):
            assert k in health["prefix_kv"], f"missing key {k} in /health prefix_kv"
        assert health["prefill_progress"] == active_prog
        conn.close()

        conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        body = json.dumps({"model": "aitherzeal-35b-v2-128e", "messages": [{"role": "user", "content": "hi"}], "stream": True})
        conn2.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json"})
        resp2 = conn2.getresponse()
        assert resp2.status == 200
        raw_sse = resp2.read().decode("utf-8")
        conn2.close()

        frames = []
        for line in raw_sse.splitlines():
            if line.startswith("data: ") and line != "data: [DONE]":
                frames.append(json.loads(line[6:]))
        prog_frames = [f for f in frames if "aither_progress" in f]
        delta_frames = [f for f in frames if f["choices"][0]["delta"].get("content")]
        assert len(prog_frames) == 2
        assert prog_frames[0]["choices"] == [{"index": 0, "delta": {}, "finish_reason": None}]
        assert prog_frames[0]["aither_progress"]["phase"] == "prefill"
        assert prog_frames[0]["aither_progress"]["done"] == 1024
        assert prog_frames[1]["aither_progress"]["done"] == 2560
        assert "".join(f["choices"][0]["delta"]["content"] for f in delta_frames) == "Hello world"
    finally:
        srv.shutdown()
        srv.server_close()


def test_native_cuda_pkv_save_load_roundtrip_and_fail_closed(tmp_path: Path) -> None:
    """Exercise the real sm_120 libawzeal_qwen4_v2.so C API: load -> save -> bit-identical verify -> corruption rejection."""
    so_path = REPO_ROOT / "build" / "libawzeal_qwen4_v2.so"
    if not so_path.is_file():
        pytest.skip("build/libawzeal_qwen4_v2.so not built")
    try:
        lib = ctypes.CDLL(str(so_path))
    except OSError as exc:
        pytest.skip(f"cannot load {so_path}: {exc}")

    for sym in ("q4_pkv_save_entry", "q4_pkv_load_entry", "q4_pkv_entry_serialized_size", "q4_pkv_serialize_entry"):
        assert hasattr(lib, sym), f"missing exported symbol {sym}"

    lib.q4_get_vram.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    free_b, total_b = ctypes.c_size_t(0), ctypes.c_size_t(0)
    lib.q4_get_vram(ctypes.byref(free_b), ctypes.byref(total_b))
    if total_b.value == 0 or free_b.value < 600 * 1024 * 1024:
        pytest.skip(f"insufficient free VRAM for native CUDA engine test ({free_b.value // (1024*1024)} MiB free)")

    lib.q4_create_v2.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.q4_create_v2.restype = ctypes.c_void_p
    lib.q4_destroy_v2.argtypes = [ctypes.c_void_p]
    lib.q4_kv_page_bytes.argtypes = [ctypes.c_void_p]
    lib.q4_kv_page_bytes.restype = ctypes.c_size_t
    lib.q4_pkv_load_entry.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int)]
    lib.q4_pkv_load_entry.restype = ctypes.c_int
    lib.q4_pkv_save_entry.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint64]
    lib.q4_pkv_save_entry.restype = ctypes.c_int
    lib.q4_pkv_evict.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.q4_pkv_evict.restype = ctypes.c_int
    lib.q4_pkv_restore.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.q4_pkv_restore.restype = ctypes.c_int
    lib.q4_pkv_lookup.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    lib.q4_pkv_lookup.restype = ctypes.c_int
    lib.q4_pkv_slot_pages.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
    lib.q4_pkv_slot_pages.restype = ctypes.c_int
    lib.q4_pkv_page_hash.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.q4_pkv_page_hash.restype = ctypes.c_ulonglong
    lib.q4_pkv_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_longlong)]
    lib.q4_slot_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]

    prev_me = os.environ.get("AWZEAL_PKV_MAX_ENTRIES")
    os.environ["AWZEAL_PKV_MAX_ENTRIES"] = "2"
    handle = lib.q4_create_v2(2048, 2, 32, 1, ctypes.c_float(1e-6), ctypes.c_float(1e6))
    if prev_me is None:
        os.environ.pop("AWZEAL_PKV_MAX_ENTRIES", None)
    else:
        os.environ["AWZEAL_PKV_MAX_ENTRIES"] = prev_me
    assert handle, "q4_create_v2 returned NULL"

    try:
        page_bytes = int(lib.q4_kv_page_bytes(handle))
        assert page_bytes == 209920  # tq2
        state_bytes = 66179072  # 30*3*8192 + 30*32*128*128 + 9*8192 + 10*4*128 floats * 4 B

        # Synthesize a valid 512-token (8-page) AWPKV001 binary with deterministic non-zero KV & recurrent state
        toks = [100 + (i * 37) % 50000 for i in range(512)]
        n_pages = 8
        model_sig = 0xCAFEBABE12345678
        tok_hash = _pkv_hash_tokens(0, toks)
        hdr = struct.pack(
            PKV_DISK_HDR_FMT,
            PKV_DISK_MAGIC,
            1,
            1,
            model_sig,
            0,
            tok_hash,
            len(toks),
            n_pages,
            0,
            -1,
            page_bytes,
            state_bytes,
            0,
            0,
        )
        tok_bytes = struct.pack(f"<{len(toks)}i", *toks)
        kv_blob = (bytes(range(256)) * ((n_pages * page_bytes // 256) + 1))[: n_pages * page_bytes]
        state_blob = (bytes([(i * 13 + 7) & 0xFF for i in range(256)]) * ((state_bytes // 256) + 1))[:state_bytes]
        body = hdr + tok_bytes + kv_blob + state_blob
        raw_valid = body + struct.pack("<Q", _pkv_fnv64_fast(body))

        p_in = tmp_path / "seed.pkv"
        p_out = tmp_path / "roundtrip.pkv"
        p_in.write_bytes(raw_valid)

        # 1. Load into GPU VRAM via q4_pkv_load_entry
        ent_id = ctypes.c_int(-1)
        rc = int(lib.q4_pkv_load_entry(handle, str(p_in).encode("utf-8"), ctypes.c_uint64(model_sig), ctypes.byref(ent_id)))
        assert rc == 512 and ent_id.value >= 0

        # 2. Verify lookup finds the loaded entry and restore maps pages into slot 0
        arr = (ctypes.c_int32 * (len(toks) + 1))(*(toks + [999]))
        found_ent = ctypes.c_int(-1)
        assert int(lib.q4_pkv_lookup(handle, arr, len(toks) + 1, len(toks), ctypes.byref(found_ent))) == 512
        assert found_ent.value == ent_id.value
        assert int(lib.q4_pkv_restore(handle, ent_id.value, 0)) == 512

        pages_before = (ctypes.c_int32 * 16)()
        assert int(lib.q4_pkv_slot_pages(handle, 0, pages_before, 16)) == n_pages
        hashes_before = [int(lib.q4_pkv_page_hash(handle, int(pages_before[i]))) for i in range(n_pages)]

        # 3. Save from GPU VRAM back to NVMe via q4_pkv_save_entry -> MUST BE BIT-IDENTICAL!
        assert int(lib.q4_pkv_save_entry(handle, ent_id.value, str(p_out).encode("utf-8"), ctypes.c_uint64(model_sig))) == 0
        assert p_out.read_bytes() == raw_valid

        # 4. Evict all VRAM entries + reset slot 0 -> reload saved file -> page hashes MUST BE BIT-IDENTICAL!
        lib.q4_slot_reset(handle, 0)
        assert int(lib.q4_pkv_evict(handle, -1)) == 0
        ent_id2 = ctypes.c_int(-1)
        rc2 = int(lib.q4_pkv_load_entry(handle, str(p_out).encode("utf-8"), ctypes.c_uint64(model_sig), ctypes.byref(ent_id2)))
        assert rc2 == 512 and ent_id2.value >= 0
        assert int(lib.q4_pkv_restore(handle, ent_id2.value, 1)) == 512
        pages_after = (ctypes.c_int32 * 16)()
        assert int(lib.q4_pkv_slot_pages(handle, 1, pages_after, 16)) == n_pages
        hashes_after = [int(lib.q4_pkv_page_hash(handle, int(pages_after[i]))) for i in range(n_pages)]
        assert hashes_after == hashes_before

        # 5. Fail-closed checks: wrong model_sig, corrupt byte, bad magic, truncated file -> all < 0, zero crash!
        bad_ent = ctypes.c_int(-1)
        assert int(lib.q4_pkv_load_entry(handle, str(p_out).encode("utf-8"), ctypes.c_uint64(model_sig ^ 1), ctypes.byref(bad_ent))) == -15
        assert bad_ent.value == -1

        p_corrupt = tmp_path / "corrupt.pkv"
        corrupt = bytearray(raw_valid)
        corrupt[4096] ^= 0x01
        p_corrupt.write_bytes(bytes(corrupt))
        assert int(lib.q4_pkv_load_entry(handle, str(p_corrupt).encode("utf-8"), ctypes.c_uint64(model_sig), ctypes.byref(bad_ent))) == -22

        p_magic = tmp_path / "bad_magic.pkv"
        p_magic.write_bytes(b"NOTAPKV!" + raw_valid[8:])
        assert int(lib.q4_pkv_load_entry(handle, str(p_magic).encode("utf-8"), ctypes.c_uint64(model_sig), ctypes.byref(bad_ent))) == -13

        p_trunc = tmp_path / "trunc.pkv"
        p_trunc.write_bytes(raw_valid[:-16])
        assert int(lib.q4_pkv_load_entry(handle, str(p_trunc).encode("utf-8"), ctypes.c_uint64(model_sig), ctypes.byref(bad_ent))) == -20
    finally:
        lib.q4_destroy_v2(handle)
