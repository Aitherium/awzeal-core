"""Unit tests for decode-time PrefixKV single-token anchor snapshots in python/awzeal_prefix_kv.py."""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from awzeal_prefix_kv import (  # noqa: E402
    DEFAULT_ANCHOR_TOKENS,
    PAGE,
    PrefixKV,
    resolve_anchor_token_ids,
    should_anchor_token,
)

TOK_IM_END = 151645
TOK_TOOL_CALL = 151657
TOK_TOOL_CALL_END = 151658
TOK_THINK_END = 151668


class _MockCAbiFunc:
    """Callable accepting ctypes argtypes/restype assignments like ctypes.CDLL functions."""

    def __init__(self, fn):
        self._fn = fn
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self._fn(*args)


class _FakePrefixKvLib:
    """In-memory mock of libawzeal_qwen4_v2_pkv.so with full boundary + anchor + LoRA semantics."""

    def __init__(self, max_entries: int = 8, include_anchor_symbols: bool = True) -> None:
        self.enabled = True
        self.max_entries = max_entries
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
            "anchor_inserts": 0,
            "anchor_hits": 0,
            "anchor_cow_pages": 0,
        }

        self.q4_pkv_enabled = _MockCAbiFunc(self._enabled)
        self.q4_pkv_lookup = _MockCAbiFunc(lambda h, arr, n, mp, oe: self._lookup_keyed(h, arr, n, mp, 0, oe))
        self.q4_pkv_lookup_keyed = _MockCAbiFunc(self._lookup_keyed)
        self.q4_pkv_restore = _MockCAbiFunc(self._restore)
        self.q4_pkv_insert = _MockCAbiFunc(lambda h, sl, arr, p: self._insert_keyed(h, sl, arr, p, 0))
        self.q4_pkv_insert_keyed = _MockCAbiFunc(self._insert_keyed)
        self.q4_pkv_fork = _MockCAbiFunc(lambda h, s, d, p: p // PAGE)
        self.q4_pkv_stats = _MockCAbiFunc(self._stats)

        if include_anchor_symbols:
            self.awzeal_prefix_kv_should_anchor = _MockCAbiFunc(self._should_anchor)
            self.awzeal_prefix_kv_snapshot_anchor = _MockCAbiFunc(
                lambda h, sl, arr, p, atok: self._snapshot_anchor_keyed(h, sl, arr, p, atok, 0)
            )
            self.awzeal_prefix_kv_snapshot_anchor_keyed = _MockCAbiFunc(self._snapshot_anchor_keyed)
            self.awzeal_prefix_kv_anchor_stats = _MockCAbiFunc(self._anchor_stats)

    @staticmethod
    def _unpack_int(val: Any) -> int:
        return int(val.value) if hasattr(val, "value") else int(val)

    @staticmethod
    def _unpack_arr(arr: Any, n: int) -> List[int]:
        return [int(arr[i]) for i in range(n)]

    def _enabled(self, _h: Any) -> int:
        return 1 if self.enabled else 0

    def _should_anchor(self, tok: Any, arr: Any, n: Any) -> int:
        tid = self._unpack_int(tok)
        cnt = self._unpack_int(n)
        if tid < 0 or cnt <= 0:
            return 0
        return 1 if tid in self._unpack_arr(arr, cnt) else 0

    def _insert_internal(self, slot: int, toks: List[int], lora_key: int, is_anchor: bool, anchor_tok: int) -> int:
        p = len(toks)
        if p <= 0:
            return -5
        for idx, en in enumerate(self.entries):
            if en is not None and en["P"] == p and en["lora_key"] == lora_key and en["toks"] == toks:
                self.tick += 1
                en["lru"] = self.tick
                return idx
        victim = next((i for i, en in enumerate(self.entries) if en is None), -1)
        if victim < 0:
            # Mirror CUDA eviction policy: preserve up to max_entries//2 64-tok boundaries under anchor pressure
            boundaries = [i for i, en in enumerate(self.entries) if en is not None and not en["is_anchor"]]
            anchors = [i for i, en in enumerate(self.entries) if en is not None and en["is_anchor"]]
            if is_anchor and len(boundaries) <= self.max_entries // 2 and anchors:
                victim = min(anchors, key=lambda i: self.entries[i]["lru"])
            else:
                victim = min(range(self.max_entries), key=lambda i: self.entries[i]["lru"])
            self.stats["evicts"] += 1
        self.tick += 1
        self.entries[victim] = {
            "P": p,
            "toks": list(toks),
            "lora_key": lora_key,
            "is_anchor": is_anchor,
            "anchor_tok": anchor_tok if is_anchor else -1,
            "lru": self.tick,
            "slot": slot,
        }
        self.stats["inserts"] += 1
        if is_anchor:
            self.stats["anchor_inserts"] += 1
            if p % PAGE != 0:
                self.stats["cow_pages"] += 1
                self.stats["anchor_cow_pages"] += 1
        return victim

    def _insert_keyed(self, _h: Any, slot: Any, arr: Any, p: Any, lora_key: Any) -> int:
        plen = self._unpack_int(p)
        toks = self._unpack_arr(arr, plen)
        is_anchor = (plen % PAGE) != 0
        return self._insert_internal(
            self._unpack_int(slot),
            toks,
            self._unpack_int(lora_key),
            is_anchor,
            toks[-1] if is_anchor else -1,
        )

    def _snapshot_anchor_keyed(self, _h: Any, slot: Any, arr: Any, p: Any, atok: Any, lora_key: Any) -> int:
        plen = self._unpack_int(p)
        toks = self._unpack_arr(arr, plen)
        return self._insert_internal(
            self._unpack_int(slot),
            toks,
            self._unpack_int(lora_key),
            True,
            self._unpack_int(atok),
        )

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
            if self.entries[best_i]["is_anchor"]:
                self.stats["anchor_hits"] += 1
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
            128,
            65536,
        ]
        for i, v in enumerate(vals):
            buf[i] = v

    def _anchor_stats(self, _h: Any, buf: Any) -> None:
        live_anchors = sum(1 for en in self.entries if en is not None and en["is_anchor"])
        buf[0] = self.stats["anchor_inserts"]
        buf[1] = self.stats["anchor_hits"]
        buf[2] = self.stats["anchor_cow_pages"]
        buf[3] = live_anchors


class _FakeHfTokenizer:
    def __init__(self, mapping: Dict[str, List[int]]) -> None:
        self._map = mapping

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        assert add_special_tokens is False
        return list(self._map.get(text, [1, 2]))


def _make_req(prompt_ids: List[int], slot: int = 0, **kwargs: Any) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_ids=list(prompt_ids),
        slot=slot,
        prefill_pos=0,
        hist=[],
        priority=0,
        has_vision=kwargs.get("has_vision", False),
        lora_key=kwargs.get("lora_key", 0),
        pkv_max_snap_len=kwargs.get("pkv_max_snap_len", None),
    )


def test_resolve_anchor_token_ids_autodetects_vocab_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    vocab = {
        "<tool_call>": TOK_TOOL_CALL,
        "</tool_call>": TOK_TOOL_CALL_END,
        "</think>": TOK_THINK_END,
        "<|im_end|>": TOK_IM_END,
        "<custom>": 200001,
    }
    monkeypatch.delenv("AWZEAL_PREFIX_ANCHOR_TOKENS", raising=False)

    # 1. Mapping vocab auto-detection
    assert resolve_anchor_token_ids(vocab) == [TOK_IM_END, TOK_TOOL_CALL, TOK_TOOL_CALL_END, TOK_THINK_END]
    assert DEFAULT_ANCHOR_TOKENS == ("<tool_call>", "</tool_call>", "</think>", "<|im_end|>")

    # 2. HF-style tokenizer.encode(..., add_special_tokens=False) — skips multi-token entries
    hf_tok = _FakeHfTokenizer({
        "<tool_call>": [TOK_TOOL_CALL],
        "</think>": [TOK_THINK_END],
        "<|im_end|>": [TOK_IM_END],
        "</tool_call>": [27, 47, 88],  # multi-token -> skipped
    })
    assert resolve_anchor_token_ids(hf_tok) == [TOK_IM_END, TOK_TOOL_CALL, TOK_THINK_END]

    # 3. AWZEAL_PREFIX_ANCHOR_TOKENS env override: numeric + string + dedup + ignore multi-token/negative
    monkeypatch.setenv("AWZEAL_PREFIX_ANCHOR_TOKENS", f"{TOK_TOOL_CALL}, </think>, <custom>, {TOK_TOOL_CALL}, -5, nope")
    assert resolve_anchor_token_ids(vocab) == [TOK_TOOL_CALL, TOK_THINK_END, 200001]

    # 4. Explicit disable strings
    for off in ("", "0", "off", "OFF", "none", "false", "disabled"):
        assert resolve_anchor_token_ids(vocab, env_override=off) == []


def test_should_anchor_token_pure_and_native(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWZEAL_PREFIX_ANCHOR_TOKENS", raising=False)
    lib = _FakePrefixKvLib()
    vocab = {"<tool_call>": TOK_TOOL_CALL, "</think>": TOK_THINK_END}
    pkv = PrefixKV(lib, ctypes.c_void_p(1), min_tokens=128, tokenizer=vocab)

    assert pkv.anchors_enabled is True
    assert should_anchor_token(TOK_TOOL_CALL, pkv.anchor_token_ids) is True
    assert should_anchor_token(-1, pkv.anchor_token_ids) is False
    assert pkv.should_anchor(TOK_TOOL_CALL) is True
    assert pkv.should_anchor(TOK_THINK_END) is True
    assert pkv.should_anchor(9999) is False
    assert pkv.should_anchor(-1) is False


def test_decode_time_mid_block_anchors_pos_73_and_131_and_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWZEAL_PREFIX_ANCHOR_TOKENS", raising=False)
    lib = _FakePrefixKvLib(max_entries=8)
    vocab = {
        "<tool_call>": TOK_TOOL_CALL,
        "</tool_call>": TOK_TOOL_CALL_END,
        "</think>": TOK_THINK_END,
        "<|im_end|>": TOK_IM_END,
    }
    pkv = PrefixKV(lib, ctypes.c_void_p(1), min_tokens=128, tokenizer=vocab)

    # Turn 1: 70-token prompt (< min_tokens=128) + decode through </think> at pos 73,
    # <tool_call> at pos 131, and <|im_end|> turn-end at pos 139.
    prompt_t1 = list(range(100, 170))
    req1 = _make_req(prompt_t1, slot=0)
    assert pkv.admit(req1, []) == 0
    req1.prefill_pos = len(prompt_t1)
    req1.hist = list(prompt_t1)

    # Step 1 & 2: regular tokens (no anchor)
    for tok in (500, 501):
        assert pkv.on_decode_step(req1, tok) == -1
        req1.hist.append(tok)

    # Step 3: emit </think> -> arms pending anchor for target len 73
    assert pkv.on_decode_step(req1, TOK_THINK_END) == -1
    req1.hist.append(TOK_THINK_END)
    assert len(req1.hist) == 73
    assert req1.pkv_pending_anchor == (TOK_THINK_END, 73)

    # Step 4: forward </think> into GPU slot -> on_decode_step flushes exact snapshot at P = 73!
    ent73 = pkv.on_decode_step(req1, 600)
    assert ent73 >= 0
    assert req1.pkv_pending_anchor is None
    req1.hist.append(600)

    # Advance to pos 130, then emit <tool_call> at pos 131
    for t in range(601, 657):
        assert pkv.on_decode_step(req1, t) == -1
        req1.hist.append(t)
    assert len(req1.hist) == 130
    assert pkv.on_decode_step(req1, TOK_TOOL_CALL) == -1
    req1.hist.append(TOK_TOOL_CALL)
    assert len(req1.hist) == 131

    # Forward <tool_call> -> flushes exact snapshot at P = 131!
    ent131 = pkv.on_decode_step(req1, 700)
    assert ent131 >= 0 and ent131 != ent73
    req1.hist.append(700)

    # Emit 7 more tokens then stop on <|im_end|> (pos 139) -> snapshots completed turn before slot reset!
    for t in range(701, 708):
        assert pkv.on_decode_step(req1, t) == -1
        req1.hist.append(t)
    assert len(req1.hist) == 139
    ent139 = pkv.on_decode_step(req1, TOK_IM_END, finished=True)
    assert ent139 >= 0

    # Turn 2a: agent rewrites continuation right after </think> (pos 73)
    req2a = _make_req(req1.hist[:73] + [9001, 9002, 9003], slot=1)
    assert pkv.admit(req2a, []) == 73
    assert req2a.prefill_pos == 73
    assert req2a.pkv_cached_tokens == 73
    assert req2a.hist == req1.hist[:73]
    assert lib.slot_states[1] == req1.hist[:73]

    # Turn 2b: agent rewrites tool payload right after <tool_call> (pos 131)
    req2b = _make_req(req1.hist[:131] + [8001, 8002, 8003], slot=1)
    assert pkv.admit(req2b, []) == 131
    assert req2b.prefill_pos == 131

    # Turn 2c: multi-turn follow-up after completed Turn 1 (pos 139)
    req2c = _make_req(req1.hist[:139] + [TOK_IM_END, 9500, 9501], slot=1)
    assert pkv.admit(req2c, []) == 139
    assert req2c.prefill_pos == 139

    stats = pkv.engine_stats()
    assert stats["anchors_enabled"] is True
    assert stats["policy_anchor_inserts"] == 3
    assert stats["policy_anchor_hits"] == 3
    assert stats["policy_anchor_hit_tokens"] == 73 + 131 + 139
    assert stats["engine_anchor_inserts"] == 3
    assert stats["engine_anchor_hits"] == 3
    assert stats["engine_anchor_cow_pages"] == 3


def test_anchors_preserve_64tok_boundaries_and_pick_deepest_match(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWZEAL_PREFIX_ANCHOR_TOKENS", raising=False)
    lib = _FakePrefixKvLib(max_entries=4)
    pkv = PrefixKV(lib, ctypes.c_void_p(1), min_tokens=64, anchor_token_ids=[TOK_TOOL_CALL, TOK_THINK_END])

    # Prompt of 150 tokens -> 64-tok boundary snapshots at 64 and 128
    prompt = list(range(1, 151))
    req = _make_req(prompt, slot=0)
    assert pkv.admit(req, []) == 0
    assert pkv.clamp(req, 150) == 128
    req.pkv_snaps.add(64)
    req.prefill_pos = 64
    pkv.after_chunk(req)
    req.prefill_pos = 128
    pkv.after_chunk(req)
    assert pkv.stats["inserts"] == 2

    # Decode mid-block anchors at 153, 157, 161, 165 (exceeds max_entries=4 -> must preserve 64 & 128 boundaries!)
    req.hist = list(prompt)
    for offset in (3, 7, 11, 15):
        while len(req.hist) < 150 + offset - 1:
            req.hist.append(4000 + len(req.hist))
        req.hist.append(TOK_TOOL_CALL)
        assert pkv.snapshot_anchor_now(req, anchor_tok=TOK_TOOL_CALL) >= 0

    # Diverging at pos 70 -> STILL hits preserved 64-tok boundary!
    r_b64 = _make_req(prompt[:70] + [9999], slot=1)
    assert pkv.admit(r_b64, []) == 64

    # Diverging at pos 135 -> STILL hits preserved 128-tok boundary!
    r_b128 = _make_req(prompt[:135] + [9999], slot=1)
    assert pkv.admit(r_b128, []) == 128

    # Matching through latest anchor at pos 165 -> hits deeper anchor 165!
    r_a165 = _make_req(req.hist[:165] + [8888], slot=1)
    assert pkv.admit(r_a165, []) == 165


def test_short_anchor_under_page_size_and_safety_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWZEAL_PREFIX_ANCHOR_TOKENS", raising=False)
    lib = _FakePrefixKvLib(max_entries=8)
    pkv = PrefixKV(
        lib,
        ctypes.c_void_p(1),
        min_tokens=256,
        anchor_token_ids=[TOK_THINK_END],
        max_anchors_per_req=2,
    )

    # 1. Anchor < 64 tokens (pos 45) still hits via admit() even when min_tokens=256!
    short_hist = list(range(10, 54)) + [TOK_THINK_END]
    assert len(short_hist) == 45
    r1 = _make_req(short_hist[:40], slot=0)
    r1.hist = list(short_hist)
    assert pkv.snapshot_anchor_now(r1, anchor_tok=TOK_THINK_END) >= 0

    r2 = _make_req(short_hist + [777, 778], slot=1)
    assert pkv.admit(r2, []) == 45

    # 2. Ephemeral recall cap blocks decode anchors past cap
    r_rec = _make_req(list(range(100)), slot=0, pkv_max_snap_len=64)
    r_rec.hist = list(range(72)) + [TOK_THINK_END]
    assert pkv.arm_decode_anchor(r_rec, TOK_THINK_END) is False
    assert pkv.snapshot_anchor_now(r_rec, anchor_tok=TOK_THINK_END) == -1

    # 3. Vision requests never snapshot decode anchors
    r_vis = _make_req(list(range(100)), slot=0, has_vision=True)
    r_vis.hist = list(range(72)) + [TOK_THINK_END]
    assert pkv.arm_decode_anchor(r_vis, TOK_THINK_END) is False
    assert pkv.snapshot_anchor_now(r_vis, anchor_tok=TOK_THINK_END) == -1

    # 4. LoRA key isolation + per-request anchor cap (max_anchors_per_req=2) + pos dedup
    lora_k = 0xABCDEF0123456789
    r_lora = _make_req(list(range(70)), slot=0, lora_key=lora_k)
    r_lora.hist = list(range(72)) + [TOK_THINK_END]
    assert pkv.snapshot_anchor_now(r_lora, pos=73, anchor_tok=TOK_THINK_END) >= 0
    assert pkv.snapshot_anchor_now(r_lora, pos=73, anchor_tok=TOK_THINK_END) == -1  # dedup
    r_lora.hist.extend([200, TOK_THINK_END])
    assert pkv.snapshot_anchor_now(r_lora, pos=75, anchor_tok=TOK_THINK_END) >= 0
    r_lora.hist.extend([201, TOK_THINK_END])
    assert pkv.snapshot_anchor_now(r_lora, pos=77, anchor_tok=TOK_THINK_END) == -1  # budget capped at 2

    # Base request must NOT hit LoRA anchor; matching LoRA request hits 75!
    r_base_probe = _make_req(r_lora.hist[:75] + [999], slot=1, lora_key=0)
    assert pkv.admit(r_base_probe, []) == 0
    r_lora_probe = _make_req(r_lora.hist[:75] + [999], slot=1, lora_key=lora_k)
    assert pkv.admit(r_lora_probe, []) == 75


def test_legacy_lib_fallback_without_native_anchor_symbols(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWZEAL_PREFIX_ANCHOR_TOKENS", raising=False)
    lib = _FakePrefixKvLib(max_entries=4, include_anchor_symbols=False)
    pkv = PrefixKV(lib, ctypes.c_void_p(1), min_tokens=128, anchor_token_ids=[TOK_TOOL_CALL])
    assert pkv._has_native_snapshot_anchor is False

    req = _make_req(list(range(70)), slot=0)
    req.hist = list(range(72)) + [TOK_TOOL_CALL]
    assert pkv.should_anchor(TOK_TOOL_CALL) is True
    assert pkv.snapshot_anchor_now(req, anchor_tok=TOK_TOOL_CALL) >= 0

    probe = _make_req(req.hist + [555], slot=1)
    assert pkv.admit(probe, []) == 73
