"""Regression tests for PrefixKV system-prompt/tail-guard/LoRA-keyed caching,
clean SSE streaming filter, reasoning_budget tool-call safety, sampling & tool_choice,
optional Bearer API key auth, and single-slot VRAM / pure-attention KV prefix reuse.
"""
from __future__ import annotations

import ctypes
import http.client
import json
import os
import queue
import random
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any, List, Optional

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import awzeal_prefix_kv as pkv_mod
import awzeal_qwen4_engine as q4_eng
import awzeal_qwen4_v2_serve as q4_srv
import awzeal_serve as az_srv


class _Fn:
    """Callable wrapper supporting ctypes .argtypes / .restype assignment."""

    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.argtypes: Any = None
        self.restype: Any = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(*args, **kwargs)


class _FakePkvLib:
    """In-memory fake lib implementing keyed & unkeyed q4_pkv_* symbols."""

    def __init__(self, *, keyed: bool = True) -> None:
        self.entries: dict[int, tuple[List[int], int]] = {}
        self.next_ent = 0
        self.restores: list[tuple[int, int]] = []
        self.inserts: list[tuple[int, int, int]] = []
        self.q4_pkv_enabled = _Fn(lambda _h: 1)
        self.q4_pkv_lookup = _Fn(lambda _h, arr, n, max_p, ep: self._lookup_impl(arr, n, max_p, 0, ep))
        self.q4_pkv_restore = _Fn(self._restore_impl)
        self.q4_pkv_insert = _Fn(lambda _h, slot, arr, p: self._insert_impl(slot, arr, p, 0))
        self.q4_pkv_fork = _Fn(lambda _h, _s, _d, _p: 0)
        self.q4_pkv_stats = _Fn(self._stats_impl)
        if keyed:
            self.q4_pkv_lookup_keyed = _Fn(
                lambda _h, arr, n, max_p, lk, ep: self._lookup_impl(arr, n, max_p, int(getattr(lk, "value", lk)), ep)
            )
            self.q4_pkv_insert_keyed = _Fn(
                lambda _h, slot, arr, p, lk: self._insert_impl(slot, arr, p, int(getattr(lk, "value", lk)))
            )

    def _lookup_impl(self, arr: Any, n: int, max_p: int, lora_key: int, ent_ptr: Any) -> int:
        ids = [int(arr[i]) for i in range(n)]
        best_p = 0
        best_e = -1
        for eid, (toks, lk) in self.entries.items():
            if lk != lora_key:
                continue
            p = len(toks)
            if p <= max_p and p <= n and p > best_p and ids[:p] == toks:
                best_p = p
                best_e = eid
        if best_p > 0:
            ent_ptr._obj.value = best_e
            return best_p
        return 0

    def _restore_impl(self, _h: Any, ent: int, slot: int) -> int:
        toks, _ = self.entries[ent]
        self.restores.append((ent, slot))
        return len(toks)

    def _insert_impl(self, slot: int, arr: Any, p: int, lora_key: int) -> int:
        toks = [int(arr[i]) for i in range(p)]
        eid = self.next_ent
        self.next_ent += 1
        self.entries[eid] = (toks, lora_key)
        self.inserts.append((slot, p, lora_key))
        return eid

    def _stats_impl(self, _h: Any, buf: Any) -> None:
        buf[0] = 1
        buf[2] = len(self.entries)


class _DummyReq:
    def __init__(
        self,
        prompt_ids: List[int],
        *,
        slot: int = 0,
        lora_key: int = 0,
        pkv_system_end: int = 0,
    ) -> None:
        self.prompt_ids = list(prompt_ids)
        self.slot = slot
        self.prefill_pos = 0
        self.hist: List[int] = []
        self.priority = 0
        self.has_vision = False
        self.lora_key = lora_key
        self.pkv_system_end = pkv_system_end
        self.pkv_cached_tokens = 0


def test_pkv_system_prompt_snapshot_reuses_across_new_conversations() -> None:
    lib = _FakePkvLib(keyed=True)
    im_end = 99999
    pkv = pkv_mod.PrefixKV(lib, ctypes.c_void_p(1), min_tokens=256, tokenizer={"<|im_end|>": im_end})

    # Shared ~2,300-token system+tools block ended by <|im_end|>
    sys_block = list(range(100, 2400)) + [im_end]  # 2,301 tokens
    conv1 = sys_block + list(range(5000, 5400))     # 2,701 tokens (user A)
    conv2 = sys_block + list(range(9000, 9300))     # 2,601 tokens (brand-new user B)

    r1 = _DummyReq(conv1, slot=0)
    assert pkv.admit(r1, []) == 0
    # Must plan BOTH system boundary (2240) AND own boundary (2688)
    sys_page = (len(sys_block) // 64) * 64
    own_page = ((len(conv1) - 1) // 64) * 64
    assert sys_page in r1.pkv_snaps
    assert own_page in r1.pkv_snaps

    # Simulate chunked prefill honoring clamp() + after_chunk()
    while r1.prefill_pos < len(r1.prompt_ids):
        take = pkv.clamp(r1, min(128, len(r1.prompt_ids) - r1.prefill_pos))
        r1.prefill_pos += take
        pkv.after_chunk(r1)

    # Brand-new conversation with different user message immediately restores sys_page (2,240 tok!)
    r2 = _DummyReq(conv2, slot=1)
    hit = pkv.admit(r2, [])
    assert hit == sys_page
    assert r2.prefill_pos == sys_page
    assert r2.pkv_cached_tokens == sys_page


def test_pkv_tail_boundary_guard_fixes_3971_token_miss() -> None:
    lib = _FakePkvLib(keyed=True)
    pkv = pkv_mod.PrefixKV(lib, ctypes.c_void_p(1), min_tokens=256)

    # 3,971 tokens -> 3971 % 64 == 3 (< 16 tail guard). Last 6 tokens are mutable turn suffix.
    base = list(range(10, 3975))
    turn1 = base[:3965] + [801, 802, 803, 804, 805, 806]  # len = 3,971
    turn2 = base[:3965] + [901, 902, 903, 904, 905, 906, 907, 908]  # diverges at 3965 (< 3968!)

    r1 = _DummyReq(turn1, slot=0)
    assert pkv.admit(r1, []) == 0
    assert 3968 in r1.pkv_snaps
    assert 3904 in r1.pkv_snaps  # own - 64 tail guard!

    while r1.prefill_pos < len(r1.prompt_ids):
        take = pkv.clamp(r1, min(128, len(r1.prompt_ids) - r1.prefill_pos))
        r1.prefill_pos += take
        pkv.after_chunk(r1)

    # Turn 2 cannot match 3968, so it restores 3904 instead of 0!
    r2 = _DummyReq(turn2, slot=0)
    hit = pkv.admit(r2, [])
    assert hit == 3904


def test_pkv_lora_keyed_isolation_and_reuse() -> None:
    lib = _FakePkvLib(keyed=True)
    pkv = pkv_mod.PrefixKV(lib, ctypes.c_void_p(1), min_tokens=256)

    lk_a = q4_srv._compute_lora_key({0: 1.0})
    lk_b = q4_srv._compute_lora_key({0: 0.5})
    assert lk_a != 0 and lk_b != 0 and lk_a != lk_b
    assert q4_srv._compute_lora_key({}) == 0

    ids = list(range(1, 520))
    r_lora = _DummyReq(ids, slot=0, lora_key=lk_a)
    assert pkv.admit(r_lora, []) == 0
    while r_lora.prefill_pos < len(r_lora.prompt_ids):
        take = pkv.clamp(r_lora, min(128, len(r_lora.prompt_ids) - r_lora.prefill_pos))
        r_lora.prefill_pos += take
        pkv.after_chunk(r_lora)

    # Same LoRA key gets full Prefix-KV hit!
    r_lora2 = _DummyReq(ids + [777, 888], slot=0, lora_key=lk_a)
    assert pkv.admit(r_lora2, []) == 512

    # Base model (lora_key=0) and different scale (lk_b) are strictly isolated (0 cross-contamination)
    assert pkv.admit(_DummyReq(ids + [777], slot=0, lora_key=0), []) == 0
    assert pkv.admit(_DummyReq(ids + [777], slot=0, lora_key=lk_b), []) == 0


def test_stream_filter_separates_thinking_and_hides_tool_markup() -> None:
    flt = q4_srv._Qwen4StreamFilter(in_think=True, parse_tools=True)
    raw = (
        "Let me check the calendar.</th"
        "ink>\n\n<tool_"
        'call>\n{"name": "list_events", "arguments": {"day": "2026-12-28"}}\n</tool_call>\n'
        "Checking now."
    )
    reasoning: list[str] = []
    content: list[str] = []
    # Stream 3 chars at a time to stress tag boundaries
    for i in range(0, len(raw), 3):
        for d in flt.feed(raw[i : i + 3]):
            if "reasoning_content" in d:
                reasoning.append(d["reasoning_content"])
            if "content" in d:
                content.append(d["content"])
    for d in flt.flush():
        if "reasoning_content" in d:
            reasoning.append(d["reasoning_content"])
        if "content" in d:
            content.append(d["content"])

    assert "".join(reasoning) == "Let me check the calendar."
    joined_content = "".join(content)
    assert "</think>" not in joined_content
    assert "<tool_call>" not in joined_content
    assert "list_events" not in joined_content
    assert joined_content == "Checking now."


def test_stream_filter_preserves_plain_less_than_sign() -> None:
    flt = q4_srv._Qwen4StreamFilter(in_think=False, parse_tools=True)
    out = []
    for ch in "2 < 3 and x <":
        out.extend(flt.feed(ch))
    out.extend(flt.flush())
    assert "".join(d.get("content", "") for d in out) == "2 < 3 and x <"


def test_rescue_tool_call_inside_think_and_unclosed_detection() -> None:
    assert q4_srv._has_unclosed_tool_call("thinking... <tool_call>\n{\"name\": \"save_note\"") is True
    assert q4_srv._has_unclosed_tool_call("thinking... <tool_call>{\"name\":\"a\"}</tool_call>") is False
    assert q4_srv._has_unclosed_tool_call("<function=add_todo><parameter=title>Milk</parameter>") is True
    assert q4_srv._has_unclosed_tool_call("<function=add_todo></function>") is False

    # Tool call emitted inside prompt-opened <think> before </think> is rescued cleanly
    raw = (
        'Need to save a note.\n'
        '<tool_call>\n{"name": "save_note", "arguments": {"text": "buy milk"}}\n</tool_call>\n'
        '</think>\n'
    )
    cleaned, reasoning, calls = q4_srv._extract_reasoning_and_tool_calls(raw, parse_tools=True)
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "save_note"
    assert json.loads(calls[0]["function"]["arguments"]) == {"text": "buy milk"}
    assert cleaned == ""
    assert "<tool_call>" not in reasoning
    assert "Need to save a note." in reasoning


def test_format_qwen4_messages_tool_choice() -> None:
    tools = [
        {"type": "function", "function": {"name": "a_tool", "parameters": {}}},
        {"type": "function", "function": {"name": "b_tool", "parameters": {}}},
    ]
    msgs = [{"role": "user", "content": "hi"}]

    p_none = q4_eng.format_qwen4_messages(msgs, tools=tools, tool_choice="none")
    assert "<tools>" not in p_none

    p_req = q4_eng.format_qwen4_messages(msgs, tools=tools, tool_choice="required")
    assert "MUST call at least one" in p_req
    assert "a_tool" in p_req and "b_tool" in p_req

    p_named = q4_eng.format_qwen4_messages(
        msgs, tools=tools, tool_choice={"type": "function", "function": {"name": "b_tool"}}
    )
    assert "MUST call the `b_tool` function" in p_named
    assert "b_tool" in p_named and "a_tool" not in p_named


def test_sample_from_logits_respects_penalties_top_k_min_p_and_seed() -> None:
    buf = (ctypes.c_float * q4_srv._VOCAB)()
    for i in range(q4_srv._VOCAB):
        buf[i] = -100.0
    buf[10] = 5.0
    buf[20] = 4.5
    buf[30] = 1.0

    # Presence penalty pushes token 10 below token 20 even at temp=0
    tok = q4_srv._sample_from_logits(
        buf, 0, greedy_id=10, temperature=0.0, top_p=1.0,
        presence_penalty=2.0, recent_ids=[10],
    )
    assert tok == 20

    # top_k=1 forces argmax token 10 even with high temperature
    tok_k1 = q4_srv._sample_from_logits(
        buf, 0, greedy_id=10, temperature=1.0, top_p=1.0, top_k=1, rng=random.Random(42),
    )
    assert tok_k1 == 10

    # min_p=0.9 cuts off token 30 (exp(1-5)=0.018) and token 20 (exp(-0.5)=0.606)
    tok_mp = q4_srv._sample_from_logits(
        buf, 0, greedy_id=10, temperature=1.0, top_p=1.0, min_p=0.9, rng=random.Random(7),
    )
    assert tok_mp == 10

    # Deterministic seed yields identical sequence
    t1 = q4_srv._sample_from_logits(buf, 0, greedy_id=10, temperature=1.0, top_p=1.0, rng=random.Random(1234))
    t2 = q4_srv._sample_from_logits(buf, 0, greedy_id=10, temperature=1.0, top_p=1.0, rng=random.Random(1234))
    assert t1 == t2


def test_single_slot_memory_budget_halves_vram_for_14b_32k() -> None:
    # AitherCore 14B Q4/PTQ2: ~9.1 GB weights, 40 attn layers, 8 kv heads, head_dim 128 -> 160 KiB/tok FP16 KV
    # At 32,768 ctx: 1 slot = 5.0 GiB KV; 2 slots = 10.0 GiB KV. On 16 GB GPU (~15.5 GiB free), 1 slot fits 32K!
    meta = {
        "n_layer": 40,
        "n_attn": 40,
        "n_rec": 0,
        "n_head_kv": 8,
        "head_dim": 128,
        "n_ctx_train": 32768,
        "model_bytes": int(9.1 * (1024**3)),
    }
    b1 = az_srv.resolve_bonsai_ctx_and_arena(
        "fake.gguf",
        ctx_spec="auto",
        kv_quant="fp16",
        slots=1,
        cuda_lib_path="fake.so",
        free_vram_override=int(15.6 * (1024**3)),
        meta_override=meta,
    )
    assert b1["alloc_slots"] == 1
    assert b1["ctx"] == 32768

    # Multi-slot still reserves +1 dummy padding slot for B>1 CUDA graph buckets
    b2 = az_srv.resolve_bonsai_ctx_and_arena(
        "fake.gguf",
        ctx_spec="auto",
        kv_quant="fp16",
        slots=2,
        cuda_lib_path="fake.so",
        free_vram_override=int(15.6 * (1024**3)),
        meta_override=meta,
    )
    assert b2["alloc_slots"] == 3


def test_pure_attention_slot_prefix_reuse_vs_deltanet_strict() -> None:
    sys_prefix = list(range(1, 2301))
    turn1_eval = sys_prefix + [3001, 3002, 3003, 4001, 4002]  # prompt + generated tokens

    # 1. Pure attention (AitherCore 14B, n_rec == 0):
    # (a) Identical repeated prompt reuses len(prompt) - 1
    same_prompt = sys_prefix + [3001, 3002, 3003]
    assert az_srv.compute_slot_prefix_reuse(same_prompt, turn1_eval, is_pure_attn=True) == len(same_prompt) - 1
    # (b) Brand-new conversation sharing system+tools prompt reuses entire 2,300-token prefix!
    new_conv = sys_prefix + [9001, 9002]
    assert az_srv.compute_slot_prefix_reuse(new_conv, turn1_eval, is_pure_attn=True) == 2300
    # (c) Tool-result follow-up where turn1 ended with stripped suffix reuses up to divergence
    tool_followup = sys_prefix + [3001, 3002, 3003, 4001, 5555, 5556]
    assert az_srv.compute_slot_prefix_reuse(tool_followup, turn1_eval, is_pure_attn=True) == 2304

    # 2. Hybrid DeltaNet (n_rec > 0): strict extension ONLY
    assert az_srv.compute_slot_prefix_reuse(same_prompt, turn1_eval, is_pure_attn=False) == 0
    assert az_srv.compute_slot_prefix_reuse(new_conv, turn1_eval, is_pure_attn=False) == 0
    strict_ext = turn1_eval + [6001, 6002]
    assert az_srv.compute_slot_prefix_reuse(strict_ext, turn1_eval, is_pure_attn=False) == len(turn1_eval)


def test_api_key_auth_enforced_when_configured() -> None:
    class _MiniEngine:
        gguf_path = "fake.gguf"
        kv_quant_str = "fp16"
        max_ctx = 4096
        n_slots = 1
        lora_supported = False
        logprobs_supported = False
        mmproj_ready = False
        gpu_bytes = 0
        exp_type = 0
        gpu_exp_layers = 0
        kv_bytes_per_page = 1320 * 1024
        graph_captured = False
        meta: dict[str, Any] = {}
        _ple_buf = b""

        def kv_stats(self) -> tuple[int, int]:
            return (0, 64)

        def list_lora_adapters(self) -> list[Any]:
            return []

    class _MiniSched:
        engine = _MiniEngine()
        model_id = "test-model"
        extra_aliases: list[str] = []
        started_at = time.time()
        last_single_tps = 0.0
        last_batch_tps = 0.0
        last_batch_size = 0
        requests_served = 0
        api_key = "secret-test-key"
        _pkv = type("_P", (), {"engine_stats": lambda self: {}, "_has_keyed_lookup": True, "_has_keyed_insert": True})()

        def slots_snapshot(self) -> list[Any]:
            return []

        def scheduler_status(self) -> dict[str, Any]:
            return {}

    srv = q4_srv.ThreadingHTTPServer(("127.0.0.1", 0), q4_srv._make_handler(_MiniSched()))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # /health stays open for readiness probes
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("GET", "/health")
        assert c.getresponse().status == 200
        c.close()

        # /v1/models without key -> 401
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("GET", "/v1/models")
        assert c.getresponse().status == 401
        c.close()

        # /v1/models with wrong key -> 401
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("GET", "/v1/models", headers={"Authorization": "Bearer wrong"})
        assert c.getresponse().status == 401
        c.close()

        # /v1/models with valid key -> 200
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("GET", "/v1/models", headers={"Authorization": "Bearer secret-test-key"})
        assert c.getresponse().status == 200
        c.close()

        # /props reports keyed_per_lora when keyed PKV is available
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("GET", "/props", headers={"Authorization": "Bearer secret-test-key"})
        r = c.getresponse()
        assert r.status == 200
        assert json.loads(r.read().decode())["prefix_kv_cache"] == "keyed_per_lora"
        c.close()
    finally:
        srv.shutdown()
        srv.server_close()
