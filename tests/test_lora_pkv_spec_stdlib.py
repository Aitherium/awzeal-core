"""Regression tests for the 4 audited LoRA / Prefix-KV / Spec / stdlib fixes:

  1. Prefix-KV LoRA hash parity: Python `_compute_lora_key` uses the exact 64-bit
     splitmix64 `pkv_mix` algorithm from `src/cuda/awzeal_prefix_kv.cuh` so
     `q4_pkv_restore()` preserves LoRA scales (`preserve_lora=1`).
  2. Speculative decoding LoRA guard: `SpecScheduler._spec_try_step()` skips
     speculative verification whenever active `lora_scales` (or `lora_key`) is set
     until `src/cuda/awzeal_spec.cuh` wires Attn+SSM `q4_lora_apply_hook()`.
  3. `X-Awzeal-Lora-Ids` HTTP request header parsing (comma-separated IDs and
     `id=scale` syntax) + clean merge with JSON body `lora_ids` / `lora_scales` /
     `lora` with explicit JSON body precedence.
  4. Pure-stdlib F16 / F32 / BF16 GGUF LoRA decode & write fallback in
     `awzeal_lora_gguf.py` when `numpy` is unavailable (embedded `-E -s` Windows
     Python bundles).
"""
from __future__ import annotations

import ctypes
import http.client
import importlib
import json
import math
import queue
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import awzeal_prefix_kv as pkv_mod  # noqa: E402
import awzeal_qwen4_v2_serve as q4_srv  # noqa: E402
import awzeal_qwen4_v2_spec_serve as q4_spec  # noqa: E402


# ============================================================================
# Bug 1: Prefix-KV splitmix64 `pkv_mix` LoRA hash parity
# ============================================================================

# Ground-truth vectors compiled directly from `pkv_mix` + `pkv_compute_slot_lora_key`
# in `src/cuda/awzeal_prefix_kv.cuh` (verified with g++).
_C_PKV_LORA_VECTORS: List[tuple[Optional[Dict[int, float]], int]] = [
    (None, 0),
    ({}, 0),
    ({0: 0.0}, 0),
    ({0: 1e-9}, 0),
    ({0: 1e-6}, 0),
    # 0.00005f in IEEE-754 float32 is 0.00004999999873689376 -> * 10000 = 0.499999987 -> llround = 0
    ({0: 0.00005}, 0),
    ({0: 1.0}, 0x9A13046A777407FE),
    ({0: 0.5}, 0x656DEC63A88E5003),
    ({0: -0.75}, 0x76BC3453F22F131D),
    ({0: 1.0, 2: 0.25}, 0xBD545A4A419D3B01),
    ({2: 0.25, 0: 1.0}, 0xBD545A4A419D3B01),  # order-independent
    ({3: 0.3333, 7: 1.25}, 0x1573CFF791739527),
]


def test_pkv_mix_matches_cuh_constants_and_vectors() -> None:
    cuh = (REPO_ROOT / "src" / "cuda" / "awzeal_prefix_kv.cuh").read_text(encoding="utf-8")
    assert "0x9E3779B97F4A7C15ull" in cuh
    assert "0xBF58476D1CE4E5B9ull" in cuh
    assert "0x94D049BB133111EBull" in cuh
    assert "0xcbf29ce484222325ull" in cuh

    assert q4_srv._pkv_mix(0, 0) == 0x58B38626CD777BB0
    assert q4_srv._pkv_mix(0xCBF29CE484222325, 10000) == 0x9A13046A777407FE

    for scales, expected in _C_PKV_LORA_VECTORS:
        got = q4_srv._compute_lora_key(scales)
        assert got == expected, f"scales={scales!r}: got 0x{got:016x}, expected 0x{expected:016x}"


def test_pkv_lora_key_matches_compiled_c_implementation() -> None:
    gpp = shutil.which("g++")
    if not gpp:
        pytest.skip("g++ not available on host")

    # Compile a tiny C++ harness replicating `pkv_mix` and `pkv_compute_slot_lora_key`
    # verbatim from src/cuda/awzeal_prefix_kv.cuh and cross-check every case.
    cases: List[Dict[int, float]] = [
        {},
        {0: 1.0},
        {0: 0.5},
        {0: -0.75},
        {0: 0.0001},
        {0: 0.00005},
        {0: 0.00015},
        {1: 0.1234, 4: 0.9876, 15: -1.5},
        {31: 2.5, 0: 0.25},
        {5: 0.0, 6: 0.75},
    ]
    c_lines = [
        "#include <cmath>",
        "#include <cstdint>",
        "#include <cstdio>",
        "static inline uint64_t pkv_mix(uint64_t h, uint64_t v) {",
        "    h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);",
        "    h ^= h >> 31; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 27; h *= 0x94D049BB133111EBull; h ^= h >> 33;",
        "    return h;",
        "}",
        "static uint64_t c_key(const float scales[32]) {",
        "    uint64_t h = 0xcbf29ce484222325ull;",
        "    int any = 0;",
        "    for (int a = 0; a < 32; a++) {",
        "        float s = scales[a];",
        "        if (fabsf(s) <= 1e-8f) continue;",
        "        int64_t q = (int64_t)llround((double)s * 10000.0);",
        "        if (q == 0) continue;",
        "        any = 1;",
        "        h = pkv_mix(h, ((uint64_t)(uint32_t)a << 32) | (uint64_t)(uint32_t)(int32_t)q);",
        "    }",
        "    if (!any) return 0ull;",
        "    return (h == 0ull) ? 1ull : h;",
        "}",
        "int main() {",
    ]
    for idx, sc_map in enumerate(cases):
        c_lines.append(f"    {{ float s{idx}[32] = {{0}};")
        for aid, val in sc_map.items():
            c_lines.append(f"      s{idx}[{aid}] = {val!r}f;")
        c_lines.append(f'      printf("%llu\\n", (unsigned long long)c_key(s{idx})); }}')
    c_lines.append("    return 0;\n}")

    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "check_pkv_key.cpp"
        exe = Path(td) / "check_pkv_key"
        src.write_text("\n".join(c_lines), encoding="utf-8")
        subprocess.run([gpp, "-O2", str(src), "-o", str(exe)], check=True)
        out = subprocess.check_output([str(exe)], text=True).strip().splitlines()

    assert len(out) == len(cases)
    for sc_map, c_val_str in zip(cases, out):
        assert q4_srv._compute_lora_key(sc_map) == int(c_val_str)


def test_pkv_restore_preserves_lora_scales_on_prefix_hit() -> None:
    """End-to-end simulation of `q4_pkv_restore()` checking `pkv_compute_slot_lora_key(e, dst_slot) == en->lora_key`."""

    class _Fn:
        def __init__(self, fn: Any) -> None:
            self._fn = fn
            self.argtypes: Any = None
            self.restype: Any = None

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self._fn(*args, **kwargs)

    class _PreserveAwarePkvLib:
        def __init__(self) -> None:
            self.slot_scales: Dict[int, Dict[int, float]] = {0: {}, 1: {}}
            self.entries: Dict[int, tuple[List[int], int]] = {}
            self.next_ent = 0
            self.preserve_hits = 0
            self.preserve_misses = 0
            self.q4_pkv_enabled = _Fn(lambda _h: 1)
            self.q4_pkv_lookup = _Fn(lambda _h, arr, n, max_p, ep: self._lookup(arr, n, max_p, 0, ep))
            self.q4_pkv_lookup_keyed = _Fn(
                lambda _h, arr, n, max_p, lk, ep: self._lookup(arr, n, max_p, int(getattr(lk, "value", lk)), ep)
            )
            self.q4_pkv_insert = _Fn(lambda _h, slot, arr, p: self._insert(slot, arr, p, 0))
            self.q4_pkv_insert_keyed = _Fn(
                lambda _h, slot, arr, p, lk: self._insert(slot, arr, p, int(getattr(lk, "value", lk)))
            )
            self.q4_pkv_restore = _Fn(self._restore)
            self.q4_pkv_fork = _Fn(lambda _h, _s, _d, _p: 0)
            self.q4_pkv_stats = _Fn(lambda _h, buf: None)

        def _c_slot_lora_key(self, slot: int) -> int:
            # Mirrors `pkv_compute_slot_lora_key` in src/cuda/awzeal_prefix_kv.cuh
            return q4_srv._compute_lora_key(self.slot_scales.get(slot, {}))

        def _lookup(self, arr: Any, n: int, max_p: int, lora_key: int, ent_ptr: Any) -> int:
            ids = [int(arr[i]) for i in range(n)]
            best_p, best_e = 0, -1
            for eid, (toks, lk) in self.entries.items():
                p = len(toks)
                if lk == lora_key and p <= max_p and p <= n and p > best_p and ids[:p] == toks:
                    best_p, best_e = p, eid
            if best_p > 0:
                ent_ptr._obj.value = best_e
                return best_p
            return 0

        def _insert(self, slot: int, arr: Any, p: int, lora_key: int) -> int:
            eid = self.next_ent
            self.next_ent += 1
            self.entries[eid] = ([int(arr[i]) for i in range(p)], lora_key)
            return eid

        def _restore(self, _h: Any, ent: int, dst_slot: int) -> int:
            toks, en_lora_key = self.entries[ent]
            saved = dict(self.slot_scales.get(dst_slot, {}))
            preserve = en_lora_key != 0 and self._c_slot_lora_key(dst_slot) == en_lora_key
            # q4_slot_reset always clears slot scales
            self.slot_scales[dst_slot] = {}
            if preserve:
                self.slot_scales[dst_slot] = saved
                self.preserve_hits += 1
            else:
                self.preserve_misses += 1
            return len(toks)

    lib = _PreserveAwarePkvLib()
    pkv = pkv_mod.PrefixKV(lib, ctypes.c_void_p(1), min_tokens=256)
    scales = {0: 0.75, 2: 0.5}
    lk = q4_srv._compute_lora_key(scales)
    assert lk != 0

    class _Req:
        def __init__(self, prompt_ids: List[int], slot: int, lora_key: int) -> None:
            self.prompt_ids = prompt_ids
            self.slot = slot
            self.prefill_pos = 0
            self.hist: List[int] = []
            self.priority = 0
            self.has_vision = False
            self.lora_key = lora_key
            self.pkv_system_end = 0
            self.pkv_cached_tokens = 0

    ids = list(range(10, 530))
    r1 = _Req(ids, slot=0, lora_key=lk)
    lib.slot_scales[0] = dict(scales)
    assert pkv.admit(r1, []) == 0
    while r1.prefill_pos < len(r1.prompt_ids):
        take = pkv.clamp(r1, min(128, len(r1.prompt_ids) - r1.prefill_pos))
        r1.prefill_pos += take
        pkv.after_chunk(r1)

    # Request 2 with same LoRA scales hits Prefix-KV and MUST preserve slot scales!
    r2 = _Req(ids + [999], slot=1, lora_key=lk)
    lib.slot_scales[1] = dict(scales)
    assert pkv.admit(r2, []) == 512
    assert lib.preserve_hits == 1
    assert lib.preserve_misses == 0
    assert lib.slot_scales[1] == scales


# ============================================================================
# Bug 2: Speculative decoding LoRA guard in awzeal_qwen4_v2_spec_serve.py
# ============================================================================

def test_spec_try_step_skips_when_lora_is_active() -> None:
    spec_calls: List[int] = []

    class _FakeLib:
        def q4_spec_step(self, _h, slot, c_toks, pos, kw, _ple_ptr, _c_ple, _temp, _top_p, _rng, out_emit) -> int:
            spec_calls.append(kw)
            out_emit[0] = 42
            out_emit[1] = 43
            return 2

    class _FakeEngine:
        lib = _FakeLib()
        handle = ctypes.c_void_p(1)
        ple_n_heads = 2
        ple_ngram = 4
        ple_ptr = ctypes.c_void_p(0)

        def ple_rows_for_slice(self, _hist: List[int], toks: List[int]) -> List[int]:
            return [0] * (len(toks) * self.ple_n_heads)

        def prepare_ple_carray(self, _arr: Any, _n: int) -> None:
            return None

    class _FakeDrafter:
        n_seen = 0
        last_source = 1

        def __init__(self) -> None:
            self.propose_calls = 0

        def reset(self, hist: List[int]) -> None:
            self.n_seen = len(hist)

        def append(self, toks: List[int]) -> None:
            self.n_seen += len(toks)

        def propose(self, k: int) -> List[int]:
            self.propose_calls += 1
            return [101, 102][:k]

    class _FakeReq:
        def __init__(self, lora_scales: Dict[int, float], lora_key: int = 0) -> None:
            self.slot = 0
            self.hist = [1, 2, 3, 4, 5]
            self.gen_ids: List[int] = []
            self.max_new_tokens = 16
            self.next_tok = 5
            self.temperature = 0.0
            self.top_p = 1.0
            self.decode_steps = 0
            self.in_think = False
            self.think_tokens = 0
            self.reasoning_budget = 0
            self.emitted = ""
            self.lora_scales = lora_scales
            self.lora_key = lora_key
            self._spec_ng: Any = None

    sched = q4_spec.SpecScheduler.__new__(q4_spec.SpecScheduler)
    sched.engine = _FakeEngine()
    sched.spec_enabled = True
    sched.spec_k = 4
    sched.use_depth_controller = False
    sched._depth_stats = None
    sched._spec_ready = True
    sched.spec_stats = {
        "spec_steps": 0, "drafted": 0, "accepted": 0, "emitted": 0, "plain_steps": 0,
        "lora_skipped": 0, "idiom_steps": 0, "mtp_steps": 0, "dflash2_steps": 0,
        "copy_steps": 0, "free_k1_labels": 0, "free_k1_hits": 0,
        "draft_gpu_s": 0.0, "spec_gpu_s": 0.0,
    }
    sched.stats = {"decode_steps": 0, "decode_gpu_s": 0.0}
    sched._slot_info = {0: {"pos": 4}}
    sched._think_end_id = None
    sched._spec_emit = (ctypes.c_int32 * 16)()
    sched._c_spec_toks = (ctypes.c_int32 * 16)()
    sched._c_spec_ple = (ctypes.c_int32 * (16 * 2))()
    drafter = _FakeDrafter()
    sched._make_req_drafter = lambda _hint, slot=0: drafter  # type: ignore[assignment]
    sched._emit_token = lambda _r, _tok: False  # type: ignore[assignment]

    # 1. Active LoRA scale -> MUST skip without drafting or calling q4_spec_step
    r_lora = _FakeReq(lora_scales={0: 1.0}, lora_key=q4_srv._compute_lora_key({0: 1.0}))
    handled, dt, rc_out, finished = sched._spec_try_step(r_lora, 12345)
    assert (handled, dt, rc_out, finished) == (False, 0.0, 12345, False)
    assert spec_calls == []
    assert drafter.propose_calls == 0
    assert sched.spec_stats["lora_skipped"] == 1

    # 2. Non-zero lora_key even if lora_scales dict was cleared -> MUST skip
    r_key_only = _FakeReq(lora_scales={}, lora_key=0x9A13046A777407FE)
    handled2, _, _, _ = sched._spec_try_step(r_key_only, 12345)
    assert handled2 is False
    assert spec_calls == []
    assert sched.spec_stats["lora_skipped"] == 2

    # 3. Bare uninitialized SpecScheduler instance with active LoRA -> safe False, no AttributeError
    bare = q4_spec.SpecScheduler.__new__(q4_spec.SpecScheduler)
    assert bare._spec_try_step(r_lora, 99) == (False, 0.0, 99, False)

    # 4. Zero-only scale (inactive) / base request -> allowed to speculate normally
    r_zero = _FakeReq(lora_scales={0: 0.0}, lora_key=0)
    handled3, _, _, finished3 = sched._spec_try_step(r_zero, 12345)
    assert handled3 is True
    assert finished3 is False
    assert len(spec_calls) == 1
    assert drafter.propose_calls == 1
    assert sched.spec_stats["spec_steps"] == 1

    # 5. Confirm TODO documents exact awzeal_spec.cuh sites
    spec_src = (REPO_ROOT / "python" / "awzeal_qwen4_v2_spec_serve.py").read_text(encoding="utf-8")
    for marker in (
        "awzeal_spec.cuh",
        "Q4_LORA_SSM_QKV_GATE",
        "Q4_LORA_SSM_OUT",
        "Q4_LORA_ATTN_Q",
        "Q4_LORA_ATTN_K",
        "Q4_LORA_ATTN_V",
        "Q4_LORA_ATTN_OUTPUT",
    ):
        assert marker in spec_src


# ============================================================================
# Bug 3: X-Awzeal-Lora-Ids HTTP header + JSON body merge/precedence
# ============================================================================

def _make_lora_resolver_engine() -> Any:
    eng = q4_srv.AwzealQwen4V2Engine.__new__(q4_srv.AwzealQwen4V2Engine)
    eng._lora_adapters = [
        {"id": 0, "path": "/models/metaskills.adapter.gguf", "architecture": "qwen4exp", "alpha": 16.0, "rank": 8, "n_tensors": 9, "scale": 0.0},
        {"id": 1, "path": "/models/ignis.gguf", "architecture": "qwen4exp", "alpha": 16.0, "rank": 8, "n_tensors": 9, "scale": 0.0},
        {"id": 2, "path": "/models/voice.adapter.gguf", "architecture": "qwen4exp", "alpha": 16.0, "rank": 8, "n_tensors": 9, "scale": 0.0},
    ]
    eng._lora_default_scales = {0: 0.0, 1: 0.0, 2: 0.0}
    return eng


def test_parse_lora_ids_header_syntax_and_errors() -> None:
    assert q4_srv.parse_lora_ids_header(None) == []
    assert q4_srv.parse_lora_ids_header("") == []
    assert q4_srv.parse_lora_ids_header("   ,  , ") == []
    assert q4_srv.parse_lora_ids_header("0") == [("0", 1.0)]
    assert q4_srv.parse_lora_ids_header("0, 2") == [("0", 1.0), ("2", 1.0)]
    assert q4_srv.parse_lora_ids_header("0=0.75, 1=0.5") == [("0", 0.75), ("1", 0.5)]
    assert q4_srv.parse_lora_ids_header("0 = 0.75 , 2 , metaskills = -0.25 ") == [
        ("0", 0.75),
        ("2", 1.0),
        ("metaskills", -0.25),
    ]
    for bad in ("0=abc", "0=nan", "0=inf", "=0.5", "0=0.5=1.0"):
        with pytest.raises(ValueError):
            q4_srv.parse_lora_ids_header(bad)


def test_resolve_request_lora_header_and_body_merge_precedence() -> None:
    eng = _make_lora_resolver_engine()

    # Default (no header, no body)
    assert eng.resolve_request_lora(None) == {}
    eng._lora_default_scales[0] = 0.4
    assert eng.resolve_request_lora(None) == {0: 0.4}

    # Header overrides defaults
    assert eng.resolve_request_lora(None, lora_header="1") == {1: 1.0}
    assert eng.resolve_request_lora(None, lora_header="0=0.75, 2") == {0: 0.75, 2: 1.0}
    assert eng.resolve_request_lora(None, lora_header="metaskills=0.6, ignis") == {0: 0.6, 1: 1.0}

    # JSON body `lora_ids` / `lora_scales` standalone
    assert eng.resolve_request_lora(None, lora_ids=[0, 2]) == {0: 1.0, 2: 1.0}
    assert eng.resolve_request_lora(None, lora_ids="0=0.5, 1") == {0: 0.5, 1: 1.0}
    assert eng.resolve_request_lora(None, lora_ids=[0, 1], lora_scales=[0.4, 0.9]) == {0: 0.4, 1: 0.9}
    assert eng.resolve_request_lora(None, lora_ids=[0, 1], lora_scales={"0": 0.4}) == {0: 0.4, 1: 1.0}
    assert eng.resolve_request_lora(None, lora_scales={"1": 0.7, "voice": 0.3}) == {1: 0.7, 2: 0.3}

    # Merge header + JSON body with JSON body taking explicit precedence
    assert eng.resolve_request_lora(
        None, lora_header="0=0.5, 1=0.8", lora_scales={"0": 0.9}
    ) == {0: 0.9, 1: 0.8}
    assert eng.resolve_request_lora(
        None, lora_header="0=0.5, 1=0.8", lora_scales={"0": 0.0}
    ) == {1: 0.8}
    assert eng.resolve_request_lora(
        None, lora_header="0=0.5", lora_ids=[1]
    ) == {0: 0.5, 1: 1.0}
    assert eng.resolve_request_lora(
        None, lora_header="0=0.5, 1=0.8", lora_ids=[0], lora_scales=[0.25]
    ) == {0: 0.25, 1: 0.8}
    assert eng.resolve_request_lora(
        [{"id": 0, "scale": 0.9}, {"id": 2, "scale": 0.3}], lora_header="0=0.5, 1=0.8"
    ) == {0: 0.9, 1: 0.8, 2: 0.3}

    # Explicit empty JSON body clears header & defaults
    assert eng.resolve_request_lora([], lora_header="0=0.5") == {}
    assert eng.resolve_request_lora(None, lora_header="0=0.5", lora_ids=[]) == {}

    # Validation errors
    with pytest.raises(ValueError, match="Unknown LoRA adapter id"):
        eng.resolve_request_lora(None, lora_header="99=1.0")
    with pytest.raises(ValueError, match="Unknown LoRA adapter id"):
        eng.resolve_request_lora(None, lora_header="missing_adapter")
    with pytest.raises(ValueError, match="length"):
        eng.resolve_request_lora(None, lora_ids=[0, 1], lora_scales=[0.5])
    with pytest.raises(ValueError, match="requires lora_ids"):
        eng.resolve_request_lora(None, lora_scales=[0.5])


def test_http_handler_parses_x_awzeal_lora_ids_header_and_body_precedence() -> None:
    captured_scales: List[Dict[int, float]] = []

    class _FakeTok:
        def encode(self, _text: str) -> List[int]:
            return [1, 2, 3, 4]

    class _MiniEngine:
        gguf_path = "fake.gguf"
        kv_quant_str = "fp16"
        max_ctx = 4096
        n_slots = 1
        lora_supported = True
        logprobs_supported = False
        mmproj_ready = False
        gpu_bytes = 0
        exp_type = 0
        gpu_exp_layers = 0
        kv_bytes_per_page = 1320 * 1024
        graph_captured = False
        meta: dict[str, Any] = {}
        _ple_buf = b""
        tok = _FakeTok()

        def __init__(self) -> None:
            self._resolver = _make_lora_resolver_engine()

        def kv_stats(self) -> tuple[int, int]:
            return (0, 64)

        def list_lora_adapters(self) -> list[Any]:
            return self._resolver.list_lora_adapters()

        def resolve_request_lora(self, *args: Any, **kwargs: Any) -> dict[int, float]:
            return self._resolver.resolve_request_lora(*args, **kwargs)

    class _MiniSched:
        engine = _MiniEngine()
        model_id = "test-model"
        extra_aliases: list[str] = []
        started_at = time.time()
        last_single_tps = 0.0
        last_batch_tps = 0.0
        last_batch_size = 0
        requests_served = 0
        api_key = ""
        _pkv = type("_P", (), {"engine_stats": lambda self: {}, "_has_keyed_lookup": True, "_has_keyed_insert": True})()

        def slots_snapshot(self) -> list[Any]:
            return []

        def scheduler_status(self) -> dict[str, Any]:
            return {}

        def submit(self, *args: Any, lora_scales: Optional[dict[int, float]] = None, **kwargs: Any) -> Any:
            sc = dict(lora_scales or {})
            captured_scales.append(sc)
            q: queue.Queue[Any] = queue.Queue()
            q.put(
                (
                    "done",
                    {
                        "prompt_tokens": 4,
                        "completion_tokens": 1,
                        "finish_reason": "stop",
                        "text": "ok",
                        "lora_applied": [{"id": k, "scale": v} for k, v in sorted(sc.items())],
                    },
                )
            )
            return type("_SubReq", (), {"out_q": q, "cancelled": threading.Event()})()

    srv = q4_srv.ThreadingHTTPServer(("127.0.0.1", 0), q4_srv._make_handler(_MiniSched()))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        def _post(path: str, payload: dict[str, Any], extra_headers: Optional[dict[str, str]] = None) -> tuple[int, dict[str, Any]]:
            body = json.dumps(payload).encode("utf-8")
            hdrs = {"Content-Type": "application/json", **(extra_headers or {})}
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            c.request("POST", path, body=body, headers=hdrs)
            resp = c.getresponse()
            data = json.loads(resp.read().decode("utf-8"))
            c.close()
            return resp.status, data

        # 1. Header-only (mixed case header name + id=scale + bare id)
        code, data = _post(
            "/v1/chat/completions",
            {"model": "test-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4},
            extra_headers={"x-awzeal-lora-ids": "0=0.75, 2"},
        )
        assert code == 200
        assert captured_scales[-1] == {0: 0.75, 2: 1.0}
        assert data["lora_applied"] == [{"id": 0, "scale": 0.75}, {"id": 2, "scale": 1.0}]

        # 2. Header + JSON body `lora_scales` merge with JSON precedence
        code, data = _post(
            "/v1/chat/completions",
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4,
                "lora_scales": {"0": 0.25},
            },
            extra_headers={"X-Awzeal-Lora-Ids": "0=0.75, 1=0.5"},
        )
        assert code == 200
        assert captured_scales[-1] == {0: 0.25, 1: 0.5}

        # 3. /v1/completions also honors X-Awzeal-Lora-Ids
        code, _ = _post(
            "/v1/completions",
            {"model": "test-model", "prompt": "hello", "max_tokens": 4},
            extra_headers={"X-Awzeal-Lora-Ids": "ignis=0.6"},
        )
        assert code == 200
        assert captured_scales[-1] == {1: 0.6}

        # 4. Malformed header returns HTTP 400
        code, err = _post(
            "/v1/chat/completions",
            {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]},
            extra_headers={"X-Awzeal-Lora-Ids": "0=notanumber"},
        )
        assert code == 400
        assert "Invalid LoRA scale" in err["error"]

        # 5. Unknown adapter ID returns HTTP 400
        code, err = _post(
            "/v1/chat/completions",
            {"model": "test-model", "messages": [{"role": "user", "content": "hi"}]},
            extra_headers={"X-Awzeal-Lora-Ids": "99=1.0"},
        )
        assert code == 400
        assert "Unknown LoRA adapter id" in err["error"]
    finally:
        srv.shutdown()
        srv.server_close()


# ============================================================================
# Bug 4: Pure-stdlib GGUF LoRA loader fallback without numpy (`-E -s` Windows)
# ============================================================================

def _write_raw_gguf_adapter(
    path: Path,
    *,
    ggml_type: int,
    a_rows: int,
    a_cols: int,
    a_raw: bytes,
    b_rows: int,
    b_cols: int,
    b_raw: bytes,
    alpha: float = 16.0,
    target: str = "attn_q",
    layer: int = 3,
) -> Path:
    def _align(off: int) -> int:
        rem = off % 32
        return off if rem == 0 else off + (32 - rem)

    def _pstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        ("general.type", 8, _pstr("adapter")),
        ("general.architecture", 8, _pstr("qwen4exp")),
        ("adapter.type", 8, _pstr("lora")),
        ("adapter.lora.alpha", 6, struct.pack("<f", alpha)),
        ("general.alignment", 4, struct.pack("<I", 32)),
    ]
    tensors = [
        (f"blk.{layer}.{target}.weight.lora_a", (a_cols, a_rows), a_raw),
        (f"blk.{layer}.{target}.weight.lora_b", (b_cols, b_rows), b_raw),
    ]
    hdr = bytearray(b"GGUF")
    hdr += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, vt, val_b in kvs:
        hdr += _pstr(k) + struct.pack("<I", vt) + val_b
    rel_off = 0
    for name, (ne0, ne1), raw in tensors:
        hdr += _pstr(name) + struct.pack("<IQQIQ", 2, ne0, ne1, ggml_type, rel_off)
        rel_off = _align(rel_off + len(raw))
    hdr += b"\x00" * (_align(len(hdr)) - len(hdr))
    with path.open("wb") as f:
        f.write(hdr)
        for _n, _d, raw in tensors:
            f.write(raw)
            pad = _align(len(raw)) - len(raw)
            if pad:
                f.write(b"\x00" * pad)
    return path


def test_lora_gguf_pure_stdlib_f32_f16_bf16_without_numpy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Block `numpy` via `sys.modules['numpy'] = None` and verify F32, F16, BF16 load + ctypes handoff + writer."""
    # Sample 2x4 (lora_a) and 3x2 (lora_b) float matrices covering negatives, zero, fractions, subnormals
    a_vals = [
        [1.5, -2.25, 0.0, 0.125],
        [-0.5, 3.75, 0.000244140625, -1.0],
    ]
    b_vals = [
        [0.5, -0.25],
        [2.0, 1.25],
        [-3.5, 0.0625],
    ]
    a_flat = [x for row in a_vals for x in row]
    b_flat = [x for row in b_vals for x in row]

    # Build F32, F16, BF16 GGUF files using pure stdlib struct
    p_f32 = _write_raw_gguf_adapter(
        tmp_path / "lora_f32.gguf",
        ggml_type=0,
        a_rows=2, a_cols=4, a_raw=struct.pack(f"<{len(a_flat)}f", *a_flat),
        b_rows=3, b_cols=2, b_raw=struct.pack(f"<{len(b_flat)}f", *b_flat),
        alpha=8.0,
    )
    p_f16 = _write_raw_gguf_adapter(
        tmp_path / "lora_f16.gguf",
        ggml_type=1,
        a_rows=2, a_cols=4, a_raw=struct.pack(f"<{len(a_flat)}e", *a_flat),
        b_rows=3, b_cols=2, b_raw=struct.pack(f"<{len(b_flat)}e", *b_flat),
        alpha=8.0,
    )
    # BF16: upper 16 bits of each little-endian IEEE-754 float32
    def _to_bf16(vals: List[float]) -> bytes:
        raw32 = struct.pack(f"<{len(vals)}f", *vals)
        return b"".join(raw32[i + 2 : i + 4] for i in range(0, len(raw32), 4))

    p_bf16 = _write_raw_gguf_adapter(
        tmp_path / "lora_bf16.gguf",
        ggml_type=30,
        a_rows=2, a_cols=4, a_raw=_to_bf16(a_flat),
        b_rows=3, b_cols=2, b_raw=_to_bf16(b_flat),
        alpha=8.0,
    )

    # Block numpy completely and freshly import awzeal_lora_gguf (preserving module cache on exit)
    prev_mod = sys.modules.get("awzeal_lora_gguf")
    monkeypatch.setitem(sys.modules, "numpy", None)
    sys.modules.pop("awzeal_lora_gguf", None)
    try:
        mod = importlib.import_module("awzeal_lora_gguf")
        assert mod.np is None

        for label, gpath in (("f32", p_f32), ("f16", p_f16), ("bf16", p_bf16)):
            ad = mod.load_lora_gguf(gpath, validate_qwen4_dims=False)
            assert ad.architecture == "qwen4exp"
            assert ad.alpha == pytest.approx(8.0)
            assert ad.rank == 2
            assert len(ad.pairs) == 1
            pair = ad.pairs[0]
            assert isinstance(pair.lora_a, mod.StdlibArray), f"{label} should return StdlibArray"
            assert (pair.rank, pair.in_dim, pair.out_dim) == (2, 4, 3)
            assert pair.lora_a.shape == (2, 4)
            assert pair.lora_b.shape == (3, 2)
            assert pair.lora_a.ndim == 2 and pair.lora_a.size == 8
            assert pair.lora_a.dtype == "float32"

            # Verify exact values through .tolist(), indexing, AND ctypes.POINTER(c_float)
            for got_row, exp_row in zip(pair.lora_a.tolist(), a_vals):
                assert got_row == pytest.approx(exp_row, abs=1e-6), f"{label} lora_a mismatch"
            for got_row, exp_row in zip(pair.lora_b.tolist(), b_vals):
                assert got_row == pytest.approx(exp_row, abs=1e-6), f"{label} lora_b mismatch"
            assert pair.lora_a[1, 1] == pytest.approx(3.75)
            assert pair.lora_a[0] == pytest.approx(a_vals[0])

            a_ptr = pair.lora_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            b_ptr = pair.lora_b.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            assert pair.lora_a.ctypes.data > 0
            assert [a_ptr[i] for i in range(8)] == pytest.approx(a_flat, abs=1e-6)
            assert [b_ptr[i] for i in range(6)] == pytest.approx(b_flat, abs=1e-6)

        # Verify AwzealQwen4V2Engine.load_lora_adapter() works end-to-end with numpy blocked!
        uploaded_tensors: List[tuple[int, int, List[float], List[float]]] = []

        class _FakeLoraLib:
            def q4_lora_register(self, _h, _aid, _name, _alpha, _rank) -> int:
                return 0

            def q4_lora_set_tensor(self, _h, _aid, layer, tid, a_ptr, b_ptr, in_d, out_d, rank) -> int:
                a_got = [float(a_ptr[i]) for i in range(rank * in_d)]
                b_got = [float(b_ptr[i]) for i in range(out_d * rank)]
                uploaded_tensors.append((layer, tid, a_got, b_got))
                return 0

        eng = q4_srv.AwzealQwen4V2Engine.__new__(q4_srv.AwzealQwen4V2Engine)
        eng.lora_supported = True
        eng.handle = ctypes.c_void_p(1)
        eng.lib = _FakeLoraLib()
        eng._lora_adapters = []
        eng._lora_default_scales = {}
        meta = eng.load_lora_adapter(str(p_bf16))
        assert meta["id"] == 0
        assert meta["n_tensors"] == 1
        assert len(uploaded_tensors) == 1
        assert uploaded_tensors[0][2] == pytest.approx(a_flat, abs=1e-6)
        assert uploaded_tensors[0][3] == pytest.approx(b_flat, abs=1e-6)

        # Verify pure-stdlib write_lora_gguf -> load_lora_gguf roundtrip (f16 & f32) without numpy
        for dt in ("f16", "f32"):
            out_p = mod.write_lora_gguf(
                tmp_path / f"rt_{dt}.gguf",
                [(0, "ssm_out", a_vals, b_vals)],
                alpha=12.0,
                dtype=dt,
            )
            rt = mod.load_lora_gguf(out_p)
            for got_row, exp_row in zip(rt.pairs[0].lora_a.tolist(), a_vals):
                assert got_row == pytest.approx(exp_row, abs=1e-3)
            for got_row, exp_row in zip(rt.pairs[0].lora_b.tolist(), b_vals):
                assert got_row == pytest.approx(exp_row, abs=1e-3)

        # Verify pure-stdlib MoLoRA router write -> load roundtrip without numpy
        w_router = [[0.25, -0.5, 1.0, 0.125], [-1.0, 0.5, 0.0, 2.0]]
        b_router = [0.1, -0.2]
        r_path = mod.write_molora_router_gguf(
            tmp_path / "router.gguf",
            {0: (w_router, b_router)},
            n_experts=1,
            has_base_slot=True,
        )
        r_loaded = mod.load_molora_router_gguf(r_path)
        w_got, b_got = r_loaded.layers[0]
        assert isinstance(w_got, mod.StdlibArray) and w_got.dtype == "float16"
        assert isinstance(b_got, mod.StdlibArray) and b_got.dtype == "float32"
        for got_row, exp_row in zip(w_got.tolist(), w_router):
            assert got_row == pytest.approx(exp_row, abs=1e-3)
        assert b_got.tolist() == pytest.approx(b_router, abs=1e-6)
    finally:
        if prev_mod is not None:
            sys.modules["awzeal_lora_gguf"] = prev_mod
        else:
            sys.modules.pop("awzeal_lora_gguf", None)


def test_lora_gguf_isolated_python_E_s_subprocess(tmp_path: Path) -> None:
    """Simulate isolated `-E -s` embedded Windows Python bundle with numpy unavailable."""
    vals = [1.25, -0.5, 0.75, 2.0]
    p_f16 = _write_raw_gguf_adapter(
        tmp_path / "iso_f16.gguf",
        ggml_type=1,
        a_rows=2, a_cols=2, a_raw=struct.pack("<4e", *vals),
        b_rows=2, b_cols=2, b_raw=struct.pack("<4e", *vals),
    )
    script = (
        "import ctypes, sys; "
        "sys.modules['numpy'] = None; "
        f"sys.path.insert(0, {str(REPO_ROOT / 'python')!r}); "
        "import awzeal_lora_gguf as m; "
        "assert m.np is None; "
        f"ad = m.load_lora_gguf({str(p_f16)!r}); "
        "p = ad.pairs[0]; "
        "ptr = p.lora_a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)); "
        "got = [ptr[i] for i in range(4)]; "
        "assert got == [1.25, -0.5, 0.75, 2.0], got; "
        "print('OK')"
    )
    res = subprocess.run(
        [sys.executable, "-E", "-s", "-c", script],
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip() == "OK"
