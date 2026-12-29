"""Tests for binding `tool_choice`, `response_format` JSON Schema constrained decoding,
and Windows Prefix-KV atomic replace hardening in awzeal-core v1.8.0.
"""
from __future__ import annotations

import ctypes
import http.client
import json
import os
import random
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest import mock

import pytest

_PY_DIR = str(Path(__file__).resolve().parent.parent / "python")
if _PY_DIR not in sys.path:
    sys.path.insert(0, _PY_DIR)

import awzeal_constrained as ac
import awzeal_prefix_kv as pkv_mod
import awzeal_qwen4_v2_serve as srv


# ---------------------------------------------------------------------------
# Minimal Realistic Multi-Char BPE Tokenizer Fixture
# ---------------------------------------------------------------------------

class _MockBPETokenizer:
    """Tokenizer containing single ASCII chars, multi-char BPE merges, and Qwen4 special tokens."""

    def __init__(self, extra_tokens: Optional[List[str]] = None) -> None:
        toks: List[str] = []
        # 1. All printable ASCII characters + whitespace
        for ch in [" ", "\n", "\t", "\r"]:
            toks.append(ch)
        for code in range(0x21, 0x7F):
            toks.append(chr(code))
        # 2. Multi-character BPE pieces (including cross-boundary punctuation & words)
        multi = [
            "I'll ", "add ", "it ", "right ", "now!", "Here ", "is ", "the ", "JSON:",
            "Sure", "done", "saved", "thinking", " step", " by", " step",
            '{"', 'name', '": "', '", "', 'arguments', '": ', '", ', '":',
            'add_event', 'move_event', 'save_note', 'list_events', 'hallucinated_tool',
            'title', 'date', 'repeat', 'event_id', 'new_date', 'count', 'score', 'active', 'tags', 'meta',
            'none', 'daily', 'weekly', 'every_other_week', 'biweekly', 'once',
            '2026', '2026-12-28', '2026-13-45', '12', '28', '01', '10', '42', '3.14',
            'true', 'false', 'null',
            'Dentist', 'Gym', 'Meeting', 'café', '—',
            '\\n', '\\"', '\\\\',
            '\n</tool_call>', '</tool_call>', '<tool_call>\n',
            '", "arguments": {', '"}', '",', '},', ']}', '": {',
        ]
        for m in multi:
            if m not in toks:
                toks.append(m)
        if extra_tokens:
            for m in extra_tokens:
                if m not in toks:
                    toks.append(m)
        # 3. Special tokens
        self.specials: Dict[str, int] = {}
        for sp in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>"):
            if sp in toks:
                self.specials[sp] = toks.index(sp)
            else:
                self.specials[sp] = len(toks)
                toks.append(sp)
        self.id_to_tok = toks
        self.tok_to_id = {t: i for i, t in enumerate(toks)}
        self.u2b = None  # direct UTF-8 token text

    def encode(self, text: str) -> List[int]:
        out: List[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = None
            for length in range(min(24, n - i), 0, -1):
                piece = text[i:i + length]
                tid = self.tok_to_id.get(piece)
                if tid is not None:
                    matched = (tid, length)
                    break
            if matched is None:
                i += 1
            else:
                out.append(matched[0])
                i += matched[1]
        return out

    def decode(self, ids: List[int]) -> str:
        return "".join(self.id_to_tok[i] for i in ids if 0 <= i < len(self.id_to_tok))


def _run_constrained_loop(
    tok: _MockBPETokenizer,
    constraint: ac.TokenConstraint,
    logit_fn,
    *,
    max_steps: int = 200,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: Optional[int] = None,
) -> str:
    V = len(tok.id_to_tok)
    stop_ids = {tok.specials["<|im_end|>"], tok.specials["<|endoftext|>"]}
    gen_ids: List[int] = []
    rng = random.Random(seed) if seed is not None else None
    for step in range(max_steps):
        scores = logit_fn(step, tok.decode(gen_ids), tok)
        buf = (ctypes.c_float * V)(*scores)
        greedy = max(range(V), key=scores.__getitem__)
        tid = srv._sample_from_logits(
            buf,
            0,
            greedy,
            temperature,
            top_p,
            top_k=top_k,
            recent_ids=gen_ids,
            rng=rng,
            constraint=constraint,
            vocab_size=V,
        )
        if tid in stop_ids:
            break
        gen_ids.append(tid)
        constraint.advance(tid)
    return tok.decode(gen_ids)


# ---------------------------------------------------------------------------
# Sample Wesyn-style Calendar & Routine Tools
# ---------------------------------------------------------------------------

WESYN_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add_event",
            "description": "Add a calendar event or recurring routine.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "minLength": 1},
                    "date": {"type": "string", "format": "date"},
                    "repeat": {
                        "type": "string",
                        "enum": ["none", "daily", "weekly", "every_other_week"],
                    },
                    "count": {"type": "integer"},
                },
                "required": ["title", "date", "repeat"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "move_event",
            "description": "Move an existing event to a new date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "event_id": {"type": "integer"},
                    "new_date": {"type": "string", "format": "date"},
                },
                "required": ["event_id", "new_date"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": "Save a plain note.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                },
                "required": ["title"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# 1. Binding `tool_choice="required"` & Named Function Tests
# ---------------------------------------------------------------------------

def test_binding_tool_choice_required_blocks_prose_and_enforces_schema():
    """Adversarial logits trying to speak prose or emit invalid enum/date/skip required fields
    MUST still produce a 100% schema-valid offered tool call."""
    tok = _MockBPETokenizer()
    stop_ids = {tok.specials["<|im_end|>"]}
    constraint = ac.build_request_constraint(
        tokenizer=tok,
        stop_ids=stop_ids,
        vocab_size=len(tok.id_to_tok),
        tools=WESYN_TOOLS,
        tool_choice="required",
        enable_thinking=False,
    )
    assert constraint is not None

    def adversarial_logits(_step: int, generated: str, t: _MockBPETokenizer) -> List[float]:
        V = len(t.id_to_tok)
        s = [-5.0] * V
        # Tempt model with prose, EOS, unoffered tool, invalid enum, bad date, early '}', infinite spaces.
        # Only suppress '}'/invalid-strings while inside the open free-text "title" string value
        # (inside a free JSON string, '}' or 'biweekly' is literally legal string text).
        in_free_title = '"title"' in generated and '"Dentist"' not in generated
        s[t.tok_to_id["<|im_end|>"]] = 100.0
        if not in_free_title:
            for bad in ("I'll ", "add ", "it ", "right ", "now!", "hallucinated_tool", "biweekly", "2026-13-45", "}", " "):
                if bad in t.tok_to_id:
                    s[t.tok_to_id[bad]] = 100.0
        # Give valid choices moderate positive preference so generation terminates cleanly
        dentist_done = "Dentist" in generated
        for good, val in [
            ("<tool_call>\n", 12.0),
            ('{"', 12.0),
            ("name", 12.0),
            ('": "', 12.0),
            ('", "arguments": {', 12.0),
            ("add_event", 10.0),
            ("title", 9.0),
            ("Dentist", 6.0 if dentist_done else 15.0),
            ("date", 8.5),
            ("2026-12-28", 11.0),
            ("repeat", 8.0),
            ("every_other_week", 11.0),
            ('"', 17.0),
            (",", 9.0),
            (":", 9.0),
            ("{", 9.0),
            ("\n</tool_call>", 12.0),
        ]:
            if good in t.tok_to_id:
                s[t.tok_to_id[good]] = max(s[t.tok_to_id[good]], val)
        return s

    out = _run_constrained_loop(tok, constraint, adversarial_logits, max_steps=120)
    cleaned, reasoning, calls, dropped = srv._extract_reasoning_and_tool_calls_detailed(
        out, True, allowed_tool_names={"add_event", "move_event", "save_note"}
    )
    assert dropped == 0
    assert cleaned == ""
    assert len(calls) == 1
    fn = calls[0]["function"]
    assert fn["name"] == "add_event"
    args = json.loads(fn["arguments"])
    assert args["title"] == "Dentist"
    assert args["date"] == "2026-12-28"
    assert args["repeat"] == "every_other_week"
    ok, err = ac.validate_json_against_schema(args, WESYN_TOOLS[0]["function"]["parameters"], strict_object_keys=True)
    assert ok, err


def test_binding_tool_choice_named_function_forces_exact_tool():
    """Even when logits strongly prefer `save_note` and `add_event`, named tool_choice forces `move_event`."""
    tok = _MockBPETokenizer()
    stop_ids = {tok.specials["<|im_end|>"]}
    constraint = ac.build_request_constraint(
        tokenizer=tok,
        stop_ids=stop_ids,
        vocab_size=len(tok.id_to_tok),
        tools=WESYN_TOOLS,
        tool_choice={"type": "function", "function": {"name": "move_event"}},
        enable_thinking=False,
    )
    assert constraint is not None

    def adversarial_logits(_step: int, _generated: str, t: _MockBPETokenizer) -> List[float]:
        V = len(t.id_to_tok)
        s = [-5.0] * V
        for bad in ("save_note", "add_event", "hallucinated_tool", "I'll ", "<|im_end|>", "}"):
            if bad in t.tok_to_id:
                s[t.tok_to_id[bad]] = 100.0
        for good, val in [
            ("<tool_call>\n", 12.0),
            ('{"', 12.0),
            ("name", 12.0),
            ('": "', 12.0),
            ('", "arguments": {', 12.0),
            ("move_event", 5.0),
            ("event_id", 9.0),
            ("42", 6.0 if "42" in _generated else 11.0),
            ("new_date", 8.5),
            ("2026-12-28", 11.0),
            ('"', 17.0),
            (",", 9.0),
            (":", 9.0),
            ("{", 9.0),
            ("\n</tool_call>", 12.0),
        ]:
            if good in t.tok_to_id:
                s[t.tok_to_id[good]] = max(s[t.tok_to_id[good]], val)
        return s

    out = _run_constrained_loop(tok, constraint, adversarial_logits, max_steps=100)
    _, _, calls, dropped = srv._extract_reasoning_and_tool_calls_detailed(
        out, True, allowed_tool_names={"add_event", "move_event", "save_note"}
    )
    assert dropped == 0
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "move_event"
    args = json.loads(calls[0]["function"]["arguments"])
    assert args == {"event_id": 42, "new_date": "2026-12-28"}


def test_binding_tool_choice_with_thinking_and_reasoning_budget():
    """When enable_thinking=True and reasoning_budget=3, thinking runs for 3 tokens,
    then </think> is forced, followed immediately by a schema-valid <tool_call>."""
    tok = _MockBPETokenizer()
    stop_ids = {tok.specials["<|im_end|>"]}
    constraint = ac.build_request_constraint(
        tokenizer=tok,
        stop_ids=stop_ids,
        vocab_size=len(tok.id_to_tok),
        tools=WESYN_TOOLS,
        tool_choice={"type": "function", "function": {"name": "save_note"}},
        enable_thinking=True,
        reasoning_budget=3,
    )
    assert constraint is not None

    def logits_fn(_step: int, _gen: str, t: _MockBPETokenizer) -> List[float]:
        V = len(t.id_to_tok)
        s = [-5.0] * V
        # During think, model tries to keep thinking forever and even tries premature <tool_call>
        in_think = "</think>" not in _gen
        in_free_title = '"title"' in _gen and '"Gym"' not in _gen
        if in_think:
            s[t.tok_to_id["thinking"]] = 50.0
        s[t.tok_to_id["<tool_call>"]] = 80.0
        s[t.tok_to_id["<|im_end|>"]] = 90.0
        if not in_free_title:
            s[t.tok_to_id["}"]] = 40.0
        gym_done = "Gym" in _gen
        for good, val in [
            ("<tool_call>\n", 12.0),
            ('{"', 12.0),
            ("name", 12.0),
            ('": "', 12.0),
            ('", "arguments": {', 12.0),
            ("save_note", 11.0),
            ("title", 10.0),
            ("Gym", 6.0 if gym_done else 18.0),
            ('"', 13.0),
            (":", 9.0),
            ("{", 9.0),
            ("\n</tool_call>", 12.0),
        ]:
            s[t.tok_to_id[good]] = val
        return s

    out = _run_constrained_loop(tok, constraint, logits_fn, max_steps=100)
    assert "</think>" in out
    think_part = out.split("</think>", 1)[0]
    assert "<tool_call>" not in think_part
    assert think_part == "thinkingthinkingthinking"
    cleaned, reasoning, calls, dropped = srv._extract_reasoning_and_tool_calls_detailed(
        out, True, allowed_tool_names={"save_note"}
    )
    assert dropped == 0
    assert cleaned == ""
    assert reasoning == "thinkingthinkingthinking"
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "save_note"
    assert json.loads(calls[0]["function"]["arguments"]) == {"title": "Gym"}


# ---------------------------------------------------------------------------
# 2. `response_format` (`json_object` & `json_schema`) + Complex Schemas
# ---------------------------------------------------------------------------

def test_response_format_json_schema_complex_types_refs_unions_and_prefix_enums():
    """Tests nested objects, arrays, $defs/$ref, nullable anyOf, bool, number, and prefix-sharing int enum [1, 10]."""
    schema = {
        "$defs": {
            "Meta": {
                "type": "object",
                "properties": {
                    "active": {"type": "boolean"},
                    "note": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                },
                "required": ["active", "note"],
                "additionalProperties": False,
            }
        },
        "type": "object",
        "properties": {
            "count": {"enum": [1, 10]},
            "score": {"type": "number"},
            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 2},
            "meta": {"$ref": "#/$defs/Meta"},
        },
        "required": ["count", "score", "tags", "meta"],
        "additionalProperties": False,
    }
    tok = _MockBPETokenizer()
    stop_ids = {tok.specials["<|im_end|>"]}
    constraint = ac.build_request_constraint(
        tokenizer=tok,
        stop_ids=stop_ids,
        vocab_size=len(tok.id_to_tok),
        response_format={"type": "json_schema", "json_schema": {"name": "test_obj", "schema": schema}},
        enable_thinking=False,
    )
    assert constraint is not None

    def logits_fn(_step: int, _gen: str, t: _MockBPETokenizer) -> List[float]:
        V = len(t.id_to_tok)
        s = [-5.0] * V
        # Tempt with prose, infinite spaces, premature close, and invalid enum value 42
        in_tags_str = '"tags"' in _gen and '"Gym"' not in _gen
        s[t.tok_to_id["<|im_end|>"]] = 100.0
        if '"score"' not in _gen:
            s[t.tok_to_id["42"]] = 100.0
        if not in_tags_str:
            for bad in ("Here ", "is ", "the ", "JSON:", " ", "}", "]"):
                if bad in t.tok_to_id:
                    s[t.tok_to_id[bad]] = 100.0
        gym_done = "Gym" in _gen
        for good, val in [
            ("{", 16.0),
            ("[", 15.5),
            (":", 15.0),
            ("count", 15.0),
            ("1", 14.0 if '"count"' in _gen and '"score"' not in _gen else 5.0),  # prefix of 10!
            ("score", 13.0),
            ("3.14", 5.0 if "3.14" in _gen else 14.0),
            ("tags", 11.0),
            ("Gym", 5.0 if gym_done else 18.0),
            ("meta", 9.0),
            ("active", 8.0),
            ("true", 8.0),
            ("note", 7.5),
            ("null", 18.5 if '"note"' in _gen else 4.0),
            (",", 9.2),
            ('"', 17.0),
        ]:
            if good in t.tok_to_id:
                s[t.tok_to_id[good]] = max(s[t.tok_to_id[good]], val)
        return s

    out = _run_constrained_loop(tok, constraint, logits_fn, max_steps=150)
    parsed = json.loads(out)
    ok, err = ac.validate_json_against_schema(parsed, schema, strict_object_keys=True)
    assert ok, f"Schema validation failed: {err}; parsed={parsed!r}"
    assert parsed["count"] == 1
    assert parsed["score"] == 3.14
    assert parsed["tags"] == ["Gym"]
    assert parsed["meta"] == {"active": True, "note": None}


def test_response_format_json_object_and_temperature_sampling():
    """json_object mode with temperature > 0 + seed still produces valid JSON object."""
    tok = _MockBPETokenizer()
    stop_ids = {tok.specials["<|im_end|>"]}
    constraint = ac.build_request_constraint(
        tokenizer=tok,
        stop_ids=stop_ids,
        vocab_size=len(tok.id_to_tok),
        response_format={"type": "json_object"},
        enable_thinking=False,
    )
    assert constraint is not None

    def logits_fn(_step: int, _gen: str, t: _MockBPETokenizer) -> List[float]:
        V = len(t.id_to_tok)
        s = [-10.0] * V
        for good, val in [("{", 10.0), ('"', 8.0), ("title", 9.0), (":", 9.0), ("Gym", 9.0), ("}", 9.0), ("<|im_end|>", 10.0)]:
            s[t.tok_to_id[good]] = val
        return s

    out = _run_constrained_loop(tok, constraint, logits_fn, max_steps=60, temperature=0.7, top_p=0.9, seed=42)
    obj = json.loads(out)
    assert isinstance(obj, dict)


def test_build_request_constraint_validation_errors():
    tok = _MockBPETokenizer()
    with pytest.raises(ValueError, match="non-empty 'tools'"):
        ac.build_request_constraint(tokenizer=tok, tools=None, tool_choice="required")
    with pytest.raises(ValueError, match="not in offered tools"):
        ac.build_request_constraint(
            tokenizer=tok,
            tools=WESYN_TOOLS,
            tool_choice={"type": "function", "function": {"name": "nonexistent_fn"}},
        )
    with pytest.raises(ValueError, match="Unsupported response_format"):
        ac.build_request_constraint(tokenizer=tok, response_format={"type": "xml"})
    with pytest.raises(ValueError, match="json_schema.schema"):
        ac.build_request_constraint(tokenizer=tok, response_format={"type": "json_schema", "json_schema": {}})


# ---------------------------------------------------------------------------
# 3. End-to-End HTTP Server Tests (Non-Streaming + SSE Streaming + HTTP 400)
# ---------------------------------------------------------------------------

class _FakeLib:
    """Minimal ctypes-compatible fake libawzeal_qwen4_v2 driving adversarial logits."""

    def __init__(self, tok: _MockBPETokenizer) -> None:
        self.tok = tok
        self._slot_text: Dict[int, str] = {}

    def _build_logits(self, generated: str = "") -> List[float]:
        s = [-5.0] * srv._VOCAB
        t = self.tok
        in_free_title = '"title"' in generated and '"Dentist"' not in generated
        dentist_done = "Dentist" in generated
        # Adversarial: model strongly prefers plain prose & EOS over tool_call
        s[t.tok_to_id["<|im_end|>"]] = 100.0
        if not in_free_title:
            for bad in ("I'll ", "add ", "it ", "hallucinated_tool", "biweekly", "}"):
                if bad in t.tok_to_id:
                    s[t.tok_to_id[bad]] = 100.0
        for good, val in [
            ("<tool_call>\n", 12.0),
            ('{"', 12.0),
            ("name", 12.0),
            ('": "', 12.0),
            ('", "arguments": {', 12.0),
            ("add_event", 10.0),
            ("title", 9.0),
            ("Dentist", 6.0 if dentist_done else 18.0),
            ("date", 8.5),
            ("2026-12-28", 11.0),
            ("repeat", 8.0),
            ("weekly", 11.0),
            ('"', 13.0),
            (",", 9.0),
            (":", 9.0),
            ("{", 9.0),
            ("\n</tool_call>", 12.0),
        ]:
            if good in t.tok_to_id:
                s[t.tok_to_id[good]] = max(s[t.tok_to_id[good]], val)
        return s

    def q4_slot_reset(self, _h: int, slot: int) -> None:
        self._slot_text.pop(int(slot), None)
        return None

    def q4_prefill_chunk(self, _h, slot, _toks, _n, _pos, _ple_ptr, _ple_rows, _unused) -> int:
        self._slot_text[int(slot)] = ""
        return self.tok.tok_to_id["I'll "]

    def q4_get_logits(self, _h, lbuf) -> None:
        logits = self._build_logits("")
        for i, v in enumerate(logits):
            lbuf[i] = v

    def q4_batch_decode(self, _h, B, c_slots, c_toks, _pos, _ple_ptr, _ple_b, c_out, c_logits) -> int:
        for bi in range(B):
            slot = int(c_slots[bi])
            tid = int(c_toks[bi])
            piece = self.tok.id_to_tok[tid] if 0 <= tid < len(self.tok.id_to_tok) else ""
            gen = self._slot_text.get(slot, "") + piece
            self._slot_text[slot] = gen
            logits = self._build_logits(gen)
            c_out[bi] = self.tok.tok_to_id["I'll "]
            base = bi * srv._VOCAB
            for i, v in enumerate(logits):
                c_logits[base + i] = v
        return 0


class _FakeEngine:
    def __init__(self, tok: _MockBPETokenizer) -> None:
        self.tok = tok
        self.lib = _FakeLib(tok)
        self.handle = 1
        self.n_slots = 2
        self.max_ctx = 2048
        self.kv_quant_str = "fp16"
        self.gguf_path = ""
        self.eos_id = tok.specials["<|im_end|>"]
        self.stop_ids = {tok.specials["<|im_end|>"], tok.specials["<|endoftext|>"]}
        self.ple_n_heads = 1
        self.ple_ptr = 0
        self.mmproj_ready = False
        self.default_lora_scales: Dict[int, float] = {}

    def resolve_request_lora(self, _lora):
        return None

    def kv_stats(self):
        return (0, 256)

    def ple_rows_for_chunk(self, _ids, _pos, n):
        return [0] * n

    def ple_rows_for_slice(self, _hist, sub_ids):
        return [0] * len(sub_ids)

    def ple_rows_for_step(self, _hist):
        return [0]

    def prepare_ple_carray(self, _arr, _n):
        return None

    def apply_slot_lora(self, _slot, _scales):
        return None


@pytest.fixture()
def live_test_server():
    tok = _MockBPETokenizer()
    eng = _FakeEngine(tok)
    sched = srv._ContinuousBatchScheduler(eng, "AitherZeal-35B-v3", [], interactive_slots=1)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv._make_handler(sched))
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield port
    httpd.shutdown()
    httpd.server_close()
    sched._stop_ev.set()


def _post_json(port: int, path: str, body: dict[str, Any]) -> tuple[int, str]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    conn.request("POST", path, body=json.dumps(body), headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    data = resp.read().decode("utf-8")
    status = resp.status
    conn.close()
    return status, data


def test_http_binding_tool_choice_required_non_stream_and_stream(live_test_server):
    port = live_test_server
    # 1. Non-streaming with adversarial engine
    st, raw = _post_json(
        port,
        "/v1/chat/completions",
        {
            "model": "AitherZeal-35B-v3",
            "messages": [{"role": "user", "content": "Add weekly dentist on 2026-12-28"}],
            "tools": WESYN_TOOLS,
            "tool_choice": "required",
            "temperature": 0.0,
            "max_tokens": 120,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    assert st == 200, raw
    body = json.loads(raw)
    ch = body["choices"][0]
    assert ch["finish_reason"] == "tool_calls"
    tc = ch["message"]["tool_calls"]
    assert len(tc) == 1
    assert tc[0]["function"]["name"] == "add_event"
    args = json.loads(tc[0]["function"]["arguments"])
    assert args == {"title": "Dentist", "date": "2026-12-28", "repeat": "weekly"}

    # 2. Streaming SSE with adversarial engine
    st2, raw2 = _post_json(
        port,
        "/v1/chat/completions",
        {
            "model": "AitherZeal-35B-v3",
            "messages": [{"role": "user", "content": "Add weekly dentist on 2026-12-28"}],
            "tools": WESYN_TOOLS,
            "tool_choice": "required",
            "temperature": 0.0,
            "max_tokens": 120,
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    assert st2 == 200, raw2
    found_calls = []
    final_reason = None
    for line in raw2.splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            ev = json.loads(line[6:])
            c0 = ev["choices"][0]
            if c0.get("delta", {}).get("tool_calls"):
                found_calls.extend(c0["delta"]["tool_calls"])
            if c0.get("finish_reason"):
                final_reason = c0["finish_reason"]
    assert final_reason == "tool_calls"
    assert len(found_calls) == 1
    assert found_calls[0]["function"]["name"] == "add_event"
    assert json.loads(found_calls[0]["function"]["arguments"]) == {
        "title": "Dentist",
        "date": "2026-12-28",
        "repeat": "weekly",
    }


def test_http_rejects_unoffered_named_tool_choice_and_bad_response_format(live_test_server):
    port = live_test_server
    st1, raw1 = _post_json(
        port,
        "/v1/chat/completions",
        {
            "model": "AitherZeal-35B-v3",
            "messages": [{"role": "user", "content": "hi"}],
            "tools": WESYN_TOOLS,
            "tool_choice": {"type": "function", "function": {"name": "not_in_tools"}},
        },
    )
    assert st1 == 400
    assert json.loads(raw1)["error"]["code"] == "invalid_tool_choice"

    st2, raw2 = _post_json(
        port,
        "/v1/chat/completions",
        {
            "model": "AitherZeal-35B-v3",
            "messages": [{"role": "user", "content": "hi"}],
            "tool_choice": "required",
        },
    )
    assert st2 == 400
    assert json.loads(raw2)["error"]["code"] == "invalid_tool_choice"

    st3, raw3 = _post_json(
        port,
        "/v1/chat/completions",
        {
            "model": "AitherZeal-35B-v3",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "yaml"},
        },
    )
    assert st3 == 400
    assert json.loads(raw3)["error"]["code"] == "invalid_response_format"


# ---------------------------------------------------------------------------
# 4. Windows `--pkv-dir` Atomic Replace Retry Test
# ---------------------------------------------------------------------------

def test_pkv_atomic_replace_retries_permission_error_on_win32(tmp_path):
    src = tmp_path / "index.json.tmp"
    dst = tmp_path / "index.json"
    src.write_text('{"ok": true}', encoding="utf-8")
    calls = {"n": 0}
    real_replace = os.replace

    def flaky_replace(a, b):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("simulated Windows Defender file lock")
        return real_replace(a, b)

    with mock.patch.object(pkv_mod.sys, "platform", "win32"), \
         mock.patch.object(pkv_mod.os, "replace", side_effect=flaky_replace), \
         mock.patch.object(pkv_mod.time, "sleep", return_value=None):
        pkv_mod._atomic_replace(str(src), str(dst))

    assert calls["n"] == 3
    assert dst.read_text(encoding="utf-8") == '{"ok": true}'


# ---------------------------------------------------------------------------
# 5. Pure-Python Fallback (No NumPy) & 248K Vocab Latency Budget Test
# ---------------------------------------------------------------------------

def test_constrained_sampling_pure_python_fallback_without_numpy():
    """Verify `_sample_from_logits` with `constraint` works identically when numpy is unavailable."""
    tok = _MockBPETokenizer()
    stop_ids = {tok.specials["<|im_end|>"]}
    constraint = ac.build_request_constraint(
        tokenizer=tok,
        stop_ids=stop_ids,
        vocab_size=len(tok.id_to_tok),
        tools=WESYN_TOOLS,
        tool_choice={"type": "function", "function": {"name": "move_event"}},
        enable_thinking=False,
    )
    assert constraint is not None
    # Force pure-Python fallback inside _sample_from_logits
    with mock.patch.dict(sys.modules, {"numpy": None}):
        def adv(_step, gen, t):
            s = [-5.0] * len(t.id_to_tok)
            for bad in ("save_note", "add_event", "I'll ", "<|im_end|>", "}"):
                s[t.tok_to_id[bad]] = 100.0
            for good, val in [
                ("<tool_call>\n", 12.0), ('{"', 12.0), ("name", 12.0), ('": "', 12.0),
                ('", "arguments": {', 12.0), ("move_event", 10.0), ("event_id", 10.0),
                ("42", 5.0 if "42" in gen else 12.0), ("new_date", 10.0),
                ("2026-12-28", 12.0), ('"', 13.0), (",", 10.0), (":", 10.0), ("{", 10.0),
                ("\n</tool_call>", 12.0),
            ]:
                s[t.tok_to_id[good]] = max(s[t.tok_to_id[good]], val)
            return s
        out = _run_constrained_loop(tok, constraint, adv, max_steps=100)
    _, _, calls, dropped = srv._extract_reasoning_and_tool_calls_detailed(
        out, True, allowed_tool_names={"move_event"}
    )
    assert dropped == 0
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "move_event"
    assert json.loads(calls[0]["function"]["arguments"]) == {"event_id": 42, "new_date": "2026-12-28"}


def test_vocab_index_248k_masking_latency():
    """VocabIndex over a realistic 248,320-token vocabulary keeps per-step masking fast (<10 ms median)."""
    base = _MockBPETokenizer()
    # Pad up to Qwen4's exact 248,320 vocab with realistic synthetic words
    pad_n = 248320 - len(base.id_to_tok)
    base.id_to_tok.extend(f"w{i}" for i in range(pad_n))
    t0 = time.perf_counter()
    vidx = ac.VocabIndex(base, stop_ids={base.specials["<|im_end|>"]}, vocab_size=248320)
    build_s = time.perf_counter() - t0
    assert vidx.vocab_size == 248320
    assert build_s < 5.0, f"VocabIndex build too slow: {build_s:.2f}s"

    state = ac.ConstrainedGrammarState(
        mode="tool_call",
        tools_by_name=ac.normalize_offered_tools(WESYN_TOOLS),
        enable_thinking=False,
    )
    constraint = ac.TokenConstraint(state, vidx)
    step_ms: List[float] = []
    script = ['<tool_call>\n', '{"', 'name', '": "', 'add_event', '", "arguments": {', '"', 'title', '"', ':', '"', 'Dentist', '"', ',', '"', 'date', '"', ':', '"', '2026-12-28', '"', ',', '"', 'repeat', '"', ':', '"', 'weekly', '"', '}', '}', '\n</tool_call>']
    for piece in script:
        ts = time.perf_counter()
        mask, ids = constraint.allowed_tokens()
        step_ms.append((time.perf_counter() - ts) * 1000.0)
        assert (mask is not None) or (ids is not None and len(ids) > 0)
        tid = base.tok_to_id[piece]
        constraint.advance(tid)
    step_ms.sort()
    median_ms = step_ms[len(step_ms) // 2]
    assert median_ms < 10.0, f"Median per-step mask latency too high: {median_ms:.2f} ms (all={step_ms})"

