"""Regression tests for Wesyn engine & inference server fixes:
  1. KV page pool eviction on exhaustion in ensure_slot_pages() and pkv_cow_range().
  2. AitherCore server (awzeal_serve.py): streamed _StreamToolParser bare name[ARGS]{...}
     parsing and rejection of empty-argument `add_todo[ARGS]` with nothing after [ARGS].
  3. AitherZeal server (awzeal_qwen4_v2_serve.py): drop/ignore hallucinated `<function=name>...</function>`
     calls for tools never offered in the request's `tools` list (batch & streamed).
  4. TensorCore temp=0 determinism flag (`AWZEAL_DETERMINISTIC=1`, `--deterministic`) and
     exact-FP32-activation guard on BF16 indexer.q_proj (`M > 512`).
"""
from __future__ import annotations

import http.client
import json
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import awzeal_qwen4_v2_serve as q4s
import awzeal_serve as aws


TODO_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add_todo",
            "description": "Add a todo item",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_todos",
            "description": "List todo items",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


# ---------------------------------------------------------------------------
# Issue 1: KV page pool eviction on exhaustion (CUDA source contract)
# ---------------------------------------------------------------------------

def test_kv_page_pool_eviction_wired_in_ensure_slot_pages_and_pkv_cow_range() -> None:
    cu = (ROOT / "src" / "cuda" / "awzeal_qwen4_v2.cu").read_text(encoding="utf-8")
    pkv = (ROOT / "src" / "cuda" / "awzeal_prefix_kv.cuh").read_text(encoding="utf-8")

    # ensure_slot_pages must reclaim oldest saved prefixes before returning -3 (rc=-103)
    esp_idx = cu.index("static int ensure_slot_pages(")
    esp_body = cu[esp_idx : esp_idx + 900]
    assert "pkv_reclaim_free_pages(e, add, -1);" in esp_body
    assert esp_body.index("pkv_reclaim_free_pages") < esp_body.index("return -3;")

    # pkv_cow_range must evict oldest saved prefixes and re-check extra_ref / free_top before -3
    cow_idx = pkv.index("static int pkv_cow_range(")
    cow_body = pkv[cow_idx : cow_idx + 1400]
    assert "pkv_evict_oldest(e, -1)" in cow_body
    assert "if (s->extra_ref[ph] <= 0) continue;" in cow_body
    assert cow_body.index("pkv_evict_oldest(e, -1)") < cow_body.index("return -3;")

    # pkv_map_prefix must avoid self-eviction when reclaiming during q4_pkv_restore
    assert "pkv_reclaim_free_pages(e, 1, skip_entry);" in pkv
    assert "pkv_map_prefix(e, en->pages, en->P, dst_slot, entry);" in pkv


# ---------------------------------------------------------------------------
# Issue 2: AitherCore server _StreamToolParser bare name[ARGS]{...} & empty [ARGS]
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 11, 64])
def test_stream_tool_parser_parses_bare_name_args_json(chunk_size: int) -> None:
    raw = 'On it. add_todo[ARGS]{"text": "buy milk"}'
    parser = aws._StreamToolParser(tools=TODO_TOOLS, started_in_think=False)
    events = []
    for i in range(0, len(raw), chunk_size):
        events.extend(parser.feed(raw[i : i + chunk_size]))
    events.extend(parser.finalize())

    content = "".join(p for k, p in events if k == "content")
    tcs = [p for k, p in events if k == "tool_call"]
    assert content.strip() == "On it."
    assert "[ARGS]" not in content
    assert "add_todo" not in content
    assert parser.dropped_tool_calls == 0
    assert len(tcs) == 1
    assert tcs[0]["function"]["name"] == "add_todo"
    assert json.loads(tcs[0]["function"]["arguments"]) == {"text": "buy milk"}


@pytest.mark.parametrize("chunk_size", [1, 3, 7])
def test_stream_tool_parser_parses_multiple_bare_name_args_calls(chunk_size: int) -> None:
    raw = 'add_todo[ARGS]{"text": "passport"}list_todos[ARGS]{}'
    parser = aws._StreamToolParser(tools=TODO_TOOLS, started_in_think=False)
    events = []
    for i in range(0, len(raw), chunk_size):
        events.extend(parser.feed(raw[i : i + chunk_size]))
    events.extend(parser.finalize())

    content = "".join(p for k, p in events if k == "content")
    tcs = [p for k, p in events if k == "tool_call"]
    assert content.strip() == ""
    assert parser.dropped_tool_calls == 0
    assert len(tcs) == 2
    assert tcs[0]["function"]["name"] == "add_todo"
    assert json.loads(tcs[0]["function"]["arguments"]) == {"text": "passport"}
    assert tcs[1]["function"]["name"] == "list_todos"
    assert json.loads(tcs[1]["function"]["arguments"]) == {}


def test_bare_args_with_nothing_after_is_rejected_not_empty_tool_call() -> None:
    # Non-streamed bare `add_todo[ARGS]` with nothing after it
    cleaned, calls, dropped = aws._parse_tool_calls_detailed("add_todo[ARGS]", tools=TODO_TOOLS)
    assert calls == []
    assert dropped == 1
    assert "add_todo[ARGS]" not in cleaned

    # Non-streamed `[TOOL_CALLS]add_todo[ARGS]` with nothing after it
    cleaned2, calls2, dropped2 = aws._parse_tool_calls_detailed("[TOOL_CALLS]add_todo[ARGS]", tools=TODO_TOOLS)
    assert calls2 == []
    assert dropped2 == 1

    # Explicit empty JSON `{}` still works cleanly for zero-arg tools
    cleaned3, calls3, dropped3 = aws._parse_tool_calls_detailed("list_todos[ARGS]{}", tools=TODO_TOOLS)
    assert dropped3 == 0
    assert len(calls3) == 1
    assert calls3[0]["function"]["name"] == "list_todos"
    assert json.loads(calls3[0]["function"]["arguments"]) == {}

    # Streamed bare `add_todo[ARGS]` with nothing after it
    for chunk_size in (1, 4, 20):
        raw = "Checking. add_todo[ARGS]"
        parser = aws._StreamToolParser(tools=TODO_TOOLS, started_in_think=False)
        events = []
        for i in range(0, len(raw), chunk_size):
            events.extend(parser.feed(raw[i : i + chunk_size]))
        events.extend(parser.finalize())
        content = "".join(p for k, p in events if k == "content")
        tcs = [p for k, p in events if k == "tool_call"]
        assert tcs == []
        assert parser.dropped_tool_calls == 1
        assert "add_todo[ARGS]" not in content
        assert content.strip() == "Checking."


def test_stream_tool_parser_preserves_unoffered_bare_args_as_plain_text() -> None:
    raw = 'Example syntax: fake_tool[ARGS]{"x": 1} in docs.'
    parser = aws._StreamToolParser(tools=TODO_TOOLS, started_in_think=False)
    events = []
    for i in range(0, len(raw), 4):
        events.extend(parser.feed(raw[i : i + 4]))
    events.extend(parser.finalize())
    content = "".join(p for k, p in events if k == "content")
    tcs = [p for k, p in events if k == "tool_call"]
    assert tcs == []
    assert parser.dropped_tool_calls == 0
    assert content == raw


def test_awzeal_serve_http_sse_bare_args_and_empty_args_finish_reason() -> None:
    from test_tool_calling import _FakeEngine, _run_http_req

    def _run_sse(model_output: str) -> tuple[str, list[dict], str]:
        eng = _FakeEngine(model_output)
        eng._is_mistral3 = True
        status, raw_sse = _run_http_req(eng, {
            "model": eng.alias,
            "messages": [{"role": "user", "content": "add buy milk"}],
            "tools": TODO_TOOLS,
            "tool_choice": "auto",
            "stream": True,
        })
        assert status == 200

        content_parts: list[str] = []
        tool_calls: list[dict] = []
        finish_reason = ""
        for line in raw_sse.splitlines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            obj = json.loads(line[6:])
            ch = obj["choices"][0]
            delta = ch.get("delta") or {}
            if delta.get("content"):
                content_parts.append(delta["content"])
            if delta.get("tool_calls"):
                tool_calls.extend(delta["tool_calls"])
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
        return "".join(content_parts), tool_calls, finish_reason

    content1, tcs1, fr1 = _run_sse('add_todo[ARGS]{"text": "buy milk"}')
    assert content1 == ""
    assert fr1 == "tool_calls"
    assert len(tcs1) == 1
    assert tcs1[0]["function"]["name"] == "add_todo"
    assert json.loads(tcs1[0]["function"]["arguments"]) == {"text": "buy milk"}

    content2, tcs2, fr2 = _run_sse("add_todo[ARGS]")
    assert tcs2 == []
    assert "add_todo[ARGS]" not in content2
    assert fr2 == "tool_call_parse_error"


# ---------------------------------------------------------------------------
# Issue 3: AitherZeal server hallucinated tool-call filter (unoffered tools)
# ---------------------------------------------------------------------------

def test_aitherzeal_drops_unoffered_function_tag_in_sentence_batch_and_stream() -> None:
    offered = q4s._extract_offered_tool_names(TODO_TOOLS)
    assert offered == {"add_todo", "list_todos"}

    sentences = [
        "To call a tool, write <function=name> and </function> in XML.",
        "Do not emit <function=invented_tool><parameter=x>1</parameter></function> when unoffered.",
        "Compare <function=foo></function> with plain prose.",
    ]
    for sent in sentences:
        cleaned, reasoning, calls, dropped = q4s._extract_reasoning_and_tool_calls_detailed(
            sent, True, allowed_tool_names=offered
        )
        assert calls == [], f"unoffered tool call emitted for: {sent}"
        assert dropped == 0
        assert reasoning == ""
        assert cleaned == sent

        for step in (1, 3, 7, 15):
            sf = q4s._Qwen4StreamFilter(in_think=False, parse_tools=True, allowed_tool_names=offered)
            deltas = []
            for i in range(0, len(sent), step):
                deltas.extend(sf.feed(sent[i : i + step]))
            deltas.extend(sf.flush())
            streamed = "".join(d.get("content", "") for d in deltas)
            assert sf.dropped_tool_calls == 0
            assert streamed == sent


def test_aitherzeal_drops_unoffered_tool_call_block_and_keeps_offered_calls() -> None:
    offered = q4s._extract_offered_tool_names(TODO_TOOLS)

    # Explicit <tool_call> wrapper naming a tool that was never offered -> dropped, never emitted
    bogus_wrapped = '<tool_call><function=delete_everything><parameter=all>true</parameter></function></tool_call>'
    cleaned, _r, calls, dropped = q4s._extract_reasoning_and_tool_calls_detailed(
        bogus_wrapped, True, allowed_tool_names=offered
    )
    assert calls == []
    assert dropped == 1
    assert cleaned == ""

    sf_bogus = q4s._Qwen4StreamFilter(in_think=False, parse_tools=True, allowed_tool_names=offered)
    deltas = []
    for i in range(0, len(bogus_wrapped), 6):
        deltas.extend(sf_bogus.feed(bogus_wrapped[i : i + 6]))
    deltas.extend(sf_bogus.flush())
    assert sf_bogus.dropped_tool_calls == 1
    assert "".join(d.get("content", "") for d in deltas) == ""

    # JSON <tool_call> naming an unoffered tool -> dropped, never emitted
    bogus_json = '<tool_call>{"name": "ghost_tool", "arguments": {"a": 1}}</tool_call>'
    _, _, calls_j, dropped_j = q4s._extract_reasoning_and_tool_calls_detailed(
        bogus_json, True, allowed_tool_names=offered
    )
    assert calls_j == []
    assert dropped_j == 1

    # Offered bare <function=add_todo> still parses cleanly in both batch and stream
    real_call = 'Adding now. <function=add_todo><parameter=text>renew passport</parameter></function>'
    cleaned_ok, _r, calls_ok, dropped_ok = q4s._extract_reasoning_and_tool_calls_detailed(
        real_call, True, allowed_tool_names=offered
    )
    assert dropped_ok == 0
    assert cleaned_ok == "Adding now."
    assert len(calls_ok) == 1
    assert calls_ok[0]["function"]["name"] == "add_todo"
    assert json.loads(calls_ok[0]["function"]["arguments"]) == {"text": "renew passport"}

    sf_ok = q4s._Qwen4StreamFilter(in_think=False, parse_tools=True, allowed_tool_names=offered)
    deltas_ok = []
    for i in range(0, len(real_call), 5):
        deltas_ok.extend(sf_ok.feed(real_call[i : i + 5]))
    deltas_ok.extend(sf_ok.flush())
    assert sf_ok.dropped_tool_calls == 0
    assert "".join(d.get("content", "") for d in deltas_ok).strip() == "Adding now."


def test_aitherzeal_http_handler_drops_unoffered_function_calls_batch_and_stream() -> None:
    import queue
    from test_v4_server_fixes import _StubSched

    class _EchoSched(_StubSched):
        def __init__(self, reply_text: str) -> None:
            super().__init__(cuda_err=None, api_key="")
            self._reply_text = reply_text
            self.engine.resolve_request_lora = lambda _lora: None
            self.engine.default_lora_scales = {}
            self.engine.tokenizer = None

        def submit(self, *args, **kwargs):
            class _Req:
                def __init__(self, txt: str) -> None:
                    self.out_q: queue.Queue = queue.Queue()
                    self.cancelled = threading.Event()
                    for i in range(0, len(txt), 5):
                        self.out_q.put(("delta", txt[i : i + 5]))
                    self.out_q.put(("done", {
                        "text": txt,
                        "finish_reason": "stop",
                        "prompt_tokens": 10,
                        "completion_tokens": 12,
                        "cached_tokens": 0,
                        "prefill_ms": 1.0,
                        "decode_ms": 2.0,
                        "decode_tps": 100.0,
                    }))
            return _Req(self._reply_text)

    prose = "Use <function=name> and </function> when describing XML syntax."
    srv = ThreadingHTTPServer(("127.0.0.1", 0), q4s._make_handler(_EchoSched(prose)))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        port = srv.server_address[1]
        # 1. Batch (non-streaming)
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        payload = json.dumps({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "explain XML"}],
            "tools": TODO_TOOLS,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": False,
        })
        c.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
        r1 = c.getresponse()
        body1 = json.loads(r1.read())
        assert r1.status == 200
        ch1 = body1["choices"][0]
        assert ch1["finish_reason"] == "stop"
        assert "tool_calls" not in ch1["message"]
        assert ch1["message"]["content"] == prose

        # 2. Streaming SSE
        c2 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        payload_s = json.dumps({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "explain XML"}],
            "tools": TODO_TOOLS,
            "chat_template_kwargs": {"enable_thinking": False},
            "stream": True,
        })
        c2.request("POST", "/v1/chat/completions", body=payload_s, headers={"Content-Type": "application/json"})
        r2 = c2.getresponse()
        sse = r2.read().decode("utf-8")
        assert r2.status == 200
        chunks = [json.loads(l[6:]) for l in sse.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]
        emitted_text = "".join(ch["choices"][0]["delta"].get("content", "") for ch in chunks)
        emitted_tcs = [tc for ch in chunks for tc in ch["choices"][0]["delta"].get("tool_calls", [])]
        assert emitted_tcs == []
        assert emitted_text == prose
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    finally:
        srv.shutdown()


# ---------------------------------------------------------------------------
# Issue 4: TensorCore temp=0 determinism flag & BF16 indexer guard
# ---------------------------------------------------------------------------

def test_deterministic_flag_and_bf16_indexer_guard() -> None:
    cu = (ROOT / "src" / "cuda" / "awzeal_qwen4_v2.cu").read_text(encoding="utf-8")
    srv = (ROOT / "python" / "awzeal_qwen4_v2_serve.py").read_text(encoding="utf-8")

    # AWZEAL_DETERMINISTIC=1 disables TC prefill cleanly alongside AWZEAL_PREFILL_TC=0
    assert 'getenv("AWZEAL_DETERMINISTIC")' in cu
    assert "AWZEAL_DETERMINISTIC=1" in cu
    # BF16 indexer.q_proj (M=512, K=2048) stays on exact-FP32-activation scalar kernel (M > 512)
    assert "if (M > 512 && K >= 512 && (M & 7) == 0 && (K & 7) == 0)" in cu
    # CLI --deterministic / --no-prefill-tc flag wired in awzeal_qwen4_v2_serve.py
    assert '"--deterministic"' in srv
    assert '"--no-prefill-tc"' in srv
    assert 'os.environ["AWZEAL_DETERMINISTIC"] = "1"' in srv
    assert 'os.environ["AWZEAL_PREFILL_TC"] = "0"' in srv
