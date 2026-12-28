"""Tests for dropped tool-call signaling, literal prose tags, CSRF origin/content-type guards,
HTTP 503 degraded /health, bare [ARGS] tool parsing, and clear numpy error on --lora."""
from __future__ import annotations

import http.client
import json
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import awzeal_qwen4_v2_serve as q4s
import awzeal_serve as aws


def test_dropped_tool_call_signals_parse_error_in_batch_and_stream() -> None:
    raw = 'On it. <tool_call>{"name": "add_todo", "arguments": {BROKEN JSON</tool_call>'
    cleaned, _r, calls, dropped = q4s._extract_reasoning_and_tool_calls_detailed(raw, True)
    assert calls == []
    assert dropped == 1
    assert "On it." in cleaned

    sf = q4s._Qwen4StreamFilter(in_think=False, parse_tools=True)
    deltas = []
    for ch in (raw[:15], raw[15:40], raw[40:]):
        deltas.extend(sf.feed(ch))
    deltas.extend(sf.flush())
    assert sf.dropped_tool_calls == 1
    emitted = "".join(d.get("content", "") for d in deltas)
    assert "On it." in emitted
    assert "BROKEN JSON" not in emitted


def test_literal_think_and_tool_call_in_prose_never_swallowed() -> None:
    prose = "Never write <think> or <tool_call> tags directly in your answer, just explain clearly."
    cleaned, reasoning, calls, dropped = q4s._extract_reasoning_and_tool_calls_detailed(prose, True)
    assert reasoning == ""
    assert calls == []
    assert dropped == 0
    assert "<think>" in cleaned
    assert "<tool_call>" in cleaned
    assert cleaned.endswith("explain clearly.")

    sf = q4s._Qwen4StreamFilter(in_think=False, parse_tools=True)
    deltas = []
    for i in range(0, len(prose), 7):
        deltas.extend(sf.feed(prose[i:i + 7]))
    deltas.extend(sf.flush())
    streamed = "".join(d.get("content", "") for d in deltas)
    assert sf.dropped_tool_calls == 0
    assert streamed == prose


def test_bare_args_tool_calls_parsed_in_awzeal_serve() -> None:
    raw = 'add_todos[ARGS]{"items": ["buy milk", "call Bob"]}'
    tools = [{"type": "function", "function": {"name": "add_todos", "parameters": {"type": "object"}}}]
    cleaned, calls = aws._parse_tool_calls(raw, tools=tools)
    assert cleaned == ""
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "add_todos"
    assert json.loads(calls[0]["function"]["arguments"]) == {"items": ["buy milk", "call Bob"]}


class _StubEngine:
    gguf_path = "/tmp/stub.gguf"
    mmproj_ready = False
    mmproj_path = None
    mmproj_vram_bytes = 0
    exp_type = "PTQ1_0"
    gpu_exp_layers = 40
    gpu_bytes = 1024
    mtp_info = None
    dflash2_info = None
    _ple_buf = b""
    ple_mode = "mmap"
    ple_type = 6
    ple_row_bytes = 88
    ple_path = ""
    ple_is_sidecar = False
    graph_captured = True
    max_ctx = 32768
    n_ctx_train = 32768
    n_slots = 1
    kv_quant_str = "tq2"
    kv_bytes_per_page = 204800
    meta: dict = {}
    lora_supported = False
    logprobs_supported = False

    def kv_stats(self):
        return (1, 64)

    def list_lora_adapters(self):
        return []


class _StubSched:
    def __init__(self, cuda_err: str | None = None, api_key: str = "") -> None:
        self.engine = _StubEngine()
        self.model_id = "aitherzeal-35b"
        self.extra_aliases: list[str] = []
        self._cuda_fatal_error = cuda_err
        self._pkv = None
        self.last_single_tps = 100.0
        self.last_batch_tps = 100.0
        self.last_batch_size = 1
        self.requests_served = 0
        self.started_at = 0.0
        self.api_key = api_key

    def slots_snapshot(self):
        return []

    def scheduler_status(self):
        return {}

    def drain_gpu(self, **kwargs):
        return {"drained": True, **kwargs}


def _serve(sched):
    handler = q4s._make_handler(sched)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


def test_health_returns_503_when_cuda_degraded_and_csrf_blocks_foreign_origin() -> None:
    srv_bad = _serve(_StubSched(cuda_err="cudaErrorIllegalAddress"))
    try:
        port = srv_bad.server_address[1]
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request("GET", "/health")
        r = c.getresponse()
        body = json.loads(r.read())
        assert r.status == 503
        assert body["status"] == "degraded"
        assert body["cuda_healthy"] is False
    finally:
        srv_bad.shutdown()

    srv_ok = _serve(_StubSched(cuda_err=None, api_key=""))
    try:
        port = srv_ok.server_address[1]
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        # Foreign Origin must be rejected 403 even without --api-key
        c.request("POST", "/v1/gpu/drain", body="{}", headers={"Origin": "https://evil.example", "Content-Type": "application/json"})
        r1 = c.getresponse()
        r1.read()
        assert r1.status == 403

        # text/plain simple browser CSRF request must be rejected 415 even without Origin
        c.request("POST", "/v1/gpu/drain", body="{}", headers={"Content-Type": "text/plain"})
        r2 = c.getresponse()
        r2.read()
        assert r2.status == 415

        # Local application/json request works
        c.request("POST", "/v1/gpu/drain", body="{}", headers={"Content-Type": "application/json"})
        r3 = c.getresponse()
        r3.read()
        assert r3.status == 200
    finally:
        srv_ok.shutdown()


def test_streamed_literal_function_tag_in_prose_never_cuts_off_answer() -> None:
    prose = "To explain syntax, write <function=name> in a sentence and keep going cleanly."
    sf = q4s._Qwen4StreamFilter(in_think=False, parse_tools=True)
    deltas = []
    for i in range(0, len(prose), 5):
        deltas.extend(sf.feed(prose[i:i + 5]))
    deltas.extend(sf.flush())
    streamed = "".join(d.get("content", "") for d in deltas)
    assert sf.dropped_tool_calls == 0
    assert streamed == prose

    # Real XML tool call still parses out cleanly
    real_call = "Checking now. <function=add_todo><parameter=text>buy milk</parameter></function>"
    sf2 = q4s._Qwen4StreamFilter(in_think=False, parse_tools=True)
    deltas2 = []
    for i in range(0, len(real_call), 6):
        deltas2.extend(sf2.feed(real_call[i:i + 6]))
    deltas2.extend(sf2.flush())
    assert sf2.dropped_tool_calls == 0
    assert "".join(d.get("content", "") for d in deltas2).strip() == "Checking now."


def test_truncated_args_tool_call_reported_unreadable_in_awzeal_serve() -> None:
    tools = [{"type": "function", "function": {"name": "add_todo", "parameters": {"type": "object"}}}]
    # Bare truncated [ARGS]
    cleaned, calls, dropped = aws._parse_tool_calls_detailed('add_todo[ARGS]{"text": "mi', tools=tools)
    assert calls == []
    assert dropped == 1
    assert "add_todo[ARGS]" not in cleaned

    # [TOOL_CALLS]-prefixed truncated [ARGS]
    cleaned2, calls2, dropped2 = aws._parse_tool_calls_detailed('[TOOL_CALLS]add_todo[ARGS]{"text": "mi', tools=tools)
    assert calls2 == []
    assert dropped2 == 1


def test_awzeal_serve_lora_missing_numpy_gives_clear_error(monkeypatch) -> None:
    import builtins
    real_import = builtins.__import__

    def _no_numpy(name, *args, **kwargs):
        if name == "numpy" or name.startswith("numpy."):
            raise ModuleNotFoundError("No module named 'numpy'", name="numpy")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_numpy)
    try:
        aws._load_lora_adapter("/tmp/nonexistent.gguf")
        raise AssertionError("expected ImportError")
    except ImportError as exc:
        assert "pip install numpy" in str(exc)


def test_awzeal_serve_csrf_blocks_foreign_origin_on_chat_and_lora_adapters_without_key() -> None:
    class _MiniEngine:
        alias = "aithercore-14b"
        model_path = "/tmp/stub.gguf"
        mmproj_path = None
        mmproj_ready = False
        ctx = 8192
        num_slots = 1
        def list_lora_adapters(self):
            return []
        def set_default_lora_scales(self, items):
            return items

    class _MiniPlane:
        class _Tel:
            def health_summary(self):
                return {}
        telemetry = _Tel()

    handler = aws.make_handler(
        _MiniEngine(),
        _MiniPlane(),
        no_auth=True,
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        port = srv.server_address[1]
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        # Foreign Origin blocked on /v1/chat/completions
        c.request("POST", "/v1/chat/completions", body="{}", headers={"Origin": "https://evil.example", "Content-Type": "application/json"})
        r1 = c.getresponse(); r1.read()
        assert r1.status == 403
        # Foreign Origin blocked on /lora-adapters (POST and GET)
        c.request("POST", "/lora-adapters", body="[]", headers={"Origin": "https://evil.example", "Content-Type": "application/json"})
        r2 = c.getresponse(); r2.read()
        assert r2.status == 403
        c.request("GET", "/lora-adapters", headers={"Origin": "https://evil.example"})
        r3 = c.getresponse(); r3.read()
        assert r3.status == 403
        # text/plain simple CSRF blocked on /v1/chat/completions and /lora-adapters
        c.request("POST", "/v1/chat/completions", body="{}", headers={"Content-Type": "text/plain"})
        r4 = c.getresponse(); r4.read()
        assert r4.status == 415
        c.request("POST", "/lora-adapters", body="[]", headers={"Content-Type": "text/plain"})
        r5 = c.getresponse(); r5.read()
        assert r5.status == 415
        # Local GET /lora-adapters works
        c.request("GET", "/lora-adapters")
        r6 = c.getresponse(); r6.read()
        assert r6.status == 200
    finally:
        srv.shutdown()
