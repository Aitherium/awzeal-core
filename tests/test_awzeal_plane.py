#!/usr/bin/env python3
"""Offline unit + in-process HTTP/SSE concurrency tests for awzeal_plane.py + awzeal_serve.staged.py."""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

_HERE = Path(__file__).resolve().parent
AWZEAL_DIR = _HERE if (_HERE / "awzeal_serve.py").is_file() or (_HERE / "awzeal_serve.staged.py").is_file() else (_HERE.parent / "python")
if str(AWZEAL_DIR) not in sys.path:
    sys.path.insert(0, str(AWZEAL_DIR))

import awzeal_plane as ap  # noqa: E402


def _load_staged_module():
    target = AWZEAL_DIR / "awzeal_serve.staged.py"
    if not target.exists():
        target = AWZEAL_DIR / "awzeal_serve.py"
    spec = importlib.util.spec_from_file_location("awzeal_serve_staged", str(target))
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules["awzeal_serve_staged"] = mod
    spec.loader.exec_module(mod)
    return mod


staged = _load_staged_module()


class _GatedFakeEngine:
    """In-process fake engine that can pause background requests while letting interactive ones fly."""

    alias = "aither-zeal-27b-5090"
    ctx = 32768
    threads = 1
    arena_used_mb = 29.3
    load_ms = 75.0
    mmproj_path = None
    mmproj_ready = False
    extra_aliases: list[str] = ["bonsai2-27b-5090"]
    vocab_size = 248320
    _cuda_lib = None
    _stop = False

    def __init__(self, model_path: str, num_slots: int = 4, reply_text: str = "OK") -> None:
        self.model_path = model_path
        self.num_slots = num_slots
        self.reply_text = reply_text
        self._edit_bank = staged.EditBank(None)
        self._world_model = staged.WorldModelEngine(None)
        self._slot_meta = {i: {"id": i, "state": "idle", "filename": None, "bytes": 0} for i in range(num_slots)}
        self.release_gate = threading.Event()
        self.release_gate.set()
        self.entered_slots: list[int] = []
        self._gate_lock = threading.Lock()
        self.hold_slots_started = threading.Event()
        self.hold_target = 0
        self._held_count = 0

    def cuda_stats(self) -> dict[str, int]:
        return {"gpu_permille": 1000, "tensors_cached": 64, "vram_weights_mb": 8100, "gpu_matmuls": 42}

    def generate_stream(
        self,
        messages,
        max_tokens=128,
        think=False,
        tools=None,
        tool_choice=None,
        slot_id=None,
        **kwargs,
    ):
        with self._gate_lock:
            if slot_id is not None:
                self.entered_slots.append(int(slot_id))
        prompt_text = " ".join(str(m.get("content") or "") for m in messages)
        if "HOLD_SLOT" in prompt_text:
            with self._gate_lock:
                self._held_count += 1
                if self.hold_target and self._held_count >= self.hold_target:
                    self.hold_slots_started.set()
            self.release_gate.wait(timeout=10.0)
        reply = self.reply_text
        toks = [reply[i : i + 6] for i in range(0, len(reply), 6)] or ["ok"]
        for idx, ch in enumerate(toks, 1):
            yield ch, 32, idx, 0.01, 0.02


class _MockUpstreamServer:
    """In-process mock OpenAI server for busy-fallback / cascade overflow tests."""

    def __init__(self, tag: str = "upstream-spark") -> None:
        self.tag = tag
        self.received: list[dict[str, Any]] = []
        parent = self

        class _H(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                if self.path == "/health":
                    body = json.dumps({"status": "ok", "tag": parent.tag}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                parent.received.append(req)
                model = req.get("model") or parent.tag
                if req.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    ev1 = {
                        "id": "up-1",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": model,
                        "choices": [{"index": 0, "delta": {"content": f"streamed-from-{parent.tag}"}, "finish_reason": None}],
                    }
                    ev2 = {
                        "id": "up-1",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    self.wfile.write(f"data: {json.dumps(ev1)}\n\ndata: {json.dumps(ev2)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                    self.wfile.flush()
                    return
                body = json.dumps({
                    "id": "up-json-1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": f"routed-to-{parent.tag}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self.port = self.srv.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


def _start_awzeal_server(engine: _GatedFakeEngine, plane: ap.AwzealControlPlane):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), staged.make_handler(engine, control_plane=plane))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


def _http_json(url: str, payload: dict | None = None, headers: dict[str, str] | None = None, timeout: float = 10.0):
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, dict(resp.headers), json.loads(resp.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# 1. Priority Parsing Tests
# ---------------------------------------------------------------------------

def test_parse_request_priority_headers_body_and_precedence():
    p0 = ap.parse_request_priority({"X-Caller-Priority": "0"}, {})
    assert p0.label == "critical" and p0.rank == 0 and p0.is_interactive

    p1 = ap.parse_request_priority({"X-Priority": "interactive"}, {})
    assert p1.label == "interactive" and p1.is_interactive

    p2 = ap.parse_request_priority({}, {"priority": "batch"})
    assert p2.label == "batch" and not p2.is_interactive

    p3 = ap.parse_request_priority({}, {"metadata": {"priority": "user", "source": "desk:awsh"}})
    assert p3.label == "user" and p3.is_interactive and p3.source == "desk:awsh"

    p4 = ap.parse_request_priority({"X-Caller-Priority": "2"}, {"priority": "critical"})
    assert p4.label == "critical" and p4.is_interactive

    p_def = ap.parse_request_priority({}, {})
    assert p_def.label == "normal" and not p_def.is_interactive


# ---------------------------------------------------------------------------
# 2. Interactive Slot Reservation Under Background Flood (<50ms proof!)
# ---------------------------------------------------------------------------

def test_background_flood_cannot_starve_reserved_interactive_slot():
    with tempfile.NamedTemporaryFile(suffix=".gguf") as tf:
        tf.write(b"GGUF" + b"\x00" * 4092)
        tf.flush()
        eng = _GatedFakeEngine(tf.name, num_slots=4, reply_text="fast-interactive-ok")
        eng.release_gate.clear()
        eng.hold_target = 3
        plane = ap.AwzealControlPlane(
            eng,
            interactive_slots=1,
            queue_timeout_s=5.0,
            nvml_reader=ap.NVMLReader(enabled=False),
        )
        srv, base = _start_awzeal_server(eng, plane)
        bg_results: list[int] = []
        bg_threads: list[threading.Thread] = []

        def _bg_worker(idx: int) -> None:
            st, _hdrs, _body = _http_json(
                f"{base}/v1/chat/completions",
                payload={"model": eng.alias, "messages": [{"role": "user", "content": f"HOLD_SLOT bg-{idx}"}], "priority": "background"},
                headers={"X-Caller-Priority": "2"},
                timeout=10.0,
            )
            bg_results.append(st)

        try:
            # Launch 5 background requests: 3 occupy general slots 0..2, 2 must queue (leaving reserved slot 3 free!)
            for i in range(5):
                th = threading.Thread(target=_bg_worker, args=(i,), daemon=True)
                th.start()
                bg_threads.append(th)

            assert eng.hold_slots_started.wait(timeout=3.0), "3 background jobs did not occupy general slots"
            # Wait briefly so the 2 extra background jobs enter the wait heap
            deadline = time.monotonic() + 2.0
            snap = {}
            while time.monotonic() < deadline:
                _, _, snap = _http_json(f"{base}/v1/scheduler/status")
                if snap["queued_total"] == 2:
                    break
                time.sleep(0.02)

            assert snap["total_slots"] == 4
            assert snap["interactive_slots"] == 1
            assert snap["active_count"] == 3
            assert snap["active_general"] == 3
            assert snap["active_interactive"] == 0
            assert snap["free_reserved_slots"] == 1
            assert snap["queued_total"] == 2
            assert snap["queued_by_priority"]["background"] == 2

            # Check /llm/queue/detail while saturated
            _, _, qd = _http_json(f"{base}/llm/queue/detail")
            assert len(qd["inflight"]) == 3
            assert len(qd["queued"]) == 2
            assert all("prompt_preview" not in x for x in qd["inflight"])

            # Now fire TWO sequential interactive requests (X-Priority: interactive and X-Caller-Priority: 0)
            # Both MUST bypass the queued background flood and complete in <50ms each!
            for hdrs in ({"X-Priority": "interactive"}, {"X-Caller-Priority": "0"}):
                t0 = time.monotonic()
                st, resp_hdrs, data = _http_json(
                    f"{base}/v1/chat/completions",
                    payload={"model": eng.alias, "messages": [{"role": "user", "content": "quick interactive query"}]},
                    headers=hdrs,
                    timeout=2.0,
                )
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                assert st == 200
                assert elapsed_ms < 50.0, f"Interactive request took {elapsed_ms:.1f}ms (expected <50ms)"
                assert resp_hdrs.get("X-Awzeal-Slot") == "3"
                assert data["choices"][0]["message"]["content"] == "fast-interactive-ok"

            # Release background jobs and ensure all 5 drain cleanly with 0 leaked slots
            eng.release_gate.set()
            for th in bg_threads:
                th.join(timeout=5.0)
            assert len(bg_results) == 5 and all(s == 200 for s in bg_results)

            _, _, final_snap = _http_json(f"{base}/v1/scheduler/status")
            assert final_snap["active_count"] == 0
            assert final_snap["queued_total"] == 0
            assert final_snap["free_slots"] == 4
        finally:
            eng.release_gate.set()
            eng._stop = True
            srv.shutdown()
            srv.server_close()


def test_priority_queue_ordering_and_503_timeout():
    sched = ap.PriorityLaneScheduler(total_slots=2, interactive_slots=1, queue_timeout_s=0.15)
    # Occupy general slot 0 and reserved slot 1
    l0 = sched.acquire("bg-hold", ap.parse_request_priority({}, {"priority": "background"}), "m")
    l1 = sched.acquire("int-hold", ap.parse_request_priority({}, {"priority": "interactive"}), "m")
    assert l0 is not None and l1 is not None

    # Queue batch, normal, and critical waiters
    order: list[str] = []
    leases: list[ap.SlotLease] = []

    def _wait(name: str, prio: str):
        ls = sched.acquire(name, ap.parse_request_priority({}, {"priority": prio}), "m", timeout_s=2.0)
        if ls is not None:
            order.append(name)
            leases.append(ls)

    t_batch = threading.Thread(target=_wait, args=("req-batch", "batch"))
    t_normal = threading.Thread(target=_wait, args=("req-normal", "normal"))
    t_crit = threading.Thread(target=_wait, args=("req-critical", "critical"))
    t_batch.start()
    time.sleep(0.02)
    t_normal.start()
    time.sleep(0.02)
    t_crit.start()
    time.sleep(0.05)

    # Releasing reserved slot 1 MUST wake req-critical ONLY (not batch or normal!)
    sched.release(l1)
    t_crit.join(timeout=1.0)
    assert order == ["req-critical"]

    # Releasing general slot 0 wakes req-normal before req-batch
    sched.release(l0)
    t_normal.join(timeout=1.0)
    assert order == ["req-critical", "req-normal"]

    # Release next slot -> req-batch wakes
    sched.release(leases[1])
    t_batch.join(timeout=1.0)
    assert order == ["req-critical", "req-normal", "req-batch"]

    # Timeout returns None when all eligible slots busy
    t_timeout = sched.acquire("req-timeout", ap.parse_request_priority({}, {"priority": "background"}), "m", timeout_s=0.05)
    assert t_timeout is None
    for ls in leases:
        sched.release(ls)


# ---------------------------------------------------------------------------
# 3. Overflow & Explicit Cascade Routing (JSON + SSE)
# ---------------------------------------------------------------------------

def test_overflow_and_explicit_cascade_routing_json_and_stream():
    fallback_srv = _MockUpstreamServer("busy-fallback-4b")
    cascade_srv = _MockUpstreamServer("deepseek-v4-flash")
    with tempfile.NamedTemporaryFile(suffix=".gguf") as tf:
        tf.write(b"GGUF" + b"\x00" * 2044)
        tf.flush()
        eng = _GatedFakeEngine(tf.name, num_slots=2, reply_text="local-reply")
        eng.release_gate.clear()
        eng.hold_target = 1
        plane = ap.AwzealControlPlane(
            eng,
            interactive_slots=1,
            queue_timeout_s=5.0,
            busy_fallback_url=fallback_srv.url,
            busy_fallback_model="bonsai-4b-5090",
            busy_wait_s=0.08,
            cascade_url=cascade_srv.url,
            cascade_model="deepseek-v4-flash",
            nvml_reader=ap.NVMLReader(enabled=False),
        )
        srv, base = _start_awzeal_server(eng, plane)
        try:
            # 1. Explicit cascade via model name (non-stream)
            st, hdrs, data = _http_json(
                f"{base}/v1/chat/completions",
                payload={"model": "deepseek-v4-flash", "messages": [{"role": "user", "content": "hard coding task"}]},
            )
            assert st == 200
            assert hdrs.get("X-Awzeal-Routed") == "deepseek-v4-flash"
            assert data["choices"][0]["message"]["content"] == "routed-to-deepseek-v4-flash"

            # 2. Explicit cascade via header (streaming SSE)
            req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({"model": eng.alias, "messages": [{"role": "user", "content": "stream cascade"}], "stream": True}).encode(),
                headers={"Content-Type": "application/json", "X-Awzeal-Cascade": "1"},
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                sse_text = resp.read().decode("utf-8")
            assert "streamed-from-deepseek-v4-flash" in sse_text
            assert "data: [DONE]" in sse_text

            # 3. Hold the single general slot (slot 0), then send a background request -> overflows to busy-fallback after 80ms!
            holder = threading.Thread(
                target=lambda: _http_json(
                    f"{base}/v1/chat/completions",
                    payload={"model": eng.alias, "messages": [{"role": "user", "content": "HOLD_SLOT 0"}], "priority": "background"},
                ),
                daemon=True,
            )
            holder.start()
            assert eng.hold_slots_started.wait(timeout=2.0)

            st, hdrs, data = _http_json(
                f"{base}/v1/chat/completions",
                payload={"model": eng.alias, "messages": [{"role": "user", "content": "bg overflow"}], "priority": "background"},
            )
            assert st == 200
            assert hdrs.get("X-Awzeal-Routed") == "bonsai-4b-5090"
            assert data["choices"][0]["message"]["content"] == "routed-to-busy-fallback-4b"
            assert fallback_srv.received[-1]["model"] == "bonsai-4b-5090"

            # 4. Backend health reports local + both mock upstreams healthy
            st, _, bh = _http_json(f"{base}/llm/backend-health")
            assert st == 200 and bh["ok"]
            assert bh["backends"]["local"]["status"] == "healthy"
            assert bh["backends"]["busy_fallback"]["status"] == "healthy"
            assert bh["backends"]["cascade"]["status"] == "healthy"

            eng.release_gate.set()
            holder.join(timeout=3.0)
        finally:
            eng.release_gate.set()
            eng._stop = True
            srv.shutdown()
            srv.server_close()
            fallback_srv.close()
            cascade_srv.close()


# ---------------------------------------------------------------------------
# 4. Compute Telemetry + Flux SSE Replay & Live Push + Zero-Secret TCB Guard
# ---------------------------------------------------------------------------

def test_compute_telemetry_and_flux_sse_replay_live_and_zero_content_leak():
    canary = "TOP_SECRET_CANARY_987654"
    tool_xml = (
        "<tool_call>\n<function=write_file>\n"
        f"<parameter=path>\nsecret.py\n</parameter>\n"
        f"<parameter=content>\nAPI_KEY = '{canary}'\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    tools = [{
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}},
        },
    }]

    with tempfile.NamedTemporaryFile(suffix=".gguf") as tf:
        tf.write(b"GGUF" + b"\x00" * 8188)
        tf.flush()
        eng = _GatedFakeEngine(tf.name, num_slots=4, reply_text=tool_xml)
        plane = ap.AwzealControlPlane(
            eng,
            interactive_slots=1,
            nvml_reader=ap.NVMLReader(enabled=False),
        )
        srv, base = _start_awzeal_server(eng, plane)
        try:
            # Fire a tool-calling request carrying the canary in prompt & tool args
            st, _, resp = _http_json(
                f"{base}/v1/chat/completions",
                payload={
                    "model": eng.alias,
                    "messages": [{"role": "user", "content": f"Write {canary} into secret.py"}],
                    "tools": tools,
                    "priority": "interactive",
                },
            )
            assert st == 200
            assert resp["choices"][0]["finish_reason"] == "tool_calls"

            # Check /v1/compute/status & /health
            st, _, comp = _http_json(f"{base}/v1/compute/status")
            assert st == 200 and comp["ok"]
            assert comp["gguf"]["bytes"] == 8192
            assert comp["slots"]["total"] == 4
            assert comp["slots"]["interactive_reserved"] == 1
            assert comp["perf"]["batch1"]["ttft_ms"]["samples"] == 1
            assert comp["perf"]["batch1"]["decode_tps"]["samples"] == 1

            st, _, health = _http_json(f"{base}/health")
            assert st == 200 and health["status"] == "ok"
            assert health["compute"]["gguf_bytes"] == 8192
            assert health["compute"]["slots_interactive_reserved"] == 1

            # Check /v1/flux/events?once=1 replay contains all lifecycle events and ZERO canary!
            with urllib.request.urlopen(f"{base}/v1/flux/events?once=1", timeout=5.0) as fresp:
                flux_raw = fresp.read().decode("utf-8")
            assert canary not in flux_raw
            ev_objs = [json.loads(ln[6:]) for ln in flux_raw.splitlines() if ln.startswith("data: ")]
            ev_types = [e["event"] for e in ev_objs]
            assert "request_start" in ev_types
            assert "slot_acquired" in ev_types
            assert "first_token" in ev_types
            assert "tool_call" in ev_types
            assert "request_done" in ev_types
            tc_ev = next(e for e in ev_objs if e["event"] == "tool_call")
            assert tc_ev["tool_name"] == "write_file"
            assert "arguments" not in tc_ev

            # Check live SSE push on /v1/flux/events with Last-Event-ID!
            last_seq = ev_objs[-1]["seq"]
            live_received: list[dict[str, Any]] = []
            live_ready = threading.Event()

            def _sse_reader():
                req = urllib.request.Request(
                    f"{base}/v1/flux/events?replay=0",
                    headers={"Last-Event-ID": str(last_seq)},
                )
                with urllib.request.urlopen(req, timeout=5.0) as r:
                    live_ready.set()
                    for raw_ln in r:
                        ln = raw_ln.decode("utf-8").strip()
                        if ln.startswith("data: "):
                            live_received.append(json.loads(ln[6:]))
                            if live_received[-1]["event"] == "request_done":
                                break

            reader_t = threading.Thread(target=_sse_reader, daemon=True)
            reader_t.start()
            assert live_ready.wait(timeout=2.0)
            time.sleep(0.05)

            # Trigger a streaming request and watch live Flux events arrive!
            req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({
                    "model": eng.alias,
                    "messages": [{"role": "user", "content": f"stream {canary}"}],
                    "tools": tools,
                    "stream": True,
                }).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=5.0) as sresp:
                _ = sresp.read()

            reader_t.join(timeout=3.0)
            live_types = [e["event"] for e in live_received]
            assert "request_start" in live_types
            assert "slot_acquired" in live_types
            assert "first_token" in live_types
            assert "tool_call" in live_types
            assert "request_done" in live_types
            assert all(e["seq"] > last_seq for e in live_received)

            # Assert ZERO canary anywhere in telemetry/scheduler/queue/flux endpoints
            for ep in ("/v1/compute/status", "/v1/scheduler/status", "/llm/queue/detail", "/llm/backend-health", "/health"):
                _, _, payload = _http_json(f"{base}{ep}")
                assert canary not in json.dumps(payload), f"Secret canary leaked in {ep}!"
        finally:
            eng._stop = True
            srv.shutdown()
            srv.server_close()


def test_503_when_saturated_without_fallback():
    with tempfile.NamedTemporaryFile(suffix=".gguf") as tf:
        tf.write(b"GGUF" + b"\x00" * 1020)
        tf.flush()
        eng = _GatedFakeEngine(tf.name, num_slots=2, reply_text="ok")
        eng.release_gate.clear()
        eng.hold_target = 1
        plane = ap.AwzealControlPlane(
            eng,
            interactive_slots=1,
            queue_timeout_s=0.1,
            nvml_reader=ap.NVMLReader(enabled=False),
        )
        srv, base = _start_awzeal_server(eng, plane)
        try:
            holder = threading.Thread(
                target=lambda: _http_json(
                    f"{base}/v1/chat/completions",
                    payload={"model": eng.alias, "messages": [{"role": "user", "content": "HOLD_SLOT"}], "priority": "background"},
                ),
                daemon=True,
            )
            holder.start()
            assert eng.hold_slots_started.wait(timeout=2.0)

            with pytest.raises(urllib.error.HTTPError) as exc_info:
                _http_json(
                    f"{base}/v1/chat/completions",
                    payload={"model": eng.alias, "messages": [{"role": "user", "content": "should 503"}], "priority": "background"},
                )
            assert exc_info.value.code == 503
            assert exc_info.value.headers.get("Retry-After") == "2"

            eng.release_gate.set()
            holder.join(timeout=3.0)
        finally:
            eng.release_gate.set()
            eng._stop = True
            srv.shutdown()
            srv.server_close()


def test_prefix_affinity_coldest_eviction_and_append_only_multiturn():
    sched = ap.PriorityLaneScheduler(total_slots=4, interactive_slots=1, queue_timeout_s=2.0)
    bg = ap.parse_request_priority({}, {"priority": "background"})
    inter = ap.parse_request_priority({"X-Priority": "interactive"}, {})

    # Session A runs Turn 1 on slot 0 and caches 500 tokens
    l_a1 = sched.acquire("a1", bg, "m", prompt_ids=list(range(1, 501)))
    assert l_a1 is not None and l_a1.slot_id == 0
    sched.update_slot_tokens(0, list(range(1, 501)))
    sched.release(l_a1)

    # Short unrelated probe arrives -> MUST take cold empty slot 1 (leaving slot 0 warm!)
    l_probe = sched.acquire("probe", bg, "m", prompt_ids=[999, 998, 997])
    assert l_probe is not None and l_probe.slot_id == 1
    sched.update_slot_tokens(1, [999, 998, 997])
    sched.release(l_probe)

    # Session A arrives for Turn 2 extending 1..500 -> 1..620 -> MUST route back to slot 0!
    l_a2 = sched.acquire("a2", bg, "m", prompt_ids=list(range(1, 621)))
    assert l_a2 is not None and l_a2.slot_id == 0
    sched.record_prefix_reuse(500)
    sched.update_slot_tokens(0, list(range(1, 621)))
    sched.release(l_a2)

    # Reserved interactive slot 3 holds a cached interactive session: background MUST NOT steal slot 3!
    sched.update_slot_tokens(3, list(range(1000, 1400)))
    l_bg_match = sched.acquire("bg-try-steal", bg, "m", prompt_ids=list(range(1000, 1450)))
    assert l_bg_match is not None and l_bg_match.slot_id < 3
    sched.release(l_bg_match)

    # Interactive request matching slot 3 DOES get slot 3 immediately!
    l_int_match = sched.acquire("int-match", inter, "m", prompt_ids=list(range(1000, 1450)))
    assert l_int_match is not None and l_int_match.slot_id == 3
    sched.release(l_int_match)

    snap = sched.snapshot()
    assert snap["counters"]["prefix_hits"] == 1
    assert snap["counters"]["prefix_saved_tokens"] == 500

    # Verify _build_chat_segments stays strictly append-only even when a mid-turn user/system nudge arrives
    tools = [{
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    }]
    t1_msgs = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Inspect cache.py"},
    ]
    t1_str = "".join(v for _, v in staged._build_chat_segments(t1_msgs, think=False, tools=tools))
    t2_msgs = t1_msgs + [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"cache.py"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "x = 1"},
    ]
    t2_str = "".join(v for _, v in staged._build_chat_segments(t2_msgs, think=False, tools=tools))
    # Exact-tail match: Turn 2 strictly starts with Turn 1's entire prompt + Turn 1's generated tool_call!
    assert t2_str.startswith(t1_str + "<tool_call>\n<function=read_file>\n<parameter=path>\ncache.py\n</parameter>\n</function>\n</tool_call>")

    # Adding a mid-turn user steering message on Turn 3 MUST NOT mutate Turn 1 or Turn 2 prefix!
    t3_msgs = t2_msgs + [
        {"role": "assistant", "content": "Got it."},
        {"role": "system", "content": "Run pytest now."},
    ]
    t3_str = "".join(v for _, v in staged._build_chat_segments(t3_msgs, think=False, tools=tools))
    assert t3_str.startswith(t2_str + "Got it.")


class _PrefixCachingFakeEngine:
    """In-process engine exercising _tokenize_chat_with_replay + exact-tail slot KV+DeltaNet caching."""

    alias = "aither-zeal-27b-5090"
    ctx = 32768
    threads = 1
    arena_used_mb = 29.3
    load_ms = 50.0
    mmproj_path = None
    mmproj_ready = False
    extra_aliases: list[str] = []
    vocab_size = 248320
    _cuda_lib = None
    _stop = False
    lib = None

    _SPECIALS = {
        "<|im_start|>": 248045,
        "<|im_end|>": 248046,
        "<tool_call>": 248058,
        "</tool_call>": 248059,
        "<tool_response>": 248066,
        "</tool_response>": 248067,
        "<think>": 248068,
        "</think>": 248069,
    }

    def __init__(self, model_path: str, replies: list[str], num_slots: int = 4) -> None:
        self.model_path = model_path
        self.num_slots = num_slots
        self._replies = list(replies)
        self._call_idx = 0
        self._edit_bank = staged.EditBank(None)
        self._world_model = staged.WorldModelEngine(None)
        self._slot_meta = {i: {"id": i, "state": "idle", "filename": None, "bytes": 0} for i in range(num_slots)}
        self._slot_cached_ids: dict[int, list[int]] = {}
        self._slot_last_reused: dict[int, int] = {}
        self._turn_replay_cache = staged._AssistantTurnReplayCache(max_entries=64)
        self.slot_reset_count = 0

    def _get_special_id(self, tok: str) -> int:
        return self._SPECIALS.get(tok, -1)

    def _tokenize_raw(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def _tokenize_generated(self, text: str) -> list[int]:
        """Tokenize generated text honoring special tokens like </think>, <tool_call>, </tool_call>."""
        out: list[int] = []
        i = 0
        n = len(text)
        specials = ("</think>", "<think>", "<tool_call>", "</tool_call>")
        while i < n:
            matched = None
            for sp in specials:
                if text.startswith(sp, i):
                    matched = sp
                    break
            if matched is not None:
                out.append(self._SPECIALS[matched])
                i += len(matched)
            else:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out

    def _build_chat_token_ids_ex(self, messages, think=False, tools=None, tool_choice=None):
        return staged._tokenize_chat_with_replay(
            messages,
            think=think,
            tools=tools,
            tool_choice=tool_choice,
            get_special_id=self._get_special_id,
            tokenize_raw=self._tokenize_raw,
            replay_cache=self._turn_replay_cache,
        )

    def record_assistant_turn_replay(self, prefix_ids, content, tool_calls, reasoning, raw_turn_ids):
        self._turn_replay_cache.record(
            prefix_ids=prefix_ids,
            content=content,
            tool_calls=tool_calls,
            reasoning=reasoning,
            raw_turn_ids=raw_turn_ids,
        )

    def slot_cached_tokens(self, slot_id: int) -> list[int]:
        return list(self._slot_cached_ids.get(slot_id) or ())

    def slot_last_reused_tokens(self, slot_id: int) -> int:
        return int(self._slot_last_reused.get(slot_id, 0))

    def generate_stream(
        self,
        messages,
        max_tokens=128,
        think=False,
        tools=None,
        tool_choice=None,
        slot_id=0,
        prompt_ids_override=None,
        **kwargs,
    ):
        sid = int(slot_id or 0)
        pids = list(prompt_ids_override) if prompt_ids_override is not None else self._build_chat_token_ids_ex(
            messages, think=think, tools=tools, tool_choice=tool_choice
        )[0]
        cached = self._slot_cached_ids.get(sid) or []
        reuse_len = 0
        if cached and len(pids) > len(cached) and pids[: len(cached)] == cached:
            reuse_len = len(cached)
        else:
            self.slot_reset_count += 1
        self._slot_last_reused[sid] = reuse_len

        reply = self._replies[min(self._call_idx, len(self._replies) - 1)]
        self._call_idx += 1
        gen_ids = self._tokenize_generated(reply)
        self._slot_cached_ids[sid] = pids + gen_ids

        n_prompt = len(pids)
        chunks = [reply[i : i + 12] for i in range(0, len(reply), 12)] or [""]
        for idx, ch in enumerate(chunks, 1):
            yield ch, n_prompt, idx, 0.01, 0.02


def test_multiturn_openai_client_stripped_reasoning_and_reordered_keys_prefix_hits():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "list_files",
                "description": "List files",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"}},
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"],
                },
            },
        },
    ]

    # Note realistic quirks: reasoning text, single newline before <tool_call>, trailing newline after </tool_call>
    replies = [
        "Let me list the workspace first.</think>\n\nInspecting files.\n<tool_call>\n<function=list_files>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>\n",
        "Now I should read cache.py from line 1.</think>\n\n<tool_call>\n<function=read_file>\n<parameter=path>\ncache.py\n</parameter>\n<parameter=start_line>\n1\n</parameter>\n</function>\n</tool_call>",
        "Found the bug, writing fixed cache.py.</think>\n\n<tool_call>\n<function=write_file>\n<parameter=path>\ncache.py\n</parameter>\n<parameter=content>\ndef add(a, b):\n    return a + b\n</parameter>\n</function>\n</tool_call>",
        "All fixed and verified.</think>\n\nFixed cache.py cleanly.",
        "Fresh response after edited history.</think>\n\nOK.",
    ]

    with tempfile.NamedTemporaryFile(suffix=".gguf") as tf:
        tf.write(b"GGUF" + b"\x00" * 1020)
        tf.flush()
        eng = _PrefixCachingFakeEngine(tf.name, replies=replies, num_slots=4)
        plane = ap.AwzealControlPlane(eng, interactive_slots=1, nvml_reader=ap.NVMLReader(enabled=False))
        srv, base = _start_awzeal_server(eng, plane)
        try:
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": "You are a coding assistant."},
                {"role": "user", "content": "Fix cache.py"},
            ]

            # Turn 1 (non-stream, enable_thinking=True)
            st, _, d1 = _http_json(
                f"{base}/v1/chat/completions",
                payload={"model": eng.alias, "messages": messages, "tools": tools, "enable_thinking": True},
            )
            assert st == 200
            assert d1["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
            assert eng.slot_reset_count == 1
            m1 = d1["choices"][0]["message"]
            assert m1["reasoning_content"] == "Let me list the workspace first."
            tc1 = m1["tool_calls"][0]
            # OpenAI client STRIPS reasoning_content when appending Turn 1!
            messages.append({"role": "assistant", "content": m1["content"], "tool_calls": [tc1]})
            messages.append({"role": "tool", "tool_call_id": tc1["id"], "name": "list_files", "content": "cache.py"})

            # Turn 2 (non-stream, stripped reasoning_content -> MUST hit prefix cache!)
            st, _, d2 = _http_json(
                f"{base}/v1/chat/completions",
                payload={"model": eng.alias, "messages": messages, "tools": tools, "enable_thinking": True},
            )
            assert st == 200
            c2 = d2["usage"]["prompt_tokens_details"]["cached_tokens"]
            assert c2 > 0, f"Expected Turn 2 prefix cache hit despite stripped reasoning, got {c2}"
            assert eng.slot_reset_count == 1
            m2 = d2["choices"][0]["message"]
            tc2 = m2["tool_calls"][0]
            # Client STRIPS reasoning_content AND REORDERS JSON argument keys!
            reordered_args = json.dumps({"start_line": 1, "path": "cache.py"})
            tc2_reordered = {**tc2, "function": {"name": tc2["function"]["name"], "arguments": reordered_args}}
            messages.append({"role": "assistant", "content": m2["content"], "tool_calls": [tc2_reordered]})
            messages.append({"role": "tool", "tool_call_id": tc2["id"], "name": "read_file", "content": "def add(a,b): return a-b"})

            # Turn 3 (STREAMING with include_usage=True, stripped reasoning + reordered JSON keys -> MUST hit!)
            req3 = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps({
                    "model": eng.alias,
                    "messages": messages,
                    "tools": tools,
                    "enable_thinking": True,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req3, timeout=5.0) as resp3:
                sse_lines = resp3.read().decode("utf-8").splitlines()
            ev3 = [json.loads(ln[6:]) for ln in sse_lines if ln.startswith("data: ") and ln != "data: [DONE]"]
            usage3 = next(e["usage"] for e in reversed(ev3) if "usage" in e)
            c3 = usage3["prompt_tokens_details"]["cached_tokens"]
            assert c3 > c2, f"Expected Turn 3 streaming prefix hit > Turn 2 ({c2}), got {c3}"
            assert eng.slot_reset_count == 1
            tc3 = next(tc for e in ev3 for tc in (e["choices"][0]["delta"].get("tool_calls") or []))
            messages.append({"role": "assistant", "content": None, "tool_calls": [{
                "id": tc3["id"],
                "type": "function",
                "function": {"name": tc3["function"]["name"], "arguments": tc3["function"]["arguments"]},
            }]})
            messages.append({"role": "tool", "tool_call_id": tc3["id"], "name": "write_file", "content": "OK"})

            # Turn 4 (non-stream, stripped reasoning -> MUST hit prefix cache!)
            st, _, d4 = _http_json(
                f"{base}/v1/chat/completions",
                payload={"model": eng.alias, "messages": messages, "tools": tools, "enable_thinking": True},
            )
            assert st == 200
            c4 = d4["usage"]["prompt_tokens_details"]["cached_tokens"]
            assert c4 > c3, f"Expected Turn 4 prefix hit > Turn 3 ({c3}), got {c4}"
            assert eng.slot_reset_count == 1

            # Verify scheduler telemetry reports prefix_hits >= 3
            _, _, sched_snap = _http_json(f"{base}/v1/scheduler/status")
            assert sched_snap["counters"]["prefix_hits"] >= 3
            assert sched_snap["counters"]["prefix_saved_tokens"] == c2 + c3 + c4

            # Fail-closed check: mutate earlier user message -> MUST miss cache and cleanly reset slot!
            mutated = [dict(m) for m in messages]
            mutated[1] = {"role": "user", "content": "Fix DIFFERENT_FILE.py"}
            st, _, d5 = _http_json(
                f"{base}/v1/chat/completions",
                payload={"model": eng.alias, "messages": mutated, "tools": tools, "enable_thinking": True},
            )
            assert st == 200
            assert d5["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
            assert eng.slot_reset_count == 2
        finally:
            eng._stop = True
            srv.shutdown()
            srv.server_close()


def test_interactive_gpu_step_and_prefill_preemption_in_real_batch_loop():
    """Directly exercises AwzealBonsaiEngine._batch_loop with mock ctypes CUDA/Bonsai hooks.

    Proves:
    1. When 3 background slots + 1 interactive slot are active, EVERY batch_step goes exclusively
       to the interactive slot (B=1) until it completes, then all 3 background slots resume
       at their exact paused positions and complete intact.
    2. When an interactive request arrives mid-background-prefill, background prefill pauses
       between 128-token chunks, interactive runs immediately, then background prefill resumes
       from its saved chunk position without resetting.
    """
    import ctypes
    import queue as _q

    EOS_ID = 248046
    step_history: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    prefill_history: list[tuple[int, int, int]] = []  # (slot, pos, cn)
    slot_resets: list[int] = []
    bg_stepped_2 = threading.Event()
    bg_prefill_chunk1 = threading.Event()
    bg_prefill_gate = threading.Event()
    bg_prefill_gate.set()

    # Per-slot remaining tokens to emit before EOS
    slot_budget: dict[int, int] = {0: 10, 1: 10, 2: 10, 3: 6}
    slot_expected_pos: dict[int, int] = {}

    class _MockLib:
        def bz_embed_ids(self, ids_ptr, n, x_out):
            return 8  # E = 8

        def bz_token_id(self, tok_b):
            if tok_b == b"<|im_end|>":
                return EOS_ID
            return -1

        def bz_piece(self, tid, buf, cap):
            ch = f"[{tid}]".encode("utf-8")
            buf.value = ch
            return len(ch)

    class _MockCudaLib:
        def awzeal_cuda_slot_reset(self, slot):
            slot_resets.append(int(slot))
            slot_expected_pos[int(slot)] = 0
            return 0

        def awzeal_cuda_slot_prefill(self, slot, x_ptr, cn, pos, want, first_id_ptr):
            s, p, c = int(slot), int(pos), int(cn)
            assert slot_expected_pos.get(s, 0) == p, f"Slot {s} prefill pos mismatch: expected {slot_expected_pos.get(s)}, got {p}"
            prefill_history.append((s, p, c))
            slot_expected_pos[s] = p + c
            if s == 0 and p == 0 and c == 256:
                bg_prefill_chunk1.set()
                bg_prefill_gate.wait(timeout=3.0)
            if want:
                first_id_ptr[0] = 100 + s
            return 0

        def awzeal_cuda_batch_step(self, x_ptr, slots_ptr, pos_ptr, B, out_ids_ptr):
            s_tup = tuple(int(slots_ptr[i]) for i in range(int(B)))
            p_tup = tuple(int(pos_ptr[i]) for i in range(int(B)))
            step_history.append((s_tup, p_tup))
            for i, s in enumerate(s_tup):
                assert slot_expected_pos[s] == p_tup[i], f"Slot {s} decode pos mismatch: {slot_expected_pos[s]} != {p_tup[i]}"
                slot_expected_pos[s] += 1
                slot_budget[s] -= 1
                out_ids_ptr[i] = EOS_ID if slot_budget[s] <= 0 else (200 + s)
            if 0 in s_tup and slot_budget[0] <= 8:
                bg_stepped_2.set()
            time.sleep(0.005)
            return 0

    eng = staged.AwzealBonsaiEngine.__new__(staged.AwzealBonsaiEngine)
    eng.alias = "aither-zeal-27b-5090"
    eng.model_path = ""
    eng.mmproj_path = None
    eng.mmproj_ready = False
    eng.ctx = 4096
    eng.num_slots = 4
    eng._stop = False
    eng._lock = threading.RLock()
    eng._slot_cache_lock = threading.Lock()
    eng._slot_cached_ids = {}
    eng._slot_last_reused = {}
    eng._eos_ids = {EOS_ID}
    eng._edit_bank = staged.EditBank(None)
    eng._piece_cache = {}
    eng.lib = _MockLib()
    eng._cuda_lib = _MockCudaLib()
    eng.interactive_preempt = True
    eng._on_bg_preempt = None

    plane = ap.AwzealControlPlane(eng, interactive_slots=1, interactive_preempt=True, nvml_reader=ap.NVMLReader(enabled=False))
    eng._start_batch_scheduler()

    def _enqueue(slot: int, n_prompt: int, is_interactive: bool, max_tokens: int = 32):
        q: _q.Queue = _q.Queue()
        done_ev = threading.Event()
        req = {
            "prompt_ids": list(range(10, 10 + n_prompt)),
            "n_prompt": n_prompt,
            "max_tokens": max_tokens,
            "stop_seqs": [],
            "q": q,
            "cancel": False,
            "assigned_slot": slot,
            "done_event": done_ev,
            "is_interactive": is_interactive,
        }
        with eng._sched_cond:
            eng._sched_pending.append(req)
            eng._sched_cond.notify()
        return q, done_ev

    def _drain(q: _q.Queue) -> list[str]:
        out: list[str] = []
        while True:
            kind, payload = q.get(timeout=5.0)
            if kind == "tok":
                out.append(payload[0])
            elif kind == "err":
                raise payload
            else:
                return out

    try:
        # Phase 1: 3 background slots active, then interactive slot 3 arrives mid-decode!
        q0, d0 = _enqueue(0, 16, is_interactive=False)
        q1, d1 = _enqueue(1, 16, is_interactive=False)
        q2, d2 = _enqueue(2, 16, is_interactive=False)
        assert bg_stepped_2.wait(timeout=3.0), "Background slots did not start stepping"

        q3, d3 = _enqueue(3, 16, is_interactive=True)
        toks3 = _drain(q3)
        assert d3.wait(timeout=3.0)
        assert len(toks3) == 6  # 1 prefill token + 5 decode steps -> EOS on step 6

        # All 3 background slots must resume and finish all 10 tokens intact!
        toks0 = _drain(q0)
        toks1 = _drain(q1)
        toks2 = _drain(q2)
        assert d0.wait(timeout=3.0) and d1.wait(timeout=3.0) and d2.wait(timeout=3.0)
        assert len(toks0) == 10 and len(toks1) == 10 and len(toks2) == 10

        # Verify EXCLUSIVITY: between first step of slot 3 and last step of slot 3, ONLY (3,) stepped!
        s3_indices = [idx for idx, (slots, _pos) in enumerate(step_history) if 3 in slots]
        assert len(s3_indices) == 6
        first_3, last_3 = s3_indices[0], s3_indices[-1]
        for idx in range(first_3, last_3 + 1):
            assert step_history[idx][0] == (3,), f"Background leaked into interactive step {idx}: {step_history[idx]}"

        # Phase 2: Chunk-level background prefill preemption (512 tokens = 2 x 256-token chunks on slot 0)
        slot_budget[0] = 3
        slot_budget[3] = 3
        prefill_history.clear()
        slot_resets.clear()
        bg_prefill_chunk1.clear()
        bg_prefill_gate.clear()

        q0b, d0b = _enqueue(0, 512, is_interactive=False)
        assert bg_prefill_chunk1.wait(timeout=3.0), "Background chunk 1 did not run"
        # Inject interactive slot 3 while background slot 0 is paused right after chunk 1 (pos=256)
        q3b, d3b = _enqueue(3, 32, is_interactive=True)
        bg_prefill_gate.set()

        toks3b = _drain(q3b)
        assert d3b.wait(timeout=3.0) and len(toks3b) == 3
        toks0b = _drain(q0b)
        assert d0b.wait(timeout=3.0) and len(toks0b) == 3

        # Verify slot 3 prefill happened AFTER slot 0 chunk 1 (0, 0, 256) and BEFORE slot 0 chunk 2 (0, 256, 256)!
        idx_s0_c1 = prefill_history.index((0, 0, 256))
        idx_s3 = prefill_history.index((3, 0, 32))
        idx_s0_c2 = prefill_history.index((0, 256, 256))
        assert idx_s0_c1 < idx_s3 < idx_s0_c2, f"Expected chunk-level prefill preemption order, got {prefill_history}"
        # Slot 0 was only reset ONCE (resumed seamlessly from pos=256 without reset!)
        assert slot_resets.count(0) == 1

        st = plane.scheduler_status()
        assert st["interactive_preempt"] is True
        assert st["counters"]["interactive_exclusive_steps"] >= 6
        assert st["counters"]["preempted_bg_steps"] >= 18
        assert st["counters"]["preempted_bg_prefills"] >= 1
        flux_types = [e["event"] for e in plane.flux.recent(64)]
        assert "bg_preempted" in flux_types
    finally:
        eng._stop = True
        with eng._sched_cond:
            eng._sched_cond.notify_all()
        eng._sched_thread.join(timeout=2.0)


def test_paused_background_disconnect_and_max_slot_age_reaper():
    """Proves paused/preempted background slots are reaped cleanly on client disconnect OR max_slot_age_s,
    returning slots to free_slots without disrupting active interactive slots!"""
    import ctypes
    import queue as _q

    EOS_ID = 248046
    bg_started = threading.Event()
    inter_started = threading.Event()
    inter_gate = threading.Event()
    slot_budget = {0: 500, 1: 500, 2: 500, 3: 10}
    inter_slot_id: list[int] = []

    class _MockLib:
        def bz_embed_ids(self, ids_ptr, n, x_out):
            return 8

        def bz_token_id(self, tok_b):
            return EOS_ID if tok_b == b"<|im_end|>" else 100

        def bz_piece(self, tid, buf, cap):
            b = f"t{tid}".encode()
            ctypes.memmove(buf, b, len(b))
            return len(b)

    class _MockCudaLib:
        def awzeal_cuda_slot_reset(self, slot):
            return 0

        def awzeal_cuda_slot_prefill(self, slot, x_ptr, cn, pos, want, first_id_ptr):
            if want:
                first_id_ptr[0] = 200 + int(slot)
            return 0

        def awzeal_cuda_batch_step(self, x_ptr, slots_ptr, pos_ptr, B, out_ids_ptr):
            s_tup = tuple(int(slots_ptr[i]) for i in range(int(B)))
            for i, s in enumerate(s_tup):
                if s in (0, 1):
                    bg_started.set()
                if inter_slot_id and s == inter_slot_id[0]:
                    inter_started.set()
                    # Hold interactive briefly so bg slots stay paused while we test disconnect + max_age
                    inter_gate.wait(timeout=2.0)
                slot_budget[s] -= 1
                out_ids_ptr[i] = EOS_ID if slot_budget[s] <= 0 else (200 + s)
            time.sleep(0.01)
            return 0

    eng = staged.AwzealBonsaiEngine.__new__(staged.AwzealBonsaiEngine)
    eng.alias = "aither-zeal-27b-5090"
    eng.model_path = ""
    eng.mmproj_path = None
    eng.mmproj_ready = False
    eng.ctx = 4096
    eng.num_slots = 4
    eng._stop = False
    eng._lock = threading.RLock()
    eng._slot_cache_lock = threading.Lock()
    eng._slot_cached_ids = {}
    eng._slot_last_reused = {}
    eng._eos_ids = {EOS_ID}
    eng._edit_bank = staged.EditBank(None)
    eng._piece_cache = {}
    eng.lib = _MockLib()
    eng._cuda_lib = _MockCudaLib()
    eng.interactive_preempt = True
    eng._on_bg_preempt = None
    eng._on_slot_reaped = None
    eng.max_slot_age_s = 600.0

    plane = ap.AwzealControlPlane(
        eng,
        interactive_slots=1,
        interactive_preempt=True,
        max_slot_age_s=600.0,
        nvml_reader=ap.NVMLReader(enabled=False),
    )
    eng._start_batch_scheduler()

    bg0_disconnected = threading.Event()
    p_bg = ap.parse_request_priority({"X-Priority": "background"}, {})
    p_inter = ap.parse_request_priority({"X-Priority": "interactive"}, {})

    lease0 = plane.scheduler.acquire("req-bg-0", p_bg, eng.alias, timeout_s=1.0)
    lease1 = plane.scheduler.acquire("req-bg-1", p_bg, eng.alias, timeout_s=1.0)
    assert lease0 is not None and lease1 is not None

    def _run_req(lease, is_interactive: bool, cancel_check=None, max_age=None, out_box=None):
        q: _q.Queue = _q.Queue()
        done_ev = threading.Event()
        req = {
            "prompt_ids": list(range(10, 26)),
            "n_prompt": 16,
            "max_tokens": 500,
            "stop_seqs": [],
            "q": q,
            "cancel": False,
            "assigned_slot": lease.slot_id,
            "done_event": done_ev,
            "is_interactive": is_interactive,
            "created_at": time.monotonic(),
            "cancel_check": cancel_check,
            "max_slot_age_s": max_age,
        }
        with eng._sched_cond:
            eng._sched_pending.append(req)
            eng._sched_cond.notify()
        toks = []
        err = None
        try:
            while True:
                kind, payload = q.get(timeout=5.0)
                if kind == "tok":
                    toks.append(payload[0])
                elif kind == "err":
                    err = payload
                    break
                else:
                    break
        finally:
            req["cancel"] = True
            with eng._sched_cond:
                eng._sched_cond.notify()
            done_ev.wait(timeout=3.0)
            plane.scheduler.release(lease)
            if out_box is not None:
                out_box["toks"] = toks
                out_box["err"] = err

    box0: dict[str, Any] = {}
    box1: dict[str, Any] = {}
    box3: dict[str, Any] = {}
    try:
        # Start 2 long background requests: slot 0 will disconnect while paused; slot 1 has tiny max_slot_age_s=0.35s
        t0 = threading.Thread(target=_run_req, args=(lease0, False, bg0_disconnected.is_set, 600.0, box0), daemon=True)
        t1 = threading.Thread(target=_run_req, args=(lease1, False, None, 0.35, box1), daemon=True)
        t0.start()
        t1.start()
        assert bg_started.wait(timeout=3.0)

        # Start interactive request — pauses BOTH background slots!
        lease3 = plane.scheduler.acquire("req-inter-3", p_inter, eng.alias, timeout_s=1.0)
        assert lease3 is not None
        inter_slot_id.append(lease3.slot_id)
        slot_budget[lease3.slot_id] = 10
        t3 = threading.Thread(target=_run_req, args=(lease3, True, None, 600.0, box3), daemon=True)
        t3.start()
        assert inter_started.wait(timeout=3.0)

        # Simulate bg0 client disconnecting while paused behind interactive slot 3, and wait for bg1 max_slot_age_s!
        bg0_disconnected.set()
        inter_gate.set()

        t0.join(timeout=4.0)
        t1.join(timeout=4.0)
        t3.join(timeout=4.0)
        assert not t0.is_alive() and not t1.is_alive() and not t3.is_alive()

        # Interactive completed cleanly with all 10 tokens uninterrupted!
        assert box3["err"] is None and len(box3["toks"]) == 10
        # bg1 was reaped with TimeoutError due to max_slot_age_s!
        assert isinstance(box1["err"], TimeoutError)

        st = plane.scheduler_status()
        assert st["active_count"] == 0, f"Zombie slot leaked: {st}"
        assert st["free_slots"] == 4
        assert st["counters"]["disconnected_slots"] >= 1
        assert st["counters"]["reaped_slots"] >= 1
        reap_evs = [e for e in plane.flux.recent(64) if e["event"] == "slot_reaped"]
        reap_reasons = {e.get("reason") for e in reap_evs}
        assert "client_disconnected" in reap_reasons
        assert "max_age" in reap_reasons
    finally:
        inter_gate.set()
        eng._stop = True
        with eng._sched_cond:
            eng._sched_cond.notify_all()
        eng._sched_thread.join(timeout=2.0)


def test_http_aborted_background_client_releases_slot_immediately():
    """End-to-end HTTP test: abruptly closing a raw TCP socket mid-generation reaps the slot to free_slots=4."""
    import socket

    with tempfile.NamedTemporaryFile(suffix=".gguf") as tf:
        tf.write(b"GGUF" + b"\x00" * 1020)
        tf.flush()

        class _SlowStreamEngine(_GatedFakeEngine):
            def __init__(self, model_path: str, num_slots: int = 4):
                super().__init__(model_path, num_slots=num_slots)
                self.started = threading.Event()

            def generate_stream(self, messages, max_tokens=128, slot_id=None, cancel_check=None, **kwargs):
                self.started.set()
                for i in range(200):
                    if cancel_check is not None and cancel_check():
                        return
                    yield f"tok{i} ", 16, i + 1, 0.01, 0.01 * (i + 1)
                    time.sleep(0.05)

        eng = _SlowStreamEngine(tf.name, num_slots=4)
        plane = ap.AwzealControlPlane(eng, interactive_slots=1, max_slot_age_s=60.0, nvml_reader=ap.NVMLReader(enabled=False))
        srv, base = _start_awzeal_server(eng, plane)
        try:
            host, port = srv.server_address
            body = json.dumps({
                "model": eng.alias,
                "messages": [{"role": "user", "content": "long bg generation"}],
                "max_tokens": 200,
                "stream": False,
                "priority": "background",
            }).encode("utf-8")
            raw_req = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: {host}:{port}\r\n"
                f"Content-Type: application/json\r\n"
                f"X-Priority: background\r\n"
                f"Content-Length: {len(body)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("utf-8") + body

            sock = socket.create_connection((host, port), timeout=3.0)
            sock.sendall(raw_req)
            assert eng.started.wait(timeout=3.0), "Request did not enter engine"
            _, _, st_during = _http_json(f"{base}/v1/scheduler/status")
            assert st_during["active_count"] == 1

            # Abruptly close client TCP socket mid-non-streaming generation!
            sock.close()

            deadline = time.monotonic() + 3.0
            st_after = {}
            while time.monotonic() < deadline:
                _, _, st_after = _http_json(f"{base}/v1/scheduler/status")
                if st_after["active_count"] == 0:
                    break
                time.sleep(0.05)
            assert st_after["active_count"] == 0, f"Slot stuck after TCP client close: {st_after}"
            assert st_after["free_slots"] == 4
        finally:
            eng._stop = True
            srv.shutdown()
            srv.server_close()


def test_reasoning_budget_force_closes_think_and_gpu_sampling_hook():
    """Proves _batch_loop invokes awzeal_cuda_sample_logits for non-greedy/penalized requests,
    skips it for greedy fast-path, and force-closes </think> right at reasoning_budget tokens."""
    import ctypes
    import queue as _q

    EOS_ID = 248046
    THINK_END_ID = 248069
    NL_ID = 198
    NL2_ID = 271
    sample_calls: list[tuple[float, int, float, float, float, float, int]] = []

    class _MockLib:
        def bz_embed_ids(self, ids_ptr, n, x_out):
            return 8

        def bz_token_id(self, tok_b):
            if tok_b == b"<|im_end|>":
                return EOS_ID
            if tok_b == b"</think>":
                return THINK_END_ID
            return -1

        def bz_tokenize(self, text_b, n_bytes, out_ids, cap):
            if text_b == b"\n":
                out_ids[0] = NL_ID
                return 1
            if text_b == b"\n\n":
                out_ids[0] = NL2_ID
                return 1
            return 0

        def bz_piece(self, tid, buf, cap):
            m = {
                THINK_END_ID: b"</think>",
                NL_ID: b"\n",
                NL2_ID: b"\n\n",
                301: b"thought ",
                302: b"ANSWER",
            }
            b = m.get(int(tid), b"x")
            ctypes.memmove(buf, b, len(b))
            return len(b)

    step_counter = {"n": 0}

    class _MockCudaLib:
        def awzeal_cuda_slot_reset(self, slot):
            return 0

        def awzeal_cuda_slot_prefill(self, slot, x_ptr, cn, pos, want, first_id_ptr):
            if want:
                first_id_ptr[0] = 301
            return 0

        def awzeal_cuda_batch_step(self, x_ptr, slots_ptr, pos_ptr, B, out_ids_ptr):
            step_counter["n"] += 1
            for i in range(int(B)):
                # Model tries to keep thinking (301) until </think> was forced, then emits ANSWER (302) -> EOS
                out_ids_ptr[i] = 301 if step_counter["n"] <= 6 else (302 if step_counter["n"] == 7 else EOS_ID)
            return 0

        def awzeal_cuda_sample_logits(
            self, row_idx, temp, top_k, top_p, min_p, rep_pen, pres_pen, rec_ptr, n_rec, seed, out_ptr
        ):
            sample_calls.append((
                round(float(temp.value), 3),
                int(top_k.value),
                round(float(top_p.value), 3),
                round(float(min_p.value), 3),
                round(float(rep_pen.value), 3),
                round(float(pres_pen.value), 3),
                int(n_rec.value),
            ))
            out_ptr._obj.value = 301 if step_counter["n"] <= 6 else (302 if step_counter["n"] == 7 else EOS_ID)
            return 0

    eng = staged.AwzealBonsaiEngine.__new__(staged.AwzealBonsaiEngine)
    eng.alias = "aither-zeal-27b-5090"
    eng.model_path = ""
    eng.mmproj_path = None
    eng.mmproj_ready = False
    eng.ctx = 4096
    eng.num_slots = 4
    eng._stop = False
    eng._lock = threading.RLock()
    eng._slot_cache_lock = threading.Lock()
    eng._slot_cached_ids = {}
    eng._slot_last_reused = {}
    eng._eos_ids = {EOS_ID}
    eng._edit_bank = staged.EditBank(None)
    eng._piece_cache = {}
    eng.lib = _MockLib()
    eng._cuda_lib = _MockCudaLib()
    eng._batch_ready = True
    eng.draft_url = ""
    eng.interactive_preempt = True
    eng._on_bg_preempt = None
    eng._on_slot_reaped = None
    eng.max_slot_age_s = 600.0
    eng._start_batch_scheduler()

    try:
        chunks = []
        for ch, *_ in eng.generate_stream(
            [{"role": "user", "content": "Solve"}],
            max_tokens=32,
            think=True,
            temperature=0.6,
            top_k=20,
            top_p=0.95,
            min_p=0.05,
            repeat_penalty=1.1,
            presence_penalty=1.0,
            reasoning_budget=3,
            prompt_ids_override=[10, 11, 12],
            slot_id=0,
            is_interactive=True,
        ):
            chunks.append(ch)
        full = "".join(chunks)
        assert "</think>\n\n" in full, f"Expected forced </think> close, got {full!r}"
        reasoning, visible = staged._split_thinking(full, started_in_think=True)
        assert "thought" in reasoning
        assert "ANSWER" in visible, f"Expected visible ANSWER after budget close, got {visible!r}"
        assert len(sample_calls) >= 3
        assert sample_calls[0][:6] == (0.6, 20, 0.95, 0.05, 1.1, 1.0)

        # Verify greedy fast-path (temp=0, rep_pen=1.0, pres_pen=0.0) skips awzeal_cuda_sample_logits completely!
        prev_n = len(sample_calls)
        step_counter["n"] = 6
        greedy_chunks = [
            ch
            for ch, *_ in eng.generate_stream(
                [{"role": "user", "content": "Greedy"}],
                max_tokens=8,
                think=False,
                temperature=0.0,
                prompt_ids_override=[10, 11, 12],
                slot_id=0,
                is_interactive=True,
            )
        ]
        assert "".join(greedy_chunks)
        assert len(sample_calls) == prev_n, "Greedy fast-path should not call awzeal_cuda_sample_logits"
    finally:
        eng._stop = True
        with eng._sched_cond:
            eng._sched_cond.notify_all()
        eng._sched_thread.join(timeout=2.0)


def test_interactive_never_silently_downgrades_to_busy_fallback():
    """Interactive requests wait on full queue_timeout_s and NEVER downgrade to bonsai-4b busy_fallback."""
    router = ap.UpstreamRouter(
        busy_fallback_url="http://bonsai4b:8097/v1",
        busy_fallback_model="bonsai-4b",
        busy_wait_s=3.0,
    )
    # Background uses fast 3.0s wait + overflows to bonsai-4b
    assert router.acquire_wait_budget(60.0, is_interactive=False) == 3.0
    ov_bg = router.select_overflow_target("aither-zeal-27b-5090", is_interactive=False)
    assert ov_bg == ("http://bonsai4b:8097/v1", "bonsai-4b", "busy_fallback")

    # Interactive uses full 60.0s queue budget and NEVER downgrades to bonsai-4b!
    assert router.acquire_wait_budget(60.0, is_interactive=True) == 60.0
    assert router.select_overflow_target("aither-zeal-27b-5090", is_interactive=True) is None


def test_busy_no_think_shedding_keeps_27b_and_preserves_interactive_budget():
    """Under queue pressure with NO bonsai-4b fallback, non-interactive thinking requests shed thinking
    (enable_thinking=False, reasoning_budget=0, X-Awzeal-Shed: no-think, busy_no_think_shed += 1)
    while staying on 27B, and interactive requests keep their full thinking + reasoning_budget!"""
    with tempfile.NamedTemporaryFile(suffix=".gguf") as tf:
        tf.write(b"GGUF" + b"\x00" * 1020)
        tf.flush()

        seen_calls: list[dict[str, Any]] = []
        hold_gate = threading.Event()
        holder_entered = threading.Event()

        class _RecordingEngine(_GatedFakeEngine):
            def generate_stream(
                self,
                messages,
                max_tokens=128,
                think=False,
                reasoning_budget=0,
                is_interactive=False,
                slot_id=None,
                **kwargs,
            ):
                content = str(messages[-1].get("content") or "")
                seen_calls.append({
                    "content": content,
                    "think": bool(think),
                    "reasoning_budget": int(reasoning_budget or 0),
                    "is_interactive": bool(is_interactive),
                    "slot_id": slot_id,
                })
                if content == "HOLD_GENERAL":
                    holder_entered.set()
                    hold_gate.wait(timeout=5.0)
                yield "OK_27B", 16, 4, 0.01, 0.01

        # 2 slots total: 1 general (slot 0) + 1 reserved interactive (slot 1), NO busy_fallback_url!
        eng = _RecordingEngine(tf.name, num_slots=2)
        plane = ap.AwzealControlPlane(
            eng,
            interactive_slots=1,
            busy_no_think=True,
            busy_fallback_url="",
            nvml_reader=ap.NVMLReader(enabled=False),
        )
        srv, base = _start_awzeal_server(eng, plane)
        try:
            # 1. Idle background request keeps thinking when general slot is free
            st0, hdrs0, d0 = _http_json(
                f"{base}/v1/chat/completions",
                payload={
                    "model": eng.alias,
                    "messages": [{"role": "user", "content": "IDLE_BG"}],
                    "enable_thinking": True,
                    "reasoning_budget": 1024,
                    "priority": "background",
                },
            )
            assert st0 == 200
            assert hdrs0.get("X-Awzeal-Shed") is None
            assert hdrs0.get("X-Awzeal-Routed") is None
            idle_rec = next(c for c in seen_calls if c["content"] == "IDLE_BG")
            assert idle_rec["think"] is True and idle_rec["reasoning_budget"] == 1024

            # 2. Occupy the sole general slot (slot 0) so general pool is saturated!
            holder_box: dict[str, Any] = {}

            def _hold():
                holder_box["res"] = _http_json(
                    f"{base}/v1/chat/completions",
                    payload={
                        "model": eng.alias,
                        "messages": [{"role": "user", "content": "HOLD_GENERAL"}],
                        "priority": "background",
                    },
                )

            th_hold = threading.Thread(target=_hold, daemon=True)
            th_hold.start()
            assert holder_entered.wait(timeout=3.0)

            # 3. Interactive request arrives while general slot 0 is busy -> lands on reserved slot 1
            #    and MUST preserve enable_thinking=True + reasoning_budget=2048 (ZERO shed)!
            st_i, hdrs_i, _ = _http_json(
                f"{base}/v1/chat/completions",
                payload={
                    "model": eng.alias,
                    "messages": [{"role": "user", "content": "INTERACTIVE_KEEP"}],
                    "enable_thinking": True,
                    "reasoning_budget": 2048,
                    "priority": "interactive",
                },
                headers={"X-Priority": "interactive"},
            )
            assert st_i == 200
            assert hdrs_i.get("X-Awzeal-Slot") == "1"
            assert hdrs_i.get("X-Awzeal-Shed") is None
            inter_rec = next(c for c in seen_calls if c["content"] == "INTERACTIVE_KEEP")
            assert inter_rec["think"] is True and inter_rec["reasoning_budget"] == 2048

            # 4. Non-interactive request arrives under general-slot saturation -> waits cleanly for 27B
            #    (NO 4B downgrade!) and SHEDS thinking (think=False, reasoning_budget=0, X-Awzeal-Shed: no-think)!
            bg_box: dict[str, Any] = {}

            def _queued_bg():
                bg_box["res"] = _http_json(
                    f"{base}/v1/chat/completions",
                    payload={
                        "model": eng.alias,
                        "messages": [{"role": "user", "content": "BUSY_BG_SHED"}],
                        "enable_thinking": True,
                        "reasoning_budget": 1024,
                        "priority": "background",
                    },
                )

            th_bg = threading.Thread(target=_queued_bg, daemon=True)
            th_bg.start()
            time.sleep(0.15)
            hold_gate.set()
            th_hold.join(timeout=3.0)
            th_bg.join(timeout=3.0)

            st_b, hdrs_b, d_b = bg_box["res"]
            assert st_b == 200
            assert hdrs_b.get("X-Awzeal-Routed") is None
            assert hdrs_b.get("X-Awzeal-Shed") == "no-think"
            assert d_b["choices"][0]["message"]["content"] == "OK_27B"
            bg_rec = next(c for c in seen_calls if c["content"] == "BUSY_BG_SHED")
            assert bg_rec["think"] is False and bg_rec["reasoning_budget"] == 0

            # 5. Scheduler status + Flux event metadata confirm busy_no_think_shed == 1 & think_shed event
            _, _, sched_st = _http_json(f"{base}/v1/scheduler/status")
            assert sched_st["busy_no_think"] is True
            assert sched_st["counters"]["busy_no_think_shed"] == 1
            assert sched_st["counters"]["overflowed"] == 0
            shed_evs = [e for e in plane.flux.recent(64) if e["event"] == "think_shed"]
            assert len(shed_evs) == 1 and shed_evs[0]["shed"] == "no-think"
        finally:
            hold_gate.set()
            eng._stop = True
            srv.shutdown()
            srv.server_close()




