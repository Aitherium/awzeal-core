"""Unit tests for /v1/gpu/drain unleased TTL failsafe and fail-closed CUDA error handling."""
from __future__ import annotations

import ctypes
import http.client
import json
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

import awzeal_qwen4_v2_serve as q4_serve


class _FakeTok:
    def encode(self, text: str) -> list[int]:
        return [10, 11, 12, 13]

    def decode(self, ids: list[int]) -> str:
        table = {100: "OK", 101: "!", 2: ""}
        return "".join(table.get(i, f"<{i}>") for i in ids)


class _FakeLib:
    def __init__(self, *, prefill_rc: int = 100, decode_seq: list[int] | None = None) -> None:
        self.prefill_rc = prefill_rc
        self.decode_seq = list(decode_seq if decode_seq is not None else [2])
        self._dec_idx = 0

    def q4_slot_reset(self, handle: Any, slot: int) -> None:
        pass

    def q4_get_vram(self, free_ptr: Any, total_ptr: Any) -> None:
        ctypes.cast(free_ptr, ctypes.POINTER(ctypes.c_size_t))[0] = 2048 * 1024 * 1024
        ctypes.cast(total_ptr, ctypes.POINTER(ctypes.c_size_t))[0] = 12288 * 1024 * 1024

    def q4_prefill_chunk(
        self,
        handle: Any,
        slot: int,
        tok_arr: Any,
        start_pos: int,
        take: int,
        ple_ptr: Any,
        ple_arr: Any,
        is_last: int,
    ) -> int:
        if not is_last:
            return -1
        return self.prefill_rc

    def q4_batch_decode_sampled(
        self,
        handle: Any,
        b: int,
        c_slots: Any,
        c_toks: Any,
        c_pos: Any,
        ple_ptr: Any,
        c_ple_b: Any,
        c_temps: Any,
        c_top_ps: Any,
        c_seeds: Any,
        c_out: Any,
    ) -> int:
        for i in range(b):
            tok = self.decode_seq[min(self._dec_idx, len(self.decode_seq) - 1)]
            c_out[i] = tok
            self._dec_idx += 1
        return 0


class _FakeEngine:
    def __init__(self, *, prefill_rc: int = 100, decode_seq: list[int] | None = None) -> None:
        self.lib = _FakeLib(prefill_rc=prefill_rc, decode_seq=decode_seq)
        self.handle = ctypes.c_void_p(1)
        self.tok = _FakeTok()
        self.eos_id = 2
        self.stop_ids = {2}
        self.gguf_path = "/models/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf"
        self.mmproj_path = None
        self.mmproj_ready = False
        self.mmproj_vram_bytes = 0
        self.exp_type = 143
        self.gpu_exp_layers = 40
        self.gpu_bytes = int(8.81 * 1024**3)
        self.mtp_info = None
        self.dflash2_info = None
        self._ple_buf = b""
        self.ple_mode = "ssd-lru"
        self.ple_type = 6
        self.ple_row_bytes = 88
        self.ple_path = self.gguf_path
        self.ple_is_sidecar = False
        self.ple_ptr = ctypes.c_void_p(0)
        self.ple_n_heads = 16
        self.graph_captured = True
        self.max_ctx = 262144
        self.n_ctx_train = 1048576
        self.n_slots = 2
        self.kv_quant_str = "tq2"
        self.kv_bytes_per_page = 209920
        self.lora_supported = False
        self.logprobs_supported = False
        self.meta = {"prism.hadamard.block_size": 512, "awzeal.quant.policy": "qwen4-mote-ptq1-kl-qat"}

    def kv_stats(self) -> tuple[int, int]:
        return (0, 4096)

    def ple_rows_for_slice(self, hist: list[int], sub_ids: list[int]) -> list[int]:
        return [0] * (len(sub_ids) * self.ple_n_heads)

    def ple_rows_for_step(self, hist: list[int]) -> list[int]:
        return [0] * self.ple_n_heads

    def prepare_ple_carray(self, c_arr: Any, n: int) -> None:
        pass

    def apply_slot_lora(self, slot: int, scales: dict[int, float]) -> None:
        pass

    def resolve_request_lora(self, raw: Any) -> dict[int, float]:
        return {}

    def list_lora_adapters(self) -> list[dict[str, Any]]:
        return []


def _http_json(port: int, method: str, path: str, payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any], dict[str, str]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    body = json.dumps(payload).encode("utf-8") if payload is not None else b""
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    conn.request(method, path, body=body, headers=headers)
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8", errors="replace")
    hdrs = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, json.loads(raw), hdrs


def _start_server(
    *, prefill_rc: int = 100, decode_seq: list[int] | None = None
) -> tuple[q4_serve._ContinuousBatchScheduler, ThreadingHTTPServer, int]:
    eng = _FakeEngine(prefill_rc=prefill_rc, decode_seq=decode_seq)
    sched = q4_serve._ContinuousBatchScheduler(
        engine=eng,
        model_id="aitherzeal-35b-orchestrator",
        extra_aliases=["aitherzeal-35b"],
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), q4_serve._make_handler(sched))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return sched, srv, int(srv.server_address[1])


def _stop_server(sched: q4_serve._ContinuousBatchScheduler, srv: ThreadingHTTPServer) -> None:
    sched._stop_ev.set()
    with sched._cv:
        sched._cv.notify_all()
    srv.shutdown()
    srv.server_close()


def test_default_drain_ttl_constant_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWZEAL_DRAIN_TTL_S", raising=False)
    assert q4_serve.DEFAULT_DRAIN_TTL_S == 45.0
    assert q4_serve._resolve_drain_ttl_s() == 45.0
    monkeypatch.setenv("AWZEAL_DRAIN_TTL_S", "12.5")
    assert q4_serve._resolve_drain_ttl_s() == 12.5
    assert q4_serve._resolve_drain_ttl_s(3.0) == 3.0
    # Invalid / non-positive values fall back safely to default 45.0s
    assert q4_serve._resolve_drain_ttl_s("not-a-float") == 45.0
    assert q4_serve._resolve_drain_ttl_s(0) == 45.0
    assert q4_serve._resolve_drain_ttl_s(-5) == 45.0


def test_unleased_drain_returns_503_then_auto_expires_to_200_via_body_ttl() -> None:
    sched, srv, port = _start_server()
    try:
        code, st, _ = _http_json(port, "GET", "/v1/gpu/lease")
        assert code == 200
        assert st["draining"] is False
        assert st["leased"] is False

        # Trigger unleased drain with short explicit TTL
        code, drain_res, _ = _http_json(port, "POST", "/v1/gpu/drain", {"ttl_s": 0.15, "reason": "test-crash"})
        assert code == 200
        assert drain_res["ok"] is True
        assert drain_res["draining"] is True
        assert drain_res["leased"] is False
        assert drain_res["drain_ttl_s"] == 0.15

        # While within TTL, chat completion must return 503 gpu_leased
        code, err_body, hdrs = _http_json(
            port,
            "POST",
            "/v1/chat/completions",
            {"model": "aitherzeal-35b-orchestrator", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
        )
        assert code == 503
        assert err_body["error"]["code"] == "gpu_leased"
        assert hdrs.get("retry-after") == "5"

        # Wait past unleased drain TTL — auto-clears without any caller release!
        time.sleep(0.22)
        code, st_after, _ = _http_json(port, "GET", "/v1/gpu/lease")
        assert code == 200
        assert st_after["draining"] is False
        assert st_after["leased"] is False
        assert st_after["drain_ttl_s"] is None

        # Next chat completion succeeds with HTTP 200
        code, ok_body, _ = _http_json(
            port,
            "POST",
            "/v1/chat/completions",
            {"model": "aitherzeal-35b-orchestrator", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
        )
        assert code == 200
        assert ok_body["choices"][0]["message"]["content"] == "OK"
    finally:
        _stop_server(sched, srv)


def test_unleased_drain_respects_env_ttl_and_auto_recovers_directly_on_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWZEAL_DRAIN_TTL_S", "0.12")
    sched, srv, port = _start_server()
    try:
        # POST /v1/gpu/drain without ttl_s in JSON body uses AWZEAL_DRAIN_TTL_S
        code, drain_res, _ = _http_json(port, "POST", "/v1/gpu/drain", {})
        assert code == 200
        assert drain_res["draining"] is True
        assert drain_res["drain_ttl_s"] == 0.12

        # Immediate request gets 503
        code, err_body, _ = _http_json(
            port,
            "POST",
            "/v1/chat/completions",
            {"model": "aitherzeal-35b-orchestrator", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
        )
        assert code == 503
        assert err_body["error"]["code"] == "gpu_leased"

        # Wait past env TTL and hit /v1/chat/completions directly (without calling /v1/gpu/lease first)
        time.sleep(0.18)
        code, ok_body, _ = _http_json(
            port,
            "POST",
            "/v1/chat/completions",
            {"model": "aitherzeal-35b-orchestrator", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
        )
        assert code == 200
        assert ok_body["choices"][0]["message"]["content"] == "OK"
        assert sched._gpu_draining is False
    finally:
        _stop_server(sched, srv)


def test_explicit_gpu_lease_stays_pinned_past_drain_ttl_until_lease_expires(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWZEAL_DRAIN_TTL_S", "0.08")
    sched, srv, port = _start_server()
    try:
        code, lease_res, _ = _http_json(
            port,
            "POST",
            "/v1/gpu/lease",
            {"holder": "blender-render", "reason": "cycles-optix", "ttl_s": 60.0},
        )
        assert code == 200
        assert lease_res["leased"] is True
        assert lease_res["draining"] is True
        assert lease_res["lease"]["holder"] == "blender-render"

        # Wait well past AWZEAL_DRAIN_TTL_S (0.08s) — explicit lease MUST stay pinned!
        time.sleep(0.16)
        code, st, _ = _http_json(port, "GET", "/v1/gpu/lease")
        assert code == 200
        assert st["leased"] is True
        assert st["draining"] is True

        code, err_body, _ = _http_json(
            port,
            "POST",
            "/v1/chat/completions",
            {"model": "aitherzeal-35b-orchestrator", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
        )
        assert code == 503
        assert err_body["error"]["code"] == "gpu_leased"

        # Even if someone calls /v1/gpu/drain while leased, the explicit lease remains in control
        code, drain_during_lease, _ = _http_json(port, "POST", "/v1/gpu/drain", {"ttl_s": 0.05})
        assert code == 200
        assert drain_during_lease["leased"] is True
        time.sleep(0.10)
        code, st2, _ = _http_json(port, "GET", "/v1/gpu/lease")
        assert code == 200
        assert st2["leased"] is True
        assert st2["draining"] is True

        # Expire the explicit lease's wall-clock deadline -> automatically clears and serves 200
        with sched._lease_lock:
            assert sched._gpu_lease is not None
            sched._gpu_lease["expires_at"] = time.time() - 1.0

        code, ok_body, _ = _http_json(
            port,
            "POST",
            "/v1/chat/completions",
            {"model": "aitherzeal-35b-orchestrator", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
        )
        assert code == 200
        assert ok_body["choices"][0]["message"]["content"] == "OK"
        code, st3, _ = _http_json(port, "GET", "/v1/gpu/lease")
        assert code == 200
        assert st3["leased"] is False
        assert st3["draining"] is False
    finally:
        _stop_server(sched, srv)


def test_invalid_drain_ttl_returns_400() -> None:
    sched, srv, port = _start_server()
    try:
        code, body, _ = _http_json(port, "POST", "/v1/gpu/drain", {"ttl_s": "bogus"})
        assert code == 400
        assert "ttl_s" in body["error"]
    finally:
        _stop_server(sched, srv)


@pytest.mark.parametrize("stream", [False, True])
def test_cuda_prefill_negative_rc_fails_closed_with_503_and_degrades_health(stream: bool) -> None:
    """A faulted CUDA context (q4_prefill_chunk returning -1 on is_last=1) must NEVER return HTTP 200 empty."""
    sched, srv, port = _start_server(prefill_rc=-1)
    try:
        code, body, _ = _http_json(
            port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "aitherzeal-35b-orchestrator",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 16,
                "stream": stream,
            },
        )
        assert code == 503
        err = body.get("error")
        if isinstance(err, dict):
            assert err.get("code") == "cuda_engine_error"
            assert "CUDA prefill failed" in err.get("message", "")
        else:
            assert "CUDA prefill failed" in str(err)

        # /health must report degraded / cuda_healthy=False with HTTP 503 (fail closed)
        hcode, health, _ = _http_json(port, "GET", "/health")
        assert hcode == 503
        assert health["status"] == "degraded"
        assert health["cuda_healthy"] is False
        assert "CUDA prefill failed" in str(health["cuda_error"])

        # Subsequent request fails fast with 503 cuda_engine_error
        code2, body2, _ = _http_json(
            port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "aitherzeal-35b-orchestrator",
                "messages": [{"role": "user", "content": "hi again"}],
                "max_tokens": 16,
                "stream": stream,
            },
        )
        assert code2 == 503
        assert body2["error"]["code"] == "cuda_engine_error"
    finally:
        _stop_server(sched, srv)


def test_cuda_decode_negative_token_fails_closed_not_stop() -> None:
    """Negative token id during decode must fail closed with error, never finish_reason='stop'."""
    sched, srv, port = _start_server(prefill_rc=100, decode_seq=[-1])
    try:
        code, body, _ = _http_json(
            port,
            "POST",
            "/v1/chat/completions",
            {
                "model": "aitherzeal-35b-orchestrator",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 16,
                "stream": False,
            },
        )
        assert code == 503
        assert "invalid token id -1" in str(body["error"])
        hcode, health, _ = _http_json(port, "GET", "/health")
        assert hcode == 503
        assert health["cuda_healthy"] is False
    finally:
        _stop_server(sched, srv)
