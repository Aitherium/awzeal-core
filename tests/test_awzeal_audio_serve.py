#!/usr/bin/env python3
"""Offline unit + in-process HTTP/SSE tests for Plane 1 Audio Endpoints in awzeal_serve.py & awzeal_plane.py.

Tests:
- GET /v1/audio/status
- POST /v1/audio/transcriptions (multipart/form-data + JSON audio_base64)
- POST /v1/audio/phonemes/timeline
- POST /v1/audio/phonemes/verify (with & without check_digits Whisper transcriber)
- GET /v1/compute/status (`modalities.audio` + `audio` telemetry block), /v1/models, /props
- Graceful 503 when unconfigured & zero regression on chat completions
- Strict metadata-only Flux SSE privacy (`audio.transcribe`, `audio.phoneme_verify`)
- Serialization & interactive priority isolation from Bonsai chat slot locks
- CLI flags + env defaults + graceful startup when optional models are absent
"""
from __future__ import annotations

import base64
import io
import json
import os
import struct
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

AWZEAL_DIR = Path(__file__).resolve().parent
if str(AWZEAL_DIR) not in sys.path:
    sys.path.insert(0, str(AWZEAL_DIR))

import awzeal_plane as ap  # noqa: E402
import awzeal_serve as srv_mod  # noqa: E402


def _make_wav_bytes(duration_s: float = 0.25, sample_rate: int = 16000) -> bytes:
    n = max(1, int(sample_rate * duration_s))
    pcm = struct.pack(f"<{n}h", *((i * 37) % 10000 - 5000 for i in range(n)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def _build_multipart(fields: dict[str, str], files: dict[str, tuple[str, bytes]]) -> tuple[str, bytes]:
    boundary = "----AwzealAudioTestBoundary7MA4YWxkTrZu0gW"
    parts: list[bytes] = []
    for k, v in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
            f"{v}\r\n".encode("utf-8")
        )
    for k, (fname, data) in files.items():
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{k}"; filename="{fname}"\r\n'
                f"Content-Type: audio/wav\r\n\r\n"
            ).encode("utf-8")
            + data
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return f"multipart/form-data; boundary={boundary}", b"".join(parts)


def _http_req(
    url: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read()


def _http_json(
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    hdrs = dict(headers or {})
    body = None
    method = "GET"
    if payload is not None:
        method = "POST"
        body = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    code, rh, raw = _http_req(url, method=method, body=body, headers=hdrs, timeout=timeout)
    return code, rh, json.loads(raw.decode("utf-8"))


class _FakeBonsaiEngine:
    """Minimal in-process Bonsai engine stub for HTTP plane & audio tests."""

    alias = "aither-zeal-27b-5090"
    ctx = 32768
    threads = 1
    arena_used_mb = 29.3
    load_ms = 50.0
    mmproj_path = None
    mmproj_ready = False
    extra_aliases: list[str] = ["bonsai2-27b-5090"]
    compat_aliases: list[str] = []
    vocab_size = 248320
    _cuda_lib = None
    _stop = False

    def __init__(self, model_path: str, num_slots: int = 2) -> None:
        self.model_path = model_path
        self.num_slots = num_slots
        self._edit_bank = srv_mod.EditBank(None)
        self._world_model = srv_mod.WorldModelEngine(None)
        self._embed_engine = None
        self._whisper_engine: Any = None
        self._phoneme_engine: Any = None
        self._slot_meta = {i: {"id": i, "state": "idle", "filename": None, "bytes": 0} for i in range(num_slots)}
        self.hold_gate = threading.Event()
        self.hold_gate.set()
        self.held_started = threading.Event()
        self._held_lock = threading.Lock()
        self._held_count = 0
        self.hold_target = 0

    def cuda_stats(self) -> dict[str, int]:
        return {"gpu_permille": 1000, "tensors_cached": 64, "vram_weights_mb": 8100, "gpu_matmuls": 1}

    def generate_stream(self, messages, max_tokens=64, think=False, slot_id=None, **kwargs):
        txt = " ".join(str(m.get("content") or "") for m in messages)
        if "HOLD_SLOT" in txt:
            with self._held_lock:
                self._held_count += 1
                if self.hold_target and self._held_count >= self.hold_target:
                    self.held_started.set()
            self.hold_gate.wait(timeout=10.0)
        yield "pong", 16, 1, 0.005, 0.01


class _FakeWhisperEngine:
    """Stub matching AwzealAudioEngine interface."""

    def __init__(self, text: str = "port 8443 is ready", configured: bool = True, ready: bool = True) -> None:
        self.text = text
        self.configured = configured
        self.ready = ready
        self.calls: list[dict[str, Any]] = []
        self.gate: threading.Event | None = None
        self.started: threading.Event | None = None
        self.order: list[str] = []
        self._lock = threading.Lock()

    def status(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "configured": self.configured,
            "model": srv_mod.WHISPER_PRIMARY_MODEL,
            "aliases": list(srv_mod.WHISPER_COMPAT_ALIASES),
            "weights": "ggml-large-v3-turbo-q8_0.bin",
            "vram_mb": 812.5 if self.ready else 0.0,
            "load_ms": 145.0,
            "idle_evict_s": 300.0,
            "evict_count": 0,
        }

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        language: str = "en",
        task: str = "transcribe",
        max_tokens: int = 224,
        model: str = srv_mod.WHISPER_PRIMARY_MODEL,
        scheduler: Any = None,
        lane: int = 0,
    ) -> dict[str, Any]:
        if scheduler is not None:
            ok, _ = scheduler.acquire(lane)
            if not ok:
                raise TimeoutError("audio microscheduler queue timeout")
        try:
            with self._lock:
                self.calls.append({
                    "len": len(audio_bytes),
                    "language": language,
                    "max_tokens": max_tokens,
                    "model": model,
                    "had_scheduler": scheduler is not None,
                    "lane": lane,
                })
                self.order.append(f"lane={lane}")
            if self.started is not None:
                self.started.set()
            if self.gate is not None:
                self.gate.wait(timeout=10.0)
            return {
                "text": self.text,
                "language": language,
                "duration": 0.25,
                "model": model,
                "tokens": [1, 2, 3],
                "timings": {"mel_ms": 1.2, "encode_ms": 8.5, "decode_ms": 4.1, "total_ms": 13.8, "vram_mb": 812.5},
            }
        finally:
            if scheduler is not None:
                scheduler.release()


class _FakePhonemeEngine:
    """Stub matching PhonemeEngine contract from awzeal_phoneme_engine.py."""

    def __init__(self, *, ready: bool = True, loaded: bool = True) -> None:
        self._ready = ready
        self._loaded = loaded
        self.timeline_calls: list[dict[str, Any]] = []
        self.verify_calls: list[dict[str, Any]] = []
        self.infer_count = 0
        self.gate: threading.Event | None = None
        self.started: threading.Event | None = None
        self.order: list[str] = []
        self._lock = threading.Lock()

    def status(self) -> dict[str, Any]:
        return {
            "ready": self._ready,
            "loaded": self._loaded,
            "model_path": "/srv/aither-models/phoneme-ear/wav2vec2-espeak-q8_0.gguf",
            "vram_bytes": 356 * 1024 * 1024 if self._loaded else 0,
            "infer_count": self.infer_count,
            "last_ms": 18.4 if self.infer_count else None,
            "p50_ms": 18.4 if self.infer_count else None,
        }

    def load(self) -> None:
        self._loaded = True

    def unload(self) -> None:
        self._loaded = False

    def close(self) -> None:
        self._loaded = False

    def timeline(self, audio_bytes: bytes, filename: str = "audio.wav") -> dict[str, Any]:
        with self._lock:
            self.infer_count += 1
            self.timeline_calls.append({"len": len(audio_bytes), "filename": filename})
            self.order.append(filename)
        if self.started is not None:
            self.started.set()
        if self.gate is not None:
            self.gate.wait(timeout=10.0)
        return {
            "success": True,
            "model": srv_mod.PHONEME_PRIMARY_MODEL,
            "frame_s": 0.02,
            "duration_seconds": 0.25,
            "phones": [
                {"phone": "eɪ", "t0": 0.02, "t1": 0.08},
                {"phone": "θ", "t0": 0.08, "t1": 0.14},
                {"phone": "ɚ", "t0": 0.14, "t1": 0.22},
            ],
            "latency_ms": 18.2,
            "backend": "awzeal_cuda",
        }

    def verify(
        self,
        audio_bytes: bytes,
        expected_text: str,
        *,
        engine: str = "",
        filename: str = "audio.wav",
        transcriber: Any = None,
    ) -> dict[str, Any]:
        with self._lock:
            self.infer_count += 1
            self.verify_calls.append({
                "len": len(audio_bytes),
                "expected_text": expected_text,
                "engine": engine,
                "filename": filename,
                "has_transcriber": transcriber is not None,
            })
            self.order.append(filename)
        if self.started is not None:
            self.started.set()
        if self.gate is not None:
            self.gate.wait(timeout=10.0)
        heard_text = ""
        digit_mismatches: list[dict[str, Any]] = []
        if transcriber is not None:
            heard_text = transcriber(audio_bytes)
            if "8443" in expected_text and "8443" not in heard_text:
                digit_mismatches.append({"expected": "8443", "heard": heard_text})
        passed = len(digit_mismatches) == 0 and ("BAD_BRAND" not in expected_text)
        failed_tokens = [] if passed else [{"token": "BAD_BRAND", "kind": "phoneme", "reason": "mismatch"}]
        return {
            "passed": passed,
            "measured": True,
            "mode": "verify",
            "attempts": 1,
            "latency_ms": 19.1,
            "failed_tokens": failed_tokens,
            "heard_phones": ["eɪ", "θ", "ɚ"],
            "heard_text": heard_text,
            "digit_mismatches": digit_mismatches,
            "warnings": [],
            "repair_hint": "",
            "backend": "awzeal_cuda",
        }


@contextmanager
def _running_server(
    whisper_engine: Any = None,
    phoneme_engine: Any = None,
    num_slots: int = 2,
    interactive_slots: int = 1,
):
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tf.write(b"GGUF" + b"\x00" * 4092)
        gguf_path = tf.name
    eng = _FakeBonsaiEngine(gguf_path, num_slots=num_slots)
    eng._whisper_engine = whisper_engine
    eng._phoneme_engine = phoneme_engine
    nvml = ap.NVMLReader(enabled=False)
    plane = ap.AwzealControlPlane(eng, interactive_slots=interactive_slots, nvml_reader=nvml)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng, control_plane=plane))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        yield base, eng, plane
    finally:
        eng._stop = True
        srv.shutdown()
        srv.server_close()
        nvml.close()
        try:
            os.unlink(gguf_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# 1. Unconfigured Graceful 503 + Zero Regression
# ---------------------------------------------------------------------------

def test_unconfigured_audio_returns_503_and_zero_chat_regression():
    wav = _make_wav_bytes()
    b64 = base64.b64encode(wav).decode("ascii")

    with _running_server(whisper_engine=None, phoneme_engine=None) as (base, _eng, _plane):
        # GET /v1/audio/status -> 200 with ready=False
        code, _, ast = _http_json(f"{base}/v1/audio/status")
        assert code == 200
        assert ast["ok"] is True
        assert ast["ready"] is False
        assert ast["whisper_ready"] is False
        assert ast["phoneme_ready"] is False
        assert ast["whisper"]["ready"] is False
        assert ast["phoneme"]["ready"] is False

        # GET /v1/compute/status -> modalities.audio == False + audio telemetry block
        code, _, comp = _http_json(f"{base}/v1/compute/status")
        assert code == 200
        assert comp["modalities"] == {"vision": False, "audio": False}
        assert comp["audio"]["ready"] is False
        assert comp["audio"]["whisper_ready"] is False
        assert comp["audio"]["phoneme_ready"] is False

        # GET /v1/models & /props -> modalities.audio == False
        code, _, models = _http_json(f"{base}/v1/models")
        assert code == 200
        assert all(m["meta"]["modalities"]["audio"] is False for m in models["data"])
        model_ids = [m["id"] for m in models["data"]]
        assert srv_mod.WHISPER_PRIMARY_MODEL not in model_ids
        assert srv_mod.PHONEME_PRIMARY_MODEL not in model_ids

        code, _, props = _http_json(f"{base}/props")
        assert code == 200
        assert props["modalities"]["audio"] is False

        # All 3 POST audio endpoints return graceful 503
        code, _, err = _http_json(f"{base}/v1/audio/transcriptions", payload={"audio_base64": b64})
        assert code == 503 and err["error"]["type"] == "service_unavailable"

        ctype, mp_body = _build_multipart({"model": "whisper-1"}, {"file": ("a.wav", wav)})
        code, _, raw = _http_req(
            f"{base}/v1/audio/transcriptions",
            method="POST",
            body=mp_body,
            headers={"Content-Type": ctype},
        )
        assert code == 503 and json.loads(raw)["error"]["type"] == "service_unavailable"

        code, _, err = _http_json(f"{base}/v1/audio/phonemes/timeline", payload={"audio_base64": b64})
        assert code == 503 and err["error"]["type"] == "service_unavailable"

        code, _, err = _http_json(
            f"{base}/v1/audio/phonemes/verify",
            payload={"audio_base64": b64, "expected_text": "hello"},
        )
        assert code == 503 and err["error"]["type"] == "service_unavailable"

        # Zero regression on Bonsai chat completions
        code, _, chat = _http_json(
            f"{base}/v1/chat/completions",
            payload={"model": "aither-zeal-27b-5090", "messages": [{"role": "user", "content": "ping"}]},
        )
        assert code == 200
        assert chat["choices"][0]["message"]["content"] == "pong"


# ---------------------------------------------------------------------------
# 2. Whisper STT: Multipart + JSON + Formats + Validation
# ---------------------------------------------------------------------------

def test_transcriptions_multipart_and_json_formats():
    wav = _make_wav_bytes()
    b64 = base64.b64encode(wav).decode("ascii")
    w = _FakeWhisperEngine(text="AitherOS port 8443 online")

    with _running_server(whisper_engine=w, phoneme_engine=None) as (base, _eng, _plane):
        # Multipart OpenAI API (default json)
        ctype, mp_body = _build_multipart(
            {"model": "whisper-1", "language": "en", "prompt": "AitherOS"},
            {"file": ("clip.wav", wav)},
        )
        code, hdrs, raw = _http_req(
            f"{base}/v1/audio/transcriptions",
            method="POST",
            body=mp_body,
            headers={"Content-Type": ctype, "X-Priority": "interactive"},
        )
        assert code == 200
        assert hdrs.get("x-awzeal-lane") == "P0_interactive"
        assert json.loads(raw) == {"text": "AitherOS port 8443 online"}
        assert w.calls[-1]["had_scheduler"] is True
        assert w.calls[-1]["lane"] == ap.EMBED_LANE_P0

        # Multipart response_format=text
        ctype, mp_body = _build_multipart(
            {"model": "whisper-large-v3-turbo", "response_format": "text"},
            {"file": ("clip.wav", wav)},
        )
        code, hdrs, raw = _http_req(
            f"{base}/v1/audio/transcriptions",
            method="POST",
            body=mp_body,
            headers={"Content-Type": ctype},
        )
        assert code == 200
        assert "text/plain" in hdrs.get("content-type", "")
        assert raw.decode("utf-8") == "AitherOS port 8443 online\n"

        # JSON payload with data: URI + verbose_json
        code, hdrs, resp = _http_json(
            f"{base}/v1/audio/transcriptions",
            payload={
                "audio_base64": f"data:audio/wav;base64,{b64}",
                "filename": "clip.wav",
                "language": "en",
                "prompt": "AitherOS",
                "response_format": "verbose_json",
            },
            headers={"X-Priority": "background"},
        )
        assert code == 200
        assert hdrs.get("x-awzeal-lane") == "P2_background"
        assert resp["task"] == "transcribe"
        assert resp["text"] == "AitherOS port 8443 online"
        assert resp["duration"] == 0.25
        assert "timings" in resp

        # Validation: unsupported model -> 400
        code, _, err = _http_json(
            f"{base}/v1/audio/transcriptions",
            payload={"audio_base64": b64, "model": "not-a-whisper-model"},
        )
        assert code == 400 and err["error"]["type"] == "invalid_request_error"

        # Validation: invalid base64 -> 400
        code, _, err = _http_json(
            f"{base}/v1/audio/transcriptions",
            payload={"audio_base64": "!!!not-base64!!!"},
        )
        assert code == 400 and err["error"]["type"] == "invalid_request_error"


# ---------------------------------------------------------------------------
# 3. Phoneme Timeline & Verify (with & without check_digits Whisper transcriber)
# ---------------------------------------------------------------------------

def test_phoneme_timeline_and_verify_with_check_digits():
    wav = _make_wav_bytes()
    b64 = base64.b64encode(wav).decode("ascii")
    w = _FakeWhisperEngine(text="Service listening on port 8443")
    p = _FakePhonemeEngine()

    with _running_server(whisper_engine=w, phoneme_engine=p) as (base, _eng, _plane):
        # POST /v1/audio/phonemes/timeline
        code, hdrs, tl = _http_json(
            f"{base}/v1/audio/phonemes/timeline",
            payload={"audio_base64": b64, "filename": "take1.wav"},
            headers={"X-Priority": "interactive"},
        )
        assert code == 200
        assert hdrs.get("x-awzeal-lane") == "P0_interactive"
        assert tl["success"] is True
        assert tl["backend"] == "awzeal_cuda"
        assert len(tl["phones"]) == 3
        assert p.timeline_calls[-1]["filename"] == "take1.wav"

        # POST /v1/audio/phonemes/verify (check_digits=False -> no transcriber passed)
        code, _, v1 = _http_json(
            f"{base}/v1/audio/phonemes/verify",
            payload={
                "audio_base64": b64,
                "expected_text": "I'm Aither on port 8443",
                "engine": "chatterbox",
                "filename": "take1.wav",
                "check_digits": False,
            },
        )
        assert code == 200
        assert v1["passed"] is True
        assert v1["measured"] is True
        assert v1["backend"] == "awzeal_cuda"
        assert p.verify_calls[-1]["has_transcriber"] is False
        assert len(w.calls) == 0

        # POST /v1/audio/phonemes/verify (check_digits=True -> Whisper transcriber passed, no deadlock!)
        code, _, v2 = _http_json(
            f"{base}/v1/audio/phonemes/verify",
            payload={
                "audio_base64": b64,
                "expected_text": "Listening on port 8443",
                "engine": "chatterbox",
                "filename": "take2.wav",
                "check_digits": True,
            },
        )
        assert code == 200
        assert v2["passed"] is True
        assert v2["heard_text"] == "Service listening on port 8443"
        assert v2["digit_mismatches"] == []
        assert p.verify_calls[-1]["has_transcriber"] is True
        assert len(w.calls) == 1
        assert w.calls[-1]["had_scheduler"] is False  # outer verify holds audio_scheduler

        # Digit mismatch caught via Whisper transcriber
        w.text = "Listening on port 8433"
        code, _, v3 = _http_json(
            f"{base}/v1/audio/phonemes/verify",
            payload={
                "audio_base64": b64,
                "expected_text": "Listening on port 8443",
                "engine": "chatterbox",
                "check_digits": True,
            },
        )
        assert code == 200
        assert v3["passed"] is False
        assert len(v3["digit_mismatches"]) == 1

        # Validation: non-string expected_text -> 400
        code, _, err = _http_json(
            f"{base}/v1/audio/phonemes/verify",
            payload={"audio_base64": b64, "expected_text": 12345},
        )
        assert code == 400 and err["error"]["type"] == "invalid_request_error"


def test_phoneme_verify_check_digits_graceful_when_whisper_absent():
    wav = _make_wav_bytes()
    b64 = base64.b64encode(wav).decode("ascii")
    p = _FakePhonemeEngine()

    with _running_server(whisper_engine=None, phoneme_engine=p) as (base, _eng, _plane):
        code, _, v = _http_json(
            f"{base}/v1/audio/phonemes/verify",
            payload={
                "audio_base64": b64,
                "expected_text": "AitherOS 8443",
                "check_digits": True,
            },
        )
        assert code == 200
        assert v["passed"] is True
        assert p.verify_calls[-1]["has_transcriber"] is False


# ---------------------------------------------------------------------------
# 4. Telemetry: /v1/audio/status, /v1/compute/status, /v1/models, /props
# ---------------------------------------------------------------------------

def test_status_models_and_compute_telemetry_reflect_live_audio():
    wav = _make_wav_bytes()
    b64 = base64.b64encode(wav).decode("ascii")
    w = _FakeWhisperEngine(text="hello")
    p = _FakePhonemeEngine()

    with _running_server(whisper_engine=w, phoneme_engine=p) as (base, _eng, _plane):
        # Invoke both engines so latency counters increment
        assert _http_json(f"{base}/v1/audio/transcriptions", payload={"audio_base64": b64})[0] == 200
        assert _http_json(f"{base}/v1/audio/phonemes/timeline", payload={"audio_base64": b64})[0] == 200
        assert _http_json(
            f"{base}/v1/audio/phonemes/verify",
            payload={"audio_base64": b64, "expected_text": "hello"},
        )[0] == 200

        # GET /v1/audio/status
        code, _, ast = _http_json(f"{base}/v1/audio/status")
        assert code == 200
        assert ast["ok"] is True
        assert ast["ready"] is True
        assert ast["whisper_ready"] is True
        assert ast["phoneme_ready"] is True
        assert ast["vram_mb"] == round(812.5 + 356.0, 2)
        assert ast["latency"]["whisper"]["count"] == 1
        assert ast["latency"]["phoneme_timeline"]["count"] == 1
        assert ast["latency"]["phoneme_verify"]["count"] == 1
        assert ast["latency"]["whisper"]["last_ms"] is not None

        # GET /v1/compute/status
        code, _, comp = _http_json(f"{base}/v1/compute/status")
        assert code == 200
        assert comp["modalities"] == {"vision": False, "audio": True}
        assert comp["audio"]["ready"] is True
        assert comp["audio"]["whisper_ready"] is True
        assert comp["audio"]["phoneme_ready"] is True
        assert comp["audio"]["vram_mb"] == round(812.5 + 356.0, 2)

        # GET /v1/models advertises audio capability + Whisper & Phoneme model entries
        code, _, models = _http_json(f"{base}/v1/models")
        assert code == 200
        by_id = {m["id"]: m for m in models["data"]}
        assert by_id["aither-zeal-27b-5090"]["meta"]["modalities"]["audio"] is True
        assert by_id["aither-zeal-27b-5090"]["capabilities"]["audio"] is True
        assert srv_mod.WHISPER_PRIMARY_MODEL in by_id
        assert "whisper-1" in by_id
        assert srv_mod.PHONEME_PRIMARY_MODEL in by_id

        # GET /props
        code, _, props = _http_json(f"{base}/props")
        assert code == 200
        assert props["modalities"]["audio"] is True
        assert "native-whisper-stt" in props["features"]
        assert "native-phoneme-ear" in props["features"]


# ---------------------------------------------------------------------------
# 5. Flux SSE Metadata-Only Privacy (Plane 1 TCB)
# ---------------------------------------------------------------------------

def test_flux_sse_emits_metadata_only_audio_events_without_payload_leaks():
    wav = _make_wav_bytes()
    b64 = base64.b64encode(wav).decode("ascii")
    secret_prompt = "SECRET_PROMPT_CANARY_987654"
    secret_expected = "SECRET_EXPECTED_TEXT_CANARY_123456"
    secret_heard = "SECRET_TRANSCRIPT_CANARY_555555"

    w = _FakeWhisperEngine(text=secret_heard)
    p = _FakePhonemeEngine()

    with _running_server(whisper_engine=w, phoneme_engine=p) as (base, _eng, _plane):
        assert _http_json(
            f"{base}/v1/audio/transcriptions",
            payload={"audio_base64": b64, "prompt": secret_prompt, "language": "en"},
        )[0] == 200
        assert _http_json(
            f"{base}/v1/audio/phonemes/verify",
            payload={"audio_base64": b64, "expected_text": secret_expected, "check_digits": True},
        )[0] == 200

        with urllib.request.urlopen(f"{base}/v1/flux/events?once=1", timeout=5.0) as resp:
            flux_raw = resp.read().decode("utf-8")

        # Strict Plane 1 privacy: zero text/prompt/audio payloads in Flux SSE
        assert secret_prompt not in flux_raw
        assert secret_expected not in flux_raw
        assert secret_heard not in flux_raw
        assert b64[:24] not in flux_raw

        events = [json.loads(ln[6:]) for ln in flux_raw.splitlines() if ln.startswith("data: ")]
        by_type = {ev["event"]: ev for ev in events}
        assert "audio.transcribe" in by_type
        assert "audio.phoneme_verify" in by_type

        t_ev = by_type["audio.transcribe"]
        assert t_ev["audio_bytes"] == len(wav)
        assert t_ev["language"] == "en"
        assert t_ev["backend"] == "awzeal_cuda"
        assert "text" not in t_ev and "prompt" not in t_ev

        v_ev = by_type["audio.phoneme_verify"]
        assert v_ev["passed"] is True
        assert v_ev["measured"] is True
        assert v_ev["failed_count"] == 0
        assert v_ev["check_digits"] is True
        assert v_ev["audio_bytes"] == len(wav)
        assert "expected_text" not in v_ev and "heard_text" not in v_ev and "heard_phones" not in v_ev


# ---------------------------------------------------------------------------
# 6. Concurrency Isolation (No Bonsai Chat Slot Lock) + Interactive Priority
# ---------------------------------------------------------------------------

def test_audio_does_not_block_on_saturated_bonsai_chat_slots():
    wav = _make_wav_bytes()
    b64 = base64.b64encode(wav).decode("ascii")
    w = _FakeWhisperEngine(text="fast stt")
    p = _FakePhonemeEngine()

    with _running_server(whisper_engine=w, phoneme_engine=p, num_slots=2, interactive_slots=1) as (base, eng, _plane):
        eng.hold_gate.clear()
        eng.hold_target = 2

        chat_threads = []
        for prio in ("normal", "interactive"):
            th = threading.Thread(
                target=lambda pr=prio: _http_json(
                    f"{base}/v1/chat/completions",
                    payload={"model": "aither-zeal-27b-5090", "messages": [{"role": "user", "content": "HOLD_SLOT"}]},
                    headers={"X-Priority": pr},
                    timeout=10.0,
                ),
                daemon=True,
            )
            th.start()
            chat_threads.append(th)

        assert eng.held_started.wait(timeout=5.0), "chat slots failed to saturate"

        try:
            # Both audio endpoints must complete promptly while ALL Bonsai chat slots are held!
            t0 = time.monotonic()
            c1, _, v = _http_json(
                f"{base}/v1/audio/phonemes/verify",
                payload={"audio_base64": b64, "expected_text": "hello"},
                timeout=3.0,
            )
            c2, _, tr = _http_json(
                f"{base}/v1/audio/transcriptions",
                payload={"audio_base64": b64},
                timeout=3.0,
            )
            elapsed = time.monotonic() - t0
            assert c1 == 200 and v["passed"] is True
            assert c2 == 200 and tr["text"] == "fast stt"
            assert elapsed < 2.0
        finally:
            eng.hold_gate.set()
            for th in chat_threads:
                th.join(timeout=5.0)


def test_audio_microscheduler_respects_interactive_priority():
    wav = _make_wav_bytes()
    b64 = base64.b64encode(wav).decode("ascii")
    p = _FakePhonemeEngine()
    p.gate = threading.Event()
    p.started = threading.Event()

    with _running_server(whisper_engine=None, phoneme_engine=p) as (base, _eng, _plane):
        results: dict[str, int] = {}

        def _call(tag: str, priority: str):
            code, _, _ = _http_json(
                f"{base}/v1/audio/phonemes/timeline",
                payload={"audio_base64": b64, "filename": f"{tag}.wav"},
                headers={"X-Priority": priority},
                timeout=10.0,
            )
            results[tag] = code

        # 1. Occupy the audio scheduler lane with a blocker request
        t_hold = threading.Thread(target=_call, args=("blocker", "normal"), daemon=True)
        t_hold.start()
        assert p.started.wait(timeout=5.0)

        # 2. Enqueue background first, then interactive second
        t_bg = threading.Thread(target=_call, args=("bg", "background"), daemon=True)
        t_bg.start()
        time.sleep(0.08)

        t_int = threading.Thread(target=_call, args=("interactive", "interactive"), daemon=True)
        t_int.start()
        time.sleep(0.08)

        # 3. Release blocker; interactive MUST jump ahead of background
        p.gate.set()
        for th in (t_hold, t_bg, t_int):
            th.join(timeout=5.0)

        assert results == {"blocker": 200, "bg": 200, "interactive": 200}
        assert p.order == ["blocker.wav", "interactive.wav", "bg.wav"]


# ---------------------------------------------------------------------------
# 7. CLI Args, Env Defaults, and Graceful Optional Startup
# ---------------------------------------------------------------------------

def test_cli_audio_args_and_env_defaults(monkeypatch):
    monkeypatch.setenv("AWZEAL_WHISPER_MODEL", "/models/whisper.gguf")
    monkeypatch.setenv("AWZEAL_PHONEME_MODEL", "/models/wav2vec2.gguf")
    monkeypatch.setenv("AWZEAL_PHONEME_VOCAB", "/models/vocab.json")
    monkeypatch.setenv("AWZEAL_VOICE_LEXICON", "/config/voice_lexicon.yaml")
    monkeypatch.setenv("AWZEAL_PHONEME_RESIDENT", "1")
    monkeypatch.setenv("AWZEAL_AUDIO_IDLE_UNLOAD_S", "180.5")

    ap_parser = srv_mod.build_arg_parser()
    args = ap_parser.parse_args(["--model", "/models/bonsai.gguf"])
    assert args.whisper_lib == "/opt/awzeal/out-bonsai/libawzeal_whisper.so"
    assert args.whisper_model == "/models/whisper.gguf"
    assert args.phoneme_lib == "/opt/awzeal/out-bonsai/libawzeal_phoneme.so"
    assert args.phoneme_model == "/models/wav2vec2.gguf"
    assert args.phoneme_vocab == "/models/vocab.json"
    assert args.voice_lexicon == "/config/voice_lexicon.yaml"
    assert args.phoneme_resident is True
    assert args.audio_idle_unload_s == 180.5

    # Default when env unset -> phoneme_resident=False, audio_idle_unload_s=300.0
    for k in (
        "AWZEAL_WHISPER_MODEL",
        "AWZEAL_PHONEME_MODEL",
        "AWZEAL_PHONEME_VOCAB",
        "AWZEAL_VOICE_LEXICON",
        "AWZEAL_PHONEME_RESIDENT",
        "AWZEAL_AUDIO_IDLE_UNLOAD_S",
    ):
        monkeypatch.delenv(k, raising=False)
    ap_parser2 = srv_mod.build_arg_parser()
    args2 = ap_parser2.parse_args(["--model", "/models/bonsai.gguf"])
    assert args2.whisper_model is None
    assert args2.phoneme_model is None
    assert args2.phoneme_resident is False
    assert args2.audio_idle_unload_s == 300.0

    # _init_audio_engines degrades cleanly when optional files are missing
    dummy = type("DummyEng", (), {})()
    args_missing = ap_parser2.parse_args([
        "--model", "/models/bonsai.gguf",
        "--whisper-model", "/nonexistent/whisper.gguf",
        "--phoneme-model", "/nonexistent/phoneme.gguf",
    ])
    srv_mod._init_audio_engines(dummy, args_missing)
    assert dummy._whisper_engine is None
    assert dummy._phoneme_engine is None
