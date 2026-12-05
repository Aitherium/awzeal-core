#!/usr/bin/env python3
"""Offline unit + in-process HTTP/SSE tests for Plane 1 TTS (/v1/audio/speech, /v1/audio/voices)
in awzeal_serve.py & awzeal_plane.py.

Tests:
- POST /v1/audio/speech (wav + json modes, Kokoro + Chatterbox routing, direct phonemes, seed)
- Zero-copy GPU Ear QA verdict headers (X-Awzeal-TTS-Backend, X-Awzeal-TTS-Latency-Ms,
  X-Awzeal-Ear-Passed, X-Awzeal-Ear-Verdict, X-Awzeal-Phonemes-Count)
- GET /v1/audio/voices
- GET /v1/audio/status, GET /v1/compute/status, GET /v1/models, GET /props
- Graceful 503 when TTS engines are unconfigured & zero regression on chat completions
- Strict metadata-only Flux SSE privacy (`audio.speech` never leaks text or audio)
- Interactive P0 priority under plane.audio_scheduler & full isolation from Bonsai chat slot locks
- CLI flags + env vars + graceful startup when optional TTS artifacts are absent
"""
from __future__ import annotations

import base64
import io
import json
import struct
import sys
import tempfile
import threading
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


def _make_wav_bytes(duration_s: float = 0.25, sample_rate: int = 24000) -> bytes:
    n = max(1, int(sample_rate * duration_s))
    pcm = struct.pack(f"<{n}h", *((i * 41) % 12000 - 6000 for i in range(n)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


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
        self._kokoro_engine: Any = None
        self._chatterbox_engine: Any = None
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


class _FakePhonemeEngine:
    def __init__(self, *, ready: bool = True, loaded: bool = True) -> None:
        self._ready = ready
        self._loaded = loaded

    def status(self) -> dict[str, Any]:
        return {
            "ready": self._ready,
            "loaded": self._loaded,
            "vram_bytes": 333 * 1024 * 1024 if self._loaded else 0,
            "vram_mb": 333.0 if self._loaded else 0.0,
        }


class _FakeKokoroEngine:
    def __init__(self, *, ready: bool = True, loaded: bool = True, ear_pass: bool = True) -> None:
        self._ready = ready
        self._loaded = loaded
        self.ear_pass = ear_pass
        self.calls: list[dict[str, Any]] = []
        self.voices = ["af_heart", "af_bella", "am_michael", "bm_george"]
        self.wav = _make_wav_bytes(duration_s=0.4, sample_rate=24000)
        self.gate: threading.Event | None = None
        self.started: threading.Event | None = None
        self.order: list[str] = []
        self._lock = threading.Lock()

    def list_voices(self) -> list[str]:
        return list(self.voices)

    def status(self) -> dict[str, Any]:
        return {
            "ready": self._ready,
            "loaded": self._loaded,
            "plan_path": "/srv/aither-models/kokoro-trt/kokoro-v1.0-sm120.plan",
            "vram_bytes": 180 * 1024 * 1024 if self._loaded else 0,
            "vram_mb": 180.0 if self._loaded else 0.0,
        }

    def synthesize(
        self,
        text: str,
        *,
        voice: str = "af_heart",
        speed: float = 1.0,
        phonemes: str | None = None,
        phoneme_engine: Any = None,
        ear_qa: str = "off",
        max_rerolls: int = 2,
        return_phonemes: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            self.calls.append({
                "text": text,
                "voice": voice,
                "speed": speed,
                "phonemes": phonemes,
                "has_phoneme_engine": phoneme_engine is not None,
                "ear_qa": ear_qa,
                "max_rerolls": max_rerolls,
                "return_phonemes": return_phonemes,
            })
            self.order.append(f"kokoro:{voice}:{text[:12]}")
        if self.started is not None:
            self.started.set()
        if self.gate is not None:
            self.gate.wait(timeout=10.0)

        verdict = None
        phones: list[dict[str, Any]] = []
        if ear_qa != "off" and phoneme_engine is not None:
            verdict = {
                "passed": self.ear_pass,
                "measured": True,
                "mode": ear_qa,
                "attempts": 1 if self.ear_pass else 3,
                "zero_copy": True,
                "heard_phones": ["eɪ", "ð", "ɚ", "oʊ", "ɛ", "s"],
                "failed_tokens": [] if self.ear_pass else [{"token": "AitherOS", "kind": "phoneme", "reason": "heard iː ð ɚ"}],
                "digit_mismatches": [],
                "warnings": [],
                "repair_hint": "" if self.ear_pass else "phoneme retry/split: AitherOS",
                "backend": "awzeal_cuda",
            }
        if return_phonemes or verdict is not None:
            phones = [
                {"phone": "eɪ", "t0": 0.02, "t1": 0.12},
                {"phone": "ð", "t0": 0.12, "t1": 0.18},
                {"phone": "ɚ", "t0": 0.18, "t1": 0.28},
            ]
        return {
            "ok": True,
            "audio_bytes": self.wav,
            "sample_rate": 24000,
            "duration_s": 0.4,
            "voice": voice,
            "backend": "awzeal_kokoro_trt",
            "latency_ms": 14.2,
            "ear_verdict": verdict,
            "phones": phones,
        }


class _FakeChatterboxEngine:
    def __init__(self, *, ready: bool = True, loaded: bool = True, ear_pass: bool = True) -> None:
        self._ready = ready
        self._loaded = loaded
        self.ear_pass = ear_pass
        self.calls: list[dict[str, Any]] = []
        self.voices = ["aither", "iris", "demiurge", "atlas", "lyra"]
        self.wav = _make_wav_bytes(duration_s=0.6, sample_rate=24000)

    def list_voices(self) -> list[str]:
        return list(self.voices)

    def status(self) -> dict[str, Any]:
        return {
            "ready": self._ready,
            "loaded": self._loaded,
            "t3_model": "/srv/aither-models/chatterbox-turbo/t3-turbo-q8_0.gguf",
            "vram_bytes": 960 * 1024 * 1024 if self._loaded else 0,
            "vram_mb": 960.0 if self._loaded else 0.0,
        }

    def synthesize(
        self,
        text: str,
        *,
        voice: str = "aither",
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 1000,
        repetition_penalty: float = 1.2,
        seed: int | None = None,
        phoneme_engine: Any = None,
        ear_qa: str = "off",
        max_rerolls: int = 2,
        return_phonemes: bool = False,
    ) -> dict[str, Any]:
        self.calls.append({
            "text": text,
            "voice": voice,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "repetition_penalty": repetition_penalty,
            "seed": seed,
            "has_phoneme_engine": phoneme_engine is not None,
            "ear_qa": ear_qa,
            "max_rerolls": max_rerolls,
            "return_phonemes": return_phonemes,
        })
        verdict = None
        phones: list[dict[str, Any]] = []
        if ear_qa != "off" and phoneme_engine is not None:
            verdict = {
                "passed": self.ear_pass,
                "measured": True,
                "mode": ear_qa,
                "attempts": 2 if self.ear_pass else 3,
                "zero_copy": True,
                "heard_phones": ["eɪ", "θ", "ɚ"],
                "failed_tokens": [] if self.ear_pass else [{"token": "Aither", "kind": "phoneme", "reason": "bad"}],
                "digit_mismatches": [],
                "warnings": [],
                "repair_hint": "",
                "backend": "awzeal_cuda",
            }
        if return_phonemes or verdict is not None:
            phones = [
                {"phone": "eɪ", "t0": 0.04, "t1": 0.16},
                {"phone": "θ", "t0": 0.16, "t1": 0.24},
            ]
        return {
            "ok": True,
            "audio_bytes": self.wav,
            "sample_rate": 24000,
            "duration_s": 0.6,
            "voice": voice,
            "backend": "awzeal_chatterbox_cuda",
            "latency_ms": 82.5,
            "seed": seed if seed is not None else 42,
            "ear_verdict": verdict,
            "phones": phones,
        }


@contextmanager
def _run_test_server(
    *,
    kokoro: Any = None,
    chatterbox: Any = None,
    phoneme: Any = None,
    num_slots: int = 2,
):
    with tempfile.NamedTemporaryFile(suffix=".gguf") as tf:
        tf.write(b"GGUF" + b"\x00" * 64)
        tf.flush()
        eng = _FakeBonsaiEngine(tf.name, num_slots=num_slots)
        eng._kokoro_engine = kokoro
        eng._chatterbox_engine = chatterbox
        eng._phoneme_engine = phoneme
        plane = ap.AwzealControlPlane(eng, interactive_slots=1, queue_timeout_s=5.0)
        srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng, control_plane=plane))
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            yield base, eng, plane
        finally:
            srv.shutdown()
            srv.server_close()


def test_unconfigured_tts_returns_503_and_zero_chat_regression():
    with _run_test_server() as (base, _, _):
        # /v1/audio/speech returns 503 for both Kokoro and Chatterbox
        code, _, err = _http_json(
            f"{base}/v1/audio/speech",
            payload={"model": "kokoro", "voice": "kokoro:af_heart", "input": "Hello Aither"},
        )
        assert code == 503
        assert err["error"]["type"] == "service_unavailable"
        assert "kokoro" in err["error"]["message"].lower()

        code, _, err = _http_json(
            f"{base}/v1/audio/speech",
            payload={"model": "chatterbox-turbo", "voice": "chatterbox:aither", "input": "Hello Aither"},
        )
        assert code == 503
        assert err["error"]["type"] == "service_unavailable"
        assert "chatterbox" in err["error"]["message"].lower()

        # /v1/audio/voices returns empty lists cleanly
        code, _, voices = _http_json(f"{base}/v1/audio/voices")
        assert code == 200
        assert voices["ok"] is True
        assert voices["kokoro_ready"] is False
        assert voices["chatterbox_ready"] is False
        assert voices["kokoro"] == []
        assert voices["chatterbox"] == []
        assert voices["voices"] == []

        # /v1/audio/status and /v1/compute/status report TTS ready=False
        code, _, ast = _http_json(f"{base}/v1/audio/status")
        assert code == 200
        assert ast["kokoro_ready"] is False
        assert ast["chatterbox_ready"] is False
        assert ast["tts_ready"] is False

        code, _, comp = _http_json(f"{base}/v1/compute/status")
        assert code == 200
        assert comp["audio"]["kokoro_ready"] is False
        assert comp["audio"]["chatterbox_ready"] is False
        assert comp["audio"]["tts_ready"] is False

        # Zero regression on /v1/chat/completions
        code, _, chat = _http_json(
            f"{base}/v1/chat/completions",
            payload={"model": "aither-zeal-27b-5090", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert code == 200
        assert chat["choices"][0]["message"]["content"] == "pong"


def test_kokoro_routing_wav_and_json_with_zero_copy_ear_qa():
    k = _FakeKokoroEngine(ear_pass=True)
    p = _FakePhonemeEngine()
    with _run_test_server(kokoro=k, phoneme=p) as (base, _, _):
        # 1. Default response_format="wav" with voice="kokoro:af_heart" & ear_qa="gate_reroll"
        code, hdrs, raw = _http_req(
            f"{base}/v1/audio/speech",
            method="POST",
            body=json.dumps({
                "model": "tts-1",
                "voice": "kokoro:af_heart",
                "input": "Welcome to AitherOS on port 8443.",
                "speed": 1.15,
                "ear_qa": "gate_reroll",
                "max_rerolls": 2,
                "return_phonemes": True,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert code == 200
        assert hdrs["content-type"] == "audio/wav"
        assert raw[:4] == b"RIFF"
        assert hdrs["x-awzeal-lane"] == "P0_interactive"
        assert hdrs["x-awzeal-tts-backend"] == "awzeal_kokoro_trt"
        assert float(hdrs["x-awzeal-tts-latency-ms"]) >= 0.0
        assert hdrs["x-awzeal-ear-passed"] == "true"
        verdict_hdr = json.loads(hdrs["x-awzeal-ear-verdict"])
        assert verdict_hdr["passed"] is True
        assert verdict_hdr["zero_copy"] is True
        assert verdict_hdr["heard_phones"] == ["eɪ", "ð", "ɚ", "oʊ", "ɛ", "s"]
        assert hdrs["x-awzeal-phonemes-count"] == "3"

        assert k.calls[-1]["voice"] == "af_heart"
        assert k.calls[-1]["speed"] == pytest.approx(1.15)
        assert k.calls[-1]["has_phoneme_engine"] is True
        assert k.calls[-1]["ear_qa"] == "gate_reroll"
        assert k.calls[-1]["return_phonemes"] is True

        # 2. Unprefixed Kokoro voice patterns (af_*, bm_*) & response_format="json"
        code, hdrs, data = _http_json(
            f"{base}/v1/audio/speech",
            payload={
                "voice": "bm_george",
                "input": "Direct JSON round trip.",
                "response_format": "json",
                "ear_qa": "async_audit",
                "return_phonemes": True,
                "phonemes": "dɪɹˈɛkt",
            },
        )
        assert code == 200
        assert data["ok"] is True
        assert base64.b64decode(data["audio_base64"])[:4] == b"RIFF"
        assert data["sample_rate"] == 24000
        assert data["duration_s"] == pytest.approx(0.4)
        assert data["voice"] == "bm_george"
        assert data["backend"] == "awzeal_kokoro_trt"
        assert data["latency_ms"] >= 0.0
        assert data["ear_verdict"]["passed"] is True
        assert data["ear_verdict"]["mode"] == "async_audit"
        assert len(data["phones"]) == 3
        assert k.calls[-1]["voice"] == "bm_george"
        assert k.calls[-1]["phonemes"] == "dɪɹˈɛkt"

        # 3. Speaker blend voice (e.g. "af_bella*0.5+af_nicole*0.5") routes to Kokoro cleanly
        code, _, blend_data = _http_json(
            f"{base}/v1/audio/speech",
            payload={
                "voice": "af_bella*0.5+af_nicole*0.5",
                "input": "Blended voice synthesis.",
                "response_format": "json",
            },
        )
        assert code == 200
        assert blend_data["voice"] == "af_bella*0.5+af_nicole*0.5"
        assert k.calls[-1]["voice"] == "af_bella*0.5+af_nicole*0.5"

        # 4. Model-routed Kokoro with ear_qa="off" -> X-Awzeal-Ear-Passed == skipped
        code, hdrs, raw = _http_req(
            f"{base}/v1/audio/speech",
            method="POST",
            body=json.dumps({
                "model": "kokoro",
                "input": "Fast synthesis without Ear QA.",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert code == 200
        assert raw[:4] == b"RIFF"
        assert hdrs["x-awzeal-ear-passed"] == "skipped"
        assert json.loads(hdrs["x-awzeal-ear-verdict"]) == {}
        assert hdrs["x-awzeal-phonemes-count"] == "0"
        assert k.calls[-1]["voice"] == "af_heart"


def test_chatterbox_routing_wav_json_and_ear_fail_header():
    c = _FakeChatterboxEngine(ear_pass=False)
    k = _FakeKokoroEngine()
    p = _FakePhonemeEngine()
    with _run_test_server(kokoro=k, chatterbox=c, phoneme=p) as (base, _, _):
        # 1. Prefixed voice="chatterbox:aither" -> routes to ChatterboxEngine (not Kokoro)
        code, hdrs, raw = _http_req(
            f"{base}/v1/audio/speech",
            method="POST",
            body=json.dumps({
                "voice": "chatterbox:aither",
                "input": "I am Aither.",
                "ear_qa": "gate_reroll",
                "max_rerolls": 2,
                "seed": 1337,
                "temperature": 0.75,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert code == 200
        assert raw[:4] == b"RIFF"
        assert hdrs["x-awzeal-tts-backend"] == "awzeal_chatterbox_cuda"
        assert hdrs["x-awzeal-ear-passed"] == "false"
        vhdr = json.loads(hdrs["x-awzeal-ear-verdict"])
        assert vhdr["passed"] is False
        assert vhdr["attempts"] == 3
        assert hdrs["x-awzeal-phonemes-count"] == "2"
        assert len(k.calls) == 0
        assert c.calls[-1]["voice"] == "aither"
        assert c.calls[-1]["seed"] == 1337
        assert c.calls[-1]["temperature"] == pytest.approx(0.75)
        assert c.calls[-1]["has_phoneme_engine"] is True

        # 2. Unprefixed agent voice="iris" -> routes to ChatterboxEngine
        c.ear_pass = True
        code, _, data = _http_json(
            f"{base}/v1/audio/speech",
            payload={
                "voice": "iris",
                "input": "Hello from Iris.",
                "response_format": "json",
                "ear_qa": "gate_reroll",
                "seed": 77,
            },
        )
        assert code == 200
        assert data["ok"] is True
        assert data["voice"] == "iris"
        assert data["backend"] == "awzeal_chatterbox_cuda"
        assert data["seed"] == 77
        assert data["ear_verdict"]["passed"] is True
        assert len(data["phones"]) == 2
        assert c.calls[-1]["voice"] == "iris"

        # 3. Raw 16-hex voice_id hash & bg3:* alias route to Chatterbox cleanly (#170)
        code, _, hash_data = _http_json(
            f"{base}/v1/audio/speech",
            payload={
                "voice": "eeaf1ad29406f922",
                "input": "Hash voice id routing.",
                "response_format": "json",
            },
        )
        assert code == 200
        assert hash_data["voice"] == "eeaf1ad29406f922"
        assert c.calls[-1]["voice"] == "eeaf1ad29406f922"

        # 4. Model-routed model="chatterbox-turbo" with default voice
        code, _, data = _http_json(
            f"{base}/v1/audio/speech",
            payload={
                "model": "chatterbox-turbo",
                "input": "Default Chatterbox voice.",
                "response_format": "json",
            },
        )
        assert code == 200
        assert data["voice"] == "aither"


def test_voices_status_compute_models_and_props_reflect_live_tts():
    k = _FakeKokoroEngine()
    c = _FakeChatterboxEngine()
    p = _FakePhonemeEngine()
    with _run_test_server(kokoro=k, chatterbox=c, phoneme=p) as (base, _, _):
        # Invoke both engines once to populate latency stats
        assert _http_json(f"{base}/v1/audio/speech", payload={"voice": "kokoro:af_heart", "input": "hi", "response_format": "json"})[0] == 200
        assert _http_json(f"{base}/v1/audio/speech", payload={"voice": "chatterbox:aither", "input": "hi", "response_format": "json"})[0] == 200

        # GET /v1/audio/voices
        code, _, voices = _http_json(f"{base}/v1/audio/voices")
        assert code == 200
        assert voices["ok"] is True
        assert voices["kokoro_ready"] is True
        assert voices["chatterbox_ready"] is True
        assert "af_heart" in voices["kokoro"]
        assert "aither" in voices["chatterbox"]
        ids = {v["id"] for v in voices["voices"]}
        assert "kokoro:af_heart" in ids
        assert "chatterbox:aither" in ids

        # GET /v1/audio/status
        code, _, ast = _http_json(f"{base}/v1/audio/status")
        assert code == 200
        assert ast["ready"] is True
        assert ast["kokoro_ready"] is True
        assert ast["chatterbox_ready"] is True
        assert ast["tts_ready"] is True
        assert ast["vram_mb"] == round(333.0 + 180.0 + 960.0, 2)
        assert ast["latency"]["kokoro"]["count"] == 1
        assert ast["latency"]["chatterbox"]["count"] == 1
        assert ast["latency"]["speech"]["count"] == 2

        # GET /v1/compute/status
        code, _, comp = _http_json(f"{base}/v1/compute/status")
        assert code == 200
        assert comp["modalities"]["audio"] is True
        assert comp["audio"]["kokoro_ready"] is True
        assert comp["audio"]["chatterbox_ready"] is True
        assert comp["audio"]["vram_mb"] == round(333.0 + 180.0 + 960.0, 2)

        # GET /v1/models
        code, _, models = _http_json(f"{base}/v1/models")
        assert code == 200
        by_id = {m["id"]: m for m in models["data"]}
        assert "kokoro" in by_id
        assert "kokoro-82m" in by_id
        assert "chatterbox-turbo" in by_id
        assert by_id["kokoro"]["capabilities"]["audio_speech"] is True
        assert by_id["kokoro"]["capabilities"]["zero_copy_ear_qa"] is True
        assert by_id["chatterbox-turbo"]["capabilities"]["audio_speech"] is True

        # GET /props
        code, _, props = _http_json(f"{base}/props")
        assert code == 200
        assert "native-kokoro-tts" in props["features"]
        assert "native-chatterbox-tts" in props["features"]


def test_flux_sse_emits_metadata_only_audio_speech_without_payload_leaks():
    k = _FakeKokoroEngine()
    p = _FakePhonemeEngine()
    secret_text = "TOP_SECRET_SPEECH_PAYLOAD_999111"
    with _run_test_server(kokoro=k, phoneme=p) as (base, _, plane):
        code, _, _ = _http_json(
            f"{base}/v1/audio/speech",
            payload={
                "voice": "kokoro:af_heart",
                "input": secret_text,
                "response_format": "json",
                "ear_qa": "gate_reroll",
            },
        )
        assert code == 200

        events = plane.flux.recent(limit=20)
        speech_evts = [e for e in events if e.get("event") == "audio.speech"]
        assert len(speech_evts) == 1
        evt = speech_evts[0]
        assert evt["model"] == "kokoro"
        assert evt["voice"] == "af_heart"
        assert evt["lane"] == "P0_interactive"
        assert evt["backend"] == "awzeal_kokoro_trt"
        assert evt["ear_qa"] == "gate_reroll"
        assert evt["ear_passed"] is True
        assert evt["zero_copy_ear"] is True
        assert evt["audio_bytes"] == len(k.wav)
        # Strict privacy: ZERO text, audio_base64, or phoneme strings leaked!
        serialized = json.dumps(speech_evts)
        assert secret_text not in serialized
        assert "audio_base64" not in serialized
        assert "eɪ" not in serialized


def test_speech_runs_under_audio_scheduler_p0_without_blocking_on_bonsai_slots():
    k = _FakeKokoroEngine()
    with _run_test_server(kokoro=k, num_slots=2) as (base, eng, _):
        # Hold ALL 2 Bonsai chat slots simultaneously (1 general + 1 interactive-reserved)
        eng.hold_gate.clear()
        eng.hold_target = 2
        chat_results: list[int] = []

        def _hold_chat(priority: str):
            c, _, _ = _http_json(
                f"{base}/v1/chat/completions",
                payload={"model": eng.alias, "messages": [{"role": "user", "content": "HOLD_SLOT"}]},
                headers={"X-Priority": priority},
            )
            chat_results.append(c)

        t1 = threading.Thread(target=_hold_chat, args=("interactive",), daemon=True)
        t2 = threading.Thread(target=_hold_chat, args=("interactive",), daemon=True)
        t1.start()
        t2.start()
        try:
            assert eng.held_started.wait(timeout=5.0)
            # TTS still completes immediately with P0_interactive priority!
            code, hdrs, data = _http_json(
                f"{base}/v1/audio/speech",
                payload={"voice": "kokoro:af_heart", "input": "Zero chat slot deadlock!", "response_format": "json"},
            )
            assert code == 200
            assert data["ok"] is True
            assert hdrs["x-awzeal-lane"] == "P0_interactive"
        finally:
            eng.hold_gate.set()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)
        assert chat_results == [200, 200]


def test_speech_validation_errors():
    k = _FakeKokoroEngine()
    with _run_test_server(kokoro=k) as (base, _, _):
        # Empty input
        assert _http_json(f"{base}/v1/audio/speech", payload={"voice": "kokoro:af_heart", "input": "   "})[0] == 400
        # Invalid response_format
        assert _http_json(f"{base}/v1/audio/speech", payload={"voice": "kokoro:af_heart", "input": "hi", "response_format": "ogg"})[0] == 400
        # Invalid ear_qa
        assert _http_json(f"{base}/v1/audio/speech", payload={"voice": "kokoro:af_heart", "input": "hi", "ear_qa": "bogus"})[0] == 400
        # Invalid speed
        assert _http_json(f"{base}/v1/audio/speech", payload={"voice": "kokoro:af_heart", "input": "hi", "speed": -1})[0] == 400
        # Unsupported model with no voice prefix
        assert _http_json(f"{base}/v1/audio/speech", payload={"model": "not-a-tts-model", "input": "hi"})[0] == 400


def test_cli_flags_env_vars_and_graceful_missing_tts_init(monkeypatch):
    monkeypatch.setenv("AWZEAL_KOKORO_PLAN", "/tmp/nonexistent-kokoro.plan")
    monkeypatch.setenv("AWZEAL_KOKORO_VOICES", "/tmp/nonexistent-voices.bin")
    monkeypatch.setenv("AWZEAL_KOKORO_RESIDENT", "1")
    monkeypatch.setenv("AWZEAL_CHATTERBOX_T3_MODEL", "/tmp/nonexistent-t3.gguf")
    monkeypatch.setenv("AWZEAL_CHATTERBOX_S3GEN_PLAN", "/tmp/nonexistent-s3gen.plan")
    monkeypatch.setenv("AWZEAL_CHATTERBOX_VOICES_DIR", "/tmp/nonexistent-voices-dir")
    monkeypatch.setenv("AWZEAL_CHATTERBOX_TOKENIZER_DIR", "/tmp/nonexistent-tok-dir")
    monkeypatch.setenv("AWZEAL_CHATTERBOX_RESIDENT", "true")

    ap_cli = srv_mod.build_arg_parser()
    args = ap_cli.parse_args(["--model", "/tmp/fake.gguf"])
    assert args.kokoro_plan == "/tmp/nonexistent-kokoro.plan"
    assert args.kokoro_voices == "/tmp/nonexistent-voices.bin"
    assert args.kokoro_resident is True
    assert args.chatterbox_t3_model == "/tmp/nonexistent-t3.gguf"
    assert args.chatterbox_s3gen_plan == "/tmp/nonexistent-s3gen.plan"
    assert args.chatterbox_voices_dir == "/tmp/nonexistent-voices-dir"
    assert args.chatterbox_tokenizer_dir == "/tmp/nonexistent-tok-dir"
    assert args.chatterbox_resident is True

    # Graceful startup when files do not exist -> leaves engines as None without raising
    eng = _FakeBonsaiEngine("/tmp/fake.gguf")
    srv_mod._init_audio_engines(eng, args)
    assert eng._kokoro_engine is None
    assert eng._chatterbox_engine is None
