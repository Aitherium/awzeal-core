#!/usr/bin/env python3
"""Offline unit + real-socket RFC 6455 WebSocket E2E tests for Plane 1 VAD & Voice Duplex.

Covers:
  - EnergySpectralVAD (silence rejection, low-freq fan/HVAC rejection, broadband white noise
    adaptive floor tracking, synthetic 440 Hz / voice-band speech start & end, pre-roll,
    barge-in at 128 ms, pluggable prob_fn hook, flush/reset/status, <0.15 ms/frame perf)
  - Pure-stdlib RFC 6455 WebSocket framing (RFC test vector, masked small/medium/64-bit
    frames, fragmentation, ping/pong, close, HTTP 426 rejection on non-WS GET)
  - Full E2E WS /v1/audio/duplex over ThreadingHTTPServer + awzeal_serve.make_handler:
      * Binary PCM16 -> vad.speech_start -> stt.final -> tts.chunk (with ear_verdict + phones) -> turn.done
      * text_turn (multi-sentence chunking) + commit control frames
      * Mid-speech barge_in cancellation (both VAD binary PCM and explicit cancel)
      * Ear QA fail -> ear.self_correction event + [EAR_QA_SELF_CORRECTION] history injection
      * /v1/audio/status, /v1/compute/status (duplex_ready + active_sessions), /props
      * Metadata-only Flux SSE events (audio.duplex_start/turn/barge_in/end) with zero payload leak
      * Clean disconnect with zero Bonsai slot or session leaks
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import socket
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

import numpy as np
import pytest

AWZEAL_DIR = Path(__file__).resolve().parent
if str(AWZEAL_DIR) not in sys.path:
    sys.path.insert(0, str(AWZEAL_DIR))

import awzeal_duplex as dup  # noqa: E402
import awzeal_plane as ap  # noqa: E402
import awzeal_serve as srv_mod  # noqa: E402
from awzeal_vad import EnergySpectralVAD  # noqa: E402


# ---------------------------------------------------------------------------
# Signal & HTTP Helpers
# ---------------------------------------------------------------------------

def _tone_pcm16(
    duration_s: float,
    freq_hz: float | tuple[float, ...] = 440.0,
    *,
    amplitude: float = 0.25,
    sample_rate: int = 16000,
) -> bytes:
    n = int(round(duration_s * sample_rate))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    if isinstance(freq_hz, (tuple, list)):
        sig = np.zeros(n, dtype=np.float32)
        for f in freq_hz:
            sig += np.sin(2.0 * math.pi * float(f) * t)
        sig /= float(max(1, len(freq_hz)))
    else:
        sig = np.sin(2.0 * math.pi * float(freq_hz) * t)
    pcm = np.clip(np.rint(sig * amplitude * 32767.0), -32768, 32767).astype("<i2")
    return pcm.tobytes()


def _silence_pcm16(duration_s: float, *, sample_rate: int = 16000) -> bytes:
    n = int(round(duration_s * sample_rate))
    return b"\x00\x00" * n


def _white_noise_pcm16(
    duration_s: float,
    *,
    rms_db: float = -32.0,
    sample_rate: int = 16000,
    seed: int = 7,
) -> bytes:
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * sample_rate))
    noise = rng.standard_normal(n).astype(np.float32)
    cur_rms = float(np.sqrt(np.mean(noise * noise))) + 1e-12
    target_rms = 10.0 ** (rms_db / 20.0)
    noise = noise * (target_rms / cur_rms)
    pcm = np.clip(np.rint(noise * 32767.0), -32768, 32767).astype("<i2")
    return pcm.tobytes()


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


def _http_json(url: str, *, timeout: float = 5.0) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def _read_ws_json(ws: dup.WebSocketConnection, timeout: float = 5.0) -> dict[str, Any]:
    frame = ws.read_frame(timeout=timeout)
    assert frame is not None, "unexpected WS EOF"
    op, payload = frame
    assert op == dup.WS_OP_TEXT, f"expected TEXT frame, got opcode={op}"
    return json.loads(payload.decode("utf-8"))


def _collect_until(
    ws: dup.WebSocketConnection,
    stop_type: str,
    *,
    timeout: float = 8.0,
) -> tuple[list[dict[str, Any]], list[bytes]]:
    events: list[dict[str, Any]] = []
    binaries: list[bytes] = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rem = max(0.05, deadline - time.monotonic())
        frame = ws.read_frame(timeout=rem)
        if frame is None:
            break
        op, payload = frame
        if op == dup.WS_OP_BINARY:
            binaries.append(payload)
            continue
        if op == dup.WS_OP_TEXT:
            msg = json.loads(payload.decode("utf-8"))
            events.append(msg)
            if msg.get("type") == stop_type:
                return events, binaries
        elif op == dup.WS_OP_CLOSE:
            break
    raise AssertionError(f"Timed out waiting for {stop_type!r}; received {[e.get('type') for e in events]}")


# ---------------------------------------------------------------------------
# Fake Engines for Full-Stack Duplex Server Tests
# ---------------------------------------------------------------------------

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

    def __init__(self, model_path: str, reply_text: str = "Hello there. AitherOS is online!") -> None:
        self.model_path = model_path
        self.num_slots = 2
        self.reply_text = reply_text
        self.received_messages: list[list[dict[str, Any]]] = []
        self._edit_bank = srv_mod.EditBank(None)
        self._world_model = srv_mod.WorldModelEngine(None)
        self._embed_engine = None
        self._whisper_engine: Any = None
        self._phoneme_engine: Any = None
        self._kokoro_engine: Any = None
        self._chatterbox_engine: Any = None
        self._slot_meta = {i: {"id": i, "state": "idle", "filename": None, "bytes": 0} for i in range(self.num_slots)}

    def cuda_stats(self) -> dict[str, int]:
        return {"gpu_permille": 1000, "tensors_cached": 64, "vram_weights_mb": 8100, "gpu_matmuls": 1}

    def generate_stream(self, messages, max_tokens=256, think=False, slot_id=None, cancel_check=None, **kwargs):
        self.received_messages.append([dict(m) for m in messages])
        # Stream word-by-word so chunker + cancel_check are exercised realistically
        words = self.reply_text.split(" ")
        for idx, w in enumerate(words):
            if callable(cancel_check) and cancel_check():
                return
            piece = w if idx == 0 else f" {w}"
            yield piece, 16, idx + 1, 0.005, 0.01


class _FakeWhisperEngine:
    def __init__(self, text: str = "Hello Aither, status report please") -> None:
        self.text = text
        self.ready = True
        self.configured = True
        self.calls: list[dict[str, Any]] = []

    def status(self) -> dict[str, Any]:
        return {"ready": True, "configured": True, "vram_mb": 812.0}

    def transcribe(self, audio_bytes: bytes, *, language: str = "en", scheduler: Any = None, lane: int = 0) -> dict[str, Any]:
        if scheduler is not None:
            ok, _ = scheduler.acquire(lane)
            if not ok:
                raise TimeoutError("audio scheduler timeout")
        try:
            self.calls.append({"bytes": len(audio_bytes), "language": language})
            return {"text": self.text, "language": language, "duration": 0.5}
        finally:
            if scheduler is not None:
                scheduler.release()


class _FakePhonemeEngine:
    ready = True
    loaded = True

    def status(self) -> dict[str, Any]:
        return {"ready": True, "loaded": True, "vram_mb": 333.0}


class _FakeTTS:
    def __init__(
        self,
        backend_name: str = "awzeal_kokoro_trt",
        *,
        ear_pass: bool = True,
        voices: list[str] | None = None,
    ) -> None:
        self.ready = True
        self.loaded = True
        self.backend_name = backend_name
        self.ear_pass = ear_pass
        self.voices = voices or ["af_heart", "aither"]
        self.wav = _make_wav_bytes(duration_s=0.35, sample_rate=24000)
        self.calls: list[dict[str, Any]] = []
        self.chunk_gate: threading.Event | None = None
        self.chunk_started: threading.Event | None = None
        self.gate_on_call_index: int = 0
        self._lock = threading.Lock()

    def list_voices(self) -> list[str]:
        return list(self.voices)

    def status(self) -> dict[str, Any]:
        return {"ready": True, "loaded": True, "vram_mb": 180.0}

    def synthesize(
        self,
        text: str,
        *,
        voice: str = "af_heart",
        speed: float = 1.0,
        phoneme_engine: Any = None,
        ear_qa: str = "off",
        max_rerolls: int = 2,
        return_phonemes: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            call_idx = len(self.calls)
            self.calls.append({
                "text": text,
                "voice": voice,
                "ear_qa": ear_qa,
                "max_rerolls": max_rerolls,
                "return_phonemes": return_phonemes,
                "has_phoneme_engine": phoneme_engine is not None,
            })
        if self.chunk_started is not None and call_idx == self.gate_on_call_index:
            self.chunk_started.set()
        if self.chunk_gate is not None and call_idx == self.gate_on_call_index:
            self.chunk_gate.wait(timeout=5.0)

        verdict = None
        if ear_qa != "off":
            verdict = {
                "passed": self.ear_pass,
                "measured": True,
                "mode": ear_qa,
                "attempts": 1 if self.ear_pass else (1 + max_rerolls),
                "zero_copy": True,
                "heard_phones": ["eɪ", "ð", "ɚ"],
                "failed_tokens": [] if self.ear_pass else [{"token": "AitherOS", "kind": "phoneme", "reason": "heard iː ð ɚ"}],
                "repair_hint": "" if self.ear_pass else "rephrase AitherOS as Aither O S",
            }
        phones = [{"phone": "eɪ", "t0": 0.02, "t1": 0.10}, {"phone": "ð", "t0": 0.10, "t1": 0.16}] if return_phonemes else []
        return {
            "ok": True,
            "audio_bytes": self.wav,
            "sample_rate": 24000,
            "duration_s": 0.35,
            "voice": voice,
            "backend": self.backend_name,
            "latency_ms": 11.5,
            "ear_verdict": verdict,
            "phones": phones,
        }


@contextmanager
def _running_duplex_server(
    *,
    reply_text: str = "First sentence is ready. Second sentence is AitherOS online.",
    whisper_text: str = "Hello Aither, check system status",
    ear_pass: bool = True,
):
    with tempfile.NamedTemporaryFile(suffix=".gguf", delete=False) as tf:
        tf.write(b"GGUF")
        gguf_path = tf.name
    eng = _FakeBonsaiEngine(gguf_path, reply_text=reply_text)
    eng._whisper_engine = _FakeWhisperEngine(text=whisper_text)
    eng._phoneme_engine = _FakePhonemeEngine()
    eng._kokoro_engine = _FakeTTS("awzeal_kokoro_trt", ear_pass=ear_pass, voices=["af_heart", "af_bella"])
    eng._chatterbox_engine = _FakeTTS("awzeal_chatterbox_cuda", ear_pass=ear_pass, voices=["aither", "iris"])

    nvml = ap.NVMLReader(enabled=False)
    plane = ap.AwzealControlPlane(eng, nvml_reader=nvml)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng, control_plane=plane))
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        yield eng, plane, "127.0.0.1", port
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
# 1. Plane 1 EnergySpectralVAD Unit Tests
# ---------------------------------------------------------------------------

def test_vad_rejects_silence_and_low_freq_fan_hum():
    vad = EnergySpectralVAD()
    # 2 seconds of digital silence
    assert vad.feed(_silence_pcm16(2.0)) == []
    # 1.5 seconds of loud 60 Hz + 120 Hz HVAC/fan hum at ~ -15 dB (outside 300-3400 Hz band)
    hum = _tone_pcm16(1.5, freq_hz=(60.0, 120.0), amplitude=0.25)
    assert vad.feed(hum) == []
    st = vad.status()
    assert st["state"] == "idle"
    assert st["utterances_completed"] == 0
    assert st["last_speech_ratio"] < 0.2


def test_vad_adaptive_noise_floor_rejects_steady_fan_noise_and_passes_speech():
    vad = EnergySpectralVAD()
    initial_floor = vad.status()["noise_floor_db"]

    # Feed 2.0 s of steady -30 dB broadband white noise (louder than -38 dB static floor!)
    fan_noise = _white_noise_pcm16(2.0, rms_db=-30.0)
    ev_noise = vad.feed(fan_noise)
    assert ev_noise == [], f"Broadband fan noise false-triggered VAD: {ev_noise}"

    st_after = vad.status()
    assert st_after["noise_floor_db"] > initial_floor + 15.0
    assert st_after["effective_threshold_db"] > -35.0

    # Now speak over the adapted floor with a -15 dB voice-band harmonic signal
    speech = _tone_pcm16(0.45, freq_hz=(440.0, 880.0, 1320.0), amplitude=0.28)
    tail_silence = _silence_pcm16(0.75)
    events = vad.feed(speech + tail_silence)
    types = [e.type for e in events]
    assert types == ["speech_start", "speech_end"]
    assert events[-1].duration_s >= 0.45
    assert len(events[-1].pcm16_bytes) > 0


def test_vad_speech_start_end_preroll_and_arbitrary_chunking():
    vad = EnergySpectralVAD(
        sample_rate=16000,
        frame_ms=32,
        min_speech_ms=160,
        silence_hangover_ms=550,
        pre_roll_ms=160,
    )
    lead = _silence_pcm16(0.32)
    speech = _tone_pcm16(0.50, freq_hz=440.0, amplitude=0.22)
    hangover = _silence_pcm16(0.70)
    stream = lead + speech + hangover

    # Feed in non-aligned 20 ms (640 B) chunks to verify internal byte buffering
    all_events = []
    for i in range(0, len(stream), 640):
        all_events.extend(vad.feed(stream[i : i + 640]))

    assert [e.type for e in all_events] == ["speech_start", "speech_end"]
    end_ev = all_events[1]
    # Pre-roll (~160 ms) + speech (500 ms) + hangover (~576 ms) >= 1.1 s
    assert end_ev.duration_s >= 1.05
    assert len(end_ev.pcm16_bytes) == int(round(end_ev.duration_s * 16000)) * 2


def test_vad_barge_in_fires_at_128ms_before_speech_start():
    vad = EnergySpectralVAD(frame_ms=32, min_speech_ms=160, barge_in_ms=128)
    vad.set_ai_speaking(True)

    # 4 frames (128 ms) -> should fire barge_in immediately
    ev_128 = vad.feed(_tone_pcm16(0.128, freq_hz=500.0, amplitude=0.25))
    assert [e.type for e in ev_128] == ["barge_in"]

    # 5th frame (160 ms total) -> fires speech_start without duplicate barge_in
    ev_160 = vad.feed(_tone_pcm16(0.032, freq_hz=500.0, amplitude=0.25))
    assert [e.type for e in ev_160] == ["speech_start"]
    assert vad.status()["barge_ins"] == 1


def test_vad_pluggable_prob_fn_hook_and_reset_flush():
    # Drop-in neural probability hook (simulating future TRT Silero VAD .plan)
    probs = iter([0.1, 0.9, 0.92, 0.95, 0.91, 0.88, 0.1, 0.1, 0.1])
    vad = EnergySpectralVAD(
        frame_ms=32,
        min_speech_ms=128,
        silence_hangover_ms=96,
        prob_fn=lambda frame_f32: next(probs, 0.05),
        prob_threshold=0.5,
    )
    assert vad.status()["has_prob_fn"] is True
    # Even digital silence triggers when prob_fn returns > 0.5
    evs = vad.feed(_silence_pcm16(9 * 0.032))
    assert [e.type for e in evs] == ["speech_start", "speech_end"]

    # Flush commits buffered speech mid-utterance
    vad2 = EnergySpectralVAD(frame_ms=32, min_speech_ms=160, silence_hangover_ms=550)
    ev_start = vad2.feed(_tone_pcm16(0.256, freq_hz=600.0, amplitude=0.25))
    assert [e.type for e in ev_start] == ["speech_start"]
    flushed = vad2.flush()
    assert len(flushed) == 1 and flushed[0].type == "speech_end"
    assert flushed[0].duration_s >= 0.25

    vad2.reset()
    assert vad2.status()["state"] == "idle"


def test_vad_frame_latency_under_budget():
    vad = EnergySpectralVAD()
    pcm = _tone_pcm16(6.4, freq_hz=(440.0, 1200.0), amplitude=0.2)  # 200 frames of 32 ms
    # Warm up numpy FFT cache
    vad.feed(pcm[:1024])
    vad.reset()
    t0 = time.perf_counter()
    vad.feed(pcm)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    per_frame_ms = elapsed_ms / 200.0
    assert per_frame_ms < 0.15, f"VAD too slow: {per_frame_ms:.4f} ms/frame"


# ---------------------------------------------------------------------------
# 2. Pure-Stdlib RFC 6455 WebSocket Framing Tests
# ---------------------------------------------------------------------------

def test_rfc6455_accept_key_and_socketpair_framing():
    # Official RFC 6455 Section 1.3 test vector
    assert dup.ws_accept_key("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="

    s_cli, s_srv = socket.socketpair()
    try:
        cli = dup.WebSocketConnection(s_cli, is_client=True)
        srv = dup.WebSocketConnection(s_srv, is_client=False)

        # 1. Masked JSON text frame (<126 B)
        cli.send_text({"hello": "world"})
        op, data = srv.read_frame(timeout=2.0)
        assert op == dup.WS_OP_TEXT and json.loads(data.decode()) == {"hello": "world"}

        # 2. Masked medium binary PCM frame (16-bit extended length: 3200 B)
        pcm_med = bytes(range(256)) * 12 + b"ABCD"
        cli.send_binary(pcm_med)
        op, data = srv.read_frame(timeout=2.0)
        assert op == dup.WS_OP_BINARY and data == pcm_med

        # 3. Masked large binary frame (64-bit extended length: 70000 B)
        big = os.urandom(70000)
        cli.send_binary(big)
        op, data = srv.read_frame(timeout=2.0)
        assert op == dup.WS_OP_BINARY and data == big

        # 4. Fragmented message with interleaved PING -> auto PONG
        mask = b"\x12\x34\x56\x78"
        part1 = dup._apply_ws_mask(b"part-one-", mask)
        part2 = dup._apply_ws_mask(b"part-two", mask)
        s_cli.sendall(bytes([dup.WS_OP_TEXT, 0x80 | len(part1)]) + mask + part1)
        cli.send_ping(b"hb")
        s_cli.sendall(bytes([0x80 | dup.WS_OP_CONT, 0x80 | len(part2)]) + mask + part2)

        op, data = srv.read_frame(timeout=2.0)
        assert op == dup.WS_OP_TEXT and data == b"part-one-part-two"

        # Verify client received server's PONG echoing b"hb"
        raw_pong = cli.read_raw_frame(timeout=2.0)
        assert raw_pong is not None and raw_pong[1] == dup.WS_OP_PONG and raw_pong[2] == b"hb"

        # 5. Clean CLOSE
        cli.send_close(1000, "bye")
        op, _ = srv.read_frame(timeout=2.0)
        assert op == dup.WS_OP_CLOSE
    finally:
        s_cli.close()
        s_srv.close()


def test_http_get_duplex_without_upgrade_returns_426():
    with _running_duplex_server() as (_eng, _plane, host, port):
        code, body = _http_json(f"http://{host}:{port}/v1/audio/duplex")
        assert code == 426
        assert "upgrade" in body["error"]["message"].lower()


# ---------------------------------------------------------------------------
# 3. Full E2E WS /v1/audio/duplex Tests over ThreadingHTTPServer
# ---------------------------------------------------------------------------

def test_e2e_duplex_binary_pcm_turn_and_telemetry():
    with _running_duplex_server(
        reply_text="Systems nominal. Ready for orders.",
        whisper_text="Aither, run diagnostics",
        ear_pass=True,
    ) as (eng, plane, host, port):
        ws = dup.ws_client_connect(host, port, "/v1/audio/duplex")
        try:
            ready = _read_ws_json(ws)
            assert ready["type"] == "session.ready"
            assert ready["sample_rate"] == 16000

            # Active session count visible in /v1/audio/status, /v1/compute/status, /props
            code, ast = _http_json(f"http://{host}:{port}/v1/audio/status")
            assert code == 200
            assert ast["duplex_ready"] is True
            assert ast["duplex_active_sessions"] == 1

            code, comp = _http_json(f"http://{host}:{port}/v1/compute/status")
            assert code == 200
            assert comp["audio"]["duplex_ready"] is True
            assert comp["audio"]["duplex_active_sessions"] == 1

            code, props = _http_json(f"http://{host}:{port}/props")
            assert code == 200 and "native-vad-duplex" in props["features"]

            # Configure session (Chatterbox voice + Ear QA + phonemes + binary audio)
            ws.send_text({
                "type": "config",
                "voice": "chatterbox:aither",
                "ear_qa": "gate_reroll",
                "max_rerolls": 2,
                "return_phonemes": True,
                "barge_in": True,
                "binary_audio": True,
                "system_prompt": "Be concise.",
                "language": "en",
            })
            ack = _read_ws_json(ws)
            assert ack["type"] == "config.ack"
            assert ack["config"]["voice"] == "chatterbox:aither"

            # Stream binary PCM16 speech (0.45 s) + trailing silence (0.70 s) in 32 ms frames
            pcm_stream = _tone_pcm16(0.45, freq_hz=(440.0, 880.0), amplitude=0.25) + _silence_pcm16(0.70)
            for i in range(0, len(pcm_stream), 1024):
                ws.send_binary(pcm_stream[i : i + 1024])

            events, binaries = _collect_until(ws, "turn.done", timeout=8.0)
            ev_types = [e["type"] for e in events]
            assert "vad.speech_start" in ev_types
            assert "stt.final" in ev_types
            assert "tts.chunk" in ev_types
            assert ev_types[-1] == "turn.done"

            stt_ev = next(e for e in events if e["type"] == "stt.final")
            assert stt_ev["text"] == "Aither, run diagnostics"
            assert stt_ev["latency_ms"] >= 0.0

            tts_chunks = [e for e in events if e["type"] == "tts.chunk"]
            assert len(tts_chunks) == 2
            assert tts_chunks[0]["text"] == "Systems nominal."
            assert tts_chunks[1]["text"] == "Ready for orders."
            for ch in tts_chunks:
                assert ch["sample_rate"] == 24000
                assert ch["duration_s"] > 0
                assert ch["ear_verdict"]["passed"] is True
                assert len(ch["phones"]) == 2
                raw_wav = base64.b64decode(ch["audio_base64"])
                assert raw_wav[:4] == b"RIFF"

            # binary_audio=True also pushed matching raw WAV binary frames
            assert len(binaries) == 2
            assert all(b[:4] == b"RIFF" for b in binaries)

            # Verify Chatterbox received the call (not Kokoro)
            assert len(eng._chatterbox_engine.calls) == 2
            assert len(eng._kokoro_engine.calls) == 0

            ws.send_close(1000, "done")
        finally:
            ws.close()

        # Wait briefly for server cleanup and verify zero active sessions & zero leaked Bonsai slots
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if plane.duplex_tracker.active_count() == 0:
                break
            time.sleep(0.05)
        assert plane.duplex_tracker.active_count() == 0
        assert plane.scheduler.snapshot()["active_count"] == 0

        # Verify metadata-only Flux SSE events (zero audio/text/prompt leakage!)
        recent = plane.flux.recent(64)
        ev_names = [e["event"] for e in recent]
        assert "audio.duplex_start" in ev_names
        assert "audio.duplex_turn" in ev_names
        assert "audio.duplex_end" in ev_names
        serialized = json.dumps(recent)
        assert "Aither, run diagnostics" not in serialized
        assert "Systems nominal" not in serialized
        assert "Be concise" not in serialized


def test_e2e_duplex_text_turn_and_manual_commit():
    with _running_duplex_server(
        reply_text="Confirmed. Standing by.",
        whisper_text="Manual commit audio",
    ) as (_eng, _plane, host, port):
        ws = dup.ws_client_connect(host, port, "/v1/audio/duplex")
        try:
            assert _read_ws_json(ws)["type"] == "session.ready"

            # 1. text_turn without any mic audio
            ws.send_text({"type": "text_turn", "text": "Give me a quick check."})
            evs, _ = _collect_until(ws, "turn.done")
            assert [e["type"] for e in evs].count("tts.chunk") == 2
            assert not any(e["type"] == "stt.final" for e in evs)

            # 2. Partial speech (< hangover) + commit forces end-of-utterance immediately
            pcm = _tone_pcm16(0.256, freq_hz=500.0, amplitude=0.25)
            for i in range(0, len(pcm), 1024):
                ws.send_binary(pcm[i : i + 1024])
            ws.send_text({"type": "commit"})
            evs2, _ = _collect_until(ws, "turn.done")
            stt = next(e for e in evs2 if e["type"] == "stt.final")
            assert stt["text"] == "Manual commit audio"
            assert any(e["type"] == "tts.chunk" for e in evs2)
        finally:
            ws.send_close(1000)
            ws.close()


def test_e2e_duplex_barge_in_cancels_mid_speech_via_vad_and_cancel():
    with _running_duplex_server(
        reply_text="First chunk speaking slowly. Second chunk must be cancelled. Third chunk never spoken.",
        whisper_text="Interrupting now",
    ) as (eng, plane, host, port):
        # Gate Kokoro on chunk index 0 so we can barge in while AI is actively speaking
        eng._kokoro_engine.chunk_gate = threading.Event()
        eng._kokoro_engine.chunk_started = threading.Event()
        eng._kokoro_engine.gate_on_call_index = 0

        ws = dup.ws_client_connect(host, port, "/v1/audio/duplex")
        try:
            assert _read_ws_json(ws)["type"] == "session.ready"
            ws.send_text({"type": "config", "voice": "kokoro:af_heart", "barge_in": True})
            assert _read_ws_json(ws)["type"] == "config.ack"

            # Start Turn 1 via text_turn -> pauses inside chunk 0 synthesis
            ws.send_text({"type": "text_turn", "text": "Tell me a long story."})
            assert eng._kokoro_engine.chunk_started.wait(timeout=4.0)

            # Barge in mid-speech using real binary PCM16 voice-band audio (>128 ms)!
            barge_pcm = _tone_pcm16(0.20, freq_hz=480.0, amplitude=0.28)
            for i in range(0, len(barge_pcm), 1024):
                ws.send_binary(barge_pcm[i : i + 1024])

            evs_bi, _ = _collect_until(ws, "duplex.barge_in", timeout=4.0)
            assert any(e["type"] == "duplex.barge_in" for e in evs_bi)

            # Unblock the paused TTS call from Turn 1 -> its result MUST be dropped, and chunk 1/2 MUST NOT run
            eng._kokoro_engine.chunk_gate.set()
            time.sleep(0.15)
            assert len(eng._kokoro_engine.calls) == 1, f"Cancelled turn synthesized extra chunks: {eng._kokoro_engine.calls}"

            # Also verify explicit {"type": "cancel"} on a second gated turn
            eng._kokoro_engine.chunk_gate = threading.Event()
            eng._kokoro_engine.chunk_started = threading.Event()
            eng._kokoro_engine.gate_on_call_index = 1
            ws.send_text({"type": "text_turn", "text": "Another long response."})
            assert eng._kokoro_engine.chunk_started.wait(timeout=4.0)
            ws.send_text({"type": "cancel"})
            evs_cancel, _ = _collect_until(ws, "duplex.barge_in", timeout=4.0)
            assert evs_cancel[-1]["reason"] == "client_cancel"
            eng._kokoro_engine.chunk_gate.set()
            time.sleep(0.15)
            assert len(eng._kokoro_engine.calls) == 2
        finally:
            ws.send_close(1000)
            ws.close()

        # Verify Flux recorded audio.duplex_barge_in and zero slots leaked
        ev_names = [e["event"] for e in plane.flux.recent(64)]
        assert "audio.duplex_barge_in" in ev_names
        assert plane.scheduler.snapshot()["active_count"] == 0


def test_e2e_duplex_ear_qa_fail_injects_self_correction_into_history():
    with _running_duplex_server(
        reply_text="AitherOS is ready.",
        ear_pass=False,
    ) as (eng, _plane, host, port):
        ws = dup.ws_client_connect(host, port, "/v1/audio/duplex")
        try:
            assert _read_ws_json(ws)["type"] == "session.ready"
            ws.send_text({"type": "config", "voice": "kokoro:af_heart", "ear_qa": "gate_reroll", "max_rerolls": 2})
            assert _read_ws_json(ws)["type"] == "config.ack"

            # Turn 1: Ear QA fails -> must emit ear.self_correction AND inject [EAR_QA_SELF_CORRECTION] into history
            ws.send_text({"type": "text_turn", "text": "Introduce yourself."})
            evs1, _ = _collect_until(ws, "turn.done")
            chunk_ev = next(e for e in evs1 if e["type"] == "tts.chunk")
            assert chunk_ev["ear_verdict"]["passed"] is False

            corr_ev = next(e for e in evs1 if e["type"] == "ear.self_correction")
            assert corr_ev["verdict"]["passed"] is False
            assert "[EAR_QA_SELF_CORRECTION]" in corr_ev["note"]

            # Turn 2: verify [EAR_QA_SELF_CORRECTION] is present in the messages passed to Bonsai LLM!
            ws.send_text({"type": "text_turn", "text": "Say that again clearly."})
            _collect_until(ws, "turn.done")
            assert len(eng.received_messages) >= 2
            turn2_msgs = eng.received_messages[1]
            assert any(
                "[EAR_QA_SELF_CORRECTION]" in str(m.get("content") or "")
                for m in turn2_msgs
            ), f"Self-correction not injected into session history: {turn2_msgs}"
        finally:
            ws.send_close(1000)
            ws.close()


def test_e2e_duplex_abrupt_disconnect_releases_slots_and_sessions():
    with _running_duplex_server(
        reply_text="Holding chunk one. Never reaching chunk two.",
    ) as (eng, plane, host, port):
        eng._kokoro_engine.chunk_gate = threading.Event()
        eng._kokoro_engine.chunk_started = threading.Event()
        eng._kokoro_engine.gate_on_call_index = 0

        ws = dup.ws_client_connect(host, port, "/v1/audio/duplex")
        assert _read_ws_json(ws)["type"] == "session.ready"
        assert plane.duplex_tracker.active_count() == 1

        ws.send_text({"type": "text_turn", "text": "Start talking then drop."})
        assert eng._kokoro_engine.chunk_started.wait(timeout=4.0)

        # Abruptly close TCP socket without sending WS CLOSE frame
        ws.close()
        eng._kokoro_engine.chunk_gate.set()

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if plane.duplex_tracker.active_count() == 0 and plane.scheduler.snapshot()["active_count"] == 0:
                break
            time.sleep(0.05)

        assert plane.duplex_tracker.active_count() == 0
        assert plane.scheduler.snapshot()["active_count"] == 0


# ---------------------------------------------------------------------------
# 4. Omni-Duplex Tests (Speculative Rant, 0ms Backchannels, Dual Vision, Self-Ear)
# ---------------------------------------------------------------------------

def test_vad_rant_speech_tick_and_micro_pause():
    vad = EnergySpectralVAD(
        sample_rate=16000,
        frame_ms=32,
        min_speech_ms=160,
        silence_hangover_ms=1200,
        micro_pause_ms=320,
        speech_tick_ms=480,
    )
    speech1 = _tone_pcm16(0.70, freq_hz=(440.0, 880.0), amplitude=0.25)
    brief_pause = _silence_pcm16(0.45)  # >320ms micro_pause, <1200ms hangover!
    speech2 = _tone_pcm16(0.45, freq_hz=(440.0, 880.0), amplitude=0.25)
    final_sil = _silence_pcm16(1.35)

    evs = vad.feed(speech1 + brief_pause + speech2 + final_sil)
    types = [e.type for e in evs]
    assert "speech_start" in types
    assert "speech_tick" in types, f"Expected non-destructive speech_tick, got {types}"
    assert "micro_pause" in types, f"Expected non-destructive micro_pause, got {types}"
    assert types.count("speech_end") == 1, f"Mid-rant brief pause must NOT prematurely split utterance: {types}"
    end_ev = [e for e in evs if e.type == "speech_end"][0]
    assert end_ev.duration_s >= 2.5


def test_omni_binary_frame_demux_and_vision_ring_dedupe():
    fake_jpg = b"\xff\xd8\xff\xe0" + (b"\x11\x22\x33\x44" * 64)
    fake_png = b"\x89PNG\r\n\x1a\n" + (b"\xaa\xbb\xcc\xdd" * 64)
    raw_pcm = _tone_pcm16(0.064, freq_hz=440.0, amplitude=0.2)

    ch_s, body_s, mime_s = dup.split_omni_binary_frame(bytes([dup.OMNI_CHAN_SCREEN]) + fake_jpg)
    assert ch_s == "screen" and body_s == fake_jpg and mime_s == "image/jpeg"

    ch_w, body_w, mime_w = dup.split_omni_binary_frame(bytes([dup.OMNI_CHAN_WEBCAM]) + fake_png)
    assert ch_w == "webcam" and body_w == fake_png and mime_w == "image/png"

    ch_a, body_a, _ = dup.split_omni_binary_frame(raw_pcm)
    assert ch_a == "audio" and body_a == raw_pcm

    ring = dup.VisionRingBuffer(max_per_channel=2, ttl_s=30.0)
    r1 = ring.push("screen", fake_jpg, mime="image/jpeg")
    r2 = ring.push("screen", fake_jpg, mime="image/jpeg")  # identical -> deduped!
    r3 = ring.push("webcam", fake_png, mime="image/png")
    assert r1["changed"] is True
    assert r2["changed"] is False
    assert r3["changed"] is True
    parts, meta = ring.build_multimodal_parts(max_screen=1, max_webcam=1)
    assert len(meta) == 2
    assert {m["source"] for m in meta} == {"screen", "webcam"}
    img_parts = [p for p in parts if p.get("type") == "image_url"]
    assert len(img_parts) == 2
    assert img_parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert img_parts[1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_backchannel_bank_0ms_cache_and_attenuation():
    bank = dup.BackchannelBank(gain_db=-6.0)
    tts_calls: list[str] = []
    loud_wav = dup.pcm16_to_wav(_tone_pcm16(0.25, freq_hz=440.0, amplitude=0.6), sample_rate=24000)

    def _fake_tts(text_in: str, **_kw):
        tts_calls.append(text_in)
        return {"ok": True, "audio_bytes": loud_wav, "sample_rate": 24000, "duration_s": 0.25, "voice": "chatterbox:aither"}

    c1 = bank.next_clip(_fake_tts, voice="chatterbox:aither", kind="ack")
    assert c1 is not None and c1["cached"] is False
    assert len(tts_calls) == 1

    # Verify -6 dB attenuation reduced peak amplitude by ~50%
    def _peak(wb: bytes) -> int:
        with wave.open(io.BytesIO(wb), "rb") as wf:
            arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
            return int(np.max(np.abs(arr)))

    assert _peak(c1["audio_bytes"]) < int(_peak(loud_wav) * 0.65)

    # Next call should hit hot RAM cache (0ms, zero new TTS calls!)
    c2 = bank.next_clip(_fake_tts, voice="chatterbox:aither", kind="ack")
    assert c2 is not None and c2["cached"] is True
    assert len(tts_calls) == 1


def test_omni_ws_rant_speculation_backchannel_and_draft_reuse():
    with _running_duplex_server(
        reply_text="On it, fixing the deploy script right now.",
        whisper_text="Hey Aither fix the deploy script and restart the stage and",
    ) as (eng, _plane, host, port):
        ws = dup.ws_client_connect(host, port, "/v1/omni/duplex")
        try:
            ready = _read_ws_json(ws)
            assert ready["type"] == "session.ready" and ready["omni_mode"] is True
            assert ready["config"]["rant_mode"] is True
            assert ready["config"]["backchannel"] is True

            ws.send_text({
                "type": "config",
                "backchannel_cooldown_s": 0.2,
                "rant_hangover_ms": 960,
                "micro_pause_ms": 256,
                "speech_tick_ms": 480,
            })
            assert _read_ws_json(ws)["type"] == "config.ack"

            # Speak 0.65s then pause 0.35s (triggers micro_pause -> stt.partial + intent.speculative + backchannel.audio + speculative.draft!)
            speech = _tone_pcm16(0.65, freq_hz=(440.0, 880.0), amplitude=0.26)
            mid_pause = _silence_pcm16(0.36)
            ws.send_binary(speech + mid_pause)

            pre_events: list[dict[str, Any]] = []
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                try:
                    ev = _read_ws_json(ws, timeout=0.6)
                    pre_events.append(ev)
                    types_now = {e["type"] for e in pre_events}
                    if {"stt.partial", "intent.speculative", "backchannel.audio", "speculative.draft"} <= types_now:
                        break
                except socket.timeout:
                    break

            pre_types = {e["type"] for e in pre_events}
            assert "stt.partial" in pre_types, f"Missing stt.partial: {pre_events}"
            assert "intent.speculative" in pre_types, f"Missing intent.speculative: {pre_events}"
            assert "backchannel.audio" in pre_types, f"Missing backchannel.audio: {pre_events}"
            assert "speculative.draft" in pre_types, f"Missing speculative.draft: {pre_events}"
            llm_calls_before_commit = len(eng.received_messages)
            assert llm_calls_before_commit == 1

            # Now finish silence to commit the turn -> MUST reuse speculative draft with ZERO extra LLM call!
            ws.send_binary(_silence_pcm16(0.90))
            commit_events, _ = _collect_until(ws, "turn.done", timeout=5.0)
            ic = next(e for e in commit_events if e["type"] == "intent.commit")
            assert ic["speculative_hit"] is True
            done_ev = next(e for e in commit_events if e["type"] == "turn.done")
            assert done_ev["speculative_hit"] is True
            assert len(eng.received_messages) == llm_calls_before_commit
        finally:
            ws.send_close(1000)
            ws.close()


def test_omni_ws_parallel_screen_and_webcam_vision_fusion():
    fake_jpg = b"\xff\xd8\xff\xe0" + (b"\x55\x66\x77\x88" * 48)
    fake_png = b"\x89PNG\r\n\x1a\n" + (b"\x99\xaa\xbb\xcc" * 48)
    with _running_duplex_server(
        reply_text="I see the terminal error on your screen and your reaction on webcam.",
    ) as (eng, _plane, host, port):
        # Verify GET /v1/omni/status
        with urllib.request.urlopen(f"http://{host}:{port}/v1/omni/status", timeout=5) as r:
            st = json.loads(r.read().decode())
        assert st["ok"] is True and st["omni_duplex_ready"] is True

        ws = dup.ws_client_connect(host, port, "/v1/omni/duplex")
        try:
            assert _read_ws_json(ws)["type"] == "session.ready"

            # Stream screen frame via tagged binary (0x02) AND webcam frame via tagged binary (0x03)
            ws.send_binary(bytes([dup.OMNI_CHAN_SCREEN]) + fake_jpg)
            va1 = _read_ws_json(ws)
            assert va1["type"] == "vision.accepted" and va1["source"] == "screen" and va1["changed"] is True

            ws.send_binary(bytes([dup.OMNI_CHAN_WEBCAM]) + fake_png)
            va2 = _read_ws_json(ws)
            assert va2["type"] == "vision.accepted" and va2["source"] == "webcam" and va2["changed"] is True

            ws.send_text({"type": "text_turn", "text": "Fix what I am looking at right now."})
            evs, _ = _collect_until(ws, "turn.done", timeout=5.0)
            ic = next(e for e in evs if e["type"] == "intent.commit")
            assert len(ic["vision_frames"]) == 2
            assert {vf["source"] for vf in ic["vision_frames"]} == {"screen", "webcam"}

            # Verify both image_url parts were fused into the live multimodal message sent to Bonsai/mmproj!
            last_user = eng.received_messages[-1][-1]
            assert isinstance(last_user["content"], list)
            img_parts = [p for p in last_user["content"] if isinstance(p, dict) and p.get("type") == "image_url"]
            assert len(img_parts) == 2
        finally:
            ws.send_close(1000)
            ws.close()


def test_omni_ws_parallel_self_listen_correction_and_action_result():
    with _running_duplex_server(
        reply_text="AitherOS omni plane is live.",
        ear_pass=True,
    ) as (eng, _plane, host, port):
        # Attach a failing live phoneme verifier to simulate catching a mispronunciation mid-output!
        eng._phoneme_engine.verify_text = lambda wav, expected_text="", **_kw: {
            "passed": False,
            "failed_tokens": [{"token": "AitherOS", "reason": "mispronounced"}],
            "repair_hint": "pronounce Eigh-ther O S",
        }
        ws = dup.ws_client_connect(host, port, "/v1/omni/duplex")
        try:
            assert _read_ws_json(ws)["type"] == "session.ready"
            # Disable blocking TTS ear_qa so parallel self_listen_live runs asynchronously on outgoing WAV!
            ws.send_text({"type": "config", "ear_qa": "off", "self_listen_live": True, "vision": False})
            assert _read_ws_json(ws)["type"] == "config.ack"

            # Inject a Plane 2 background action completion mid-session
            ws.send_text({"type": "action.result", "tool": "deploy", "summary": "live.agentvs.ai restarted clean", "ok": True})
            ack = _read_ws_json(ws)
            assert ack["type"] == "action.result.ack" and ack["tool"] == "deploy"

            ws.send_text({"type": "text_turn", "text": "Status report."})
            evs, _ = _collect_until(ws, "turn.done", timeout=5.0)
            # Collect async self.correction arriving right after tts.chunk / turn.done
            corr = next((e for e in evs if e["type"] == "self.correction"), None)
            if corr is None:
                deadline = time.monotonic() + 2.5
                while time.monotonic() < deadline:
                    try:
                        ev = _read_ws_json(ws, timeout=0.4)
                        if ev.get("type") == "self.correction":
                            corr = ev
                            break
                    except socket.timeout:
                        break
            assert corr is not None and corr["parallel"] is True
            assert "[SELF_LISTEN_CORRECTION]" in corr["note"]

            # Next turn must see BOTH [BACKGROUND_ACTION_RESULT] and [SELF_LISTEN_CORRECTION] in history!
            ws.send_text({"type": "text_turn", "text": "Confirmed?"})
            _collect_until(ws, "turn.done", timeout=5.0)
            t2_msgs = eng.received_messages[-1]
            joined = "\n".join(str(m.get("content") or "") for m in t2_msgs)
            assert "[BACKGROUND_ACTION_RESULT tool=deploy ok=True" in joined
            assert "[SELF_LISTEN_CORRECTION]" in joined

            ws.send_text({"type": "omni.status"})
            st_ev = _read_ws_json(ws)
            assert st_ev["type"] == "omni.status"
            assert st_ev["speculative"]["self_corrections"] >= 1
            assert st_ev["speculative"]["action_results_ingested"] == 1
        finally:
            ws.send_close(1000)
            ws.close()


def test_nitrous_ws_full_8_pillars_shutter_ambient_truth_resume():
    with _running_duplex_server(
        reply_text="It's deployed and all done.",
        ear_pass=True,
    ) as (eng, _plane, host, port):
        ws = dup.ws_client_connect(host, port, "/v1/nitrous/duplex")
        try:
            ready = _read_ws_json(ws)
            assert ready["type"] == "session.ready"
            assert ready["nitrous_mode"] is True
            assert ready["dsp_backend"] == "c_native"
            sid = ready["session_id"]
            rtok = ready["resume_token"]
            assert sid.startswith("nitrous-") and len(rtok) >= 16

            # Pillar #5: Shutter blocks muted channel immediately
            ws.send_text({"type": "shutter.set", "webcam": False, "screen": True})
            sh = _read_ws_json(ws)
            assert sh["type"] == "shutter.state" and sh["shutter"]["webcam"] is False
            ws.send_binary(bytes([dup.OMNI_CHAN_WEBCAM]) + b"\xff\xd8\xff\xe0" + b"\x00" * 64)
            dropped = _read_ws_json(ws)
            assert dropped["type"] == "vision.dropped" and dropped["reason"] == "shutter_closed"

            # Pillar #8: Public ambient mode -> haptic backchannel, zero audible backchannel
            ws.send_text({"type": "ambient.set", "mode": "public"})
            amb = _read_ws_json(ws)
            assert amb["type"] == "ambient.state" and amb["mode"] == "public"

            # Pillar #4: Speculative probe planner + Tier-2 approval gate on mid-rant irreversible verb
            ws.send_text({"type": "rant.append", "text": "hey check the git status and fleet spark nodes then deploy to prod"})
            got_types = []
            spec_ev = None
            haptic_ev = None
            appr_ev = None
            for _ in range(6):
                try:
                    ev = _read_ws_json(ws, timeout=0.6)
                    got_types.append(ev.get("type"))
                    if ev.get("type") == "intent.speculative":
                        spec_ev = ev
                    elif ev.get("type") == "backchannel.haptic":
                        haptic_ev = ev
                    elif ev.get("type") == "action.approval_required":
                        appr_ev = ev
                except socket.timeout:
                    break
            assert spec_ev is not None and "git_status" in spec_ev["probes"] and spec_ev["action_tier"] == 2
            assert appr_ev is not None and "deploy" in appr_ev["verbs"]
            assert haptic_ev is not None and haptic_ev["pattern"] == "acting"
            assert "backchannel.audio" not in got_types

            # Pillar #6: Truth-Grounding Gate blocks bluffing "it's deployed" while action is pending
            ws.send_text({"type": "action.status", "action_id": "deploy_prod", "status": "pending"})
            assert _read_ws_json(ws)["type"] == "action.status.ack"
            ws.send_text({"type": "commit"})
            evs, _ = _collect_until(ws, "turn.done", timeout=5.0)
            gated = next((e for e in evs if e.get("type") == "truth.gated"), None)
            tts = next((e for e in evs if e.get("type") == "tts.chunk"), None)
            assert gated is not None and gated["reason"] == "plane2_action_pending"
            assert tts is not None and "still running" in tts["text"]
            assert isinstance(tts.get("waveform_qa"), dict)
        finally:
            ws.send_close(1000)
            ws.close()

        # Pillar #7: Disconnect and reconnect on a brand-new socket with session.resume!
        ws2 = dup.ws_client_connect(host, port, "/v1/nitrous/duplex")
        try:
            assert _read_ws_json(ws2)["type"] == "session.ready"
            ws2.send_text({"type": "session.resume", "session_id": sid, "resume_token": rtok})
            res = _read_ws_json(ws2)
            assert res["type"] == "session.resumed"
            assert res["session_id"] == sid
            assert res["history_turns"] >= 2
            assert res["ambient_mode"] == "public"
            assert res["shutter"]["webcam"] is False
        finally:
            ws2.send_close(1000)
            ws2.close()


