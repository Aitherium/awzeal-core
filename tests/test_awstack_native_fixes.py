#!/usr/bin/env python3
"""Regression tests for native C/Python hardening and cross-stack awvoice/awdk duplex compatibility."""
from __future__ import annotations

import ctypes
import io
import json
import math
import shutil
import struct
import subprocess
import threading
import time
import wave
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import awzeal_audio_engine as audio_eng
import awzeal_duplex as dup
import awzeal_nitrous as nitrous
import awzeal_phoneme_engine as phone_eng
import awzeal_plane as ap
import awzeal_serve as srv_mod
from awzeal_3fs_kv import Awzeal3FSKVStore

REPO_ROOT = Path(__file__).resolve().parent.parent


class _StubDuplexEngine:
    alias = "aither-zeal-test"
    ctx = 4096
    threads = 1
    arena_used_mb = 1.0
    load_ms = 1.0
    mmproj_path = None
    mmproj_ready = False
    extra_aliases: list[str] = []
    vocab_size = 1024
    _cuda_lib = None
    _stop = False

    def __init__(self) -> None:
        self.num_slots = 2
        self._slot_meta = {i: {"id": i, "state": "idle", "filename": None, "bytes": 0} for i in range(2)}
        self.received_texts: list[str] = []

    def generate_stream(self, messages, max_tokens=64, **kwargs):
        user_txt = " ".join(str(m.get("content") or "") for m in messages if m.get("role") == "user")
        self.received_texts.append(user_txt)
        yield "Ack from awzeal.", 8, 4, 0.01, 0.01


def _read_until(ws: dup.WebSocketConnection, stop_type: str, timeout: float = 5.0) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        frame = ws.read_frame(timeout=max(0.05, deadline - time.monotonic()))
        if frame is None:
            break
        op, payload = frame
        if op == dup.WS_OP_TEXT:
            msg = json.loads(payload.decode("utf-8"))
            out.append(msg)
            if msg.get("type") == stop_type:
                return out
    raise AssertionError(f"Timed out waiting for {stop_type!r}; saw {[m.get('type') for m in out]}")


def test_duplex_accepts_awvoice_control_frame_aliases() -> None:
    """awvoice.duplex.AwzealDuplexClient sends 'text', 'barge_in', and 'flush' frames."""
    eng = _StubDuplexEngine()
    plane = ap.AwzealControlPlane(eng)
    handler = srv_mod.make_handler(eng, plane, no_auth=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    host, port = srv.server_address
    try:
        ws = dup.ws_client_connect(host, port, "/v1/audio/duplex")
        try:
            ready = json.loads(ws.read_frame(timeout=5.0)[1].decode("utf-8"))
            assert ready["type"] == "session.ready"

            # 1. 'text' alias works identically to 'text_turn'
            ws.send_text({"type": "text", "text": "Hello via awvoice alias"})
            evs = _read_until(ws, "turn.done")
            done_ev = next(e for e in evs if e.get("type") == "turn.done")
            assert done_ev["cancelled"] is False
            assert not any(e.get("type") == "error" and e.get("stage") != "tts" for e in evs)
            assert any("Hello via awvoice alias" in t for t in eng.received_texts)

            # 2. 'barge_in' alias works identically to 'cancel' (never returns 'Unknown control frame type')
            ws.send_text({"type": "barge_in"})
            b_evs = _read_until(ws, "duplex.barge_in")
            assert not any(e.get("type") == "error" for e in b_evs)

            # 3. 'flush' alias works identically to 'commit' without error
            ws.send_text({"type": "flush"})
            ws.send_text({"type": "ping"})
            p_evs = _read_until(ws, "pong")
            assert not any(e.get("type") == "error" for e in p_evs)
        finally:
            ws.send_close(1000)
            ws.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_3fs_kv_store_fails_closed_after_close(tmp_path: Path) -> None:
    store = Awzeal3FSKVStore(str(tmp_path / "slab"), max_disk_bytes=8 * 1024 * 1024)
    store.put(b"k1", b"payload-1234", lora_key=1)
    assert store.get(b"k1", lora_key=1) == b"payload-1234"
    store.close()
    store.close()  # idempotent

    with pytest.raises(RuntimeError, match="closed"):
        store.put(b"k2", b"should-fail")
    with pytest.raises(RuntimeError, match="closed"):
        store.get(b"k1", lora_key=1)
    with pytest.raises(RuntimeError, match="closed"):
        store.exists(b"k1", lora_key=1)
    with pytest.raises(RuntimeError, match="closed"):
        store.delete(b"k1", lora_key=1)
    with pytest.raises(RuntimeError, match="closed"):
        store.sync_footer()


def test_nitrous_c_native_discovery_and_nan_resilience() -> None:
    dsp = nitrous.NitrousDSP(sample_rate=16000)
    assert dsp.backend == "c_native"
    # Feed NaN/Inf samples into far-end reference — clampf must sanitize rather than poison NLMS
    bad_far = np.array([math.nan, math.inf, -math.inf, 0.25] * 128, dtype=np.float32)
    written = dsp.feed_far_end_float(bad_far, src_sample_rate=24000)
    assert written > 0
    mic_pcm16 = b"\x00\x00" * 512
    cleaned_pcm16, aec, prosody = dsp.process_mic_pcm16(mic_pcm16)
    assert len(cleaned_pcm16) == len(mic_pcm16)
    assert math.isfinite(float(aec["erle_db"]))
    assert math.isfinite(float(prosody["rms_db"]))


def test_stillness_decide_fails_closed_on_nan_and_null() -> None:
    lib_path = REPO_ROOT / "build" / "libawzeal_stillness_cpu.so"
    if not lib_path.is_file():
        pytest.skip("libawzeal_stillness_cpu.so not built")

    class _Policy(ctypes.Structure):
        _fields_ = [
            ("max_k", ctypes.c_int),
            ("halt_prob", ctypes.c_double),
            ("halt_energy", ctypes.c_double),
            ("abstain_prob", ctypes.c_double),
            ("abstain_energy", ctypes.c_double),
        ]

    lib = ctypes.CDLL(str(lib_path))
    lib.awz_stillness_decide.argtypes = [ctypes.POINTER(_Policy), ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.awz_stillness_decide.restype = ctypes.c_int

    AWZ_STILL_ABSTAIN = 3
    pol = _Policy(max_k=3, halt_prob=0.72, halt_energy=0.35, abstain_prob=0.45, abstain_energy=0.56)
    # NaN / Inf at max_k MUST abstain (never fall through to AWZ_STILL_ANSWER)
    assert lib.awz_stillness_decide(ctypes.byref(pol), 3, float("nan"), 0.1) == AWZ_STILL_ABSTAIN
    assert lib.awz_stillness_decide(ctypes.byref(pol), 3, 0.9, float("nan")) == AWZ_STILL_ABSTAIN
    assert lib.awz_stillness_decide(ctypes.byref(pol), 1, float("inf"), 0.1) == AWZ_STILL_ABSTAIN
    assert lib.awz_stillness_decide(None, 1, 0.9, 0.1) == AWZ_STILL_ABSTAIN


def test_audio_and_phoneme_wav_resample_without_scipy() -> None:
    buf = io.BytesIO()
    sr = 24000
    n = sr // 4  # 0.25s at 24 kHz -> 4000 samples at 16 kHz
    pcm = struct.pack(f"<{n}h", *(int(12000 * math.sin(2.0 * math.pi * 440.0 * i / sr)) for i in range(n)))
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)
    wav_bytes = buf.getvalue()

    samples_a, dur_a = audio_eng.load_wav_pcm16k(wav_bytes)
    assert abs(dur_a - 0.25) < 0.01
    assert abs(len(samples_a) - 4000) <= 4
    assert np.all(np.isfinite(samples_a))

    samples_p, dur_p, stats_p = phone_eng.decode_audio_to_16k(wav_bytes)
    assert abs(dur_p - 0.25) < 0.01
    assert abs(len(samples_p) - 4000) <= 4
    assert stats_p["rms"] > 0.1


def test_hybrid_moe_o3_avx2_aligned_pool_no_segfault(tmp_path: Path) -> None:
    gcc = shutil.which("gcc")
    if not gcc:
        pytest.skip("gcc unavailable")
    bin_path = tmp_path / "test_hybrid_moe"
    comp = subprocess.run(
        [
            gcc, "-O3", "-std=c11", "-mavx2", "-mfma", "-mf16c", "-pthread",
            "-Wall", "-Wextra", "-Werror", "-Isrc",
            "tests/test_hybrid_moe.c", "src/cpu/awzeal_cpu_moe.c",
            "-lm", "-o", str(bin_path),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert comp.returncode == 0, comp.stderr
    run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "64 checks passed, 0 failed" in run.stdout
