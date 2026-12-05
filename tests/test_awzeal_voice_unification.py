"""Tests for P1 awzeal Plane-1 Voice unification:
- Startup BackchannelBank auto-prewarm (_prewarm_backchannel_bank) -> cached_clips > 0
- --embed-lib /opt/awzeal/out-bonsai/libawzeal_embed.so arg parsing & 40-audio-ear.conf staging
"""
from __future__ import annotations

import io
import json
import sys
import threading
import urllib.request
import wave
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, "/opt/awzeal")

import awzeal_serve
from awzeal_duplex import BackchannelBank


def _tiny_wav_bytes(sample_rate: int = 24000, frames: int = 1200) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(b"\x01\x02" * frames)
    return buf.getvalue()


class _FakeTTSEngine:
    def __init__(self, *, fail: bool = False, sample_rate: int = 24000) -> None:
        self.loaded = True
        self.fail = fail
        self.sample_rate = sample_rate
        self.calls: list[tuple[str, str]] = []

    def synthesize(self, text: str, *, voice: str = "aither", speed: float = 1.0, **kwargs):
        self.calls.append((voice, text))
        if self.fail:
            raise RuntimeError("simulated TTS failure")
        return {
            "ok": True,
            "audio_bytes": _tiny_wav_bytes(self.sample_rate),
            "sample_rate": self.sample_rate,
            "duration_s": 0.05,
            "voice": voice,
        }


class _FakeAudioSched:
    def __init__(self) -> None:
        self.lanes: list[int] = []
        self.released = 0

    def acquire(self, lane: int):
        self.lanes.append(lane)
        return True, 0.0

    def release(self) -> None:
        self.released += 1


def test_backchannel_auto_prewarm_chatterbox_populates_cache():
    bank = BackchannelBank(gain_db=-6.0)
    assert bank.status()["cached_clips"] == 0

    cb = _FakeTTSEngine()
    eng = SimpleNamespace(_chatterbox_engine=cb, _kokoro_engine=None)
    sched = _FakeAudioSched()
    plane = SimpleNamespace(audio_scheduler=sched)

    warmed = awzeal_serve._prewarm_backchannel_bank(
        eng,
        plane,
        bank=bank,
        async_bg=False,
    )
    st = bank.status()
    assert warmed > 0
    assert st["cached_clips"] == warmed
    assert st["voices"] == ["chatterbox:aither"]
    assert len(sched.lanes) == warmed
    assert sched.released == warmed
    assert all(l == awzeal_serve.EMBED_LANE_P1 for l in sched.lanes)


def test_backchannel_auto_prewarm_falls_back_to_kokoro_when_chatterbox_fails():
    bank = BackchannelBank(gain_db=-6.0)
    cb = _FakeTTSEngine(fail=True)
    ko = _FakeTTSEngine(fail=False)
    eng = SimpleNamespace(_chatterbox_engine=cb, _kokoro_engine=ko)

    warmed = awzeal_serve._prewarm_backchannel_bank(
        eng,
        plane=None,
        bank=bank,
        async_bg=False,
    )
    st = bank.status()
    assert warmed > 0
    assert st["cached_clips"] == warmed
    assert st["voices"] == ["kokoro:af_heart"]


def test_backchannel_auto_prewarm_async_thread_populates_omni_status():
    import awzeal_duplex

    bank = BackchannelBank(gain_db=-6.0)
    cb = _FakeTTSEngine()
    eng = SimpleNamespace(_chatterbox_engine=cb, _kokoro_engine=None)
    th = awzeal_serve._prewarm_backchannel_bank(eng, plane=None, bank=bank, async_bg=True)
    assert isinstance(th, threading.Thread)
    th.join(timeout=5.0)
    assert not th.is_alive()
    assert bank.status()["cached_clips"] > 0


def test_embed_lib_and_backchannel_args_and_service_dropin():
    ap = awzeal_serve.build_arg_parser()
    args = ap.parse_args([
        "--lib", "/opt/awzeal/out-bonsai/libawzeal_bonsai.so",
        "--model", "/models/Ternary-Bonsai-2.5-27B-PQ2_0.gguf",
        "--embed-lib", "/opt/awzeal/out-bonsai/libawzeal_embed.so",
        "--ontology-slab-dir", "/var/lib/awzeal/ontologies",
    ])
    assert args.embed_lib == "/opt/awzeal/out-bonsai/libawzeal_embed.so"
    assert args.ontology_slab_dir == "/var/lib/awzeal/ontologies"
    assert args.backchannel_prewarm is True

    args_off = ap.parse_args([
        "--lib", "/opt/awzeal/out-bonsai/libawzeal_bonsai.so",
        "--model", "/models/Ternary-Bonsai-2.5-27B-PQ2_0.gguf",
        "--no-backchannel-prewarm",
        "--backchannel-prewarm-voices", "chatterbox:aither,kokoro:af_heart",
    ])
    assert args_off.backchannel_prewarm is False
    assert args_off.backchannel_prewarm_voices == "chatterbox:aither,kokoro:af_heart"

    dropin = Path("/etc/systemd/system/aither-awzeal.service.d/40-audio-ear.conf")
    if dropin.is_file():
        txt = dropin.read_text(encoding="utf-8")
        assert "--embed-lib /opt/awzeal/out-bonsai/libawzeal_embed.so" in txt
        assert "--ontology-slab-dir /var/lib/awzeal/ontologies" in txt
