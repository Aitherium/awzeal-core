#!/usr/bin/env python3
"""Live RTX 5090 Parity, Zero-Copy Device-Pointer, & Benchmark Test Suite
for Plane 1 Native CUDA Phoneme Ear (`awzeal_phoneme.cu` + `awzeal_phoneme_engine.py`).

Run inside `<cuda12.9-trt10.13-devel-image>` with GPU:
  podman run --rm --device nvidia.com/gpu=all --security-opt label=disable \
    -v /opt/awzeal:/opt/awzeal:ro \
    -v /srv/aither-models:/srv/aither-models:ro \
    -v /path/to/config:/config:ro \
    -v /usr/local/lib/python3.11/site-packages:/pytest-deps:ro \
    -e PYTHONPATH=/pytest-deps:/opt/awzeal \
    <cuda12.9-trt10.13-devel-image> \
    python3 -B -m pytest -v -s /opt/awzeal/test_awzeal_phoneme.py
"""
from __future__ import annotations

import ctypes
import io
import json
import os
import sys
import time
import wave
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

sys.path.insert(0, "/opt/awzeal")
from awzeal_phoneme_engine import (
    DEFAULT_PHONEME_LIB,
    DEFAULT_PHONEME_MODEL,
    DEFAULT_PHONEME_VOCAB,
    PHONEME_FRAME_S,
    PHONEME_RATE,
    PhonemeEngine,
    audio_windows,
    ctc_collapse,
    ctc_segments,
    decode_audio_to_16k,
    judge_name,
    load_protected_lexicon,
    match_protected_tokens,
)

P3_WAV = Path(os.environ.get("AWZEAL_TEST_MEDIA_DIR", "/srv/awzeal-test-media"), "p3.wav")
P3_JSON = Path(os.environ.get("AWZEAL_TEST_MEDIA_DIR", "/srv/awzeal-test-media"), "p3.json")

# Reference IPA anchors from CPU PyTorch wav2vec2-lv-60-espeak-cv-ft on p3.wav
REF_PREFIX = ["aɪ", "m", "eɪ", "θ", "ɚ"]
REF_SUFFIX = ["eɪ", "θ", "ɚ", "k", "oʊ", "æ", "n", "d", "eɪ", "θ", "ɚ", "oʊ", "ɛ", "s"]


def _resolve_lexicon() -> str:
    for p in (
        "/config/voice_lexicon.yaml",
    ):
        if os.path.isfile(p):
            return p
    raise FileNotFoundError("voice_lexicon.yaml not mounted")


def _make_wav_bytes(samples: np.ndarray, sr: int = PHONEME_RATE) -> bytes:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


@pytest.fixture(scope="module")
def phoneme_engine():
    eng = PhonemeEngine(
        lib_path=DEFAULT_PHONEME_LIB,
        model_path=DEFAULT_PHONEME_MODEL,
        vocab_path=DEFAULT_PHONEME_VOCAB,
        lexicon_path=_resolve_lexicon(),
        idle_unload_s=0.0,
        resident=False,
    )
    try:
        yield eng
    finally:
        # Always release VRAM cleanly so running aither-awzeal is never starved
        eng.unload()
        eng.close()


def test_lexicon_parser_and_prefix_matching():
    lex_path = _resolve_lexicon()
    entries = load_protected_lexicon(lex_path)
    words = {e["word"] for e in entries}
    assert {"AitherOS", "Aither", "REN"}.issubset(words)

    aither_rule = next(e for e in entries if e["word"] == "Aither")
    assert aither_rule.get("prefix") is True
    assert "eɪ" in str(aither_rule.get("phones", ""))
    assert "aɪ ð ɚ" in (aither_rule.get("never_phones") or [])

    # Longest-match-first + CamelCase prefix compound matching
    m = match_protected_tokens(
        "AitherOS and AitherCert and AitherCore and Aitherial and REN",
        entries,
    )
    toks = [(x["token"], x["word"]) for x in m]
    assert toks == [
        ("AitherOS", "AitherOS"),
        ("AitherCert", "Aither"),
        ("AitherCore", "Aither"),
        ("REN", "REN"),
    ]


def test_ctc_decode_and_windowing():
    inv = {0: "<pad>", 1: "<s>", 2: "</s>", 3: "<unk>", 44: "eɪ", 52: "θ", 43: "ɚ"}
    ids = [0, 44, 44, 0, 52, 0, 43, 43, 43, 0]
    assert ctc_collapse(ids, inv) == ["eɪ", "θ", "ɚ"]
    segs = ctc_segments(ids, inv, frame_s=PHONEME_FRAME_S, offset=0.0)
    assert segs == [
        {"phone": "eɪ", "t0": 0.02, "t1": 0.06},
        {"phone": "θ", "t0": 0.08, "t1": 0.10},
        {"phone": "ɚ", "t0": 0.12, "t1": 0.18},
    ]

    wins = audio_windows(int(45.0 * PHONEME_RATE))
    assert len(wins) == 3
    for lo, hi, k0, k1 in wins:
        assert lo % 320 == 0
        assert hi > lo
        assert k1 > k0


def test_load_unload_vram_lifecycle(phoneme_engine: PhonemeEngine):
    st0 = phoneme_engine.status()
    assert st0["ready"] is True
    assert st0["loaded"] is False
    assert st0["vram_bytes"] == 0

    st1 = phoneme_engine.load()
    assert st1["loaded"] is True
    assert st1["vram_bytes"] > 300 * 1024 * 1024  # ~341 MiB weights + dequant buf
    weights_mib = st1["vram_bytes"] / (1024 * 1024)
    print(f"\n[VRAM] Loaded weights: {weights_mib:.2f} MiB ({st1['vram_bytes']:,} B)")

    st2 = phoneme_engine.unload()
    assert st2["loaded"] is False
    assert st2["vram_bytes"] == 0
    print("[VRAM] Unloaded cleanly: 0.00 MiB")

    # Reload for subsequent silicon parity tests
    st3 = phoneme_engine.load()
    assert st3["loaded"] is True
    assert st3["vram_bytes"] == st1["vram_bytes"]


def test_real_silicon_parity_and_benchmark_p3(phoneme_engine: PhonemeEngine):
    assert P3_WAV.is_file(), f"Missing {P3_WAV}"
    wav_bytes = P3_WAV.read_bytes()
    expected_text = json.loads(P3_JSON.read_text(encoding="utf-8"))["text"]

    # Cold warmup
    heard = phoneme_engine.hear(wav_bytes, filename="p3.wav")
    assert len(heard) >= 75, f"Unexpectedly short phoneme sequence: {heard}"

    # Exact IPA parity against CPU PyTorch reference prefix + suffix
    prefix_match = sum(a == b for a, b in zip(heard[: len(REF_PREFIX)], REF_PREFIX))
    suffix_match = sum(a == b for a, b in zip(heard[-len(REF_SUFFIX) :], REF_SUFFIX))
    anchor_total = len(REF_PREFIX) + len(REF_SUFFIX)
    anchor_hits = prefix_match + suffix_match
    parity_pct = 100.0 * anchor_hits / anchor_total

    print(f"\n[PARITY] p3.wav phones ({len(heard)}): {heard}")
    print(f"[PARITY] Anchor match: {anchor_hits}/{anchor_total} ({parity_pct:.1f}%)")
    assert heard[: len(REF_PREFIX)] == REF_PREFIX
    assert heard[-len(REF_SUFFIX) :] == REF_SUFFIX

    # Verify timeline() schema & alignment with hear()
    tl = phoneme_engine.timeline(wav_bytes, filename="p3.wav")
    assert tl["success"] is True
    assert tl["backend"] == "awzeal_cuda"
    assert tl["frame_s"] == pytest.approx(0.02)
    assert tl["duration_seconds"] == pytest.approx(9.92, abs=0.05)
    assert [p["phone"] for p in tl["phones"]] == heard
    for p in tl["phones"]:
        assert p["t1"] > p["t0"] >= 0.0

    # Verify verify() EarVerdict schema on p3.wav
    verdict = phoneme_engine.verify(wav_bytes, expected_text, engine="chatterbox", filename="p3.wav")
    assert verdict["passed"] is True
    assert verdict["measured"] is True
    assert verdict["failed_tokens"] == []
    assert verdict["digit_mismatches"] == []
    assert verdict["warnings"] == []
    assert verdict["repair_hint"] == ""
    assert verdict["backend"] == "awzeal_cuda"
    assert verdict["heard_phones"] == heard

    # Benchmark 5 warm runs: pure CUDA kernel (16 kHz PCM) + end-to-end hear() (24 kHz WAV)
    y16, _, _ = decode_audio_to_16k(wav_bytes, filename="p3.wav")
    gpu_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        with phoneme_engine._lock:
            _ids = phoneme_engine._infer_ids_locked(y16)
        gpu_ms.append((time.perf_counter() - t0) * 1000.0)

    e2e_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        _h = phoneme_engine.hear(wav_bytes, filename="p3.wav")
        e2e_ms.append((time.perf_counter() - t0) * 1000.0)

    st = phoneme_engine.status()
    vram_mib = st["vram_bytes"] / (1024 * 1024)
    gpu_med = sorted(gpu_ms)[len(gpu_ms) // 2]
    e2e_med = sorted(e2e_ms)[len(e2e_ms) // 2]
    print(
        f"[BENCH] RTX 5090 p3.wav (9.92s): "
        f"pure-CUDA warm median={gpu_med:.2f} ms (min={min(gpu_ms):.2f} ms, runs={[round(x,2) for x in gpu_ms]}), "
        f"e2e hear() median={e2e_med:.2f} ms (min={min(e2e_ms):.2f} ms), "
        f"VRAM={vram_mib:.2f} MiB ({st['vram_bytes']:,} B)"
    )
    assert gpu_med < 500.0, f"Pure CUDA warm latency too slow: {gpu_med:.2f} ms"
    assert e2e_med < 600.0, f"End-to-end warm latency too slow: {e2e_med:.2f} ms"


def test_zero_copy_device_pointer_parity(phoneme_engine: PhonemeEngine):
    wav_bytes = P3_WAV.read_bytes()
    y16, _, _ = decode_audio_to_16k(wav_bytes, filename="p3.wav")

    with phoneme_engine._lock:
        host_ids = phoneme_engine._infer_ids_locked(y16)

    cudart = ctypes.CDLL("libcudart.so")
    cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    cudart.cudaMalloc.restype = ctypes.c_int
    cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    cudart.cudaMemcpy.restype = ctypes.c_int
    cudart.cudaFree.argtypes = [ctypes.c_void_p]
    cudart.cudaFree.restype = ctypes.c_int

    nbytes = y16.nbytes
    d_ptr = ctypes.c_void_p(0)
    assert cudart.cudaMalloc(ctypes.byref(d_ptr), nbytes) == 0
    try:
        # cudaMemcpyHostToDevice == 1
        assert cudart.cudaMemcpy(d_ptr, y16.ctypes.data, nbytes, 1) == 0
        dev_ids = phoneme_engine.infer_ids_dev(d_ptr.value, len(y16))
        assert dev_ids == host_ids, "Zero-copy device-pointer IDs diverged from host path"
    finally:
        cudart.cudaFree(d_ptr)


def test_negative_phoneme_and_audio_sanity(phoneme_engine: PhonemeEngine):
    # 1. Synthetic negative test for "aɪ ð ɚ" ("EYE-ther") MUST FAIL
    vocab = json.loads(Path(DEFAULT_PHONEME_VOCAB).read_text(encoding="utf-8"))
    bad_ids = [
        0, vocab["aɪ"], 0, vocab["m"], 0,
        vocab["aɪ"], 0, vocab["ð"], 0, vocab["ɚ"], 0,
    ]
    # Build a valid 1.5s non-silent WAV so audio sanity passes and phoneme judge runs
    t = np.linspace(0.0, 1.5, int(1.5 * PHONEME_RATE), dtype=np.float32)
    tone_wav = _make_wav_bytes(0.2 * np.sin(2.0 * np.pi * 440.0 * t))

    with mock.patch.object(phoneme_engine, "_infer_ids_locked", return_value=bad_ids):
        verdict = phoneme_engine.verify(tone_wav, "I'm Aither.")
    assert verdict["passed"] is False
    assert verdict["measured"] is True
    assert verdict["backend"] == "awzeal_cuda"
    assert verdict["heard_phones"] == ["aɪ", "m", "aɪ", "ð", "ɚ"]
    assert len(verdict["failed_tokens"]) == 1
    assert verdict["failed_tokens"][0]["token"] == "Aither"
    assert "aɪ ð ɚ" in verdict["failed_tokens"][0]["reason"]
    assert "Aither" in verdict["repair_hint"]

    # 2. Direct judge_name checks for never_phones ("iː ð ɚ", "ɹ æ n")
    ok_ee, why_ee = judge_name(["iː", "ð", "ɚ"], ["eɪ", "ð|θ", "ɚ|ɜː"], [["iː", "ð", "ɚ"], ["aɪ", "ð", "ɚ"]])
    assert ok_ee is False and "iː ð ɚ" in why_ee

    ok_ren, _ = judge_name(["ɹ", "æ", "n"], ["ɹ", "ɛ", "n"], [["ɹ", "æ", "n"]])
    assert ok_ren is False

    # 3. Silent WAV fails audio sanity immediately
    silent_wav = _make_wav_bytes(np.zeros(PHONEME_RATE, dtype=np.float32))
    v_silent = phoneme_engine.verify(silent_wav, "Hello Aither.")
    assert v_silent["passed"] is False
    assert v_silent["measured"] is True
    assert v_silent["failed_tokens"][0]["kind"] == "audio"
    assert "silent_audio" in v_silent["failed_tokens"][0]["reason"]

    # 4. Optional transcriber digit parity mismatch check (8443 vs 8433)
    good_ids = [0, vocab["eɪ"], 0, vocab["θ"], 0, vocab["ɚ"], 0]
    with mock.patch.object(phoneme_engine, "_infer_ids_locked", return_value=good_ids):
        v_digits = phoneme_engine.verify(
            tone_wav,
            "Aither listens on port 8443.",
            transcriber=lambda _b: "Aether listens on port 8433.",
        )
    assert v_digits["passed"] is False
    assert v_digits["measured"] is True
    assert len(v_digits["digit_mismatches"]) == 1
    assert v_digits["digit_mismatches"][0]["expected"] == "8443"
    assert "8443" in v_digits["repair_hint"]
