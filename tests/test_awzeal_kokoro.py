#!/usr/bin/env python3
"""Live RTX 5090 Synthesis, Zero-Copy GPU-to-GPU Ear QA, & Benchmark Test Suite
for Plane 1 Native TensorRT 10.13 Kokoro-82M TTS (`awzeal_kokoro.cu` + `awzeal_kokoro_engine.py`).

Run inside `<cuda12.9-trt10.13-devel-image>` with GPU:
  podman run --rm --cgroup-parent=system.slice --device nvidia.com/gpu=all --security-opt label=disable \
    -v /opt/awzeal:/opt/awzeal:ro \
    -v /srv/aither-models:/srv/aither-models:ro \
    -v /path/to/config:/config:ro \
    -v /usr/local/lib/python3.11/site-packages:/pytest-deps:ro \
    -e PYTHONPATH=/pytest-deps:/opt/awzeal \
    <cuda12.9-trt10.13-devel-image> \
    python3 -B -m pytest -v -s /opt/awzeal/test_awzeal_kokoro.py
"""
from __future__ import annotations

import io
import math
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, "/opt/awzeal")
from awzeal_kokoro_engine import (
    DEFAULT_KOKORO_LIB,
    DEFAULT_KOKORO_PLAN,
    DEFAULT_KOKORO_VOICES,
    KOKORO_BACKEND,
    KOKORO_SAMPLE_RATE,
    KOKORO_VOCAB,
    KokoroEngine,
    KokoroTokenizer,
    apply_lexicon_rules,
    compile_lexicon_rules,
    load_lexicon_entries,
    parse_voice_spec,
)
from awzeal_phoneme_engine import (
    DEFAULT_PHONEME_LIB,
    DEFAULT_PHONEME_MODEL,
    DEFAULT_PHONEME_VOCAB,
    PhonemeEngine,
)

TEST_SENTENCE = "I am Aither. Welcome to AitherOS on port 8443."


def _resolve_lexicon() -> str:
    for p in (
        "/config/voice_lexicon.yaml",
    ):
        if os.path.isfile(p):
            return p
    raise FileNotFoundError("voice_lexicon.yaml not mounted")


def _decode_wav_pcm16(wav_bytes: bytes) -> tuple[int, np.ndarray]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return sr, pcm


def _count_aither_pronunciations(heard: list[str]) -> int:
    """Count occurrences of /eɪ/ + (/ð/ or /θ/) + (/ɚ/ or /ɜː/) in heard IPA."""
    hits = 0
    for i in range(len(heard) - 2):
        if heard[i] == "eɪ" and heard[i + 1] in ("ð", "θ") and heard[i + 2] in ("ɚ", "ɜː", "ə", "ɹ"):
            hits += 1
    return hits


@pytest.fixture(scope="module")
def kokoro_engine():
    eng = KokoroEngine(
        lib_path=DEFAULT_KOKORO_LIB,
        plan_path=DEFAULT_KOKORO_PLAN,
        voices_path=DEFAULT_KOKORO_VOICES,
        lexicon_path=_resolve_lexicon(),
        idle_unload_s=0.0,
        resident=False,
    )
    try:
        yield eng
    finally:
        eng.unload()
        eng.close()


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
        eng.unload()
        eng.close()


def test_vocab_lexicon_and_tokenizer():
    # Exact kokoro_onnx v1.0 vocab size & sentinel IDs
    assert len(KOKORO_VOCAB) == 114
    assert KOKORO_VOCAB[" "] == 16
    assert KOKORO_VOCAB["."] == 4
    assert KOKORO_VOCAB["ð"] == 81
    assert KOKORO_VOCAB["ɚ"] == 85
    assert KOKORO_VOCAB["ˈ"] == 156
    assert KOKORO_VOCAB["ᵻ"] == 177

    # Lexicon respelling for engine="kokoro"
    entries = load_lexicon_entries(_resolve_lexicon())
    rules = compile_lexicon_rules(entries, engine="kokoro")
    respelled = apply_lexicon_rules(TEST_SENTENCE, rules)
    assert "Eigh-ther" in respelled
    assert "Eigh-ther O S" in respelled
    assert "Aither" not in respelled

    # Heteronym rule active for kokoro (not skipped like chatterbox)
    assert "lyve" in apply_lexicon_rules("We are live now.", rules)

    # Phonemizer produces valid Kokoro IPA tokens
    tok = KokoroTokenizer(voices_path=DEFAULT_KOKORO_VOICES)
    ipa = tok.phonemize(respelled, lang="en-us")
    assert "eɪðɚ" in ipa or "eɪθɚ" in ipa
    ids = tok.tokenize(ipa)
    assert 10 <= len(ids) <= 508


def test_voices_bank_and_blending(kokoro_engine: KokoroEngine):
    voices = kokoro_engine.list_voices()
    assert len(voices) >= 50
    assert "af_heart" in voices
    assert "af_bella" in voices

    assert parse_voice_spec("af_heart", voices) == [("af_heart", 1.0)]
    assert parse_voice_spec("kokoro:af_heart", voices) == [("af_heart", 1.0)]
    blend = parse_voice_spec("af_heart*0.7+af_bella*0.3", voices)
    assert len(blend) == 2
    assert sum(w for _, w in blend) == pytest.approx(1.0)


def test_load_unload_vram_lifecycle(kokoro_engine: KokoroEngine):
    plan_size_mib = os.path.getsize(DEFAULT_KOKORO_PLAN) / (1024 * 1024)
    st0 = kokoro_engine.status()
    assert st0["ready"] is True
    assert st0["loaded"] is False
    assert st0["vram_bytes"] == 0

    st1 = kokoro_engine.load()
    assert st1["loaded"] is True
    assert st1["vram_bytes"] > 0
    print(
        f"\n[KOKORO] Plan size: {plan_size_mib:.2f} MiB | "
        f"Loaded VRAM: {st1['vram_mb']:.2f} MiB ({st1['vram_bytes']:,} B)"
    )

    st2 = kokoro_engine.unload()
    assert st2["loaded"] is False
    assert st2["vram_bytes"] == 0
    assert st2["vram_mb"] == 0.0
    print("[KOKORO] Unloaded cleanly: 0.00 MiB")

    # Reload for synthesis tests
    st3 = kokoro_engine.load()
    assert st3["loaded"] is True
    assert st3["vram_bytes"] > 0


def test_live_synthesis_clean_24k_wav(kokoro_engine: KokoroEngine):
    res = kokoro_engine.synthesize(TEST_SENTENCE, voice="af_heart", speed=1.0)
    assert res["ok"] is True
    assert res["backend"] == KOKORO_BACKEND
    assert res["sample_rate"] == KOKORO_SAMPLE_RATE
    assert res["voice"] == "af_heart"
    assert res["ear_verdict"] is None
    assert res["phones"] is None
    assert isinstance(res["audio_bytes"], bytes) and len(res["audio_bytes"]) > 10000

    sr, pcm = _decode_wav_pcm16(res["audio_bytes"])
    assert sr == 24000
    assert np.all(np.isfinite(pcm))
    rms = float(math.sqrt(float(np.mean(pcm * pcm))))
    peak = float(np.max(np.abs(pcm)))
    dur = len(pcm) / float(sr)

    print(
        f"\n[SYNTH] duration={dur:.2f}s | rms={rms:.4f} | peak={peak:.4f} | "
        f"latency={res['latency_ms']:.2f} ms"
    )
    assert 1.5 <= dur <= 8.5, f"Unrealistic speech duration: {dur:.2f}s"
    assert rms >= 0.01, f"Audio RMS too low (possible FP16 silence/underflow): {rms}"
    assert peak >= 0.05, f"Audio peak too low: {peak}"

    # Verify direct IPA phonemes input & speaker blending work cleanly too
    res_ipa = kokoro_engine.synthesize(
        "Hello Aither.",
        voice="af_heart*0.7+af_bella*0.3",
        phonemes="həlˈoʊ ˈeɪðɚ.",
    )
    assert res_ipa["ok"] is True
    sr2, pcm2 = _decode_wav_pcm16(res_ipa["audio_bytes"])
    assert sr2 == 24000 and float(np.sqrt(np.mean(pcm2 * pcm2))) >= 0.01


def test_zero_copy_gpu_ear_qa_and_lipsync(
    kokoro_engine: KokoroEngine,
    phoneme_engine: PhonemeEngine,
):
    # Pre-load phoneme engine so warm zero-copy Ear QA timing is pure GPU execution
    phoneme_engine.load()

    dev_calls: list[tuple[int, int]] = []
    orig_infer_dev = phoneme_engine.infer_ids_dev

    def _spy_infer_dev(d_ptr: int, n_samples: int) -> list[int]:
        dev_calls.append((d_ptr, n_samples))
        return orig_infer_dev(d_ptr, n_samples)

    phoneme_engine.infer_ids_dev = _spy_infer_dev  # type: ignore[method-assign]
    try:
        res = kokoro_engine.synthesize(
            TEST_SENTENCE,
            voice="af_heart",
            speed=1.0,
            phoneme_engine=phoneme_engine,
            ear_qa="gate_reroll",
            max_rerolls=2,
            return_phonemes=True,
        )
    finally:
        phoneme_engine.infer_ids_dev = orig_infer_dev  # type: ignore[method-assign]

    assert res["ok"] is True
    assert len(dev_calls) >= 1, "Expected zero-copy PhonemeEngine.infer_ids_dev to be invoked"
    d_ptr, n_16k = dev_calls[0]
    assert d_ptr != 0, "Expected non-null GPU device pointer"
    assert n_16k >= 16000, f"Expected >= 1.0s of 16 kHz audio, got {n_16k} samples"

    verdict = res["ear_verdict"]
    assert verdict is not None
    assert verdict["measured"] is True
    assert verdict["zero_copy"] is True
    assert verdict["backend"] == "awzeal_cuda"

    heard = verdict["heard_phones"]
    phones = res["phones"]
    assert isinstance(phones, list) and len(phones) >= 15
    assert [p["phone"] for p in phones] == heard
    for p in phones:
        assert p["t1"] > p["t0"] >= 0.0

    aither_hits = _count_aither_pronunciations(heard)
    print(f"\n[ZERO-COPY EAR QA] passed={verdict['passed']} measured={verdict['measured']} "
          f"ear_ms={verdict['latency_ms']:.2f} ms | total_ms={res['latency_ms']:.2f} ms")
    print(f"[ZERO-COPY EAR QA] heard ({len(heard)} phones): {heard}")
    print(f"[ZERO-COPY EAR QA] Aither/AitherOS /eɪ ð|θ ɚ/ hits: {aither_hits}")
    print(f"[ZERO-COPY EAR QA] lip-sync phones sample: {phones[:6]}")

    assert verdict["passed"] is True, f"Ear QA failed: {verdict['failed_tokens']} | heard={heard}"
    assert verdict["failed_tokens"] == []
    assert aither_hits >= 2, f"Expected >= 2 Aither/AitherOS /eɪ ð|θ ɚ/ hits, got {aither_hits} in {heard}"


def test_warm_rtx5090_benchmark_and_clean_eviction(
    kokoro_engine: KokoroEngine,
    phoneme_engine: PhonemeEngine,
):
    # Warmup pass
    kokoro_engine.synthesize(TEST_SENTENCE, voice="af_heart")
    kokoro_engine.synthesize(
        TEST_SENTENCE,
        voice="af_heart",
        phoneme_engine=phoneme_engine,
        ear_qa="gate_reroll",
        return_phonemes=True,
    )

    tts_only_ms: list[float] = []
    tts_ear_total_ms: list[float] = []
    ear_only_ms: list[float] = []

    for _ in range(5):
        r1 = kokoro_engine.synthesize(TEST_SENTENCE, voice="af_heart")
        tts_only_ms.append(r1["latency_ms"])

        r2 = kokoro_engine.synthesize(
            TEST_SENTENCE,
            voice="af_heart",
            phoneme_engine=phoneme_engine,
            ear_qa="gate_reroll",
            return_phonemes=True,
        )
        assert r2["ear_verdict"]["passed"] is True
        tts_ear_total_ms.append(r2["latency_ms"])
        ear_only_ms.append(r2["ear_verdict"]["latency_ms"])

    st_k = kokoro_engine.status()
    st_p = phoneme_engine.status()
    plan_mib = os.path.getsize(DEFAULT_KOKORO_PLAN) / (1024 * 1024)

    med_tts = float(np.median(tts_only_ms))
    med_total = float(np.median(tts_ear_total_ms))
    med_ear = float(np.median(ear_only_ms))
    print(
        f"\n[BENCHMARK RTX 5090] plan={plan_mib:.2f} MiB | "
        f"kokoro_vram={st_k['vram_mb']:.2f} MiB | phoneme_vram={st_p['vram_mb']:.2f} MiB | "
        f"warm_tts_p50={med_tts:.2f} ms (min={min(tts_only_ms):.2f} ms) | "
        f"zero_copy_ear_p50={med_ear:.2f} ms | "
        f"combined_tts+ear+lipsync_p50={med_total:.2f} ms"
    )

    # Final explicit VRAM eviction proof -> 0.00 MiB
    st_unloaded = kokoro_engine.unload()
    assert st_unloaded["loaded"] is False
    assert st_unloaded["vram_bytes"] == 0
    assert st_unloaded["vram_mb"] == 0.0
    st_ph_unloaded = phoneme_engine.unload()
    assert st_ph_unloaded["loaded"] is False
    assert st_ph_unloaded["vram_bytes"] == 0
    print("[EVICT] Kokoro VRAM = 0.00 MiB | PhonemeEar VRAM = 0.00 MiB")
