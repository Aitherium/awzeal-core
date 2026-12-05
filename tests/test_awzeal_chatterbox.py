#!/usr/bin/env python3
"""Live RTX 5090 Parity, Zero-Copy GPU-to-GPU Ear QA, & Lifecycle Test Suite
for Plane 1 Native CUDA/TensorRT Chatterbox-Turbo (`awzeal_chatterbox_t3.cu`,
`awzeal_chatterbox_s3gen.cu`, `awzeal_chatterbox_engine.py`).

Run inside `<cuda12.9-trt10.13-devel-image>` with GPU:
  podman run --rm --device nvidia.com/gpu=all --security-opt label=disable \
    -v /opt/awzeal:/opt/awzeal:ro \
    -v /srv/aither-models:/srv/aither-models:ro \
    -v /path/to/config:/config:ro \
    -v /usr/local/lib/python3.11/site-packages:/pytest-deps:ro \
    -e PYTHONPATH=/pytest-deps:/opt/awzeal \
    <cuda12.9-trt10.13-devel-image> \
    python3 -B -m pytest -v -s /opt/awzeal/test_awzeal_chatterbox.py
"""
from __future__ import annotations

import ctypes
import io
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, "/opt/awzeal")
from awzeal_chatterbox_engine import (
    CHATTERBOX_SR,
    DEFAULT_S3GEN_LIB,
    DEFAULT_S3GEN_PLAN,
    DEFAULT_T3_LIB,
    DEFAULT_T3_MODEL,
    DEFAULT_TOKENIZER_DIR,
    DEFAULT_VOICES_DIR,
    ChatterboxEngine,
    GPT2ByteBPETokenizer,
    build_repair_text,
    punc_norm,
)
from awzeal_phoneme_engine import (
    DEFAULT_PHONEME_LIB,
    DEFAULT_PHONEME_MODEL,
    DEFAULT_PHONEME_VOCAB,
    PhonemeEngine,
)

EXPECTED_AGENT_VOICES = {
    "aither",
    "iris",
    "demiurge",
    "atlas",
    "lyra",
    "hera",
    "vera",
    "saga",
    "athena",
    "alexander",
    "david",
}

# Verified reference from PyTorch transformers AutoTokenizer + T3 FP32 on voice "aither"
PYTORCH_REF_TEXT = "I am Aither. Welcome to AitherOS."
PYTORCH_REF_TEXT_IDS = [40, 716, 317, 1555, 13, 19134, 284, 317, 1555, 2640, 13]
PYTORCH_REF_TOP5_TOKENS = [3704, 1490, 1517, 3677, 3701]


def _resolve_lexicon() -> str:
    for p in (
        "/config/voice_lexicon.yaml",
    ):
        if os.path.isfile(p):
            return p
    raise FileNotFoundError("voice_lexicon.yaml not mounted")


def _parse_wav(wav_bytes: bytes) -> tuple[int, np.ndarray]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return sr, pcm


@pytest.fixture(scope="module")
def chatterbox_engine():
    eng = ChatterboxEngine(
        t3_lib=DEFAULT_T3_LIB,
        s3gen_lib=DEFAULT_S3GEN_LIB,
        t3_model=DEFAULT_T3_MODEL,
        s3gen_plan=DEFAULT_S3GEN_PLAN,
        voices_dir=DEFAULT_VOICES_DIR,
        tokenizer_dir=DEFAULT_TOKENIZER_DIR,
        lexicon_path=_resolve_lexicon(),
        idle_unload_s=0.0,
        resident=False,
    )
    yield eng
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
    yield eng
    eng.close()


def test_tokenizer_exact_pytorch_parity():
    tok = GPT2ByteBPETokenizer(DEFAULT_TOKENIZER_DIR)
    norm = punc_norm(PYTORCH_REF_TEXT)
    assert norm == PYTORCH_REF_TEXT
    ids = tok.encode(norm)
    assert ids == PYTORCH_REF_TEXT_IDS

    # Paralinguistic tags from added_tokens.json
    tag_ids = tok.encode("Wait [laugh] really [sigh]?")
    assert 50275 in tag_ids  # [laugh]
    assert 50268 in tag_ids  # [sigh]

    # Punctuation normalization edge cases
    assert punc_norm("hello world") == "Hello world."
    assert punc_norm("test: one — two") == "Test, one - two."


def test_repair_text_splits_compounds():
    verdict = {
        "failed_tokens": [
            {"token": "AitherOS", "reason": "missed"},
            {"token": "AitherCert", "reason": "missed"},
        ]
    }
    repaired = build_repair_text("Welcome to AitherOS and AitherCert.", verdict)
    assert "Aither O S" in repaired
    assert "Aither Cert" in repaired


def test_all_12_voices_loaded(chatterbox_engine: ChatterboxEngine):
    voices = set(chatterbox_engine.list_voices())
    assert len(voices) == 12
    assert EXPECTED_AGENT_VOICES.issubset(voices)
    # Alias resolution
    c1, _ = chatterbox_engine._resolve_voice("chatterbox:aither")
    c2, _ = chatterbox_engine._resolve_voice("eeaf1ad29406f922")
    assert c1 == "aither" and c2 == "aither"
    with pytest.raises(KeyError):
        chatterbox_engine._resolve_voice("nonexistent_voice_xyz")


def test_t3_prefill_logits_pytorch_parity(chatterbox_engine: ChatterboxEngine):
    """Verify Q8_0 CUDA T3 step-0 top-5 logits match PyTorch FP32 reference."""
    st = chatterbox_engine.load()
    assert st["loaded"] is True
    assert st["vram_bytes"] > 0

    _, vdata = chatterbox_engine._resolve_voice("aither")
    spkr = vdata["t3_speaker_emb"]
    cond = vdata["t3_cond_tokens"]
    text_arr = np.ascontiguousarray(PYTORCH_REF_TEXT_IDS, dtype=np.int32)
    logits = np.empty(6563, dtype=np.float32)

    n = chatterbox_engine._t3_lib.awzeal_t3_prefill_logits(
        chatterbox_engine._t3_ctx,
        spkr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(spkr.shape[0]),
        cond.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(cond.shape[0]),
        text_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(text_arr.shape[0]),
        logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    assert n == 6563
    top5 = np.argsort(logits)[-5:][::-1].tolist()
    print(f"\n[T3 Parity] CUDA Q8_0 top-5={top5} vs PyTorch FP32 top-5={PYTORCH_REF_TOP5_TOKENS}")
    # Top-1 exact match and >= 4/5 overlap in top-5
    assert top5[0] == PYTORCH_REF_TOP5_TOKENS[0]
    assert len(set(top5) & set(PYTORCH_REF_TOP5_TOKENS)) >= 4


def test_live_synthesis_aither_and_zerocopy_ear_qa(
    chatterbox_engine: ChatterboxEngine,
    phoneme_engine: PhonemeEngine,
):
    """Synthesize 'I am Aither. Welcome to AitherOS.' in voice 'aither', verify
    realistic 24 kHz WAV, deterministic seed, and ZERO-COPY GPU-to-GPU Ear QA PASS!"""
    # Warm synthesis with zero-copy GPU-to-GPU Ear QA gate_reroll + phoneme timeline
    res = chatterbox_engine.synthesize(
        PYTORCH_REF_TEXT,
        voice="chatterbox:aither",
        temperature=0.8,
        top_p=0.95,
        top_k=1000,
        repetition_penalty=1.2,
        seed=42,
        phoneme_engine=phoneme_engine,
        ear_qa="gate_reroll",
        max_rerolls=2,
        return_phonemes=True,
    )
    assert res["ok"] is True
    assert res["backend"] == "awzeal_chatterbox_cuda"
    assert res["voice"] == "aither"
    assert res["sample_rate"] == CHATTERBOX_SR

    sr, pcm = _parse_wav(res["audio_bytes"])
    assert sr == 24000
    dur = len(pcm) / float(sr)
    rms = float(np.sqrt(np.mean(pcm * pcm)))
    peak = float(np.max(np.abs(pcm)))
    print(
        f"\n[Chatterbox Live] voice=aither dur={dur:.2f}s rms={rms:.4f} peak={peak:.4f} "
        f"latency={res['latency_ms']:.1f}ms seed={res['seed']}"
    )
    assert 1.0 <= dur <= 7.0, f"Unexpected duration {dur:.2f}s"
    assert rms > 0.01, f"Audio too quiet/silent: rms={rms:.6f}"
    assert peak > 0.10, f"Audio peak too low: peak={peak:.6f}"
    assert np.all(np.isfinite(pcm))

    # Zero-copy GPU-to-GPU Ear QA verification
    verdict = res["ear_verdict"]
    assert verdict is not None
    assert verdict["backend"] == "awzeal_cuda_zerocopy"
    assert verdict["measured"] is True
    print(
        f"[Ear QA Zero-Copy] passed={verdict['passed']} attempts={verdict['attempts']} "
        f"ear_ms={verdict['latency_ms']:.1f}ms phones={' '.join(verdict['heard_phones'][:25])}"
    )
    assert verdict["passed"] is True, f"Ear QA failed: {verdict}"
    assert res["phones"] is not None and len(res["phones"]) >= 5

    # Benchmark a second warm synthesis (without Ear QA) to report clean TTS latency
    t0 = time.perf_counter()
    res2 = chatterbox_engine.synthesize(
        PYTORCH_REF_TEXT,
        voice="aither",
        seed=res["seed"],
        ear_qa="off",
    )
    warm_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"[Chatterbox Warm] latency={warm_ms:.1f}ms dur={res2['duration_s']:.2f}s "
        f"RTF={warm_ms / (res2['duration_s'] * 1000.0):.3f}x"
    )
    assert res2["audio_bytes"] == res["audio_bytes"], "Same seed must be bit-identical!"

    # Test a second agent voice (e.g. iris) to verify multi-voice switching
    res_iris = chatterbox_engine.synthesize(
        "Systems online.",
        voice="iris",
        seed=7,
    )
    sr_i, pcm_i = _parse_wav(res_iris["audio_bytes"])
    assert sr_i == 24000 and float(np.sqrt(np.mean(pcm_i * pcm_i))) > 0.01
    print(f"[Chatterbox Voice=iris] dur={res_iris['duration_s']:.2f}s latency={res_iris['latency_ms']:.1f}ms")


def test_vram_status_and_clean_unload(
    chatterbox_engine: ChatterboxEngine,
    phoneme_engine: PhonemeEngine,
):
    st_loaded = chatterbox_engine.status()
    print(
        f"\n[VRAM Loaded] total={st_loaded['vram_mb']:.1f} MiB "
        f"(T3={st_loaded['t3_vram_mb']:.1f} MiB, S3Gen={st_loaded['s3gen_vram_mb']:.1f} MiB)"
    )
    assert st_loaded["loaded"] is True
    assert st_loaded["vram_mb"] > 400.0

    st_unloaded = chatterbox_engine.unload()
    assert st_unloaded["loaded"] is False
    assert st_unloaded["vram_bytes"] == 0
    assert st_unloaded["vram_mb"] == 0.0

    ph_unloaded = phoneme_engine.unload()
    assert ph_unloaded["loaded"] is False
    assert ph_unloaded["vram_bytes"] == 0
    print(f"[VRAM Unloaded] chatterbox={st_unloaded['vram_mb']} MiB, phoneme={ph_unloaded['vram_mb']} MiB")
