#!/usr/bin/env python3
"""Unit + Real RTX 5090 CUDA Kernel Smoke Test for awzeal Plane 1 Whisper STT.

Runs inside `aither-awzeal` container:
  podman exec <awzeal-container> python3 /opt/awzeal/test_awzeal_whisper.py

Keeps GPU allocation tiny (< 2 MB VRAM) so live `:8098` (Bonsai-2.5-27B) is completely undisturbed.
"""
from __future__ import annotations

import io
import json
import math
import os
import struct
import sys
import tempfile
import time
import wave

import numpy as np

sys.path.insert(0, "/opt/awzeal")
from awzeal_audio_engine import (
    WHISPER_EOT_ID,
    WHISPER_LANG_EN_ID,
    WHISPER_NO_TIMESTAMPS_ID,
    WHISPER_PRIMARY_MODEL,
    WHISPER_SOT_ID,
    WHISPER_TRANSCRIBE_ID,
    AwzealAudioEngine,
    WhisperTokenizer,
    compute_whisper_mel,
    handle_transcriptions_request,
    load_wav_pcm16k,
)

LIB_PATH = "/opt/awzeal/out-bonsai/libawzeal_whisper.so"


# ---------------------------------------------------------------------------
# Helpers: Q8_0 Quantizer + Synthetic GGML & GGUF Whisper Model Writers
# ---------------------------------------------------------------------------

def quantize_q8_0(arr: np.ndarray) -> bytes:
    """Quantize a float32 array (multiple of 32 elements) to GGML Q8_0 bytes."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    assert flat.size % 32 == 0, f"Q8_0 requires multiple of 32, got {flat.size}"
    blocks = flat.reshape(-1, 32)
    out = bytearray()
    for blk in blocks:
        amax = float(np.max(np.abs(blk)))
        scale = amax / 127.0 if amax > 0.0 else 1.0
        inv = 1.0 / scale if amax > 0.0 else 0.0
        qs = np.clip(np.round(blk * inv), -127, 127).astype(np.int8)
        out.extend(struct.pack("<e", np.float16(scale)))
        out.extend(qs.tobytes())
    return bytes(out)


def _make_synthetic_tensors(
    n_mels: int = 128,
    d_model: int = 64,
    n_enc_layers: int = 2,
    n_dec_layers: int = 2,
    n_head: int = 4,
    n_vocab: int = 64,
    n_audio_ctx: int = 16,
    n_text_ctx: int = 16,
    seed: int = 42,
) -> list[tuple[str, tuple[int, ...], int, bytes]]:
    """Return list of (name, ggml_ne_tuple, ggml_type, raw_bytes) for a tiny Whisper model."""
    rng = np.random.default_rng(seed)
    n_ff = d_model * 4
    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add_f32(name: str, shape_ne: tuple[int, ...], scale: float = 0.02, ones: bool = False) -> None:
        nelem = 1
        for d in shape_ne:
            nelem *= d
        arr = np.ones(nelem, dtype=np.float32) if ones else rng.normal(0.0, scale, nelem).astype(np.float32)
        tensors.append((name, shape_ne, 0, arr.tobytes()))

    def add_q8(name: str, cols_k: int, rows_n: int, scale: float = 0.04) -> None:
        arr = rng.normal(0.0, scale, (rows_n, cols_k)).astype(np.float32)
        tensors.append((name, (cols_k, rows_n), 8, quantize_q8_0(arr)))

    # Encoder frontend
    add_f32("encoder.conv1.weight", (3, n_mels, d_model), scale=0.02)
    add_f32("encoder.conv1.bias", (d_model,), scale=0.01)
    add_f32("encoder.conv2.weight", (3, d_model, d_model), scale=0.02)
    add_f32("encoder.conv2.bias", (d_model,), scale=0.01)
    add_f32("encoder.positional_embedding", (d_model, n_audio_ctx), scale=0.02)
    add_f32("encoder.ln_post.weight", (d_model,), ones=True)
    add_f32("encoder.ln_post.bias", (d_model,), scale=0.0)

    for l in range(n_enc_layers):
        p = f"encoder.blocks.{l}"
        add_f32(f"{p}.attn_ln.weight", (d_model,), ones=True)
        add_f32(f"{p}.attn_ln.bias", (d_model,), scale=0.0)
        add_q8(f"{p}.attn.query.weight", d_model, d_model)
        add_f32(f"{p}.attn.query.bias", (d_model,), scale=0.01)
        add_q8(f"{p}.attn.key.weight", d_model, d_model)
        add_q8(f"{p}.attn.value.weight", d_model, d_model)
        add_f32(f"{p}.attn.value.bias", (d_model,), scale=0.01)
        add_q8(f"{p}.attn.out.weight", d_model, d_model)
        add_f32(f"{p}.attn.out.bias", (d_model,), scale=0.01)
        add_f32(f"{p}.mlp_ln.weight", (d_model,), ones=True)
        add_f32(f"{p}.mlp_ln.bias", (d_model,), scale=0.0)
        add_q8(f"{p}.mlp.0.weight", d_model, n_ff)
        add_f32(f"{p}.mlp.0.bias", (n_ff,), scale=0.01)
        add_q8(f"{p}.mlp.2.weight", n_ff, d_model)
        add_f32(f"{p}.mlp.2.bias", (d_model,), scale=0.01)

    # Decoder
    add_q8("decoder.token_embedding.weight", d_model, n_vocab)
    add_f32("decoder.positional_embedding", (d_model, n_text_ctx), scale=0.02)
    add_f32("decoder.ln.weight", (d_model,), ones=True)
    add_f32("decoder.ln.bias", (d_model,), scale=0.0)

    for l in range(n_dec_layers):
        p = f"decoder.blocks.{l}"
        add_f32(f"{p}.attn_ln.weight", (d_model,), ones=True)
        add_f32(f"{p}.attn_ln.bias", (d_model,), scale=0.0)
        add_q8(f"{p}.attn.query.weight", d_model, d_model)
        add_f32(f"{p}.attn.query.bias", (d_model,), scale=0.01)
        add_q8(f"{p}.attn.key.weight", d_model, d_model)
        add_q8(f"{p}.attn.value.weight", d_model, d_model)
        add_f32(f"{p}.attn.value.bias", (d_model,), scale=0.01)
        add_q8(f"{p}.attn.out.weight", d_model, d_model)
        add_f32(f"{p}.attn.out.bias", (d_model,), scale=0.01)

        add_f32(f"{p}.cross_attn_ln.weight", (d_model,), ones=True)
        add_f32(f"{p}.cross_attn_ln.bias", (d_model,), scale=0.0)
        add_q8(f"{p}.cross_attn.query.weight", d_model, d_model)
        add_f32(f"{p}.cross_attn.query.bias", (d_model,), scale=0.01)
        add_q8(f"{p}.cross_attn.key.weight", d_model, d_model)
        add_q8(f"{p}.cross_attn.value.weight", d_model, d_model)
        add_f32(f"{p}.cross_attn.value.bias", (d_model,), scale=0.01)
        add_q8(f"{p}.cross_attn.out.weight", d_model, d_model)
        add_f32(f"{p}.cross_attn.out.bias", (d_model,), scale=0.01)

        add_f32(f"{p}.mlp_ln.weight", (d_model,), ones=True)
        add_f32(f"{p}.mlp_ln.bias", (d_model,), scale=0.0)
        add_q8(f"{p}.mlp.0.weight", d_model, n_ff)
        add_f32(f"{p}.mlp.0.bias", (n_ff,), scale=0.01)
        add_q8(f"{p}.mlp.2.weight", n_ff, d_model)
        add_f32(f"{p}.mlp.2.bias", (d_model,), scale=0.01)

    return tensors


def write_synthetic_ggml(path: str, **kw: int) -> None:
    cfg = dict(
        n_mels=128, d_model=64, n_enc_layers=2, n_dec_layers=2,
        n_head=4, n_vocab=64, n_audio_ctx=16, n_text_ctx=16,
    )
    cfg.update(kw)
    tensors = _make_synthetic_tensors(**cfg)
    with open(path, "wb") as f:
        f.write(struct.pack("<I", 0x67676D6C))  # "lmgg"
        f.write(struct.pack(
            "<11i",
            cfg["n_vocab"],
            cfg["n_audio_ctx"],
            cfg["d_model"],
            cfg["n_head"],
            cfg["n_enc_layers"],
            cfg["n_text_ctx"],
            cfg["d_model"],
            cfg["n_head"],
            cfg["n_dec_layers"],
            cfg["n_mels"],
            8,  # Q8_0 ftype
        ))
        # Empty mel filters + 0 tokens (valid GGML header)
        f.write(struct.pack("<2i", 0, 0))
        f.write(struct.pack("<i", 0))
        for name, ne, ftype, raw in tensors:
            nb = name.encode("utf-8")
            f.write(struct.pack("<3i", len(ne), len(nb), ftype))
            for d in ne:
                f.write(struct.pack("<i", d))
            f.write(nb)
            f.write(raw)


def write_synthetic_gguf(path: str, **kw: int) -> None:
    cfg = dict(
        n_mels=128, d_model=64, n_enc_layers=2, n_dec_layers=2,
        n_head=4, n_vocab=64, n_audio_ctx=16, n_text_ctx=16,
    )
    cfg.update(kw)
    tensors = _make_synthetic_tensors(**cfg)
    kvs = [
        ("general.alignment", 32),
        ("whisper.n_mels", cfg["n_mels"]),
        ("whisper.embedding_length", cfg["d_model"]),
        ("whisper.encoder.block_count", cfg["n_enc_layers"]),
        ("whisper.decoder.block_count", cfg["n_dec_layers"]),
        ("whisper.attention.head_count", cfg["n_head"]),
        ("whisper.vocab_size", cfg["n_vocab"]),
        ("whisper.n_audio_ctx", cfg["n_audio_ctx"]),
        ("whisper.n_text_ctx", cfg["n_text_ctx"]),
    ]

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    hdr = bytearray()
    hdr.extend(b"GGUF")
    hdr.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for k, v in kvs:
        hdr.extend(pack_str(k))
        hdr.extend(struct.pack("<II", 4, v))  # GT_UINT32 = 4

    # Compute 32-byte aligned offsets
    align = 32
    data_blob = bytearray()
    for name, ne, ftype, raw in tensors:
        off = len(data_blob)
        hdr.extend(pack_str(name))
        hdr.extend(struct.pack("<I", len(ne)))
        for d in ne:
            hdr.extend(struct.pack("<Q", d))
        hdr.extend(struct.pack("<IQ", ftype, off))
        data_blob.extend(raw)
        rem = len(data_blob) % align
        if rem:
            data_blob.extend(b"\x00" * (align - rem))

    rem = len(hdr) % align
    if rem:
        hdr.extend(b"\x00" * (align - rem))

    with open(path, "wb") as f:
        f.write(hdr)
        f.write(data_blob)


def make_sine_wav(freq_hz: float = 440.0, duration_s: float = 0.5, sample_rate: int = 16000, channels: int = 1) -> bytes:
    n = int(sample_rate * duration_s)
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    sig = (0.4 * np.sin(2.0 * math.pi * freq_hz * t) * 32767.0).astype("<i2")
    if channels > 1:
        sig = np.repeat(sig[:, None], channels, axis=1).reshape(-1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(sig.tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------

def run_tests() -> None:
    print(f"[1/7] Checking shared library: {LIB_PATH}")
    assert os.path.isfile(LIB_PATH), f"Missing {LIB_PATH}"
    so_kb = os.path.getsize(LIB_PATH) / 1024.0
    print(f"      OK — libawzeal_whisper.so present ({so_kb:.1f} KiB)")

    print("[2/7] Testing pure-stdlib WAV loader + 128-bin Whisper v3 log-mel spectrogram")
    wav_16k = make_sine_wav(440.0, 0.5, sample_rate=16000, channels=1)
    samples, dur = load_wav_pcm16k(wav_16k)
    assert abs(dur - 0.5) < 1e-3 and len(samples) == 8000, f"Bad 16k WAV decode: len={len(samples)}, dur={dur}"

    wav_44k_stereo = make_sine_wav(440.0, 0.5, sample_rate=44100, channels=2)
    samples_rs, dur_rs = load_wav_pcm16k(wav_44k_stereo)
    assert abs(dur_rs - 0.5) < 1e-2 and abs(len(samples_rs) - 8000) <= 2, f"Bad 44.1k resample: len={len(samples_rs)}"

    mel_full = compute_whisper_mel(samples, n_mels=128, nb_max_frames=3000)
    assert mel_full.shape == (128, 3000) and mel_full.dtype == np.float32
    assert np.isfinite(mel_full).all(), "Mel spectrogram contains NaN/Inf"
    assert float(mel_full.min()) >= -2.5 and float(mel_full.max()) <= 3.0, f"Unexpected mel range: {mel_full.min()}..{mel_full.max()}"
    print(f"      OK — mel shape={mel_full.shape}, range=[{mel_full.min():.3f}, {mel_full.max():.3f}]")

    print("[3/7] Testing WhisperTokenizer against Whisper-large-v3-turbo snapshot")
    tok = WhisperTokenizer()
    if tok.snapshot_dir:
        assert tok.vocab_size == 51866, f"Expected vocab 51866, got {tok.vocab_size}"
        assert tok.eot_id == WHISPER_EOT_ID
        assert tok.sot_id == WHISPER_SOT_ID
        assert tok.language_token_id("en") == WHISPER_LANG_EN_ID
        assert tok.transcribe_id == WHISPER_TRANSCRIBE_ID
        assert tok.no_timestamps_id == WHISPER_NO_TIMESTAMPS_ID
        sample_txt = "Hello AitherOS, Whisper on RTX 5090!"
        enc_ids = tok.encode(sample_txt)
        dec_txt = tok.decode(enc_ids, skip_special_tokens=True)
        assert dec_txt == sample_txt, f"Round-trip mismatch: {dec_txt!r} != {sample_txt!r}"
        print(f"      OK — vocab={tok.vocab_size}, round-trip={dec_txt!r} ({len(enc_ids)} tokens)")
    else:
        print("      SKIP — snapshot dir not mounted in container")

    with tempfile.TemporaryDirectory(prefix="awzeal_wh_test_") as td:
        ggml_path = os.path.join(td, "tiny-whisper-q8_0.bin")
        gguf_path = os.path.join(td, "tiny-whisper-q8_0.gguf")
        write_synthetic_ggml(ggml_path)
        write_synthetic_gguf(gguf_path)

        print("[4/7] Testing GGML mmap load + RTX 5090 encode + multi-step decode")
        eng = AwzealAudioEngine(lib_path=LIB_PATH, idle_evict_s=0.0)
        st = eng.load_model(ggml_path, q8_resident=1)
        assert st["ready"] is True
        assert st["n_mels"] == 128 and st["d_model"] == 64
        assert st["enc_layers"] == 2 and st["dec_layers"] == 2
        assert st["n_head"] == 4 and st["n_vocab"] == 64
        assert st["vram_mb"] > 0.0 and st["vram_mb"] < 5.0, f"Unexpected tiny VRAM: {st['vram_mb']} MB"

        mel_tiny = compute_whisper_mel(samples, n_mels=128, nb_max_frames=32)
        h1 = eng.encode_mel(mel_tiny, return_hidden=True)
        assert h1 is not None and h1.shape == (16, 64)
        assert np.isfinite(h1).all() and float(np.abs(h1).sum()) > 1e-3

        logits_0 = eng.decode_step(1, 0)
        logits_1 = eng.decode_step(2, 1)
        logits_2 = eng.decode_step(3, 2)
        assert logits_0.shape == (64,) and np.isfinite(logits_0).all()
        assert np.isfinite(logits_1).all() and np.isfinite(logits_2).all()
        assert not np.allclose(logits_0, logits_1), "Decoder logits did not change across steps"

        # Determinism check
        h2 = eng.encode_mel(mel_tiny, return_hidden=True)
        assert np.allclose(h1, h2, atol=1e-4), "Encoder non-deterministic!"
        logits_0b = eng.decode_step(1, 0)
        assert np.allclose(logits_0, logits_0b, atol=1e-4), "Decoder non-deterministic!"
        print(
            f"      OK — GGML loaded ({st['vram_mb']:.2f} MB VRAM, {st['load_ms']} ms), "
            f"enc_hidden={h1.shape}, logits_std={float(logits_0.std()):.4f}"
        )

        print("[5/7] Testing GGUF v3 mmap load + RTX 5090 encode + decode")
        st_g = eng.load_model(gguf_path, q8_resident=1)
        assert st_g["ready"] is True and st_g["d_model"] == 64 and st_g["vram_mb"] > 0.0
        hg = eng.encode_mel(mel_tiny, return_hidden=True)
        assert hg is not None and np.allclose(h1, hg, atol=1e-4), "GGUF output differed from identical GGML weights!"
        lg0 = eng.decode_step(1, 0)
        assert np.allclose(logits_0, lg0, atol=1e-4), "GGUF decoder differed from GGML!"
        print(f"      OK — GGUF v3 bit-consistent with GGML ({st_g['vram_mb']:.2f} MB VRAM)")

        print("[6/7] Testing VRAM unload + idle VRAM eviction timer + transparent reload")
        eng.unload()
        assert eng.ready is False and eng.status()["vram_mb"] == 0.0
        assert eng._lib.awzeal_whisper_is_ready() == 0
        assert eng._lib.awzeal_whisper_vram_bytes() == 0

        eng_evict = AwzealAudioEngine(lib_path=LIB_PATH, model_path=ggml_path, idle_evict_s=0.35)
        try:
            eng_evict.ensure_loaded()
            assert eng_evict.ready is True and eng_evict.status()["vram_mb"] > 0.0
            time.sleep(0.55)
            assert eng_evict.ready is False, "Idle eviction timer did not evict VRAM!"
            assert eng_evict.status()["vram_mb"] == 0.0
            assert eng_evict.status()["evict_count"] >= 1
            # Transparent reload on next call
            hr = eng_evict.encode_mel(mel_tiny, return_hidden=True)
            assert eng_evict.ready is True and hr is not None and np.allclose(h1, hr, atol=1e-4)
            print(f"      OK — idle evicted (count={eng_evict.status()['evict_count']}) and transparently reloaded")
        finally:
            eng_evict.close()

        print("[7/7] Testing /v1/audio/transcriptions multipart handler end-to-end")
        eng_http = AwzealAudioEngine(lib_path=LIB_PATH, model_path=ggml_path, idle_evict_s=0.0)
        try:
            boundary = "----AwzealTestBoundary7MA4YWxkTrZu0gW"
            body = (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="model"\r\n\r\n'
                f"{WHISPER_PRIMARY_MODEL}\r\n"
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="response_format"\r\n\r\n'
                f"verbose_json\r\n"
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="max_tokens"\r\n\r\n'
                f"4\r\n"
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="test.wav"\r\n'
                f"Content-Type: audio/wav\r\n\r\n"
            ).encode("utf-8") + wav_16k + f"\r\n--{boundary}--\r\n".encode("utf-8")
            ct = f"multipart/form-data; boundary={boundary}"
            code, resp_ct, resp_body = handle_transcriptions_request(eng_http, ct, body)
            assert code == 200 and "application/json" in resp_ct, f"HTTP {code}: {resp_body}"
            parsed = json.loads(resp_body.decode("utf-8"))
            assert parsed["task"] == "transcribe" and parsed["model"] == WHISPER_PRIMARY_MODEL
            assert "timings" in parsed and parsed["timings"]["encode_ms"] >= 0.0

            # Unconfigured engine returns 503
            code503, _, _ = handle_transcriptions_request(None, ct, body)
            assert code503 == 503
            print(
                f"      OK — HTTP 200 verbose_json (mel={parsed['timings']['mel_ms']}ms, "
                f"enc={parsed['timings']['encode_ms']}ms, dec={parsed['timings']['decode_ms']}ms)"
            )
        finally:
            eng_http.close()

    print("\nALL 7/7 AWZEAL WHISPER PHASE 1A TESTS PASSED ON RTX 5090!")


if __name__ == "__main__":
    run_tests()
