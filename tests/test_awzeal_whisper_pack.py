#!/usr/bin/env python3
"""Pytest verification suite for the packed Whisper-large-v3-turbo Q8_0 GGUF.

Verifies:
1. GGUF v3 header, 32-byte alignment, and exact metadata keys expected by
   `src/cuda/awzeal_whisper.cu` (`wh_parse_gguf`).
2. Complete 1:1 coverage of every tensor requested by `awzeal_whisper_load`
   (587 tensors: exact names, reversed GGML `ne` shapes, F32/Q8_0 dtypes,
   exact byte sizes, and all-finite non-zero weights).
3. Numerical parity between `/srv/aither-models/whisper-gguf/whisper-large-v3-turbo-q8_0.gguf`
   and the source CTranslate2 `model.bin` (bit-exact F32, cosine > 0.9999 for Q8_0).
4. Copied side files (`tokenizer.json`, `config.json`, `preprocessor_config.json`)
   and `WhisperTokenizer` exact round-trip of
   "I am Aither. Welcome to AitherOS on port 8443.".
5. CPU/mock audio pipeline tests (`load_wav_pcm16k`, `compute_whisper_mel`,
   multipart `/v1/audio/transcriptions` handler).
6. Optional `ctypes.CDLL` check on `/opt/awzeal/out-bonsai/libawzeal_whisper.so`
   (cleanly skipped when host lacks CUDA runtime libraries like `libcublas.so.12`).
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, "/opt/awzeal")
from awzeal_audio_engine import (
    WHISPER_EOT_ID,
    WHISPER_LANG_EN_ID,
    WHISPER_NO_TIMESTAMPS_ID,
    WHISPER_PRIMARY_MODEL,
    WHISPER_SOT_ID,
    WHISPER_TRANSCRIBE_ID,
    WhisperTokenizer,
    compute_whisper_mel,
    handle_transcriptions_request,
    load_wav_pcm16k,
)
from pack_whisper_gguf import (
    DEFAULT_CT2_SNAPSHOT,
    DEFAULT_OUT_DIR,
    DEFAULT_OUT_FILE,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_Q8_0,
    GGUF_ALIGNMENT,
    GGUF_MAGIC,
    GGUF_VERSION,
    GT_ARRAY,
    GT_BOOL,
    GT_FLOAT32,
    GT_FLOAT64,
    GT_INT8,
    GT_INT16,
    GT_INT32,
    GT_INT64,
    GT_STRING,
    GT_UINT8,
    GT_UINT16,
    GT_UINT32,
    GT_UINT64,
    CT2ModelReader,
    dequantize_q8_0,
)
from test_awzeal_whisper import make_sine_wav, write_synthetic_gguf

GGUF_DIR = Path(DEFAULT_OUT_DIR)
GGUF_PATH = GGUF_DIR / DEFAULT_OUT_FILE
CT2_MODEL_BIN = Path(DEFAULT_CT2_SNAPSHOT) / "model.bin"
WHISPER_CU_PATH = Path("/opt/awzeal/awzeal_whisper.cu")
WHISPER_SO_PATH = Path("/opt/awzeal/out-bonsai/libawzeal_whisper.so")


@dataclass(frozen=True)
class GGUFTensorInfo:
    name: str
    ne: tuple[int, ...]
    gtype: int
    offset: int
    nbytes: int


def _calc_nbytes(gtype: int, ne: tuple[int, ...]) -> int:
    nelem = 1
    for d in ne:
        nelem *= d
    if gtype == GGML_TYPE_F32:
        return nelem * 4
    if gtype == GGML_TYPE_F16:
        return nelem * 2
    if gtype == GGML_TYPE_Q8_0:
        assert nelem % 32 == 0
        return (nelem // 32) * 34
    raise ValueError(f"Unsupported GGML type {gtype}")


def _read_gguf_value(fp: Any, vt: int) -> Any:
    if vt == GT_UINT8:
        return struct.unpack("<B", fp.read(1))[0]
    if vt == GT_INT8:
        return struct.unpack("<b", fp.read(1))[0]
    if vt == GT_UINT16:
        return struct.unpack("<H", fp.read(2))[0]
    if vt == GT_INT16:
        return struct.unpack("<h", fp.read(2))[0]
    if vt == GT_UINT32:
        return struct.unpack("<I", fp.read(4))[0]
    if vt == GT_INT32:
        return struct.unpack("<i", fp.read(4))[0]
    if vt == GT_FLOAT32:
        return struct.unpack("<f", fp.read(4))[0]
    if vt == GT_BOOL:
        return bool(struct.unpack("<B", fp.read(1))[0])
    if vt == GT_STRING:
        slen = struct.unpack("<Q", fp.read(8))[0]
        return fp.read(slen).decode("utf-8")
    if vt == GT_UINT64:
        return struct.unpack("<Q", fp.read(8))[0]
    if vt == GT_INT64:
        return struct.unpack("<q", fp.read(8))[0]
    if vt == GT_FLOAT64:
        return struct.unpack("<d", fp.read(8))[0]
    if vt == GT_ARRAY:
        et, cnt = struct.unpack("<IQ", fp.read(12))
        return [_read_gguf_value(fp, et) for _ in range(cnt)]
    raise ValueError(f"Unsupported GGUF val type {vt}")


def parse_gguf(path: Path) -> tuple[int, int, dict[str, Any], dict[str, GGUFTensorInfo], int, int]:
    """Mirror `wh_parse_gguf` in `src/cuda/awzeal_whisper.cu`."""
    file_size = path.stat().st_size
    with open(path, "rb") as fp:
        magic, version, n_tensors, n_kv = struct.unpack("<IIQQ", fp.read(24))
        kvs: dict[str, Any] = {}
        for _ in range(n_kv):
            klen = struct.unpack("<Q", fp.read(8))[0]
            key = fp.read(klen).decode("utf-8")
            vt = struct.unpack("<I", fp.read(4))[0]
            kvs[key] = _read_gguf_value(fp, vt)

        alignment = int(kvs.get("general.alignment", 32))
        tensors: dict[str, GGUFTensorInfo] = {}
        for _ in range(n_tensors):
            nlen = struct.unpack("<Q", fp.read(8))[0]
            name = fp.read(nlen).decode("utf-8")
            ndims = struct.unpack("<I", fp.read(4))[0]
            assert 1 <= ndims <= 4, f"Invalid ndims={ndims} for {name}"
            ne = struct.unpack(f"<{ndims}Q", fp.read(8 * ndims))
            gtype, off = struct.unpack("<IQ", fp.read(12))
            nb = _calc_nbytes(gtype, ne)
            tensors[name] = GGUFTensorInfo(name=name, ne=ne, gtype=gtype, offset=off, nbytes=nb)

        data_base = ((fp.tell() + alignment - 1) // alignment) * alignment
        for td in tensors.values():
            assert data_base + td.offset + td.nbytes <= file_size, f"Tensor {td.name} out of bounds"
    return magic, version, kvs, tensors, data_base, file_size


def read_gguf_tensor_f32(path: Path, td: GGUFTensorInfo, data_base: int) -> np.ndarray:
    nelem = 1
    for d in td.ne:
        nelem *= d
    with open(path, "rb") as fp:
        fp.seek(data_base + td.offset)
        raw = fp.read(td.nbytes)
    assert len(raw) == td.nbytes
    if td.gtype == GGML_TYPE_F32:
        arr = np.frombuffer(raw, dtype=np.float32).copy()
    elif td.gtype == GGML_TYPE_F16:
        arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    elif td.gtype == GGML_TYPE_Q8_0:
        arr = dequantize_q8_0(raw, nelem)
    else:
        raise ValueError(f"Unsupported type {td.gtype}")
    # GGML ne is reversed from NumPy row-major shape
    return arr.reshape(tuple(reversed(td.ne)))


def expected_whisper_v3_turbo_tensors() -> dict[str, tuple[tuple[int, ...], int]]:
    """Exact map of every tensor required by `awzeal_whisper_load` in `awzeal_whisper.cu`."""
    D = 1280
    F = 5120
    N_MELS = 128
    N_AUDIO_CTX = 1500
    N_TEXT_CTX = 448
    N_VOCAB = 51866
    N_ENC = 32
    N_DEC = 4

    exp: dict[str, tuple[tuple[int, ...], int]] = {
        "encoder.conv1.weight": ((3, N_MELS, D), GGML_TYPE_F32),
        "encoder.conv1.bias": ((D,), GGML_TYPE_F32),
        "encoder.conv2.weight": ((3, D, D), GGML_TYPE_F32),
        "encoder.conv2.bias": ((D,), GGML_TYPE_F32),
        "encoder.positional_embedding": ((D, N_AUDIO_CTX), GGML_TYPE_F32),
        "encoder.ln_post.weight": ((D,), GGML_TYPE_F32),
        "encoder.ln_post.bias": ((D,), GGML_TYPE_F32),
        "decoder.token_embedding.weight": ((D, N_VOCAB), GGML_TYPE_Q8_0),
        "decoder.positional_embedding": ((D, N_TEXT_CTX), GGML_TYPE_F32),
        "decoder.ln.weight": ((D,), GGML_TYPE_F32),
        "decoder.ln.bias": ((D,), GGML_TYPE_F32),
    }

    for l in range(N_ENC):
        p = f"encoder.blocks.{l}"
        exp[f"{p}.attn_ln.weight"] = ((D,), GGML_TYPE_F32)
        exp[f"{p}.attn_ln.bias"] = ((D,), GGML_TYPE_F32)
        exp[f"{p}.attn.query.weight"] = ((D, D), GGML_TYPE_Q8_0)
        exp[f"{p}.attn.query.bias"] = ((D,), GGML_TYPE_F32)
        exp[f"{p}.attn.key.weight"] = ((D, D), GGML_TYPE_Q8_0)
        exp[f"{p}.attn.value.weight"] = ((D, D), GGML_TYPE_Q8_0)
        exp[f"{p}.attn.value.bias"] = ((D,), GGML_TYPE_F32)
        exp[f"{p}.attn.out.weight"] = ((D, D), GGML_TYPE_Q8_0)
        exp[f"{p}.attn.out.bias"] = ((D,), GGML_TYPE_F32)
        exp[f"{p}.mlp_ln.weight"] = ((D,), GGML_TYPE_F32)
        exp[f"{p}.mlp_ln.bias"] = ((D,), GGML_TYPE_F32)
        exp[f"{p}.mlp.0.weight"] = ((D, F), GGML_TYPE_Q8_0)
        exp[f"{p}.mlp.0.bias"] = ((F,), GGML_TYPE_F32)
        exp[f"{p}.mlp.2.weight"] = ((F, D), GGML_TYPE_Q8_0)
        exp[f"{p}.mlp.2.bias"] = ((D,), GGML_TYPE_F32)

    for l in range(N_DEC):
        p = f"decoder.blocks.{l}"
        exp[f"{p}.attn_ln.weight"] = ((D,), GGML_TYPE_F32)
        exp[f"{p}.attn_ln.bias"] = ((D,), GGML_TYPE_F32)
        exp[f"{p}.attn.query.weight"] = ((D, D), GGML_TYPE_Q8_0)
        exp[f"{p}.attn.query.bias"] = ((D,), GGML_TYPE_F32)
        exp[f"{p}.attn.key.weight"] = ((D, D), GGML_TYPE_Q8_0)
        exp[f"{p}.attn.value.weight"] = ((D, D), GGML_TYPE_Q8_0)
        exp[f"{p}.attn.value.bias"] = ((D,), GGML_TYPE_F32)
        exp[f"{p}.attn.out.weight"] = ((D, D), GGML_TYPE_Q8_0)
        exp[f"{p}.attn.out.bias"] = ((D,), GGML_TYPE_F32)

        exp[f"{p}.cross_attn_ln.weight"] = ((D,), GGML_TYPE_F32)
        exp[f"{p}.cross_attn_ln.bias"] = ((D,), GGML_TYPE_F32)
        exp[f"{p}.cross_attn.query.weight"] = ((D, D), GGML_TYPE_Q8_0)
        exp[f"{p}.cross_attn.query.bias"] = ((D,), GGML_TYPE_F32)
        exp[f"{p}.cross_attn.key.weight"] = ((D, D), GGML_TYPE_Q8_0)
        exp[f"{p}.cross_attn.value.weight"] = ((D, D), GGML_TYPE_Q8_0)
        exp[f"{p}.cross_attn.value.bias"] = ((D,), GGML_TYPE_F32)
        exp[f"{p}.cross_attn.out.weight"] = ((D, D), GGML_TYPE_Q8_0)
        exp[f"{p}.cross_attn.out.bias"] = ((D,), GGML_TYPE_F32)

        exp[f"{p}.mlp_ln.weight"] = ((D,), GGML_TYPE_F32)
        exp[f"{p}.mlp_ln.bias"] = ((D,), GGML_TYPE_F32)
        exp[f"{p}.mlp.0.weight"] = ((D, F), GGML_TYPE_Q8_0)
        exp[f"{p}.mlp.0.bias"] = ((F,), GGML_TYPE_F32)
        exp[f"{p}.mlp.2.weight"] = ((F, D), GGML_TYPE_Q8_0)
        exp[f"{p}.mlp.2.bias"] = ((D,), GGML_TYPE_F32)

    return exp


@pytest.fixture(scope="module")
def parsed_gguf() -> tuple[int, int, dict[str, Any], dict[str, GGUFTensorInfo], int, int]:
    assert GGUF_PATH.is_file(), f"Generated GGUF missing: {GGUF_PATH}"
    return parse_gguf(GGUF_PATH)


# ---------------------------------------------------------------------------
# 1. GGUF Header, Metadata & Alignment Tests
# ---------------------------------------------------------------------------

def test_gguf_header_and_metadata(parsed_gguf: Any) -> None:
    magic, version, kvs, tensors, data_base, file_size = parsed_gguf
    assert magic == GGUF_MAGIC
    assert version == GGUF_VERSION
    assert data_base % GGUF_ALIGNMENT == 0
    assert file_size % GGUF_ALIGNMENT == 0
    assert len(tensors) == 587

    assert kvs["general.architecture"] == "whisper"
    assert kvs["general.name"] == "whisper-large-v3-turbo"
    assert kvs["general.alignment"] == 32
    assert kvs["whisper.encoder.block_count"] == 32
    assert kvs["whisper.decoder.block_count"] == 4
    assert kvs["whisper.embedding_length"] == 1280
    assert kvs["whisper.feed_forward_length"] == 5120
    assert kvs["whisper.attention.head_count"] == 20
    assert kvs["whisper.n_mels"] == 128
    assert kvs["whisper.n_audio_ctx"] == 1500
    assert kvs["whisper.n_text_ctx"] == 448
    assert kvs["whisper.vocab_size"] == 51866


# ---------------------------------------------------------------------------
# 2. Complete Tensor Coverage (Cross-Checked Against awzeal_whisper.cu)
# ---------------------------------------------------------------------------

def test_cu_source_tensor_names_match_expected() -> None:
    """Parse `src/cuda/awzeal_whisper.cu` directly to guarantee zero missed tensor names."""
    src = WHISPER_CU_PATH.read_text(encoding="utf-8")
    # Static wh_find(..., "...") names
    static_names = set(re.findall(r'wh_find\([^,]+,[^,]+,\s*"([^"]+)"\)', src))
    # Dynamic snprintf(nm, sizeof(nm), "encoder.blocks.%d. ...", l) / decoder.blocks.%d. ...
    dyn_patterns = set(re.findall(r'snprintf\(nm,\s*sizeof\(nm\),\s*"([^"]+)"', src))

    required_from_cu: set[str] = set(static_names)
    for pat in dyn_patterns:
        if pat.startswith("encoder.blocks.%d."):
            for l in range(32):
                required_from_cu.add(pat % l)
        elif pat.startswith("decoder.blocks.%d."):
            for l in range(4):
                required_from_cu.add(pat % l)

    expected = set(expected_whisper_v3_turbo_tensors().keys())
    assert required_from_cu == expected, (
        f"Mismatch vs awzeal_whisper.cu: missing={required_from_cu - expected}, "
        f"extra={expected - required_from_cu}"
    )


def test_all_587_tensors_shapes_dtypes_alignment_and_finite(parsed_gguf: Any) -> None:
    _, _, _, tensors, data_base, _ = parsed_gguf
    expected = expected_whisper_v3_turbo_tensors()

    assert set(tensors.keys()) == set(expected.keys())

    with open(GGUF_PATH, "rb") as fp:
        for name, (exp_ne, exp_type) in expected.items():
            td = tensors[name]
            assert td.ne == exp_ne, f"{name}: ne={td.ne} != {exp_ne}"
            assert td.gtype == exp_type, f"{name}: gtype={td.gtype} != {exp_type}"
            assert td.offset % GGUF_ALIGNMENT == 0, f"{name}: unaligned offset {td.offset}"

            fp.seek(data_base + td.offset)
            raw = fp.read(td.nbytes)
            assert len(raw) == td.nbytes

            nelem = 1
            for d in td.ne:
                nelem *= d
            if td.gtype == GGML_TYPE_F32:
                arr = np.frombuffer(raw, dtype=np.float32)
            elif td.gtype == GGML_TYPE_Q8_0:
                arr = dequantize_q8_0(raw, nelem)
            else:
                pytest.fail(f"Unexpected dtype {td.gtype} for {name}")

            assert np.isfinite(arr).all(), f"Non-finite values in {name}"
            assert float(np.max(np.abs(arr))) > 0.0, f"All-zero tensor {name}"


# ---------------------------------------------------------------------------
# 3. Direct Weight Numerical Parity vs CTranslate2 `model.bin`
# ---------------------------------------------------------------------------

def test_numerical_weight_parity_vs_ct2(parsed_gguf: Any) -> None:
    _, _, _, tensors, data_base, _ = parsed_gguf
    assert CT2_MODEL_BIN.is_file(), f"Missing CT2 source {CT2_MODEL_BIN}"
    D = 1280

    with CT2ModelReader(CT2_MODEL_BIN) as r:
        # Bit-exact F32 checks
        f32_pairs = [
            ("encoder.conv1.weight", r.get_f32("encoder/conv1/weight")),
            ("encoder.conv1.bias", r.get_f32("encoder/conv1/bias")),
            ("encoder.conv2.weight", r.get_f32("encoder/conv2/weight")),
            ("encoder.conv2.bias", r.get_f32("encoder/conv2/bias")),
            ("encoder.positional_embedding", r.get_f32("encoder/position_encodings/encodings")),
            ("encoder.ln_post.weight", r.get_f32("encoder/layer_norm/gamma")),
            ("encoder.ln_post.bias", r.get_f32("encoder/layer_norm/beta")),
            ("decoder.positional_embedding", r.get_f32("decoder/position_encodings/encodings")),
            ("decoder.ln.weight", r.get_f32("decoder/layer_norm/gamma")),
            ("decoder.ln.bias", r.get_f32("decoder/layer_norm/beta")),
            ("encoder.blocks.0.attn.query.bias", r.get_f32("encoder/layer_0/self_attention/linear_0/bias")[0:D]),
            ("encoder.blocks.0.attn.value.bias", r.get_f32("encoder/layer_0/self_attention/linear_0/bias")[2 * D : 3 * D]),
            ("encoder.blocks.31.mlp.2.bias", r.get_f32("encoder/layer_31/ffn/linear_1/bias")),
            ("decoder.blocks.3.cross_attn.value.bias", r.get_f32("decoder/layer_3/attention/linear_1/bias")[D : 2 * D]),
        ]
        for gname, ref in f32_pairs:
            got = read_gguf_tensor_f32(GGUF_PATH, tensors[gname], data_base)
            assert got.shape == ref.shape, f"{gname}: shape {got.shape} != {ref.shape}"
            assert np.array_equal(got, ref), f"{gname}: F32 mismatch vs CT2"

        # High-precision Q8_0 dequant parity checks (including fused QKV & KV splits + tok_emb)
        q8_pairs = [
            ("encoder.blocks.0.attn.query.weight", r.get_f32("encoder/layer_0/self_attention/linear_0/weight")[0:D, :]),
            ("encoder.blocks.0.attn.key.weight", r.get_f32("encoder/layer_0/self_attention/linear_0/weight")[D : 2 * D, :]),
            ("encoder.blocks.0.attn.value.weight", r.get_f32("encoder/layer_0/self_attention/linear_0/weight")[2 * D : 3 * D, :]),
            ("encoder.blocks.31.attn.out.weight", r.get_f32("encoder/layer_31/self_attention/linear_1/weight")),
            ("encoder.blocks.31.mlp.0.weight", r.get_f32("encoder/layer_31/ffn/linear_0/weight")),
            ("encoder.blocks.31.mlp.2.weight", r.get_f32("encoder/layer_31/ffn/linear_1/weight")),
            ("decoder.token_embedding.weight", r.get_f32("decoder/embeddings/weight")),
            ("decoder.blocks.0.attn.key.weight", r.get_f32("decoder/layer_0/self_attention/linear_0/weight")[D : 2 * D, :]),
            ("decoder.blocks.0.cross_attn.key.weight", r.get_f32("decoder/layer_0/attention/linear_1/weight")[0:D, :]),
            ("decoder.blocks.0.cross_attn.value.weight", r.get_f32("decoder/layer_0/attention/linear_1/weight")[D : 2 * D, :]),
            ("decoder.blocks.3.cross_attn.out.weight", r.get_f32("decoder/layer_3/attention/linear_2/weight")),
            ("decoder.blocks.3.mlp.2.weight", r.get_f32("decoder/layer_3/ffn/linear_1/weight")),
        ]
        for gname, ref in q8_pairs:
            got = read_gguf_tensor_f32(GGUF_PATH, tensors[gname], data_base)
            assert got.shape == ref.shape, f"{gname}: shape {got.shape} != {ref.shape}"
            cos = float(np.dot(got.ravel(), ref.ravel()) / (np.linalg.norm(got) * np.linalg.norm(ref)))
            rel_rmse = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
            assert cos > 0.9999, f"{gname}: low Q8_0 cosine {cos}"
            assert rel_rmse < 0.01, f"{gname}: high Q8_0 rel_rmse {rel_rmse}"


# ---------------------------------------------------------------------------
# 4. Copied Side Files & WhisperTokenizer Round-Trip
# ---------------------------------------------------------------------------

def test_side_files_and_tokenizer_roundtrip() -> None:
    for fname in ("tokenizer.json", "config.json", "preprocessor_config.json"):
        p = GGUF_DIR / fname
        assert p.is_file() and p.stat().st_size > 0, f"Missing copied file {p}"

    tok = WhisperTokenizer(str(GGUF_DIR))
    assert tok.vocab_size == 51866
    assert tok.eot_id == WHISPER_EOT_ID
    assert tok.sot_id == WHISPER_SOT_ID
    assert tok.language_token_id("en") == WHISPER_LANG_EN_ID
    assert tok.transcribe_id == WHISPER_TRANSCRIBE_ID
    assert tok.no_timestamps_id == WHISPER_NO_TIMESTAMPS_ID
    assert len(tok.suppress_ids) > 50

    phrase = "I am Aither. Welcome to AitherOS on port 8443."
    ids = tok.encode(phrase)
    assert len(ids) > 5 and all(0 <= i < 51866 for i in ids)
    decoded = tok.decode(ids, skip_special_tokens=True)
    assert decoded == phrase, f"Round-trip mismatch: {decoded!r} != {phrase!r}"


# ---------------------------------------------------------------------------
# 5. CPU / Mock Audio Engine & Multipart Handler Tests
# ---------------------------------------------------------------------------

def test_cpu_wav_mel_and_mock_transcriptions_handler() -> None:
    wav_16k = make_sine_wav(440.0, 0.5, sample_rate=16000, channels=1)
    samples, dur = load_wav_pcm16k(wav_16k)
    assert abs(dur - 0.5) < 1e-3 and len(samples) == 8000

    wav_44k = make_sine_wav(440.0, 0.5, sample_rate=44100, channels=2)
    samples_rs, dur_rs = load_wav_pcm16k(wav_44k)
    assert abs(dur_rs - 0.5) < 1e-2 and abs(len(samples_rs) - 8000) <= 2

    mel = compute_whisper_mel(samples, n_mels=128, nb_max_frames=3000)
    assert mel.shape == (128, 3000) and mel.dtype == np.float32
    assert np.isfinite(mel).all()
    assert float(mel.min()) >= -2.5 and float(mel.max()) <= 3.0

    # Verify AwzealAudioEngine discovers the generated GGUF & tokenizer without loading CUDA yet
    from awzeal_audio_engine import AwzealAudioEngine

    real_eng = AwzealAudioEngine(
        model_path=str(GGUF_PATH),
        tokenizer_dir=str(GGUF_DIR),
        idle_evict_s=0.0,
    )
    assert real_eng.configured is True
    assert real_eng.ready is False
    st = real_eng.status()
    assert st["weights"] == DEFAULT_OUT_FILE
    assert st["configured"] is True

    # Mock engine for /v1/audio/transcriptions HTTP multipart verification
    class _MockAudioEngine:
        ready = True
        configured = True

        def transcribe(self, audio_bytes: bytes, **kw: Any) -> dict[str, Any]:
            s, d = load_wav_pcm16k(audio_bytes)
            m = compute_whisper_mel(s, n_mels=128, nb_max_frames=3000)
            assert m.shape == (128, 3000)
            return {
                "text": "I am Aither. Welcome to AitherOS on port 8443.",
                "language": kw.get("language", "en"),
                "duration": round(d, 3),
                "model": kw.get("model", WHISPER_PRIMARY_MODEL),
                "tokens": [1, 2, 3],
                "timings": {"mel_ms": 1.0, "encode_ms": 2.0, "decode_ms": 3.0, "total_ms": 6.0, "vram_mb": 0.0},
            }

    boundary = "----AwzealPackTestBoundary"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="model"\r\n\r\n'
        f"{WHISPER_PRIMARY_MODEL}\r\n"
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="response_format"\r\n\r\n'
        f"verbose_json\r\n"
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="test.wav"\r\n'
        f"Content-Type: audio/wav\r\n\r\n"
    ).encode("utf-8") + wav_16k + f"\r\n--{boundary}--\r\n".encode("utf-8")
    ct = f"multipart/form-data; boundary={boundary}"

    code503, _, _ = handle_transcriptions_request(None, ct, body)
    assert code503 == 503

    code200, resp_ct, resp_body = handle_transcriptions_request(_MockAudioEngine(), ct, body)
    assert code200 == 200 and "application/json" in resp_ct
    parsed = json.loads(resp_body.decode("utf-8"))
    assert parsed["text"] == "I am Aither. Welcome to AitherOS on port 8443."
    assert parsed["model"] == WHISPER_PRIMARY_MODEL


# ---------------------------------------------------------------------------
# 6. Optional ctypes / libawzeal_whisper.so GPU Check (Clean Skip if No Host CUDA)
# ---------------------------------------------------------------------------

def test_libawzeal_whisper_ctypes_load_or_skip() -> None:
    assert WHISPER_SO_PATH.is_file(), f"Missing compiled shared library {WHISPER_SO_PATH}"
    try:
        lib = ctypes.CDLL(str(WHISPER_SO_PATH))
    except OSError as exc:
        pytest.skip(f"Host lacks CUDA runtime for libawzeal_whisper.so: {exc}")

    # Verify exported Plane 1 C ABI symbols
    for sym in (
        "awzeal_whisper_load",
        "awzeal_whisper_unload",
        "awzeal_whisper_is_ready",
        "awzeal_whisper_vram_bytes",
        "awzeal_whisper_dims",
        "awzeal_whisper_encode",
        "awzeal_whisper_decode_step",
    ):
        assert hasattr(lib, sym), f"Missing symbol {sym} in {WHISPER_SO_PATH}"

    # Tiny synthetic GGUF load/unload smoke check (<2 MB VRAM)
    with tempfile.TemporaryDirectory(prefix="awzeal_wh_pack_gpu_") as td:
        tiny_gguf = os.path.join(td, "tiny.gguf")
        write_synthetic_gguf(tiny_gguf)
        lib.awzeal_whisper_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.awzeal_whisper_load.restype = ctypes.c_int
        lib.awzeal_whisper_unload.argtypes = []
        lib.awzeal_whisper_unload.restype = None
        rc = lib.awzeal_whisper_load(tiny_gguf.encode("utf-8"), 1)
        try:
            assert rc == 0, f"awzeal_whisper_load returned {rc}"
        finally:
            lib.awzeal_whisper_unload()
