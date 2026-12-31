#!/usr/bin/env python3
"""awzeal_audio_engine — Plane 1 Native CUDA Whisper-large-v3-turbo STT Engine.

Wraps `/opt/awzeal/out-bonsai/libawzeal_whisper.so` with:
- Pure-stdlib WAV/PCM loader (+ scipy polyphase resampler to 16 kHz mono)
- Exact 128-bin Whisper v3 log-mel spectrogram in numpy/scipy (n_fft=400, hop=160)
- Pure-stdlib Whisper BPE tokenizer loaded from `tokenizer.json` + `config.json`
- On-demand GPU upload + idle VRAM eviction timer (`awzeal_whisper_load`/`unload`)
- OpenAI-compatible `/v1/audio/transcriptions` multipart handler helper

Strict 3-Plane TCB boundary:
- Plane 1 ONLY (CUDA + cuBLAS + POSIX mmap; zero PyTorch, zero DB/secrets/ops-daemon).
"""
from __future__ import annotations

import ctypes
import glob
import io
import json
import math
import os
import re
import struct
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
try:
    from scipy.signal import resample_poly
except ImportError:  # pragma: no cover - optional dependency fallback
    def resample_poly(x: np.ndarray, up: int, down: int) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32).reshape(-1)
        if len(arr) == 0 or up == down:
            return arr
        out_len = max(1, int(math.ceil(len(arr) * float(up) / float(down))))
        xp = np.arange(len(arr), dtype=np.float64)
        x_new = np.linspace(0.0, max(0, len(arr) - 1), num=out_len, dtype=np.float64)
        return np.interp(x_new, xp, arr.astype(np.float64)).astype(np.float32)

WHISPER_PRIMARY_MODEL = "whisper-large-v3-turbo"
WHISPER_COMPAT_ALIASES = (
    "whisper-large-v3-turbo",
    "whisper-1",
    "aither-whisper-v3-turbo",
    "aither-stt",
)
DEFAULT_WHISPER_LIB = "/opt/awzeal/out-bonsai/libawzeal_whisper.so"
DEFAULT_TOKENIZER_GLOB = (
    "/srv/aither-models/whisper-hf/models--deepdml--faster-whisper-large-v3-turbo-ct2/snapshots/*"
)

# Whisper v3 canonical preprocessing parameters (matches preprocessor_config.json)
WHISPER_SAMPLE_RATE = 16000
WHISPER_N_FFT = 400
WHISPER_HOP_LENGTH = 160
WHISPER_N_MELS = 128
WHISPER_CHUNK_SECONDS = 30
WHISPER_N_SAMPLES = WHISPER_SAMPLE_RATE * WHISPER_CHUNK_SECONDS  # 480000
WHISPER_NB_MAX_FRAMES = 3000

# Whisper v3 canonical special token IDs
WHISPER_EOT_ID = 50257
WHISPER_SOT_ID = 50258
WHISPER_LANG_EN_ID = 50259
WHISPER_TRANSLATE_ID = 50359
WHISPER_TRANSCRIBE_ID = 50360
WHISPER_NO_TIMESTAMPS_ID = 50364


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib WAV / PCM Loader (16 kHz Mono Float32)
# ---------------------------------------------------------------------------

def load_wav_pcm16k(
    audio_bytes: bytes,
    *,
    raw_sample_rate: int = WHISPER_SAMPLE_RATE,
    raw_channels: int = 1,
) -> tuple[np.ndarray, float]:
    """Decode WAV (8/16/24/32-bit PCM or 32-bit IEEE float) or raw int16 PCM -> 16 kHz mono float32.

    Returns (samples_f32_16k, duration_seconds).
    """
    if not audio_bytes:
        return np.zeros(0, dtype=np.float32), 0.0

    # Check RIFF/WAVE header
    if len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        sr, nch, samples = _decode_wav_bytes(audio_bytes)
    else:
        # Raw signed 16-bit little-endian PCM fallback
        n_samp = len(audio_bytes) // 2
        samples = np.frombuffer(audio_bytes[: n_samp * 2], dtype="<i2").astype(np.float32) / 32768.0
        sr = int(raw_sample_rate)
        nch = max(1, int(raw_channels))
        if nch > 1:
            n_frames = len(samples) // nch
            samples = samples[: n_frames * nch].reshape(n_frames, nch).mean(axis=1)

    duration_s = float(len(samples)) / float(sr) if sr > 0 else 0.0
    if sr != WHISPER_SAMPLE_RATE and len(samples) > 0:
        g = math.gcd(WHISPER_SAMPLE_RATE, sr)
        up = WHISPER_SAMPLE_RATE // g
        down = sr // g
        samples = resample_poly(samples, up, down).astype(np.float32, copy=False)

    return np.ascontiguousarray(samples, dtype=np.float32), duration_s


def _decode_wav_bytes(data: bytes) -> tuple[int, int, np.ndarray]:
    """Parse standard PCM or IEEE-float WAV via stdlib wave + RIFF chunk fallback."""
    # First check format tag in fmt chunk for IEEE float (tag == 3)
    fmt_tag = 1
    sr = WHISPER_SAMPLE_RATE
    nch = 1
    bits_per_sample = 16
    data_chunk: bytes | None = None

    pos = 12
    n = len(data)
    while pos + 8 <= n:
        cid = data[pos : pos + 4]
        csz = struct.unpack_from("<I", data, pos + 4)[0]
        body_start = pos + 8
        body_end = min(n, body_start + csz)
        if cid == b"fmt " and (body_end - body_start) >= 16:
            fmt_tag, nch, sr, _br, _ba, bits_per_sample = struct.unpack_from("<HHIIHH", data, body_start)
        elif cid == b"data":
            data_chunk = data[body_start:body_end]
            break
        pos = body_start + csz + (csz & 1)

    if fmt_tag == 3 and bits_per_sample == 32 and data_chunk is not None:
        n_samp = len(data_chunk) // 4
        arr = np.frombuffer(data_chunk[: n_samp * 4], dtype="<f4").astype(np.float32, copy=True)
        if nch > 1:
            nf = len(arr) // nch
            arr = arr[: nf * nch].reshape(nf, nch).mean(axis=1)
        return sr, nch, arr

    # Standard PCM via stdlib wave
    with wave.open(io.BytesIO(data), "rb") as wf:
        nch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_u8 = np.frombuffer(raw, dtype=np.uint8)
        n_samp = len(raw_u8) // 3
        b = raw_u8[: n_samp * 3].reshape(n_samp, 3)
        signed = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        arr = signed.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if nch > 1:
        nf = len(arr) // nch
        arr = arr[: nf * nch].reshape(nf, nch).mean(axis=1)
    return sr, nch, arr


# ---------------------------------------------------------------------------
# 2. 128-Bin Whisper v3 Log-Mel Spectrogram (Exact Slaney Mel Filterbank)
# ---------------------------------------------------------------------------

_MEL_FB_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def _hz_to_mel_slaney(hz: np.ndarray | float) -> np.ndarray:
    hz_arr = np.asarray(hz, dtype=np.float64)
    f_min = 0.0
    f_sp = 200.0 / 3.0
    mels = (hz_arr - f_min) / f_sp
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(
        hz_arr >= min_log_hz,
        min_log_mel + np.log(np.maximum(hz_arr, 1e-12) / min_log_hz) / logstep,
        mels,
    )


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    f_min = 0.0
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0
    return np.where(
        mels >= min_log_mel,
        min_log_hz * np.exp(logstep * (mels - min_log_mel)),
        f_min + f_sp * mels,
    )


def get_whisper_mel_filters(
    sample_rate: int = WHISPER_SAMPLE_RATE,
    n_fft: int = WHISPER_N_FFT,
    n_mels: int = WHISPER_N_MELS,
) -> np.ndarray:
    """Compute Slaney-normalized Whisper mel filterbank [n_mels, n_fft // 2 + 1] FP32."""
    key = (sample_rate, n_fft, n_mels)
    cached = _MEL_FB_CACHE.get(key)
    if cached is not None:
        return cached

    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs, dtype=np.float64)
    mel_min = float(_hz_to_mel_slaney(0.0))
    mel_max = float(_hz_to_mel_slaney(sample_rate / 2.0))
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    hz_pts = _mel_to_hz_slaney(mel_pts)

    f_diff = np.diff(hz_pts)
    ramps = hz_pts[:, None] - fft_freqs[None, :]

    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / f_diff[i]
        upper = ramps[i + 2] / f_diff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    # Slaney area normalization: 2.0 / (hz[i+2] - hz[i])
    enorm = 2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels])
    weights *= enorm[:, None]

    fb = np.ascontiguousarray(weights, dtype=np.float32)
    _MEL_FB_CACHE[key] = fb
    return fb


def compute_whisper_mel(
    audio_16k: np.ndarray,
    *,
    n_mels: int = WHISPER_N_MELS,
    n_fft: int = WHISPER_N_FFT,
    hop_length: int = WHISPER_HOP_LENGTH,
    nb_max_frames: int = WHISPER_NB_MAX_FRAMES,
) -> np.ndarray:
    """Compute Whisper v3 log-mel spectrogram of shape [n_mels, nb_max_frames] FP32."""
    target_samples = nb_max_frames * hop_length
    wav = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if len(wav) < target_samples:
        wav = np.pad(wav, (0, target_samples - len(wav)), mode="constant", constant_values=0.0)
    elif len(wav) > target_samples:
        wav = wav[:target_samples]

    # Reflect-pad by n_fft // 2 on both sides (matches torch.stft center=True)
    pad = n_fft // 2
    if len(wav) > pad:
        padded = np.pad(wav, (pad, pad), mode="reflect")
    else:
        padded = np.pad(wav, (pad, pad), mode="constant")

    # Frame extraction via stride tricks (zero-copy)
    n_frames_stft = 1 + (len(padded) - n_fft) // hop_length
    strides = (padded.strides[0] * hop_length, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=(n_frames_stft, n_fft), strides=strides
    )

    # Periodic Hann window (matches torch.hann_window(n_fft))
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    spec = np.fft.rfft(frames * window[None, :], n=n_fft, axis=1)
    # Drop final frame to match OpenAI Whisper magnitudes[:, :-1] -> exact nb_max_frames
    magnitudes = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    if magnitudes.shape[0] > nb_max_frames:
        magnitudes = magnitudes[:nb_max_frames]

    mel_fb = get_whisper_mel_filters(WHISPER_SAMPLE_RATE, n_fft, n_mels)
    mel_spec = mel_fb @ magnitudes.T  # [n_mels, nb_max_frames]

    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, float(log_spec.max()) - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return np.ascontiguousarray(log_spec, dtype=np.float32)


# ---------------------------------------------------------------------------
# 3. Pure-Stdlib Whisper BPE Tokenizer
# ---------------------------------------------------------------------------

def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_WH_BYTE_ENC = _bytes_to_unicode()
_WH_BYTE_DEC = {v: k for k, v in _WH_BYTE_ENC.items()}
_WH_PRE_RE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-zÀ-ÖØ-öø-ÿ]+| ?[0-9]+| ?[^\sA-Za-zÀ-ÖØ-öø-ÿ0-9]+|\s+(?!\S)|\s+"""
)


class WhisperTokenizer:
    """Zero-dependency Whisper v3 BPE tokenizer loaded from HF tokenizer.json + config.json."""

    def __init__(self, snapshot_dir: str | None = None) -> None:
        self.snapshot_dir: str | None = snapshot_dir or self._discover_snapshot_dir()
        self.vocab: dict[str, int] = {}
        self.id_to_token: dict[int, str] = {}
        self.special_ids: set[int] = set()
        self.merges: dict[tuple[str, str], int] = {}
        self.lang_to_id: dict[str, int] = {}
        self.suppress_ids: list[int] = []
        self.suppress_ids_begin: list[int] = [220, WHISPER_EOT_ID]
        self.eot_id: int = WHISPER_EOT_ID
        self.sot_id: int = WHISPER_SOT_ID
        self.transcribe_id: int = WHISPER_TRANSCRIBE_ID
        self.translate_id: int = WHISPER_TRANSLATE_ID
        self.no_timestamps_id: int = WHISPER_NO_TIMESTAMPS_ID
        self._bpe_cache: dict[str, tuple[str, ...]] = {}

        if self.snapshot_dir:
            self._load_dir(Path(self.snapshot_dir))

    @staticmethod
    def _discover_snapshot_dir() -> str | None:
        matches = sorted(glob.glob(DEFAULT_TOKENIZER_GLOB))
        for m in matches:
            if os.path.isfile(os.path.join(m, "tokenizer.json")):
                return m
        return None

    def _load_dir(self, d: Path) -> None:
        tok_path = d / "tokenizer.json"
        if tok_path.is_file():
            with open(tok_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            model = data.get("model", {})
            for tok, tid in model.get("vocab", {}).items():
                idx = int(tid)
                self.vocab[tok] = idx
                self.id_to_token[idx] = tok
            for rank, m in enumerate(model.get("merges", [])):
                if isinstance(m, str):
                    parts = m.split(" ", 1)
                elif isinstance(m, list) and len(m) == 2:
                    parts = m
                else:
                    continue
                if len(parts) == 2:
                    self.merges[(parts[0], parts[1])] = rank
            for item in data.get("added_tokens", []):
                idx = int(item["id"])
                content = str(item["content"])
                self.vocab[content] = idx
                self.id_to_token[idx] = content
                if item.get("special") or (content.startswith("<|") and content.endswith("|>")):
                    self.special_ids.add(idx)
                if content == "<|endoftext|>":
                    self.eot_id = idx
                elif content == "<|startoftranscript|>":
                    self.sot_id = idx
                elif content == "<|transcribe|>":
                    self.transcribe_id = idx
                elif content == "<|translate|>":
                    self.translate_id = idx
                elif content == "<|notimestamps|>":
                    self.no_timestamps_id = idx
                elif content.startswith("<|") and content.endswith("|>") and 2 <= len(content) - 4 <= 3:
                    code = content[2:-2]
                    if code.isalpha():
                        self.lang_to_id[code] = idx

        cfg_path = d / "config.json"
        if cfg_path.is_file():
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            if "suppress_ids" in cfg:
                self.suppress_ids = [int(x) for x in cfg["suppress_ids"]]
            if "suppress_ids_begin" in cfg:
                self.suppress_ids_begin = [int(x) for x in cfg["suppress_ids_begin"]]

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def language_token_id(self, language: str | None = "en") -> int:
        if not language:
            return self.lang_to_id.get("en", WHISPER_LANG_EN_ID)
        code = str(language).strip().lower().split("-")[0]
        return self.lang_to_id.get(code, self.lang_to_id.get("en", WHISPER_LANG_EN_ID))

    def _bpe(self, token: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        if len(word) <= 1:
            self._bpe_cache[token] = word
            return word
        merges = self.merges
        while len(word) > 1:
            best_rank = None
            best_pair = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = merges.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            new_word: list[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
        if len(self._bpe_cache) < 32768:
            self._bpe_cache[token] = word
        return word

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        vocab = self.vocab
        for m in _WH_PRE_RE.finditer(text):
            piece = "".join(_WH_BYTE_ENC[b] for b in m.group(0).encode("utf-8"))
            for sub in self._bpe(piece):
                tid = vocab.get(sub)
                if tid is not None:
                    ids.append(tid)
        return ids

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = True) -> str:
        raw_bytes = bytearray()
        for tid in token_ids:
            if skip_special_tokens and tid in self.special_ids:
                continue
            tok = self.id_to_token.get(int(tid))
            if tok is None:
                continue
            if tok.startswith("<|") and tok.endswith("|>"):
                if not skip_special_tokens:
                    raw_bytes.extend(tok.encode("utf-8"))
                continue
            for ch in tok:
                b = _WH_BYTE_DEC.get(ch)
                if b is not None:
                    raw_bytes.append(b)
                else:
                    raw_bytes.extend(ch.encode("utf-8"))
        return raw_bytes.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# 4. Plane 1 AwzealAudioEngine (ctypes + Idle VRAM Eviction Timer)
# ---------------------------------------------------------------------------

class AwzealAudioEngine:
    """Plane 1 GPU Whisper STT Engine with on-demand upload and idle VRAM eviction."""

    def __init__(
        self,
        lib_path: str = DEFAULT_WHISPER_LIB,
        model_path: str | None = None,
        tokenizer_dir: str | None = None,
        *,
        q8_resident: int = 1,
        idle_evict_s: float = 120.0,
    ) -> None:
        self.lib_path = str(lib_path)
        self._model_path: str | None = str(model_path) if model_path else None
        self._q8_resident = int(q8_resident)
        self._idle_evict_s = float(idle_evict_s)

        self._lib: ctypes.CDLL | None = None
        self._lock = threading.Lock()
        if not tokenizer_dir and self._model_path:
            _cand_tok_dir = os.path.dirname(os.path.abspath(self._model_path))
            if os.path.isfile(os.path.join(_cand_tok_dir, "tokenizer.json")):
                tokenizer_dir = _cand_tok_dir
        self._tokenizer = WhisperTokenizer(tokenizer_dir)

        self._ready = False
        self._n_mels = WHISPER_N_MELS
        self._d_model = 1280
        self._n_enc_layers = 32
        self._n_dec_layers = 4
        self._n_head = 20
        self._n_vocab = 51866
        self._n_audio_ctx = 1500
        self._n_text_ctx = 448
        self._vram_bytes = 0
        self._load_ms = 0.0
        self._last_used_mono = 0.0
        self._evict_count = 0

        self._stop_evt = threading.Event()
        self._evict_thread: threading.Thread | None = None
        if self._idle_evict_s > 0:
            self._start_eviction_timer()

    def _start_eviction_timer(self) -> None:
        interval = max(0.05, min(5.0, self._idle_evict_s / 4.0))

        def _loop() -> None:
            while not self._stop_evt.wait(interval):
                try:
                    self.evict_if_idle()
                except Exception:
                    pass

        t = threading.Thread(target=_loop, name="awzeal-whisper-evict", daemon=True)
        t.start()
        self._evict_thread = t

    def close(self) -> None:
        self._stop_evt.set()
        self.unload()

    def _ensure_lib(self) -> ctypes.CDLL:
        if self._lib is not None:
            return self._lib
        if not os.path.exists(self.lib_path):
            raise RuntimeError(f"libawzeal_whisper.so not found at {self.lib_path}")
        lib = ctypes.CDLL(self.lib_path)
        lib.awzeal_whisper_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.awzeal_whisper_load.restype = ctypes.c_int
        lib.awzeal_whisper_unload.argtypes = []
        lib.awzeal_whisper_unload.restype = None
        lib.awzeal_whisper_is_ready.argtypes = []
        lib.awzeal_whisper_is_ready.restype = ctypes.c_int
        lib.awzeal_whisper_vram_bytes.argtypes = []
        lib.awzeal_whisper_vram_bytes.restype = ctypes.c_size_t
        lib.awzeal_whisper_dims.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.awzeal_whisper_dims.restype = ctypes.c_int
        lib.awzeal_whisper_encode.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.awzeal_whisper_encode.restype = ctypes.c_int
        lib.awzeal_whisper_decode_step.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.awzeal_whisper_decode_step.restype = ctypes.c_int
        self._lib = lib
        return lib

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def configured(self) -> bool:
        return bool(self._model_path and os.path.isfile(self._model_path))

    def load_model(self, model_path: str | None = None, q8_resident: int | None = None) -> dict[str, Any]:
        path = str(model_path or self._model_path or "")
        if not path:
            raise ValueError("Whisper model_path is required")
        q8 = self._q8_resident if q8_resident is None else int(q8_resident)
        lib = self._ensure_lib()
        t0 = time.monotonic()
        with self._lock:
            rc = lib.awzeal_whisper_load(path.encode("utf-8"), q8)
            if rc != 0:
                raise RuntimeError(f"awzeal_whisper_load failed rc={rc} path={path}")
            nm, dm, el, dl, nh, nv, ac, tc = (ctypes.c_int() for _ in range(8))
            lib.awzeal_whisper_dims(
                ctypes.byref(nm), ctypes.byref(dm), ctypes.byref(el), ctypes.byref(dl),
                ctypes.byref(nh), ctypes.byref(nv), ctypes.byref(ac), ctypes.byref(tc),
            )
            self._n_mels = int(nm.value)
            self._d_model = int(dm.value)
            self._n_enc_layers = int(el.value)
            self._n_dec_layers = int(dl.value)
            self._n_head = int(nh.value)
            self._n_vocab = int(nv.value)
            self._n_audio_ctx = int(ac.value)
            self._n_text_ctx = int(tc.value)
            self._vram_bytes = int(lib.awzeal_whisper_vram_bytes())
            self._model_path = path
            self._q8_resident = q8
            self._load_ms = round((time.monotonic() - t0) * 1000.0, 2)
            self._last_used_mono = time.monotonic()
            self._ready = True
        return self.status()

    def unload(self) -> dict[str, Any]:
        with self._lock:
            if self._lib is not None:
                self._lib.awzeal_whisper_unload()
            self._ready = False
            self._vram_bytes = 0
        return self.status()

    def evict_if_idle(self) -> bool:
        if self._idle_evict_s <= 0 or not self._ready:
            return False
        now = time.monotonic()
        with self._lock:
            if not self._ready:
                return False
            if (now - self._last_used_mono) >= self._idle_evict_s:
                if self._lib is not None:
                    self._lib.awzeal_whisper_unload()
                self._ready = False
                self._vram_bytes = 0
                self._evict_count += 1
                return True
        return False

    def ensure_loaded(self) -> None:
        if self._ready:
            return
        if not self._model_path:
            raise RuntimeError("Whisper STT model not configured (start awzeal with --whisper-model)")
        self.load_model(self._model_path, self._q8_resident)

    def status(self) -> dict[str, Any]:
        return {
            "ready": self._ready,
            "configured": self.configured,
            "model": WHISPER_PRIMARY_MODEL,
            "aliases": list(WHISPER_COMPAT_ALIASES),
            "weights": Path(self._model_path).name if self._model_path else None,
            "n_mels": self._n_mels,
            "d_model": self._d_model,
            "enc_layers": self._n_enc_layers,
            "dec_layers": self._n_dec_layers,
            "n_head": self._n_head,
            "n_vocab": self._n_vocab,
            "n_audio_ctx": self._n_audio_ctx,
            "n_text_ctx": self._n_text_ctx,
            "vram_mb": round(self._vram_bytes / (1024 * 1024), 2),
            "load_ms": self._load_ms,
            "idle_evict_s": self._idle_evict_s,
            "evict_count": self._evict_count,
        }

    def encode_mel(self, mel_f32: np.ndarray, *, return_hidden: bool = False) -> np.ndarray | None:
        self.ensure_loaded()
        lib = self._ensure_lib()
        mel = np.ascontiguousarray(mel_f32, dtype=np.float32)
        if mel.ndim != 2 or mel.shape[0] != self._n_mels:
            raise ValueError(f"Expected mel shape ({self._n_mels}, T), got {mel.shape}")
        n_frames = int(mel.shape[1])
        t_enc = min(self._n_audio_ctx, (n_frames + 1) // 2)
        out_arr = np.empty((t_enc, self._d_model), dtype=np.float32) if return_hidden else None
        out_ptr = out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if out_arr is not None else None
        with self._lock:
            rc = lib.awzeal_whisper_encode(
                mel.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self._n_mels,
                n_frames,
                out_ptr,
            )
            self._last_used_mono = time.monotonic()
        if rc != 0:
            raise RuntimeError(f"awzeal_whisper_encode failed rc={rc}")
        return out_arr

    def decode_step(self, token_id: int, pos: int) -> np.ndarray:
        self.ensure_loaded()
        lib = self._ensure_lib()
        logits = np.empty(self._n_vocab, dtype=np.float32)
        with self._lock:
            rc = lib.awzeal_whisper_decode_step(
                ctypes.c_int32(int(token_id)),
                ctypes.c_int32(int(pos)),
                logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            self._last_used_mono = time.monotonic()
        if rc != 0:
            raise RuntimeError(f"awzeal_whisper_decode_step failed rc={rc}")
        return logits

    def transcribe(
        self,
        audio_bytes: bytes,
        *,
        language: str = "en",
        task: str = "transcribe",
        max_tokens: int = 224,
        model: str = WHISPER_PRIMARY_MODEL,
        scheduler: Any = None,
        lane: int = 0,
    ) -> dict[str, Any]:
        t_total = time.monotonic()
        samples, duration_s = load_wav_pcm16k(audio_bytes)

        self.ensure_loaded()
        t_mel0 = time.monotonic()
        nb_frames = self._n_audio_ctx * 2
        mel = compute_whisper_mel(samples, n_mels=self._n_mels, nb_max_frames=nb_frames)
        mel_ms = (time.monotonic() - t_mel0) * 1000.0

        if scheduler is not None:
            ok, _ = scheduler.acquire(lane)
            if not ok:
                raise TimeoutError("audio microscheduler queue timeout")
        try:
            t_enc0 = time.monotonic()
            self.encode_mel(mel, return_hidden=False)
            encode_ms = (time.monotonic() - t_enc0) * 1000.0

            t_dec0 = time.monotonic()
            tok = self._tokenizer
            # Build Whisper initial prompt tokens (clipped cleanly for small synthetic vocabs)
            if self._n_vocab > WHISPER_NO_TIMESTAMPS_ID:
                task_id = tok.translate_id if task == "translate" else tok.transcribe_id
                prompt_ids = [
                    tok.sot_id,
                    tok.language_token_id(language),
                    task_id,
                    tok.no_timestamps_id,
                ]
                eot_id = tok.eot_id
                suppress = [i for i in tok.suppress_ids if i < self._n_vocab]
                suppress_begin = [i for i in tok.suppress_ids_begin if i < self._n_vocab]
            else:
                # Synthetic small-vocab smoke test mode
                prompt_ids = [1]
                eot_id = 0
                suppress = []
                suppress_begin = []

            pos = 0
            logits = np.zeros(self._n_vocab, dtype=np.float32)
            for pid in prompt_ids:
                if pos >= self._n_text_ctx:
                    break
                logits = self.decode_step(pid, pos)
                pos += 1

            generated: list[int] = []
            max_gen = min(int(max_tokens), max(0, self._n_text_ctx - pos))
            for step in range(max_gen):
                if suppress:
                    logits[suppress] = -1e9
                if step == 0 and suppress_begin:
                    logits[suppress_begin] = -1e9
                next_id = int(np.argmax(logits))
                if next_id == eot_id:
                    break
                generated.append(next_id)
                if pos >= self._n_text_ctx:
                    break
                logits = self.decode_step(next_id, pos)
                pos += 1
            decode_ms = (time.monotonic() - t_dec0) * 1000.0
        finally:
            if scheduler is not None:
                scheduler.release()

        text = self._tokenizer.decode(generated, skip_special_tokens=True).strip()
        total_ms = (time.monotonic() - t_total) * 1000.0
        return {
            "text": text,
            "language": language,
            "duration": round(duration_s, 3),
            "model": model,
            "tokens": generated,
            "timings": {
                "mel_ms": round(mel_ms, 2),
                "encode_ms": round(encode_ms, 2),
                "decode_ms": round(decode_ms, 2),
                "total_ms": round(total_ms, 2),
                "vram_mb": round(self._vram_bytes / (1024 * 1024), 2),
            },
        }


# ---------------------------------------------------------------------------
# 5. Pure-Stdlib Multipart Parser & /v1/audio/transcriptions Handler Helper
# ---------------------------------------------------------------------------

def parse_multipart_form_data(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, bytes]]:
    """Parse HTTP multipart/form-data without deprecated stdlib `cgi`."""
    m = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type or "", re.IGNORECASE)
    if not m:
        raise ValueError("Missing multipart/form-data boundary")
    boundary = (m.group(1) or m.group(2)).encode("latin-1")
    delim = b"--" + boundary
    fields: dict[str, str] = {}
    files: dict[str, bytes] = {}

    for part in body.split(delim)[1:]:
        if part.startswith(b"--"):
            break
        if part.startswith(b"\r\n"):
            part = part[2:]
        if part.endswith(b"\r\n"):
            part = part[:-2]
        sep = part.find(b"\r\n\r\n")
        if sep < 0:
            continue
        hdr_raw = part[:sep].decode("latin-1", errors="replace")
        payload = part[sep + 4 :]
        nm = re.search(r'name="([^"]+)"', hdr_raw)
        if not nm:
            continue
        name = nm.group(1)
        if 'filename="' in hdr_raw:
            files[name] = payload
        else:
            fields[name] = payload.decode("utf-8", errors="replace").strip()
    return fields, files


def handle_transcriptions_request(
    audio_engine: AwzealAudioEngine | None,
    content_type: str,
    raw_body: bytes,
    *,
    scheduler: Any = None,
    lane: int = 0,
) -> tuple[int, str, bytes]:
    """OpenAI-compatible `/v1/audio/transcriptions` handler helper for `awzeal_serve.py`."""
    if audio_engine is None or (not audio_engine.ready and not audio_engine.configured):
        err = {"error": {"message": "whisper STT not configured (start awzeal with --whisper-model)", "type": "service_unavailable"}}
        return 503, "application/json", json.dumps(err).encode("utf-8")

    try:
        if "multipart/form-data" in (content_type or "").lower():
            fields, files = parse_multipart_form_data(content_type, raw_body)
            audio_bytes = files.get("file") or next(iter(files.values()), b"")
        else:
            fields = {}
            audio_bytes = raw_body

        if not audio_bytes:
            err = {"error": {"message": "Missing audio file payload", "type": "invalid_request_error"}}
            return 400, "application/json", json.dumps(err).encode("utf-8")

        req_model = fields.get("model") or WHISPER_PRIMARY_MODEL
        if req_model not in WHISPER_COMPAT_ALIASES:
            err = {
                "error": {
                    "message": f"Unsupported audio model {req_model!r}; expected {list(WHISPER_COMPAT_ALIASES)}",
                    "type": "invalid_request_error",
                }
            }
            return 400, "application/json", json.dumps(err).encode("utf-8")

        language = fields.get("language") or "en"
        resp_fmt = (fields.get("response_format") or "json").lower()
        max_tokens = int(fields.get("max_tokens") or 224)

        out = audio_engine.transcribe(
            audio_bytes,
            language=language,
            max_tokens=max_tokens,
            model=req_model,
            scheduler=scheduler,
            lane=lane,
        )
        if resp_fmt == "text":
            return 200, "text/plain; charset=utf-8", (out["text"] + "\n").encode("utf-8")
        if resp_fmt == "verbose_json":
            payload = {
                "task": "transcribe",
                "language": out["language"],
                "duration": out["duration"],
                "text": out["text"],
                "model": out["model"],
                "timings": out["timings"],
            }
            return 200, "application/json", json.dumps(payload).encode("utf-8")
        return 200, "application/json", json.dumps({"text": out["text"]}).encode("utf-8")
    except TimeoutError as exc:
        err = {"error": {"message": str(exc), "type": "server_overloaded"}}
        return 503, "application/json", json.dumps(err).encode("utf-8")
    except ValueError as exc:
        err = {"error": {"message": str(exc), "type": "invalid_request_error"}}
        return 400, "application/json", json.dumps(err).encode("utf-8")
    except Exception as exc:
        err = {"error": {"message": str(exc), "type": "server_error"}}
        return 500, "application/json", json.dumps(err).encode("utf-8")
