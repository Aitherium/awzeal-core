#!/usr/bin/env python3
"""awzeal_chatterbox_engine — Plane 1 Native CUDA/TensorRT Chatterbox-Turbo Engine
(`ResembleAI/chatterbox-turbo`, all 12 pre-computed agent voices).

Wraps:
  - `/opt/awzeal/out-bonsai/libawzeal_chatterbox_t3.so` (Native CUDA Q8_0 GPT-2 Medium T3)
  - `/opt/awzeal/out-bonsai/libawzeal_chatterbox_s3gen.so` (TensorRT 10.13 FP16 S3Gen MeanFlow + HiFT-GAN + CUDA SineGen/ISTFT/24k->16k)

Features:
  - Pure-Python GPT-2 Byte-BPE tokenizer (`vocab.json` + `merges.txt` + `added_tokens.json`)
    with zero HuggingFace `transformers` and zero PyTorch at runtime.
  - Pre-computed `.npz` voice embeddings (eliminating `torch.load` and voice-cloner startup).
  - ZERO-COPY GPU-to-GPU Ear QA reroll loop:
      T3(seed) -> awzeal_s3gen_infer_dev -> d_pcm_16k -> PhonemeEngine.infer_ids_dev
      -> if FAIL, bump seed / repair text and reroll entirely in VRAM!
  - On-demand GPU load + idle VRAM eviction (`resident=False`) -> 0 MiB when idle.

Strict 3-Plane TCB boundary:
  - Plane 1 ONLY (CUDA + cuBLAS + TensorRT + POSIX mmap; zero DB/secrets/ops code).
"""
from __future__ import annotations

import collections
import ctypes
import io
import json
import math
import os
import re
import secrets
import threading
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_T3_LIB = "/opt/awzeal/out-bonsai/libawzeal_chatterbox_t3.so"
DEFAULT_S3GEN_LIB = "/opt/awzeal/out-bonsai/libawzeal_chatterbox_s3gen.so"
DEFAULT_T3_MODEL = "/srv/aither-models/chatterbox-turbo/t3-turbo-q8_0.gguf"
DEFAULT_S3GEN_PLAN = "/srv/aither-models/chatterbox-turbo/s3gen-meanflow-sm120.plan"
DEFAULT_VOICES_DIR = "/srv/aither-models/chatterbox-turbo/voices"
DEFAULT_TOKENIZER_DIR = "/srv/aither-models/chatterbox-turbo/tokenizer"

CHATTERBOX_SR = 24000
S3GEN_SIL = 4299
S3_SPEECH_VOCAB_VALID = 6561
DEFAULT_CHATTERBOX_MIN_FREE_VRAM_MB = float(
    os.environ.get("AWZEAL_CHATTERBOX_MIN_FREE_VRAM_MB", "2500.0")
)


class ChatterboxInsufficientVRAMError(RuntimeError):
    """Raised when free GPU VRAM is below the safety floor to lazy-load Chatterbox."""


# Audio duration sanity bounds (aligned with awzeal_phoneme_engine.py / the reference ear_qa module)
_MIN_DURATION_S = 0.10
_MIN_SEC_PER_CHAR = 0.015
_MAX_SEC_PER_CHAR = 0.40
_MAX_BASE_OVERHEAD_S = 2.5
_MAX_MIN_DURATION_CAP_S = 4.5


# ---------------------------------------------------------------------------
# 1. Exact Punctuation Normalization & Pure-Python GPT-2 Byte-BPE Tokenizer
# ---------------------------------------------------------------------------

def punc_norm(text: str) -> str:
    """Exact match to `chatterbox.tts_turbo.punc_norm`."""
    if not text:
        return "You need to add some text for me to talk."
    if text[0].islower():
        text = text[0].upper() + text[1:]
    text = " ".join(text.split())
    for old_seq, new_char in (
        ("…", ", "),
        (":", ","),
        ("—", "-"),
        ("–", "-"),
        (" ,", ","),
        ("“", '"'),
        ("”", '"'),
        ("‘", "'"),
        ("’", "'"),
    ):
        text = text.replace(old_seq, new_char)
    text = text.rstrip(" ")
    if not text:
        return "You need to add some text for me to talk."
    if text[-1] not in {".", "!", "?", "-", ","}:
        text += "."
    return text


def _gpt2_bytes_to_unicode() -> dict[int, str]:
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
    return dict(zip(bs, (chr(c) for c in cs)))


# Stdlib equivalent of GPT-2's `r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"`
_GPT2_PAT = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+"
)


class GPT2ByteBPETokenizer:
    """Zero-dependency pure-Python GPT-2 Byte-BPE tokenizer with AddedTokens support."""

    def __init__(self, tokenizer_dir: str | Path) -> None:
        tdir = Path(tokenizer_dir)
        vocab_p = tdir / "vocab.json"
        merges_p = tdir / "merges.txt"
        added_p = tdir / "added_tokens.json"

        if not vocab_p.is_file() or not merges_p.is_file():
            raise FileNotFoundError(f"Tokenizer vocab.json/merges.txt missing in {tdir}")

        self.encoder: dict[str, int] = json.loads(vocab_p.read_text(encoding="utf-8"))
        self.added_tokens: dict[str, int] = {}
        if added_p.is_file():
            raw_added = json.loads(added_p.read_text(encoding="utf-8"))
            for tok_str, tok_id in raw_added.items():
                self.added_tokens[str(tok_str)] = int(tok_id)
                self.encoder[str(tok_str)] = int(tok_id)
        if "<|endoftext|>" in self.encoder:
            self.added_tokens["<|endoftext|>"] = int(self.encoder["<|endoftext|>"])

        merges_lines = merges_p.read_text(encoding="utf-8").splitlines()
        pairs: list[tuple[str, str]] = []
        for line in merges_lines:
            if not line or line.startswith("#version:"):
                continue
            parts = line.split()
            if len(parts) == 2:
                pairs.append((parts[0], parts[1]))
        self.bpe_ranks: dict[tuple[str, str], int] = {p: i for i, p in enumerate(pairs)}
        self.byte_encoder = _gpt2_bytes_to_unicode()
        self._cache: dict[str, tuple[str, ...]] = {}

        if self.added_tokens:
            ordered = sorted(self.added_tokens.keys(), key=len, reverse=True)
            self._added_re: re.Pattern[str] | None = re.compile(
                "(" + "|".join(re.escape(t) for t in ordered) + ")"
            )
        else:
            self._added_re = None

    def _bpe(self, token: str) -> tuple[str, ...]:
        cached = self._cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        if len(word) <= 1:
            self._cache[token] = word
            return word

        while True:
            best_pair: tuple[str, str] | None = None
            best_rank = 1 << 30
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self.bpe_ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: list[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break

        if len(self._cache) < 65536:
            self._cache[token] = word
        return word

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        segments = self._added_re.split(text) if self._added_re is not None else [text]
        for seg in segments:
            if not seg:
                continue
            added_id = self.added_tokens.get(seg)
            if added_id is not None:
                ids.append(added_id)
                continue
            for m in _GPT2_PAT.findall(seg):
                encoded_bytes = "".join(self.byte_encoder[b] for b in m.encode("utf-8"))
                for bpe_tok in self._bpe(encoded_bytes):
                    tid = self.encoder.get(bpe_tok)
                    if tid is not None:
                        ids.append(tid)
        return ids


# ---------------------------------------------------------------------------
# 2. Repair Text Builder & WAV Encoding Helpers
# ---------------------------------------------------------------------------

def _split_camel_compound(token: str) -> str:
    """Split CamelCase/acronym compounds for Ear QA attempt 3 repair (e.g. AitherOS -> Aither O S)."""
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", token)
    # Split trailing 2-3 letter uppercase acronym like OS -> O S
    parts = s.split()
    out: list[str] = []
    for p in parts:
        if len(p) in (2, 3) and p.isupper():
            out.append(" ".join(p))
        else:
            out.append(p)
    return " ".join(out)


def build_repair_text(text: str, verdict: dict[str, Any] | None) -> str:
    """Self-correction text rewrite for Ear QA reroll attempt 3+."""
    if not verdict:
        return text
    repaired = text
    for ft in verdict.get("failed_tokens") or []:
        tok = str(ft.get("token") or "").strip()
        if not tok or tok.startswith("__"):
            continue
        split_tok = _split_camel_compound(tok)
        if split_tok != tok:
            repaired = re.sub(rf"\b{re.escape(tok)}\b", split_tok, repaired)
        else:
            # Subtle phonetic pause around a mispronounced standalone word
            repaired = re.sub(rf"\b{re.escape(tok)}\b", f"{tok}", repaired)
    return repaired


def encode_wav_pcm16(pcm_f32: np.ndarray, sample_rate: int = CHATTERBOX_SR) -> bytes:
    """Encode float32 [-1, 1] mono PCM to standard 24 kHz PCM16 WAV bytes."""
    arr = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
    pcm16 = np.clip(np.rint(arr * 32767.0), -32768.0, 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _check_duration_sanity(duration_s: float, expected_text: str) -> tuple[bool, str | None]:
    if duration_s < _MIN_DURATION_S:
        return False, f"truncated_audio (duration={duration_s:.2f}s < {_MIN_DURATION_S:.2f}s)"
    clean_chars = len(re.sub(r"\s+", " ", (expected_text or "").strip()))
    if clean_chars > 0:
        min_dur = max(_MIN_DURATION_S, clean_chars * _MIN_SEC_PER_CHAR)
        max_dur = max(_MAX_MIN_DURATION_CAP_S, clean_chars * _MAX_SEC_PER_CHAR + _MAX_BASE_OVERHEAD_S)
        if duration_s < min_dur:
            return False, f"truncated_audio (duration={duration_s:.2f}s < min={min_dur:.2f}s)"
        if duration_s > max_dur:
            return False, f"runaway_audio (duration={duration_s:.2f}s > max={max_dur:.2f}s)"
    return True, None


# ---------------------------------------------------------------------------
# 3. Plane 1 ChatterboxEngine
# ---------------------------------------------------------------------------

class ChatterboxEngine:
    """Plane 1 Native CUDA/TRT Chatterbox-Turbo Engine (`awzeal_chatterbox_cuda`)."""

    def __init__(
        self,
        t3_lib: str = DEFAULT_T3_LIB,
        s3gen_lib: str = DEFAULT_S3GEN_LIB,
        t3_model: str = DEFAULT_T3_MODEL,
        s3gen_plan: str = DEFAULT_S3GEN_PLAN,
        voices_dir: str = DEFAULT_VOICES_DIR,
        tokenizer_dir: str = DEFAULT_TOKENIZER_DIR,
        lexicon_path: str | None = None,
        idle_unload_s: float = 300.0,
        resident: bool = False,
        vram_free_mb_fn: Any = None,
        min_free_vram_mb: float | None = None,
    ) -> None:
        self.t3_lib_path = str(t3_lib)
        self.s3gen_lib_path = str(s3gen_lib)
        self.t3_model_path = str(t3_model)
        self.s3gen_plan_path = str(s3gen_plan)
        self.voices_dir = str(voices_dir)
        self.tokenizer_dir = str(tokenizer_dir)
        self.lexicon_path = str(lexicon_path) if lexicon_path else None
        self.idle_unload_s = max(0.0, float(idle_unload_s))
        self.resident = bool(resident)
        self._vram_free_mb_fn = vram_free_mb_fn
        self.min_free_vram_mb = (
            DEFAULT_CHATTERBOX_MIN_FREE_VRAM_MB
            if min_free_vram_mb is None
            else max(0.0, float(min_free_vram_mb))
        )

        self._lock = threading.Lock()
        self._closed = False

        self._t3_lib: ctypes.CDLL | None = None
        self._t3_ctx: ctypes.c_void_p | None = None
        self._s3gen_lib: ctypes.CDLL | None = None
        self._s3gen_ctx: ctypes.c_void_p | None = None

        self._tokenizer = GPT2ByteBPETokenizer(self.tokenizer_dir)
        self._voices: dict[str, dict[str, np.ndarray]] = {}
        self._voice_aliases: dict[str, str] = {}
        self._load_voices()

        self._synth_count: int = 0
        self._last_ms: float = 0.0
        self._latencies: collections.deque[float] = collections.deque(maxlen=128)
        self._last_used_mono: float = 0.0
        self._evict_count: int = 0

        self._stop_evt = threading.Event()
        self._evict_thread: threading.Thread | None = None

        # Open POSIX mmap handles eagerly (0 VRAM!) to validate model files immediately
        self._ensure_opened()
        if self.resident:
            self.load()
        elif self.idle_unload_s > 0.0:
            self._start_eviction_timer()

    def _load_voices(self) -> None:
        vdir = Path(self.voices_dir)
        if not vdir.is_dir():
            raise FileNotFoundError(f"Chatterbox voices_dir not found: {vdir}")

        manifest: dict[str, dict[str, Any]] = {}
        mp = vdir / "manifest.json"
        if mp.is_file():
            manifest = json.loads(mp.read_text(encoding="utf-8"))

        file_to_meta: dict[str, dict[str, Any]] = {}
        for safe_key, meta in manifest.items():
            fname = str(meta.get("file") or f"{safe_key}.npz")
            file_to_meta[fname] = {**meta, "safe_key": safe_key}

        for npz_path in sorted(vdir.glob("*.npz")):
            meta = file_to_meta.get(npz_path.name, {})
            canonical = str(meta.get("name") or npz_path.stem).strip()
            with np.load(npz_path) as z:
                entry = {
                    "t3_speaker_emb": np.ascontiguousarray(z["t3_speaker_emb"].reshape(-1), dtype=np.float32),
                    "t3_cond_tokens": np.ascontiguousarray(z["t3_cond_prompt_speech_tokens"].reshape(-1), dtype=np.int32),
                    "gen_prompt_token": np.ascontiguousarray(z["gen_prompt_token"].reshape(-1), dtype=np.int32),
                    "gen_prompt_feat": np.ascontiguousarray(
                        z["gen_prompt_feat"].reshape(-1, 80), dtype=np.float32
                    ),
                    "gen_embedding": np.ascontiguousarray(z["gen_embedding"].reshape(-1), dtype=np.float32),
                }
            self._voices[canonical] = entry
            for alias in (
                canonical,
                canonical.lower(),
                npz_path.stem,
                npz_path.stem.lower(),
                f"chatterbox:{canonical}",
                f"chatterbox:{canonical.lower()}",
                str(meta.get("voice_id") or "").strip(),
                str(meta.get("voice_id") or "").strip().lower(),
            ):
                if alias:
                    self._voice_aliases[alias] = canonical

        if not self._voices:
            raise FileNotFoundError(f"No .npz voice embeddings found in {vdir}")

    def list_voices(self) -> list[str]:
        return sorted(self._voices.keys())

    def _resolve_voice(self, voice: str | None) -> tuple[str, dict[str, np.ndarray]]:
        raw = (voice or "aither").strip()
        if raw.lower().startswith("chatterbox:"):
            raw = raw.split(":", 1)[1].strip()
        canonical = self._voice_aliases.get(raw) or self._voice_aliases.get(raw.lower())
        if canonical and canonical in self._voices:
            return canonical, self._voices[canonical]
        raise KeyError(f"Unknown Chatterbox voice {voice!r}. Available: {self.list_voices()}")

    def _ensure_libs(self) -> tuple[ctypes.CDLL, ctypes.CDLL]:
        if self._t3_lib is None:
            if not os.path.exists(self.t3_lib_path):
                raise FileNotFoundError(f"libawzeal_chatterbox_t3.so not found at {self.t3_lib_path}")
            t3 = ctypes.CDLL(self.t3_lib_path)
            t3.awzeal_t3_open.argtypes = [ctypes.c_char_p]
            t3.awzeal_t3_open.restype = ctypes.c_void_p
            t3.awzeal_t3_load.argtypes = [ctypes.c_void_p]
            t3.awzeal_t3_load.restype = ctypes.c_int
            t3.awzeal_t3_unload.argtypes = [ctypes.c_void_p]
            t3.awzeal_t3_unload.restype = None
            t3.awzeal_t3_is_loaded.argtypes = [ctypes.c_void_p]
            t3.awzeal_t3_is_loaded.restype = ctypes.c_int
            t3.awzeal_t3_vram_bytes.argtypes = [ctypes.c_void_p]
            t3.awzeal_t3_vram_bytes.restype = ctypes.c_size_t
            t3.awzeal_t3_close.argtypes = [ctypes.c_void_p]
            t3.awzeal_t3_close.restype = None
            t3.awzeal_t3_prefill_logits.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
                ctypes.POINTER(ctypes.c_float),
            ]
            t3.awzeal_t3_prefill_logits.restype = ctypes.c_int
            t3.awzeal_t3_generate.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
                ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_float,
                ctypes.c_int, ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
            ]
            t3.awzeal_t3_generate.restype = ctypes.c_int
            self._t3_lib = t3

        if self._s3gen_lib is None:
            if not os.path.exists(self.s3gen_lib_path):
                raise FileNotFoundError(f"libawzeal_chatterbox_s3gen.so not found at {self.s3gen_lib_path}")
            s3 = ctypes.CDLL(self.s3gen_lib_path)
            s3.awzeal_s3gen_open.argtypes = [ctypes.c_char_p]
            s3.awzeal_s3gen_open.restype = ctypes.c_void_p
            s3.awzeal_s3gen_load.argtypes = [ctypes.c_void_p]
            s3.awzeal_s3gen_load.restype = ctypes.c_int
            s3.awzeal_s3gen_unload.argtypes = [ctypes.c_void_p]
            s3.awzeal_s3gen_unload.restype = None
            s3.awzeal_s3gen_is_loaded.argtypes = [ctypes.c_void_p]
            s3.awzeal_s3gen_is_loaded.restype = ctypes.c_int
            s3.awzeal_s3gen_vram_bytes.argtypes = [ctypes.c_void_p]
            s3.awzeal_s3gen_vram_bytes.restype = ctypes.c_size_t
            s3.awzeal_s3gen_close.argtypes = [ctypes.c_void_p]
            s3.awzeal_s3gen_close.restype = None
            s3.awzeal_s3gen_infer_dev.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
                ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                ctypes.POINTER(ctypes.c_float), ctypes.c_int,
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int),
            ]
            s3.awzeal_s3gen_infer_dev.restype = ctypes.c_int
            s3.awzeal_s3gen_copy_pcm24k.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float), ctypes.c_int,
            ]
            s3.awzeal_s3gen_copy_pcm24k.restype = ctypes.c_int
            self._s3gen_lib = s3

        return self._t3_lib, self._s3gen_lib

    def _ensure_opened(self) -> tuple[ctypes.c_void_p, ctypes.c_void_p]:
        if self._closed:
            raise RuntimeError("ChatterboxEngine is closed")
        t3_lib, s3_lib = self._ensure_libs()
        if self._t3_ctx is None:
            if not os.path.isfile(self.t3_model_path):
                raise FileNotFoundError(f"T3 GGUF model not found at {self.t3_model_path}")
            c = t3_lib.awzeal_t3_open(self.t3_model_path.encode("utf-8"))
            if not c:
                raise RuntimeError(f"awzeal_t3_open failed for {self.t3_model_path}")
            self._t3_ctx = ctypes.c_void_p(c)
        if self._s3gen_ctx is None:
            if not os.path.isfile(self.s3gen_plan_path):
                raise FileNotFoundError(f"S3Gen TRT plan not found at {self.s3gen_plan_path}")
            c = s3_lib.awzeal_s3gen_open(self.s3gen_plan_path.encode("utf-8"))
            if not c:
                raise RuntimeError(f"awzeal_s3gen_open failed for {self.s3gen_plan_path}")
            self._s3gen_ctx = ctypes.c_void_p(c)
        return self._t3_ctx, self._s3gen_ctx

    def _start_eviction_timer(self) -> None:
        interval = max(0.1, min(5.0, self.idle_unload_s / 4.0))

        def _loop() -> None:
            while not self._stop_evt.wait(interval):
                try:
                    self.evict_if_idle()
                except Exception:
                    pass

        t = threading.Thread(target=_loop, name="awzeal-chatterbox-evict", daemon=True)
        t.start()
        self._evict_thread = t

    @property
    def configured(self) -> bool:
        return bool(
            not self._closed
            and os.path.isfile(self.t3_model_path)
            and os.path.isfile(self.s3gen_plan_path)
            and os.path.exists(self.t3_lib_path)
            and os.path.exists(self.s3gen_lib_path)
            and self._voices
        )

    @property
    def ready(self) -> bool:
        return bool(not self._closed and self._t3_ctx is not None and self._s3gen_ctx is not None)

    @property
    def loaded(self) -> bool:
        if self._closed or self._t3_lib is None or self._s3gen_lib is None:
            return False
        if self._t3_ctx is None or self._s3gen_ctx is None:
            return False
        return bool(
            self._t3_lib.awzeal_t3_is_loaded(self._t3_ctx)
            and self._s3gen_lib.awzeal_s3gen_is_loaded(self._s3gen_ctx)
        )

    def _read_free_vram_mb(self) -> float | None:
        fn = self._vram_free_mb_fn
        if callable(fn):
            try:
                val = fn()
                if val is not None:
                    return float(val)
            except Exception:
                pass
        # Fallback direct ctypes NVML query if no cached reader was injected
        class _NVMLMem(ctypes.Structure):
            _fields_ = [
                ("total", ctypes.c_ulonglong),
                ("free", ctypes.c_ulonglong),
                ("used", ctypes.c_ulonglong),
            ]
        for cand in (
            "libnvidia-ml.so.1",
            "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
            "/usr/lib/wsl/lib/libnvidia-ml.so.1",
        ):
            try:
                lib = ctypes.CDLL(cand)
                lib.nvmlInit_v2.restype = ctypes.c_int
                if lib.nvmlInit_v2() != 0:
                    continue
                try:
                    lib.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
                    lib.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
                    lib.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NVMLMem)]
                    lib.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
                    h = ctypes.c_void_p()
                    if lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)) != 0:
                        continue
                    m = _NVMLMem()
                    if lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(m)) == 0:
                        return round(float(m.free) / (1024.0 * 1024.0), 1)
                finally:
                    if hasattr(lib, "nvmlShutdown"):
                        lib.nvmlShutdown()
            except Exception:
                continue
        return None

    def _ensure_loaded_locked(self) -> tuple[ctypes.CDLL, ctypes.c_void_p, ctypes.CDLL, ctypes.c_void_p]:
        t3_ctx, s3_ctx = self._ensure_opened()
        t3_lib, s3_lib = self._ensure_libs()
        need_t3 = not bool(t3_lib.awzeal_t3_is_loaded(t3_ctx))
        need_s3 = not bool(s3_lib.awzeal_s3gen_is_loaded(s3_ctx))
        if (need_t3 or need_s3) and self.min_free_vram_mb > 0.0:
            free_mb = self._read_free_vram_mb()
            if free_mb is not None and free_mb < self.min_free_vram_mb:
                raise ChatterboxInsufficientVRAMError(
                    f"Insufficient free VRAM to lazy-load Chatterbox: "
                    f"{free_mb:.1f} MB < {self.min_free_vram_mb:.1f} MB"
                )
        if need_t3:
            rc = t3_lib.awzeal_t3_load(t3_ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_t3_load failed rc={rc}")
        if need_s3:
            rc = s3_lib.awzeal_s3gen_load(s3_ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_s3gen_load failed rc={rc}")
        return t3_lib, t3_ctx, s3_lib, s3_ctx

    def load(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_loaded_locked()
            self._last_used_mono = time.monotonic()
        return self.status()

    def unload(self) -> dict[str, Any]:
        with self._lock:
            if self._t3_lib is not None and self._t3_ctx is not None:
                self._t3_lib.awzeal_t3_unload(self._t3_ctx)
            if self._s3gen_lib is not None and self._s3gen_ctx is not None:
                self._s3gen_lib.awzeal_s3gen_unload(self._s3gen_ctx)
        return self.status()

    def evict_if_idle(self) -> bool:
        if self.resident or self.idle_unload_s <= 0.0:
            return False
        now = time.monotonic()
        with self._lock:
            if self._closed or not self.loaded:
                return False
            if (now - self._last_used_mono) >= self.idle_unload_s:
                if self._t3_lib is not None and self._t3_ctx is not None:
                    self._t3_lib.awzeal_t3_unload(self._t3_ctx)
                if self._s3gen_lib is not None and self._s3gen_ctx is not None:
                    self._s3gen_lib.awzeal_s3gen_unload(self._s3gen_ctx)
                self._evict_count += 1
                return True
        return False

    def close(self) -> None:
        self._stop_evt.set()
        with self._lock:
            if self._t3_lib is not None and self._t3_ctx is not None:
                self._t3_lib.awzeal_t3_close(self._t3_ctx)
            if self._s3gen_lib is not None and self._s3gen_ctx is not None:
                self._s3gen_lib.awzeal_s3gen_close(self._s3gen_ctx)
            self._t3_ctx = None
            self._s3gen_ctx = None
            self._closed = True

    def _p50_ms(self) -> float:
        if not self._latencies:
            return 0.0
        vals = sorted(self._latencies)
        mid = len(vals) // 2
        if len(vals) % 2 == 1:
            return round(vals[mid], 2)
        return round(0.5 * (vals[mid - 1] + vals[mid]), 2)

    def status(self) -> dict[str, Any]:
        t3_loaded = bool(
            not self._closed
            and self._t3_lib is not None
            and self._t3_ctx is not None
            and self._t3_lib.awzeal_t3_is_loaded(self._t3_ctx)
        )
        s3_loaded = bool(
            not self._closed
            and self._s3gen_lib is not None
            and self._s3gen_ctx is not None
            and self._s3gen_lib.awzeal_s3gen_is_loaded(self._s3gen_ctx)
        )
        t3_vram = int(self._t3_lib.awzeal_t3_vram_bytes(self._t3_ctx)) if t3_loaded else 0
        s3_vram = int(self._s3gen_lib.awzeal_s3gen_vram_bytes(self._s3gen_ctx)) if s3_loaded else 0
        tot_vram = t3_vram + s3_vram
        return {
            "ready": self.ready,
            "configured": self.configured,
            "loaded": bool(t3_loaded and s3_loaded),
            "resident": self.resident,
            "backend": "awzeal_chatterbox_cuda",
            "t3_model": self.t3_model_path,
            "s3gen_plan": self.s3gen_plan_path,
            "voices_dir": self.voices_dir,
            "voices_count": len(self._voices),
            "vram_bytes": tot_vram,
            "vram_mb": round(tot_vram / (1024 * 1024), 2),
            "t3_vram_mb": round(t3_vram / (1024 * 1024), 2),
            "s3gen_vram_mb": round(s3_vram / (1024 * 1024), 2),
            "synth_count": self._synth_count,
            "last_ms": round(self._last_ms, 2),
            "p50_ms": self._p50_ms(),
            "idle_unload_s": self.idle_unload_s,
            "evict_count": self._evict_count,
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
        """Synthesize 24 kHz WAV via native CUDA T3 + TRT S3Gen, with optional
        ZERO-COPY GPU-to-GPU Ear QA reroll loop in VRAM."""
        t0 = time.perf_counter()
        canonical_voice, vdata = self._resolve_voice(voice)
        ear_mode = (ear_qa or "off").strip().lower()
        base_seed = int(seed) if seed is not None else secrets.randbits(63)
        if base_seed <= 0:
            base_seed = 42

        want_ear = phoneme_engine is not None and (
            ear_mode in ("gate_reroll", "async_audit") or return_phonemes
        )
        max_attempts = (1 + max(0, int(max_rerolls))) if (phoneme_engine is not None and ear_mode == "gate_reroll") else 1

        ctc_collapse_fn = None
        ctc_segments_fn = None
        if want_ear:
            from awzeal_phoneme_engine import ctc_collapse, ctc_segments, PHONEME_FRAME_S
            ctc_collapse_fn = ctc_collapse
            ctc_segments_fn = ctc_segments
            frame_s = PHONEME_FRAME_S
        else:
            frame_s = 0.02

        best_pcm_24k: np.ndarray | None = None
        best_verdict: dict[str, Any] | None = None
        best_phones: list[dict[str, Any]] | None = None
        best_seed = base_seed
        best_fail_count = 1 << 30
        cur_text = text

        with self._lock:
            t3_lib, t3_ctx, s3_lib, s3_ctx = self._ensure_loaded_locked()

            spkr = vdata["t3_speaker_emb"]
            cond = vdata["t3_cond_tokens"]
            ptok = vdata["gen_prompt_token"]
            pfeat = vdata["gen_prompt_feat"]
            emb = vdata["gen_embedding"]
            out_tok_buf = np.empty(1000, dtype=np.int32)

            for attempt in range(1, max_attempts + 1):
                cur_seed = (base_seed + (attempt - 1) * 1009) & 0x7FFFFFFFFFFFFFFF
                if cur_seed == 0:
                    cur_seed = 42

                norm_text = punc_norm(cur_text)
                text_ids = self._tokenizer.encode(norm_text)
                if not text_ids:
                    text_ids = self._tokenizer.encode("Hello.")
                text_arr = np.ascontiguousarray(text_ids, dtype=np.int32)

                # Step 1: Native CUDA T3 Turbo autoregressive speech token generation
                n_gen = t3_lib.awzeal_t3_generate(
                    t3_ctx,
                    spkr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    int(spkr.shape[0]),
                    cond.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    int(cond.shape[0]),
                    text_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    int(text_arr.shape[0]),
                    float(temperature),
                    int(top_k),
                    float(top_p),
                    float(repetition_penalty),
                    700,
                    ctypes.c_uint64(cur_seed),
                    out_tok_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    1000,
                )
                if n_gen < 0:
                    raise RuntimeError(f"awzeal_t3_generate failed rc={n_gen}")

                raw_toks = out_tok_buf[:n_gen]
                valid_toks = raw_toks[(raw_toks >= 0) & (raw_toks < S3_SPEECH_VOCAB_VALID)]
                if valid_toks.size == 0:
                    valid_toks = np.array([S3GEN_SIL], dtype=np.int32)
                # TRT s3gen-meanflow profile 0 accepts speech_tokens length in [4, 500].
                # Clamp valid tokens to <= 497 before appending 3 S3GEN_SIL so long T3 runs never trigger TRT rc=-10!
                if valid_toks.size > 497:
                    valid_toks = valid_toks[:497]
                # Append 3 S3GEN_SIL tokens matching tts_turbo.py line 286-287
                speech_toks = np.ascontiguousarray(
                    np.concatenate([valid_toks, np.array([S3GEN_SIL, S3GEN_SIL, S3GEN_SIL], dtype=np.int32)]),
                    dtype=np.int32,
                )

                # Step 2: Plane 1 TRT S3Gen MeanFlow + HiFT-GAN + CUDA 24k->16k IN VRAM
                d_pcm_24k = ctypes.c_void_p(0)
                n_24k = ctypes.c_int(0)
                d_pcm_16k = ctypes.c_void_p(0)
                n_16k = ctypes.c_int(0)
                rc = s3_lib.awzeal_s3gen_infer_dev(
                    s3_ctx,
                    speech_toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    int(speech_toks.shape[0]),
                    ptok.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    int(ptok.shape[0]),
                    pfeat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    int(pfeat.shape[0]),
                    emb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    int(emb.shape[0]),
                    ctypes.c_uint64(cur_seed),
                    ctypes.byref(d_pcm_24k),
                    ctypes.byref(n_24k),
                    ctypes.byref(d_pcm_16k),
                    ctypes.byref(n_16k),
                )
                if rc != 0:
                    raise RuntimeError(f"awzeal_s3gen_infer_dev failed rc={rc}")

                dur_s = float(n_24k.value) / float(CHATTERBOX_SR)
                attempt_verdict: dict[str, Any] | None = None
                attempt_phones: list[dict[str, Any]] | None = None
                passed = True
                fail_count = 0

                # Step 3: Optional ZERO-COPY GPU-to-GPU Ear QA directly on d_pcm_16k in VRAM!
                if want_ear:
                    t_ear = time.perf_counter()
                    failed_tokens: list[dict[str, Any]] = []
                    warnings: list[str] = []
                    dur_ok, dur_err = _check_duration_sanity(dur_s, text)
                    if not dur_ok and dur_err:
                        failed_tokens.append({"token": "__audio__", "kind": "audio", "reason": dur_err})
                        warnings.append(dur_err)

                    ids = phoneme_engine.infer_ids_dev(int(d_pcm_16k.value), int(n_16k.value))
                    inv_vocab = phoneme_engine._inv_vocab
                    heard_phones = ctc_collapse_fn(ids, inv_vocab)
                    if return_phonemes:
                        attempt_phones = ctc_segments_fn(ids, inv_vocab, frame_s=frame_s, offset=0.0)
                    failed_tokens.extend(phoneme_engine.judge_heard_phones(heard_phones, text))

                    passed = len(failed_tokens) == 0
                    fail_count = len(failed_tokens)
                    ear_ms = (time.perf_counter() - t_ear) * 1000.0
                    attempt_verdict = {
                        "passed": passed,
                        "measured": True,
                        "mode": ear_mode if ear_mode != "off" else "phonemes_only",
                        "attempts": attempt,
                        "latency_ms": round(ear_ms, 2),
                        "failed_tokens": failed_tokens,
                        "heard_phones": heard_phones,
                        "heard_text": "",
                        "digit_mismatches": [],
                        "warnings": warnings,
                        "repair_hint": (
                            ""
                            if passed
                            else "; ".join(f"{ft.get('token')}: {ft.get('reason')}" for ft in failed_tokens)
                        ),
                        "backend": "awzeal_cuda_zerocopy",
                    }

                # Copy PCM24k D2H ONLY when this take passes OR improves upon best failed take
                should_copy = (best_pcm_24k is None) or passed or (fail_count < best_fail_count)
                if should_copy:
                    pcm_host = np.empty(int(n_24k.value), dtype=np.float32)
                    copied = s3_lib.awzeal_s3gen_copy_pcm24k(
                        s3_ctx,
                        pcm_host.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        int(n_24k.value),
                    )
                    if copied < 0:
                        raise RuntimeError(f"awzeal_s3gen_copy_pcm24k failed rc={copied}")
                    best_pcm_24k = pcm_host[:copied]
                    best_verdict = attempt_verdict
                    best_phones = attempt_phones
                    best_seed = cur_seed
                    best_fail_count = fail_count

                if passed or attempt >= max_attempts:
                    break

                # Prepare attempt 3+ text repair (attempt 2 is a clean seed reroll first)
                if attempt >= 2 and attempt_verdict is not None:
                    cur_text = build_repair_text(text, attempt_verdict)

        if best_pcm_24k is None:
            raise RuntimeError("Chatterbox synthesis produced no audio")
        wav_bytes = encode_wav_pcm16(best_pcm_24k, CHATTERBOX_SR)
        duration_s = float(best_pcm_24k.shape[0]) / float(CHATTERBOX_SR)
        total_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._last_used_mono = time.monotonic()
            self._synth_count += 1
            self._last_ms = total_ms
            self._latencies.append(total_ms)

        return {
            "ok": True,
            "audio_bytes": wav_bytes,
            "sample_rate": CHATTERBOX_SR,
            "duration_s": round(duration_s, 3),
            "voice": canonical_voice,
            "backend": "awzeal_chatterbox_cuda",
            "latency_ms": round(total_ms, 2),
            "seed": int(best_seed),
            "ear_verdict": best_verdict if ear_mode != "off" else None,
            "phones": best_phones if return_phonemes else None,
        }
