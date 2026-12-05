#!/usr/bin/env python3
"""awzeal_acestep_engine — Plane 1 Native CUDA + TensorRT 10.13 ACE-Step-1.5 Music Engine.

Wraps `/opt/awzeal/out-bonsai/libawzeal_acestep.so` (single mmap'd `"AWAC"` v1 `.plan`
bundle: optional `text_enc` + optional `lm_5hz` + 8-step turbo Rectified-Flow `dit_step`
+ AutoencoderOobleck 48 kHz stereo `vae_dec` + pure C RIFF/WAVE encoder + baked 8 KB
audio-code constrained-decoding bitmask).

Features:
  - Zero PyTorch, zero soundfile, zero diffusers at inference time.
  - `MUSIC_LANE_P2` priority lane with atomic P0 preemption flag (`preempt()`)
    checked between every DiT step so interactive voice/LLM never stalls.
  - `on_demand=True` instant VRAM release (`unload()` -> 0 MiB VRAM when idle).
  - `AWLR` v1 LoRA hot-refitting via TensorRT 10.13 `IRefitter` with bit-exact `clear_lora()`.
"""
from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import os
import re
import secrets
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_ACESTEP_LIB = "/opt/awzeal/out-bonsai/libawzeal_acestep.so"
DEFAULT_ACESTEP_PLAN = "/opt/awzeal/out-bonsai/acestep-v15-turbo-sm120.plan"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"
DEFAULT_ACESTEP_LORA_DIR = "/var/lib/awzeal/music-loras"
DEFAULT_QWEN3_TOKENIZER_JSON = "/var/cache/acestep/ACE-Step-1.5/checkpoints/Qwen3-Embedding-0.6B/tokenizer.json"

AWAC_MAGIC = 0x43415741  # "AWAC" little-endian
AWAC_VERSION = 1
AWAC_HEADER_SIZE = 128
AWAC_HEADER_FMT = "<IIQQQQQQQQIIIIIIIIII16s"

AWLR_MAGIC = 0x524C5741  # "AWLR" little-endian
AWLR_VERSION = 1
AWLR_HEADER_SIZE = 64
AWLR_HEADER_FMT = "<IIIIfI32s8s"

MUSIC_LANE_P2 = 2
AWZEAL_ACESTEP_ERR_PREEMPTED = -100


class AceStepPreemptedError(RuntimeError):
    """Raised when P0 interactive voice/LLM preempts an in-flight P2 music generation."""


class AwzealAceStepLoraRegistry:
    """Scans `AWZEAL_ACESTEP_LORA_DIR` (default `/var/lib/awzeal/music-loras`) for `*.awlora`."""

    def __init__(self, lora_dir: str | Path | None = None) -> None:
        self.lora_dir = (
            Path(lora_dir)
            if lora_dir is not None
            else Path(os.environ.get("AWZEAL_ACESTEP_LORA_DIR", DEFAULT_ACESTEP_LORA_DIR))
        )

    @staticmethod
    def parse_header(path: Path) -> dict[str, Any]:
        raw = path.read_bytes()[:AWLR_HEADER_SIZE]
        if len(raw) < AWLR_HEADER_SIZE:
            raise ValueError(f"AWLR file too short: {path}")
        magic, version, num_entries, default_rank, default_alpha, flags, name_b, _ = struct.unpack(
            AWLR_HEADER_FMT, raw
        )
        if magic != AWLR_MAGIC or version != AWLR_VERSION:
            raise ValueError(f"Invalid AWLR header in {path}")
        name = name_b.split(b"\x00", 1)[0].decode("utf-8", errors="replace") or path.stem
        return {
            "id": path.stem,
            "name": name,
            "path": str(path),
            "num_entries": int(num_entries),
            "default_rank": int(default_rank),
            "default_alpha": float(default_alpha),
            "flags": int(flags),
            "size_bytes": path.stat().st_size,
        }

    def list_loras(self) -> list[dict[str, Any]]:
        if not self.lora_dir.is_dir():
            return []
        items: list[dict[str, Any]] = []
        for p in sorted(self.lora_dir.glob("*.awlora")):
            if not p.is_file():
                continue
            try:
                items.append(self.parse_header(p))
            except Exception:
                continue
        return items

    def resolve(self, lora: str | Path) -> tuple[str, Path]:
        raw = str(lora).strip()
        if not raw:
            raise ValueError("Empty LoRA name")
        direct = Path(raw)
        if direct.is_file():
            return direct.stem, direct.resolve()
        for cand in (self.lora_dir / raw, self.lora_dir / f"{raw}.awlora"):
            if cand.is_file():
                return cand.stem, cand.resolve()
        low = raw.lower()
        for item in self.list_loras():
            if item["id"].lower() == low or item["name"].lower() == low:
                return item["id"], Path(item["path"]).resolve()
        raise FileNotFoundError(f"Music LoRA '{raw}' not found in {self.lora_dir}")


def _preload_trt_libs() -> None:
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    lib_p = trt_dir / "libnvinfer.so.10"
    if lib_p.is_file():
        try:
            ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _bind_acestep_lib(lib_path: str | Path) -> ctypes.CDLL:
    _preload_trt_libs()
    lib = ctypes.CDLL(str(lib_path))

    lib.awzeal_acestep_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_acestep_load.restype = ctypes.c_void_p

    lib.awzeal_acestep_reload.argtypes = [ctypes.c_void_p]
    lib.awzeal_acestep_reload.restype = ctypes.c_int

    lib.awzeal_acestep_unload.argtypes = [ctypes.c_void_p]
    lib.awzeal_acestep_unload.restype = None

    lib.awzeal_acestep_close.argtypes = [ctypes.c_void_p]
    lib.awzeal_acestep_close.restype = None

    lib.awzeal_acestep_is_loaded.argtypes = [ctypes.c_void_p]
    lib.awzeal_acestep_is_loaded.restype = ctypes.c_int

    lib.awzeal_acestep_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.awzeal_acestep_vram_bytes.restype = ctypes.c_size_t

    lib.awzeal_acestep_get_dims.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.awzeal_acestep_get_dims.restype = ctypes.c_int

    lib.awzeal_acestep_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.awzeal_acestep_generate.restype = ctypes.c_int

    lib.awzeal_acestep_generate_tokens.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.awzeal_acestep_generate_tokens.restype = ctypes.c_int

    if hasattr(lib, "awzeal_acestep_lm_step_logits"):
        lib.awzeal_acestep_lm_step_logits.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32,
        ]
        lib.awzeal_acestep_lm_step_logits.restype = ctypes.c_int

    lib.awzeal_acestep_encode_wav.argtypes = [
        ctypes.POINTER(ctypes.c_int16),
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.awzeal_acestep_encode_wav.restype = ctypes.c_int

    lib.awzeal_acestep_init_audio_bitmask.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.c_uint32,
    ]
    lib.awzeal_acestep_init_audio_bitmask.restype = ctypes.c_int

    lib.awzeal_acestep_mask_logits.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_uint32,
        ctypes.c_int32,
    ]
    lib.awzeal_acestep_mask_logits.restype = ctypes.c_int

    lib.awzeal_acestep_is_refittable.argtypes = [ctypes.c_void_p]
    lib.awzeal_acestep_is_refittable.restype = ctypes.c_int

    lib.awzeal_acestep_list_refittable_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.awzeal_acestep_list_refittable_weights.restype = ctypes.c_int

    lib.awzeal_acestep_lora_apply_file.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_float,
    ]
    lib.awzeal_acestep_lora_apply_file.restype = ctypes.c_int

    lib.awzeal_acestep_lora_clear.argtypes = [ctypes.c_void_p]
    lib.awzeal_acestep_lora_clear.restype = ctypes.c_int

    return lib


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


class Qwen3ByteLevelBPE:
    """Pure-Python stdlib Qwen3 byte-level BPE tokenizer (reads `tokenizer.json`, zero PyTorch)."""

    _PRETOK_RE = re.compile(
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
        r"|[^\r\n\w]?(?:[^\W\d_])+"
        r"|[0-9]"
        r"| ?[^\s\w]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    )

    def __init__(self, tokenizer_json: str | Path) -> None:
        self.path = Path(tokenizer_json)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        model = data["model"]
        self.vocab: dict[str, int] = dict(model["vocab"])
        self.added_tokens: dict[str, int] = {}
        for tok in data.get("added_tokens", ()):
            content = tok.get("content")
            tid = tok.get("id")
            if isinstance(content, str) and isinstance(tid, int):
                self.added_tokens[content] = tid
                self.vocab[content] = tid
        self._special_re = (
            re.compile("(" + "|".join(re.escape(k) for k in sorted(self.added_tokens, key=len, reverse=True)) + ")")
            if self.added_tokens
            else None
        )
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, m in enumerate(model.get("merges", ())):
            if isinstance(m, (list, tuple)) and len(m) == 2:
                self.bpe_ranks[(m[0], m[1])] = rank
            elif isinstance(m, str):
                parts = m.split(" ", 1)
                if len(parts) == 2:
                    self.bpe_ranks[(parts[0], parts[1])] = rank
        self._byte_encoder = _gpt2_bytes_to_unicode()
        self._bpe_cache: dict[str, tuple[str, ...]] = {}
        self.eos_token_id: int = int(self.vocab.get("<|endoftext|>", 151643))

    def _bpe(self, token: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        if len(word) < 2:
            self._bpe_cache[token] = word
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
        if len(self._bpe_cache) < 32768:
            self._bpe_cache[token] = word
        return word

    def encode(self, text: str, max_len: int = 256) -> np.ndarray:
        if not text:
            return np.array([self.eos_token_id], dtype=np.int32)
        ids: list[int] = []
        segments = self._special_re.split(text) if self._special_re else [text]
        byte_enc = self._byte_encoder
        vocab = self.vocab
        for seg in segments:
            if not seg:
                continue
            sp_id = self.added_tokens.get(seg)
            if sp_id is not None:
                ids.append(sp_id)
                if len(ids) >= max_len:
                    break
                continue
            for piece in self._PRETOK_RE.findall(seg):
                bpe_in = "".join(byte_enc[b] for b in piece.encode("utf-8"))
                for sub in self._bpe(bpe_in):
                    tid = vocab.get(sub)
                    if tid is not None:
                        ids.append(tid)
                        if len(ids) >= max_len:
                            break
                if len(ids) >= max_len:
                    break
            if len(ids) >= max_len:
                break
        if not ids:
            ids.append(self.eos_token_id)
        return np.asarray(ids[:max_len], dtype=np.int32)


_QWEN3_BPE_LOCK = threading.Lock()
_QWEN3_BPE_SINGLETON: Qwen3ByteLevelBPE | None = None
_QWEN3_BPE_PATH_LOADED: str | None = None


def get_qwen3_tokenizer(tokenizer_json: str | Path | None = None) -> Qwen3ByteLevelBPE | None:
    """Return cached pure-Python Qwen3 BPE tokenizer if `tokenizer.json` is available."""
    global _QWEN3_BPE_SINGLETON, _QWEN3_BPE_PATH_LOADED
    path_str = str(
        tokenizer_json
        if tokenizer_json is not None
        else os.environ.get("AWZEAL_ACESTEP_TOKENIZER_JSON", DEFAULT_QWEN3_TOKENIZER_JSON)
    )
    with _QWEN3_BPE_LOCK:
        if _QWEN3_BPE_SINGLETON is not None and _QWEN3_BPE_PATH_LOADED == path_str:
            return _QWEN3_BPE_SINGLETON
        p = Path(path_str)
        if not p.is_file():
            return None
        _QWEN3_BPE_SINGLETON = Qwen3ByteLevelBPE(p)
        _QWEN3_BPE_PATH_LOADED = path_str
        return _QWEN3_BPE_SINGLETON


def encode_music_tokens(
    prompt: str,
    lyrics: str,
    max_len: int,
    *,
    tokenizer_json: str | Path | None = None,
) -> np.ndarray:
    """Zero-PyTorch prompt+lyrics -> Qwen3 BPE int32 token IDs for `text_enc` TRT engine.

    Uses pure-Python Qwen3 byte-level BPE (`tokenizer.json`) when present, with a
    deterministic blake2b fallback for checkpoint-free selftest environments.
    """
    combined = prompt.strip()
    if lyrics and lyrics.strip():
        combined = f"{combined}\n[lyrics]\n{lyrics.strip()}"
    if not combined:
        combined = "instrumental"
    tok = get_qwen3_tokenizer(tokenizer_json)
    if tok is not None:
        return tok.encode(combined, max_len=max_len)
    words = combined.split() or ["instrumental"]
    ids = np.empty(min(len(words), max_len), dtype=np.int32)
    for idx, w in enumerate(words[:max_len]):
        h = hashlib.blake2b(w.encode("utf-8"), digest_size=4).digest()
        ids[idx] = int.from_bytes(h, "little") % 151600 + 1
    return ids


def encode_music_cond_fallback(prompt: str, lyrics: str, max_len: int, cond_dim: int) -> np.ndarray:
    """Deterministic fallback conditioning tensor when bundle has no text_enc engine."""
    ids = encode_music_tokens(prompt, lyrics, max_len)
    L = len(ids)
    out = np.empty((L, cond_dim), dtype=np.float32)
    for i, tid in enumerate(ids):
        rng = np.random.default_rng(int(tid))
        out[i] = rng.standard_normal(cond_dim).astype(np.float32) * 0.05
    return out


class AwzealAceStepEngine:
    """Plane-1 Native CUDA + TRT 10.13 ACE-Step-1.5 Music Engine."""

    def __init__(
        self,
        plan_path: str | Path = DEFAULT_ACESTEP_PLAN,
        lib_path: str | Path = DEFAULT_ACESTEP_LIB,
        *,
        device_id: int = 0,
        on_demand: bool = True,
        lora_dir: str | Path | None = None,
    ) -> None:
        self.plan_path = Path(plan_path)
        self.lib_path = Path(lib_path)
        self.device_id = int(device_id)
        self.on_demand = bool(on_demand)
        self.lora_registry = AwzealAceStepLoraRegistry(lora_dir)

        self._lib = _bind_acestep_lib(self.lib_path)
        self._lock = threading.Lock()
        self._ctx: int | None = None
        self._preempt_flag = ctypes.c_int(0)
        self._active_lora: str | None = None
        self._active_lora_path: Path | None = None
        self._active_lora_scale: float = 0.0

        # Parse AWAC header immediately without touching GPU VRAM (0 MiB idle!)
        self._hdr = self._read_header(self.plan_path)
        self.latent_channels: int = self._hdr["latent_channels"]
        self.latent_rate_hz: int = self._hdr["latent_rate_hz"]
        self.sample_rate: int = self._hdr["sample_rate"]
        self.audio_channels: int = self._hdr["audio_channels"]
        self.cond_dim: int = self._hdr["cond_dim"]
        self.max_frames: int = self._hdr["max_frames"]
        self.default_steps: int = self._hdr["default_steps"]
        self.audio_code_offset: int = self._hdr["audio_code_offset"]
        self.audio_code_count: int = self._hdr["audio_code_count"]
        self.max_cond_len: int = self._hdr["max_cond_len"]
        self.has_text_enc: bool = self._hdr["text_enc_size"] > 0
        self.has_lm_5hz: bool = self._hdr["lm_5hz_size"] > 0
        self.lm_vocab_size: int = int(self.audio_code_offset + self.audio_code_count)

        # Bake 8 KB audio-code constrained-decoding bitmask once (<0.01 ms)
        self._bitmask_8kb = np.zeros(8192, dtype=np.uint8)
        self._lib.awzeal_acestep_init_audio_bitmask(
            self._bitmask_8kb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            8192,
            ctypes.c_uint32(self.audio_code_count),
        )

        if not self.on_demand:
            with self._lock:
                self._ensure_loaded_locked()

    @staticmethod
    def _read_header(plan_path: Path) -> dict[str, Any]:
        with open(plan_path, "rb") as fp:
            raw = fp.read(AWAC_HEADER_SIZE)
        if len(raw) < AWAC_HEADER_SIZE:
            raise ValueError(f"AWAC bundle too short: {plan_path}")
        fields = struct.unpack(AWAC_HEADER_FMT, raw)
        if fields[0] != AWAC_MAGIC or fields[1] != AWAC_VERSION:
            raise ValueError(f"Invalid AWAC header in {plan_path}: magic=0x{fields[0]:08x}, version={fields[1]}")
        return {
            "text_enc_offset": fields[2],
            "text_enc_size": fields[3],
            "lm_5hz_offset": fields[4],
            "lm_5hz_size": fields[5],
            "dit_offset": fields[6],
            "dit_size": fields[7],
            "vae_offset": fields[8],
            "vae_size": fields[9],
            "latent_channels": fields[10],
            "latent_rate_hz": fields[11],
            "sample_rate": fields[12],
            "audio_channels": fields[13],
            "cond_dim": fields[14],
            "max_frames": fields[15],
            "default_steps": fields[16],
            "audio_code_offset": fields[17],
            "audio_code_count": fields[18],
            "max_cond_len": fields[19],
        }

    def _ensure_loaded_locked(self) -> None:
        if self._ctx is None:
            ctx = self._lib.awzeal_acestep_load(str(self.plan_path).encode("utf-8"), self.device_id)
            if not ctx:
                raise RuntimeError(f"awzeal_acestep_load failed for {self.plan_path}")
            self._ctx = int(ctx)
        elif not self._lib.awzeal_acestep_is_loaded(self._ctx):
            rc = self._lib.awzeal_acestep_reload(self._ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_acestep_reload failed (rc={rc})")

    def is_loaded(self) -> bool:
        return bool(self._ctx and self._lib.awzeal_acestep_is_loaded(self._ctx))

    def vram_bytes(self) -> int:
        if not self._ctx:
            return 0
        return int(self._lib.awzeal_acestep_vram_bytes(self._ctx))

    def unload(self) -> None:
        """Release all TensorRT engines & GPU scratch buffers (0 MiB VRAM)."""
        with self._lock:
            if self._ctx:
                self._lib.awzeal_acestep_unload(self._ctx)
            self._active_lora = None
            self._active_lora_path = None
            self._active_lora_scale = 0.0

    def close(self) -> None:
        with self._lock:
            if self._ctx:
                self._lib.awzeal_acestep_close(self._ctx)
                self._ctx = None
            self._active_lora = None
            self._active_lora_path = None
            self._active_lora_scale = 0.0

    def preempt(self) -> None:
        """Signal P0 preemption; aborts any in-flight DiT loop between steps."""
        self._preempt_flag.value = 1

    def clear_preempt(self) -> None:
        self._preempt_flag.value = 0

    def is_refittable(self) -> bool:
        with self._lock:
            if not self._ctx or not self._lib.awzeal_acestep_is_loaded(self._ctx):
                return False
            return bool(self._lib.awzeal_acestep_is_refittable(self._ctx))

    def list_refittable_weights(self) -> list[str]:
        with self._lock:
            self._ensure_loaded_locked()
            buf = ctypes.create_string_buffer(65536)
            n = self._lib.awzeal_acestep_list_refittable_weights(self._ctx, buf, len(buf))
            if n <= 0:
                return []
            return [line for line in buf.value.decode("utf-8", errors="replace").splitlines() if line]

    def list_loras(self) -> list[dict[str, Any]]:
        return self.lora_registry.list_loras()

    def apply_lora(self, lora: str | Path, scale: float = 1.0) -> dict[str, Any]:
        lora_id, lora_path = self.lora_registry.resolve(lora)
        t0 = time.perf_counter()
        with self._lock:
            self._ensure_loaded_locked()
            rc = self._lib.awzeal_acestep_lora_apply_file(
                self._ctx, str(lora_path).encode("utf-8"), ctypes.c_float(float(scale))
            )
            if rc < 0:
                raise RuntimeError(f"awzeal_acestep_lora_apply_file failed (rc={rc}) for {lora_path}")
            self._active_lora = lora_id
            self._active_lora_path = lora_path
            self._active_lora_scale = float(scale)
        return {
            "status": "applied",
            "lora": lora_id,
            "path": str(lora_path),
            "scale": float(scale),
            "refitted_weights": int(rc),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def clear_lora(self) -> dict[str, Any]:
        t0 = time.perf_counter()
        with self._lock:
            if self._ctx and self._lib.awzeal_acestep_is_loaded(self._ctx):
                rc = self._lib.awzeal_acestep_lora_clear(self._ctx)
                if rc < 0:
                    raise RuntimeError(f"awzeal_acestep_lora_clear failed (rc={rc})")
            self._active_lora = None
            self._active_lora_path = None
            self._active_lora_scale = 0.0
        return {
            "status": "cleared",
            "lora": None,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def mask_audio_code_logits(self, logits: np.ndarray, *, eos_token_id: int = 151645) -> np.ndarray:
        """Apply the baked 8 KB audio-code bitmask in-place to a 1D float32 logits vector (<1 ms)."""
        arr = np.ascontiguousarray(logits, dtype=np.float32)
        rc = self._lib.awzeal_acestep_mask_logits(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_uint32(arr.size),
            ctypes.c_uint32(self.audio_code_offset),
            self._bitmask_8kb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_uint32(self.audio_code_count),
            ctypes.c_int32(int(eos_token_id)),
        )
        if rc != 0:
            raise RuntimeError(f"awzeal_acestep_mask_logits failed (rc={rc})")
        return arr

    def _generate_5hz_codes_locked(
        self,
        prompt: str,
        lyrics: str,
        *,
        num_codes: int = 16,
        seed: int = 42,
        temperature: float = 0.85,
        top_k: int = 50,
        eos_token_id: int = 151645,
        preempt_flag: ctypes.c_int | None = None,
    ) -> list[int]:
        """Autoregressively sample 5Hz semantic audio codes (`151669..217203`) via Engine 1 (`lm_5hz`)
        with the baked 8 KB constrained-decoding bitmask. Caller holds `self._lock` and has loaded GPU."""
        if not self.has_lm_5hz or not hasattr(self._lib, "awzeal_acestep_lm_step_logits"):
            return []
        max_prompt = max(1, self.max_cond_len - max(1, int(num_codes)))
        prompt_ids = encode_music_tokens(prompt, lyrics, max_prompt).tolist()
        seq: list[int] = list(prompt_ids)
        logits_buf = np.empty(self.lm_vocab_size, dtype=np.float32)
        rng = np.random.default_rng(int(seed) & 0xFFFFFFFFFFFFFFFF)
        codes: list[int] = []
        temp = max(1e-4, float(temperature))

        for _ in range(int(num_codes)):
            if preempt_flag is not None and preempt_flag.value != 0:
                raise AceStepPreemptedError("ACE-Step 5Hz LM generation preempted by P0 interactive lane")
            if len(seq) >= self.max_cond_len:
                break
            seq_arr = np.asarray(seq, dtype=np.int32)
            vocab_n = self._lib.awzeal_acestep_lm_step_logits(
                self._ctx,
                seq_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctypes.c_int(int(seq_arr.size)),
                logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_uint32(int(logits_buf.size)),
            )
            if vocab_n <= 0:
                raise RuntimeError(f"awzeal_acestep_lm_step_logits failed (rc={vocab_n})")
            masked = self.mask_audio_code_logits(logits_buf[:vocab_n], eos_token_id=eos_token_id)
            if top_k > 0 and top_k < masked.size:
                top_idx = np.argpartition(masked, -top_k)[-top_k:]
                top_vals = masked[top_idx]
            else:
                top_idx = np.arange(masked.size)
                top_vals = masked
            finite_mask = np.isfinite(top_vals) & (top_vals > -1e20)
            if not np.any(finite_mask):
                break
            top_idx = top_idx[finite_mask]
            top_vals = (top_vals[finite_mask] - float(np.max(top_vals[finite_mask]))) / temp
            probs = np.exp(top_vals)
            probs /= float(np.sum(probs))
            next_tok = int(rng.choice(top_idx, p=probs))
            if next_tok == eos_token_id:
                break
            codes.append(next_tok)
            seq.append(next_tok)
        return codes

    def generate_5hz_codes(
        self,
        prompt: str,
        lyrics: str = "",
        *,
        num_codes: int = 16,
        seed: int = 42,
        temperature: float = 0.85,
        top_k: int = 50,
        unload_after: bool | None = None,
    ) -> list[int]:
        """Generate constrained 5Hz semantic audio codes (`151669..217203`) via `acestep-5Hz-lm-1.7B`."""
        should_unload = self.on_demand if unload_after is None else bool(unload_after)
        with self._lock:
            self._ensure_loaded_locked()
            try:
                return self._generate_5hz_codes_locked(
                    prompt,
                    lyrics,
                    num_codes=num_codes,
                    seed=seed,
                    temperature=temperature,
                    top_k=top_k,
                    preempt_flag=self._preempt_flag,
                )
            finally:
                if should_unload:
                    self._lib.awzeal_acestep_unload(self._ctx)

    def encode_wav_bytes(self, pcm16: np.ndarray, sample_rate: int | None = None, channels: int | None = None) -> bytes:
        sr = int(sample_rate or self.sample_rate)
        ch = int(channels or self.audio_channels)
        arr = np.ascontiguousarray(pcm16, dtype=np.int16)
        num_samples = arr.size // ch
        out_cap = 44 + arr.nbytes
        out_buf = np.empty(out_cap, dtype=np.uint8)
        out_len = ctypes.c_size_t(0)
        rc = self._lib.awzeal_acestep_encode_wav(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            ctypes.c_size_t(num_samples),
            ctypes.c_int(sr),
            ctypes.c_int(ch),
            out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(out_cap),
            ctypes.byref(out_len),
        )
        if rc != 0:
            raise RuntimeError(f"awzeal_acestep_encode_wav failed (rc={rc})")
        return bytes(out_buf[: out_len.value])

    def generate_wav(
        self,
        prompt: str,
        lyrics: str = "",
        duration_s: float = 30.0,
        steps: int | None = None,
        seed: int | None = None,
        cfg: float = 7.0,
        lora: str | Path | None = None,
        lora_scale: float = 1.0,
        *,
        unload_after: bool | None = None,
        preempt_flag_override: ctypes.c_int | None = None,
        use_lm_5hz: bool | None = None,
        lm_5hz_codes: int = 12,
    ) -> dict[str, Any]:
        """Generate 48 kHz stereo PCM16 WAV via Plane-1 CUDA + TensorRT 10.13."""
        t0 = time.perf_counter()
        actual_seed = int(seed) if seed is not None else secrets.randbits(63)
        actual_steps = int(steps) if (steps is not None and int(steps) > 0) else self.default_steps
        num_frames = max(1, min(self.max_frames, int(round(float(duration_s) * self.latent_rate_hz))))
        hop_samples = max(1, self.sample_rate // self.latent_rate_hz)
        expected_samples = num_frames * hop_samples
        pflag = preempt_flag_override if preempt_flag_override is not None else self._preempt_flag
        if preempt_flag_override is None:
            self._preempt_flag.value = 0

        should_unload = self.on_demand if unload_after is None else bool(unload_after)

        with self._lock:
            self._ensure_loaded_locked()

            # Optional per-request LoRA refit
            if lora is not None and str(lora).strip():
                lora_id, lora_path = self.lora_registry.resolve(lora)
                if self._active_lora_path != lora_path or abs(self._active_lora_scale - float(lora_scale)) > 1e-6:
                    rc_l = self._lib.awzeal_acestep_lora_apply_file(
                        self._ctx, str(lora_path).encode("utf-8"), ctypes.c_float(float(lora_scale))
                    )
                    if rc_l < 0:
                        raise RuntimeError(f"awzeal_acestep_lora_apply_file failed (rc={rc_l})")
                    self._active_lora = lora_id
                    self._active_lora_path = lora_path
                    self._active_lora_scale = float(lora_scale)

            pcm_buf = np.empty(expected_samples * self.audio_channels, dtype=np.int16)
            out_samples = ctypes.c_size_t(0)
            generated_5hz_codes: list[int] = []
            run_lm = self.has_lm_5hz if use_lm_5hz is None else (bool(use_lm_5hz) and self.has_lm_5hz)
            if run_lm and (lyrics.strip() or use_lm_5hz is True) and lm_5hz_codes > 0:
                generated_5hz_codes = self._generate_5hz_codes_locked(
                    prompt,
                    lyrics,
                    num_codes=int(lm_5hz_codes),
                    seed=actual_seed,
                    preempt_flag=pflag,
                )

            effective_lyrics = lyrics
            if generated_5hz_codes:
                code_str = " ".join(f"<|audio_code_{c - self.audio_code_offset}|>" for c in generated_5hz_codes)
                effective_lyrics = f"{lyrics.strip()}\n[5hz_codes]\n{code_str}".strip()

            if self.has_text_enc:
                ids = encode_music_tokens(prompt, effective_lyrics, self.max_cond_len)
                rc = self._lib.awzeal_acestep_generate_tokens(
                    self._ctx,
                    ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    ctypes.c_int(int(ids.size)),
                    ctypes.c_int(num_frames),
                    ctypes.c_int(actual_steps),
                    ctypes.c_uint64(actual_seed),
                    ctypes.c_float(float(cfg)),
                    ctypes.byref(pflag),
                    pcm_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                    ctypes.byref(out_samples),
                )
            else:
                cond = encode_music_cond_fallback(prompt, effective_lyrics, self.max_cond_len, self.cond_dim)
                rc = self._lib.awzeal_acestep_generate(
                    self._ctx,
                    cond.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_int(int(cond.shape[0])),
                    ctypes.c_int(num_frames),
                    ctypes.c_int(actual_steps),
                    ctypes.c_uint64(actual_seed),
                    ctypes.c_float(float(cfg)),
                    ctypes.byref(pflag),
                    pcm_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                    ctypes.byref(out_samples),
                )

            vram_b = int(self._lib.awzeal_acestep_vram_bytes(self._ctx))
            active_lora = self._active_lora
            active_lora_scale = self._active_lora_scale

            if rc == AWZEAL_ACESTEP_ERR_PREEMPTED:
                if should_unload:
                    self._lib.awzeal_acestep_unload(self._ctx)
                    self._active_lora = None
                    self._active_lora_path = None
                    self._active_lora_scale = 0.0
                raise AceStepPreemptedError("ACE-Step music generation preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_acestep_generate failed (rc={rc})")

            num_samples = int(out_samples.value) or expected_samples
            wav_bytes = self.encode_wav_bytes(pcm_buf[: num_samples * self.audio_channels])

            if should_unload:
                self._lib.awzeal_acestep_unload(self._ctx)
                self._active_lora = None
                self._active_lora_path = None
                self._active_lora_scale = 0.0

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        actual_dur = num_samples / float(self.sample_rate)

        return {
            "created": int(time.time()),
            "data": [
                {
                    "b64_wav": base64.b64encode(wav_bytes).decode("ascii"),
                    "duration_s": round(actual_dur, 4),
                    "sample_rate": self.sample_rate,
                    "channels": self.audio_channels,
                }
            ],
            "awzeal": {
                "engine": "awzeal_acestep",
                "model": "acestep-v15-turbo",
                "lane": MUSIC_LANE_P2,
                "steps": actual_steps,
                "seed": actual_seed,
                "cfg": float(cfg),
                "frames": num_frames,
                "samples": num_samples,
                "wav_bytes": len(wav_bytes),
                "elapsed_ms": round(elapsed_ms, 2),
                "vram_mb": round(vram_b / (1024.0 * 1024.0), 2),
                "lora": active_lora,
                "lora_scale": float(active_lora_scale) if active_lora else 0.0,
                "has_text_enc": self.has_text_enc,
                "has_lm_5hz": self.has_lm_5hz,
                "audio_codes_generated": len(generated_5hz_codes),
                "audio_codes_sample": generated_5hz_codes[:8],
            },
        }

    def status(self) -> dict[str, Any]:
        loaded = self.is_loaded()
        return {
            "engine": "awzeal_acestep",
            "model": "acestep-v15-turbo",
            "plan_path": str(self.plan_path),
            "loaded": loaded,
            "on_demand": self.on_demand,
            "refittable": self.is_refittable() if loaded else None,
            "active_lora": self._active_lora,
            "active_lora_scale": self._active_lora_scale,
            "vram_mb": round(self.vram_bytes() / (1024.0 * 1024.0), 2),
            "sample_rate": self.sample_rate,
            "audio_channels": self.audio_channels,
            "latent_channels": self.latent_channels,
            "latent_rate_hz": self.latent_rate_hz,
            "default_steps": self.default_steps,
            "max_frames": self.max_frames,
            "lane": MUSIC_LANE_P2,
        }
