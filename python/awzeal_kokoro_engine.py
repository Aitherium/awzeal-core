#!/usr/bin/env python3
"""awzeal_kokoro_engine — Plane 1 Native TensorRT 10.13 Kokoro-82M TTS Engine
with Zero-Copy GPU-to-GPU Ear QA (`awzeal_kokoro_trt`).

Wraps `/opt/awzeal/out-bonsai/libawzeal_kokoro.so` with:
- Exact `kokoro_onnx` v1.0 IPA `VOCAB` tokenizer (114 tokens) + chunk splitting (<= 508 tokens)
- Text -> IPA phonemizer via bundled/system `libespeak-ng.so` ctypes C ABI (zero subprocesses,
  zero `phonemizer` package required), with `espeak-ng` CLI and pure-Python rule fallbacks
- `voice_lexicon.yaml` respelling for `engine="kokoro"` (pure-stdlib YAML fallback, zero PyYAML req)
- Full 54-voice bank (`voices-v1.0.bin`) + weighted speaker blending (`af_bella*0.5+af_nicole*0.5`)
- Zero-Copy GPU-to-GPU Ear QA (`awzeal_kokoro_synth_dev` -> `PhonemeEngine.infer_ids_dev`)
  yielding BOTH `EarVerdict` AND 20 ms VRM lip-sync `phones` at 0 ms extra pass
- On-demand VRAM load + idle VRAM eviction (`resident=False`) or pinned residency (`resident=True`)

Strict 3-Plane TCB boundary:
- Plane 1 ONLY (CUDA + TensorRT 10.13 Runtime; zero PyTorch, zero ONNXRuntime, zero DB/secrets).
"""
from __future__ import annotations

import collections
import ctypes
import ctypes.util
import io
import math
import os
import re
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Any, Sequence

import numpy as np

DEFAULT_KOKORO_LIB = "/opt/awzeal/out-bonsai/libawzeal_kokoro.so"
DEFAULT_KOKORO_PLAN = "/srv/aither-models/kokoro-trt/kokoro-v1.0-sm120.plan"
DEFAULT_KOKORO_VOICES = "/srv/aither-models/kokoro-trt/voices-v1.0.bin"
DEFAULT_LEXICON_CANDIDATES = (
    "/app/config/voice_lexicon.yaml",
    "/etc/awzeal/voice_lexicon.yaml",
    "/config/voice_lexicon.yaml",
    "/opt/awzeal/voice_lexicon.yaml",
)

KOKORO_SAMPLE_RATE = 24000
KOKORO_EAR_RATE = 16000
KOKORO_FRAME_S = 0.020
KOKORO_MAX_PHONEMES = 508  # wrapped [0, *tokens, 0] <= 510 TRT maxShape
KOKORO_MAX_BLEND = 4
KOKORO_MAX_WEIGHT = 10.0
KOKORO_BACKEND = "awzeal_kokoro_trt"
KOKORO_MODEL_NAME = "kokoro-v1.0-sm120"

# Audio sanity thresholds (aligned with awzeal_phoneme_engine.py & the reference ear_qa module)
_MIN_RMS = 1e-4
_MIN_PEAK = 1e-3
_MIN_DURATION_S = 0.10
_MIN_SEC_PER_CHAR = 0.015
_MAX_SEC_PER_CHAR = 0.35
_MAX_BASE_OVERHEAD_S = 2.5
_MAX_MIN_DURATION_CAP_S = 4.0

# Exact Kokoro v1.0 IPA token ID table (matching kokoro_onnx/config.json)
KOKORO_VOCAB: dict[str, int] = {
    ";": 1,
    ":": 2,
    ",": 3,
    ".": 4,
    "!": 5,
    "?": 6,
    "—": 9,
    "…": 10,
    '"': 11,
    "(": 12,
    ")": 13,
    "“": 14,
    "”": 15,
    " ": 16,
    "\u0303": 17,
    "ʣ": 18,
    "ʥ": 19,
    "ʦ": 20,
    "ʨ": 21,
    "ᵝ": 22,
    "\uab67": 23,
    "A": 24,
    "I": 25,
    "O": 31,
    "Q": 33,
    "S": 35,
    "T": 36,
    "W": 39,
    "Y": 41,
    "ᵊ": 42,
    "a": 43,
    "b": 44,
    "c": 45,
    "d": 46,
    "e": 47,
    "f": 48,
    "h": 50,
    "i": 51,
    "j": 52,
    "k": 53,
    "l": 54,
    "m": 55,
    "n": 56,
    "o": 57,
    "p": 58,
    "q": 59,
    "r": 60,
    "s": 61,
    "t": 62,
    "u": 63,
    "v": 64,
    "w": 65,
    "x": 66,
    "y": 67,
    "z": 68,
    "ɑ": 69,
    "ɐ": 70,
    "ɒ": 71,
    "æ": 72,
    "β": 75,
    "ɔ": 76,
    "ɕ": 77,
    "ç": 78,
    "ɖ": 80,
    "ð": 81,
    "ʤ": 82,
    "ə": 83,
    "ɚ": 85,
    "ɛ": 86,
    "ɜ": 87,
    "ɟ": 90,
    "ɡ": 92,
    "ɥ": 99,
    "ɨ": 101,
    "ɪ": 102,
    "ʝ": 103,
    "ɯ": 110,
    "ɰ": 111,
    "ŋ": 112,
    "ɳ": 113,
    "ɲ": 114,
    "ɴ": 115,
    "ø": 116,
    "ɸ": 118,
    "θ": 119,
    "œ": 120,
    "ɹ": 123,
    "ɾ": 125,
    "ɻ": 126,
    "ʁ": 128,
    "ɽ": 129,
    "ʂ": 130,
    "ʃ": 131,
    "ʈ": 132,
    "ʧ": 133,
    "ʊ": 135,
    "ʋ": 136,
    "ʌ": 138,
    "ɣ": 139,
    "ɤ": 140,
    "χ": 142,
    "ʎ": 143,
    "ʒ": 147,
    "ʔ": 148,
    "ˈ": 156,
    "ˌ": 157,
    "ː": 158,
    "ʰ": 162,
    "ʲ": 164,
    "↓": 169,
    "→": 171,
    "↗": 172,
    "↘": 173,
    "ᵻ": 177,
}

# Process-wide lock for libespeak-ng global state
_ESPEAK_LOCK = threading.Lock()
_ESPEAK_LIB: ctypes.CDLL | None = None
_ESPEAK_INIT_DONE = False
_ESPEAK_ACTIVE_LANG = ""

_PUNCT_SPLIT_RE = re.compile(r'([.,!?;:—…()"“”]+)')


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib Lexicon Loader & Respeller (engine="kokoro")
# ---------------------------------------------------------------------------

def _parse_inline_yaml_list(raw: str) -> list[str]:
    inner = raw.strip()
    if inner.startswith("[") and inner.endswith("]"):
        inner = inner[1:-1]
    out: list[str] = []
    cur: list[str] = []
    quote: str | None = None
    esc = False
    for ch in inner:
        if esc:
            cur.append(ch)
            esc = False
            continue
        if ch == "\\" and quote == '"':
            esc = True
            cur.append(ch)
            continue
        if quote:
            if ch == quote:
                quote = None
            else:
                cur.append(ch)
        else:
            if ch in ('"', "'"):
                quote = ch
            elif ch == ",":
                item = "".join(cur).strip()
                if item:
                    out.append(item)
                cur = []
            else:
                cur.append(ch)
    item = "".join(cur).strip()
    if item:
        out.append(item)
    return out


def _unescape_yaml_str(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        inner = s[1:-1]
        # Handle standard YAML double-quoted escapes (\\, \", \n, \t)
        out: list[str] = []
        i = 0
        while i < len(inner):
            if inner[i] == "\\" and i + 1 < len(inner):
                nxt = inner[i + 1]
                if nxt == "n":
                    out.append("\n")
                elif nxt == "t":
                    out.append("\t")
                elif nxt in ('\\', '"'):
                    out.append(nxt)
                else:
                    out.append("\\" + nxt)
                i += 2
            else:
                out.append(inner[i])
                i += 1
        return "".join(out)
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    return s


def _parse_flow_mapping(body: str) -> dict[str, Any]:
    """Parse a single YAML flow mapping `{k: v, ...}` without PyYAML."""
    s = body.strip()
    if s.startswith("{") and s.endswith("}"):
        s = s[1:-1]
    parts: list[str] = []
    cur: list[str] = []
    quote: str | None = None
    depth = 0
    esc = False
    for ch in s:
        if esc:
            cur.append(ch)
            esc = False
            continue
        if ch == "\\" and quote == '"':
            esc = True
            cur.append(ch)
            continue
        if quote:
            cur.append(ch)
            if ch == quote:
                quote = None
        else:
            if ch in ('"', "'"):
                quote = ch
                cur.append(ch)
            elif ch in ("[", "{"):
                depth += 1
                cur.append(ch)
            elif ch in ("]", "}"):
                depth = max(0, depth - 1)
                cur.append(ch)
            elif ch == "," and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)

    entry: dict[str, Any] = {}
    for p in parts:
        colon = -1
        q2: str | None = None
        for idx, ch in enumerate(p):
            if q2:
                if ch == q2:
                    q2 = None
            elif ch in ('"', "'"):
                q2 = ch
            elif ch == ":":
                colon = idx
                break
        if colon <= 0:
            continue
        k = _unescape_yaml_str(p[:colon].strip())
        v_raw = p[colon + 1 :].strip()
        if not v_raw:
            entry[k] = ""
        elif v_raw.startswith("[") and v_raw.endswith("]"):
            entry[k] = [_unescape_yaml_str(x) for x in _parse_inline_yaml_list(v_raw)]
        elif v_raw.lower() == "true":
            entry[k] = True
        elif v_raw.lower() == "false":
            entry[k] = False
        else:
            entry[k] = _unescape_yaml_str(v_raw)
    return entry


def load_lexicon_entries(path: str | Path | None) -> list[dict[str, Any]]:
    if not path:
        return []
    p = Path(path)
    if not p.is_file():
        return []
    raw_text = p.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(raw_text) or {}
        return [e for e in (data.get("entries") or []) if isinstance(e, dict)]
    except Exception:
        pass

    entries: list[dict[str, Any]] = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("- {") and s.endswith("}"):
            ent = _parse_flow_mapping(s[2:].strip())
            if ent:
                entries.append(ent)
    return entries


def _entry_applies(entry: dict[str, Any], engine: str) -> bool:
    eng = (engine or "").strip().lower()
    only = entry.get("engines")
    if isinstance(only, (list, tuple, set)):
        if not eng or not any(str(x).strip().lower() == eng for x in only):
            return False
    if not eng:
        return True
    skip = entry.get("skip_engines")
    if isinstance(skip, (list, tuple, set)) and any(str(x).strip().lower() == eng for x in skip):
        return False
    return True


def _say_for_engine(entry: dict[str, Any], engine: str) -> str | None:
    eng = (engine or "").strip().lower()
    if eng:
        by_eng = entry.get("say_by_engine")
        if isinstance(by_eng, dict):
            for k, v in by_eng.items():
                if str(k).strip().lower() == eng and v is not None:
                    return str(v)
        eng_key = f"{eng}_say"
        if entry.get(eng_key) is not None:
            return str(entry[eng_key])
    val = entry.get("say")
    return str(val) if val is not None else None


def compile_lexicon_rules(
    entries: Sequence[dict[str, Any]],
    engine: str = "kokoro",
) -> list[tuple[re.Pattern[str], str, bool]]:
    """Compile `(regex, replacement, is_pattern)` rules matching the reference pronounce module."""
    rules: list[tuple[re.Pattern[str], str, bool]] = []
    active = [e for e in entries if isinstance(e, dict) and _entry_applies(e, engine)]

    for e in active:
        say = _say_for_engine(e, engine)
        if e.get("pattern") and say is not None:
            try:
                rules.append((re.compile(str(e["pattern"]), re.IGNORECASE), say, True))
            except re.error:
                continue

    word_entries = [
        e for e in active if e.get("word") and _say_for_engine(e, engine) is not None
    ]
    word_entries.sort(key=lambda e: -len(str(e["word"])))
    for e in word_entries:
        w = re.escape(str(e["word"]))
        say = _say_for_engine(e, engine)
        if say is None:
            continue
        tail = r"(?=(?-i:[A-Z0-9])|\b)" if e.get("prefix") else r"\b"
        rules.append((re.compile(r"\b" + w + tail, re.IGNORECASE), say, False))
    return rules


def apply_lexicon_rules(text: str, rules: Sequence[tuple[re.Pattern[str], str, bool]]) -> str:
    if not text or not rules:
        return text
    out = text
    for pat, repl, is_pattern in rules:
        if is_pattern:
            out = pat.sub(lambda m, r=repl: m.expand(r), out)
        else:
            out = pat.sub(lambda m, r=repl: r + (" " if m.end() < len(out) and out[m.end()].isupper() else ""), out)
    return re.sub(r"\s{2,}", " ", out).strip()


# ---------------------------------------------------------------------------
# 2. Text -> IPA Phonemizer (libespeak-ng ctypes -> espeak-ng CLI -> fallback)
# ---------------------------------------------------------------------------

def _discover_espeak_paths(voices_path: str | None = None) -> tuple[str | None, str | None]:
    """Locate `(libespeak-ng.so, espeak-ng-data)` from bundled dir, espeakng_loader, or system."""
    candidates: list[Path] = []
    if voices_path:
        candidates.append(Path(voices_path).resolve().parent)
    candidates.extend([
        Path("/srv/aither-models/kokoro-trt"),
        Path("/opt/awzeal"),
    ])
    for d in candidates:
        for lib_name in ("libespeak-ng.so", "libespeak-ng.so.1"):
            lp = d / lib_name
            if lp.is_file():
                dp = d / "espeak-ng-data"
                return str(lp), (str(dp) if dp.is_dir() else None)

    try:
        import espeakng_loader  # type: ignore

        return str(espeakng_loader.get_library_path()), str(espeakng_loader.get_data_path())
    except Exception:
        pass

    env_lib = os.environ.get("PHONEMIZER_ESPEAK_LIBRARY", "").strip()
    if env_lib and os.path.isfile(env_lib):
        return env_lib, os.environ.get("ESPEAK_DATA_PATH") or None

    sys_lib = ctypes.util.find_library("espeak-ng") or ctypes.util.find_library("espeak")
    if sys_lib:
        return sys_lib, os.environ.get("ESPEAK_DATA_PATH") or None
    return None, None


def _ensure_espeak_lib(voices_path: str | None = None) -> ctypes.CDLL | None:
    global _ESPEAK_LIB, _ESPEAK_INIT_DONE
    if _ESPEAK_INIT_DONE:
        return _ESPEAK_LIB
    lib_path, data_path = _discover_espeak_paths(voices_path)
    _ESPEAK_INIT_DONE = True
    if not lib_path:
        return None
    try:
        lib = ctypes.CDLL(lib_path)
        lib.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.espeak_Initialize.restype = ctypes.c_int
        lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
        lib.espeak_SetVoiceByName.restype = ctypes.c_int
        lib.espeak_TextToPhonemes.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.espeak_TextToPhonemes.restype = ctypes.c_char_p

        # AUDIO_OUTPUT_SYNCHRONOUS = 0x0002, espeakINITIALIZE_DONT_EXIT = 0x8000
        rc = lib.espeak_Initialize(
            2,
            0,
            data_path.encode("utf-8") if data_path else None,
            0x8000,
        )
        if rc <= 0:
            return None
        _ESPEAK_LIB = lib
        return lib
    except Exception:
        _ESPEAK_LIB = None
        return None


def _espeak_ctypes_segment(lib: ctypes.CDLL, text: str, lang: str) -> str:
    global _ESPEAK_ACTIVE_LANG
    if not text.strip():
        return ""
    if _ESPEAK_ACTIVE_LANG != lang:
        rc = lib.espeak_SetVoiceByName(lang.encode("utf-8"))
        if rc != 0 and lang != "en-us":
            lib.espeak_SetVoiceByName(b"en-us")
        _ESPEAK_ACTIVE_LANG = lang

    buf = ctypes.create_string_buffer(text.encode("utf-8"))
    ptr = ctypes.c_void_p(ctypes.addressof(buf))
    out_parts: list[str] = []
    # textmode = 1 (UTF-8), phonememode = 2 (IPA)
    guard = 0
    while ptr.value and guard < 4096:
        guard += 1
        res = lib.espeak_TextToPhonemes(ctypes.byref(ptr), 1, 2)
        if res:
            s = res.decode("utf-8", errors="ignore").strip()
            if s:
                out_parts.append(s)
    return " ".join(out_parts)


def _espeak_cli_segment(text: str, lang: str) -> str | None:
    try:
        proc = subprocess.run(
            ["espeak-ng", "-q", "--ipa=3", "-v", lang, text],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return " ".join(proc.stdout.replace("_", "").split())
    except Exception:
        pass
    return None


# Minimal rule-based English -> IPA fallback if neither libespeak-ng nor espeak-ng CLI exists
_FALLBACK_WORD_IPA: dict[str, str] = {
    "i": "aɪ",
    "am": "æm",
    "a": "ə",
    "the": "ðə",
    "to": "tuː",
    "on": "ɔn",
    "in": "ɪn",
    "of": "ʌv",
    "and": "ænd",
    "is": "ɪz",
    "are": "ɑːɹ",
    "welcome": "wˈɛlkʌm",
    "eigh-ther": "ˈeɪðɚ",
    "aither": "ˈeɪðɚ",
    "o": "oʊ",
    "s": "ɛs",
    "port": "pˈɔːɹt",
    "hello": "həlˈoʊ",
    "world": "wˈɜːld",
    "ready": "ɹˈɛdi",
}

_FALLBACK_DIGITS: dict[str, str] = {
    "0": "zˈɪɹoʊ",
    "1": "wˈʌn",
    "2": "tˈuː",
    "3": "θɹˈiː",
    "4": "fˈɔːɹ",
    "5": "fˈaɪv",
    "6": "sˈɪks",
    "7": "sˈɛvən",
    "8": "ˈeɪt",
    "9": "nˈaɪn",
}

_FALLBACK_CHAR_MAP: dict[str, str] = {
    "a": "æ", "b": "b", "c": "k", "d": "d", "e": "ɛ", "f": "f", "g": "ɡ",
    "h": "h", "i": "ɪ", "j": "ʤ", "k": "k", "l": "l", "m": "m", "n": "n",
    "o": "oʊ", "p": "p", "q": "k", "r": "ɹ", "s": "s", "t": "t", "u": "ʌ",
    "v": "v", "w": "w", "x": "ks", "y": "j", "z": "z",
}


def _fallback_text_to_ipa(text: str) -> str:
    out: list[str] = []
    for tok in re.findall(r"[A-Za-z-]+|\d+|[.,!?;:—…]", text):
        if tok in KOKORO_VOCAB and not tok.isalnum():
            if out:
                out[-1] = out[-1] + tok
            else:
                out.append(tok)
            continue
        low = tok.lower()
        if low in _FALLBACK_WORD_IPA:
            out.append(_FALLBACK_WORD_IPA[low])
        elif tok.isdigit():
            out.append(" ".join(_FALLBACK_DIGITS[d] for d in tok))
        else:
            out.append("".join(_FALLBACK_CHAR_MAP.get(ch, "") for ch in low))
    return " ".join(x for x in out if x)


class KokoroTokenizer:
    """Pure-Python Kokoro v1.0 IPA tokenizer & phonemizer (exact `kokoro_onnx` VOCAB)."""

    def __init__(
        self,
        vocab: dict[str, int] | None = None,
        voices_path: str | None = None,
    ) -> None:
        self.vocab: dict[str, int] = dict(vocab or KOKORO_VOCAB)
        self._voices_path = voices_path

    def filter_vocab(self, phonemes: str) -> str:
        return "".join(ch for ch in phonemes if ch in self.vocab).strip()

    def phonemize(self, text: str, lang: str = "en-us") -> str:
        clean = " ".join((text or "").split())
        if not clean:
            return ""
        # Preserve punctuation marks present in Kokoro's vocab for natural pauses
        parts = _PUNCT_SPLIT_RE.split(clean)
        rebuilt: list[str] = []

        with _ESPEAK_LOCK:
            lib = _ensure_espeak_lib(self._voices_path)
            if lib is not None:
                for part in parts:
                    if not part:
                        continue
                    if _PUNCT_SPLIT_RE.fullmatch(part):
                        if rebuilt:
                            rebuilt[-1] = rebuilt[-1] + part
                        else:
                            rebuilt.append(part)
                    elif part.strip():
                        seg = _espeak_ctypes_segment(lib, part.strip(), lang)
                        if seg:
                            rebuilt.append(seg)
                ipa = " ".join(rebuilt)
                return self.filter_vocab(" ".join(ipa.split()))

        # Fallback 2: espeak-ng CLI
        cli_ok = True
        rebuilt = []
        for part in parts:
            if not part:
                continue
            if _PUNCT_SPLIT_RE.fullmatch(part):
                if rebuilt:
                    rebuilt[-1] = rebuilt[-1] + part
                else:
                    rebuilt.append(part)
            elif part.strip():
                seg = _espeak_cli_segment(part.strip(), lang)
                if seg is None:
                    cli_ok = False
                    break
                rebuilt.append(seg)
        if cli_ok and rebuilt:
            return self.filter_vocab(" ".join(" ".join(rebuilt).split()))

        # Fallback 3: deterministic pure-Python English IPA rules
        return self.filter_vocab(_fallback_text_to_ipa(clean))

    def tokenize(self, phonemes: str, limit: int | None = KOKORO_MAX_PHONEMES) -> list[int]:
        ids = [self.vocab[ch] for ch in phonemes if ch in self.vocab]
        if limit is not None and len(ids) > limit:
            raise ValueError(f"Phoneme sequence too long ({len(ids)} > {limit})")
        return ids

    def split_phonemes(self, phonemes: str, max_len: int = KOKORO_MAX_PHONEMES) -> list[str]:
        clean = self.filter_vocab(" ".join((phonemes or "").split()))
        if not clean:
            return []
        if len(clean) <= max_len:
            return [clean]

        chunks: list[str] = []
        rem = clean
        while rem:
            if len(rem) <= max_len:
                chunks.append(rem.strip())
                break
            window = rem[:max_len]
            cut = -1
            for delim in (".", "!", "?", ";", ":", ",", "—", " "):
                pos = window.rfind(delim)
                if pos > max_len // 4:
                    cut = pos + (0 if delim == " " else 1)
                    break
            if cut <= 0:
                cut = max_len
            chunk = rem[:cut].strip()
            if chunk:
                chunks.append(chunk)
            rem = rem[cut:].strip()
        return chunks


# ---------------------------------------------------------------------------
# 3. Voice Parsing, Blending & WAV Encoding Helpers
# ---------------------------------------------------------------------------

def parse_voice_spec(spec: str, known: Sequence[str] | set[str]) -> list[tuple[str, float]]:
    """Parse `'af_heart'`, `'kokoro:af_heart'`, or `'af_bella*0.5+af_nicole*0.5'`."""
    s = str(spec or "").strip()
    if s.lower().startswith("kokoro:"):
        s = s.split(":", 1)[1].strip()
    if not s:
        s = "af_heart"
    known_set = set(known)
    if "+" not in s and "*" not in s:
        if s not in known_set:
            raise ValueError(f"unknown voice {s!r}")
        return [(s, 1.0)]
    raw = s.split("+")
    if len(raw) > KOKORO_MAX_BLEND:
        raise ValueError(f"voice blend takes at most {KOKORO_MAX_BLEND} parts, got {len(raw)}")
    parts: list[tuple[str, float]] = []
    for part in raw:
        name, _, w_str = part.strip().partition("*")
        if not name:
            raise ValueError("voice blend part missing voice name")
        try:
            w = float(w_str) if w_str else 1.0
        except ValueError:
            raise ValueError(f"invalid voice weight {w_str!r}") from None
        if not (0.0 < w <= KOKORO_MAX_WEIGHT):
            raise ValueError(f"voice weight must be in (0, {KOKORO_MAX_WEIGHT}], got {w}")
        if name not in known_set:
            raise ValueError(f"unknown voice {name!r}")
        parts.append((name, w))
    total = sum(w for _, w in parts)
    return [(n, w / total) for n, w in parts]


def voice_lang(parts: Sequence[tuple[str, float]]) -> str:
    if not parts:
        return "en-us"
    first = parts[0][0][:1].lower()
    if len(parts) == 1:
        return "en-us" if first == "a" else "en-gb"
    return "en-gb" if first == "b" else "en-us"


def encode_wav_24k_pcm16(samples: np.ndarray, sample_rate: int = KOKORO_SAMPLE_RATE) -> bytes:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    pcm16 = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _audio_sanity_check(
    pcm_24k: np.ndarray,
    expected_text: str,
) -> tuple[bool, str | None, dict[str, float]]:
    arr = np.asarray(pcm_24k, dtype=np.float32).reshape(-1)
    n = int(arr.shape[0])
    dur = float(n) / float(KOKORO_SAMPLE_RATE) if n > 0 else 0.0
    if n == 0 or not np.all(np.isfinite(arr)):
        return False, "empty_or_nonfinite_audio", {"duration_s": dur, "rms": 0.0, "peak": 0.0}
    rms = float(math.sqrt(float(np.mean(arr * arr))))
    peak = float(np.max(np.abs(arr)))
    stats = {"duration_s": round(dur, 4), "rms": round(rms, 6), "peak": round(peak, 6)}
    if dur < _MIN_DURATION_S:
        return False, f"audio_too_short ({dur:.3f}s < {_MIN_DURATION_S:.2f}s)", stats
    if rms < _MIN_RMS or peak < _MIN_PEAK:
        return False, f"silent_audio (rms={rms:.6f}, peak={peak:.6f})", stats
    clean_chars = len(re.sub(r"\s+", " ", (expected_text or "").strip()))
    if clean_chars > 0:
        min_dur = max(_MIN_DURATION_S, clean_chars * _MIN_SEC_PER_CHAR)
        max_dur = max(_MAX_MIN_DURATION_CAP_S, clean_chars * _MAX_SEC_PER_CHAR + _MAX_BASE_OVERHEAD_S)
        if dur < min_dur:
            return False, f"truncated_audio (duration={dur:.2f}s < min={min_dur:.2f}s)", stats
        if dur > max_dur:
            return False, f"runaway_audio (duration={dur:.2f}s > max={max_dur:.2f}s)", stats
    return True, None, stats


def _ctc_segments_from_ids(
    ids: Sequence[int],
    inv_vocab: dict[int, str],
    *,
    frame_s: float = KOKORO_FRAME_S,
    offset_s: float = 0.0,
) -> list[dict[str, Any]]:
    skip = frozenset({"<pad>", "<s>", "</s>", "<unk>", "|"})
    out: list[dict[str, Any]] = []
    prev_id = -1
    run_tok: str | None = None
    run_start = 0
    for idx, tok_id in enumerate(ids):
        if tok_id == prev_id:
            continue
        if run_tok is not None:
            out.append({
                "phone": run_tok,
                "t0": round(offset_s + run_start * frame_s, 4),
                "t1": round(offset_s + idx * frame_s, 4),
            })
            run_tok = None
        tok = inv_vocab.get(int(tok_id), "")
        if tok and tok not in skip:
            run_tok = tok
            run_start = idx
        prev_id = tok_id
    if run_tok is not None:
        out.append({
            "phone": run_tok,
            "t0": round(offset_s + run_start * frame_s, 4),
            "t1": round(offset_s + len(ids) * frame_s, 4),
        })
    return out


def _build_repair_text(text: str, failed_tokens: Sequence[dict[str, Any]]) -> str:
    """Apply targeted pronunciation repair for reroll attempts."""
    out = text
    for ft in failed_tokens:
        tok = str(ft.get("token") or "")
        if not tok or tok == "__audio__":
            continue
        # Split CamelCase compounds (e.g. AitherCert -> Aither Cert, AitherOS -> Aither O S)
        split = re.sub(r"([a-z])([A-Z])", r"\1 \2", tok)
        split = re.sub(r"([A-Z]{2,})$", lambda m: " ".join(m.group(1)), split)
        if split != tok:
            out = re.sub(r"\b" + re.escape(tok) + r"\b", split, out)
    return out


def _build_repair_hint(failed_tokens: Sequence[dict[str, Any]]) -> str:
    if not failed_tokens:
        return ""
    parts = [f"{ft.get('token', '?')}: {ft.get('reason', 'failed')}" for ft in failed_tokens[:4]]
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# 4. Plane 1 KokoroEngine (TensorRT 10.13 + Zero-Copy GPU-to-GPU Ear QA)
# ---------------------------------------------------------------------------

class KokoroEngine:
    """Plane 1 Native TensorRT 10.13 Kokoro-82M TTS Engine (`awzeal_kokoro_trt`)."""

    def __init__(
        self,
        lib_path: str = DEFAULT_KOKORO_LIB,
        plan_path: str = DEFAULT_KOKORO_PLAN,
        voices_path: str = DEFAULT_KOKORO_VOICES,
        lexicon_path: str | None = None,
        idle_unload_s: float = 300.0,
        resident: bool = False,
    ) -> None:
        self.lib_path = str(lib_path)
        self.plan_path = str(plan_path)
        self.voices_path = str(voices_path)
        self.lexicon_path: str | None = self._resolve_lexicon_path(lexicon_path)
        self.idle_unload_s = max(0.0, float(idle_unload_s))
        self.resident = bool(resident)

        self._lock = threading.Lock()
        self._lib: ctypes.CDLL | None = None
        self._ctx: ctypes.c_void_p | None = None
        self._closed = False

        self._voices: dict[str, np.ndarray] = {}
        self._load_voices()

        self._tokenizer = KokoroTokenizer(vocab=KOKORO_VOCAB, voices_path=self.voices_path)

        self._lex_cache_key: tuple[str, int] | None = None
        self._lex_rules: list[tuple[re.Pattern[str], str, bool]] = []

        self._vram_bytes: int = 0
        self._synth_count: int = 0
        self._last_ms: float = 0.0
        self._last_ear_ms: float = 0.0
        self._latencies: collections.deque[float] = collections.deque(maxlen=128)
        self._last_used_mono: float = 0.0
        self._evict_count: int = 0

        self._stop_evt = threading.Event()
        self._evict_thread: threading.Thread | None = None

        # Open plan handle eagerly (0 VRAM!) so missing/corrupt plan fails fast
        self._ensure_opened()
        if self.resident:
            self.load()
        elif self.idle_unload_s > 0.0:
            self._start_eviction_timer()

    @staticmethod
    def _resolve_lexicon_path(explicit: str | None) -> str | None:
        if explicit:
            return str(explicit)
        for env_key in ("AWZEAL_VOICE_LEXICON", "AITHER_VOICE_LEXICON"):
            env_p = os.environ.get(env_key, "").strip()
            if env_p and os.path.isfile(env_p):
                return env_p
        for cand in DEFAULT_LEXICON_CANDIDATES:
            if os.path.isfile(cand):
                return cand
        return None

    def _load_voices(self) -> None:
        if not os.path.isfile(self.voices_path):
            raise FileNotFoundError(f"Kokoro voices bank not found at {self.voices_path}")
        with np.load(self.voices_path) as data:
            self._voices = {
                str(k): np.ascontiguousarray(data[k], dtype=np.float32)
                for k in data.files
            }
        if not self._voices:
            raise RuntimeError(f"Kokoro voices bank at {self.voices_path} is empty")

    def _get_lexicon_rules(self) -> list[tuple[re.Pattern[str], str, bool]]:
        if not self.lexicon_path or not os.path.isfile(self.lexicon_path):
            return []
        try:
            mtime_ns = os.stat(self.lexicon_path).st_mtime_ns
        except OSError:
            return []
        key = (self.lexicon_path, mtime_ns)
        if self._lex_cache_key == key:
            return self._lex_rules
        entries = load_lexicon_entries(self.lexicon_path)
        rules = compile_lexicon_rules(entries, engine="kokoro")
        self._lex_cache_key = key
        self._lex_rules = rules
        return rules

    def _ensure_lib(self) -> ctypes.CDLL:
        if self._lib is not None:
            return self._lib
        if not os.path.exists(self.lib_path):
            raise FileNotFoundError(f"libawzeal_kokoro.so not found at {self.lib_path}")
        lib = ctypes.CDLL(self.lib_path)
        lib.awzeal_kokoro_open.argtypes = [ctypes.c_char_p]
        lib.awzeal_kokoro_open.restype = ctypes.c_void_p
        lib.awzeal_kokoro_load.argtypes = [ctypes.c_void_p]
        lib.awzeal_kokoro_load.restype = ctypes.c_int
        lib.awzeal_kokoro_unload.argtypes = [ctypes.c_void_p]
        lib.awzeal_kokoro_unload.restype = None
        lib.awzeal_kokoro_synth.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        lib.awzeal_kokoro_synth.restype = ctypes.c_int
        lib.awzeal_kokoro_synth_dev.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.awzeal_kokoro_synth_dev.restype = ctypes.c_int
        lib.awzeal_kokoro_copy_24k.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        lib.awzeal_kokoro_copy_24k.restype = ctypes.c_int
        lib.awzeal_kokoro_vram_bytes.argtypes = [ctypes.c_void_p]
        lib.awzeal_kokoro_vram_bytes.restype = ctypes.c_size_t
        lib.awzeal_kokoro_is_loaded.argtypes = [ctypes.c_void_p]
        lib.awzeal_kokoro_is_loaded.restype = ctypes.c_int
        lib.awzeal_kokoro_close.argtypes = [ctypes.c_void_p]
        lib.awzeal_kokoro_close.restype = None
        self._lib = lib
        return lib

    def _ensure_opened(self) -> ctypes.c_void_p:
        if self._closed:
            raise RuntimeError("KokoroEngine is closed")
        if self._ctx is not None:
            return self._ctx
        lib = self._ensure_lib()
        if not os.path.isfile(self.plan_path):
            raise FileNotFoundError(f"Kokoro TRT plan not found at {self.plan_path}")
        ctx = lib.awzeal_kokoro_open(self.plan_path.encode("utf-8"))
        if not ctx:
            raise RuntimeError(f"awzeal_kokoro_open failed for {self.plan_path}")
        self._ctx = ctypes.c_void_p(ctx)
        return self._ctx

    def _start_eviction_timer(self) -> None:
        interval = max(0.1, min(5.0, self.idle_unload_s / 4.0))

        def _loop() -> None:
            while not self._stop_evt.wait(interval):
                try:
                    self.evict_if_idle()
                except Exception:
                    pass

        t = threading.Thread(target=_loop, name="awzeal-kokoro-evict", daemon=True)
        t.start()
        self._evict_thread = t

    @property
    def configured(self) -> bool:
        return bool(
            not self._closed
            and os.path.isfile(self.plan_path)
            and os.path.isfile(self.voices_path)
            and os.path.exists(self.lib_path)
            and self._voices
        )

    @property
    def ready(self) -> bool:
        return bool(not self._closed and self._ctx is not None and self._voices)

    @property
    def loaded(self) -> bool:
        if self._closed or self._lib is None or self._ctx is None:
            return False
        return bool(self._lib.awzeal_kokoro_is_loaded(self._ctx))

    def list_voices(self) -> list[str]:
        return sorted(self._voices.keys())

    def load(self) -> dict[str, Any]:
        with self._lock:
            ctx = self._ensure_opened()
            lib = self._ensure_lib()
            rc = lib.awzeal_kokoro_load(ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_kokoro_load failed rc={rc}")
            self._vram_bytes = int(lib.awzeal_kokoro_vram_bytes(ctx))
            self._last_used_mono = time.monotonic()
        return self.status()

    def unload(self) -> dict[str, Any]:
        with self._lock:
            if self._lib is not None and self._ctx is not None:
                self._lib.awzeal_kokoro_unload(self._ctx)
            self._vram_bytes = 0
        return self.status()

    def evict_if_idle(self) -> bool:
        if self.resident or self.idle_unload_s <= 0.0:
            return False
        now = time.monotonic()
        with self._lock:
            if self._closed or self._lib is None or self._ctx is None:
                return False
            if not self._lib.awzeal_kokoro_is_loaded(self._ctx):
                return False
            if (now - self._last_used_mono) >= self.idle_unload_s:
                self._lib.awzeal_kokoro_unload(self._ctx)
                self._vram_bytes = 0
                self._evict_count += 1
                return True
        return False

    def close(self) -> None:
        self._stop_evt.set()
        with self._lock:
            if self._lib is not None and self._ctx is not None:
                self._lib.awzeal_kokoro_close(self._ctx)
            self._ctx = None
            self._vram_bytes = 0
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
        is_loaded = self.loaded
        vram = (
            int(self._lib.awzeal_kokoro_vram_bytes(self._ctx))
            if (is_loaded and self._lib is not None and self._ctx is not None)
            else 0
        )
        self._vram_bytes = vram
        return {
            "ready": self.ready,
            "configured": self.configured,
            "loaded": is_loaded,
            "resident": self.resident,
            "backend": KOKORO_BACKEND,
            "model": KOKORO_MODEL_NAME,
            "plan_path": self.plan_path,
            "voices_path": self.voices_path,
            "lexicon_path": self.lexicon_path,
            "voices_count": len(self._voices),
            "vram_bytes": vram,
            "vram_mb": round(vram / (1024 * 1024), 2),
            "synth_count": self._synth_count,
            "last_ms": round(self._last_ms, 2),
            "last_ear_ms": round(self._last_ear_ms, 2),
            "p50_ms": self._p50_ms(),
            "idle_unload_s": self.idle_unload_s,
            "evict_count": self._evict_count,
        }

    def _resolve_style_table(self, parts: Sequence[tuple[str, float]]) -> np.ndarray:
        first_name, first_w = parts[0]
        if len(parts) == 1:
            return self._voices[first_name]
        style = self._voices[first_name] * float(first_w)
        for name, w in parts[1:]:
            style = style + self._voices[name] * float(w)
        return np.ascontiguousarray(style, dtype=np.float32)

    @staticmethod
    def _style_for_len(style_table: np.ndarray, n_phonemes: int) -> np.ndarray:
        idx = max(0, min(int(n_phonemes), int(style_table.shape[0])) - 1)
        vec = style_table[idx].reshape(-1)
        if vec.shape[0] != 256:
            raise ValueError(f"Expected 256-dim style vector, got {vec.shape}")
        return np.ascontiguousarray(vec, dtype=np.float32)

    def _synth_chunks_locked(
        self,
        chunks: Sequence[str],
        style_table: np.ndarray,
        speed: float,
        *,
        phoneme_engine: Any = None,
        run_ear: bool = False,
    ) -> tuple[np.ndarray, list[dict[str, Any]] | None, float]:
        """Run TensorRT synthesis over phoneme chunks; optionally run zero-copy GPU Ear QA."""
        ctx = self._ensure_opened()
        lib = self._ensure_lib()
        if not lib.awzeal_kokoro_is_loaded(ctx):
            rc = lib.awzeal_kokoro_load(ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_kokoro_load failed rc={rc}")

        pcm_parts: list[np.ndarray] = []
        all_phones: list[dict[str, Any]] | None = [] if (run_ear and phoneme_engine is not None) else None
        ear_ms_total = 0.0
        offset_s = 0.0
        inv_vocab: dict[int, str] = getattr(phoneme_engine, "_inv_vocab", {}) if phoneme_engine is not None else {}

        for ch_phonemes in chunks:
            tok_ids = self._tokenizer.tokenize(ch_phonemes, limit=KOKORO_MAX_PHONEMES)
            if not tok_ids:
                continue
            wrapped = np.ascontiguousarray([0, *tok_ids, 0], dtype=np.int64)
            style_vec = self._style_for_len(style_table, len(tok_ids))

            d_24k = ctypes.c_void_p(0)
            n_24k = ctypes.c_int(0)
            d_16k = ctypes.c_void_p(0)
            n_16k = ctypes.c_int(0)

            if run_ear and phoneme_engine is not None:
                rc = lib.awzeal_kokoro_synth_dev(
                    ctx,
                    wrapped.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    int(wrapped.shape[0]),
                    style_vec.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_float(float(speed)),
                    ctypes.byref(d_24k),
                    ctypes.byref(n_24k),
                    ctypes.byref(d_16k),
                    ctypes.byref(n_16k),
                )
                if rc != 0:
                    raise RuntimeError(f"awzeal_kokoro_synth_dev failed rc={rc}")

                # ZERO-COPY GPU-to-GPU Ear QA directly on d_16k in VRAM!
                t_ear0 = time.perf_counter()
                ids = phoneme_engine.infer_ids_dev(int(d_16k.value or 0), int(n_16k.value))
                ear_ms_total += (time.perf_counter() - t_ear0) * 1000.0

                if all_phones is not None and ids:
                    segs = _ctc_segments_from_ids(ids, inv_vocab, frame_s=KOKORO_FRAME_S, offset_s=offset_s)
                    all_phones.extend(segs)

                n24 = int(n_24k.value)
                h_24k = np.empty(n24, dtype=np.float32)
                copied = lib.awzeal_kokoro_copy_24k(
                    ctx,
                    h_24k.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    n24,
                )
                if copied <= 0:
                    raise RuntimeError(f"awzeal_kokoro_copy_24k failed rc={copied}")
                pcm_chunk = h_24k[:copied]
            else:
                # Direct synth path without 16 kHz downsample overhead
                rc = lib.awzeal_kokoro_synth_dev(
                    ctx,
                    wrapped.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    int(wrapped.shape[0]),
                    style_vec.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_float(float(speed)),
                    ctypes.byref(d_24k),
                    ctypes.byref(n_24k),
                    None,
                    None,
                )
                if rc != 0:
                    raise RuntimeError(f"awzeal_kokoro_synth_dev failed rc={rc}")
                n24 = int(n_24k.value)
                h_24k = np.empty(n24, dtype=np.float32)
                copied = lib.awzeal_kokoro_copy_24k(
                    ctx,
                    h_24k.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    n24,
                )
                if copied <= 0:
                    raise RuntimeError(f"awzeal_kokoro_copy_24k failed rc={copied}")
                pcm_chunk = h_24k[:copied]

            pcm_parts.append(pcm_chunk)
            offset_s += float(len(pcm_chunk)) / float(KOKORO_SAMPLE_RATE)

        self._vram_bytes = int(lib.awzeal_kokoro_vram_bytes(ctx))
        self._last_used_mono = time.monotonic()

        if not pcm_parts:
            return np.zeros(0, dtype=np.float32), all_phones, ear_ms_total
        if len(pcm_parts) == 1:
            return pcm_parts[0], all_phones, ear_ms_total
        return np.concatenate(pcm_parts), all_phones, ear_ms_total

    def synthesize(
        self,
        text: str,
        *,
        voice: str = "af_heart",
        speed: float = 1.0,
        phonemes: str | None = None,
        phoneme_engine: Any = None,
        ear_qa: str = "off",
        max_rerolls: int = 2,
        return_phonemes: bool = False,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Synthesize `text` (or explicit IPA `phonemes`) to 24 kHz PCM16 WAV.

        When `phoneme_engine` is supplied and `ear_qa != "off"` (or `return_phonemes=True`),
        runs **ZERO-COPY GPU-to-GPU Ear QA** (`awzeal_kokoro_synth_dev` ->
        `phoneme_engine.infer_ids_dev`) directly in VRAM, returning both `ear_verdict` and
        20 ms lip-sync `phones` at 0 ms extra pass!
        """
        _ = seed  # Kokoro-82M is deterministic; accepted for API parity with ChatterboxEngine
        t0 = time.perf_counter()

        spd = float(speed)
        if not (0.5 <= spd <= 2.0):
            raise ValueError(f"speed must be in [0.5, 2.0], got {spd}")

        parts = parse_voice_spec(voice, self._voices.keys())
        canonical_voice = (
            parts[0][0]
            if len(parts) == 1
            else "+".join(f"{n}*{w:.3g}" for n, w in parts)
        )
        lang = voice_lang(parts)
        style_table = self._resolve_style_table(parts)

        qa_mode = (ear_qa or "off").strip().lower()
        want_ear = qa_mode != "off"
        run_dev_ear = phoneme_engine is not None and (want_ear or bool(return_phonemes))
        rerolls_allowed = max(0, int(max_rerolls)) if (qa_mode == "gate_reroll" and phoneme_engine is not None) else 0
        max_attempts = 1 + rerolls_allowed

        lex_rules = self._get_lexicon_rules()
        original_text = (text or "").strip()

        best_pcm: np.ndarray | None = None
        best_phones: list[dict[str, Any]] | None = None
        best_verdict: dict[str, Any] | None = None
        best_fail_count = 10**9
        total_ear_ms = 0.0

        cur_text = original_text
        cur_speed = spd

        for attempt in range(1, max_attempts + 1):
            if phonemes is not None and attempt == 1:
                ipa_str = self._tokenizer.filter_vocab(phonemes)
            else:
                spoken_text = apply_lexicon_rules(cur_text, lex_rules) if cur_text else ""
                ipa_str = self._tokenizer.phonemize(spoken_text, lang=lang)

            chunks = self._tokenizer.split_phonemes(ipa_str, max_len=KOKORO_MAX_PHONEMES)
            if not chunks:
                raise ValueError(f"No synthesizable phonemes produced for {text!r}")

            with self._lock:
                pcm_24k, phones_list, ear_ms = self._synth_chunks_locked(
                    chunks,
                    style_table,
                    cur_speed,
                    phoneme_engine=phoneme_engine,
                    run_ear=run_dev_ear,
                )
            total_ear_ms += ear_ms

            verdict: dict[str, Any] | None = None
            if want_ear:
                if phoneme_engine is not None:
                    heard_phones = [str(p["phone"]) for p in (phones_list or [])]
                    failed_tokens: list[dict[str, Any]] = []
                    warnings: list[str] = []

                    sanity_ok, sanity_err, _stats = _audio_sanity_check(pcm_24k, original_text)
                    if not sanity_ok:
                        reason = sanity_err or "invalid_audio"
                        failed_tokens.append({"token": "__audio__", "kind": "audio", "reason": reason})
                        warnings.append(reason)

                    if sanity_ok and original_text:
                        judge_fn = getattr(phoneme_engine, "judge_heard_phones", None)
                        if callable(judge_fn):
                            failed_tokens.extend(judge_fn(heard_phones, original_text))

                    passed = len(failed_tokens) == 0
                    verdict = {
                        "passed": passed,
                        "measured": True,
                        "mode": qa_mode,
                        "attempts": attempt,
                        "latency_ms": round(ear_ms, 2),
                        "failed_tokens": failed_tokens,
                        "heard_phones": heard_phones,
                        "heard_text": "",
                        "digit_mismatches": [],
                        "warnings": warnings,
                        "repair_hint": "" if passed else _build_repair_hint(failed_tokens),
                        "backend": "awzeal_cuda",
                        "zero_copy": True,
                    }
                else:
                    verdict = {
                        "passed": True,
                        "measured": False,
                        "mode": qa_mode,
                        "attempts": attempt,
                        "latency_ms": 0.0,
                        "failed_tokens": [],
                        "heard_phones": [],
                        "heard_text": "",
                        "digit_mismatches": [],
                        "warnings": ["phoneme_engine not supplied; Ear QA skipped"],
                        "repair_hint": "",
                        "backend": "none",
                        "zero_copy": False,
                    }

            fail_count = len(verdict["failed_tokens"]) if verdict else 0
            if best_pcm is None or fail_count < best_fail_count:
                best_pcm = pcm_24k
                best_phones = phones_list
                best_verdict = verdict
                best_fail_count = fail_count

            if verdict is None or verdict["passed"] or attempt >= max_attempts:
                break

            # Prepare next reroll attempt (speed nudge + CamelCase repair)
            if attempt == 1:
                cur_speed = max(0.5, min(2.0, spd * 0.96))
            else:
                cur_text = _build_repair_text(original_text, verdict["failed_tokens"])
                cur_speed = max(0.5, min(2.0, spd * 0.93))

        assert best_pcm is not None
        wav_bytes = encode_wav_24k_pcm16(best_pcm, KOKORO_SAMPLE_RATE)
        duration_s = round(float(len(best_pcm)) / float(KOKORO_SAMPLE_RATE), 4)
        total_ms = (time.perf_counter() - t0) * 1000.0

        with self._lock:
            self._synth_count += 1
            self._last_ms = total_ms
            self._last_ear_ms = total_ear_ms
            self._latencies.append(total_ms)

        if best_verdict is not None:
            best_verdict["latency_ms"] = round(total_ear_ms, 2)

        return {
            "ok": True,
            "audio_bytes": wav_bytes,
            "sample_rate": KOKORO_SAMPLE_RATE,
            "duration_s": duration_s,
            "voice": canonical_voice,
            "backend": KOKORO_BACKEND,
            "latency_ms": round(total_ms, 2),
            "ear_verdict": best_verdict,
            "phones": best_phones if (return_phonemes or (want_ear and best_phones is not None)) else None,
        }
