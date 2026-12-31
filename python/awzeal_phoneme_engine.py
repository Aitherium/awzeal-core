#!/usr/bin/env python3
"""awzeal_phoneme_engine — Plane 1 Native CUDA Phoneme Ear Engine
(`facebook/wav2vec2-lv-60-espeak-cv-ft`).

Wraps `/opt/awzeal/out-bonsai/libawzeal_phoneme.so` with:
- Pure-stdlib WAV/PCM decoding + scipy polyphase resampling to 16 kHz mono float32
- Windowed CTC decoding (20 s core + 1 s context pad, exact match to the reference phoneme_ear module)
- Lexicon-driven Ear QA (`verify()`) matching the reference ear_qa module `EarVerdict` schema
  including `voice_lexicon.yaml` `phones`/`never_phones` (`prefix: true` compounds),
  WAV RMS/peak/duration sanity, and optional transcriber digit parity & stutter detection
- Zero PyTorch, zero transformers, zero PyYAML requirement (pure-stdlib YAML fallback)
- On-demand GPU upload + idle VRAM eviction (`resident=False`) or pinned residency (`resident=True`)

Strict 3-Plane TCB boundary:
- Plane 1 ONLY (CUDA + cuBLAS + POSIX mmap; zero DB/secrets/ops-daemon code).
"""
from __future__ import annotations

import collections
import ctypes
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
from typing import Any, Callable, Sequence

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

PHONEME_PRIMARY_MODEL = "facebook/wav2vec2-lv-60-espeak-cv-ft"
DEFAULT_PHONEME_LIB = "/opt/awzeal/out-bonsai/libawzeal_phoneme.so"
DEFAULT_PHONEME_MODEL = "/srv/aither-models/phoneme-ear/wav2vec2-espeak-q8_0.gguf"
DEFAULT_PHONEME_VOCAB = "/srv/aither-models/phoneme-ear/vocab.json"
DEFAULT_LEXICON_CANDIDATES = (
    "/app/config/voice_lexicon.yaml",
    "/opt/awzeal/voice_lexicon.yaml",
)

PHONEME_RATE = 16000
PHONEME_FRAME_S = 320.0 / float(PHONEME_RATE)  # 0.020 s per CTC frame
PHONEME_HOP = 320
WINDOW_CORE_S = 20.0
WINDOW_PAD_S = 1.0
SINGLE_PASS_MAX_S = 22.0
_SKIP_TOKENS = frozenset({"<pad>", "<s>", "</s>", "<unk>", "|"})

# Audio sanity thresholds (aligned with the reference ear_qa module)
_MIN_RMS = 1e-4
_MIN_PEAK = 1e-3
_MIN_DURATION_S = 0.10
_MIN_SEC_PER_CHAR = 0.015
_MAX_SEC_PER_CHAR = 0.35
_MAX_BASE_OVERHEAD_S = 2.5
_MAX_MIN_DURATION_CAP_S = 4.0

# Spoken-number normalization maps (aligned with the reference ear_qa module)
_ONES = {
    "zero": 0, "oh": 0, "o": 0,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9,
}
_TEENS = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_NUM_WORDS = {**_ONES, **_TEENS, **_TENS}
_SCALES = {"hundred": 100, "thousand": 1000}

_EXPECTED_NUM_RE = re.compile(r"(?<![A-Za-z0-9.])\d+(?:\.\d+)*(?![A-Za-z0-9]|\.\d)")
_VERSION_NUM_RE = re.compile(r"\bv(\d+(?:\.\d+)*)\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib WAV / PCM Decoder (16 kHz Mono Float32 + Raw Stats)
# ---------------------------------------------------------------------------

def _decode_wav_bytes(data: bytes) -> tuple[int, int, np.ndarray]:
    """Parse standard PCM (8/16/24/32-bit) or IEEE float32 WAV."""
    fmt_tag = 1
    sr = PHONEME_RATE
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


def decode_audio_to_16k(
    audio_bytes: bytes | bytearray | str | Path,
    *,
    filename: str = "audio.wav",
) -> tuple[np.ndarray, float, dict[str, float]]:
    """Decode WAV/PCM bytes (or path) to (pcm_f32_16k, duration_s, sanity_stats)."""
    if isinstance(audio_bytes, (str, Path)):
        raw = Path(audio_bytes).read_bytes()
    else:
        raw = bytes(audio_bytes or b"")

    stats = {"duration_s": 0.0, "rms": 0.0, "peak": 0.0, "sample_rate": 0.0}
    if not raw:
        return np.zeros(0, dtype=np.float32), 0.0, stats

    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        sr, _nch, y = _decode_wav_bytes(raw)
    elif filename.lower().endswith((".pcm", ".raw")):
        n_samp = len(raw) // 2
        y = np.frombuffer(raw[: n_samp * 2], dtype="<i2").astype(np.float32) / 32768.0
        sr = PHONEME_RATE
    else:
        # Reject non-WAV garbage cleanly if header is clearly not WAV/PCM
        raise ValueError(f"Unsupported or corrupt audio payload ({filename}, {len(raw)} bytes)")

    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if sr <= 0 or len(y) == 0:
        return np.zeros(0, dtype=np.float32), 0.0, stats

    duration_s = float(len(y)) / float(sr)
    rms = float(math.sqrt(float((y * y).mean())))
    peak = float(np.max(np.abs(y)))
    stats.update(
        duration_s=round(duration_s, 4),
        rms=round(rms, 6),
        peak=round(peak, 6),
        sample_rate=float(sr),
    )

    if sr != PHONEME_RATE:
        g = math.gcd(PHONEME_RATE, sr)
        y16 = resample_poly(y, PHONEME_RATE // g, sr // g).astype(np.float32, copy=False)
    else:
        y16 = y

    return np.ascontiguousarray(y16, dtype=np.float32), duration_s, stats


# ---------------------------------------------------------------------------
# 2. CTC Windowing & Decoding (Exact match to the reference phoneme_ear module)
# ---------------------------------------------------------------------------

def ctc_segments(
    ids: Sequence[int],
    inv: dict[int, str],
    frame_s: float = PHONEME_FRAME_S,
    offset: float = 0.0,
) -> list[dict[str, Any]]:
    """Per-frame argmax CTC ids -> [{phone, t0, t1}] in seconds."""
    out: list[dict[str, Any]] = []
    prev: int | None = None
    start = 0
    seq = list(ids)
    for k in range(len(seq) + 1):
        cur = int(seq[k]) if k < len(seq) else None
        if cur == prev:
            continue
        if prev is not None:
            tok = inv.get(prev, "")
            if tok and tok not in _SKIP_TOKENS:
                out.append(
                    {
                        "phone": tok,
                        "t0": round(offset + start * frame_s, 3),
                        "t1": round(offset + k * frame_s, 3),
                    }
                )
        prev, start = cur, k
    return out


def ctc_collapse(ids: Sequence[int], inv: dict[int, str]) -> list[str]:
    """Collapse consecutive CTC token IDs and drop blank/special tokens."""
    out: list[str] = []
    prev: int | None = None
    for raw_i in ids:
        i = int(raw_i)
        tok = inv.get(i, "")
        if i != prev and tok and tok not in _SKIP_TOKENS:
            out.append(tok)
        prev = i
    return out


def audio_windows(
    n_samples: int,
    rate: int = PHONEME_RATE,
    core_s: float = WINDOW_CORE_S,
    pad_s: float = WINDOW_PAD_S,
) -> list[tuple[int, int, float, float]]:
    """(lo, hi, keep_from, keep_to) aligned to 320-sample CTC frame boundaries."""
    core = int(core_s * rate)
    pad = int(pad_s * rate)
    out: list[tuple[int, int, float, float]] = []
    for c0 in range(0, max(1, n_samples), core):
        lo = max(0, c0 - pad) // PHONEME_HOP * PHONEME_HOP
        hi = min(n_samples, c0 + core + pad)
        out.append((lo, hi, c0 / rate, min(n_samples, c0 + core) / rate))
    return out


def split_phones(s: str) -> list[str]:
    return [p for p in str(s or "").split() if p]


def judge_name(
    heard: Sequence[str],
    phones: Sequence[str],
    never: Sequence[Sequence[str]] = (),
) -> tuple[bool, str]:
    """(ok, why): exact position match with `|` alternatives and `never` rejection."""
    heard_l = list(heard)
    phones_l = list(phones)
    if not heard_l:
        return False, "no phonemes heard"
    if not phones_l:
        return False, "no expected phones"
    for bad in never:
        bad_l = list(bad)
        if bad_l and any(
            heard_l[i : i + len(bad_l)] == bad_l
            for i in range(len(heard_l) - len(bad_l) + 1)
        ):
            return False, f"heard {' '.join(bad_l)!r}"
    n = len(phones_l)
    for i in range(len(heard_l) - n + 1):
        win = heard_l[i : i + n]
        if all(a in b.split("|") for a, b in zip(win, phones_l)):
            return True, f"heard {' '.join(win)!r}"
    return False, f"{' '.join(phones_l)!r} not heard in {' '.join(heard_l)!r}"


# ---------------------------------------------------------------------------
# 3. Zero-Dependency voice_lexicon.yaml Parser (PyYAML optional)
# ---------------------------------------------------------------------------

def _split_top_level(s: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth_sq = 0
    depth_cu = 0
    in_quote: str | None = None
    escape = False
    for ch in s:
        if escape:
            buf.append(ch)
            escape = False
            continue
        if ch == "\\" and in_quote == '"':
            buf.append(ch)
            escape = True
            continue
        if in_quote:
            buf.append(ch)
            if ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
            buf.append(ch)
        elif ch == "[":
            depth_sq += 1
            buf.append(ch)
        elif ch == "]":
            depth_sq -= 1
            buf.append(ch)
        elif ch == "{":
            depth_cu += 1
            buf.append(ch)
        elif ch == "}":
            depth_cu -= 1
            buf.append(ch)
        elif ch == sep and depth_sq == 0 and depth_cu == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_yaml_scalar(tok: str) -> Any:
    s = tok.strip()
    if not s:
        return ""
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            return json.loads(s)
        except Exception:
            return s[1:-1]
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(x) for x in _split_top_level(inner, ",")]
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "~"):
        return None
    try:
        return int(s)
    except ValueError:
        pass
    return s


def _parse_flow_dict(line: str) -> dict[str, Any]:
    inner = line.strip()
    if inner.startswith("{") and inner.endswith("}"):
        inner = inner[1:-1].strip()
    out: dict[str, Any] = {}
    for item in _split_top_level(inner, ","):
        if not item:
            continue
        # Find first unquoted colon
        in_q: str | None = None
        colon_idx = -1
        for idx, ch in enumerate(item):
            if in_q:
                if ch == in_q and (idx == 0 or item[idx - 1] != "\\"):
                    in_q = None
            elif ch in ('"', "'"):
                in_q = ch
            elif ch == ":":
                colon_idx = idx
                break
        if colon_idx < 0:
            continue
        k = str(_parse_yaml_scalar(item[:colon_idx])).strip()
        v = _parse_yaml_scalar(item[colon_idx + 1 :])
        out[k] = v
    return out


def _strip_yaml_comment(line: str) -> str:
    in_q: str | None = None
    for idx, ch in enumerate(line):
        if in_q:
            if ch == in_q and (idx == 0 or line[idx - 1] != "\\"):
                in_q = None
        elif ch in ('"', "'"):
            in_q = ch
        elif ch == "#" and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx].rstrip()
    return line.rstrip()


def load_protected_lexicon(lexicon_path: str | Path | None) -> list[dict[str, Any]]:
    """Load `voice_lexicon.yaml` entries defining `phones` or `never_phones` (longest-first)."""
    if not lexicon_path:
        return []
    p = Path(lexicon_path)
    if not p.is_file():
        return []
    text = p.read_text(encoding="utf-8")

    entries: list[dict[str, Any]] = []
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text) or {}
        raw_entries = data.get("entries") or []
        if isinstance(raw_entries, list):
            entries = [e for e in raw_entries if isinstance(e, dict)]
    except ImportError:
        in_entries = False
        cur_block: dict[str, Any] | None = None
        for raw_line in text.splitlines():
            clean = _strip_yaml_comment(raw_line)
            if not clean.strip():
                continue
            if not raw_line[0].isspace():
                if cur_block:
                    entries.append(cur_block)
                    cur_block = None
                in_entries = clean.strip() == "entries:"
                continue
            if not in_entries:
                continue
            stripped = clean.strip()
            if stripped.startswith("- "):
                if cur_block:
                    entries.append(cur_block)
                    cur_block = None
                body = stripped[2:].strip()
                if body.startswith("{") and body.endswith("}"):
                    entries.append(_parse_flow_dict(body))
                elif ":" in body:
                    k, v = body.split(":", 1)
                    cur_block = {k.strip(): _parse_yaml_scalar(v)}
            elif cur_block is not None and ":" in stripped:
                k, v = stripped.split(":", 1)
                cur_block[k.strip()] = _parse_yaml_scalar(v)
        if cur_block:
            entries.append(cur_block)

    protected = [
        e
        for e in entries
        if isinstance(e, dict)
        and e.get("word")
        and (e.get("phones") or e.get("never_phones"))
    ]
    protected.sort(key=lambda e: -len(str(e["word"])))
    return protected


def match_protected_tokens(
    expected_text: str,
    entries: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Find every protected lexicon word (including `prefix: true` compounds), longest-first."""
    if not expected_text or not entries:
        return []

    claimed: list[tuple[int, int]] = []
    matches: list[dict[str, Any]] = []

    def _overlaps(a: int, b: int) -> bool:
        return any(not (b <= s or a >= e) for s, e in claimed)

    for entry in entries:
        word = str(entry["word"])
        escaped = re.escape(word)
        if entry.get("prefix"):
            pat = re.compile(
                r"\b" + escaped + r"(?:(?=(?-i:[A-Z0-9]))[A-Za-z0-9]+|\b)",
                re.IGNORECASE,
            )
        else:
            pat = re.compile(r"\b" + escaped + r"\b", re.IGNORECASE)

        for m in pat.finditer(expected_text):
            if _overlaps(m.start(), m.end()):
                continue
            claimed.append((m.start(), m.end()))
            matches.append(
                {
                    "token": m.group(0),
                    "start": m.start(),
                    "end": m.end(),
                    "word": word,
                    "prefix": bool(entry.get("prefix")),
                    "phones": str(entry.get("phones") or ""),
                    "never_phones": [
                        str(x) for x in (entry.get("never_phones") or []) if isinstance(x, str)
                    ],
                }
            )

    matches.sort(key=lambda item: item["start"])
    return matches


# ---------------------------------------------------------------------------
# 4. Digit Parity & Stutter Verification (for optional transcriber)
# ---------------------------------------------------------------------------

def _extract_expected_numbers(text: str) -> list[str]:
    if not text:
        return []
    spans: list[tuple[int, str]] = []
    seen_spans: list[tuple[int, int]] = []
    for rx in (_EXPECTED_NUM_RE, _VERSION_NUM_RE):
        for m in rx.finditer(text):
            s = m.start(1) if rx is _VERSION_NUM_RE else m.start()
            e = m.end(1) if rx is _VERSION_NUM_RE else m.end()
            if any(not (e <= a or s >= b) for a, b in seen_spans):
                continue
            val = m.group(1) if rx is _VERSION_NUM_RE else m.group(0)
            seen_spans.append((s, e))
            spans.append((s, val))
    spans.sort(key=lambda x: x[0])
    return [val for _, val in spans]


def _parse_spoken_number_run(tokens: list[str]) -> list[str]:
    if not tokens:
        return []
    if any(t in ("point", "dot") for t in tokens):
        parts: list[list[str]] = [[]]
        for t in tokens:
            if t in ("point", "dot"):
                parts.append([])
            else:
                parts[-1].append(t)
        parsed: list[str] = []
        for part in parts:
            sub = _parse_spoken_number_run(part)
            if sub:
                parsed.append("".join(sub))
        if len(parsed) >= 2:
            return [".".join(parsed)]
        return parsed
    if any(t in _SCALES for t in tokens):
        total = 0
        current = 0
        for t in tokens:
            if t == "and":
                continue
            if t.isdigit():
                current += int(t)
            elif t in _NUM_WORDS:
                current += _NUM_WORDS[t]
            elif t == "hundred":
                current = (current or 1) * 100
            elif t == "thousand":
                total += (current or 1) * 1000
                current = 0
        total += current
        return [str(total)]
    out: list[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t == "and":
            i += 1
            continue
        if t.isdigit():
            out.append(t)
            i += 1
        elif t in _TENS:
            val = _TENS[t]
            if i + 1 < len(tokens) and tokens[i + 1] in _ONES and tokens[i + 1] not in ("zero", "oh", "o"):
                val += _ONES[tokens[i + 1]]
                i += 2
            else:
                i += 1
            out.append(str(val))
        elif t in _TEENS:
            out.append(str(_TEENS[t]))
            i += 1
        elif t in _ONES:
            out.append(str(_ONES[t]))
            i += 1
        else:
            i += 1
    return out


def _extract_heard_numbers(heard_text: str) -> list[str]:
    if not heard_text:
        return []
    raw_tokens = re.findall(r"\d+(?:\.\d+)*|[A-Za-z]+", heard_text.replace("-", " "))
    lower = [t.lower() for t in raw_tokens]

    def _is_core_num(tok: str) -> bool:
        return (
            tok.isdigit()
            or ("." in tok and all(p.isdigit() for p in tok.split(".")))
            or (tok in _NUM_WORDS and tok not in ("oh", "o"))
            or tok in _SCALES
        )

    results: list[str] = []
    run: list[str] = []

    def _flush() -> None:
        nonlocal run
        if not run:
            return
        while run and run[0] in ("and", "point", "dot"):
            run.pop(0)
        while run and run[-1] in ("and", "point", "dot"):
            run.pop()
        if not run or all(t in ("oh", "o", "and", "point", "dot") for t in run):
            run = []
            return
        if len(run) == 1 and "." in run[0]:
            results.append(run[0])
        else:
            results.extend(_parse_spoken_number_run(run))
        run = []

    for idx, tok in enumerate(lower):
        if "." in tok and all(p.isdigit() for p in tok.split(".")):
            _flush()
            results.append(tok)
            continue
        if _is_core_num(tok):
            run.append(tok)
        elif tok in ("oh", "o"):
            prev_num = bool(run)
            next_num = idx + 1 < len(lower) and _is_core_num(lower[idx + 1])
            if prev_num or next_num:
                run.append(tok)
            else:
                _flush()
        elif tok in ("and", "point", "dot"):
            prev_num = bool(run)
            next_num = idx + 1 < len(lower) and (_is_core_num(lower[idx + 1]) or lower[idx + 1] in ("oh", "o"))
            if prev_num and next_num:
                run.append(tok)
            else:
                _flush()
        else:
            _flush()
    _flush()
    return results


def _check_digit_parity(expected_text: str, heard_text: str) -> list[dict[str, Any]]:
    expected_nums = _extract_expected_numbers(expected_text)
    if not expected_nums:
        return []
    heard_nums = _extract_heard_numbers(heard_text)
    candidates: set[str] = set(heard_nums)
    n = len(heard_nums)
    for i in range(n):
        acc = heard_nums[i]
        dotted = [heard_nums[i]]
        for j in range(i + 1, min(n, i + 6)):
            acc += heard_nums[j]
            dotted.append(heard_nums[j])
            candidates.add(acc)
            candidates.add(".".join(dotted))
    mismatches: list[dict[str, Any]] = []
    for exp in expected_nums:
        if exp in candidates:
            continue
        best_heard = ""
        if heard_nums:
            same_len = [c for c in candidates if len(c) == len(exp)]
            if same_len:
                best_heard = min(same_len, key=lambda c: sum(a != b for a, b in zip(c, exp)))
            else:
                best_heard = heard_nums[0]
        mismatches.append(
            {
                "expected": exp,
                "heard": best_heard,
                "reason": f"expected number {exp!r} not matched in heard numbers {heard_nums!r}",
            }
        )
    return mismatches


def _check_stutters(expected_text: str, heard_text: str) -> list[dict[str, Any]]:
    if not heard_text or not heard_text.strip():
        return []
    exp_lower = (expected_text or "").lower()
    stutters: list[dict[str, Any]] = []
    seen: set[str] = set()
    for m in re.finditer(r"\b([A-Za-z]{1,4})(?:-\1)+(?:-[A-Za-z]+)?\b", heard_text, re.IGNORECASE):
        frag = m.group(0)
        if frag.lower() not in exp_lower and frag.lower() not in seen:
            seen.add(frag.lower())
            stutters.append(
                {"token": frag, "kind": "stutter", "reason": f"hyphenated syllable stutter {frag!r}"}
            )
    words = re.findall(r"[A-Za-z']+", heard_text.lower())
    exp_words = re.findall(r"[A-Za-z']+", exp_lower)
    exp_bigrams = {(exp_words[i], exp_words[i + 1]) for i in range(len(exp_words) - 1)}
    exp_trigrams = {
        (exp_words[i], exp_words[i + 1], exp_words[i + 2]) for i in range(len(exp_words) - 2)
    }
    exp_has_nums = bool(_extract_expected_numbers(expected_text))
    i = 0
    while i < len(words):
        j = i + 1
        while j < len(words) and words[j] == words[i]:
            j += 1
        run_len = j - i
        w = words[i]
        if run_len >= 3 and (w, w, w) not in exp_trigrams and not (exp_has_nums and w in _ONES):
            key = f"{w}x{run_len}"
            if key not in seen:
                seen.add(key)
                stutters.append(
                    {
                        "token": " ".join([w] * run_len),
                        "kind": "stutter",
                        "reason": f"word {w!r} repeated {run_len}x consecutively",
                    }
                )
        elif run_len == 2 and len(w) >= 3 and w not in _NUM_WORDS and (w, w) not in exp_bigrams:
            key = f"{w}x2"
            if key not in seen:
                seen.add(key)
                stutters.append(
                    {
                        "token": f"{w} {w}",
                        "kind": "stutter",
                        "reason": f"word {w!r} stuttered twice consecutively",
                    }
                )
        i = j
    return stutters


def _build_repair_hint(
    failed_tokens: list[dict[str, Any]],
    digit_mismatches: list[dict[str, Any]],
) -> str:
    hints: list[str] = []
    phoneme_toks = [
        str(f.get("token"))
        for f in failed_tokens
        if isinstance(f, dict) and f.get("kind") == "phoneme" and f.get("token")
    ]
    if phoneme_toks:
        hints.append("phoneme retry/split: " + ", ".join(dict.fromkeys(phoneme_toks)))
    audio_issues = [
        str(f.get("reason"))
        for f in failed_tokens
        if isinstance(f, dict) and f.get("kind") == "audio" and f.get("reason")
    ]
    if audio_issues:
        hints.append("audio sanity: " + "; ".join(audio_issues))
    stutters = [
        str(f.get("token"))
        for f in failed_tokens
        if isinstance(f, dict) and f.get("kind") == "stutter" and f.get("token")
    ]
    if stutters:
        hints.append("stutter reroll: " + ", ".join(dict.fromkeys(stutters)))
    if digit_mismatches:
        nums = [str(m.get("expected")) for m in digit_mismatches if m.get("expected")]
        if nums:
            hints.append("expand digits: " + ", ".join(dict.fromkeys(nums)))
    return "; ".join(hints)


def _check_audio_sanity_stats(
    stats: dict[str, float],
    expected_text: str,
) -> tuple[bool, str | None]:
    duration_s = float(stats.get("duration_s", 0.0))
    rms = float(stats.get("rms", 0.0))
    peak = float(stats.get("peak", 0.0))
    if duration_s <= 0.0:
        return False, "empty_audio"
    if rms < _MIN_RMS or peak < _MIN_PEAK:
        return False, f"silent_audio (rms={rms:.6f}, peak={peak:.6f})"
    clean_chars = len(re.sub(r"\s+", " ", (expected_text or "").strip()))
    if clean_chars > 0:
        min_dur = max(_MIN_DURATION_S, clean_chars * _MIN_SEC_PER_CHAR)
        max_dur = max(_MAX_MIN_DURATION_CAP_S, clean_chars * _MAX_SEC_PER_CHAR + _MAX_BASE_OVERHEAD_S)
        if duration_s < min_dur:
            return (
                False,
                f"truncated_audio (duration={duration_s:.2f}s < min={min_dur:.2f}s for {clean_chars} chars)",
            )
        if duration_s > max_dur:
            return (
                False,
                f"runaway_audio (duration={duration_s:.2f}s > max={max_dur:.2f}s for {clean_chars} chars)",
            )
    return True, None


# ---------------------------------------------------------------------------
# 5. Plane 1 PhonemeEngine (ctypes + On-Demand Load / Idle VRAM Eviction)
# ---------------------------------------------------------------------------

class PhonemeEngine:
    """Plane 1 Native CUDA Wav2Vec2 Phoneme Ear Engine (`awzeal_cuda`)."""

    def __init__(
        self,
        lib_path: str = DEFAULT_PHONEME_LIB,
        model_path: str = DEFAULT_PHONEME_MODEL,
        vocab_path: str | None = DEFAULT_PHONEME_VOCAB,
        lexicon_path: str | None = None,
        idle_unload_s: float = 300.0,
        resident: bool = False,
    ) -> None:
        self.lib_path = str(lib_path)
        self.model_path = str(model_path)
        if vocab_path:
            self.vocab_path: str | None = str(vocab_path)
        else:
            sibling = Path(self.model_path).parent / "vocab.json"
            self.vocab_path = str(sibling) if sibling.is_file() else None
        self.lexicon_path: str | None = self._resolve_lexicon_path(lexicon_path)
        self.idle_unload_s = max(0.0, float(idle_unload_s))
        self.resident = bool(resident)

        self._lock = threading.Lock()
        self._lib: ctypes.CDLL | None = None
        self._ctx: ctypes.c_void_p | None = None
        self._closed = False

        self._inv_vocab: dict[int, str] = {}
        self._load_vocab()

        self._lex_cache_key: tuple[str, int] | None = None
        self._lex_cache_entries: list[dict[str, Any]] = []

        self._vram_bytes: int = 0
        self._infer_count: int = 0
        self._last_ms: float = 0.0
        self._latencies: collections.deque[float] = collections.deque(maxlen=128)
        self._last_used_mono: float = 0.0
        self._evict_count: int = 0

        self._stop_evt = threading.Event()
        self._evict_thread: threading.Thread | None = None

        # Open POSIX mmap handle eagerly (0 VRAM!) so metadata/tensors validate immediately
        self._ensure_opened()
        if self.resident:
            self.load()
        elif self.idle_unload_s > 0.0:
            self._start_eviction_timer()

    @staticmethod
    def _resolve_lexicon_path(explicit: str | None) -> str | None:
        if explicit:
            return str(explicit)
        env_p = os.environ.get("AWZEAL_VOICE_LEXICON", "").strip()
        if env_p and os.path.isfile(env_p):
            return env_p
        for cand in DEFAULT_LEXICON_CANDIDATES:
            if os.path.isfile(cand):
                return cand
        return None

    def _load_vocab(self) -> None:
        if not self.vocab_path or not os.path.isfile(self.vocab_path):
            raise FileNotFoundError(f"Phoneme vocab.json not found at {self.vocab_path}")
        vocab = json.loads(Path(self.vocab_path).read_text(encoding="utf-8"))
        self._inv_vocab = {int(idx): str(tok) for tok, idx in vocab.items()}

    def _get_protected_entries(self) -> list[dict[str, Any]]:
        if not self.lexicon_path or not os.path.isfile(self.lexicon_path):
            return []
        try:
            mtime_ns = os.stat(self.lexicon_path).st_mtime_ns
        except OSError:
            return []
        key = (self.lexicon_path, mtime_ns)
        if self._lex_cache_key == key:
            return self._lex_cache_entries
        entries = load_protected_lexicon(self.lexicon_path)
        self._lex_cache_key = key
        self._lex_cache_entries = entries
        return entries

    def _ensure_lib(self) -> ctypes.CDLL:
        if self._lib is not None:
            return self._lib
        if not os.path.exists(self.lib_path):
            raise FileNotFoundError(f"libawzeal_phoneme.so not found at {self.lib_path}")
        lib = ctypes.CDLL(self.lib_path)
        lib.awzeal_phoneme_open.argtypes = [ctypes.c_char_p]
        lib.awzeal_phoneme_open.restype = ctypes.c_void_p
        lib.awzeal_phoneme_load.argtypes = [ctypes.c_void_p]
        lib.awzeal_phoneme_load.restype = ctypes.c_int
        lib.awzeal_phoneme_unload.argtypes = [ctypes.c_void_p]
        lib.awzeal_phoneme_unload.restype = None
        lib.awzeal_phoneme_infer_ids.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
        ]
        lib.awzeal_phoneme_infer_ids.restype = ctypes.c_int
        lib.awzeal_phoneme_infer_ids_dev.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
        ]
        lib.awzeal_phoneme_infer_ids_dev.restype = ctypes.c_int
        lib.awzeal_phoneme_vram_bytes.argtypes = [ctypes.c_void_p]
        lib.awzeal_phoneme_vram_bytes.restype = ctypes.c_size_t
        lib.awzeal_phoneme_is_loaded.argtypes = [ctypes.c_void_p]
        lib.awzeal_phoneme_is_loaded.restype = ctypes.c_int
        lib.awzeal_phoneme_close.argtypes = [ctypes.c_void_p]
        lib.awzeal_phoneme_close.restype = None
        self._lib = lib
        return lib

    def _ensure_opened(self) -> ctypes.c_void_p:
        if self._closed:
            raise RuntimeError("PhonemeEngine is closed")
        if self._ctx is not None:
            return self._ctx
        lib = self._ensure_lib()
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(f"Phoneme GGUF not found at {self.model_path}")
        ctx = lib.awzeal_phoneme_open(self.model_path.encode("utf-8"))
        if not ctx:
            raise RuntimeError(f"awzeal_phoneme_open failed for {self.model_path}")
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

        t = threading.Thread(target=_loop, name="awzeal-phoneme-evict", daemon=True)
        t.start()
        self._evict_thread = t

    @property
    def configured(self) -> bool:
        return bool(
            not self._closed
            and os.path.isfile(self.model_path)
            and os.path.exists(self.lib_path)
            and self._inv_vocab
        )

    @property
    def ready(self) -> bool:
        return bool(not self._closed and self._ctx is not None and self._inv_vocab)

    @property
    def loaded(self) -> bool:
        if self._closed or self._lib is None or self._ctx is None:
            return False
        return bool(self._lib.awzeal_phoneme_is_loaded(self._ctx))

    def load(self) -> dict[str, Any]:
        with self._lock:
            ctx = self._ensure_opened()
            lib = self._ensure_lib()
            rc = lib.awzeal_phoneme_load(ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_phoneme_load failed rc={rc}")
            self._vram_bytes = int(lib.awzeal_phoneme_vram_bytes(ctx))
            self._last_used_mono = time.monotonic()
        return self.status()

    def unload(self) -> dict[str, Any]:
        with self._lock:
            if self._lib is not None and self._ctx is not None:
                self._lib.awzeal_phoneme_unload(self._ctx)
            self._vram_bytes = 0
        return self.status()

    def evict_if_idle(self) -> bool:
        if self.resident or self.idle_unload_s <= 0.0:
            return False
        now = time.monotonic()
        with self._lock:
            if self._closed or self._lib is None or self._ctx is None:
                return False
            if not self._lib.awzeal_phoneme_is_loaded(self._ctx):
                return False
            if (now - self._last_used_mono) >= self.idle_unload_s:
                self._lib.awzeal_phoneme_unload(self._ctx)
                self._vram_bytes = 0
                self._evict_count += 1
                return True
        return False

    def close(self) -> None:
        self._stop_evt.set()
        with self._lock:
            if self._lib is not None and self._ctx is not None:
                self._lib.awzeal_phoneme_close(self._ctx)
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
            int(self._lib.awzeal_phoneme_vram_bytes(self._ctx))
            if (is_loaded and self._lib is not None and self._ctx is not None)
            else 0
        )
        self._vram_bytes = vram
        return {
            "ready": self.ready,
            "configured": self.configured,
            "loaded": is_loaded,
            "resident": self.resident,
            "model": PHONEME_PRIMARY_MODEL,
            "model_path": self.model_path,
            "vocab_path": self.vocab_path,
            "lexicon_path": self.lexicon_path,
            "vram_bytes": vram,
            "vram_mb": round(vram / (1024 * 1024), 2),
            "infer_count": self._infer_count,
            "last_ms": round(self._last_ms, 2),
            "p50_ms": self._p50_ms(),
            "idle_unload_s": self.idle_unload_s,
            "evict_count": self._evict_count,
        }

    def _infer_ids_locked(self, pcm_f32: np.ndarray) -> list[int]:
        ctx = self._ensure_opened()
        lib = self._ensure_lib()
        if not lib.awzeal_phoneme_is_loaded(ctx):
            rc = lib.awzeal_phoneme_load(ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_phoneme_load failed rc={rc}")
        arr = np.ascontiguousarray(pcm_f32, dtype=np.float32).reshape(-1)
        n_samples = int(arr.shape[0])
        if n_samples < 400:
            return []
        max_frames = max(1, n_samples // PHONEME_HOP + 4)
        out_buf = np.empty(max_frames, dtype=np.int32)
        n_frames = lib.awzeal_phoneme_infer_ids(
            ctx,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            n_samples,
            out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            max_frames,
        )
        self._vram_bytes = int(lib.awzeal_phoneme_vram_bytes(ctx))
        self._last_used_mono = time.monotonic()
        if n_frames < 0:
            raise RuntimeError(f"awzeal_phoneme_infer_ids failed rc={n_frames}")
        return out_buf[:n_frames].tolist()

    def infer_ids_dev(self, d_pcm_ptr: int, n_samples: int) -> list[int]:
        """Zero-copy GPU-to-GPU inference from a device float32 PCM pointer (Phase 3 ready)."""
        if n_samples < 400:
            return []
        t0 = time.perf_counter()
        with self._lock:
            ctx = self._ensure_opened()
            lib = self._ensure_lib()
            if not lib.awzeal_phoneme_is_loaded(ctx):
                rc = lib.awzeal_phoneme_load(ctx)
                if rc != 0:
                    raise RuntimeError(f"awzeal_phoneme_load failed rc={rc}")
            max_frames = max(1, int(n_samples) // PHONEME_HOP + 4)
            out_buf = np.empty(max_frames, dtype=np.int32)
            n_frames = lib.awzeal_phoneme_infer_ids_dev(
                ctx,
                ctypes.c_void_p(int(d_pcm_ptr)),
                int(n_samples),
                out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                max_frames,
            )
            self._vram_bytes = int(lib.awzeal_phoneme_vram_bytes(ctx))
            self._last_used_mono = time.monotonic()
            if n_frames < 0:
                raise RuntimeError(f"awzeal_phoneme_infer_ids_dev failed rc={n_frames}")
            ms = (time.perf_counter() - t0) * 1000.0
            self._infer_count += 1
            self._last_ms = ms
            self._latencies.append(ms)
            return out_buf[:n_frames].tolist()

    def timeline(
        self,
        audio_bytes: bytes | bytearray | str | Path,
        filename: str = "audio.wav",
    ) -> dict[str, Any]:
        """Windowed 20 s core + 1 s pad CTC phoneme timeline matching the reference phoneme_ear module."""
        t0 = time.perf_counter()
        y16, duration_s, _stats = decode_audio_to_16k(audio_bytes, filename=filename)
        phones: list[dict[str, Any]] = []
        with self._lock:
            for lo, hi, keep0, keep1 in audio_windows(len(y16)):
                seg = y16[lo:hi]
                if len(seg) < 400:
                    continue
                ids = self._infer_ids_locked(seg)
                for p in ctc_segments(ids, self._inv_vocab, frame_s=PHONEME_FRAME_S, offset=lo / PHONEME_RATE):
                    mid = (float(p["t0"]) + float(p["t1"])) / 2.0
                    if keep0 <= mid < keep1:
                        phones.append(p)
            ms = (time.perf_counter() - t0) * 1000.0
            self._infer_count += 1
            self._last_ms = ms
            self._latencies.append(ms)
        return {
            "success": True,
            "model": PHONEME_PRIMARY_MODEL,
            "frame_s": PHONEME_FRAME_S,
            "duration_seconds": round(duration_s, 3),
            "phones": phones,
            "latency_ms": round(ms, 2),
            "backend": "awzeal_cuda",
        }

    def hear(
        self,
        audio_bytes: bytes | bytearray | str | Path,
        filename: str = "audio.wav",
    ) -> list[str]:
        """Return collapsed IPA phoneme sequence for `audio_bytes`."""
        t0 = time.perf_counter()
        y16, _duration_s, _stats = decode_audio_to_16k(audio_bytes, filename=filename)
        if len(y16) < 400:
            return []
        with self._lock:
            if len(y16) <= int(SINGLE_PASS_MAX_S * PHONEME_RATE):
                ids = self._infer_ids_locked(y16)
                heard = ctc_collapse(ids, self._inv_vocab)
            else:
                heard = []
                for lo, hi, keep0, keep1 in audio_windows(len(y16)):
                    seg = y16[lo:hi]
                    if len(seg) < 400:
                        continue
                    ids = self._infer_ids_locked(seg)
                    for p in ctc_segments(ids, self._inv_vocab, frame_s=PHONEME_FRAME_S, offset=lo / PHONEME_RATE):
                        mid = (float(p["t0"]) + float(p["t1"])) / 2.0
                        if keep0 <= mid < keep1:
                            heard.append(str(p["phone"]))
            ms = (time.perf_counter() - t0) * 1000.0
            self._infer_count += 1
            self._last_ms = ms
            self._latencies.append(ms)
        return heard

    def judge_heard_phones(
        self,
        heard_phones: Sequence[str],
        expected_text: str,
    ) -> list[dict[str, Any]]:
        """Evaluate lexicon `phones` / `never_phones` rules against a phoneme sequence."""
        entries = self._get_protected_entries()
        protected = match_protected_tokens(expected_text, entries)
        failed: list[dict[str, Any]] = []
        seen_rules: set[tuple[str, str]] = set()
        for item in protected:
            key = (item["token"].lower(), item["word"].lower())
            if key in seen_rules:
                continue
            seen_rules.add(key)
            want = split_phones(item["phones"])
            never = [split_phones(x) for x in item["never_phones"] if x]
            if not want:
                continue
            ok, why = judge_name(heard_phones, want, never)
            if not ok:
                failed.append(
                    {
                        "token": item["token"],
                        "rule": item["word"],
                        "expected_phones": item["phones"],
                        "kind": "phoneme",
                        "reason": why,
                    }
                )
        return failed

    def verify(
        self,
        audio_bytes: bytes | bytearray | str | Path,
        expected_text: str,
        *,
        engine: str = "",
        filename: str = "audio.wav",
        transcriber: Callable[..., Any] | None = None,
    ) -> dict[str, Any]:
        """Verify synthesized audio against `expected_text` (exact EarVerdict schema)."""
        _ = engine  # retained for signature compatibility with the reference ear_qa module
        t0 = time.perf_counter()
        warnings: list[str] = []
        failed_tokens: list[dict[str, Any]] = []
        heard_phones: list[str] = []
        heard_text = ""
        digit_mismatches: list[dict[str, Any]] = []

        # 1. Decode & Audio sanity
        try:
            y16, _duration_s, stats = decode_audio_to_16k(audio_bytes, filename=filename)
        except Exception as exc:
            reason = f"undecodable_audio ({type(exc).__name__}: {str(exc)[:120]})"
            failed_tokens.append({"token": "__audio__", "kind": "audio", "reason": reason})
            warnings.append(reason)
            return {
                "passed": False,
                "measured": True,
                "mode": "verify",
                "attempts": 1,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "failed_tokens": failed_tokens,
                "heard_phones": [],
                "heard_text": "",
                "digit_mismatches": [],
                "warnings": warnings,
                "repair_hint": _build_repair_hint(failed_tokens, []),
                "backend": "awzeal_cuda",
            }

        audio_ok, audio_err = _check_audio_sanity_stats(stats, expected_text)
        if not audio_ok:
            reason = audio_err or "invalid_audio"
            failed_tokens.append({"token": "__audio__", "kind": "audio", "reason": reason})
            warnings.append(reason)
            return {
                "passed": False,
                "measured": True,
                "mode": "verify",
                "attempts": 1,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "failed_tokens": failed_tokens,
                "heard_phones": [],
                "heard_text": "",
                "digit_mismatches": [],
                "warnings": warnings,
                "repair_hint": _build_repair_hint(failed_tokens, []),
                "backend": "awzeal_cuda",
            }

        # 2. Native CUDA Phoneme Ear inference + voice_lexicon.yaml checks
        phoneme_measured = False
        try:
            with self._lock:
                if len(y16) <= int(SINGLE_PASS_MAX_S * PHONEME_RATE):
                    ids = self._infer_ids_locked(y16)
                    heard_phones = ctc_collapse(ids, self._inv_vocab)
                else:
                    heard_phones = []
                    for lo, hi, keep0, keep1 in audio_windows(len(y16)):
                        seg = y16[lo:hi]
                        if len(seg) < 400:
                            continue
                        ids = self._infer_ids_locked(seg)
                        for p in ctc_segments(ids, self._inv_vocab, frame_s=PHONEME_FRAME_S, offset=lo / PHONEME_RATE):
                            mid = (float(p["t0"]) + float(p["t1"])) / 2.0
                            if keep0 <= mid < keep1:
                                heard_phones.append(str(p["phone"]))
                inf_ms = (time.perf_counter() - t0) * 1000.0
                self._infer_count += 1
                self._last_ms = inf_ms
                self._latencies.append(inf_ms)
            phoneme_measured = True
            failed_tokens.extend(self.judge_heard_phones(heard_phones, expected_text))
        except Exception as exc:
            warnings.append(f"phoneme_ear error ({type(exc).__name__}: {str(exc)[:120]})")

        # 3. Optional fast transcriber (digit parity + stutters)
        if transcriber is not None:
            try:
                res = transcriber(audio_bytes)
                if isinstance(res, str):
                    heard_text = res.strip()
                elif isinstance(res, dict):
                    heard_text = str(res.get("text") or "").strip()
                elif res is not None:
                    heard_text = str(getattr(res, "text", "") or "").strip()
            except Exception as exc:
                warnings.append(f"transcriber error ({type(exc).__name__}: {str(exc)[:120]})")

        if heard_text:
            digit_mismatches = _check_digit_parity(expected_text, heard_text)
            stutters = _check_stutters(expected_text, heard_text)
            if stutters:
                failed_tokens.extend(stutters)
                warnings.extend(s["reason"] for s in stutters)

        has_failures = bool(failed_tokens or digit_mismatches)
        passed = not has_failures
        measured = phoneme_measured or bool(heard_text) or has_failures
        hint = "" if passed else _build_repair_hint(failed_tokens, digit_mismatches)

        return {
            "passed": passed,
            "measured": measured,
            "mode": "verify",
            "attempts": 1,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "failed_tokens": failed_tokens,
            "heard_phones": heard_phones,
            "heard_text": heard_text,
            "digit_mismatches": digit_mismatches,
            "warnings": warnings,
            "repair_hint": hint,
            "backend": "awzeal_cuda",
        }
