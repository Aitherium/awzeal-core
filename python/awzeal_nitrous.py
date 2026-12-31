"""awzeal_nitrous.py — Real-Time Omni-Duplex Engine ("awzeal-nitrous") layered onto awzeal-core.

Implements all 8 Nitrous upgrades strictly within Plane 1 (zero DB/secrets/subprocess):
  1. C99/AVX2 NLMS Acoustic Echo Cancellation + Double-Talk Detection (libawzeal_nitrous.so)
  2. Incremental O(1) Streaming Whisper Windowing + Speculative KV Prefix Tracking
  3. Prosodic F0 Pitch Contour + Cadence + 24-dim Speaker Voiceprint Lock
  4. Speculative Plane-2 Action/Probe Planner (Tier 0 read-only / Tier 1 staged / Tier 2 approval-gated)
  5. Episodic Visual Memory Ring (5-minute rolling timeline) + Explicit Privacy Shutter
  6. Closed-Loop Waveform Audio QA Gate + Text Repetition Guard + Plane-2 Truth-Grounding Gate
  7. Resumable Session Continuity Store (session.resume across LAN / Tailscale / cellular / watch)
  8. Ambient Context Arbitration (haptic-first watch/public mode) + Brier-Calibrated Turn Hangover
"""

from __future__ import annotations

import ctypes
import hashlib
import hmac
import io
import math
import os
import re
import secrets
import struct
import threading
import time
import wave
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

NITROUS_VERSION = "1.0.0"
NITROUS_VP_DIM = 24

# Waveform QA reason bitmask (matches awzeal_nitrous.c)
QA_FLAG_SILENT = 1 << 0
QA_FLAG_CLIPPED = 1 << 1
QA_FLAG_TRUNCATED = 1 << 2
QA_FLAG_DC_OFFSET = 1 << 3
QA_FLAG_PACE_DRIFT = 1 << 4

_QA_FLAG_NAMES = {
    QA_FLAG_SILENT: "silent",
    QA_FLAG_CLIPPED: "clipped",
    QA_FLAG_TRUNCATED: "truncated",
    QA_FLAG_DC_OFFSET: "dc_offset",
    QA_FLAG_PACE_DRIFT: "pace_drift",
}

AMBIENT_MODES = ("open", "headphones", "public", "meeting", "driving", "quiet_hours")


class _AecMetricsC(ctypes.Structure):
    _fields_ = [
        ("erle_db", ctypes.c_float),
        ("far_rms", ctypes.c_float),
        ("mic_in_rms", ctypes.c_float),
        ("mic_out_rms", ctypes.c_float),
        ("double_talk", ctypes.c_int),
        ("echo_suppressed", ctypes.c_int),
        ("far_active", ctypes.c_int),
    ]


class _ProsodyC(ctypes.Structure):
    _fields_ = [
        ("f0_hz", ctypes.c_float),
        ("f0_slope_hz_per_s", ctypes.c_float),
        ("rms_db", ctypes.c_float),
        ("zcr", ctypes.c_float),
        ("speech_rate_sps", ctypes.c_float),
        ("eot_prosody_score", ctypes.c_float),
        ("voiced", ctypes.c_int),
    ]


class _QaC(ctypes.Structure):
    _fields_ = [
        ("duration_s", ctypes.c_float),
        ("rms_db", ctypes.c_float),
        ("peak_abs", ctypes.c_float),
        ("clip_ratio", ctypes.c_float),
        ("dc_offset", ctypes.c_float),
        ("tail_rms_db", ctypes.c_float),
        ("ms_per_char", ctypes.c_float),
        ("ok", ctypes.c_int),
        ("reason_flags", ctypes.c_int),
    ]


_LIB_LOCK = threading.Lock()
_LIB_HANDLE: ctypes.CDLL | None = None
_LIB_LOAD_ERR: str = ""
_LIB_LOADED_PATH: str = ""


def _load_nitrous_lib() -> ctypes.CDLL | None:
    global _LIB_HANDLE, _LIB_LOAD_ERR, _LIB_LOADED_PATH
    with _LIB_LOCK:
        if _LIB_HANDLE is not None:
            return _LIB_HANDLE
        ext = "dylib" if (hasattr(os, "uname") and os.uname().sysname == "Darwin") else "so"
        libname = f"libawzeal_nitrous.{ext}"
        candidates = []
        env_p = os.environ.get("AWZEAL_NITROUS_LIB", "").strip()
        if env_p:
            candidates.append(Path(env_p))
        here = Path(__file__).resolve().parent
        candidates.extend([
            here / libname,
            here.parent / "build" / libname,
            here / "out-bonsai" / libname,
            Path("/opt/awzeal/out-bonsai") / libname,
            Path("/opt/awzeal") / libname,
        ])
        last_err = f"{libname} not found"
        for p in candidates:
            if not p.is_file():
                continue
            try:
                lib = ctypes.CDLL(str(p))
                lib.nitrous_dsp_create.argtypes = [ctypes.c_int, ctypes.c_int]
                lib.nitrous_dsp_create.restype = ctypes.c_void_p
                lib.nitrous_dsp_destroy.argtypes = [ctypes.c_void_p]
                lib.nitrous_dsp_destroy.restype = None
                lib.nitrous_dsp_reset.argtypes = [ctypes.c_void_p]
                lib.nitrous_dsp_reset.restype = None
                lib.nitrous_aec_feed_far_end.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                lib.nitrous_aec_feed_far_end.restype = ctypes.c_int
                lib.nitrous_aec_far_buffered.argtypes = [ctypes.c_void_p]
                lib.nitrous_aec_far_buffered.restype = ctypes.c_int
                lib.nitrous_aec_process_mic.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_int,
                    ctypes.POINTER(_AecMetricsC),
                ]
                lib.nitrous_aec_process_mic.restype = ctypes.c_int
                lib.nitrous_prosody_analyze.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_int,
                    ctypes.POINTER(_ProsodyC),
                ]
                lib.nitrous_prosody_analyze.restype = ctypes.c_int
                lib.nitrous_voiceprint_extract.argtypes = [
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_float),
                ]
                lib.nitrous_voiceprint_extract.restype = ctypes.c_int
                lib.nitrous_voiceprint_cosine.argtypes = [
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_int,
                ]
                lib.nitrous_voiceprint_cosine.restype = ctypes.c_float
                lib.nitrous_audio_qa.argtypes = [
                    ctypes.POINTER(ctypes.c_float),
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.POINTER(_QaC),
                ]
                lib.nitrous_audio_qa.restype = ctypes.c_int
                _LIB_HANDLE = lib
                _LIB_LOADED_PATH = str(p)
                _LIB_LOAD_ERR = ""
                return lib
            except Exception as exc:
                last_err = f"{p}: {exc}"
        _LIB_LOAD_ERR = last_err
        return None


def decode_wav_to_float32(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode RIFF WAV bytes into contiguous mono float32 [-1, 1] + sample_rate."""
    if not wav_bytes or len(wav_bytes) < 44:
        return np.zeros(0, dtype=np.float32), 16000
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch).mean(axis=1)
        return np.ascontiguousarray(arr, dtype=np.float32), int(sr)
    except Exception:
        return np.zeros(0, dtype=np.float32), 16000


def pcm16_to_float32(pcm16: bytes) -> np.ndarray:
    if not pcm16 or len(pcm16) < 2:
        return np.zeros(0, dtype=np.float32)
    n = (len(pcm16) // 2) * 2
    return np.ascontiguousarray(np.frombuffer(pcm16[:n], dtype="<i2").astype(np.float32) / 32768.0)


def float32_to_pcm16(arr: np.ndarray) -> bytes:
    if arr.size == 0:
        return b""
    clipped = np.clip(arr, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


# ---------------------------------------------------------------------------
# Pillar #1, #3, #6 — Native C DSP Wrapper (AEC + Prosody + Voiceprint + QA)
# ---------------------------------------------------------------------------


class NitrousDSP:
    """Per-session native C99/AVX2 DSP context (falls back safely if .so unavailable)."""

    def __init__(self, sample_rate: int = 16000, aec_taps: int = 512) -> None:
        self.sample_rate = int(sample_rate)
        self.aec_taps = int(aec_taps)
        self._lock = threading.Lock()
        self._lib = _load_nitrous_lib()
        self._ctx: int | None = None
        if self._lib is not None:
            self._ctx = self._lib.nitrous_dsp_create(self.sample_rate, self.aec_taps)
        self.backend = "c_native" if (self._lib is not None and self._ctx) else "numpy_fallback"
        self._frames_processed = 0
        self._echo_suppressed_frames = 0
        self._double_talk_frames = 0
        self._erle_ema_db = 0.0
        self._last_prosody: dict[str, Any] = {
            "f0_hz": 0.0,
            "f0_slope_hz_per_s": 0.0,
            "rms_db": -120.0,
            "zcr": 0.0,
            "speech_rate_sps": 0.0,
            "eot_prosody_score": 0.5,
            "voiced": False,
        }
        self._last_aec: dict[str, Any] = {
            "erle_db": 0.0,
            "far_rms": 0.0,
            "mic_in_rms": 0.0,
            "mic_out_rms": 0.0,
            "double_talk": False,
            "echo_suppressed": False,
            "far_active": False,
        }

    def close(self) -> None:
        with self._lock:
            if self._lib is not None and self._ctx:
                try:
                    self._lib.nitrous_dsp_destroy(self._ctx)
                except Exception:
                    pass
                self._ctx = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reset(self) -> None:
        with self._lock:
            if self._lib is not None and self._ctx:
                self._lib.nitrous_dsp_reset(self._ctx)

    def feed_far_end_wav(self, wav_bytes: bytes) -> int:
        """Feed outgoing Aither TTS / backchannel WAV into AEC far-end reference ring."""
        arr, sr = decode_wav_to_float32(wav_bytes)
        if arr.size == 0:
            return 0
        with self._lock:
            if self._lib is None or not self._ctx:
                return int(arr.size)
            ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            return int(self._lib.nitrous_aec_feed_far_end(self._ctx, ptr, int(arr.size), int(sr)))

    def feed_far_end_float(self, arr: np.ndarray, src_sample_rate: int = 16000) -> int:
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if arr.size == 0:
            return 0
        with self._lock:
            if self._lib is None or not self._ctx:
                return int(arr.size)
            ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            return int(self._lib.nitrous_aec_feed_far_end(self._ctx, ptr, int(arr.size), int(src_sample_rate)))

    def process_mic_pcm16(
        self,
        pcm16: bytes,
        *,
        enable_aec: bool = True,
        enable_prosody: bool = True,
    ) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
        """Run C NLMS AEC + double-talk + F0 prosody on one PCM16 frame (<0.4 ms)."""
        arr = pcm16_to_float32(pcm16)
        if arr.size == 0:
            return pcm16, dict(self._last_aec), dict(self._last_prosody)

        with self._lock:
            self._frames_processed += 1
            if self._lib is not None and self._ctx:
                n = int(arr.size)
                in_ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                if enable_aec:
                    out_arr = np.empty(n, dtype=np.float32)
                    out_ptr = out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                    mc = _AecMetricsC()
                    self._lib.nitrous_aec_process_mic(self._ctx, in_ptr, out_ptr, n, ctypes.byref(mc))
                    aec = {
                        "erle_db": round(float(mc.erle_db), 2),
                        "far_rms": round(float(mc.far_rms), 5),
                        "mic_in_rms": round(float(mc.mic_in_rms), 5),
                        "mic_out_rms": round(float(mc.mic_out_rms), 5),
                        "double_talk": bool(mc.double_talk),
                        "echo_suppressed": bool(mc.echo_suppressed),
                        "far_active": bool(mc.far_active),
                    }
                    if aec["echo_suppressed"]:
                        self._echo_suppressed_frames += 1
                    if aec["double_talk"]:
                        self._double_talk_frames += 1
                    if aec["erle_db"] > 0.0:
                        self._erle_ema_db = 0.8 * self._erle_ema_db + 0.2 * aec["erle_db"]
                    self._last_aec = aec
                    clean_arr = out_arr
                else:
                    clean_arr = arr
                    aec = dict(self._last_aec)

                if enable_prosody and n >= 64:
                    pc = _ProsodyC()
                    c_ptr = clean_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                    self._lib.nitrous_prosody_analyze(self._ctx, c_ptr, n, ctypes.byref(pc))
                    pros = {
                        "f0_hz": round(float(pc.f0_hz), 1),
                        "f0_slope_hz_per_s": round(float(pc.f0_slope_hz_per_s), 1),
                        "rms_db": round(float(pc.rms_db), 1),
                        "zcr": round(float(pc.zcr), 4),
                        "speech_rate_sps": round(float(pc.speech_rate_sps), 2),
                        "eot_prosody_score": round(float(pc.eot_prosody_score), 3),
                        "voiced": bool(pc.voiced),
                    }
                    self._last_prosody = pros
                else:
                    pros = dict(self._last_prosody)
                return float32_to_pcm16(clean_arr), aec, pros

            # Fallback (numpy only, minimal overhead)
            rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
            rms_db = round(20.0 * math.log10(max(rms, 1e-6)), 1)
            pros = dict(self._last_prosody, rms_db=rms_db, voiced=(rms > 0.01))
            self._last_prosody = pros
            return pcm16, dict(self._last_aec), pros

    def extract_voiceprint(self, pcm16: bytes) -> list[float] | None:
        arr = pcm16_to_float32(pcm16)
        if arr.size < 512:
            return None
        lib = self._lib or _load_nitrous_lib()
        if lib is not None:
            vec = (ctypes.c_float * NITROUS_VP_DIM)()
            ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            rc = lib.nitrous_voiceprint_extract(ptr, int(arr.size), int(self.sample_rate), vec)
            if rc > 0:
                return [round(float(vec[i]), 6) for i in range(NITROUS_VP_DIM)]
            return None
        return None

    @staticmethod
    def voiceprint_similarity(a: list[float], b: list[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        lib = _load_nitrous_lib()
        if lib is not None:
            n = len(a)
            va = (ctypes.c_float * n)(*a)
            vb = (ctypes.c_float * n)(*b)
            return round(float(lib.nitrous_voiceprint_cosine(va, vb, n)), 4)
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return round(max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b)) / (na * nb))), 4)

    def verify_wav_qa(self, wav_bytes: bytes, expected_text: str = "") -> dict[str, Any]:
        """Sub-millisecond C waveform QA + text stutter check."""
        arr, sr = decode_wav_to_float32(wav_bytes)
        if arr.size == 0:
            return {"ok": False, "reasons": ["empty_wav"], "duration_s": 0.0}
        lib = self._lib or _load_nitrous_lib()
        reasons: list[str] = []
        if lib is not None:
            qa = _QaC()
            ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            lib.nitrous_audio_qa(ptr, int(arr.size), int(sr), len(expected_text.strip()), ctypes.byref(qa))
            flags = int(qa.reason_flags)
            for bit, name in _QA_FLAG_NAMES.items():
                if flags & bit:
                    reasons.append(name)
            rep = detect_text_repetition(expected_text)
            if rep:
                reasons.append("text_repetition")
            return {
                "ok": (flags == 0) and (not rep),
                "reasons": reasons,
                "duration_s": round(float(qa.duration_s), 3),
                "rms_db": round(float(qa.rms_db), 1),
                "peak_abs": round(float(qa.peak_abs), 3),
                "clip_ratio": round(float(qa.clip_ratio), 5),
                "tail_rms_db": round(float(qa.tail_rms_db), 1),
                "ms_per_char": round(float(qa.ms_per_char), 1),
                "repetition": rep,
            }
        dur = float(arr.size) / float(max(sr, 1))
        return {"ok": dur >= 0.08, "reasons": [] if dur >= 0.08 else ["silent"], "duration_s": round(dur, 3)}

    def status(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "lib_path": _LIB_LOADED_PATH or None,
            "lib_error": _LIB_LOAD_ERR or None,
            "frames_processed": self._frames_processed,
            "echo_suppressed_frames": self._echo_suppressed_frames,
            "double_talk_frames": self._double_talk_frames,
            "erle_ema_db": round(self._erle_ema_db, 2),
            "last_aec": dict(self._last_aec),
            "last_prosody": dict(self._last_prosody),
        }


# ---------------------------------------------------------------------------
# Pillar #2 — Incremental O(1) Streaming Whisper Windowing & KV Prefix Tracker
# ---------------------------------------------------------------------------


class IncrementalRantTracker:
    """Locks stable prefix transcripts on long rants so Whisper only runs on a bounded tail
    (<=6s) and Bonsai's KV+DeltaNet slot can be pre-warmed incrementally mid-rant."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        max_tail_s: float = 6.0,
        overlap_s: float = 1.0,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.max_tail_samples = int(max_tail_s * sample_rate)
        self.overlap_samples = int(overlap_s * sample_rate)
        self.confirmed_segments: list[str] = []
        self.confirmed_sample_offset: int = 0
        self.tail_text: str = ""
        self._last_tail_words: list[str] = []
        self.kv_warmed_text: str = ""
        self.kv_warm_calls: int = 0
        self.kv_reused_tokens_total: int = 0

    def reset(self) -> None:
        self.confirmed_segments.clear()
        self.confirmed_sample_offset = 0
        self.tail_text = ""
        self._last_tail_words = []
        self.kv_warmed_text = ""

    def slice_tail_pcm16(self, full_utterance_pcm16: bytes) -> tuple[bytes, int]:
        """Return (tail_pcm16, byte_offset) bounded to the active unconfirmed window."""
        byte_off = max(0, self.confirmed_sample_offset * 2)
        if byte_off >= len(full_utterance_pcm16):
            return b"", len(full_utterance_pcm16)
        return full_utterance_pcm16[byte_off:], byte_off

    def update_tail_transcript(
        self,
        tail_transcript: str,
        total_samples: int,
        *,
        force_lock: bool = False,
    ) -> tuple[str, str]:
        """Update live tail transcript; returns (full_rant_text, newly_confirmed_chunk)."""
        clean = " ".join((tail_transcript or "").split()).strip()
        if not clean:
            return self.full_text(), ""

        words = clean.split()
        newly_confirmed = ""
        tail_samples = max(0, total_samples - self.confirmed_sample_offset)

        # Lock stable prefix when tail exceeds max_tail_s OR on micro-pause with enough audio
        should_lock = (
            (tail_samples >= self.max_tail_samples and len(words) >= 8)
            or (force_lock and tail_samples >= int(3.5 * self.sample_rate) and len(words) >= 5)
        )
        if should_lock:
            # Find longest common prefix with previous tick (or keep last 3 words as boundary overlap)
            lcp = 0
            for a, b in zip(self._last_tail_words, words):
                if a.lower().strip(".,!?") == b.lower().strip(".,!?"):
                    lcp += 1
                else:
                    break
            lock_n = max(lcp, len(words) - 3)
            lock_n = max(1, min(lock_n, len(words) - 2 if len(words) > 3 else len(words)))
            locked = " ".join(words[:lock_n]).strip()
            rem = " ".join(words[lock_n:]).strip()
            if locked:
                self.confirmed_segments.append(locked)
                newly_confirmed = locked
                # Advance sample offset keeping 1.0s overlap so words at the seam aren't clipped
                advance = max(0, tail_samples - self.overlap_samples)
                self.confirmed_sample_offset += advance
                self.tail_text = rem
                self._last_tail_words = rem.split() if rem else []
                return self.full_text(), newly_confirmed

        self.tail_text = clean
        self._last_tail_words = words
        return self.full_text(), ""

    def append_text_segment(self, text: str) -> str:
        clean = " ".join((text or "").split()).strip()
        if clean:
            self.confirmed_segments.append(clean)
        return self.full_text()

    def full_text(self) -> str:
        parts = list(self.confirmed_segments)
        if self.tail_text:
            parts.append(self.tail_text)
        return " ".join(p for p in parts if p).strip()

    def kv_warm_candidate(self) -> str:
        """Return confirmed rant text when >= 24 new chars exist since last KV pre-warm."""
        confirmed = " ".join(self.confirmed_segments).strip()
        if len(confirmed) >= len(self.kv_warmed_text) + 24:
            return confirmed
        return ""

    def mark_kv_warmed(self, text: str, reused_tokens: int = 0) -> None:
        self.kv_warmed_text = text
        self.kv_warm_calls += 1
        self.kv_reused_tokens_total += max(0, int(reused_tokens))

    def snapshot(self) -> dict[str, Any]:
        return {
            "confirmed_segments": list(self.confirmed_segments),
            "tail_text": self.tail_text,
            "kv_warm_calls": self.kv_warm_calls,
            "kv_reused_tokens_total": self.kv_reused_tokens_total,
        }

    def restore(self, snap: dict[str, Any]) -> None:
        self.confirmed_segments = [str(s) for s in (snap.get("confirmed_segments") or []) if str(s).strip()]
        self.tail_text = str(snap.get("tail_text") or "")
        self.confirmed_sample_offset = 0
        self._last_tail_words = self.tail_text.split() if self.tail_text else []


# ---------------------------------------------------------------------------
# Pillar #3 — Speaker Voiceprint Lock
# ---------------------------------------------------------------------------


class VoiceprintLock:
    """Locks active listening to the enrolled owner's voiceprint to ignore room chatter/TV."""

    def __init__(self, mode: str = "auto", threshold: float = 0.76) -> None:
        self.mode = mode if mode in ("off", "auto", "strict") else "auto"
        self.threshold = float(threshold)
        self.owner_vec: list[float] | None = None
        self.enroll_count: int = 0
        self.rejected_count: int = 0
        self.last_similarity: float = 1.0

    def set_mode(self, mode: str) -> None:
        if mode in ("off", "auto", "strict"):
            self.mode = mode

    def clear(self) -> None:
        self.owner_vec = None
        self.enroll_count = 0
        self.last_similarity = 1.0

    def enroll(self, vec: list[float]) -> bool:
        if not vec or len(vec) != NITROUS_VP_DIM:
            return False
        if self.owner_vec is None:
            self.owner_vec = list(vec)
        else:
            # Smooth EMA enrollment normalized back to unit sphere
            blended = [0.75 * a + 0.25 * b for a, b in zip(self.owner_vec, vec)]
            n = math.sqrt(sum(x * x for x in blended)) or 1.0
            self.owner_vec = [round(x / n, 6) for x in blended]
        self.enroll_count += 1
        return True

    def verify_or_enroll(self, vec: list[float] | None, *, duration_s: float = 1.0) -> dict[str, Any]:
        if self.mode == "off" or vec is None:
            return {"accepted": True, "similarity": 1.0, "enrolled": self.owner_vec is not None, "mode": self.mode}
        if self.owner_vec is None:
            if duration_s >= 0.8:
                self.enroll(vec)
            return {"accepted": True, "similarity": 1.0, "enrolled": self.owner_vec is not None, "mode": self.mode}
        sim = NitrousDSP.voiceprint_similarity(self.owner_vec, vec)
        self.last_similarity = sim
        accepted = sim >= self.threshold
        if accepted and duration_s >= 1.0:
            self.enroll(vec)
        elif not accepted:
            self.rejected_count += 1
            if self.mode == "auto":
                # In auto mode, tag low-similarity speech (don't silently drop owner with a cold)
                return {
                    "accepted": True,
                    "speaker_match": False,
                    "similarity": sim,
                    "enrolled": True,
                    "mode": self.mode,
                }
        return {
            "accepted": accepted,
            "speaker_match": accepted,
            "similarity": sim,
            "enrolled": True,
            "mode": self.mode,
        }

    def status(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "threshold": self.threshold,
            "enrolled": self.owner_vec is not None,
            "enroll_count": self.enroll_count,
            "rejected_count": self.rejected_count,
            "last_similarity": round(self.last_similarity, 4),
        }


# ---------------------------------------------------------------------------
# Pillar #4 — Plane-1 Speculative Probe & Reversibility Tier Planner
# ---------------------------------------------------------------------------

_TIER0_PROBE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("fleet_health", re.compile(r"\b(fleet|spark|5090|workstation|nodes?|mesh|servers?|healthy|status)\b", re.I)),
    ("omni_status", re.compile(r"\b(awzeal|nitrous|omni|mmproj|vram|gpu|chatterbox|whisper|voice)\b", re.I)),
    ("git_status", re.compile(r"\b(git|branch|commit|diff|repo|uncommitted|changes|pr|pull request)\b", re.I)),
    ("disk_memory", re.compile(r"\b(disk|ram|memory|storage|space|full|swap|oom)\b", re.I)),
    ("service_status", re.compile(r"\b(service|systemd|container|podman|down|crashed|502|503|error|broken|logs?)\b", re.I)),
]

_TIER1_STAGE_RE = re.compile(
    r"\b(fix|patch|edit|refactor|update|wire|test|pytest|build|compile|benchmark|check)\b",
    re.I,
)

_TIER2_IRREVERSIBLE_RE = re.compile(
    r"\b(deploy|publish|release|push\s+to|force\s+push|delete|drop\s+table|rm\s+-rf|send\s+(email|tweet|post|message)|spend|buy|charge)\b",
    re.I,
)


class SpeculativeProbePlanner:
    """Plane-1 pure planner: maps mid-rant text into Tier-0 read-only probes, Tier-1 staged
    previews, and Tier-2 approval-gated actions. Executes NOTHING inside awzeal-core."""

    def __init__(self) -> None:
        self._emitted_probes: set[str] = set()

    def reset_turn(self) -> None:
        self._emitted_probes.clear()

    def plan(self, text: str) -> dict[str, Any]:
        clean = (text or "").strip()
        if not clean:
            return {"tier": 0, "probes": [], "new_probes": [], "requires_approval": False, "irreversible_verbs": []}

        probes: list[str] = []
        for name, pat in _TIER0_PROBE_PATTERNS:
            if pat.search(clean):
                probes.append(name)

        new_probes = [p for p in probes if p not in self._emitted_probes]
        for p in new_probes:
            self._emitted_probes.add(p)

        irrev = [m.group(0).lower() for m in _TIER2_IRREVERSIBLE_RE.finditer(clean)]
        has_t1 = bool(_TIER1_STAGE_RE.search(clean))
        tier = 2 if irrev else (1 if has_t1 else 0)
        return {
            "tier": tier,
            "probes": probes,
            "new_probes": new_probes,
            "requires_approval": bool(irrev),
            "irreversible_verbs": sorted(set(irrev)),
        }


# ---------------------------------------------------------------------------
# Pillar #5 — Episodic Visual Memory Ring + Explicit Privacy Shutter
# ---------------------------------------------------------------------------


class EpisodicVisionMemory:
    """Rolling 5-minute episodic visual timeline + explicit screen/webcam privacy shutter."""

    def __init__(self, *, max_entries: int = 24, ttl_s: float = 300.0) -> None:
        self.max_entries = int(max_entries)
        self.ttl_s = float(ttl_s)
        self._lock = threading.Lock()
        self._shutter: dict[str, bool] = {"screen": True, "webcam": True}
        self._entries: deque[dict[str, Any]] = deque(maxlen=self.max_entries)
        self._last_sig: dict[str, bytes] = {}
        self._last_entry_ts: dict[str, float] = {}

    def set_shutter(self, *, screen: bool | None = None, webcam: bool | None = None) -> dict[str, bool]:
        with self._lock:
            if screen is not None:
                self._shutter["screen"] = bool(screen)
            if webcam is not None:
                self._shutter["webcam"] = bool(webcam)
            return dict(self._shutter)

    def is_open(self, channel: str) -> bool:
        with self._lock:
            return bool(self._shutter.get(channel, True))

    def shutter_state(self) -> dict[str, bool]:
        with self._lock:
            return dict(self._shutter)

    def record_frame_event(
        self,
        channel: str,
        jpeg_bytes: bytes,
        *,
        summary: str = "",
        min_interval_s: float = 3.0,
    ) -> dict[str, Any] | None:
        """Record a timestamped episodic entry when a channel's frame meaningfully changes."""
        now = time.time()
        # Fast coarse spatial/byte signature for change detection
        step = max(1, len(jpeg_bytes) // 128)
        sig = jpeg_bytes[::step][:128]
        with self._lock:
            if not self._shutter.get(channel, True):
                return None
            prev = self._last_sig.get(channel)
            delta_pct = 100.0
            if prev is not None and len(prev) == len(sig) and len(sig) > 0:
                diff = sum(1 for a, b in zip(prev, sig) if abs(a - b) > 12)
                delta_pct = (100.0 * diff) / len(sig)
            if prev is not None and delta_pct < 8.0 and not summary:
                return None
            if (now - self._last_entry_ts.get(channel, 0.0)) < min_interval_s and not summary:
                return None
            self._last_sig[channel] = sig
            self._last_entry_ts[channel] = now
            ts_str = time.strftime("%H:%M:%S", time.localtime(now))
            entry = {
                "ts": now,
                "time": ts_str,
                "channel": channel,
                "bytes": len(jpeg_bytes),
                "delta_pct": round(delta_pct, 1),
                "summary": summary.strip() or f"visual change ({delta_pct:.0f}% delta, {len(jpeg_bytes)//1024}KB)",
            }
            self._entries.append(entry)
            self._prune_locked(now)
            return dict(entry)

    def _prune_locked(self, now: float) -> None:
        cutoff = now - self.ttl_s
        while self._entries and float(self._entries[0].get("ts", 0.0)) < cutoff:
            self._entries.popleft()

    def recent_entries(self, limit: int = 8) -> list[dict[str, Any]]:
        now = time.time()
        with self._lock:
            self._prune_locked(now)
            return list(self._entries)[-limit:]

    def format_context_block(self, limit: int = 8) -> str:
        items = self.recent_entries(limit=limit)
        if not items:
            return ""
        lines = ["[EPISODIC VISUAL MEMORY (last 5m)]:"]
        for it in items:
            lines.append(f"- [{it['time']} {str(it['channel']).upper()}] {it['summary']}")
        return "\n".join(lines)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "shutter": dict(self._shutter),
                "entries": list(self._entries),
            }

    def restore(self, snap: dict[str, Any]) -> None:
        with self._lock:
            sh = snap.get("shutter")
            if isinstance(sh, dict):
                if "screen" in sh:
                    self._shutter["screen"] = bool(sh["screen"])
                if "webcam" in sh:
                    self._shutter["webcam"] = bool(sh["webcam"])
            self._entries.clear()
            for e in (snap.get("entries") or [])[-self.max_entries :]:
                if isinstance(e, dict):
                    self._entries.append(dict(e))


# ---------------------------------------------------------------------------
# Pillar #6 — Repetition Guard & Plane-2 Truth-Grounding Gate
# ---------------------------------------------------------------------------

_COMPLETION_CLAIM_RE = re.compile(
    r"\b(it'?s\s+(live|deployed|pushed|fixed|restarted|done)|already\s+(deployed|pushed|fixed|restarted)|successfully\s+(deployed|pushed|fixed|restarted|published)|all\s+done)\b",
    re.I,
)


def detect_text_repetition(text: str) -> str:
    """Detect duplicated 3+ word loops or stuttered phrases before speaking."""
    words = re.findall(r"[a-z0-9']+", (text or "").lower())
    if len(words) < 6:
        return ""
    for n in (5, 4, 3):
        seen: dict[tuple[str, ...], int] = {}
        for i in range(len(words) - n + 1):
            gram = tuple(words[i : i + n])
            prev = seen.get(gram)
            if prev is not None and (i - prev) <= n + 2:
                return " ".join(gram)
            seen[gram] = i
    return ""


class TruthGroundingGate:
    """Prevents Aither from speaking unverified 'deployed/fixed/done' claims while Plane-2
    actions are still pending or returned ok=False."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._actions: dict[str, dict[str, Any]] = {}
        self.triggered_count: int = 0

    def update_action(self, action_id: str, *, status: str, ok: bool | None = None, summary: str = "") -> None:
        aid = str(action_id or "default")
        with self._lock:
            self._actions[aid] = {
                "status": str(status),
                "ok": ok,
                "summary": summary,
                "ts": time.monotonic(),
            }

    def clear_old(self, max_age_s: float = 120.0) -> None:
        now = time.monotonic()
        with self._lock:
            stale = [k for k, v in self._actions.items() if (now - float(v.get("ts", 0.0))) > max_age_s]
            for k in stale:
                self._actions.pop(k, None)

    def gate_spoken_text(self, text: str) -> tuple[str, dict[str, Any]]:
        clean = (text or "").strip()
        if not clean:
            return clean, {"triggered": False}
        self.clear_old()
        with self._lock:
            pending = [k for k, v in self._actions.items() if v.get("status") == "pending"]
            failed = [k for k, v in self._actions.items() if v.get("ok") is False or v.get("status") == "failed"]
        if not (pending or failed):
            return clean, {"triggered": False}
        if not _COMPLETION_CLAIM_RE.search(clean):
            return clean, {"triggered": False}

        self.triggered_count += 1
        if failed:
            rewritten = _COMPLETION_CLAIM_RE.sub("not confirmed yet — one check failed", clean)
            return rewritten, {"triggered": True, "reason": "plane2_action_failed", "failed": failed}
        rewritten = _COMPLETION_CLAIM_RE.sub("still running — I'll confirm as soon as it lands", clean)
        return rewritten, {"triggered": True, "reason": "plane2_action_pending", "pending": pending}

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "tracked_actions": len(self._actions),
                "triggered_count": self.triggered_count,
            }


# ---------------------------------------------------------------------------
# Pillar #7 — Resumable Session Continuity Store
# ---------------------------------------------------------------------------


class NitrousSessionStore:
    """In-RAM resumable session snapshots for seamless LAN / Tailscale / cellular / watch roaming."""

    def __init__(self, *, max_sessions: int = 64, ttl_s: float = 600.0) -> None:
        self.max_sessions = int(max_sessions)
        self.ttl_s = float(ttl_s)
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}
        self.resume_hits: int = 0
        self.resume_misses: int = 0

    def register(self, session_id: str) -> str:
        tok = secrets.token_urlsafe(18)
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            self._sessions[session_id] = {
                "resume_token": tok,
                "updated_at": now,
                "state": {},
            }
            self._trim_locked()
        return tok

    def save(self, session_id: str, resume_token: str, state: dict[str, Any]) -> None:
        now = time.monotonic()
        with self._lock:
            rec = self._sessions.get(session_id)
            if rec is None:
                self._sessions[session_id] = {
                    "resume_token": resume_token,
                    "updated_at": now,
                    "state": dict(state),
                }
            else:
                rec["updated_at"] = now
                rec["state"] = dict(state)
            self._trim_locked()

    def resume(self, session_id: str, resume_token: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            rec = self._sessions.get(session_id)
            if rec is None:
                self.resume_misses += 1
                return None
            expected = str(rec.get("resume_token") or "")
            if not expected or not hmac.compare_digest(expected, str(resume_token or "")):
                self.resume_misses += 1
                return None
            rec["updated_at"] = now
            self.resume_hits += 1
            return dict(rec.get("state") or {})

    def _prune_locked(self, now: float) -> None:
        cutoff = now - self.ttl_s
        dead = [k for k, v in self._sessions.items() if float(v.get("updated_at", 0.0)) < cutoff]
        for k in dead:
            self._sessions.pop(k, None)

    def _trim_locked(self) -> None:
        while len(self._sessions) > self.max_sessions:
            oldest = min(self._sessions.items(), key=lambda kv: float(kv[1].get("updated_at", 0.0)))[0]
            self._sessions.pop(oldest, None)

    def status(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            return {
                "stored_sessions": len(self._sessions),
                "ttl_s": self.ttl_s,
                "resume_hits": self.resume_hits,
                "resume_misses": self.resume_misses,
            }


_GLOBAL_NITROUS_SESSIONS = NitrousSessionStore()


# ---------------------------------------------------------------------------
# Pillar #8 — Ambient Context Arbitration & Brier Turn Calibration
# ---------------------------------------------------------------------------


class AmbientArbiter:
    """Controls audible vs haptic backchannels & reply speech based on social/ambient context."""

    def __init__(self, mode: str = "open") -> None:
        self.mode = mode if mode in AMBIENT_MODES else "open"

    def set_mode(self, mode: str) -> str:
        if mode in AMBIENT_MODES:
            self.mode = mode
        return self.mode

    def route_backchannel(self, *, actionable: bool = False) -> dict[str, Any]:
        if self.mode in ("public", "meeting", "quiet_hours"):
            return {
                "speak_audio": False,
                "emit_haptic": True,
                "haptic_pattern": "acting" if actionable else "heard",
                "gain_scale": 0.0,
            }
        if self.mode == "driving":
            return {
                "speak_audio": True,
                "emit_haptic": True,
                "haptic_pattern": "acting" if actionable else "heard",
                "gain_scale": 1.0,
            }
        return {
            "speak_audio": True,
            "emit_haptic": True,
            "haptic_pattern": "acting" if actionable else "heard",
            "gain_scale": 0.85 if self.mode == "headphones" else 0.72,
        }

    def route_reply(self) -> dict[str, Any]:
        if self.mode == "meeting":
            return {"speak_audio": False, "emit_haptic": True, "haptic_pattern": "confirm"}
        if self.mode == "quiet_hours":
            return {"speak_audio": True, "emit_haptic": True, "haptic_pattern": "heard", "gain_scale": 0.55}
        return {"speak_audio": True, "emit_haptic": False, "haptic_pattern": "", "gain_scale": 1.0}

    def status(self) -> dict[str, Any]:
        return {"mode": self.mode, "supported_modes": list(AMBIENT_MODES)}


class BrierTurnCalibrator:
    """Online Brier-score calibrator for COMMIT/HOLD end-of-turn decisions.

    Tracks whether the user immediately barged in within `premature_window_s` after Aither
    committed:
      - Premature commit (barge-in <= 1.5s) -> y = 0.0 -> widens silence hangover (+120 ms)
      - Clean commit (no quick barge-in)    -> y = 1.0 -> tightens silence hangover (-35 ms)
    """

    def __init__(self, *, premature_window_s: float = 1.5, max_history: int = 64) -> None:
        self.premature_window_s = float(premature_window_s)
        self._scores: deque[tuple[float, float]] = deque(maxlen=max_history)
        self._last_commit_ts: float = 0.0
        self._last_commit_prob: float = 0.7
        self._last_commit_resolved: bool = True
        self.hangover_delta_ms: int = 0
        self.eot_threshold: float = 0.58
        self.premature_commits: int = 0
        self.clean_commits: int = 0

    def on_commit(self, eot_prob: float) -> None:
        # Resolve previous commit as clean if no quick barge-in occurred
        if not self._last_commit_resolved:
            self._resolve(1.0)
        self._last_commit_ts = time.monotonic()
        self._last_commit_prob = max(0.01, min(0.99, float(eot_prob)))
        self._last_commit_resolved = False

    def on_user_speech_start(self) -> bool:
        """Call when user starts speaking; returns True if this was a premature-commit barge-in."""
        if self._last_commit_resolved:
            return False
        dt = time.monotonic() - self._last_commit_ts
        if dt <= self.premature_window_s:
            self._resolve(0.0)
            return True
        self._resolve(1.0)
        return False

    def on_turn_settled(self) -> None:
        if not self._last_commit_resolved and (time.monotonic() - self._last_commit_ts) > self.premature_window_s:
            self._resolve(1.0)

    def _resolve(self, outcome: float) -> None:
        self._last_commit_resolved = True
        p = self._last_commit_prob
        self._scores.append((p, outcome))
        if outcome < 0.5:
            self.premature_commits += 1
            self.hangover_delta_ms = min(650, self.hangover_delta_ms + 120)
            self.eot_threshold = min(0.82, round(self.eot_threshold + 0.04, 3))
        else:
            self.clean_commits += 1
            self.hangover_delta_ms = max(-200, self.hangover_delta_ms - 35)
            self.eot_threshold = max(0.45, round(self.eot_threshold - 0.01, 3))

    def brier_score(self) -> float | None:
        if not self._scores:
            return None
        return round(sum((p - y) ** 2 for p, y in self._scores) / len(self._scores), 4)

    def status(self) -> dict[str, Any]:
        return {
            "brier_score": self.brier_score(),
            "samples": len(self._scores),
            "premature_commits": self.premature_commits,
            "clean_commits": self.clean_commits,
            "hangover_delta_ms": self.hangover_delta_ms,
            "eot_threshold": self.eot_threshold,
        }


def compute_fused_eot_probability(
    *,
    text_decision: str,
    prosody_eot: float,
    pause_ms: float,
    hangover_ms: float,
    actionable: bool,
) -> float:
    """Fuse syntactic turn decision + C F0 prosody score + pause ratio into calibrated EOT [0..1]."""
    base = 0.78 if text_decision == "COMMIT" else (0.48 if text_decision == "BACKCHANNEL" else 0.22)
    pause_ratio = max(0.0, min(1.5, pause_ms / max(float(hangover_ms), 250.0)))
    score = 0.45 * base + 0.35 * max(0.0, min(1.0, float(prosody_eot))) + 0.20 * min(1.0, pause_ratio)
    if actionable and pause_ratio >= 0.65:
        score += 0.08
    return round(max(0.02, min(0.98, score)), 3)


def nitrous_global_status() -> dict[str, Any]:
    lib = _load_nitrous_lib()
    return {
        "ok": True,
        "engine": "awzeal-nitrous",
        "version": NITROUS_VERSION,
        "dsp_backend": "c_native" if lib is not None else "numpy_fallback",
        "dsp_lib_path": _LIB_LOADED_PATH or None,
        "dsp_lib_error": _LIB_LOAD_ERR or None,
        "pillars": [
            "1_c_nlms_aec_double_talk",
            "2_incremental_whisper_kv_prefix",
            "3_prosodic_f0_voiceprint_lock",
            "4_speculative_plane2_probe_planner",
            "5_episodic_vision_ring_shutter",
            "6_waveform_qa_truth_grounding",
            "7_resumable_session_continuity",
            "8_ambient_haptic_brier_calibration",
        ],
        "sessions": _GLOBAL_NITROUS_SESSIONS.status(),
    }
