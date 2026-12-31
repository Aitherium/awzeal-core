#!/usr/bin/env python3
"""awzeal-serve — OpenAI-compatible shadow HTTP server over libawzeal_bonsai.so.

Serves Ternary Bonsai 2 (4B PTQ1_0) and Bonsai 2.5 (27B PQ2_0) directly from our
freestanding C/SIMD engine (`bonsai.c`, zero llama.cpp runtime, 241/241 kernel
parity PASS) with OpenAI /v1/models, /v1/chat/completions (blocking + SSE),
/health, and /props endpoints for MicroScheduler shadow-lane soak testing.

Usage:
    python3.11 /opt/awzeal/awzeal_serve.py \
        --model /models/Ternary-Bonsai-2-4B-PTQ1_0.gguf \
        --alias bonsai-2-4b-awzeal --port 8093 --ctx 4096 --threads 8
"""
from __future__ import annotations

import argparse
import array
import base64
import codecs
import collections
import contextlib
import ctypes
from dataclasses import dataclass
import errno
import hashlib
import hmac
import inspect
import io
import ipaddress
import json
import math
import mmap
import os
import queue
import random
import re
import secrets
import select
import socket
import ssl
import stat
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

_PYDEPS_DIR = str(Path(__file__).resolve().parent / "pydeps")
if os.path.isdir(_PYDEPS_DIR) and _PYDEPS_DIR not in sys.path:
    sys.path.insert(0, _PYDEPS_DIR)

from awzeal_plane import (
    AUDIO_LANE_NAMES,
    AwzealControlPlane,
    EMBED_LANE_NAMES,
    EMBED_LANE_P0,
    EMBED_LANE_P1,
    PrioritySpec,
    parse_request_priority,
    resolve_audio_lane,
    resolve_embed_lane,
)
from awzeal_embed_engine import (
    DEFAULT_CLARIFY_MAX_DISTANCE,
    DEFAULT_SLAB_DIR,
    EMBED_COMPAT_ALIASES,
    EMBED_PRIMARY_MODEL,
    OmniEmbedEngine,
)


class GpuLeaseRefusedError(RuntimeError):
    """Raised when MicroScheduler /gpu/lease/acquire refuses VRAM (HTTP 409)."""


@contextlib.contextmanager
def _plane1_gpu_lease(vram_mb: int, job_ref: str, job_kind: str = "image"):
    """Acquire a real RTX 5090 VRAM lease from MicroScheduler (/gpu/lease/acquire)
    before loading heavy Plane-1 TRT engines (Gemma-2-2B 8.8 GiB, SANA 3.4 GiB,
    ACE-Step 8.7 GiB) so idle GPU units are displaced instead of spilling over PCIe."""
    if vram_mb <= 0 or os.environ.get("AWZEAL_DISABLE_GPU_LEASE", "0") == "1":
        yield None
        return
    base_urls = []
    env_url = os.environ.get("AWZEAL_GPU_LEASE_URL", "").strip()
    if env_url:
        base_urls.append(env_url.rstrip("/"))
    # Optional external GPU-lease broker: only used when AWZEAL_GPU_LEASE_URL is set.
    if not base_urls:
        yield None
        return
    verify_env = os.environ.get("AWZEAL_VERIFY_TLS", "").strip().lower()
    if verify_env in ("0", "false", "no", "off"):
        ctx = ssl._create_unverified_context()
    else:
        parsed_first = urllib.parse.urlparse(base_urls[0])
        host_first = (parsed_first.hostname or "").strip().lower()
        if host_first in ("127.0.0.1", "localhost", "::1") and verify_env not in ("1", "true", "yes", "on"):
            ctx = ssl._create_unverified_context()
        else:
            ctx = ssl.create_default_context()
    payload = json.dumps({
        "class": "interactive_media",
        "vram_mb": int(vram_mb),
        "host_pref": "local-5090",
        "ttl_s": 180,
        "job_ref": str(job_ref),
        "job_kind": str(job_kind),
        "wait_s": 12.0,
        "give_up_s": 18.0,
    }).encode("utf-8")
    headers = {"Content-Type": "application/json", "X-Caller-Type": "platform"}
    internal_key = os.environ.get("AWZEAL_GPU_LEASE_KEY", "").strip()
    if internal_key:
        headers["X-Internal-Key"] = internal_key
    token = None
    active_base = None
    for base in base_urls:
        try:
            req = urllib.request.Request(
                f"{base}/gpu/lease/acquire",
                data=payload,
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, context=ctx, timeout=22.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace") or "{}")
                token = data.get("token")
                active_base = base
                print(
                    f"[awzeal-lease] GRANTED token={token} job={job_ref} vram_mb={vram_mb} "
                    f"actions={len(data.get('actions_taken') or [])}",
                    flush=True,
                )
                break
        except urllib.error.HTTPError as http_err:
            body = ""
            try:
                body = http_err.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            if http_err.code == 409:
                print(f"[awzeal-lease] REFUSED 409 job={job_ref} vram_mb={vram_mb}: {body}", flush=True)
                raise GpuLeaseRefusedError(f"GPU VRAM arbitration refused ({job_ref}, need {vram_mb} MiB): {body}")
            print(f"[awzeal-lease] HTTP {http_err.code} from {base}: {body}", flush=True)
            continue
        except Exception as exc:
            print(f"[awzeal-lease] unreachable {base}: {exc}", flush=True)
            continue
    outcome = "done"
    try:
        yield token
    except Exception:
        outcome = "error"
        raise
    finally:
        if token and active_base:
            try:
                rel_req = urllib.request.Request(
                    f"{active_base}/gpu/lease/release",
                    data=json.dumps({"token": token, "outcome": outcome}).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(rel_req, context=ctx, timeout=8.0) as r:
                    r.read()
                print(f"[awzeal-lease] RELEASED token={token} job={job_ref} outcome={outcome}", flush=True)
            except Exception as rel_exc:
                print(f"[awzeal-lease] release failed token={token}: {rel_exc}", flush=True)


# --- CUDA device-fault watchdog (2026-12-02) -------------------------------
# A kernel fault inside a captured graph (seen: batch_step rc=-2 on the B=4
# bucket) poisons the CUDA context: every later stream sync fails, so every
# request returns slot_prefill rc=-4 forever while /health still says ok.
# CUDA cannot recover a sticky context in-process, so after N consecutive
# device faults with no success in between, exit and let systemd
# (Restart=always) relaunch on a fresh context. rc=-1 is an argument check,
# not a device fault, and is ignored.
_CUDA_FAULT_LIMIT = max(1, int(os.environ.get("AWZEAL_CUDA_FAULT_LIMIT", "1")))
_cuda_fault_lock = threading.Lock()
_cuda_fault_streak = 0
_cuda_poisoned_reason: str | None = None
_AUDIO_CUDA_FAULT_RE = re.compile(
    r"\b(awzeal_(?:t3|s3gen|kokoro|phoneme|whisper)_[a-z0-9_]+)\s+failed\s+rc=(-?\d+)"
)


def _cuda_health_state() -> tuple[int, str | None]:
    with _cuda_fault_lock:
        return _cuda_fault_streak, _cuda_poisoned_reason


def _note_cuda_rc(
    where: str,
    rc: int,
    *,
    sticky: bool = False,
    allow_minus1: bool = False,
) -> None:
    global _cuda_fault_streak, _cuda_poisoned_reason
    with _cuda_fault_lock:
        if rc == 0:
            if _cuda_poisoned_reason is None:
                _cuda_fault_streak = 0
            return
        if rc == -1 and not allow_minus1:
            return
        _cuda_fault_streak += 1
        if _cuda_poisoned_reason is None:
            _cuda_poisoned_reason = f"{where} rc={rc}"
        streak = _cuda_fault_streak
        should_exit = bool(sticky or streak >= _CUDA_FAULT_LIMIT)
    sys.stderr.write(
        f"[awzeal-serve] CUDA device fault {where} rc={rc} "
        f"streak={streak}/{_CUDA_FAULT_LIMIT} sticky={sticky}\n"
    )
    sys.stderr.flush()
    if should_exit:
        sys.stderr.write(
            "[awzeal-serve] FATAL: CUDA context poisoned; exiting so systemd "
            "restarts on a fresh context\n"
        )
        sys.stderr.flush()
        os._exit(75)


def _maybe_note_audio_cuda_fault(where: str, exc: Exception) -> None:
    if type(exc).__name__ == "ChatterboxInsufficientVRAMError":
        return
    msg = str(exc)
    m = _AUDIO_CUDA_FAULT_RE.search(msg)
    if not m:
        return
    fn = m.group(1)
    rc = int(m.group(2))
    is_load = fn.endswith("_load")
    sticky = False
    if is_load and rc <= -1:
        sticky = True
    elif fn in ("awzeal_t3_generate", "awzeal_t3_prefill_logits") and rc <= -5:
        sticky = True
    elif fn == "awzeal_s3gen_infer_dev" and rc <= -4 and rc != -10:
        sticky = True
    elif fn in ("awzeal_s3gen_copy_pcm24k", "awzeal_kokoro_copy_24k") and rc <= -3:
        sticky = True
    elif fn == "awzeal_kokoro_synth_dev" and rc <= -4:
        sticky = True
    elif fn in ("awzeal_phoneme_infer_ids", "awzeal_phoneme_infer_ids_dev") and rc <= -3:
        sticky = True
    elif fn in ("awzeal_whisper_encode", "awzeal_whisper_decode_step") and rc <= -2:
        sticky = True
    if sticky:
        _note_cuda_rc(f"{where}:{fn}", rc, sticky=True, allow_minus1=is_load)

_MAX_IMAGE_BYTES = 20 * 1024 * 1024
_IMAGE_HTTP_TIMEOUT_S = 10.0
_MAX_AUDIO_BYTES = 50 * 1024 * 1024

WHISPER_PRIMARY_MODEL = "whisper-large-v3-turbo"
WHISPER_COMPAT_ALIASES = (
    "whisper-large-v3-turbo",
    "whisper-1",
    "aither-whisper-v3-turbo",
    "aither-stt",
)
PHONEME_PRIMARY_MODEL = "wav2vec2-lv-60-espeak-cv-ft"
KOKORO_PRIMARY_MODEL = "kokoro-82m"
KOKORO_COMPAT_ALIASES = (
    "kokoro",
    "kokoro-82m",
    "kokoro-v1.0",
    "aither-kokoro-tts",
)
CHATTERBOX_PRIMARY_MODEL = "chatterbox-turbo"
CHATTERBOX_COMPAT_ALIASES = (
    "chatterbox-turbo",
    "chatterbox",
    "aither-chatterbox-turbo",
)
TTS_GENERIC_ALIASES = (
    "",
    "tts-1",
    "tts-1-hd",
    "aither-tts",
)
DEFAULT_WHISPER_LIB = "/opt/awzeal/out-bonsai/libawzeal_whisper.so"
DEFAULT_PHONEME_LIB = "/opt/awzeal/out-bonsai/libawzeal_phoneme.so"
DEFAULT_KOKORO_LIB = "/opt/awzeal/out-bonsai/libawzeal_kokoro.so"
DEFAULT_CHATTERBOX_T3_LIB = "/opt/awzeal/out-bonsai/libawzeal_chatterbox_t3.so"
DEFAULT_CHATTERBOX_S3GEN_LIB = "/opt/awzeal/out-bonsai/libawzeal_chatterbox_s3gen.so"
DEFAULT_SANA_LIB = "/opt/awzeal/out-bonsai/libawzeal_sana.so"
SANA_PRIMARY_MODEL = "sana-sprint-0.6b"
DEFAULT_ACESTEP_LIB = "/opt/awzeal/out-bonsai/libawzeal_acestep.so"
ACESTEP_PRIMARY_MODEL = "acestep-v15-turbo"
_KOKORO_VOICE_PREFIX_RE = re.compile(r"^[abefhijpz][fm]_[a-z0-9_.*+-]+$", re.IGNORECASE)
_KNOWN_CHATTERBOX_VOICES = frozenset({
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
    "ren",
})
_VALID_EAR_QA_MODES = frozenset({"off", "async_audit", "gate_reroll"})


def _parse_multipart_form_data(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, bytes]]:
    """Parse HTTP multipart/form-data (delegates to awzeal_audio_engine when available, pure-stdlib fallback)."""
    try:
        from awzeal_audio_engine import parse_multipart_form_data as _mod_parse
        return _mod_parse(content_type, body)
    except ImportError:
        pass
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


class _AwzealBatchSampleCtrl(ctypes.Structure):
    """Exact ABI match for C AwzealBatchSampleCtrl in awzeal_gpu_fwd.cu (8,512 bytes, zero padding)."""
    _fields_ = [
        ("seed", ctypes.c_uint64 * 8),
        ("temperature", ctypes.c_float * 8),
        ("top_k", ctypes.c_int32 * 8),
        ("top_p", ctypes.c_float * 8),
        ("min_p", ctypes.c_float * 8),
        ("repeat_penalty", ctypes.c_float * 8),
        ("presence_penalty", ctypes.c_float * 8),
        ("n_recent", ctypes.c_uint32 * 8),
        ("do_sample", ctypes.c_uint32 * 8),
        ("recent_ids", (ctypes.c_int32 * 256) * 8),
    ]


def _decode_audio_base64(raw_b64: Any) -> bytes:
    """Decode base64 audio payload (supports optional data: URI prefix)."""
    if not isinstance(raw_b64, str) or not raw_b64.strip():
        raise ValueError("audio_base64 is required and must be a non-empty base64 string")
    s = raw_b64.strip()
    if s.startswith("data:"):
        if "," not in s:
            raise ValueError("malformed data: audio URL")
        s = s.split(",", 1)[1].strip()
    try:
        data = base64.b64decode(s, validate=True)
    except Exception as exc:
        raise ValueError(f"audio_base64 is not valid base64: {exc}") from exc
    if not data:
        raise ValueError("decoded audio payload is empty")
    if len(data) > _MAX_AUDIO_BYTES:
        raise ValueError(f"audio payload exceeds {_MAX_AUDIO_BYTES // (1024 * 1024)} MiB limit")
    return data


def _whisper_engine_available(w_eng: Any) -> bool:
    if w_eng is None:
        return False
    if bool(getattr(w_eng, "ready", False)) or bool(getattr(w_eng, "configured", False)):
        return True
    if hasattr(w_eng, "status"):
        try:
            st = w_eng.status() or {}
            return bool(st.get("ready") or st.get("configured"))
        except Exception:
            return False
    return False


def _phoneme_engine_available(p_eng: Any) -> bool:
    if p_eng is None:
        return False
    if bool(getattr(p_eng, "ready", False)) or bool(getattr(p_eng, "loaded", False)) or bool(getattr(p_eng, "configured", False)):
        return True
    if hasattr(p_eng, "status"):
        try:
            st = p_eng.status() or {}
            return bool(st.get("ready") or st.get("loaded") or st.get("configured"))
        except Exception:
            return False
    return False


def _kokoro_engine_available(k_eng: Any) -> bool:
    return _phoneme_engine_available(k_eng)


def _chatterbox_engine_available(c_eng: Any) -> bool:
    return _phoneme_engine_available(c_eng)


def _list_tts_voices(tts_eng: Any) -> list[str]:
    if tts_eng is None:
        return []
    if hasattr(tts_eng, "list_voices"):
        try:
            res = tts_eng.list_voices()
            if isinstance(res, (list, tuple)):
                return [str(v) for v in res if str(v).strip()]
        except Exception:
            return []
    return []


def _resolve_tts_route(
    model_str: str,
    voice_str: str,
    k_eng: Any,
    c_eng: Any,
) -> tuple[str, str]:
    """Resolve (backend_key, bare_voice_id) -> ('kokoro'|'chatterbox', voice_id)."""
    v_raw = (voice_str or "").strip()
    v_low = v_raw.lower()
    m_low = (model_str or "").strip().lower()

    # 1. Explicit voice prefix always wins
    if v_low.startswith("kokoro:"):
        vid = v_raw[len("kokoro:"):].strip() or "af_heart"
        return "kokoro", vid
    if v_low.startswith("chatterbox:"):
        vid = v_raw[len("chatterbox:"):].strip() or "aither"
        return "chatterbox", vid

    # 2. Explicit model identifier
    if m_low in KOKORO_COMPAT_ALIASES or m_low.startswith("kokoro"):
        return "kokoro", v_raw or "af_heart"
    if m_low in CHATTERBOX_COMPAT_ALIASES or m_low.startswith("chatterbox"):
        return "chatterbox", v_raw or "aither"

    if m_low and m_low not in TTS_GENERIC_ALIASES:
        raise ValueError(
            f"Unsupported TTS model {model_str!r}; expected one of "
            f"{list(KOKORO_COMPAT_ALIASES + CHATTERBOX_COMPAT_ALIASES + ('tts-1',))}"
        )

    # 3. Infer from unprefixed voice name
    if v_raw:
        if _KOKORO_VOICE_PREFIX_RE.match(v_low):
            return "kokoro", v_raw
        k_voices = {x.lower(): x for x in _list_tts_voices(k_eng)}
        c_voices = {x.lower(): x for x in _list_tts_voices(c_eng)}
        if v_low in c_voices:
            return "chatterbox", c_voices[v_low]
        if v_low in k_voices:
            return "kokoro", k_voices[v_low]
        if v_low in _KNOWN_CHATTERBOX_VOICES or v_low.startswith("bg3:") or re.fullmatch(r"[0-9a-f]{16}", v_low):
            return "chatterbox", v_raw if v_low.startswith("bg3:") else v_low

    # 4. Fallback default when voice is empty or unrecognized
    if _kokoro_engine_available(k_eng):
        return "kokoro", v_raw or "af_heart"
    if _chatterbox_engine_available(c_eng):
        return "chatterbox", v_raw or "aither"
    return "kokoro", v_raw or "af_heart"


def _call_tts_synthesize(
    tts_eng: Any,
    text: str,
    *,
    voice: str,
    speed: float = 1.0,
    phonemes: str | None = None,
    seed: int | None = None,
    phoneme_engine: Any = None,
    ear_qa: str = "off",
    max_rerolls: int = 2,
    return_phonemes: bool = False,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    repetition_penalty: float | None = None,
) -> dict[str, Any]:
    """Invoke KokoroEngine.synthesize or ChatterboxEngine.synthesize cleanly."""
    fn = tts_eng.synthesize
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params = {}
        has_var_kw = True

    candidate_kwargs: dict[str, Any] = {
        "voice": voice,
        "speed": speed,
        "phoneme_engine": phoneme_engine,
        "ear_qa": ear_qa,
        "max_rerolls": max_rerolls,
        "return_phonemes": return_phonemes,
    }
    if phonemes is not None:
        candidate_kwargs["phonemes"] = phonemes
    if seed is not None:
        candidate_kwargs["seed"] = seed
    if temperature is not None:
        candidate_kwargs["temperature"] = temperature
    if top_p is not None:
        candidate_kwargs["top_p"] = top_p
    if top_k is not None:
        candidate_kwargs["top_k"] = top_k
    if repetition_penalty is not None:
        candidate_kwargs["repetition_penalty"] = repetition_penalty

    kwargs = {
        k: v for k, v in candidate_kwargs.items()
        if has_var_kw or k in params
    }
    out = fn(text, **kwargs)
    return dict(out) if isinstance(out, dict) else {"ok": False, "error": "TTS engine returned non-dict result"}


def _compact_ear_verdict_header(verdict: dict[str, Any] | None, max_len: int = 3800) -> str:
    """Serialize ear_verdict as pure-ASCII compact JSON safe for HTTP response headers."""
    if not isinstance(verdict, dict):
        return "{}"
    raw = json.dumps(verdict, separators=(",", ":"), ensure_ascii=True)
    if len(raw) <= max_len:
        return raw
    slim = {
        k: v for k, v in verdict.items()
        if k not in ("heard_phones", "phones")
    }
    raw_slim = json.dumps(slim, separators=(",", ":"), ensure_ascii=True)
    if len(raw_slim) <= max_len:
        return raw_slim
    minimal = {
        "passed": bool(verdict.get("passed", False)),
        "measured": bool(verdict.get("measured", False)),
        "mode": str(verdict.get("mode") or ""),
        "attempts": int(verdict.get("attempts") or 1),
        "failed_count": len(verdict.get("failed_tokens") or []),
    }
    return json.dumps(minimal, separators=(",", ":"), ensure_ascii=True)


def _call_whisper_transcribe(
    w_eng: Any,
    audio_bytes: bytes,
    *,
    language: str = "en",
    max_tokens: int = 224,
    model: str = WHISPER_PRIMARY_MODEL,
    prompt: str | None = None,
    scheduler: Any = None,
    lane: int = 0,
) -> dict[str, Any]:
    """Invoke w_eng.transcribe cleanly, passing only supported kwargs and honoring scheduler."""
    fn = w_eng.transcribe
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params = {}
        has_var_kw = True

    kwargs: dict[str, Any] = {}
    if has_var_kw or "language" in params:
        kwargs["language"] = language
    if has_var_kw or "max_tokens" in params:
        kwargs["max_tokens"] = max_tokens
    if has_var_kw or "model" in params:
        kwargs["model"] = model
    if prompt is not None and (has_var_kw or "prompt" in params):
        kwargs["prompt"] = prompt

    if scheduler is not None and (has_var_kw or "scheduler" in params):
        kwargs["scheduler"] = scheduler
        if has_var_kw or "lane" in params:
            kwargs["lane"] = lane
        return fn(audio_bytes, **kwargs)

    if scheduler is not None:
        ok, _ = scheduler.acquire(lane)
        if not ok:
            raise TimeoutError("audio microscheduler queue timeout")
        try:
            return fn(audio_bytes, **kwargs)
        finally:
            scheduler.release()

    if has_var_kw or "scheduler" in params:
        kwargs["scheduler"] = None
    if has_var_kw or "lane" in params:
        kwargs["lane"] = lane
    return fn(audio_bytes, **kwargs)


def _is_socket_disconnected(sock: Any) -> bool:
    """Non-blocking check whether a peer TCP socket has sent FIN/RST or closed."""
    if sock is None:
        return False
    try:
        fd = sock.fileno()
        if fd < 0:
            return True
        rlist, _, xlist = select.select([fd], [], [fd], 0.0)
        if xlist:
            return True
        if not rlist:
            return False
        flags = socket.MSG_PEEK | getattr(socket, "MSG_DONTWAIT", 0)
        data = sock.recv(1, flags)
        return len(data) == 0
    except BlockingIOError:
        return False
    except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, ValueError):
        return True
    except OSError as exc:
        if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EINTR):
            return False
        return True
    except Exception:
        return False


def _messages_have_images(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                pt = str(part.get("type") or "")
                if pt in ("image_url", "image", "input_image") or "image_url" in part or "image_base64" in part:
                    return True
    return False


def _validate_image_http_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported image URL scheme: {parsed.scheme!r}")
    host = (parsed.hostname or "").strip()
    if not host:
        raise ValueError("image URL missing hostname")
    allow_local = os.environ.get("AWZEAL_ALLOW_LOCAL_IMAGE_URLS", "0") == "1"
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
    except OSError as exc:
        raise ValueError(f"failed to resolve image host {host!r}: {exc}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified:
            raise ValueError(f"blocked image URL address: {ip}")
        if not allow_local and (ip.is_private or ip.is_loopback or ip.is_reserved):
            raise ValueError(f"blocked private/local image URL address: {ip}")


def _decode_image_part(part: dict[str, Any]) -> bytes:
    if "image_base64" in part and isinstance(part["image_base64"], str):
        raw = base64.b64decode(part["image_base64"])
        if len(raw) > _MAX_IMAGE_BYTES:
            raise ValueError("image exceeds 20 MiB limit")
        return raw
    url_field = part.get("image_url")
    if isinstance(url_field, dict):
        url = str(url_field.get("url") or "")
    elif isinstance(url_field, str):
        url = url_field
    else:
        url = str(part.get("url") or "")
    url = url.strip()
    if not url:
        raise ValueError("empty image_url")
    if url.startswith("data:"):
        if "," not in url:
            raise ValueError("malformed data: image URL")
        header, b64_data = url.split(",", 1)
        if ";base64" in header.lower():
            raw = base64.b64decode(b64_data)
        else:
            raw = urllib.parse.unquote_to_bytes(b64_data)
        if len(raw) > _MAX_IMAGE_BYTES:
            raise ValueError("image exceeds 20 MiB limit")
        return raw
    if url.startswith("http://") or url.startswith("https://"):
        _validate_image_http_url(url)
        req = urllib.request.Request(url, headers={"User-Agent": "awzeal-vision/1.0"})
        with urllib.request.urlopen(req, timeout=_IMAGE_HTTP_TIMEOUT_S) as resp:
            raw = resp.read(_MAX_IMAGE_BYTES + 1)
        if len(raw) > _MAX_IMAGE_BYTES:
            raise ValueError("downloaded image exceeds 20 MiB limit")
        return raw
    # Fallback: raw base64 string without data: prefix
    try:
        raw = base64.b64decode(url, validate=True)
        if len(raw) > _MAX_IMAGE_BYTES:
            raise ValueError("image exceeds 20 MiB limit")
        return raw
    except Exception as exc:
        raise ValueError(f"unsupported image_url format: {exc}") from exc


def _smart_resize(height: int, width: int, factor: int = 32, min_pixels: int = 8192, max_pixels: int = 4194304) -> tuple[int, int]:
    if height <= 0 or width <= 0:
        raise ValueError(f"invalid image dimensions {width}x{height}")
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / float(max_pixels))
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(float(min_pixels) / float(height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return int(h_bar), int(w_bar)


def _preprocess_image_qwen3vl(
    raw_bytes: bytes,
    patch: int = 16,
    merge: int = 2,
    mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: tuple[float, float, float] = (0.5, 0.5, 0.5),
    min_pixels: int = 8192,
    max_pixels: int = 1048576,
):
    import numpy as np
    from PIL import Image, ImageFile, ImageOps

    ImageFile.LOAD_TRUNCATED_IMAGES = True
    im = Image.open(io.BytesIO(raw_bytes))
    try:
        im = ImageOps.exif_transpose(im)
    except Exception:
        pass
    im = im.convert("RGB")
    w, h = im.size
    factor = patch * merge
    h_bar, w_bar = _smart_resize(h, w, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)
    if (w, h) != (w_bar, h_bar):
        im = im.resize((w_bar, h_bar), Image.Resampling.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) * (1.0 / 255.0)  # (H, W, 3)
    m = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    s = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - m) / s
    chw = np.ascontiguousarray(np.transpose(arr, (2, 0, 1)), dtype=np.float32)  # (3, H, W)
    return chw, w_bar, h_bar


class EditBank:
    """Training-free hidden-state Edit Layer (wtable-lm style): O(64) subject lookup + cos(h_t, k_i) >= threshold."""

    def __init__(self, persist_dir: str | None = None) -> None:
        self._lock = threading.RLock()
        self._dir = Path(persist_dir) if persist_dir else None
        self.records: list[dict[str, Any]] = []
        self._keys = None  # numpy float32 [N, E], L2-normalized
        self._first_tok_index: dict[int, list[int]] = {}
        self._load()

    def _rebuild_index(self) -> None:
        idx: dict[int, list[int]] = {}
        for i, rec in enumerate(self.records):
            seen: set[int] = set()
            for var in rec.get("subject_variants") or []:
                if var and var[0] not in seen:
                    seen.add(var[0])
                    idx.setdefault(int(var[0]), []).append(i)
        self._first_tok_index = idx

    def _load(self) -> None:
        if not self._dir:
            return
        meta_p = self._dir / "edits.json"
        keys_p = self._dir / "edits_keys.npy"
        if not meta_p.exists() or not keys_p.exists():
            return
        try:
            import numpy as np
            recs = json.loads(meta_p.read_text(encoding="utf-8"))
            keys = np.load(str(keys_p))
            if isinstance(recs, list) and len(recs) == int(keys.shape[0]):
                self.records = recs
                self._keys = np.ascontiguousarray(keys, dtype=np.float32)
                self._rebuild_index()
        except Exception as exc:
            print(f"[awzeal-edits] WARN failed loading persisted edits: {exc}", flush=True)

    def _save(self) -> None:
        if not self._dir:
            return
        import numpy as np
        self._dir.mkdir(parents=True, exist_ok=True)
        meta_tmp = self._dir / "edits.json.tmp"
        meta_tmp.write_text(json.dumps(self.records, indent=2), encoding="utf-8")
        meta_tmp.replace(self._dir / "edits.json")
        keys_arr = self._keys if self._keys is not None else np.zeros((0, 0), dtype=np.float32)
        np.save(str(self._dir / "edits_keys.npy"), keys_arr)

    def count(self) -> int:
        with self._lock:
            return len(self.records)

    def list_public(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "id": r["id"],
                    "subject": r["subject"],
                    "relation": r.get("relation", ""),
                    "prompt": r["prompt"],
                    "answer": r["answer"],
                    "threshold": r["threshold"],
                    "stop_after": r.get("stop_after", True),
                    "hits": r.get("hits", 0),
                    "created_at": r.get("created_at", 0),
                }
                for r in self.records
            ]

    def add(self, rec: dict[str, Any], key_vec) -> dict[str, Any]:
        import numpy as np
        k = np.asarray(key_vec, dtype=np.float32).reshape(1, -1)
        norm = float(np.linalg.norm(k))
        if norm > 0.0:
            k = k / norm
        with self._lock:
            rel = str(rec.get("relation") or "").strip().lower()
            subj_l = str(rec["subject"]).strip().lower()
            replace_idx = -1
            if rel:
                for i, old in enumerate(self.records):
                    if old["subject"].strip().lower() == subj_l and str(old.get("relation") or "").strip().lower() == rel:
                        replace_idx = i
                        break
            if replace_idx >= 0:
                rec["id"] = self.records[replace_idx]["id"]
                self.records[replace_idx] = rec
                self._keys[replace_idx] = k[0]
            else:
                self.records.append(rec)
                if self._keys is None or self._keys.size == 0:
                    self._keys = np.ascontiguousarray(k, dtype=np.float32)
                else:
                    self._keys = np.ascontiguousarray(np.vstack([self._keys, k]), dtype=np.float32)
            self._rebuild_index()
            self._save()
            return rec

    def delete(self, edit_id: str | None = None) -> int:
        import numpy as np
        with self._lock:
            if edit_id is None:
                n = len(self.records)
                self.records = []
                self._keys = None
                self._first_tok_index = {}
                self._save()
                return n
            for i, r in enumerate(self.records):
                if r["id"] == edit_id:
                    self.records.pop(i)
                    if self._keys is not None and len(self.records) > 0:
                        self._keys = np.ascontiguousarray(np.delete(self._keys, i, axis=0), dtype=np.float32)
                    else:
                        self._keys = None
                    self._rebuild_index()
                    self._save()
                    return 1
            return 0

    def match_candidates(self, recent_ids: list[int], piece_fn, already_fired: set[str]) -> list[int]:
        """Return indices of records whose subject appears verbatim (word-boundary safe) in recent_ids[-64:]."""
        with self._lock:
            if not self.records or not recent_ids:
                return []
            win = recent_ids[-64:]
            n_win = len(win)
            cand_set: set[int] = set()
            for pos, tok in enumerate(win):
                ridxs = self._first_tok_index.get(tok)
                if not ridxs:
                    continue
                for ridx in ridxs:
                    if ridx in cand_set:
                        continue
                    rec = self.records[ridx]
                    if rec["id"] in already_fired:
                        continue
                    for var in rec["subject_variants"]:
                        m = len(var)
                        if m == 0 or pos + m > n_win:
                            continue
                        if win[pos : pos + m] == var:
                            # Word-boundary guard: next token must not continue an alphanumeric word
                            if pos + m < n_win:
                                nxt_str = piece_fn(win[pos + m])
                                if nxt_str and nxt_str[0].isalnum():
                                    continue
                            cand_set.add(ridx)
                            break
            return sorted(cand_set)

    def best_match(self, cand_indices: list[int], hidden_vec) -> tuple[dict[str, Any] | None, float]:
        import numpy as np
        with self._lock:
            if not cand_indices or self._keys is None:
                return None, 0.0
            h = np.asarray(hidden_vec, dtype=np.float32).reshape(-1)
            hn = float(np.linalg.norm(h))
            if hn <= 0.0:
                return None, 0.0
            h = h / hn
            sub = self._keys[cand_indices]
            sims = sub @ h
            best_i = int(np.argmax(sims))
            best_sim = float(sims[best_i])
            rec = self.records[cand_indices[best_i]]
            if best_sim >= float(rec.get("threshold", 0.93)):
                rec["hits"] = int(rec.get("hits", 0)) + 1
                return rec, best_sim
            return None, best_sim


class WorldModelEngine:
    """Hybrid Engram Transition Table + Native CUDA AgentConditionedDynamics World Model."""

    def __init__(self, persist_dir: str | None = None) -> None:
        self._lock = threading.RLock()
        self._dir = Path(persist_dir) if persist_dir else None
        self._allowed_root = Path(persist_dir).resolve() if persist_dir else None
        self.residual_loaded = False
        self.state_dim = 0
        self.action_index: dict[str, int] = {}
        self.agent_index: dict[str, int] = {}
        self.a_emb = 16
        self.g_emb = 8
        self.hidden = 128

        # Frozen + hot-updated Engram transition table indexed by (action, agent_id)
        self._engram_meta: list[dict[str, Any]] = []
        self._engram_before = None  # float32 [N, D] L2-normalized
        self._engram_after = None   # float32 [N, D]
        self._bucket_idx: dict[tuple[str, str], list[int]] = {}
        self.hits_engram = 0
        self.hits_residual = 0

    def _rebuild_buckets(self) -> None:
        b: dict[tuple[str, str], list[int]] = {}
        for i, m in enumerate(self._engram_meta):
            key = (str(m["action"]), str(m["agent_id"]))
            b.setdefault(key, []).append(i)
        self._bucket_idx = b

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "residual_loaded": self.residual_loaded,
                "state_dim": self.state_dim,
                "n_actions": len(self.action_index),
                "n_agents": len(self.agent_index),
                "engram_transitions": len(self._engram_meta),
                "engram_buckets": len(self._bucket_idx),
                "hits_engram": self.hits_engram,
                "hits_residual": self.hits_residual,
            }

    def _save_engrams(self) -> None:
        if not self._dir:
            return
        import numpy as np
        self._dir.mkdir(parents=True, exist_ok=True)
        tmp = self._dir / "engrams.json.tmp"
        tmp.write_text(json.dumps(self._engram_meta), encoding="utf-8")
        tmp.replace(self._dir / "engrams.json")
        if self._engram_before is not None and self._engram_after is not None:
            np.save(str(self._dir / "engrams_before.npy"), self._engram_before)
            np.save(str(self._dir / "engrams_after.npy"), self._engram_after)

    def load_from_dir(self, cuda_lib, gpu_lock: threading.Lock) -> bool:
        if not self._dir or not self._dir.exists():
            return False
        import numpy as np
        loaded_any = False
        meta_p = self._dir / "worldmodel_meta.json"
        wt_p = self._dir / "worldmodel_weights.npz"
        if meta_p.exists() and wt_p.exists():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            npz = np.load(str(wt_p))
            self.load_weights(
                cuda_lib, gpu_lock,
                action_index=meta["action_index"],
                agent_index=meta["agent_index"],
                weights={k: npz[k] for k in npz.files},
                persist=False,
            )
            loaded_any = True
        em_p = self._dir / "engrams.json"
        eb_p = self._dir / "engrams_before.npy"
        ea_p = self._dir / "engrams_after.npy"
        if em_p.exists() and eb_p.exists() and ea_p.exists():
            with self._lock:
                self._engram_meta = json.loads(em_p.read_text(encoding="utf-8"))
                self._engram_before = np.ascontiguousarray(np.load(str(eb_p)), dtype=np.float32)
                self._engram_after = np.ascontiguousarray(np.load(str(ea_p)), dtype=np.float32)
                if self.state_dim == 0 and self._engram_before.ndim == 2:
                    self.state_dim = int(self._engram_before.shape[1])
                self._rebuild_buckets()
            loaded_any = True
        return loaded_any

    def load_weights(
        self,
        cuda_lib,
        gpu_lock: threading.Lock,
        action_index: dict[str, int],
        agent_index: dict[str, int],
        weights: dict[str, Any],
        persist: bool = True,
    ) -> dict[str, Any]:
        import numpy as np
        if not (cuda_lib and hasattr(cuda_lib, "awzeal_wm_load")):
            raise RuntimeError("CUDA library missing awzeal_wm_load")
        a_emb = np.ascontiguousarray(weights["action_emb"], dtype=np.float32)
        g_emb = np.ascontiguousarray(weights["agent_emb"], dtype=np.float32)
        w1 = np.ascontiguousarray(weights["w1"], dtype=np.float32)
        b1 = np.ascontiguousarray(weights["b1"], dtype=np.float32)
        w2 = np.ascontiguousarray(weights["w2"], dtype=np.float32)
        b2 = np.ascontiguousarray(weights["b2"], dtype=np.float32)
        w3 = np.ascontiguousarray(weights["w3"], dtype=np.float32)
        b3 = np.ascontiguousarray(weights["b3"], dtype=np.float32)

        n_actions, a_dim = int(a_emb.shape[0]), int(a_emb.shape[1])
        n_agents, g_dim = int(g_emb.shape[0]), int(g_emb.shape[1])
        hidden = int(w1.shape[0])
        state_dim = int(w3.shape[0])
        if int(w1.shape[1]) != state_dim + a_dim + g_dim:
            raise ValueError(f"w1 shape {w1.shape} mismatch with D={state_dim}+a={a_dim}+g={g_dim}")

        with gpu_lock:
            rc = int(cuda_lib.awzeal_wm_load(
                state_dim, n_actions, n_agents, a_dim, g_dim, hidden,
                a_emb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                g_emb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                w1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                b1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                w2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                b2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                w3.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                b3.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ))
        if rc != 0:
            raise RuntimeError(f"awzeal_wm_load failed rc={rc}")

        with self._lock:
            self.residual_loaded = True
            self.state_dim = state_dim
            self.action_index = {str(k): int(v) for k, v in action_index.items()}
            self.agent_index = {str(k): int(v) for k, v in agent_index.items()}
            self.a_emb = a_dim
            self.g_emb = g_dim
            self.hidden = hidden
            if persist and self._dir:
                self._dir.mkdir(parents=True, exist_ok=True)
                (self._dir / "worldmodel_meta.json").write_text(
                    json.dumps({"action_index": self.action_index, "agent_index": self.agent_index}),
                    encoding="utf-8",
                )
                np.savez(
                    str(self._dir / "worldmodel_weights.npz"),
                    action_emb=a_emb, agent_emb=g_emb,
                    w1=w1, b1=b1, w2=w2, b2=b2, w3=w3, b3=b3,
                )
        return self.status()

    def observe(self, transitions: list[dict[str, Any]]) -> dict[str, Any]:
        """Hot-insert verified transitions into the Engram lookup table (microseconds, zero retraining)."""
        import numpy as np
        if not transitions:
            return {"added": 0, "engram_transitions": len(self._engram_meta)}
        bef_rows = []
        aft_rows = []
        metas = []
        for tr in transitions:
            if not isinstance(tr, dict):
                raise ValueError("each transition must be a JSON object")
            if "state_before" in tr:
                raw_before = tr["state_before"]
            elif "state" in tr:
                raw_before = tr["state"]
            else:
                raise ValueError("transition missing required field: state_before (or state)")
            if "state_after" in tr:
                raw_after = tr["state_after"]
            elif "next_state" in tr:
                raw_after = tr["next_state"]
            else:
                raise ValueError("transition missing required field: state_after (or next_state)")
            if raw_before is None or raw_after is None:
                raise ValueError("state_before/state and state_after/next_state must not be null")
            if "action" not in tr or tr["action"] is None:
                raise ValueError("transition missing required field: action")
            sb = np.asarray(raw_before, dtype=np.float32).reshape(-1)
            sa = np.asarray(raw_after, dtype=np.float32).reshape(-1)
            if sb.shape != sa.shape or sb.size == 0:
                raise ValueError("state_before and state_after must be non-empty same-length vectors")
            nrm = float(np.linalg.norm(sb))
            sb_norm = sb / nrm if nrm > 0.0 else sb
            bef_rows.append(sb_norm)
            aft_rows.append(sa)
            metas.append({
                "action": str(tr["action"]),
                "agent_id": str(tr.get("agent_id") or "agent.unknown"),
                "reward": float(tr.get("reward", 0.0)),
                "confidence": float(tr.get("confidence", 1.0)),
                "ts": int(time.time()),
            })
        b_arr = np.ascontiguousarray(np.stack(bef_rows, axis=0), dtype=np.float32)
        a_arr = np.ascontiguousarray(np.stack(aft_rows, axis=0), dtype=np.float32)
        with self._lock:
            if self.state_dim == 0:
                self.state_dim = int(b_arr.shape[1])
            elif int(b_arr.shape[1]) != self.state_dim:
                raise ValueError(f"transition dim {b_arr.shape[1]} != world model dim {self.state_dim}")
            if self._engram_before is None or self._engram_before.size == 0:
                self._engram_before = b_arr
                self._engram_after = a_arr
            else:
                self._engram_before = np.ascontiguousarray(np.vstack([self._engram_before, b_arr]), dtype=np.float32)
                self._engram_after = np.ascontiguousarray(np.vstack([self._engram_after, a_arr]), dtype=np.float32)
            self._engram_meta.extend(metas)
            self._rebuild_buckets()
            self._save_engrams()
            return {"added": len(metas), "engram_transitions": len(self._engram_meta)}

    def _lookup_engram(self, state_vec, action: str, agent_id: str, threshold: float = 0.96):
        import numpy as np
        with self._lock:
            idxs = self._bucket_idx.get((str(action), str(agent_id)))
            if not idxs or self._engram_before is None:
                return None
            nrm = float(np.linalg.norm(state_vec))
            if nrm <= 0.0:
                return None
            q = state_vec / nrm
            sims = self._engram_before[idxs] @ q
            bi = int(np.argmax(sims))
            best_sim = float(sims[bi])
            if best_sim >= threshold:
                real_idx = idxs[bi]
                meta = self._engram_meta[real_idx]
                self.hits_engram += 1
                return {
                    "next_state": self._engram_after[real_idx].tolist(),
                    "source": "engram",
                    "similarity": round(best_sim, 5),
                    "reward": meta["reward"],
                    "confidence": meta["confidence"],
                }
            return None

    def predict(self, cuda_lib, gpu_lock: threading.Lock, state: list[float], action: str, agent_id: str, engram_threshold: float = 0.96) -> dict[str, Any]:
        import numpy as np
        t0 = time.perf_counter()
        sv = np.asarray(state, dtype=np.float32).reshape(-1)
        hit = self._lookup_engram(sv, action, agent_id, threshold=engram_threshold)
        if hit is not None:
            hit["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            return hit
        if not self.residual_loaded:
            raise ValueError("no Engram match and residual AgentConditionedDynamics not loaded")
        if sv.size != self.state_dim:
            raise ValueError(f"state dim {sv.size} != {self.state_dim}")
        ai = self.action_index.get(str(action), 0)
        gi = self.agent_index.get(str(agent_id), 0)
        x_in = np.ascontiguousarray(sv.reshape(1, self.state_dim), dtype=np.float32)
        x_out = np.empty_like(x_in)
        a_arr = np.array([ai], dtype=np.int32)
        g_arr = np.array([gi], dtype=np.int32)
        with gpu_lock:
            rc = int(cuda_lib.awzeal_wm_rollout(
                x_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                a_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                g_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                1, 1,
                x_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ))
        if rc != 0:
            raise RuntimeError(f"awzeal_wm_rollout failed rc={rc}")
        with self._lock:
            self.hits_residual += 1
        return {
            "next_state": x_out[0].tolist(),
            "source": "residual_cuda",
            "similarity": None,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def rollout(self, cuda_lib, gpu_lock: threading.Lock, state: list[float], branches: list[dict[str, Any]]) -> dict[str, Any]:
        """Evaluate K MCTS branches x H steps in ONE CUDA kernel launch."""
        import numpy as np
        t0 = time.perf_counter()
        if not self.residual_loaded:
            raise ValueError("residual AgentConditionedDynamics not loaded")
        if not branches:
            return {"branches": [], "latency_ms": 0.0}
        sv = np.asarray(state, dtype=np.float32).reshape(-1)
        if sv.size != self.state_dim:
            raise ValueError(f"state dim {sv.size} != {self.state_dim}")
        B = len(branches)
        steps = max(len(br.get("actions") or []) for br in branches)
        if steps <= 0:
            raise ValueError("branches must specify non-empty actions list")
        x_in = np.ascontiguousarray(np.tile(sv, (B, 1)), dtype=np.float32)
        a_seq = np.zeros((B, steps), dtype=np.int32)
        g_ids = np.zeros((B,), dtype=np.int32)
        for i, br in enumerate(branches):
            g_ids[i] = self.agent_index.get(str(br.get("agent_id") or "agent.unknown"), 0)
            acts = br.get("actions") or []
            for s in range(steps):
                act_name = str(acts[s] if s < len(acts) else acts[-1])
                a_seq[i, s] = self.action_index.get(act_name, 0)
        x_out = np.empty_like(x_in)
        with gpu_lock:
            rc = int(cuda_lib.awzeal_wm_rollout(
                x_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                a_seq.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                g_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                B, steps,
                x_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ))
        if rc != 0:
            raise RuntimeError(f"awzeal_wm_rollout failed rc={rc}")
        with self._lock:
            self.hits_residual += B
        return {
            "num_branches": B,
            "horizon": steps,
            "terminal_states": x_out.tolist(),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }


_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_TOOL_CALL_UNCLOSED_RE = re.compile(r"<tool_call>(.*)$", re.DOTALL)
_FUNC_BLOCK_RE = re.compile(r"<function=([^>\s]+)\s*>(.*?)</function>", re.DOTALL)
_FUNC_UNCLOSED_RE = re.compile(r"<function=([^>\s]+)\s*>(.*)$", re.DOTALL)
_PARAM_SAFE_RE = re.compile(
    r"<parameter=([^>\s]+)\s*>(.*?)</parameter>(?=\s*(?:<parameter=|</function>|</tool_call>|\Z))",
    re.DOTALL,
)
_PARAM_FALLBACK_RE = re.compile(r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*", re.DOTALL)


def _extract_text_content(content: Any) -> str:
    """Flatten OpenAI string / multipart content into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item.get("text") or ""))
        return "".join(parts)
    return str(content)


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize chat messages for Qwen3.5 / Bonsai 2.5 templates.

    - Treats 'developer' as 'system'.
    - Merges consecutive leading 'system' messages into a single index-0 system message.
    - Demotes any non-leading 'system' message to 'user' so multi-turn agent loops never
      trigger template rejections or emit invalid mid-conversation <|im_start|>system turns.
    """
    out: list[dict[str, Any]] = []
    started = False
    for raw in messages or []:
        if not isinstance(raw, dict):
            continue
        m = dict(raw)
        role = str(m.get("role") or "user").strip().lower()
        if role == "developer":
            role = "system"
        if role == "system":
            text = _extract_text_content(m.get("content"))
            if not started:
                if out and out[-1].get("role") == "system":
                    prev = _extract_text_content(out[-1].get("content"))
                    merged = f"{prev}\n\n{text}".strip() if (prev and text) else (prev or text)
                    out[-1] = {**out[-1], "role": "system", "content": merged}
                else:
                    out.append({**m, "role": "system", "content": text})
            else:
                out.append({**m, "role": "user", "content": text})
            continue
        started = True
        if role not in ("user", "assistant", "tool"):
            role = "user"
        m["role"] = role
        out.append(m)
    return out


def _normalize_tool_schema(tool: dict[str, Any]) -> dict[str, Any]:
    """Ensure tool dict uses canonical OpenAI function schema shape."""
    if isinstance(tool.get("function"), dict):
        fn = tool["function"]
        out_fn: dict[str, Any] = {
            "name": str(fn.get("name") or ""),
            "description": str(fn.get("description") or ""),
            "parameters": fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {"type": "object", "properties": {}},
        }
        return {"type": str(tool.get("type") or "function"), "function": out_fn}
    return {
        "type": "function",
        "function": {
            "name": str(tool.get("name") or ""),
            "description": str(tool.get("description") or ""),
            "parameters": tool.get("parameters") if isinstance(tool.get("parameters"), dict) else {"type": "object", "properties": {}},
        },
    }


def _resolve_tool_choice(
    tools: list[dict[str, Any]] | None,
    tool_choice: Any = None,
    *,
    tool_format: str = "qwen35",
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Resolve OpenAI `tools` + `tool_choice` into (active_tools, system_directive)."""
    valid_tools = [_normalize_tool_schema(t) for t in (tools or []) if isinstance(t, dict)]
    if not valid_tools:
        return None, None
    if isinstance(tool_choice, str):
        tc = tool_choice.strip().lower()
        if tc == "none":
            return None, None
        if tc == "required":
            return valid_tools, "You MUST call at least one of the provided functions in this turn."
        return valid_tools, None
    if isinstance(tool_choice, dict):
        fn_obj = tool_choice.get("function") if isinstance(tool_choice.get("function"), dict) else tool_choice
        target = str(fn_obj.get("name") or "").strip()
        if target:
            matched = [t for t in valid_tools if t["function"]["name"] == target]
            chosen = matched if matched else valid_tools
            if tool_format == "mistral3":
                directive = f'You MUST call the function "{target}" in this turn.'
            else:
                directive = (
                    f'You MUST call the function "{target}" in this turn using the '
                    f"<tool_call><function={target}>...</function></tool_call> format."
                )
            return chosen, directive
    return valid_tools, None


def _build_tool_param_schemas(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Map function_name -> {param_name: param_schema} from OpenAI tool definitions."""
    out: dict[str, dict[str, Any]] = {}
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        params = fn.get("parameters")
        props = params.get("properties") if isinstance(params, dict) else None
        out[name] = props if isinstance(props, dict) else {}
    return out


def _strip_single_boundary_newlines(raw: str) -> str:
    """Strip at most one leading and one trailing newline added by XML tag formatting."""
    s = raw
    if s.startswith("\r\n"):
        s = s[2:]
    elif s.startswith("\n"):
        s = s[1:]
    if s.endswith("\r\n"):
        s = s[:-2]
    elif s.endswith("\n"):
        s = s[:-1]
    return s


def _schema_types(param_schema: dict[str, Any] | None) -> set[str]:
    if not isinstance(param_schema, dict):
        return set()
    types: set[str] = set()
    t = param_schema.get("type")
    if isinstance(t, str):
        types.add(t.lower())
    elif isinstance(t, list):
        types.update(str(x).lower() for x in t if isinstance(x, str))
    for key in ("anyOf", "oneOf"):
        alts = param_schema.get(key)
        if isinstance(alts, list):
            for alt in alts:
                if isinstance(alt, dict) and isinstance(alt.get("type"), str):
                    types.add(alt["type"].lower())
    return types


def _coerce_xml_param_value(raw_val: str, param_schema: dict[str, Any] | None = None) -> Any:
    """Coerce Qwen3.5 XML <parameter=...> value using JSON schema types when available."""
    val = _strip_single_boundary_newlines(raw_val)
    types = _schema_types(param_schema)
    stripped = val.strip()

    if types:
        if "null" in types and stripped.lower() in ("null", "none"):
            return None
        if "string" in types and not (types & {"integer", "number", "boolean", "array", "object"}):
            return val
        if "boolean" in types:
            low = stripped.lower()
            if low == "true":
                return True
            if low == "false":
                return False
        if "integer" in types:
            try:
                return int(stripped)
            except ValueError:
                pass
        if "number" in types:
            try:
                f = float(stripped)
                return int(f) if f.is_integer() and "." not in stripped and "e" not in stripped.lower() else f
            except ValueError:
                pass
        if "array" in types or "object" in types:
            for strict in (True, False):
                try:
                    parsed = json.loads(stripped, strict=strict)
                    if ("array" in types and isinstance(parsed, list)) or ("object" in types and isinstance(parsed, dict)):
                        return parsed
                except Exception:
                    pass
        if "string" in types:
            return val
        return val

    # No schema: conservatively parse clear JSON literals / objects / arrays
    if stripped in ("true", "false", "null") or (
        len(stripped) >= 2 and ((stripped[0] == "{" and stripped[-1] == "}") or (stripped[0] == "[" and stripped[-1] == "]"))
    ):
        for strict in (True, False):
            try:
                return json.loads(stripped, strict=strict)
            except Exception:
                pass
    if stripped and re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?", stripped):
        try:
            return json.loads(stripped)
        except Exception:
            pass
    return val


def _split_thinking(text: str, started_in_think: bool = False) -> tuple[str, str]:
    """Split optional <think>...</think> reasoning from visible assistant output."""
    if not text:
        return "", ""
    if started_in_think:
        if "</think>" in text:
            reasoning, rest = text.split("</think>", 1)
            return reasoning.strip(), rest.lstrip("\r\n")
        return text.strip(), ""
    m = _THINK_BLOCK_RE.match(text)
    if m:
        return m.group(1).strip(), text[m.end():]
    return "", text


def _reasoning_effort_instruction(think: bool, reasoning_effort: str | None) -> str:
    """Return GGUF-native Qwen3.5 / Bonsai 2.5 reasoning effort instruction when enabled."""
    if not think or not reasoning_effort:
        return ""
    eff = str(reasoning_effort).strip().lower()
    if eff == "xhigh":
        return (
            "Reasoning effort is set to xhigh. Please think carefully through the task, "
            "validate key assumptions, consider plausible alternatives, and prioritize "
            "correctness, consistency, and clarity in the final answer."
        )
    if eff == "low":
        return (
            "Reasoning effort is set to low. Keep your thinking brief and focused, "
            "moving directly to the conclusion without unnecessary elaboration."
        )
    return ""


def _build_tool_system_segments(
    active_tools: list[dict[str, Any]],
    tool_directive: str | None = None,
    sys_content: str = "",
    reasoning_instructions: str = "",
) -> list[tuple[str, str]]:
    """Build native Bonsai 2.5 / Qwen3.5 system-prompt segments with real special tokens."""
    ri_prefix = f"{reasoning_instructions}\n\n" if reasoning_instructions else ""
    segs: list[tuple[str, str]] = [
        ("special", "<|im_start|>"),
        ("text", f"system\n{ri_prefix}# Tools\n\nYou have access to the following functions:\n\n<tools>\n"),
    ]
    for t in active_tools:
        segs.append(("text", json.dumps(t, ensure_ascii=False) + "\n"))
    segs.extend([
        ("text", "</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"),
        ("special", "<tool_call>"),
        ("text", (
            "\n<function=example_function_name>\n"
            "<parameter=example_parameter_1>\n"
            "value_1\n"
            "</parameter>\n"
            "<parameter=example_parameter_2>\n"
            "This is the value for the second parameter\n"
            "that can span\n"
            "multiple lines\n"
            "</parameter>\n"
            "</function>\n"
        )),
        ("special", "</tool_call>"),
        ("text", (
            "\n\n<IMPORTANT>\nReminder:\n"
            "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within "
        )),
        ("special", "<tool_call>"),
        ("special", "</tool_call>"),
        ("text", (
            " XML tags\n"
            "- Required parameters MUST be specified\n"
            "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
            "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
            "</IMPORTANT>"
        )),
    ])
    if tool_directive:
        segs.append(("text", "\n\n" + tool_directive))
    if sys_content:
        segs.append(("text", "\n\n" + sys_content))
    segs.extend([
        ("special", "<|im_end|>"),
        ("text", "\n"),
    ])
    return segs


def _parse_assistant_tc_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}
        for strict in (True, False):
            try:
                parsed = json.loads(s, strict=strict)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
        return {"input": raw_args}
    return {}


def _append_assistant_tool_call_segments(
    segs: list[tuple[str, str]],
    tool_calls: list[Any],
    has_prefix_content: bool,
) -> None:
    emitted = 0
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        fn_name = str(fn.get("name") or "").strip()
        if not fn_name:
            continue
        args = _parse_assistant_tc_args(fn.get("arguments"))
        if emitted == 0:
            if has_prefix_content:
                segs.append(("text", "\n\n"))
        else:
            segs.append(("text", "\n"))
        segs.append(("special", "<tool_call>"))
        segs.append(("text", f"\n<function={fn_name}>\n"))
        for k, v in args.items():
            v_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            segs.append(("text", f"<parameter={k}>\n{v_str}\n</parameter>\n"))
        segs.append(("text", "</function>\n"))
        segs.append(("special", "</tool_call>"))
        emitted += 1


def _hash_token_ids(ids: list[int]) -> bytes:
    """Fast deterministic SHA-256 digest of a token-ID prefix for fail-closed turn replay."""
    h = hashlib.sha256()
    if ids:
        arr = (ctypes.c_int32 * len(ids))(*ids)
        h.update(memoryview(arr))
    return h.digest()


def _canonical_assistant_sig(
    content: Any,
    tool_calls: list[Any] | None = None,
) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Order-invariant canonical signature of an assistant message (content + sorted-key tool calls)."""
    norm_content = _extract_text_content(content).strip()
    norm_tcs: list[tuple[str, str]] = []
    for tc in tool_calls or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        args_obj = _parse_assistant_tc_args(fn.get("arguments"))
        canon_args = json.dumps(args_obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        norm_tcs.append((name, canon_args))
    return norm_content, tuple(norm_tcs)


class _AssistantTurnReplayCache:
    """Bounded LRU cache mapping (preceding_prefix_sha256, canonical_assistant_sig) -> raw token IDs.

    Preserves 100% bit-exact KV+DeltaNet prefix continuation across multi-turn OpenAI loops even
    when clients strip `reasoning_content`, reorder JSON argument keys, or normalize whitespace.
    Strictly fail-closed: only matches when 100% of preceding token IDs and canonical assistant
    output match identically.
    """

    def __init__(self, max_entries: int = 128) -> None:
        self._lock = threading.Lock()
        self._max = max(1, int(max_entries))
        self._entries: collections.OrderedDict[tuple[bytes, tuple[str, tuple[tuple[str, str], ...]]], tuple[str, list[int]]] = collections.OrderedDict()

    def record(
        self,
        prefix_ids: list[int],
        content: Any,
        tool_calls: list[Any] | None,
        reasoning: str,
        raw_turn_ids: list[int],
    ) -> None:
        if not raw_turn_ids:
            return
        key = (_hash_token_ids(prefix_ids), _canonical_assistant_sig(content, tool_calls))
        val = (str(reasoning or "").strip(), list(raw_turn_ids))
        with self._lock:
            self._entries[key] = val
            self._entries.move_to_end(key)
            while len(self._entries) > self._max:
                self._entries.popitem(last=False)

    def lookup(
        self,
        prefix_ids: list[int],
        content: Any,
        tool_calls: list[Any] | None,
        client_reasoning: str = "",
    ) -> list[int] | None:
        key = (_hash_token_ids(prefix_ids), _canonical_assistant_sig(content, tool_calls))
        with self._lock:
            hit = self._entries.get(key)
            if hit is None:
                return None
            orig_reasoning, raw_turn_ids = hit
            cr = str(client_reasoning or "").strip()
            # Accept if client stripped reasoning_content OR passed back identical reasoning;
            # fail closed if client explicitly edited reasoning_content to something different.
            if cr and cr != orig_reasoning:
                return None
            self._entries.move_to_end(key)
            return list(raw_turn_ids)


def _tokenize_chat_with_replay(
    messages: list[dict[str, Any]],
    *,
    think: bool = False,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
    reasoning_effort: str | None = None,
    get_special_id,
    tokenize_raw,
    replay_cache: _AssistantTurnReplayCache | None = None,
) -> tuple[list[int], int]:
    """Tokenize multi-turn chat + tools into (prompt_ids, gen_header_start_idx).

    When `replay_cache` is provided, any prior `role: "assistant"` turn whose exact
    preceding token-ID prefix and canonical (content, tool_calls) signature match a
    previously emitted turn replays the EXACT raw token IDs already sitting in KV+DeltaNet
    state — preserving 100% bit-exact prefix reuse even if the client stripped
    `reasoning_content`, reordered JSON argument keys, or normalized whitespace.
    """
    norm = _normalize_messages(messages)
    active_tools, tool_directive = _resolve_tool_choice(tools, tool_choice)
    ids: list[int] = []
    text_buf: list[str] = []

    def _flush_text() -> None:
        if text_buf:
            merged = "".join(text_buf)
            text_buf.clear()
            if merged:
                ids.extend(tokenize_raw(merged))

    def _emit_segments(segs: list[tuple[str, str]]) -> None:
        for kind, val in segs:
            if kind == "special":
                tid = int(get_special_id(val))
                if tid >= 0:
                    _flush_text()
                    ids.append(tid)
                elif val:
                    text_buf.append(val)
            elif val:
                text_buf.append(val)

    sys_content = ""
    start_idx = 0
    if norm and norm[0]["role"] == "system":
        sys_content = _extract_text_content(norm[0].get("content")).strip()
        start_idx = 1

    ri_text = _reasoning_effort_instruction(think, reasoning_effort)
    if active_tools:
        _emit_segments(_build_tool_system_segments(
            active_tools,
            tool_directive=tool_directive,
            sys_content=sys_content,
            reasoning_instructions=ri_text,
        ))
    elif sys_content or ri_text:
        merged_sys = f"{ri_text}\n\n{sys_content}" if (ri_text and sys_content) else (ri_text or sys_content)
        _emit_segments([
            ("special", "<|im_start|>"),
            ("text", f"system\n{merged_sys}"),
            ("special", "<|im_end|>"),
            ("text", "\n"),
        ])

    body_msgs = norm[start_idx:]
    for i, m in enumerate(body_msgs):
        role = m["role"]
        content = _extract_text_content(m.get("content")).strip()
        if role == "user":
            _emit_segments([
                ("special", "<|im_start|>"),
                ("text", f"user\n{content}"),
                ("special", "<|im_end|>"),
                ("text", "\n"),
            ])
        elif role == "assistant":
            _flush_text()
            tcs = m.get("tool_calls") if isinstance(m.get("tool_calls"), list) else None
            reasoning = str(m.get("reasoning_content") or m.get("reasoning") or "").strip()
            replayed = (
                replay_cache.lookup(ids, content, tcs, client_reasoning=reasoning)
                if replay_cache is not None
                else None
            )
            if replayed is not None:
                ids.extend(replayed)
                _emit_segments([
                    ("special", "<|im_end|>"),
                    ("text", "\n"),
                ])
            else:
                asst_segs: list[tuple[str, str]] = [
                    ("special", "<|im_start|>"),
                    ("text", "assistant\n"),
                    ("special", "<think>"),
                    ("text", f"\n{reasoning}\n"),
                    ("special", "</think>"),
                    ("text", "\n\n"),
                ]
                if content:
                    asst_segs.append(("text", content))
                if tcs:
                    _append_assistant_tool_call_segments(asst_segs, tcs, has_prefix_content=bool(content))
                asst_segs.extend([
                    ("special", "<|im_end|>"),
                    ("text", "\n"),
                ])
                _emit_segments(asst_segs)
        elif role == "tool":
            prev_is_tool = i > 0 and body_msgs[i - 1]["role"] == "tool"
            next_is_tool = (i + 1) < len(body_msgs) and body_msgs[i + 1]["role"] == "tool"
            tool_segs: list[tuple[str, str]] = []
            if not prev_is_tool:
                tool_segs.append(("special", "<|im_start|>"))
                tool_segs.append(("text", "user"))
            tool_segs.append(("text", "\n"))
            tool_segs.append(("special", "<tool_response>"))
            tool_segs.append(("text", f"\n{content}\n"))
            tool_segs.append(("special", "</tool_response>"))
            if not next_is_tool:
                tool_segs.append(("special", "<|im_end|>"))
                tool_segs.append(("text", "\n"))
            _emit_segments(tool_segs)

    _flush_text()
    gen_start_idx = len(ids)

    gen_segs: list[tuple[str, str]] = [
        ("special", "<|im_start|>"),
        ("text", "assistant\n"),
    ]
    if think:
        gen_segs.extend([("special", "<think>"), ("text", "\n")])
    else:
        gen_segs.extend([("special", "<think>"), ("text", "\n\n"), ("special", "</think>"), ("text", "\n\n")])
    _emit_segments(gen_segs)
    _flush_text()
    return ids, gen_start_idx


def _build_chat_segments(
    messages: list[dict[str, Any]],
    think: bool = False,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
) -> list[tuple[str, str]]:
    """Render OpenAI chat messages + tools into native Bonsai 2.5 / Qwen3.5 segments.

    Returns a list of ("special", token_str) and ("text", raw_str) pairs so structural
    chat/tool tokens (<|im_start|>, <|im_end|>, <tool_call>, <tool_response>, <think>)
    are encoded as real special token IDs while user/tool content stays safely raw.
    """
    norm = _normalize_messages(messages)
    active_tools, tool_directive = _resolve_tool_choice(tools, tool_choice)
    segs: list[tuple[str, str]] = []

    sys_content = ""
    start_idx = 0
    if norm and norm[0]["role"] == "system":
        sys_content = _extract_text_content(norm[0].get("content")).strip()
        start_idx = 1

    if active_tools:
        segs.extend(_build_tool_system_segments(active_tools, tool_directive=tool_directive, sys_content=sys_content))
    elif sys_content:
        segs.extend([
            ("special", "<|im_start|>"),
            ("text", f"system\n{sys_content}"),
            ("special", "<|im_end|>"),
            ("text", "\n"),
        ])

    body_msgs = norm[start_idx:]
    # Track last real user query index (for Qwen3.5 preserve_thinking alignment)
    last_query_idx = len(body_msgs) - 1
    for i in range(len(body_msgs) - 1, -1, -1):
        if body_msgs[i]["role"] == "user":
            c = _extract_text_content(body_msgs[i].get("content")).strip()
            if not (c.startswith("<tool_response>") and c.endswith("</tool_response>")):
                last_query_idx = i
                break

    for i, m in enumerate(body_msgs):
        role = m["role"]
        content = _extract_text_content(m.get("content")).strip()
        if role == "user":
            segs.extend([
                ("special", "<|im_start|>"),
                ("text", f"user\n{content}"),
                ("special", "<|im_end|>"),
                ("text", "\n"),
            ])
        elif role == "assistant":
            segs.append(("special", "<|im_start|>"))
            segs.append(("text", "assistant\n"))
            reasoning = str(m.get("reasoning_content") or m.get("reasoning") or "").strip()
            # Always preserve <think>...</think> block (matches GGUF preserve_thinking=true default
            # and keeps multi-turn prompt prefixes strictly append-only for KV+DeltaNet reuse)
            segs.append(("special", "<think>"))
            segs.append(("text", f"\n{reasoning}\n"))
            segs.append(("special", "</think>"))
            segs.append(("text", "\n\n"))
            if content:
                segs.append(("text", content))
            tcs = m.get("tool_calls")
            if isinstance(tcs, list) and tcs:
                _append_assistant_tool_call_segments(segs, tcs, has_prefix_content=bool(content))
            segs.extend([
                ("special", "<|im_end|>"),
                ("text", "\n"),
            ])
        elif role == "tool":
            prev_is_tool = i > 0 and body_msgs[i - 1]["role"] == "tool"
            next_is_tool = (i + 1) < len(body_msgs) and body_msgs[i + 1]["role"] == "tool"
            if not prev_is_tool:
                segs.append(("special", "<|im_start|>"))
                segs.append(("text", "user"))
            segs.append(("text", "\n"))
            segs.append(("special", "<tool_response>"))
            segs.append(("text", f"\n{content}\n"))
            segs.append(("special", "</tool_response>"))
            if not next_is_tool:
                segs.append(("special", "<|im_end|>"))
                segs.append(("text", "\n"))

    # Assistant generation prompt
    segs.append(("special", "<|im_start|>"))
    segs.append(("text", "assistant\n"))
    if think:
        segs.append(("special", "<think>"))
        segs.append(("text", "\n"))
    else:
        segs.append(("special", "<think>"))
        segs.append(("text", "\n\n"))
        segs.append(("special", "</think>"))
        segs.append(("text", "\n\n"))
    return segs


_MISTRAL3_TOOL_CALL_INSTRUCTIONS = (
    "You have access to tools that you can use to fetch information or perform actions. "
    "When a user request requires live or external information covered by an available tool, "
    "do NOT answer from memory — respond ONLY with a JSON tool call inside <tool_call> tags:\n"
    '<tool_call>\n{"name": "function_name", "arguments": {"arg": "value"}}\n</tool_call>'
)


def _build_mistral3_chat_segments(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
) -> list[tuple[str, str]]:
    """Render OpenAI chat messages + tools into native Mistral 3 / Tekken segments.

    Follows the exact Ministral-3 / Mistral 3 GGUF chat template:
      <s>[SYSTEM_PROMPT]...[/SYSTEM_PROMPT][AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS]
      [INST]user[/INST]assistant[TOOL_CALLS]name[ARGS]{...}</s>[TOOL_RESULTS]...[/TOOL_RESULTS]
    """
    active_tools, tool_directive = _resolve_tool_choice(tools, tool_choice, tool_format="mistral3")
    segs: list[tuple[str, str]] = [("special", "<s>")]

    raw_msgs: list[dict[str, Any]] = []
    for raw in messages or []:
        if not isinstance(raw, dict):
            continue
        m = dict(raw)
        role = str(m.get("role") or "user").strip().lower()
        if role == "developer":
            role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            role = "user"
        m["role"] = role
        raw_msgs.append(m)

    leading_sys_parts: list[str] = []
    idx = 0
    while idx < len(raw_msgs) and raw_msgs[idx]["role"] == "system":
        txt = _extract_text_content(raw_msgs[idx].get("content")).strip()
        if txt:
            leading_sys_parts.append(txt)
        idx += 1

    if active_tools:
        leading_sys_parts.append(_MISTRAL3_TOOL_CALL_INSTRUCTIONS)
    if tool_directive:
        leading_sys_parts.append(tool_directive)
    if leading_sys_parts:
        segs.extend([
            ("special", "[SYSTEM_PROMPT]"),
            ("text", "\n\n".join(leading_sys_parts)),
            ("special", "[/SYSTEM_PROMPT]"),
        ])

    avail_emitted = False

    def _emit_available_tools() -> None:
        nonlocal avail_emitted
        if active_tools and not avail_emitted:
            segs.append(("special", "[AVAILABLE_TOOLS]"))
            segs.append(("text", json.dumps(active_tools, ensure_ascii=False)))
            segs.append(("special", "[/AVAILABLE_TOOLS]"))
            avail_emitted = True

    for m in raw_msgs[idx:]:
        role = m["role"]
        content = _extract_text_content(m.get("content"))
        if role == "user":
            _emit_available_tools()
            segs.extend([
                ("special", "[INST]"),
                ("text", content),
                ("special", "[/INST]"),
            ])
        elif role == "assistant":
            if content:
                segs.append(("text", content))
            tcs = m.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    fn_name = str(fn.get("name") or "").strip()
                    if not fn_name:
                        continue
                    args_obj = _parse_assistant_tc_args(fn.get("arguments"))
                    args_json = json.dumps(args_obj, ensure_ascii=False)
                    segs.extend([
                        ("special", "[TOOL_CALLS]"),
                        ("text", fn_name),
                        ("special", "[ARGS]"),
                        ("text", args_json),
                    ])
            segs.append(("special", "</s>"))
        elif role == "tool":
            segs.extend([
                ("special", "[TOOL_RESULTS]"),
                ("text", content),
                ("special", "[/TOOL_RESULTS]"),
            ])
        elif role == "system":
            if content.strip():
                segs.extend([
                    ("special", "[SYSTEM_PROMPT]"),
                    ("text", content.strip()),
                    ("special", "[/SYSTEM_PROMPT]"),
                ])

    if active_tools and not avail_emitted:
        _emit_available_tools()

    return segs


def _format_tool_call_item(name: str, args_obj: Any) -> dict[str, Any]:
    if isinstance(args_obj, str):
        s = args_obj.strip()
        if not s:
            args_str = "{}"
        else:
            parsed = None
            for strict in (True, False):
                try:
                    parsed = json.loads(s, strict=strict)
                    break
                except Exception:
                    pass
            if parsed is not None:
                args_str = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
            else:
                args_str = json.dumps({"raw": args_obj}, ensure_ascii=False, separators=(",", ":"))
    else:
        args_str = json.dumps(args_obj if args_obj is not None else {}, ensure_ascii=False, separators=(",", ":"))
    return {
        "id": f"call_{uuid.uuid4().hex[:12]}",
        "type": "function",
        "function": {"name": str(name), "arguments": args_str},
    }


def _parse_xml_function_calls(
    body: str,
    param_schemas: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Parse one or more Qwen3.5 <function=NAME><parameter=K>V</parameter></function> blocks."""
    matches = list(_FUNC_BLOCK_RE.finditer(body))
    if not matches:
        # Handle truncated closing </function> if a complete parameter or empty call exists
        m_unclosed = _FUNC_UNCLOSED_RE.search(body)
        if m_unclosed:
            matches = [m_unclosed]
    calls: list[dict[str, Any]] = []
    for fm in matches:
        fn_name = fm.group(1).strip()
        if not fn_name:
            continue
        fn_body = fm.group(2)
        p_schemas = param_schemas.get(fn_name, {})
        args: dict[str, Any] = {}
        p_matches = list(_PARAM_SAFE_RE.finditer(fn_body))
        if not p_matches and "<parameter=" in fn_body:
            p_matches = list(_PARAM_FALLBACK_RE.finditer(fn_body))
        for pm in p_matches:
            pname = pm.group(1).strip()
            if not pname:
                continue
            args[pname] = _coerce_xml_param_value(pm.group(2), p_schemas.get(pname))
        calls.append(_format_tool_call_item(fn_name, args))
    return calls


def _parse_json_tool_objects(
    raw_body: str,
    param_schemas: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Parse one or more JSON tool call objects (handling fences and raw multiline strings)."""
    body = raw_body.strip()
    if body.startswith("```"):
        body = re.sub(r"^```(?:json)?\s*", "", body)
        body = re.sub(r"\s*```$", "", body).strip()
    objs: list[Any] = []
    parsed_whole = False
    for strict in (True, False):
        try:
            val = json.loads(body, strict=strict)
            objs = val if isinstance(val, list) else [val]
            parsed_whole = True
            break
        except Exception:
            pass
    if not parsed_whole:
        decoder = json.JSONDecoder(strict=False)
        pos = 0
        n = len(body)
        while pos < n:
            while pos < n and body[pos] not in "{[":
                pos += 1
            if pos >= n:
                break
            try:
                val, end = decoder.raw_decode(body, pos)
            except Exception:
                pos += 1
                continue
            if isinstance(val, list):
                objs.extend(val)
            else:
                objs.append(val)
            pos = end
    calls: list[dict[str, Any]] = []
    for obj in objs:
        if not isinstance(obj, dict):
            continue
        fn = obj.get("function") if isinstance(obj.get("function"), dict) else obj
        name = str(fn.get("name") or fn.get("method") or fn.get("tool") or fn.get("function_name") or "").strip()
        if not name:
            if param_schemas and obj:
                obj_keys = set(obj.keys())
                matched = [
                    tname for tname, props in param_schemas.items()
                    if props and obj_keys.issubset(props.keys())
                ]
                if len(matched) == 1:
                    calls.append(_format_tool_call_item(matched[0], obj))
            continue
        args = fn.get("arguments", fn.get("parameters", fn.get("params", fn.get("args", {}))))
        calls.append(_format_tool_call_item(name, args))
    return calls


def _parse_mistral_tool_calls_detailed(
    text: str,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]], int]:
    """Extract Mistral 3 Tekken `[TOOL_CALLS]name[ARGS]{...}` and `[TOOL_CALLS][{...}]` blocks.

    Returns ``(cleaned_text, calls, dropped_tool_calls)``. Truncated or unparseable JSON
    after ``[ARGS]`` is never coerced into a fake call; it is counted in ``dropped_tool_calls``.
    """
    if not text or "[TOOL_CALLS]" not in text:
        return text, [], 0
    param_schemas = _build_tool_param_schemas(tools)
    first_idx = text.find("[TOOL_CALLS]")
    prefix = text[:first_idx].strip()
    segments = text[first_idx:].split("[TOOL_CALLS]")[1:]
    calls: list[dict[str, Any]] = []
    dropped = 0
    decoder = json.JSONDecoder(strict=False)

    for seg in segments:
        s = seg.strip()
        if not s:
            continue
        if "[ARGS]" in s:
            head, raw_args = s.split("[ARGS]", 1)
            call_id = ""
            if "[CALL_ID]" in head:
                fn_name, call_id = head.split("[CALL_ID]", 1)
                fn_name = fn_name.strip()
                call_id = call_id.strip()
            else:
                fn_name = head.strip()
            if not fn_name:
                dropped += 1
                continue
            args_s = raw_args.strip()
            for stop_tok in ("</s>", "[/TOOL_CALLS]"):
                if stop_tok in args_s:
                    args_s = args_s.split(stop_tok, 1)[0].strip()
            if not args_s:
                dropped += 1
                continue
            try:
                val, _ = decoder.raw_decode(args_s)
                if not isinstance(val, dict):
                    dropped += 1
                    continue
                args_obj: Any = val
            except Exception:
                dropped += 1
                continue
            item = _format_tool_call_item(fn_name, args_obj)
            if call_id:
                item["id"] = call_id
            calls.append(item)
        else:
            body = s
            for stop_tok in ("</s>", "[/TOOL_CALLS]"):
                if stop_tok in body:
                    body = body.split(stop_tok, 1)[0].strip()
            parsed_objs = _parse_json_tool_objects(body, param_schemas=param_schemas)
            if parsed_objs:
                calls.extend(parsed_objs)
            elif body and (body.startswith("{") or body.startswith("[")):
                dropped += 1

    if not calls:
        return (prefix if dropped > 0 else text), [], dropped
    return prefix, calls, dropped


def _parse_mistral_tool_calls(
    text: str,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    cleaned, calls, _dropped = _parse_mistral_tool_calls_detailed(text, tools=tools)
    return cleaned, calls


def _parse_tool_calls_detailed(
    text: str,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]], int]:
    """Extract XML/JSON and Mistral 3 `[TOOL_CALLS]`/`[ARGS]` blocks into OpenAI tool_calls.

    Returns ``(cleaned_text, calls, dropped_tool_calls)`` so callers can signal
    ``finish_reason="tool_call_parse_error"`` when a truncated/malformed call was dropped.
    """
    if not text:
        return "", [], 0
    param_schemas = _build_tool_param_schemas(tools)
    offered_names = set(param_schemas.keys())
    calls: list[dict[str, Any]] = []
    remove_spans: list[tuple[int, int]] = []
    dropped = 0

    # 1. Closed <tool_call>...</tool_call> blocks
    last_end = 0
    for m in _TOOL_CALL_BLOCK_RE.finditer(text):
        body = m.group(1)
        block_calls: list[dict[str, Any]] = []
        if "<function=" in body:
            block_calls = _parse_xml_function_calls(body, param_schemas)
        if not block_calls and "{" in body:
            block_calls = _parse_json_tool_objects(body, param_schemas=param_schemas)
        if block_calls:
            calls.extend(block_calls)
            remove_spans.append((m.start(), m.end()))
        else:
            bstrip = body.strip()
            if bstrip.startswith("{") or bstrip.startswith("[") or "<function=" in bstrip.lower():
                dropped += 1
                remove_spans.append((m.start(), m.end()))
        last_end = m.end()

    # 2. Trailing unclosed <tool_call>... at EOF (e.g. truncated right before </tool_call>)
    tail = text[last_end:]
    if "<tool_call>" in tail:
        m_un = _TOOL_CALL_UNCLOSED_RE.search(tail)
        if m_un:
            body = m_un.group(1)
            block_calls = []
            if "<function=" in body and ("</function>" in body or "</parameter>" in body):
                block_calls = _parse_xml_function_calls(body, param_schemas)
            elif "{" in body and "}" in body:
                block_calls = _parse_json_tool_objects(body, param_schemas=param_schemas)
            if block_calls:
                calls.extend(block_calls)
                remove_spans.append((last_end + m_un.start(), len(text)))
            else:
                bstrip = body.strip()
                if bstrip.startswith("{") or bstrip.startswith("[") or "<function=" in bstrip.lower():
                    dropped += 1
                    remove_spans.append((last_end + m_un.start(), len(text)))

    # 3. Bare <function=NAME>...</function> outside <tool_call> tags
    if not calls and "<function=" in text:
        for fm in _FUNC_BLOCK_RE.finditer(text):
            fn_name = fm.group(1).strip()
            if offered_names and fn_name not in offered_names:
                continue
            block_calls = _parse_xml_function_calls(fm.group(0), param_schemas)
            if block_calls:
                calls.extend(block_calls)
                remove_spans.append((fm.start(), fm.end()))

    # 4. Mistral 3 Tekken [TOOL_CALLS]name[ARGS]{...} or [TOOL_CALLS][{...}]
    if not calls and "[TOOL_CALLS]" in text:
        return _parse_mistral_tool_calls_detailed(text, tools=tools)

    # 5. Bare Mistral / Anima `name[ARGS]{...}` when `[TOOL_CALLS]` control token was omitted/stripped
    if not calls and "[ARGS]" in text:
        decoder = json.JSONDecoder(strict=False)
        bare_re = re.compile(r"([A-Za-z_][A-Za-z0-9_.\-]*)\[ARGS\]\s*")
        matches = list(bare_re.finditer(text))
        for idx_m, bm in enumerate(matches):
            fn_name = bm.group(1).strip()
            if offered_names and fn_name not in offered_names:
                continue
            rest_start = bm.end()
            next_start = matches[idx_m + 1].start() if idx_m + 1 < len(matches) else len(text)
            seg = text[rest_start:next_start].strip()
            for stop_tok in ("</s>", "[/TOOL_CALLS]"):
                if stop_tok in seg:
                    seg = seg.split(stop_tok, 1)[0].strip()
            if not seg:
                dropped += 1
                remove_spans.append((bm.start(), next_start))
                continue
            try:
                val, consumed = decoder.raw_decode(seg)
                if not isinstance(val, dict):
                    dropped += 1
                    remove_spans.append((bm.start(), next_start))
                    continue
                args_obj: Any = val
                ws_off = text.find(seg[0], rest_start, next_start)
                span_end = (ws_off + consumed) if ws_off != -1 else next_start
            except Exception:
                dropped += 1
                remove_spans.append((bm.start(), next_start))
                continue
            calls.append(_format_tool_call_item(fn_name, args_obj))
            remove_spans.append((bm.start(), span_end))

    if not calls and dropped == 0:
        return text, [], 0

    # Remove only matched spans so unmatched text is preserved intact
    out_parts: list[str] = []
    cur = 0
    for s, e in sorted(remove_spans):
        if s > cur:
            out_parts.append(text[cur:s])
        cur = max(cur, e)
    if cur < len(text):
        out_parts.append(text[cur:])
    cleaned = "".join(out_parts).strip()
    return cleaned, calls, dropped


def _parse_tool_calls(
    text: str,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Extract Bonsai 2.5 / Qwen3.5 XML/JSON and Mistral 3 [TOOL_CALLS] blocks into OpenAI tool_calls."""
    cleaned, calls, _dropped = _parse_tool_calls_detailed(text, tools=tools)
    return cleaned, calls


class _StreamToolParser:
    """Incremental SSE parser separating reasoning_content, content, and tool_calls.

    Never leaks partial <tool_call>, <function=, [TOOL_CALLS], bare name[ARGS], or </think> tags
    into delta.content, and emits each parsed OpenAI tool_call immediately when its delimiter completes.
    """

    _OPEN_GUARD = 12  # max(len("<tool_call>"), len("<function="), len("[TOOL_CALLS]"))
    _BARE_ARGS_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_.\-]*)\[ARGS\]")
    _TRAILING_BARE_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]*(?:\[(?:A(?:R(?:G(?:S)?)?)?)?)?$")

    def __init__(self, tools: list[dict[str, Any]] | None = None, started_in_think: bool = False) -> None:
        self.tools = tools
        self._offered_names: set[str] = set(_build_tool_param_schemas(tools).keys()) if tools else set()
        self._open_prefixes: tuple[str, ...] = (
            "<tool_call>",
            "<function=",
            "[TOOL_CALLS]",
            *(f"{name}[ARGS]" for name in sorted(self._offered_names)),
        )
        self.in_think = bool(started_in_think)
        self.in_tool_call = False
        self._tc_end_tag = "</tool_call>"
        self._buf = ""
        self.emitted_content = False
        self.emitted_tool_calls = 0
        self.dropped_tool_calls = 0

    def _find_bare_args(self, text: str, start_at: int = 0) -> re.Match[str] | None:
        for bm in self._BARE_ARGS_RE.finditer(text, start_at):
            if not self._offered_names or bm.group(1) in self._offered_names:
                return bm
        return None

    def _trailing_hold_len(self, text: str) -> int:
        hold = 0
        for tag in self._open_prefixes:
            lim = min(len(text), len(tag) - 1)
            for k in range(lim, hold, -1):
                if text.endswith(tag[:k]):
                    hold = k
                    break
        if not self._offered_names:
            m_tail = self._TRAILING_BARE_IDENT_RE.search(text)
            if m_tail:
                tail_len = min(len(m_tail.group(0)), 64)
                if tail_len > hold:
                    hold = tail_len
        return hold

    def feed(self, chunk: str) -> list[tuple[str, Any]]:
        if not chunk:
            return []
        events: list[tuple[str, Any]] = []
        self._buf += chunk

        if self.in_think:
            end_idx = self._buf.find("</think>")
            if end_idx >= 0:
                before = self._buf[:end_idx]
                if before:
                    events.append(("reasoning", before))
                self._buf = self._buf[end_idx + len("</think>"):].lstrip("\r\n")
                self.in_think = False
            else:
                keep = len("</think>") - 1
                if len(self._buf) > keep:
                    events.append(("reasoning", self._buf[:-keep]))
                    self._buf = self._buf[-keep:]
                return events

        if not self.tools:
            if self._buf:
                events.append(("content", self._buf))
                self.emitted_content = True
                self._buf = ""
            return events

        decoder = json.JSONDecoder(strict=False)
        while self._buf:
            if not self.in_tool_call:
                idx_tc = self._buf.find("<tool_call>")
                idx_fn = self._buf.find("<function=")
                idx_mc = self._buf.find("[TOOL_CALLS]")
                m_bare = self._find_bare_args(self._buf)
                idx_bare = m_bare.start() if m_bare is not None else -1
                starts = [i for i in (idx_tc, idx_fn, idx_mc, idx_bare) if i >= 0]
                if starts:
                    pos = min(starts)
                    prefix = self._buf[:pos]
                    if prefix and (self.emitted_content or prefix.strip()):
                        events.append(("content", prefix))
                        self.emitted_content = True
                    self._buf = self._buf[pos:]
                    self.in_tool_call = True
                    if pos == idx_tc:
                        self._tc_end_tag = "</tool_call>"
                    elif pos == idx_fn:
                        self._tc_end_tag = "</function>"
                    elif pos == idx_mc:
                        self._tc_end_tag = "[TOOL_CALLS]"
                    else:
                        self._tc_end_tag = "[BARE_ARGS]"
                    continue
                # Hold back tail so a partial tag or bare `name[ARGS]` split across chunks cannot leak
                hold = self._trailing_hold_len(self._buf)
                safe_n = len(self._buf) - hold
                if safe_n > 0:
                    safe = self._buf[:safe_n]
                    if self.emitted_content or safe.strip():
                        events.append(("content", safe))
                        self.emitted_content = True
                        self._buf = self._buf[safe_n:]
                    elif len(self._buf) > max(32, hold):
                        # Long leading whitespace with no tag
                        events.append(("content", safe))
                        self.emitted_content = True
                        self._buf = self._buf[safe_n:]
                break
            else:
                if self._tc_end_tag == "[BARE_ARGS]":
                    bm = self._find_bare_args(self._buf)
                    if bm is None or bm.start() != 0:
                        self.in_tool_call = False
                        continue
                    fn_name = bm.group(1).strip()
                    rest_start = bm.end()
                    ws_len = len(self._buf[rest_start:]) - len(self._buf[rest_start:].lstrip())
                    arg_pos = rest_start + ws_len
                    after = self._buf[arg_pos:]
                    if not after:
                        break
                    for stop_tok in ("</s>", "[/TOOL_CALLS]"):
                        if after.startswith(stop_tok):
                            # Empty arguments followed by stop token -> unreadable/truncated call
                            self.dropped_tool_calls += 1
                            self._buf = self._buf[arg_pos + len(stop_tok):]
                            self.in_tool_call = False
                            break
                    else:
                        if after.startswith("{"):
                            try:
                                val, consumed = decoder.raw_decode(after)
                            except json.JSONDecodeError:
                                # Check if a later delimiter/call already started; otherwise wait for more chunks
                                next_delims = [
                                    d for d in (
                                        self._buf.find("[TOOL_CALLS]", arg_pos),
                                        self._buf.find("<tool_call>", arg_pos),
                                        self._buf.find("</s>", arg_pos),
                                        self._buf.find("[/TOOL_CALLS]", arg_pos),
                                    ) if d >= 0
                                ]
                                next_bm = self._find_bare_args(self._buf, arg_pos)
                                if next_bm is not None:
                                    next_delims.append(next_bm.start())
                                if not next_delims:
                                    break
                                cut = min(next_delims)
                                block = self._buf[:cut]
                                self._buf = self._buf[cut:]
                                self.in_tool_call = False
                                cleaned, calls, dropped = _parse_tool_calls_detailed(block, tools=self.tools)
                                self.dropped_tool_calls += dropped
                                if cleaned:
                                    events.append(("content", cleaned))
                                    self.emitted_content = True
                                for tc in calls:
                                    events.append(("tool_call", tc))
                                    self.emitted_tool_calls += 1
                                continue
                            if isinstance(val, dict):
                                events.append(("tool_call", _format_tool_call_item(fn_name, val)))
                                self.emitted_tool_calls += 1
                            else:
                                self.dropped_tool_calls += 1
                            self._buf = self._buf[arg_pos + consumed:]
                            self.in_tool_call = False
                            continue
                        # Non-JSON token right after `[ARGS]`: wait for next delimiter or finalize() to drop
                        next_delims = [
                            d for d in (
                                self._buf.find("[TOOL_CALLS]", arg_pos),
                                self._buf.find("<tool_call>", arg_pos),
                                self._buf.find("</s>", arg_pos),
                                self._buf.find("[/TOOL_CALLS]", arg_pos),
                            ) if d >= 0
                        ]
                        next_bm = self._find_bare_args(self._buf, arg_pos)
                        if next_bm is not None:
                            next_delims.append(next_bm.start())
                        if not next_delims:
                            break
                        cut = min(next_delims)
                        self._buf = self._buf[cut:]
                        self.dropped_tool_calls += 1
                        self.in_tool_call = False
                        continue
                    continue
                if self._tc_end_tag == "[TOOL_CALLS]":
                    next_mc = self._buf.find("[TOOL_CALLS]", len("[TOOL_CALLS]"))
                    if next_mc < 0:
                        break
                    block = self._buf[:next_mc]
                    self._buf = self._buf[next_mc:]
                    cleaned, calls, dropped = _parse_tool_calls_detailed(block, tools=self.tools)
                    self.dropped_tool_calls += dropped
                    if cleaned:
                        events.append(("content", cleaned))
                        self.emitted_content = True
                    if calls:
                        for tc in calls:
                            events.append(("tool_call", tc))
                            self.emitted_tool_calls += 1
                    elif dropped == 0:
                        events.append(("content", block))
                        self.emitted_content = True
                    continue
                end_pos = self._buf.find(self._tc_end_tag)
                if end_pos < 0:
                    break
                block_end = end_pos + len(self._tc_end_tag)
                block = self._buf[:block_end]
                self._buf = self._buf[block_end:]
                self.in_tool_call = False
                cleaned, calls, dropped = _parse_tool_calls_detailed(block, tools=self.tools)
                self.dropped_tool_calls += dropped
                if cleaned:
                    events.append(("content", cleaned))
                    self.emitted_content = True
                if calls:
                    for tc in calls:
                        events.append(("tool_call", tc))
                        self.emitted_tool_calls += 1
                elif dropped == 0:
                    events.append(("content", block))
                    self.emitted_content = True
        return events

    def finalize(self) -> list[tuple[str, Any]]:
        events: list[tuple[str, Any]] = []
        if not self._buf:
            return events
        rem = self._buf
        self._buf = ""
        if self.in_think:
            events.append(("reasoning", rem))
            return events
        if self.tools:
            cleaned, calls, dropped = _parse_tool_calls_detailed(rem, tools=self.tools)
            self.dropped_tool_calls += dropped
            if calls or dropped > 0:
                if cleaned:
                    events.append(("content", cleaned))
                    self.emitted_content = True
                for tc in calls:
                    events.append(("tool_call", tc))
                    self.emitted_tool_calls += 1
                return events
            if self.emitted_tool_calls > 0 and not rem.strip():
                return events
        if rem:
            events.append(("content", rem))
            self.emitted_content = True
        return events


def _sample_top_p(logits_ptr, vocab: int, temperature: float, top_p: float, rng: random.Random) -> int:
    """Fast top-k=64 -> top-p temperature sampler over ctypes float* logits (zero numpy dep)."""
    arr = ctypes.cast(logits_ptr, ctypes.POINTER(ctypes.c_float))
    # Find top-64 candidates in one pass using a small thresholded list
    k = 64
    top_vals = [-1e30] * k
    top_ids = [0] * k
    min_val = -1e30
    min_idx = 0
    for i in range(vocab):
        v = arr[i]
        if v > min_val:
            top_vals[min_idx] = v
            top_ids[min_idx] = i
            mv = top_vals[0]
            mi = 0
            for j in range(1, k):
                if top_vals[j] < mv:
                    mv = top_vals[j]
                    mi = j
            min_val = mv
            min_idx = mi
    pairs = sorted(zip(top_vals, top_ids), reverse=True)
    max_v = pairs[0][0]
    inv_t = 1.0 / max(1e-5, temperature)
    probs: list[tuple[float, int]] = []
    s = 0.0
    for v, tid in pairs:
        p = math.exp((v - max_v) * inv_t)
        probs.append((p, tid))
        s += p
    if s <= 0.0:
        return pairs[0][1]
    cum = 0.0
    kept: list[tuple[float, int]] = []
    for p, tid in probs:
        pn = p / s
        kept.append((pn, tid))
        cum += pn
        if cum >= top_p:
            break
    r = rng.random() * cum
    acc = 0.0
    for pn, tid in kept:
        acc += pn
        if r <= acc:
            return tid
    return kept[-1][1]


_GGUF_SCALAR_SIZES: dict[int, int] = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}


def read_gguf_kv_meta(model_path: str) -> dict[str, Any]:
    """Read lightweight architecture, context, RoPE/YaRN, and KV geometry from a GGUF header (<1 ms).

    Skips tokenizer and large array payloads cleanly without loading tensor data.
    Returns {} if the file does not exist or is not a valid GGUF header.
    """
    p = Path(model_path)
    if not p.is_file():
        return {}
    try:
        model_bytes = p.stat().st_size
        with p.open("rb") as fh:
            if fh.read(4) != b"GGUF":
                return {}
            ver, _n_tensors, n_kv = struct.unpack("<IQQ", fh.read(20))
            if ver < 2 or n_kv > 1_000_000:
                return {}

            def _rstr() -> str:
                n = struct.unpack("<Q", fh.read(8))[0]
                return fh.read(n).decode("utf-8", errors="replace")

            def _skip_val(vt: int) -> None:
                if vt in _GGUF_SCALAR_SIZES:
                    fh.seek(_GGUF_SCALAR_SIZES[vt], os.SEEK_CUR)
                elif vt == 8:
                    n = struct.unpack("<Q", fh.read(8))[0]
                    fh.seek(n, os.SEEK_CUR)
                elif vt == 9:
                    et, cnt = struct.unpack("<IQ", fh.read(12))
                    if et in _GGUF_SCALAR_SIZES:
                        fh.seek(cnt * _GGUF_SCALAR_SIZES[et], os.SEEK_CUR)
                    else:
                        for _ in range(cnt):
                            _skip_val(et)
                else:
                    raise ValueError(f"unsupported gguf value type {vt}")

            def _rval(vt: int) -> Any:
                if vt == 0:
                    return struct.unpack("<B", fh.read(1))[0]
                if vt == 1:
                    return struct.unpack("<b", fh.read(1))[0]
                if vt == 2:
                    return struct.unpack("<H", fh.read(2))[0]
                if vt == 3:
                    return struct.unpack("<h", fh.read(2))[0]
                if vt == 4:
                    return struct.unpack("<I", fh.read(4))[0]
                if vt == 5:
                    return struct.unpack("<i", fh.read(4))[0]
                if vt == 6:
                    return struct.unpack("<f", fh.read(4))[0]
                if vt == 7:
                    return bool(struct.unpack("<B", fh.read(1))[0])
                if vt == 8:
                    return _rstr()
                if vt == 10:
                    return struct.unpack("<Q", fh.read(8))[0]
                if vt == 11:
                    return struct.unpack("<q", fh.read(8))[0]
                if vt == 12:
                    return struct.unpack("<d", fh.read(8))[0]
                _skip_val(vt)
                return None

            raw: dict[str, Any] = {}
            wanted_suffixes = (
                "general.architecture",
                "general.name",
                ".context_length",
                ".block_count",
                ".embedding_length",
                ".attention.head_count",
                ".attention.head_count_kv",
                ".attention.key_length",
                ".full_attention_interval",
                ".rope.scaling.type",
                ".rope.scaling.factor",
                ".rope.scaling.original_context_length",
                ".rope.scaling.llama_4_scaling_beta",
                ".attention.llama_4_scaling_beta",
                ".ssm.conv_kernel",
                ".ssm.state_size",
                ".ssm.group_count",
                ".ssm.time_step_rank",
                ".ssm.inner_size",
            )
            for _ in range(n_kv):
                k = _rstr()
                vt = struct.unpack("<I", fh.read(4))[0]
                if k in ("general.architecture", "general.name") or any(k.endswith(s) for s in wanted_suffixes):
                    raw[k] = _rval(vt)
                else:
                    _skip_val(vt)
    except Exception:
        return {}

    arch = str(raw.get("general.architecture") or "").strip().lower()
    pfx = f"{arch}." if arch else ""
    n_layer = int(raw.get(f"{pfx}block_count") or 0)
    n_embd = int(raw.get(f"{pfx}embedding_length") or 0)
    n_head = int(raw.get(f"{pfx}attention.head_count") or 0)
    n_head_kv = int(raw.get(f"{pfx}attention.head_count_kv") or 0)
    head_dim = int(raw.get(f"{pfx}attention.key_length") or (n_embd // n_head if n_embd and n_head else 0))
    n_ctx_train = int(raw.get(f"{pfx}context_length") or 0)
    is_hybrid = arch == "qwen35"
    fa_interval = int(raw.get(f"{pfx}full_attention_interval") or (4 if is_hybrid else 1))
    if is_hybrid and fa_interval > 0 and n_layer > 0:
        n_attn = n_layer // fa_interval
    else:
        n_attn = n_layer
    n_rec = max(0, n_layer - n_attn)
    rope_scaling_type = str(raw.get(f"{pfx}rope.scaling.type") or "none").strip().lower()
    d_state = int(raw.get(f"{pfx}ssm.state_size") or 0)
    dt_rank = int(raw.get(f"{pfx}ssm.time_step_rank") or 0)
    n_group = int(raw.get(f"{pfx}ssm.group_count") or 0)
    conv_k = int(raw.get(f"{pfx}ssm.conv_kernel") or 4)
    d_inner = int(raw.get(f"{pfx}ssm.inner_size") or (d_state * dt_rank))
    key_dim = d_state * n_group
    conv_ch = (2 * key_dim + d_inner) if is_hybrid else 0
    return {
        "arch": arch,
        "name": str(raw.get("general.name") or ""),
        "model_bytes": int(model_bytes),
        "n_layer": n_layer,
        "n_embd": n_embd,
        "n_head": n_head,
        "n_head_kv": n_head_kv,
        "head_dim": head_dim,
        "n_attn": n_attn,
        "n_rec": n_rec,
        "n_ctx_train": n_ctx_train,
        "rope_scaling_type": rope_scaling_type,
        "has_yarn": rope_scaling_type == "yarn",
        "yarn_factor": float(raw.get(f"{pfx}rope.scaling.factor") or 1.0),
        "yarn_orig_ctx": int(raw.get(f"{pfx}rope.scaling.original_context_length") or 0),
        "llama4_beta": float(
            raw.get(f"{pfx}rope.scaling.llama_4_scaling_beta")
            or raw.get(f"{pfx}attention.llama_4_scaling_beta")
            or 0.0
        ),
        "conv_k": conv_k,
        "conv_ch": conv_ch,
        "d_state": d_state,
        "dt_rank": dt_rank,
    }


def kv_bytes_per_token_for_geometry(
    n_attn: int, n_head_kv: int, head_dim: int, kv_quant: str = "fp16"
) -> tuple[int, int, str]:
    """Return ``(active_bytes_per_token, fp16_bytes_per_token, effective_kv_quant)`` for 1 slot."""
    na = max(0, int(n_attn))
    hk = max(0, int(n_head_kv))
    hd = max(0, int(head_dim))
    fp16_bpt = 4 * na * hk * hd
    can_tq2 = hd >= 8 and hd <= 512 and (hd & (hd - 1)) == 0
    req = (kv_quant or "fp16").strip().lower()
    if req == "tq2" and can_tq2:
        tq2_bpt = 2 * na * hk * ((hd >> 2) + 2)
        return tq2_bpt, fp16_bpt, "tq2"
    return fp16_bpt, fp16_bpt, "fp16"


def query_free_ram_bytes() -> tuple[int, int]:
    """Return ``(available_ram_bytes, total_ram_bytes)`` on Linux/POSIX."""
    try:
        avail_kib = 0
        total_kib = 0
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    avail_kib = int(line.split()[1])
                elif line.startswith("MemTotal:"):
                    total_kib = int(line.split()[1])
        if total_kib > 0:
            return (avail_kib or total_kib) * 1024, total_kib * 1024
    except OSError:
        pass
    try:
        ps = int(os.sysconf("SC_PAGE_SIZE"))
        tot = int(os.sysconf("SC_PHYS_PAGES")) * ps
        av = int(os.sysconf("SC_AVPHYS_PAGES")) * ps
        return av, tot
    except Exception:
        return 0, 0


_WIN_DLL_HANDLES: list[Any] = []


def register_windows_dll_dirs(*lib_paths: str | None) -> list[str]:
    """Ensure Python 3.8+ on Windows can resolve sibling and CUDA Toolkit DLLs (R6).

    Python on Windows ignores ``PATH`` when calling ``ctypes.CDLL()``, so
    ``libawzeal_cuda.dll`` fails to load ``cublas64_12.dll`` / ``cublasLt64_12.dll`` /
    ``cudart64_12.dll`` unless those directories are registered via
    ``os.add_dll_directory``.
    """
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return []
    candidates: list[Path] = []
    for lp in lib_paths:
        if lp:
            try:
                p = Path(lp).expanduser().resolve()
                candidates.append(p.parent if p.suffix else p)
            except OSError:
                pass
    for env_k in sorted(os.environ.keys(), reverse=True):
        if env_k == "CUDA_PATH" or env_k.startswith("CUDA_PATH_V"):
            val = os.environ.get(env_k, "").strip()
            if val:
                candidates.append(Path(val) / "bin")
    nv_root = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA"
    if nv_root.is_dir():
        for ver_dir in sorted(nv_root.iterdir(), reverse=True):
            if (ver_dir / "bin").is_dir():
                candidates.append(ver_dir / "bin")
    for raw_entry in os.environ.get("PATH", "").split(os.pathsep):
        entry = raw_entry.strip().strip('"')
        if not entry:
            continue
        p = Path(entry)
        if p.is_dir() and (
            any(p.glob("cublas64_*.dll"))
            or any(p.glob("cudart64_*.dll"))
            or any(p.glob("libawzeal_*.dll"))
        ):
            candidates.append(p)
    added: list[str] = []
    seen: set[str] = set()
    for d in candidates:
        try:
            key = str(d.resolve())
        except OSError:
            key = str(d)
        if key in seen or not d.is_dir():
            continue
        seen.add(key)
        try:
            _WIN_DLL_HANDLES.append(os.add_dll_directory(key))
            added.append(key)
        except OSError:
            pass
    return added


def default_cpu_threads() -> int:
    """Auto-size CPU worker threads to available cores (N49).

    Never oversubscribes a small CPU (e.g. 4-core VM -> 4 threads, not 8).
    Honors explicit ``AWZEAL_THREADS`` (> 0).
    """
    env_raw = os.environ.get("AWZEAL_THREADS", "").strip()
    if env_raw:
        try:
            val = int(env_raw)
            if val > 0:
                return max(1, min(val, 64))
        except ValueError:
            pass
    avail = 0
    if hasattr(os, "sched_getaffinity"):
        try:
            avail = len(os.sched_getaffinity(0))
        except OSError:
            avail = 0
    if avail <= 0:
        avail = int(os.cpu_count() or 1)
    # Cap default at available cores (and 8 max so high-core hosts don't spin idle workers)
    return max(1, min(avail, 8))


def default_model_alias(model_path: str, explicit_alias: str | None = None) -> str:
    """Resolve model alias: explicit --alias wins, otherwise model filename stem (N52)."""
    alias = (explicit_alias or "").strip()
    if alias:
        return alias
    stem = Path(model_path).stem.strip()
    return stem or "awzeal-model"


def auto_discover_cuda_lib(lib_path: str) -> str | None:
    """Locate sibling ``libawzeal_cuda.{dll,so}`` next to ``lib_path`` when GPU is available."""
    if os.environ.get("AWZEAL_CPU_ONLY", "").strip().lower() in ("1", "true", "yes", "on"):
        return None
    base = Path(lib_path).expanduser().resolve().parent
    names = ("libawzeal_cuda.dll", "libawzeal_cuda.so") if sys.platform == "win32" else ("libawzeal_cuda.so", "libawzeal_cuda.dll")
    for name in names:
        cand = base / name
        if cand.is_file():
            # Verify an NVIDIA GPU is actually present before attaching CUDA
            try:
                r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=3, check=False)
                if r.returncode == 0 and "GPU" in (r.stdout or ""):
                    return str(cand)
            except OSError:
                pass
    return None


def query_free_vram_bytes(cuda_lib_path: str | None = None) -> tuple[int, int]:
    """Return ``(free_vram_bytes, total_vram_bytes)`` via libawzeal_cuda.so or nvidia-smi fallback."""
    if cuda_lib_path and os.path.isfile(cuda_lib_path):
        register_windows_dll_dirs(cuda_lib_path)
        try:
            clib = ctypes.CDLL(cuda_lib_path)
            if hasattr(clib, "awzeal_cuda_get_vram"):
                clib.awzeal_cuda_get_vram.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
                clib.awzeal_cuda_get_vram.restype = ctypes.c_int
                fb, tb = ctypes.c_size_t(0), ctypes.c_size_t(0)
                if int(clib.awzeal_cuda_get_vram(ctypes.byref(fb), ctypes.byref(tb))) == 0 and tb.value > 0:
                    return int(fb.value), int(tb.value)
        except Exception:
            pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=3,
            text=True,
        ).strip()
        first = out.splitlines()[0].split(",")
        if len(first) >= 2:
            return int(float(first[0].strip()) * 1024 * 1024), int(float(first[1].strip()) * 1024 * 1024)
    except Exception:
        pass
    return 0, 0


def _parse_ctx_spec(raw: int | str | None) -> int:
    """Parse --ctx value: 'auto' / '' / None / '0' -> 0 (auto-size); positive integer -> exact ctx."""
    if raw is None:
        return 0
    if isinstance(raw, int):
        return max(0, raw)
    s = str(raw).strip().lower()
    if s in ("", "auto", "max", "0"):
        return 0
    val = int(s)
    if val < 0:
        raise ValueError(f"--ctx must be 'auto' or a positive integer, got {raw!r}")
    return val


def _floor_clean_ctx(n: int) -> int:
    if n >= 4096:
        return (n // 1024) * 1024
    if n >= 256:
        return (n // 256) * 256
    return max(256, n)


def resolve_bonsai_ctx_and_arena(
    model_path: str,
    *,
    ctx_spec: int | str = "auto",
    kv_quant: str = "fp16",
    slots: int = 1,
    cuda_lib_path: str | None = None,
    arena_mb: int = 0,
    vram_headroom_gib: float = 0.75,
    ram_headroom_gib: float = 1.0,
    lora_vram_budget_mb: int = 0,
    meta_override: dict[str, Any] | None = None,
    free_vram_override: int | None = None,
    free_ram_override: int | None = None,
) -> dict[str, Any]:
    """Compute honest memory-bounded context window, KV format, and arena_mb for bonsai CPU/CUDA."""
    meta = dict(meta_override) if meta_override is not None else read_gguf_kv_meta(model_path)
    req_ctx = _parse_ctx_spec(ctx_spec)
    n_slots = max(1, min(16, int(slots or 1)))
    is_cuda = bool(cuda_lib_path)

    req_kv = (kv_quant or "fp16").strip().lower()
    if req_kv == "auto":
        env_kv16 = os.environ.get("AWZEAL_KV_FP16", "").strip().lower()
        if env_kv16 in ("0", "false", "no"):
            req_kv = "tq2"
        else:
            req_kv = "fp16"

    active_bpt, fp16_bpt, eff_kv = kv_bytes_per_token_for_geometry(
        int(meta.get("n_attn") or 0),
        int(meta.get("n_head_kv") or 0),
        int(meta.get("head_dim") or 0),
        req_kv,
    )
    n_ctx_train = int(meta.get("n_ctx_train") or 0)
    model_ceiling = n_ctx_train if n_ctx_train > 0 else 32768

    n_rec = int(meta.get("n_rec") or 0)
    conv_k = int(meta.get("conv_k") or 4)
    conv_ch = int(meta.get("conv_ch") or 0)
    d_state = int(meta.get("d_state") or 0)
    dt_rank = int(meta.get("dt_rank") or 0)
    rec_per_slot = n_rec * (max(1, conv_k - 1) * conv_ch + dt_rank * d_state * d_state) * 4

    if is_cuda:
        # Only reserve +1 dummy scratch slot when batching B > 1; single-slot (n_slots=1) runs B=Bp=1
        # and halves KV VRAM so 32K FP16 KV on 14B models fits comfortably on 16 GB GPUs.
        alloc_slots = (n_slots + 1) if n_slots > 1 else 1
        free_vram = free_vram_override if free_vram_override is not None else query_free_vram_bytes(cuda_lib_path)[0]
        weights_bytes = int(meta.get("model_bytes") or 0)
        scratch_bytes = 350 * 1024 * 1024
        headroom_bytes = int(max(0.1, float(vram_headroom_gib)) * (1024**3))
        if int(lora_vram_budget_mb or 0) > 0:
            headroom_bytes = max(headroom_bytes, int(lora_vram_budget_mb) * 1024 * 1024)
        if free_vram > 0 and active_bpt > 0:
            avail_for_kv = max(0, free_vram - weights_bytes - scratch_bytes - alloc_slots * rec_per_slot - headroom_bytes)
            max_fit_ctx = avail_for_kv // (alloc_slots * active_bpt)
        else:
            avail_for_kv = 0
            max_fit_ctx = model_ceiling

        if req_ctx <= 0:
            if free_vram > 0 and active_bpt > 0:
                if max_fit_ctx >= model_ceiling:
                    chosen_ctx = model_ceiling
                elif max_fit_ctx >= 256:
                    chosen_ctx = _floor_clean_ctx(max_fit_ctx)
                else:
                    chosen_ctx = 256
            else:
                chosen_ctx = min(model_ceiling, 32768)
        else:
            chosen_ctx = max(256, req_ctx)

        resolved_arena_mb = (
            int(arena_mb)
            if int(arena_mb) > 0
            else max(256, (chosen_ctx * 4 + 128 * 1024 * 1024 + (1 << 20) - 1) >> 20)
        )
        kv_total_bytes = alloc_slots * chosen_ctx * active_bpt
    else:
        alloc_slots = 1
        free_ram = free_ram_override if free_ram_override is not None else query_free_ram_bytes()[0]
        base_overhead = rec_per_slot + 96 * 1024 * 1024
        headroom_bytes = int(max(0.25, float(ram_headroom_gib)) * (1024**3))
        per_tok_arena = active_bpt + 8  # +4 B/tok w_scores + 4 B/tok g_ids in bonsai.c
        if free_ram > 0 and per_tok_arena > 8:
            if free_ram > headroom_bytes + base_overhead:
                avail_for_kv = min(int(free_ram * 0.55), free_ram - headroom_bytes - base_overhead)
            else:
                avail_for_kv = max(64 * 1024 * 1024, int(free_ram * 0.45) - base_overhead)
            max_fit_ctx = max(0, avail_for_kv) // per_tok_arena
        else:
            avail_for_kv = 0
            max_fit_ctx = model_ceiling

        if req_ctx <= 0:
            if free_ram > 0 and per_tok_arena > 8:
                if max_fit_ctx >= model_ceiling:
                    chosen_ctx = model_ceiling
                elif max_fit_ctx >= 256:
                    chosen_ctx = _floor_clean_ctx(max_fit_ctx)
                else:
                    chosen_ctx = 256
            else:
                chosen_ctx = min(model_ceiling, 32768)
        else:
            chosen_ctx = max(256, req_ctx)

        needed_bytes = chosen_ctx * per_tok_arena + base_overhead + 64 * 1024 * 1024
        needed_mb = max(256, (needed_bytes + (1 << 20) - 1) >> 20)
        resolved_arena_mb = int(arena_mb) if int(arena_mb) > 0 else needed_mb
        kv_total_bytes = chosen_ctx * active_bpt

    return {
        "ctx": int(chosen_ctx),
        "n_ctx_train": int(n_ctx_train if n_ctx_train > 0 else chosen_ctx),
        "model_ceiling": int(model_ceiling),
        "max_fit_ctx": int(max_fit_ctx),
        "kv_quant": eff_kv,
        "kv_bytes_per_token": int(active_bpt),
        "kv_fp16_bytes_per_token": int(fp16_bpt),
        "kv_compression_ratio": round(fp16_bpt / active_bpt, 2) if active_bpt > 0 and fp16_bpt > 0 else 1.0,
        "kv_total_bytes": int(kv_total_bytes),
        "alloc_slots": int(alloc_slots),
        "arena_mb": int(resolved_arena_mb),
        "has_yarn": bool(meta.get("has_yarn", False)),
        "rope_scaling": str(meta.get("rope_scaling_type") or "none"),
        "arch": str(meta.get("arch") or ""),
        "ctx_exceeds_train": bool(n_ctx_train > 0 and chosen_ctx > n_ctx_train),
        "meta": meta,
    }


def compute_slot_prefix_reuse(
    pids: Sequence[int] | None,
    cached: Sequence[int] | None,
    *,
    is_pure_attn: bool = False,
) -> int:
    """Return reusable prefix token count for `pids` against a slot's `cached` token IDs.

    - Pure-attention models (`is_pure_attn=True`, `n_rec == 0`): KV at positions `[0..lcp-1]`
      is 100% bit-exact for ANY common prefix, up to `len(pids) - 1` (leaving >=1 token to
      compute logits). Covers repeated prompts, new conversations sharing a system+tools
      prefix, and multi-turn / tool-result continuations.
    - Hybrid DeltaNet/SSM models (`is_pure_attn=False`, `n_rec > 0`): recurrent state cannot
      be rewound, so reuse is exact iff `pids` strictly extends `cached`.
    """
    if not pids or not cached:
        return 0
    n_p = len(pids)
    n_c = len(cached)
    if n_p <= 1:
        return 0
    if is_pure_attn:
        limit = min(n_p - 1, n_c)
        i = 0
        while i + 64 <= limit and pids[i : i + 64] == cached[i : i + 64]:
            i += 64
        while i < limit and pids[i] == cached[i]:
            i += 1
        return i
    if n_p > n_c and list(pids[:n_c]) == list(cached):
        return n_c
    return 0


def _engine_kv_metadata(engine: Any) -> dict[str, Any]:
    """Return truthful AitherKVCache & context metadata for /v1/models, /health, /props, /slots."""
    ctx = int(getattr(engine, "ctx", 4096) or 4096)
    n_ctx_train = int(getattr(engine, "n_ctx_train", 0) or ctx)
    has_cuda = bool(getattr(engine, "_cuda_lib", None) is not None)
    kv_quant = str(getattr(engine, "kv_quant", "") or "").strip().lower()
    if kv_quant not in ("tq2", "fp16"):
        kv_quant = "fp16"
    bpt = int(getattr(engine, "kv_bytes_per_token", 0) or 0)
    fp16_bpt = int(getattr(engine, "kv_fp16_bytes_per_token", 0) or bpt)
    num_slots = int(getattr(engine, "num_slots", 1) or 1)
    alloc_slots = ((num_slots + 1) if num_slots > 1 else 1) if has_cuda else 1
    kv_total = int(getattr(engine, "kv_total_bytes", 0) or (alloc_slots * ctx * bpt))
    ratio = round(fp16_bpt / bpt, 2) if (bpt > 0 and fp16_bpt > 0) else (7.53 if kv_quant == "tq2" else 1.0)
    has_yarn = bool(getattr(engine, "has_yarn", False))
    rope_scaling = str(getattr(engine, "rope_scaling", "yarn" if has_yarn else "none") or "none")
    kv_label = "turboquant-ternary-1.58b" if kv_quant == "tq2" else "fp16"
    k_fmt = "tq2-1.58b" if kv_quant == "tq2" else "fp16"
    v_fmt = "tq2-1.58b" if kv_quant == "tq2" else "fp16"
    return {
        "n_ctx": ctx,
        "n_ctx_train": n_ctx_train,
        "max_ctx": ctx,
        "context_length": ctx,
        "kv_quant": kv_quant,
        "kv_format": kv_label,
        "kv_bytes_per_token": bpt,
        "kv_fp16_bytes_per_token": fp16_bpt,
        "kv_compression_ratio": ratio,
        "kv_pool_gib": round(kv_total / (1024**3), 3) if kv_total > 0 else 0.0,
        "rope_scaling": rope_scaling,
        "aitherkvcache": {
            "enabled": kv_quant != "fp16",
            "format": kv_quant,
            "k_format": k_fmt,
            "v_format": v_fmt,
            "backend": "cuda" if has_cuda else "cpu",
            "bytes_per_token": bpt,
            "fp16_bytes_per_token": fp16_bpt,
            "compression_ratio": ratio,
            "slots": num_slots,
            "alloc_slots": alloc_slots,
            "kv_pool_gib": round(kv_total / (1024**3), 3) if kv_total > 0 else 0.0,
            "rope_scaling": rope_scaling,
        },
    }


BZ_LORA_MAX_ADAPTERS = 8
_DEFAULT_LORA_VRAM_BUDGET_MB = 1024


class LoraSlotsBusyError(RuntimeError):
    """Raised when all hardware LoRA slots are pinned by active inference requests."""


class LoraAdapterNotFoundError(FileNotFoundError):
    """Raised when a requested LoRA adapter ID or file cannot be found."""


class LoraInUseError(RuntimeError):
    """Raised when attempting to unload/delete a LoRA adapter that is currently pinned."""


class LoraVramBudgetExceededError(ValueError):
    """Raised when a LoRA adapter exceeds the configured LoRA VRAM byte budget."""


_SAFETENSORS_CANONICAL_RE = re.compile(
    r"^blk\.(?P<layer>\d+)\.(?P<target>[a-z0-9_]+)(?:\.weight)?\.lora_(?P<side>[ab])$"
)
_SAFETENSORS_PEFT_RE = re.compile(
    r"^layers\.(?P<layer>\d+)\.(?P<mod>.+?)\.lora_(?P<side>[aAbB])(?:\.weight)?$"
)
_PEFT_TO_AWZEAL_TARGET: dict[str, str] = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "linear_attn.in_proj_qkvz": "ssm_qkv_gate",
    "linear_attn.out_proj": "ssm_out",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp",
    "mlp.shared_experts.gate_proj": "ffn_gate_shexp",
    "mlp.shared_expert.up_proj": "ffn_up_shexp",
    "mlp.shared_experts.up_proj": "ffn_up_shexp",
    "mlp.shared_expert.down_proj": "ffn_down_shexp",
    "mlp.shared_experts.down_proj": "ffn_down_shexp",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}


def _read_lora_safetensors_numpy(safetensors_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Pure stdlib + NumPy `.safetensors` reader (zero PyTorch required)."""
    import numpy as np

    with open(safetensors_path, "rb") as fp:
        hdr_len_b = fp.read(8)
        if len(hdr_len_b) < 8:
            raise ValueError(f"Invalid safetensors file: {safetensors_path}")
        hdr_len = struct.unpack("<Q", hdr_len_b)[0]
        if hdr_len > (128 * 1024 * 1024):
            raise ValueError(f"Safetensors header too large ({hdr_len} bytes): {safetensors_path}")
        hdr_raw = fp.read(hdr_len)
        if len(hdr_raw) < hdr_len:
            raise ValueError(f"Truncated safetensors header: {safetensors_path}")
        header = json.loads(hdr_raw.decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError(f"Invalid safetensors header JSON: {safetensors_path}")
        data_base = 8 + hdr_len
        tensors: dict[str, Any] = {}
        dtype_map = {
            "F32": np.dtype("<f4"),
            "F16": np.dtype("<f2"),
            "F64": np.dtype("<f8"),
            "I32": np.dtype("<i4"),
            "I64": np.dtype("<i8"),
            "I16": np.dtype("<i2"),
            "I8": np.dtype("<i1"),
            "U8": np.dtype("<u1"),
        }
        raw_meta = header.get("__metadata__")
        meta_hdr = dict(raw_meta) if isinstance(raw_meta, dict) else {}
        for key, info in header.items():
            if key == "__metadata__" or not isinstance(info, dict):
                continue
            dt_str = str(info["dtype"]).upper()
            shape = tuple(int(d) for d in info["shape"])
            start, end = info["data_offsets"]
            fp.seek(data_base + int(start))
            buf = fp.read(int(end) - int(start))
            if dt_str == "BF16":
                u16 = np.frombuffer(buf, dtype="<u2")
                arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()
            elif dt_str in dtype_map:
                arr = np.frombuffer(buf, dtype=dtype_map[dt_str]).reshape(shape).astype(np.float32, copy=True)
            else:
                raise ValueError(f"Unsupported safetensors dtype '{dt_str}' for '{key}'")
            tensors[key] = np.ascontiguousarray(arr, dtype=np.float32)
        return tensors, meta_hdr


def _map_peft_or_canonical_lora_key(key: str) -> tuple[int, str, str] | None:
    """Map canonical `blk.L.<target>` or PEFT `layers.L.<mod>.lora_{A,B}` key to `(layer, target_name, side)`."""
    if re.search(r"(^|\.)(mlp\.experts\.\d+|ffn_(gate|up|down)_exps)\.", key):
        raise ValueError(f"Routed MoE expert LoRA tensor {key!r} is unsupported in awzeal LoRA")
    m_can = _SAFETENSORS_CANONICAL_RE.match(key)
    if m_can:
        return int(m_can.group("layer")), m_can.group("target"), m_can.group("side").lower()
    stripped = key
    for pref in ("base_model.model.", "language_model.", "model."):
        while stripped.startswith(pref):
            stripped = stripped[len(pref):]
    m_peft = _SAFETENSORS_PEFT_RE.match(stripped)
    if not m_peft:
        return None
    target_name = _PEFT_TO_AWZEAL_TARGET.get(m_peft.group("mod"))
    if target_name is None:
        return None
    return int(m_peft.group("layer")), target_name, m_peft.group("side").lower()


def _load_lora_adapter(path: str | Path) -> Any:
    """Load a LoRA adapter from `.gguf`, `.safetensors`, or a cartridge/PEFT directory (zero PyTorch)."""
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "--lora requires numpy. Install it with: pip install numpy"
        ) from exc
    from awzeal_lora_gguf import LORA_TARGET_IDS, LoraAdapterGGUF, LoraPair, load_lora_gguf

    p = Path(path)
    if p.is_dir():
        for cand_name in ("adapter.gguf", "lora.gguf"):
            cand = p / cand_name
            if cand.is_file():
                p = cand
                break
        else:
            ggufs = sorted(p.glob("*.gguf"))
            if len(ggufs) == 1:
                p = ggufs[0]
            else:
                for cand_name in ("lora.safetensors", "adapter_model.safetensors"):
                    cand = p / cand_name
                    if cand.is_file():
                        p = cand
                        break
                else:
                    st_files = sorted(p.glob("*.safetensors"))
                    if len(st_files) == 1:
                        p = st_files[0]
                    else:
                        raise LoraAdapterNotFoundError(f"No LoRA .gguf or .safetensors found in directory: {p}")

    if not p.is_file():
        raise LoraAdapterNotFoundError(f"LoRA adapter not found: {p}")

    if p.suffix.lower() == ".gguf":
        return load_lora_gguf(p)

    if p.suffix.lower() != ".safetensors":
        raise ValueError(f"Unsupported LoRA adapter format {p.suffix!r} (expected .gguf or .safetensors): {p}")

    tensors, meta_hdr = _read_lora_safetensors_numpy(p)
    alpha = 0.0
    arch = str(meta_hdr.get("general.architecture") or "mistral3")
    for k_alpha in ("adapter.lora.alpha", "lora_alpha", "alpha"):
        if k_alpha in meta_hdr:
            try:
                alpha = float(meta_hdr[k_alpha])
                break
            except (TypeError, ValueError):
                pass
    for cfg_name in ("adapter_config.json", "cert.json"):
        cfg_p = p.parent / cfg_name
        if cfg_p.is_file():
            try:
                cfg_data = json.loads(cfg_p.read_text(encoding="utf-8"))
                if isinstance(cfg_data, dict):
                    if alpha <= 0.0:
                        for k_a in ("lora_alpha", "alpha"):
                            if cfg_data.get(k_a) is not None:
                                alpha = float(cfg_data[k_a])
                                break
                    if cfg_data.get("model_type") or cfg_data.get("architecture"):
                        arch = str(cfg_data.get("model_type") or cfg_data.get("architecture"))
            except Exception:
                pass

    grouped: dict[tuple[int, str], dict[str, Any]] = {}
    for tname, arr in tensors.items():
        mapped = _map_peft_or_canonical_lora_key(tname)
        if mapped is None:
            continue
        layer, target_name, side = mapped
        if target_name not in LORA_TARGET_IDS:
            raise ValueError(f"{p}: unsupported LoRA target {target_name!r} in {tname!r}")
        if arr.ndim != 2:
            raise ValueError(f"{p}: LoRA tensor {tname!r} must be 2D, got shape {arr.shape}")
        grouped.setdefault((layer, target_name), {})[side] = arr

    pairs: list[LoraPair] = []
    global_rank = 0
    for (layer, target_name), ab in sorted(grouped.items()):
        if "a" not in ab or "b" not in ab:
            raise ValueError(f"{p}: incomplete LoRA pair for L{layer}.{target_name}")
        a_mat = np.ascontiguousarray(ab["a"], dtype=np.float32)
        b_mat = np.ascontiguousarray(ab["b"], dtype=np.float32)
        if a_mat.shape[0] != b_mat.shape[1]:
            raise ValueError(
                f"{p}: rank mismatch for L{layer}.{target_name}: lora_a={a_mat.shape}, lora_b={b_mat.shape}"
            )
        global_rank = global_rank or int(a_mat.shape[0])
        pairs.append(
            LoraPair(
                layer=layer,
                target_name=target_name,
                target_id=LORA_TARGET_IDS[target_name],
                lora_a=a_mat,
                lora_b=b_mat,
            )
        )
    if not pairs:
        raise ValueError(f"{p}: safetensors contains no recognized LoRA tensor pairs")
    if alpha <= 0.0 and global_rank > 0:
        alpha = float(global_rank)
    return LoraAdapterGGUF(
        path=str(p),
        architecture=arch,
        alpha=alpha,
        rank=global_rank,
        metadata=meta_hdr,
        pairs=pairs,
    )


class _LoraPinToken:
    """Idempotent refcount guard keeping resident LoRA hardware slots pinned across request lifetime."""

    def __init__(self, engine: AwzealBonsaiEngine, aids: tuple[int, ...]) -> None:
        self._engine = engine
        self._aids = tuple(int(a) for a in aids if int(a) >= 0)
        self._released = False
        self.handed_to_batch = False
        self._lock = threading.Lock()

    @property
    def aids(self) -> tuple[int, ...]:
        return self._aids

    def release(self) -> None:
        with self._lock:
            if self._released:
                return
            self._released = True
        if self._aids:
            self._engine._release_lora_pins(self._aids)


_PREAD_LOCK = threading.Lock()


class _PyBuffer(ctypes.Structure):
    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.py_object),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
        ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
        ("internal", ctypes.c_void_p),
    ]


def _open_binary_ro(path: str | os.PathLike[str]) -> int:
    """Open a file read-only in binary mode on both POSIX and Windows (O_BINARY)."""
    return os.open(os.fspath(path), os.O_RDONLY | getattr(os, "O_BINARY", 0))


def _pread(fd: int, length: int, offset: int) -> bytes:
    """Portable positioned read: os.pread on POSIX, thread-safe seek+read fallback on Windows."""
    if length <= 0:
        return b""
    if hasattr(os, "pread"):
        chunks: list[bytes] = []
        rem = length
        off = offset
        while rem > 0:
            blk = os.pread(fd, rem, off)
            if not blk:
                break
            chunks.append(blk)
            rem -= len(blk)
            off += len(blk)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)
    with _PREAD_LOCK:
        os.lseek(fd, offset, os.SEEK_SET)
        chunks = []
        rem = length
        while rem > 0:
            blk = os.read(fd, rem)
            if not blk:
                break
            chunks.append(blk)
            rem -= len(blk)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _mmap_readonly(fd: int, length: int = 0) -> mmap.mmap:
    """Create a read-only file mmap portably across POSIX and Windows."""
    return mmap.mmap(fd, length, access=mmap.ACCESS_READ)


def _mmap_anonymous_rw(size: int) -> mmap.mmap:
    """Allocate an anonymous read-write mmap arena portably (no Unix-only PROT_READ/PROT_WRITE)."""
    return mmap.mmap(-1, size, access=mmap.ACCESS_WRITE)


def _mmap_base_addr(mm: mmap.mmap) -> int:
    """Return the raw virtual address of an mmap buffer (supports read-only ACCESS_READ on Windows & POSIX)."""
    try:
        return ctypes.addressof(ctypes.c_char.from_buffer(mm))
    except TypeError:
        pb = _PyBuffer()
        rc = ctypes.pythonapi.PyObject_GetBuffer(ctypes.py_object(mm), ctypes.byref(pb), 0)
        if rc != 0:
            raise
        try:
            return int(pb.buf)
        finally:
            ctypes.pythonapi.PyBuffer_Release(ctypes.byref(pb))


# Exact mapping of negative return codes from src/portable/bonsai.c::bz_init_inner()
BZ_INIT_ERROR_MESSAGES: dict[int, str] = {
    -2: (
        "unsupported GGUF format, weight quantization, RoPE scaling, tokenizer, or Hadamard metadata "
        "(supported dense/hybrid weights: PTQ1_0, PQ2_0, PTQ2_A32, Q2_0, Q1_0, Q8_0; "
        "standard K-quants like Q4_K_M or non-standard metadata are not supported by bonsai.c)"
    ),
    -3: (
        "unsupported model architecture in general.architecture "
        "(bonsai.c supports qwen35, qwen3, and mistral3; MoE models like qwen4exp require awzeal_qwen4_v2_serve.py / awzeal-d)"
    ),
    -4: (
        "missing or incompatible required tensor or tensor dtype "
        "(expected Qwen3.5/Qwen3/Mistral3 tensor layout with F32 norms; older/different tensor layouts such as Bonsai 1/2 27B are not compatible)"
    ),
    -5: (
        "unsupported model dimensions or tensor shape "
        "(hidden/FFN dims must be multiples of 128, head_dim a multiple of 8, and layer/SSM geometry must match the declared architecture)"
    ),
    -6: (
        "invalid multi-part shard layout or tensor byte range exceeds file size "
        "(the GGUF file may be truncated, corrupted, or missing a shard)"
    ),
    -12: (
        "insufficient CPU arena memory for the requested context length and model tables "
        "(increase --arena-mb, reduce --ctx, or opt into low-VRAM --kv-quant tq2)"
    ),
}


def format_bz_init_error(
    rc: int,
    *,
    ctx: int = 0,
    arena_mb: int = 0,
    needed_bytes: int = 0,
    model_path: str = "",
    arch: str = "",
) -> str:
    """Turn a negative bonsai.c bz_init return code into an actionable human-readable message."""
    reason = BZ_INIT_ERROR_MESSAGES.get(
        int(rc),
        "unknown engine initialization error (check that the GGUF file is valid and matches a supported architecture/quantization)",
    )
    extra: list[str] = []
    if model_path:
        extra.append(f"model={os.path.basename(model_path)}")
    if arch:
        extra.append(f"arch={arch}")
    extra.append(f"ctx={ctx}")
    extra.append(f"arena_mb={arena_mb}")
    if needed_bytes > 0:
        extra.append(f"needed_bytes={needed_bytes}")
    return f"bz_init failed (rc={rc}): {reason} [{', '.join(extra)}]"


class AwzealBonsaiEngine:
    def __init__(
        self,
        lib_path: str,
        model_path: str,
        alias: str,
        ctx: int | str = "auto",
        arena_mb: int = 0,
        threads: int = 8,
        cuda_lib_path: str = "",
        kv_quant: str = "fp16",
        slots: int = 4,
        vram_headroom_gib: float = 0.75,
        ram_headroom_gib: float = 1.0,
        lora_vram_budget_mb: int = 0,
    ) -> None:
        self.lib_path = lib_path
        self.model_path = model_path
        self.alias = alias
        self._kv_quant_req = (kv_quant or "fp16").strip().lower()
        sizing = resolve_bonsai_ctx_and_arena(
            model_path,
            ctx_spec=ctx,
            kv_quant=self._kv_quant_req,
            slots=slots,
            cuda_lib_path=cuda_lib_path or None,
            arena_mb=arena_mb,
            vram_headroom_gib=vram_headroom_gib,
            ram_headroom_gib=ram_headroom_gib,
            lora_vram_budget_mb=lora_vram_budget_mb,
        )
        self.ctx = int(sizing["ctx"])
        self.n_ctx_train = int(sizing["n_ctx_train"])
        self.kv_quant = str(sizing["kv_quant"])
        self.kv_bytes_per_token = int(sizing["kv_bytes_per_token"])
        self.kv_fp16_bytes_per_token = int(sizing["kv_fp16_bytes_per_token"])
        self.kv_total_bytes = int(sizing["kv_total_bytes"])
        self.has_yarn = bool(sizing["has_yarn"])
        self.rope_scaling = str(sizing["rope_scaling"])
        self._gguf_meta = dict(sizing["meta"])
        arena_mb = int(sizing["arena_mb"])
        if sizing["ctx_exceeds_train"]:
            print(
                f"[awzeal-serve] WARNING: requested ctx={self.ctx:,} exceeds model n_ctx_train={self.n_ctx_train:,} "
                f"(rope_scaling={self.rope_scaling})",
                file=sys.stderr,
                flush=True,
            )
        self.threads = int(threads) if int(threads or 0) > 0 else default_cpu_threads()
        self._lock = threading.RLock()
        self._stop = False
        self._workers: list[threading.Thread] = []

        register_windows_dll_dirs(lib_path, cuda_lib_path)
        self.lib = ctypes.CDLL(lib_path)
        self.lib.bz_init.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int64
        ]
        self.lib.bz_init.restype = ctypes.c_int64
        self.lib.bz_begin.argtypes = [ctypes.c_char_p, ctypes.c_int64]
        self.lib.bz_begin.restype = ctypes.c_int64
        self.lib.bz_next.argtypes = [ctypes.c_char_p, ctypes.c_int64]
        self.lib.bz_next.restype = ctypes.c_int64
        self.lib.bz_end.argtypes = []
        self.lib.bz_end.restype = ctypes.c_int64
        self.lib.bz_reset.argtypes = []
        self.lib.bz_reset.restype = ctypes.c_int64
        self.lib.bz_stat.argtypes = [ctypes.c_int64]
        self.lib.bz_stat.restype = ctypes.c_int64
        self.lib.bz_threads.argtypes = [ctypes.c_int64]
        self.lib.bz_threads.restype = ctypes.c_int64
        self.lib.bz_worker.argtypes = [ctypes.c_int64]
        self.lib.bz_worker.restype = ctypes.c_int64
        self.lib.bz_chat_ids.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.c_int64]
        self.lib.bz_chat_ids.restype = ctypes.c_int64
        self.lib.bz_eval.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
        self.lib.bz_eval.restype = ctypes.c_void_p
        if hasattr(self.lib, "bz_eval_batch_argmax"):
            self.lib.bz_eval_batch_argmax.argtypes = [
                ctypes.POINTER(ctypes.c_int32), ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_int32)
            ]
            self.lib.bz_eval_batch_argmax.restype = ctypes.c_int64
        if hasattr(self.lib, "bz_embed_ids"):
            self.lib.bz_embed_ids.argtypes = [
                ctypes.POINTER(ctypes.c_int32), ctypes.c_int64, ctypes.POINTER(ctypes.c_float)
            ]
            self.lib.bz_embed_ids.restype = ctypes.c_int64
        self.lib.bz_piece.argtypes = [ctypes.c_int64, ctypes.c_char_p, ctypes.c_int64]
        self.lib.bz_piece.restype = ctypes.c_int64
        if hasattr(self.lib, "bz_argmax"):
            self.lib.bz_argmax.argtypes = [ctypes.c_void_p]
            self.lib.bz_argmax.restype = ctypes.c_int64
        self.lib.bz_token_id.argtypes = [ctypes.c_char_p]
        self.lib.bz_token_id.restype = ctypes.c_int64
        if hasattr(self.lib, "bz_tokenize"):
            self.lib.bz_tokenize.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.c_int64]
            self.lib.bz_tokenize.restype = ctypes.c_int64
        self.lib.bonsai_set_gpu_hooks.argtypes = [ctypes.c_void_p]
        self.lib.bonsai_set_gpu_hooks.restype = None
        if hasattr(self.lib, "bz_lora_register"):
            self.lib.bz_lora_register.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_int]
            self.lib.bz_lora_register.restype = ctypes.c_int
        if hasattr(self.lib, "bz_lora_set_tensor"):
            self.lib.bz_lora_set_tensor.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            self.lib.bz_lora_set_tensor.restype = ctypes.c_int
        if hasattr(self.lib, "bz_lora_set_scale"):
            self.lib.bz_lora_set_scale.argtypes = [ctypes.c_int, ctypes.c_float]
            self.lib.bz_lora_set_scale.restype = ctypes.c_int
        if hasattr(self.lib, "bz_lora_clear_all"):
            self.lib.bz_lora_clear_all.argtypes = []
            self.lib.bz_lora_clear_all.restype = None
        self._special_ids: dict[str, int] = {}
        self._slot_cache_lock = threading.Lock()
        self._slot_cached_ids: dict[int, list[int]] = {}
        self._slot_cached_lora: dict[int, tuple[tuple[int, float], ...]] = {}
        self._slot_last_reused: dict[int, int] = {}
        self._lora_adapters: list[dict[str, Any]] = []
        self._lora_keepalive: list[Any] = []
        self._lora_default_scales: dict[int, float] = {}
        self._lora_active_scales: dict[int, float] = {}
        self._molora_router: dict[str, Any] | None = None
        self._molora_active: bool = False
        self._ensure_lora_cache_state()
        if int(lora_vram_budget_mb or 0) > 0:
            self._lora_max_vram_bytes = int(lora_vram_budget_mb) * 1024 * 1024
        self._hf_tokenizer: Any = None
        self._tokenizer_json_path: str | None = None
        self._is_mistral3: bool = False
        self._turn_replay_cache = _AssistantTurnReplayCache(max_entries=128)
        self.interactive_preempt: bool = True
        self._on_bg_preempt = None

        self.num_slots = 4
        self._slot_meta: dict[int, dict[str, Any]] = {
            i: {"id": i, "state": "idle", "filename": None, "bytes": 0}
            for i in range(self.num_slots)
        }
        self._eos_ids: set[int] = set()
        self._draft_pos = 0
        self.draft_url = ""
        self.draft_k = 4

        self._cuda_lib = None
        self._gpu_hooks_buf = None
        self.gpu_permille = 0
        self.mmproj_ready = False
        self.mmproj_path: str | None = None
        self.mm_patch = 16
        self.mm_merge = 2
        self.mm_proj_dim = 5120
        self.mm_img_size = 768
        self.mm_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
        self.mm_std: tuple[float, float, float] = (0.5, 0.5, 0.5)
        self.extra_aliases: list[str] = []
        self.compat_aliases: list[str] = []
        self._edit_bank = EditBank(None)
        self._world_model = WorldModelEngine(None)
        self._whisper_engine: Any = None
        self._phoneme_engine: Any = None
        self._kokoro_engine: Any = None
        self._chatterbox_engine: Any = None
        self._sana_engine: Any = None
        self._piece_cache: dict[int, str] = {}

        self._fd = None
        self._model_mm = None
        model_ptr = 0
        if cuda_lib_path:
            register_windows_dll_dirs(cuda_lib_path)
            clib = ctypes.CDLL(cuda_lib_path)
            if hasattr(clib, "awzeal_cuda_load_unified"):
                clib.awzeal_cuda_load_unified.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
                clib.awzeal_cuda_load_unified.restype = ctypes.c_void_p
                sz = ctypes.c_size_t(0)
                up = clib.awzeal_cuda_load_unified(model_path.encode(), ctypes.byref(sz))
                if up:
                    model_ptr = int(up)
                    self._model_size = int(sz.value)
                    self._cuda_lib = clib

        if not model_ptr:
            self._fd = _open_binary_ro(model_path)
            self._model_size = os.fstat(self._fd).st_size
            self._model_mm = _mmap_readonly(self._fd, self._model_size)
            model_ptr = _mmap_base_addr(self._model_mm)

        self._arena_size = arena_mb << 20
        self._arena_mm = _mmap_anonymous_rw(self._arena_size)
        arena_ptr = _mmap_base_addr(self._arena_mm)

        t0 = time.monotonic()
        if cuda_lib_path and hasattr(self.lib, "bz_set_gpu_only_kv"):
            self.lib.bz_set_gpu_only_kv.argtypes = [ctypes.c_int]
            self.lib.bz_set_gpu_only_kv(1)
        elif hasattr(self.lib, "bz_set_gpu_only_kv"):
            self.lib.bz_set_gpu_only_kv.argtypes = [ctypes.c_int]
            self.lib.bz_set_gpu_only_kv(0)
        if not cuda_lib_path and hasattr(self.lib, "bz_set_kv_quant"):
            self.lib.bz_set_kv_quant.argtypes = [ctypes.c_int]
            self.lib.bz_set_kv_quant(1 if self.kv_quant == "tq2" else 0)
        rc = self.lib.bz_init(model_ptr, self._model_size, arena_ptr, self._arena_size, self.ctx)
        if rc < 0:
            needed = self.lib.bz_stat(6)
            raise RuntimeError(
                format_bz_init_error(
                    int(rc),
                    ctx=self.ctx,
                    arena_mb=arena_mb,
                    needed_bytes=int(needed),
                    model_path=model_path,
                    arch=str(self._gguf_meta.get("arch") or ""),
                )
            )
        self.load_ms = round((time.monotonic() - t0) * 1000, 1)
        self.vocab_size = int(self.lib.bz_stat(3))
        self.arena_used_mb = round(self.lib.bz_stat(2) / (1024 * 1024), 1)
        _ct = int(self.lib.bz_stat(7))
        if _ct > 0:
            self.n_ctx_train = _ct
        if not cuda_lib_path:
            if hasattr(self.lib, "bz_get_kv_quant"):
                self.lib.bz_get_kv_quant.restype = ctypes.c_int
                self.kv_quant = "tq2" if int(self.lib.bz_get_kv_quant()) == 1 else "fp16"
            else:
                self.kv_quant = "fp16"
            _na = int(self.lib.bz_stat(8)) or int(self._gguf_meta.get("n_attn") or 0)
            _hk = int(self.lib.bz_stat(9)) or int(self._gguf_meta.get("n_head_kv") or 0)
            _hd = int(self.lib.bz_stat(10)) or int(self._gguf_meta.get("head_dim") or 0)
            bpt, fp16_bpt, eff_kv = kv_bytes_per_token_for_geometry(_na, _hk, _hd, self.kv_quant)
            self.kv_quant = eff_kv
            self.kv_bytes_per_token = bpt
            self.kv_fp16_bytes_per_token = fp16_bpt
            self.kv_total_bytes = self.ctx * bpt
        _yn = int(self.lib.bz_stat(12))
        if _yn in (0, 1):
            self.has_yarn = bool(_yn)
            if self.has_yarn:
                self.rope_scaling = "yarn"
        _inst_id = int(self.lib.bz_token_id(b"[INST]"))
        _im_start_id = int(self.lib.bz_token_id(b"<|im_start|>"))
        self._is_mistral3 = (_inst_id >= 0 and _im_start_id < 0)
        self._control_piece_map: dict[int, bytes] = {}
        for _ctrl_tok in (b"[TOOL_CALLS]", b"[ARGS]", b"[CALL_ID]", b"[THINK]", b"[/THINK]"):
            _ctid = int(self.lib.bz_token_id(_ctrl_tok))
            if _ctid >= 0:
                self._control_piece_map[_ctid] = _ctrl_tok
        eos_candidates = (b"<|im_end|>", b"<|endoftext|>", b"</s>") if self._is_mistral3 else (b"<|im_end|>", b"<|endoftext|>")
        for tok_s in eos_candidates:
            tid = int(self.lib.bz_token_id(tok_s))
            if tid >= 0:
                self._eos_ids.add(tid)

        if self.threads > 1:
            self.lib.bz_threads(self.threads)
            for tid in range(1, self.threads):
                t = threading.Thread(target=self._worker_loop, args=(tid,), daemon=True)
                t.start()
                self._workers.append(t)

    def attach_preemption_hooks(
        self,
        enabled: bool,
        on_preempt=None,
        max_slot_age_s: float | None = None,
        on_reap=None,
    ) -> None:
        self.interactive_preempt = bool(enabled)
        self._on_bg_preempt = on_preempt
        if max_slot_age_s is not None:
            self.max_slot_age_s = max(0.0, float(max_slot_age_s))
        self._on_slot_reaped = on_reap

    def attach_cuda(
        self,
        cuda_lib_path: str,
        gpu_permille: int = 1000,
        kv_quant: str | None = None,
        slots: int | None = None,
    ) -> None:
        register_windows_dll_dirs(cuda_lib_path)
        self._cuda_lib = self._cuda_lib or ctypes.CDLL(cuda_lib_path)
        req_kv = (kv_quant or getattr(self, "_kv_quant_req", "fp16") or "fp16").strip().lower()
        if req_kv == "tq2":
            os.environ["AWZEAL_KV_FP16"] = "0"
        elif req_kv == "fp16":
            os.environ["AWZEAL_KV_FP16"] = "1"
        elif "AWZEAL_KV_FP16" not in os.environ:
            os.environ["AWZEAL_KV_FP16"] = "0" if getattr(self, "kv_quant", "fp16") == "tq2" else "1"
        target_slots = int(slots) if (slots is not None and int(slots) > 0) else int(getattr(self, "num_slots", 1) or 1)
        if "AWZEAL_MAX_SLOTS" not in os.environ:
            os.environ["AWZEAL_MAX_SLOTS"] = str(max(1, min(16, target_slots)))
        self._cuda_lib.awzeal_cuda_init.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self._cuda_lib.awzeal_cuda_init.restype = ctypes.c_int
        self._cuda_lib.awzeal_cuda_stats.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)
        ]
        self._cuda_lib.awzeal_cuda_stats.restype = None
        self._gpu_hooks_buf = ctypes.create_string_buffer(128)
        rc = self._cuda_lib.awzeal_cuda_init(ctypes.byref(self._gpu_hooks_buf), gpu_permille)
        if rc != 0:
            raise RuntimeError(f"awzeal_cuda_init failed rc={rc}")
        if hasattr(self.lib, "bz_fill_model_desc") and hasattr(self._cuda_lib, "awzeal_cuda_attach_model"):
            self.lib.bz_fill_model_desc.argtypes = [ctypes.c_void_p]
            self.lib.bz_fill_model_desc.restype = ctypes.c_int
            self._cuda_lib.awzeal_cuda_attach_model.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            self._cuda_lib.awzeal_cuda_attach_model.restype = ctypes.c_int
            desc_buf = ctypes.create_string_buffer(65536)
            if self.lib.bz_fill_model_desc(ctypes.byref(desc_buf)) == 0:
                arc = self._cuda_lib.awzeal_cuda_attach_model(ctypes.byref(desc_buf), ctypes.byref(self._gpu_hooks_buf))
                if arc != 0:
                    raise RuntimeError(f"awzeal_cuda_attach_model failed rc={arc}")
        self.lib.bonsai_set_gpu_hooks(ctypes.byref(self._gpu_hooks_buf))
        self.gpu_permille = gpu_permille
        if hasattr(self._cuda_lib, "awzeal_cuda_kv_format"):
            self._cuda_lib.awzeal_cuda_kv_format.restype = ctypes.c_int
            fmt = int(self._cuda_lib.awzeal_cuda_kv_format())
            if fmt in (0, 1):
                self.kv_quant = "tq2" if fmt == 1 else "fp16"
        if hasattr(self._cuda_lib, "awzeal_cuda_kv_bytes_per_token"):
            self._cuda_lib.awzeal_cuda_kv_bytes_per_token.restype = ctypes.c_size_t
            bpt = int(self._cuda_lib.awzeal_cuda_kv_bytes_per_token())
            if bpt > 0:
                self.kv_bytes_per_token = bpt
        if hasattr(self._cuda_lib, "awzeal_cuda_kv_total_bytes"):
            self._cuda_lib.awzeal_cuda_kv_total_bytes.restype = ctypes.c_size_t
            tot_b = int(self._cuda_lib.awzeal_cuda_kv_total_bytes())
            if tot_b > 0:
                self.kv_total_bytes = tot_b
        self._batch_ready = False
        if (
            hasattr(self._cuda_lib, "awzeal_cuda_batch_step")
            and hasattr(self._cuda_lib, "awzeal_cuda_slot_prefill")
            and hasattr(self._cuda_lib, "awzeal_cuda_num_slots")
            and hasattr(self.lib, "bz_embed_ids")
        ):
            self._cuda_lib.awzeal_cuda_num_slots.restype = ctypes.c_int
            self._cuda_lib.awzeal_cuda_slot_reset.argtypes = [ctypes.c_uint32]
            self._cuda_lib.awzeal_cuda_slot_reset.restype = ctypes.c_int
            self._cuda_lib.awzeal_cuda_slot_prefill.argtypes = [
                ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32,
                ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int32)
            ]
            self._cuda_lib.awzeal_cuda_slot_prefill.restype = ctypes.c_int
            if hasattr(self._cuda_lib, "awzeal_cuda_slot_prefill_ex"):
                self._cuda_lib.awzeal_cuda_slot_prefill_ex.argtypes = [
                    ctypes.c_uint32, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_int, ctypes.POINTER(ctypes.c_int32)
                ]
                self._cuda_lib.awzeal_cuda_slot_prefill_ex.restype = ctypes.c_int
            if hasattr(self._cuda_lib, "awzeal_cuda_slot_set_rope_delta"):
                self._cuda_lib.awzeal_cuda_slot_set_rope_delta.argtypes = [ctypes.c_uint32, ctypes.c_int32]
                self._cuda_lib.awzeal_cuda_slot_set_rope_delta.restype = ctypes.c_int
            if hasattr(self._cuda_lib, "awzeal_cuda_read_hidden"):
                self._cuda_lib.awzeal_cuda_read_hidden.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
                self._cuda_lib.awzeal_cuda_read_hidden.restype = ctypes.c_int
            if hasattr(self._cuda_lib, "awzeal_cuda_capture_hidden"):
                self._cuda_lib.awzeal_cuda_capture_hidden.argtypes = [
                    ctypes.POINTER(ctypes.c_float), ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)
                ]
                self._cuda_lib.awzeal_cuda_capture_hidden.restype = ctypes.c_int
            if hasattr(self._cuda_lib, "awzeal_wm_load"):
                self._cuda_lib.awzeal_wm_load.argtypes = [
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                ]
                self._cuda_lib.awzeal_wm_load.restype = ctypes.c_int
                self._cuda_lib.awzeal_wm_rollout.argtypes = [
                    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32),
                    ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
                    ctypes.POINTER(ctypes.c_float),
                ]
                self._cuda_lib.awzeal_wm_rollout.restype = ctypes.c_int
            self._cuda_lib.awzeal_cuda_batch_step.argtypes = [
                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32, ctypes.POINTER(ctypes.c_int32)
            ]
            self._cuda_lib.awzeal_cuda_batch_step.restype = ctypes.c_int
            if hasattr(self._cuda_lib, "awzeal_cuda_sample_logits"):
                self._cuda_lib.awzeal_cuda_sample_logits.argtypes = [
                    ctypes.c_uint32, ctypes.c_float, ctypes.c_int32, ctypes.c_float, ctypes.c_float,
                    ctypes.c_float, ctypes.c_float, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
                    ctypes.c_uint64, ctypes.POINTER(ctypes.c_int32),
                ]
                self._cuda_lib.awzeal_cuda_sample_logits.restype = ctypes.c_int
            if (
                hasattr(self._cuda_lib, "awzeal_cuda_batch_step_sample_launch")
                and hasattr(self._cuda_lib, "awzeal_cuda_batch_step_sample_sync")
            ):
                self._cuda_lib.awzeal_cuda_batch_step_sample_launch.argtypes = [
                    ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
                    ctypes.POINTER(_AwzealBatchSampleCtrl), ctypes.c_int,
                ]
                self._cuda_lib.awzeal_cuda_batch_step_sample_launch.restype = ctypes.c_int
                self._cuda_lib.awzeal_cuda_batch_step_sample_sync.argtypes = [
                    ctypes.c_uint32, ctypes.POINTER(ctypes.c_int32),
                ]
                self._cuda_lib.awzeal_cuda_batch_step_sample_sync.restype = ctypes.c_int
            if hasattr(self._cuda_lib, "awzeal_cuda_batch_sample"):
                self._cuda_lib.awzeal_cuda_batch_sample.argtypes = [
                    ctypes.c_uint32, ctypes.POINTER(_AwzealBatchSampleCtrl),
                    ctypes.POINTER(ctypes.c_int32),
                ]
                self._cuda_lib.awzeal_cuda_batch_sample.restype = ctypes.c_int
            if hasattr(self._cuda_lib, "awzeal_cuda_slot_fork_slice"):
                self._cuda_lib.awzeal_cuda_slot_fork_slice.argtypes = [
                    ctypes.c_uint32, ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
                    ctypes.c_uint32, ctypes.c_int
                ]
                self._cuda_lib.awzeal_cuda_slot_fork_slice.restype = ctypes.c_int
            if hasattr(self._cuda_lib, "awzeal_cuda_lora_register"):
                self._cuda_lib.awzeal_cuda_lora_register.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_int]
                self._cuda_lib.awzeal_cuda_lora_register.restype = ctypes.c_int
            if hasattr(self._cuda_lib, "awzeal_cuda_lora_set_tensor"):
                self._cuda_lib.awzeal_cuda_lora_set_tensor.argtypes = [
                    ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ]
                self._cuda_lib.awzeal_cuda_lora_set_tensor.restype = ctypes.c_int
            if hasattr(self._cuda_lib, "awzeal_cuda_lora_set_tensor_f16"):
                self._cuda_lib.awzeal_cuda_lora_set_tensor_f16.argtypes = [
                    ctypes.c_int, ctypes.c_int, ctypes.c_int,
                    ctypes.c_void_p, ctypes.c_void_p,
                    ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ]
                self._cuda_lib.awzeal_cuda_lora_set_tensor_f16.restype = ctypes.c_int
            if hasattr(self._cuda_lib, "awzeal_cuda_lora_set_scale"):
                self._cuda_lib.awzeal_cuda_lora_set_scale.argtypes = [ctypes.c_int, ctypes.c_float]
                self._cuda_lib.awzeal_cuda_lora_set_scale.restype = ctypes.c_int
            if hasattr(self._cuda_lib, "awzeal_cuda_lora_clear"):
                self._cuda_lib.awzeal_cuda_lora_clear.argtypes = []
                self._cuda_lib.awzeal_cuda_lora_clear.restype = None
            if hasattr(self._cuda_lib, "awzeal_cuda_lora_vram_bytes"):
                self._cuda_lib.awzeal_cuda_lora_vram_bytes.argtypes = [ctypes.c_int]
                self._cuda_lib.awzeal_cuda_lora_vram_bytes.restype = ctypes.c_uint64
            if hasattr(self._cuda_lib, "awzeal_cuda_molora_configure"):
                self._cuda_lib.awzeal_cuda_molora_configure.argtypes = [
                    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
                ]
                self._cuda_lib.awzeal_cuda_molora_configure.restype = ctypes.c_int
            if hasattr(self._cuda_lib, "awzeal_cuda_molora_set_layer"):
                self._cuda_lib.awzeal_cuda_molora_set_layer.argtypes = [
                    ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                ]
                self._cuda_lib.awzeal_cuda_molora_set_layer.restype = ctypes.c_int
            if hasattr(self._cuda_lib, "awzeal_cuda_molora_enable"):
                self._cuda_lib.awzeal_cuda_molora_enable.argtypes = [ctypes.c_int]
                self._cuda_lib.awzeal_cuda_molora_enable.restype = ctypes.c_int
            if hasattr(self._cuda_lib, "awzeal_cuda_molora_clear"):
                self._cuda_lib.awzeal_cuda_molora_clear.argtypes = []
                self._cuda_lib.awzeal_cuda_molora_clear.restype = None
            if hasattr(self._cuda_lib, "awzeal_cuda_molora_stats"):
                self._cuda_lib.awzeal_cuda_molora_stats.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
                self._cuda_lib.awzeal_cuda_molora_stats.restype = ctypes.c_int
            if hasattr(self._cuda_lib, "awzeal_cuda_molora_vram_bytes"):
                self._cuda_lib.awzeal_cuda_molora_vram_bytes.argtypes = []
                self._cuda_lib.awzeal_cuda_molora_vram_bytes.restype = ctypes.c_uint64
            ns = int(self._cuda_lib.awzeal_cuda_num_slots())
            if ns >= 1:
                self.num_slots = ns
                self._slot_meta = {i: {"id": i, "state": "idle", "filename": None, "bytes": 0} for i in range(ns)}
                self._mux_sessions: dict[int, dict[str, Any]] = {}
                self._start_batch_scheduler()
                self._batch_ready = True

    def _ensure_lora_cache_state(self) -> None:
        """Lazily initialize bounded LRU LoRA cache & pin state (safe for `object.__new__` tests)."""
        if not hasattr(self, "_lock") or self._lock is None:
            self._lock = threading.RLock()
        if not hasattr(self, "_slot_cache_lock") or self._slot_cache_lock is None:
            self._slot_cache_lock = threading.Lock()
        if not hasattr(self, "_slot_cached_ids") or self._slot_cached_ids is None:
            self._slot_cached_ids = {}
        if not hasattr(self, "_slot_cached_lora") or self._slot_cached_lora is None:
            self._slot_cached_lora = {}
        if not hasattr(self, "_slot_last_reused") or self._slot_last_reused is None:
            self._slot_last_reused = {}
        if not hasattr(self, "_lora_adapters") or self._lora_adapters is None:
            self._lora_adapters = []
        if not hasattr(self, "_lora_keepalive") or self._lora_keepalive is None:
            self._lora_keepalive = []
        if not hasattr(self, "_lora_default_scales") or self._lora_default_scales is None:
            self._lora_default_scales = {}
        if not hasattr(self, "_lora_active_scales") or self._lora_active_scales is None:
            self._lora_active_scales = {}
        if not hasattr(self, "_lora_cond") or self._lora_cond is None:
            self._lora_cond = threading.Condition(self._lock)
        if not hasattr(self, "_lora_io_lock") or self._lora_io_lock is None:
            self._lora_io_lock = threading.Lock()
        if not hasattr(self, "_lora_max_slots"):
            try:
                raw_slots = int(os.environ.get("AWZEAL_LORA_MAX_SLOTS", str(BZ_LORA_MAX_ADAPTERS)) or BZ_LORA_MAX_ADAPTERS)
            except ValueError:
                raw_slots = BZ_LORA_MAX_ADAPTERS
            self._lora_max_slots = max(1, min(BZ_LORA_MAX_ADAPTERS, raw_slots))
        if not hasattr(self, "_lora_max_vram_bytes"):
            try:
                raw_mb = int(os.environ.get("AWZEAL_LORA_VRAM_BUDGET_MB", str(_DEFAULT_LORA_VRAM_BUDGET_MB)) or _DEFAULT_LORA_VRAM_BUDGET_MB)
            except ValueError:
                raw_mb = _DEFAULT_LORA_VRAM_BUDGET_MB
            self._lora_max_vram_bytes = max(0, raw_mb) * 1024 * 1024
        if not hasattr(self, "_lora_pin_wait_s"):
            try:
                self._lora_pin_wait_s = max(0.0, float(os.environ.get("AWZEAL_LORA_PIN_WAIT_S", "0.25") or "0.25"))
            except ValueError:
                self._lora_pin_wait_s = 0.25
        if not hasattr(self, "_lora_slots") or self._lora_slots is None:
            self._lora_slots: dict[int, dict[str, Any]] = {}
        if not hasattr(self, "_lora_lru") or self._lora_lru is None:
            self._lora_lru: collections.OrderedDict[str, int] = collections.OrderedDict()
        if not hasattr(self, "_lora_uid_seq"):
            self._lora_uid_seq: int = 0
        if not hasattr(self, "_lora_registry") or self._lora_registry is None:
            self._lora_registry: dict[str, dict[str, Any]] = {}
        if not hasattr(self, "_lora_dir"):
            raw_dir = os.environ.get("AWZEAL_LORA_DIR", "").strip()
            self._lora_dir: Path | None = Path(raw_dir).resolve() if raw_dir else None
        if not hasattr(self, "_lora_slot_keepalive") or self._lora_slot_keepalive is None:
            self._lora_slot_keepalive: dict[int, Any] = {}
        if not hasattr(self, "_lora_pin_counts") or self._lora_pin_counts is None:
            self._lora_pin_counts: dict[int, int] = {}
        if not hasattr(self, "_lora_stats") or self._lora_stats is None:
            self._lora_stats: dict[str, int] = {"hits": 0, "misses": 0, "evictions": 0, "loads": 0}
        if not hasattr(self, "_lora_tenant_stats") or self._lora_tenant_stats is None:
            self._lora_tenant_stats: dict[str, dict[str, int]] = {}
        # Sync any pre-populated _lora_adapters entries into _lora_slots/_lora_lru
        if self._lora_adapters and not self._lora_slots:
            for ad in self._lora_adapters:
                aid = int(ad["id"])
                cid = str(ad.get("lora_id") or ad.get("alias") or ad.get("name") or ad.get("stem") or f"lora_{aid}")
                self._lora_uid_seq += 1
                row = dict(ad)
                row.setdefault("lora_id", cid)
                row.setdefault("uid", self._lora_uid_seq)
                self._lora_slots[aid] = row
                self._lora_lru[cid] = aid
                self._lora_pin_counts.setdefault(aid, 0)

    def _has_lora_support(self) -> bool:
        self._ensure_lora_cache_state()
        return bool(
            self._lora_slots
            or self._lora_adapters
            or self._lora_registry
            or self._lora_dir is not None
            or getattr(self, "_molora_router", None) is not None
        )

    def configure_lora_cache(
        self,
        *,
        max_slots: int | None = None,
        vram_budget_mb: int | None = None,
        lora_dir: str | Path | None = None,
        registry: dict[str, Any] | list[dict[str, Any]] | None = None,
        pin_wait_s: float | None = None,
    ) -> None:
        self._ensure_lora_cache_state()
        with self._lock:
            if max_slots is not None:
                self._lora_max_slots = max(1, min(BZ_LORA_MAX_ADAPTERS, int(max_slots)))
            if vram_budget_mb is not None:
                self._lora_max_vram_bytes = max(0, int(vram_budget_mb)) * 1024 * 1024
            if lora_dir is not None:
                s_dir = str(lora_dir).strip()
                self._lora_dir = Path(s_dir).resolve() if s_dir else None
            if pin_wait_s is not None:
                self._lora_pin_wait_s = max(0.0, float(pin_wait_s))
            if registry is not None:
                self.register_lora_entries(registry)

    def register_lora_entries(self, registry: dict[str, Any] | list[dict[str, Any]]) -> None:
        """Register LoRA adapter ID -> path mappings for dynamic hot-swap on cache miss."""
        self._ensure_lora_cache_state()
        entries: list[dict[str, Any]] = []
        if isinstance(registry, dict):
            for k, v in registry.items():
                if isinstance(v, dict):
                    item = dict(v)
                    item.setdefault("lora_id", str(k))
                    entries.append(item)
                elif isinstance(v, (str, Path)):
                    entries.append({"lora_id": str(k), "path": str(v)})
        elif isinstance(registry, list):
            for item in registry:
                if isinstance(item, dict):
                    entries.append(dict(item))
        with self._lock:
            for item in entries:
                lid = str(item.get("lora_id") or item.get("alias") or item.get("name") or "").strip()
                p_raw = str(item.get("path") or "").strip()
                if not lid or not p_raw:
                    continue
                rec_tid = item.get("tenant_id")
                tid_norm = str(rec_tid).strip() if (rec_tid is not None and str(rec_tid).strip() != "") else None
                rec = {
                    "lora_id": lid,
                    "alias": str(item.get("alias") or lid),
                    "path": p_raw,
                    "tenant_id": tid_norm,
                    "aliases": list(item.get("aliases") or ()),
                }
                reg_key = self._scoped_lora_key(lid, tid_norm)
                self._lora_registry[reg_key] = rec

    def _sync_lora_adapters_list_locked(self) -> None:
        self._lora_adapters[:] = [dict(self._lora_slots[aid]) for aid in sorted(self._lora_slots)]

    def _set_slot_scale_locked(self, aid: int, scale: float) -> None:
        use_cuda = bool(self._cuda_lib is not None and hasattr(self._cuda_lib, "awzeal_cuda_lora_set_scale"))
        use_cpu = hasattr(self.lib, "bz_lora_set_scale")
        if use_cuda:
            rc = int(self._cuda_lib.awzeal_cuda_lora_set_scale(aid, ctypes.c_float(scale)))
            if rc != 0:
                raise RuntimeError(f"awzeal_cuda_lora_set_scale(aid={aid}, scale={scale}) failed rc={rc}")
        elif use_cpu:
            rc = int(self.lib.bz_lora_set_scale(aid, ctypes.c_float(scale)))
            if rc != 0:
                raise RuntimeError(f"bz_lora_set_scale(aid={aid}, scale={scale}) failed rc={rc}")
        self._lora_active_scales[aid] = float(scale)

    def _reset_single_lora_slot_locked(self, aid: int, alpha: float = 1.0, rank: int = 1) -> None:
        """Safely zero scale BEFORE clearing/resetting a single hardware slot `aid` (never calls clear_all)."""
        self._set_slot_scale_locked(aid, 0.0)
        use_cuda = bool(self._cuda_lib is not None and hasattr(self._cuda_lib, "awzeal_cuda_lora_register"))
        use_cpu = hasattr(self.lib, "bz_lora_register")
        if use_cuda:
            rc = int(self._cuda_lib.awzeal_cuda_lora_register(aid, ctypes.c_float(float(alpha)), int(rank)))
            if rc != 0:
                raise RuntimeError(f"awzeal_cuda_lora_register(aid={aid}) failed rc={rc}")
        if use_cpu:
            rc = int(self.lib.bz_lora_register(aid, ctypes.c_float(float(alpha)), int(rank)))
            if rc != 0:
                raise RuntimeError(f"bz_lora_register(aid={aid}) failed rc={rc}")

    def _invalidate_kv_cache_for_lora_slot(self, aid: int) -> None:
        """Invalidate KV prefix cache entries referencing hardware LoRA slot `aid` to prevent cross-tenant bleed."""
        with self._slot_cache_lock:
            to_clear: list[int] = []
            for sid, cached_lk in self._slot_cached_lora.items():
                if any(int(item[0]) == int(aid) for item in (cached_lk or ())):
                    to_clear.append(sid)
            for sid in to_clear:
                self._slot_cached_ids[sid] = []
                self._slot_cached_lora.pop(sid, None)

    def _versioned_lora_key(self, lora_key: tuple[tuple[int, float], ...]) -> tuple[tuple[int, int, float], ...]:
        """Convert `((aid, scale), ...)` to `((aid, uid, scale), ...)` so reused slots never collide in KV cache."""
        if not lora_key:
            return ()
        self._ensure_lora_cache_state()
        with self._lock:
            out: list[tuple[int, int, float]] = []
            for aid, sc in lora_key:
                aid_i = int(aid)
                if aid_i < 0:
                    out.append((aid_i, -1, float(sc)))
                else:
                    slot = self._lora_slots.get(aid_i)
                    uid = int(slot.get("uid", 0)) if slot is not None else -1
                    out.append((aid_i, uid, float(sc)))
            return tuple(out)

    def _is_slot_evictable_locked(self, aid: int) -> bool:
        if int(self._lora_pin_counts.get(aid, 0)) > 0:
            return False
        molora = getattr(self, "_molora_router", None)
        if molora is not None and aid < int(molora.get("n_experts") or 0):
            return False
        return True

    def _release_lora_pins(self, aids: tuple[int, ...]) -> None:
        if not aids:
            return
        self._ensure_lora_cache_state()
        with self._lock:
            for aid in aids:
                aid_i = int(aid)
                cur = int(self._lora_pin_counts.get(aid_i, 0))
                if cur > 1:
                    self._lora_pin_counts[aid_i] = cur - 1
                else:
                    self._lora_pin_counts[aid_i] = 0
                slot = self._lora_slots.get(aid_i)
                if slot is not None:
                    slot["pin_count"] = self._lora_pin_counts[aid_i]
            self._lora_cond.notify_all()

    @staticmethod
    def _scoped_lora_key(lora_id: str, tenant_id: str | None = None) -> str:
        lid = str(lora_id or "").strip()
        tid = str(tenant_id).strip() if tenant_id is not None else ""
        if tid and not lid.startswith(f"{tid}/"):
            return f"{tid}\x00{lid}"
        return lid

    def _bump_lora_stat_locked(self, metric: str, tenant_id: str | None = None) -> None:
        self._lora_stats[metric] = int(self._lora_stats.get(metric, 0)) + 1
        tid = str(tenant_id).strip() if tenant_id is not None else ""
        if tid:
            bucket = self._lora_tenant_stats.setdefault(
                tid, {"hits": 0, "misses": 0, "evictions": 0, "loads": 0}
            )
            bucket[metric] = int(bucket.get(metric, 0)) + 1

    def _match_resident_key_locked(
        self,
        target: Any,
        *,
        tenant_id: str | None = None,
    ) -> tuple[str, int] | None:
        if tenant_id is not None:
            if isinstance(target, int) and not isinstance(target, bool):
                return None
            s = str(target or "").strip()
            if not s or s.isdigit():
                return None
            scoped = self._scoped_lora_key(s, tenant_id)
            for cand_k in (scoped, s):
                if cand_k in self._lora_lru:
                    aid = int(self._lora_lru[cand_k])
                    slot = self._lora_slots.get(aid)
                    if slot is not None:
                        slot_tid = slot.get("tenant_id")
                        if slot_tid is None or str(slot_tid).strip() == "" or str(slot_tid) == tenant_id:
                            return cand_k, aid
            # Only match explicit tenant-owned or shared aliases (never stem/filename/case/underscore fuzzy matches)
            for aid, ad in self._lora_slots.items():
                slot_tid = ad.get("tenant_id")
                if slot_tid is not None and str(slot_tid).strip() != "" and str(slot_tid) != tenant_id:
                    continue
                if s == str(ad.get("lora_id", "")) or s == str(ad.get("alias", "")):
                    k = str(ad.get("cache_key") or self._scoped_lora_key(str(ad["lora_id"]), slot_tid))
                    return k, int(aid)
            return None

        if isinstance(target, int) and not isinstance(target, bool):
            slot = self._lora_slots.get(target)
            if slot is not None:
                k = str(slot.get("cache_key") or self._scoped_lora_key(str(slot["lora_id"]), slot.get("tenant_id")))
                return k, int(target)
            return None
        s = str(target or "").strip()
        if not s:
            return None
        if s.isdigit():
            tid = int(s)
            slot = self._lora_slots.get(tid)
            if slot is not None:
                k = str(slot.get("cache_key") or self._scoped_lora_key(str(slot["lora_id"]), slot.get("tenant_id")))
                return k, tid
            return None
        if s in self._lora_lru:
            return s, int(self._lora_lru[s])
        low = s.lower()
        norm = low.replace("_", "-")
        for aid, ad in self._lora_slots.items():
            cands = {
                str(ad.get("lora_id", "")).lower(),
                str(ad.get("lora_id", "")).lower().replace("_", "-"),
                str(ad.get("alias", "")).lower(),
                str(ad.get("alias", "")).lower().replace("_", "-"),
                str(ad.get("name", "")).lower(),
                str(ad.get("name", "")).lower().replace("_", "-"),
                str(ad.get("stem", "")).lower(),
                str(ad.get("stem", "")).lower().replace("_", "-"),
                Path(str(ad.get("path", ""))).name.lower(),
            }
            if low in cands or norm in cands:
                k = str(ad.get("cache_key") or self._scoped_lora_key(str(ad["lora_id"]), ad.get("tenant_id")))
                return k, int(aid)
        return None

    def _lookup_registry_entry_locked(
        self,
        target_str: str,
        *,
        tenant_id: str | None = None,
        allow_foreign_match: bool = True,
    ) -> dict[str, Any] | None:
        s = str(target_str or "").strip()
        if not s:
            return None
        if tenant_id is not None:
            scoped_rec = self._lora_registry.get(self._scoped_lora_key(s, tenant_id))
            if scoped_rec is not None:
                return scoped_rec
            for rec_cand in self._lora_registry.values():
                rtid = rec_cand.get("tenant_id")
                if rtid is None or str(rtid).strip() != tenant_id:
                    continue
                if s == str(rec_cand.get("alias") or "") or s in (rec_cand.get("aliases") or ()):
                    return rec_cand
            unscoped = self._lora_registry.get(s)
            if unscoped is not None:
                urtid = unscoped.get("tenant_id")
                if urtid is None or str(urtid).strip() == "" or str(urtid) == tenant_id:
                    return unscoped
            if allow_foreign_match:
                for rec_cand in self._lora_registry.values():
                    if (
                        s == str(rec_cand.get("lora_id") or "")
                        or s == str(rec_cand.get("alias") or "")
                        or s in (rec_cand.get("aliases") or ())
                    ):
                        return rec_cand
            return None
        rec = self._lora_registry.get(s)
        if rec is not None:
            return rec
        low = s.lower()
        norm = low.replace("_", "-")
        for _rk, rec_cand in self._lora_registry.items():
            lid = str(rec_cand.get("lora_id") or _rk)
            cands = {
                lid.lower(),
                lid.lower().replace("_", "-"),
                str(rec_cand.get("alias") or "").lower(),
                str(rec_cand.get("alias") or "").lower().replace("_", "-"),
            }
            for al in rec_cand.get("aliases") or ():
                cands.add(str(al).lower())
                cands.add(str(al).lower().replace("_", "-"))
            if low in cands or norm in cands:
                return rec_cand
        return None

    def _resolve_lora_path_from_registry(
        self,
        target_str: str,
        *,
        tenant_id: str | None = None,
    ) -> tuple[str, Path, str | None] | None:
        s = str(target_str or "").strip()
        if not s or "\x00" in s:
            return None
        if ".." in s.replace("\\", "/").split("/") or "\\" in s or s.startswith("/"):
            raise PermissionError(f"invalid LoRA adapter identifier {s!r}")

        with self._lock:
            matched_rec = self._lookup_registry_entry_locked(
                s, tenant_id=tenant_id, allow_foreign_match=False
            )
            lora_dir = self._lora_dir

        if matched_rec is not None:
            reg_tenant = matched_rec.get("tenant_id")
            if tenant_id is not None and reg_tenant is not None and str(reg_tenant).strip() != "" and str(reg_tenant) != tenant_id:
                raise PermissionError(f"LoRA adapter {matched_rec['lora_id']!r} belongs to another tenant")
            p = Path(str(matched_rec["path"]))
            if lora_dir is not None and not p.is_absolute():
                p = _resolve_confined_path(str(p), lora_dir)
            if not p.exists():
                raise LoraAdapterNotFoundError(f"Registered LoRA file missing on disk: {p}")
            return str(matched_rec["lora_id"]), p, reg_tenant

        if lora_dir is not None:
            rel_candidates = [
                s,
                f"{s}.gguf",
                f"{s}.safetensors",
                f"{s}/adapter.gguf",
                f"{s}/lora.safetensors",
                f"{s}/adapter_model.safetensors",
            ]
            if tenant_id is not None:
                if not _is_safe_tenant_path_segment(tenant_id):
                    raise PermissionError(f"invalid tenant_id {tenant_id!r}")
                tenant_root = _resolve_confined_path(tenant_id, lora_dir)
                for rel in rel_candidates:
                    cand = _resolve_confined_path(rel, lora_dir)
                    if cand.is_relative_to(tenant_root) and cand.exists():
                        return s, cand, tenant_id
                if "/" not in s:
                    for rel in rel_candidates:
                        cand = _resolve_confined_path(rel, tenant_root)
                        if cand.is_relative_to(tenant_root) and cand.exists():
                            return s, cand, tenant_id
                with self._lock:
                    foreign_rec = self._lookup_registry_entry_locked(
                        s, tenant_id=tenant_id, allow_foreign_match=True
                    )
                if foreign_rec is not None:
                    f_tenant = foreign_rec.get("tenant_id")
                    if f_tenant is not None and str(f_tenant).strip() != "" and str(f_tenant) != tenant_id:
                        raise PermissionError(f"LoRA adapter {foreign_rec['lora_id']!r} belongs to another tenant")
                return None
            for rel in rel_candidates:
                cand = _resolve_confined_path(rel, lora_dir)
                if cand.exists():
                    return s, cand, None
        else:
            with self._lock:
                foreign_rec = self._lookup_registry_entry_locked(
                    s, tenant_id=tenant_id, allow_foreign_match=True
                )
            if foreign_rec is not None:
                f_tenant = foreign_rec.get("tenant_id")
                if tenant_id is not None and f_tenant is not None and str(f_tenant).strip() != "" and str(f_tenant) != tenant_id:
                    raise PermissionError(f"LoRA adapter {foreign_rec['lora_id']!r} belongs to another tenant")
        return None

    def _evict_specific_lora_locked(
        self,
        victim_key: str,
        victim_aid: int,
        *,
        evicting_tenant_id: str | None = None,
    ) -> dict[str, Any]:
        # Always zero scale BEFORE re-registering/clearing slot `victim_aid` (never call clear_all)
        self._set_slot_scale_locked(victim_aid, 0.0)
        self._lora_active_scales.pop(victim_aid, None)
        self._lora_default_scales.pop(victim_aid, None)
        self._lora_slot_keepalive.pop(victim_aid, None)
        self._lora_pin_counts.pop(victim_aid, None)
        self._lora_lru.pop(victim_key, None)
        old_entry = self._lora_slots.pop(victim_aid, None)
        self._invalidate_kv_cache_for_lora_slot(victim_aid)
        self._bump_lora_stat_locked(
            "evictions",
            evicting_tenant_id or (old_entry.get("tenant_id") if old_entry else None),
        )
        self._sync_lora_adapters_list_locked()
        return {
            "slot_id": victim_aid,
            "lora_id": str(old_entry.get("lora_id") or victim_key) if old_entry else victim_key,
            "uid": old_entry.get("uid") if old_entry else None,
            "vram_bytes": old_entry.get("vram_bytes", 0) if old_entry else 0,
        }

    def _evict_one_lora_locked(self, *, evicting_tenant_id: str | None = None) -> dict[str, Any] | None:
        victim_key: str | None = None
        victim_aid: int | None = None
        for k, aid in self._lora_lru.items():
            if self._is_slot_evictable_locked(int(aid)):
                victim_key = k
                victim_aid = int(aid)
                break
        if victim_aid is None or victim_key is None:
            return None
        return self._evict_specific_lora_locked(
            victim_key, victim_aid, evicting_tenant_id=evicting_tenant_id
        )

    def _upload_lora_to_slot_locked(
        self,
        aid: int,
        ad: Any,
        p: Path,
        *,
        canonical_id: str,
        alias: str,
        tenant_id: str | None,
        est_bytes: int,
        acting_tenant_id: str | None = None,
    ) -> dict[str, Any]:
        import numpy as np

        use_cuda = bool(self._cuda_lib is not None and hasattr(self._cuda_lib, "awzeal_cuda_lora_register"))
        use_cuda_f16 = bool(use_cuda and hasattr(self._cuda_lib, "awzeal_cuda_lora_set_tensor_f16"))
        use_cpu = hasattr(self.lib, "bz_lora_register")
        if not use_cuda and not use_cpu:
            raise RuntimeError("Neither CUDA nor CPU library exports pre-Hadamard LoRA symbols")

        # Defensive: ensure slot scale is 0.0 before register (updates decode graphs & lora_any_active)
        if aid in self._lora_active_scales or use_cuda or use_cpu:
            self._set_slot_scale_locked(aid, 0.0)

        if use_cuda:
            rc = int(self._cuda_lib.awzeal_cuda_lora_register(aid, ctypes.c_float(ad.alpha), int(ad.rank)))
            if rc != 0:
                raise RuntimeError(f"awzeal_cuda_lora_register(aid={aid}) failed rc={rc}")
        if use_cpu:
            rc = int(self.lib.bz_lora_register(aid, ctypes.c_float(ad.alpha), int(ad.rank)))
            if rc != 0:
                raise RuntimeError(f"bz_lora_register(aid={aid}) failed rc={rc}")

        keep_arrays: list[Any] = []
        try:
            for pair in ad.pairs:
                if use_cuda_f16:
                    a_h = np.ascontiguousarray(pair.lora_a, dtype=np.float16)
                    b_h = np.ascontiguousarray(pair.lora_b, dtype=np.float16)
                    rc = int(self._cuda_lib.awzeal_cuda_lora_set_tensor_f16(
                        aid, int(pair.layer), int(pair.target_id),
                        a_h.ctypes.data, b_h.ctypes.data,
                        int(pair.in_dim), int(pair.out_dim), int(pair.rank),
                    ))
                    if rc != 0:
                        raise RuntimeError(f"awzeal_cuda_lora_set_tensor_f16 failed rc={rc} at L{pair.layer}.{pair.target_name}")
                elif use_cuda:
                    a_f = np.ascontiguousarray(pair.lora_a, dtype=np.float32)
                    b_f = np.ascontiguousarray(pair.lora_b, dtype=np.float32)
                    rc = int(self._cuda_lib.awzeal_cuda_lora_set_tensor(
                        aid, int(pair.layer), int(pair.target_id),
                        a_f.ctypes.data, b_f.ctypes.data,
                        int(pair.in_dim), int(pair.out_dim), int(pair.rank),
                    ))
                    if rc != 0:
                        raise RuntimeError(f"awzeal_cuda_lora_set_tensor failed rc={rc} at L{pair.layer}.{pair.target_name}")
                if use_cpu and not use_cuda:
                    a_f = np.ascontiguousarray(pair.lora_a, dtype=np.float32)
                    b_f = np.ascontiguousarray(pair.lora_b, dtype=np.float32)
                    rc = int(self.lib.bz_lora_set_tensor(
                        aid, int(pair.layer), int(pair.target_id),
                        a_f.ctypes.data, b_f.ctypes.data,
                        int(pair.in_dim), int(pair.out_dim), int(pair.rank),
                    ))
                    if rc != 0:
                        raise RuntimeError(f"bz_lora_set_tensor failed rc={rc} at L{pair.layer}.{pair.target_name}")
                    keep_arrays.append((a_f, b_f))
        except Exception:
            try:
                self._reset_single_lora_slot_locked(aid, 1.0, 1)
            except Exception:
                pass
            self._lora_slot_keepalive.pop(aid, None)
            raise

        vram_bytes = 0
        if use_cuda and hasattr(self._cuda_lib, "awzeal_cuda_lora_vram_bytes"):
            vram_bytes = int(self._cuda_lib.awzeal_cuda_lora_vram_bytes(aid))
        if vram_bytes <= 0:
            vram_bytes = est_bytes

        if self._lora_max_vram_bytes > 0 and vram_bytes > self._lora_max_vram_bytes:
            try:
                self._reset_single_lora_slot_locked(aid, 1.0, 1)
            except Exception:
                pass
            raise LoraVramBudgetExceededError(
                f"LoRA adapter {canonical_id!r} requires {vram_bytes} bytes > budget {self._lora_max_vram_bytes} bytes"
            )

        self._lora_uid_seq += 1
        uid = self._lora_uid_seq
        stem = p.stem.lower()
        entry = {
            "id": aid,
            "lora_id": canonical_id,
            "uid": uid,
            "name": alias,
            "alias": alias,
            "stem": stem,
            "path": str(p.resolve()),
            "tenant_id": tenant_id,
            "cache_key": self._scoped_lora_key(canonical_id, tenant_id),
            "architecture": ad.architecture,
            "alpha": float(ad.alpha),
            "rank": int(ad.rank),
            "n_tensors": len(ad.pairs) * 2,
            "vram_bytes": int(vram_bytes),
            "scale": 0.0,
            "default_scale": 0.0,
            "pin_count": int(self._lora_pin_counts.get(aid, 0)),
        }
        lru_key = entry["cache_key"]
        self._lora_slots[aid] = entry
        self._lora_lru[lru_key] = aid
        self._lora_lru.move_to_end(lru_key)
        if keep_arrays:
            self._lora_slot_keepalive[aid] = keep_arrays
            self._lora_keepalive = list(self._lora_slot_keepalive.values())
        else:
            self._lora_slot_keepalive.pop(aid, None)
        self._lora_default_scales[aid] = 0.0
        self._lora_active_scales[aid] = 0.0
        self._lora_pin_counts.setdefault(aid, 0)
        self._sync_lora_adapters_list_locked()
        self._bump_lora_stat_locked("loads", acting_tenant_id or tenant_id)
        return dict(entry)

    def attach_lora(self, spec: str) -> dict[str, Any]:
        """Attach a pre-Hadamard LoRA adapter (.gguf, .safetensors, or dir) into the next free slot (0..7).

        `spec` may be either `/path/to/adapter.gguf` or `alias=/path/to/adapter.gguf`.
        Default scale is 0.0 (bit-identical base model until activated per request or via POST /lora-adapters).
        """
        self._ensure_lora_cache_state()
        raw_spec = str(spec or "").strip()
        if not raw_spec:
            raise ValueError("empty --lora spec")
        explicit_alias: str | None = None
        if "=" in raw_spec and not os.path.exists(raw_spec):
            left, right = raw_spec.split("=", 1)
            if left.strip() and right.strip():
                explicit_alias = left.strip()
                path_str = right.strip()
            else:
                path_str = raw_spec
        else:
            path_str = raw_spec
        p = Path(path_str)
        if not p.exists():
            raise FileNotFoundError(f"LoRA adapter not found: {p}")

        ad = _load_lora_adapter(p)
        est_bytes = sum((int(pr.lora_a.size) + int(pr.lora_b.size)) * 2 for pr in ad.pairs)
        stem = p.stem.lower()
        alias = explicit_alias or stem
        with self._lock:
            aid = next((i for i in range(self._lora_max_slots) if i not in self._lora_slots), None)
            if aid is None:
                raise ValueError(f"Maximum {self._lora_max_slots} pre-Hadamard LoRA adapters reached (BZ_LORA_MAX_ADAPTERS=8)")
            self._lora_registry.setdefault(
                alias,
                {"lora_id": alias, "alias": alias, "path": str(p.resolve()), "tenant_id": None, "aliases": [stem]},
            )
            return self._upload_lora_to_slot_locked(
                aid, ad, p, canonical_id=alias, alias=alias, tenant_id=None, est_bytes=est_bytes
            )

    def _foreign_lora_conflict_locked(
        self,
        lid: str,
        p_arg_res: Path | None,
        tenant_id: str,
    ) -> str | None:
        if "/" in lid:
            foreign_rec = self._lookup_registry_entry_locked(
                lid, tenant_id=tenant_id, allow_foreign_match=True
            )
            if foreign_rec is not None:
                ftid = foreign_rec.get("tenant_id")
                if ftid is not None and str(ftid).strip() != "" and str(ftid) != tenant_id:
                    return f"LoRA adapter {foreign_rec['lora_id']!r} belongs to another tenant"
        if p_arg_res is not None:
            for rec_cand in self._lora_registry.values():
                ftid = rec_cand.get("tenant_id")
                if ftid is None or str(ftid).strip() == "" or str(ftid) == tenant_id:
                    continue
                rp_raw = str(rec_cand.get("path") or "").strip()
                if not rp_raw:
                    continue
                rp = Path(rp_raw)
                if self._lora_dir is not None and not rp.is_absolute():
                    try:
                        rp = _resolve_confined_path(str(rp), self._lora_dir)
                    except PermissionError:
                        continue
                try:
                    if rp.resolve() == p_arg_res:
                        return f"LoRA adapter path {str(p_arg_res)!r} belongs to another tenant"
                except OSError:
                    continue
        return None

    def load_or_swap_lora(
        self,
        lora_id: str,
        path: str | Path | None = None,
        *,
        tenant_id: str | None = None,
        allow_path_override: bool = True,
        wait_timeout_s: float | None = None,
        pin_after_load: bool = False,
    ) -> tuple[int, dict[str, Any], list[dict[str, Any]]]:
        """Ensure `lora_id` is resident in the bounded LRU VRAM cache (atomic optional pin)."""
        self._ensure_lora_cache_state()
        lid = str(lora_id or "").strip()
        if not lid:
            raise ValueError("lora_id is required")

        p_arg: Path | None = Path(path) if path is not None else None
        p_arg_res: Path | None = p_arg.resolve() if p_arg is not None else None

        # Fast-path resident hit & ownership check
        with self._lock:
            reg_rec = self._lookup_registry_entry_locked(
                lid, tenant_id=tenant_id, allow_foreign_match=False
            )
            if reg_rec is None and tenant_id is not None:
                conflict_msg = self._foreign_lora_conflict_locked(lid, p_arg_res, tenant_id)
                if conflict_msg is not None:
                    raise PermissionError(conflict_msg)
            if reg_rec is not None:
                reg_tenant = reg_rec.get("tenant_id")
                if (
                    tenant_id is not None
                    and reg_tenant is not None
                    and str(reg_tenant).strip() != ""
                    and str(reg_tenant) != tenant_id
                ):
                    raise PermissionError(f"LoRA adapter {reg_rec['lora_id']!r} belongs to another tenant")
                if p_arg_res is not None and not allow_path_override and reg_rec.get("path"):
                    reg_p = Path(str(reg_rec["path"]))
                    if self._lora_dir is not None and not reg_p.is_absolute():
                        reg_p = _resolve_confined_path(str(reg_p), self._lora_dir)
                    if p_arg_res != reg_p.resolve():
                        raise PermissionError(
                            f"cannot override registered path for LoRA adapter {reg_rec['lora_id']!r}"
                        )
            if tenant_id is not None and lid in self._lora_lru:
                existing_aid = int(self._lora_lru[lid])
                existing_slot = self._lora_slots.get(existing_aid)
                if (
                    existing_slot is not None
                    and existing_slot.get("tenant_id") is not None
                    and str(existing_slot.get("tenant_id")).strip() != ""
                    and str(existing_slot.get("tenant_id")) != tenant_id
                ):
                    raise PermissionError(f"LoRA adapter {lid!r} belongs to another tenant")

            hit = self._match_resident_key_locked(lid, tenant_id=tenant_id)
            if hit is not None:
                can_id, aid = hit
                slot_rec = self._lora_slots[aid]
                slot_path = slot_rec.get("path")
                same_file = bool(
                    p_arg_res is not None
                    and slot_path
                    and Path(str(slot_path)).resolve() == p_arg_res
                )
                if p_arg_res is None or same_file:
                    self._lora_lru.move_to_end(can_id)
                    self._bump_lora_stat_locked("hits", tenant_id or slot_rec.get("tenant_id"))
                    if pin_after_load:
                        self._lora_pin_counts[aid] = int(self._lora_pin_counts.get(aid, 0)) + 1
                        self._lora_slots[aid]["pin_count"] = self._lora_pin_counts[aid]
                        self._sync_lora_adapters_list_locked()
                    return aid, dict(self._lora_slots[aid]), []
                if not self._is_slot_evictable_locked(aid):
                    raise LoraInUseError(f"LoRA adapter {slot_rec.get('lora_id') or can_id!r} (slot {aid}) is currently in use")

        # Resolve disk path
        resolved_tenant = tenant_id
        if p_arg is not None:
            if not p_arg.exists():
                raise LoraAdapterNotFoundError(f"LoRA adapter file not found: {p_arg}")
            p = p_arg
            p_res = p_arg_res if p_arg_res is not None else p.resolve()
            canonical_id = str(reg_rec["lora_id"]) if reg_rec is not None else lid
            if reg_rec is not None:
                reg_tid = reg_rec.get("tenant_id")
                resolved_tenant = (
                    str(reg_tid).strip()
                    if (reg_tid is not None and str(reg_tid).strip() != "")
                    else None
                )
        else:
            found = self._resolve_lora_path_from_registry(lid, tenant_id=tenant_id)
            if found is None:
                raise LoraAdapterNotFoundError(f"Unknown LoRA adapter {lid!r}")
            canonical_id, p, reg_tenant = found
            p_res = p.resolve()
            resolved_tenant = (
                str(reg_tenant).strip()
                if (reg_tenant is not None and str(reg_tenant).strip() != "")
                else None
            )

        with self._lora_io_lock:
            # Re-check cache hit before reading disk in case a peer thread just loaded it
            with self._lock:
                scoped_can = self._scoped_lora_key(canonical_id, resolved_tenant)
                if tenant_id is not None and scoped_can in self._lora_lru:
                    existing_aid = int(self._lora_lru[scoped_can])
                    existing_slot = self._lora_slots.get(existing_aid)
                    if (
                        existing_slot is not None
                        and existing_slot.get("tenant_id") is not None
                        and str(existing_slot.get("tenant_id")).strip() != ""
                        and str(existing_slot.get("tenant_id")) != tenant_id
                    ):
                        raise PermissionError(f"LoRA adapter {canonical_id!r} belongs to another tenant")
                hit = self._match_resident_key_locked(canonical_id, tenant_id=tenant_id)
                if hit is not None:
                    can_id, aid = hit
                    slot_rec = self._lora_slots[aid]
                    slot_path = slot_rec.get("path")
                    same_file = bool(
                        p_arg_res is not None
                        and slot_path
                        and Path(str(slot_path)).resolve() == p_res
                    )
                    if p_arg_res is None or same_file:
                        self._lora_lru.move_to_end(can_id)
                        self._bump_lora_stat_locked("hits", tenant_id or slot_rec.get("tenant_id"))
                        if pin_after_load:
                            self._lora_pin_counts[aid] = int(self._lora_pin_counts.get(aid, 0)) + 1
                            self._lora_slots[aid]["pin_count"] = self._lora_pin_counts[aid]
                            self._sync_lora_adapters_list_locked()
                        return aid, dict(self._lora_slots[aid]), []

            ad = _load_lora_adapter(p)
            est_bytes = sum((int(pr.lora_a.size) + int(pr.lora_b.size)) * 2 for pr in ad.pairs)

            with self._lock:
                # Re-validate registry ownership & path override under _lock
                reg_rec2 = self._lookup_registry_entry_locked(
                    canonical_id, tenant_id=tenant_id, allow_foreign_match=False
                )
                if reg_rec2 is None and tenant_id is not None:
                    conflict_msg2 = self._foreign_lora_conflict_locked(
                        canonical_id, p_arg_res, tenant_id
                    )
                    if conflict_msg2 is not None:
                        raise PermissionError(conflict_msg2)
                if reg_rec2 is not None:
                    reg_tenant2 = reg_rec2.get("tenant_id")
                    if (
                        tenant_id is not None
                        and reg_tenant2 is not None
                        and str(reg_tenant2).strip() != ""
                        and str(reg_tenant2) != tenant_id
                    ):
                        raise PermissionError(f"LoRA adapter {canonical_id!r} belongs to another tenant")
                    if p_arg_res is not None and not allow_path_override and reg_rec2.get("path"):
                        reg_p2 = Path(str(reg_rec2["path"]))
                        if self._lora_dir is not None and not reg_p2.is_absolute():
                            reg_p2 = _resolve_confined_path(str(reg_p2), self._lora_dir)
                        if p_res != reg_p2.resolve():
                            raise PermissionError(
                                f"cannot override registered path for LoRA adapter {canonical_id!r}"
                            )
                    resolved_tenant = (
                        str(reg_tenant2).strip()
                        if (reg_tenant2 is not None and str(reg_tenant2).strip() != "")
                        else None
                    )
                scoped_can = self._scoped_lora_key(canonical_id, resolved_tenant)
                if tenant_id is not None and scoped_can in self._lora_lru:
                    existing_aid = int(self._lora_lru[scoped_can])
                    existing_slot = self._lora_slots.get(existing_aid)
                    if (
                        existing_slot is not None
                        and existing_slot.get("tenant_id") is not None
                        and str(existing_slot.get("tenant_id")).strip() != ""
                        and str(existing_slot.get("tenant_id")) != tenant_id
                    ):
                        raise PermissionError(f"LoRA adapter {canonical_id!r} belongs to another tenant")

                # Re-check resident slot under _lock
                hit = self._match_resident_key_locked(canonical_id, tenant_id=tenant_id)
                evicted: list[dict[str, Any]] = []
                if hit is not None:
                    can_id, old_aid = hit
                    old_slot = self._lora_slots[old_aid]
                    old_path = old_slot.get("path")
                    same_file = bool(
                        p_arg_res is not None
                        and old_path
                        and Path(str(old_path)).resolve() == p_res
                    )
                    if p_arg_res is None or same_file:
                        self._lora_lru.move_to_end(can_id)
                        self._bump_lora_stat_locked("hits", tenant_id or old_slot.get("tenant_id"))
                        if pin_after_load:
                            self._lora_pin_counts[old_aid] = int(self._lora_pin_counts.get(old_aid, 0)) + 1
                            self._lora_slots[old_aid]["pin_count"] = self._lora_pin_counts[old_aid]
                            self._sync_lora_adapters_list_locked()
                        return old_aid, dict(self._lora_slots[old_aid]), []
                    # Reloading with a different path: evict old slot cleanly before allocating replacement
                    if not self._is_slot_evictable_locked(old_aid):
                        raise LoraInUseError(f"LoRA adapter {old_slot.get('lora_id') or can_id!r} (slot {old_aid}) is currently in use")
                    if self._lora_max_vram_bytes > 0 and est_bytes > self._lora_max_vram_bytes:
                        raise LoraVramBudgetExceededError(
                            f"LoRA adapter {canonical_id!r} requires {est_bytes} bytes > budget {self._lora_max_vram_bytes} bytes"
                        )
                    evicted.append(self._evict_specific_lora_locked(can_id, old_aid))

                if self._lora_max_vram_bytes > 0 and est_bytes > self._lora_max_vram_bytes:
                    raise LoraVramBudgetExceededError(
                        f"LoRA adapter {canonical_id!r} requires {est_bytes} bytes > budget {self._lora_max_vram_bytes} bytes"
                    )

                self._bump_lora_stat_locked("misses", resolved_tenant or tenant_id)
                wait_s = self._lora_pin_wait_s if wait_timeout_s is None else max(0.0, float(wait_timeout_s))
                deadline = time.monotonic() + wait_s

                while True:
                    free_aid = next((i for i in range(self._lora_max_slots) if i not in self._lora_slots), None)
                    used_vram = sum(int(s.get("vram_bytes") or 0) for s in self._lora_slots.values())
                    need_slot = free_aid is None
                    need_vram = bool(self._lora_max_vram_bytes > 0 and (used_vram + est_bytes) > self._lora_max_vram_bytes)
                    if not need_slot and not need_vram:
                        target_aid = int(free_aid)
                        break

                    ev_info = self._evict_one_lora_locked(
                        evicting_tenant_id=tenant_id or resolved_tenant
                    )
                    if ev_info is not None:
                        evicted.append(ev_info)
                        continue

                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        raise LoraSlotsBusyError(
                            f"All {len(self._lora_slots)}/{self._lora_max_slots} LoRA slots are pinned by active requests"
                        )
                    self._lora_cond.wait(timeout=min(0.05, rem))

                # Ensure registry records this adapter for future reloads after eviction
                reg_key = self._scoped_lora_key(canonical_id, resolved_tenant)
                self._lora_registry.setdefault(
                    reg_key,
                    {"lora_id": canonical_id, "alias": canonical_id, "path": str(p_res), "tenant_id": resolved_tenant, "aliases": []},
                )
                if path is not None:
                    self._lora_registry[reg_key] = {
                        "lora_id": canonical_id,
                        "alias": canonical_id,
                        "path": str(p_res),
                        "tenant_id": resolved_tenant,
                        "aliases": list(self._lora_registry.get(reg_key, {}).get("aliases") or ()),
                    }

                entry = self._upload_lora_to_slot_locked(
                    target_aid,
                    ad,
                    p,
                    canonical_id=canonical_id,
                    alias=canonical_id,
                    tenant_id=resolved_tenant,
                    est_bytes=est_bytes,
                    acting_tenant_id=tenant_id,
                )
                if pin_after_load:
                    self._lora_pin_counts[target_aid] = int(self._lora_pin_counts.get(target_aid, 0)) + 1
                    self._lora_slots[target_aid]["pin_count"] = self._lora_pin_counts[target_aid]
                    entry["pin_count"] = self._lora_pin_counts[target_aid]
                # Reconcile actual measured CUDA VRAM against _lora_max_vram_bytes
                if self._lora_max_vram_bytes > 0:
                    while sum(int(s.get("vram_bytes") or 0) for s in self._lora_slots.values()) > self._lora_max_vram_bytes:
                        ev_post = None
                        for k_cand, aid_cand in list(self._lora_lru.items()):
                            if int(aid_cand) != int(target_aid) and self._is_slot_evictable_locked(int(aid_cand)):
                                ev_post = self._evict_specific_lora_locked(
                                    k_cand,
                                    int(aid_cand),
                                    evicting_tenant_id=tenant_id or resolved_tenant,
                                )
                                break
                        if ev_post is not None:
                            evicted.append(ev_post)
                            continue
                        # Cannot satisfy VRAM budget while remaining slots are pinned -> roll back target_aid
                        try:
                            self._reset_single_lora_slot_locked(target_aid, 1.0, 1)
                        except Exception:
                            pass
                        self._lora_active_scales.pop(target_aid, None)
                        self._lora_default_scales.pop(target_aid, None)
                        self._lora_slot_keepalive.pop(target_aid, None)
                        self._lora_pin_counts.pop(target_aid, None)
                        self._lora_lru.pop(self._scoped_lora_key(canonical_id, resolved_tenant), None)
                        self._lora_slots.pop(target_aid, None)
                        self._sync_lora_adapters_list_locked()
                        raise LoraSlotsBusyError(
                            f"LoRA VRAM budget ({self._lora_max_vram_bytes} bytes) exhausted by pinned slots"
                        )
                self._sync_lora_adapters_list_locked()
                return target_aid, entry, evicted

    def unload_lora(self, lora_id: str, *, tenant_id: str | None = None) -> dict[str, Any]:
        """Explicitly unload/evict a resident LoRA adapter by ID/alias (409 if pinned)."""
        self._ensure_lora_cache_state()
        s = str(lora_id or "").strip()
        if not s:
            raise ValueError("lora_id is required")
        with self._lock:
            hit = self._match_resident_key_locked(s, tenant_id=tenant_id)
            if hit is None:
                raise LoraAdapterNotFoundError(f"LoRA adapter {s!r} is not currently loaded")
            can_id, aid = hit
            slot = self._lora_slots.get(aid)
            if tenant_id is not None:
                slot_tid = slot.get("tenant_id") if slot is not None else None
                if slot_tid != tenant_id:
                    raise PermissionError(f"LoRA adapter {slot.get('lora_id') if slot else can_id!r} is not owned by tenant {tenant_id!r}")
            if not self._is_slot_evictable_locked(aid):
                raise LoraInUseError(f"LoRA adapter {s!r} (slot {aid}) is currently in use")
            self._reset_single_lora_slot_locked(aid, 1.0, 1)
            self._lora_active_scales.pop(aid, None)
            self._lora_default_scales.pop(aid, None)
            self._lora_slot_keepalive.pop(aid, None)
            self._lora_pin_counts.pop(aid, None)
            self._lora_lru.pop(can_id, None)
            self._lora_slots.pop(aid, None)
            self._invalidate_kv_cache_for_lora_slot(aid)
            self._sync_lora_adapters_list_locked()
            self._lora_cond.notify_all()
            return {"deleted": True, "lora_id": str(slot.get("lora_id") or can_id) if slot else can_id, "slot_id": aid}

    def lora_cache_stats(self, *, auth_ctx: TenantAuthContext | None = None) -> dict[str, Any]:
        self._ensure_lora_cache_state()
        with self._lock:
            is_non_admin = auth_ctx is not None and not auth_ctx.is_admin
            slots_list: list[dict[str, Any]] = []
            for lru_k, aid in self._lora_lru.items():
                slot = self._lora_slots.get(int(aid))
                if slot is None:
                    continue
                lid = str(slot.get("lora_id") or lru_k)
                if is_non_admin:
                    slot_tid = slot.get("tenant_id")
                    if slot_tid is not None and str(slot_tid).strip() != "" and str(slot_tid) != auth_ctx.tenant_id:
                        continue
                    if not auth_ctx.allows_lora(lid):
                        continue
                row = {
                    "slot_id": int(aid),
                    "lora_id": lid,
                    "uid": int(slot.get("uid") or 0),
                    "tenant_id": slot.get("tenant_id"),
                    "pin_count": int(self._lora_pin_counts.get(int(aid), 0)),
                    "vram_bytes": int(slot.get("vram_bytes") or 0),
                    "scale": float(self._lora_active_scales.get(int(aid), 0.0)),
                    "rank": int(slot.get("rank") or 0),
                    "alpha": float(slot.get("alpha") or 0.0),
                }
                if auth_ctx is None or auth_ctx.is_admin:
                    row["path"] = slot.get("path")
                slots_list.append(row)

            if is_non_admin:
                used_slots = len(slots_list)
                used_vram = sum(int(r["vram_bytes"]) for r in slots_list)
                pinned_slots = sum(1 for r in slots_list if int(r["pin_count"]) > 0)
                t_stats = self._lora_tenant_stats.get(auth_ctx.tenant_id, {})
                reg_count = sum(
                    1
                    for rec in self._lora_registry.values()
                    if (
                        rec.get("tenant_id") is None
                        or str(rec.get("tenant_id")).strip() == ""
                        or str(rec.get("tenant_id")) == auth_ctx.tenant_id
                    )
                    and auth_ctx.allows_lora(str(rec.get("lora_id") or ""))
                )
                return {
                    "max_slots": int(self._lora_max_slots),
                    "used_slots": used_slots,
                    "max_vram_bytes": int(self._lora_max_vram_bytes),
                    "used_vram_bytes": int(used_vram),
                    "vram_budget_bytes": int(self._lora_max_vram_bytes),
                    "vram_used_bytes": int(used_vram),
                    "hits": int(t_stats.get("hits", 0)),
                    "misses": int(t_stats.get("misses", 0)),
                    "evictions": int(t_stats.get("evictions", 0)),
                    "loads": int(t_stats.get("loads", 0)),
                    "pinned_slots": int(pinned_slots),
                    "registered_count": int(reg_count),
                    "slots": slots_list,
                }

            used_vram = sum(int(s.get("vram_bytes") or 0) for s in self._lora_slots.values())
            pinned_slots = sum(1 for aid in self._lora_slots if int(self._lora_pin_counts.get(aid, 0)) > 0)
            return {
                "max_slots": int(self._lora_max_slots),
                "used_slots": len(self._lora_slots),
                "max_vram_bytes": int(self._lora_max_vram_bytes),
                "used_vram_bytes": int(used_vram),
                "vram_budget_bytes": int(self._lora_max_vram_bytes),
                "vram_used_bytes": int(used_vram),
                "hits": int(self._lora_stats["hits"]),
                "misses": int(self._lora_stats["misses"]),
                "evictions": int(self._lora_stats["evictions"]),
                "loads": int(self._lora_stats["loads"]),
                "pinned_slots": int(pinned_slots),
                "registered_count": len(self._lora_registry),
                "slots": slots_list,
            }

    def list_lora_adapters(
        self,
        *,
        auth_ctx: TenantAuthContext | None = None,
        include_unloaded: bool = False,
    ) -> list[dict[str, Any]]:
        self._ensure_lora_cache_state()
        with self._lock:
            out: list[dict[str, Any]] = []
            seen_keys: set[tuple[str, str | None]] = set()
            for aid in sorted(self._lora_slots):
                ad = self._lora_slots[aid]
                lid = str(ad.get("lora_id") or ad.get("alias") or ad.get("name") or "")
                slot_tid = ad.get("tenant_id")
                if auth_ctx is not None and not auth_ctx.is_admin:
                    if slot_tid is not None and str(slot_tid).strip() != "" and str(slot_tid) != auth_ctx.tenant_id:
                        continue
                    if not auth_ctx.allows_lora(lid):
                        continue
                row = dict(ad)
                row.pop("cache_key", None)
                row["default_scale"] = float(self._lora_default_scales.get(aid, 0.0))
                row["scale"] = float(self._lora_active_scales.get(aid, 0.0))
                row["pin_count"] = int(self._lora_pin_counts.get(aid, 0))
                row["loaded"] = True
                if auth_ctx is not None and not auth_ctx.is_admin:
                    row.pop("path", None)
                out.append(row)
                seen_keys.add((lid, str(slot_tid) if slot_tid is not None else None))
            if include_unloaded:
                for _rk, rec in sorted(self._lora_registry.items()):
                    lid = str(rec.get("lora_id") or _rk)
                    rec_tid = rec.get("tenant_id")
                    rec_tid_norm = str(rec_tid).strip() if (rec_tid is not None and str(rec_tid).strip() != "") else None
                    if (lid, rec_tid_norm) in seen_keys:
                        continue
                    if auth_ctx is not None and not auth_ctx.is_admin:
                        if rec_tid_norm is not None and rec_tid_norm != auth_ctx.tenant_id:
                            continue
                        if not auth_ctx.allows_lora(lid):
                            continue
                    row = {
                        "id": None,
                        "lora_id": lid,
                        "name": str(rec.get("alias") or lid),
                        "alias": str(rec.get("alias") or lid),
                        "tenant_id": rec_tid_norm,
                        "scale": 0.0,
                        "default_scale": 0.0,
                        "pin_count": 0,
                        "loaded": False,
                    }
                    if auth_ctx is None or auth_ctx.is_admin:
                        row["path"] = rec.get("path")
                    out.append(row)
            return out

    def _match_lora_id(self, target: Any) -> int | None:
        self._ensure_lora_cache_state()
        with self._lock:
            hit = self._match_resident_key_locked(target)
            return int(hit[1]) if hit is not None else None

    def set_default_lora_scales(self, updates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self._ensure_lora_cache_state()
        if not isinstance(updates, list):
            raise ValueError("body must be a JSON array of {\"id\": int|str, \"scale\": float}")
        parsed: list[tuple[int, float]] = []
        for item in updates:
            if not isinstance(item, dict):
                raise ValueError("each lora update entry must be an object")
            target = item.get("id")
            if target is None:
                target = item.get("lora_id") or item.get("name") or item.get("alias") or item.get("path")
            aid = self._match_lora_id(target)
            if aid is None:
                raise ValueError(f"unknown LoRA adapter: {target!r}")
            scale = float(item.get("scale", 0.0))
            if not math.isfinite(scale):
                raise ValueError(f"invalid scale {scale!r} for adapter {aid}")
            parsed.append((aid, scale))
        with self._lock:
            for aid, scale in parsed:
                self._lora_default_scales[aid] = scale
            key = tuple(sorted((aid, sc) for aid, sc in self._lora_default_scales.items() if sc != 0.0))
            self._apply_lora_key_locked(key)
        return self.list_lora_adapters()

    def attach_tokenizer_json(self, path: str) -> None:
        """Attach an optional HuggingFace `tokenizer.json` for exact Tekken/BPE pre-tokenization."""
        from tokenizers import Tokenizer

        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"tokenizer.json not found: {p}")
        self._hf_tokenizer = Tokenizer.from_file(str(p))
        self._tokenizer_json_path = str(p)

    def attach_molora_router(self, spec: str, *, default_alias: str = "aithercore/auto") -> dict[str, Any]:
        """Attach a Token-Level MoLoRA per-layer linear router GGUF across loaded LoRA experts."""
        import numpy as np
        from awzeal_lora_gguf import load_molora_router_gguf

        raw_spec = str(spec or "").strip()
        if not raw_spec:
            raise ValueError("empty --molora-router spec")
        alias = default_alias
        path_str = raw_spec
        if "=" in raw_spec and not Path(raw_spec).is_file():
            lhs, rhs = raw_spec.split("=", 1)
            if lhs.strip() and rhs.strip():
                alias = lhs.strip()
                path_str = rhs.strip()
        p = Path(path_str)
        if not p.is_file():
            raise FileNotFoundError(f"MoLoRA router GGUF not found: {p}")
        router = load_molora_router_gguf(p)
        if router.n_experts > len(self._lora_adapters):
            raise ValueError(
                f"MoLoRA router requires {router.n_experts} loaded --lora experts, "
                f"but only {len(self._lora_adapters)} are attached"
            )
        with self._lock:
            use_cuda = bool(
                self._cuda_lib is not None
                and hasattr(self._cuda_lib, "awzeal_cuda_molora_configure")
                and hasattr(self._cuda_lib, "awzeal_cuda_molora_set_layer")
            )
            vram_bytes = 0
            if use_cuda:
                rc = int(self._cuda_lib.awzeal_cuda_molora_configure(
                    int(router.n_experts),
                    1 if router.has_base_slot else 0,
                    int(router.top_k),
                    ctypes.c_float(float(router.temperature)),
                ))
                if rc != 0:
                    raise RuntimeError(f"awzeal_cuda_molora_configure failed rc={rc}")
                for il, (w_f16, b_f32) in sorted(router.layers.items()):
                    w_c = np.ascontiguousarray(w_f16, dtype=np.float16)
                    b_ptr = 0
                    if b_f32 is not None:
                        b_c = np.ascontiguousarray(b_f32, dtype=np.float32)
                        b_ptr = b_c.ctypes.data
                    rc = int(self._cuda_lib.awzeal_cuda_molora_set_layer(
                        int(il),
                        ctypes.c_void_p(w_c.ctypes.data),
                        ctypes.c_void_p(b_ptr),
                        int(router.n_rows),
                        int(router.n_embd),
                    ))
                    if rc != 0:
                        raise RuntimeError(f"awzeal_cuda_molora_set_layer(L{il}) failed rc={rc}")
                if hasattr(self._cuda_lib, "awzeal_cuda_molora_vram_bytes"):
                    vram_bytes = int(self._cuda_lib.awzeal_cuda_molora_vram_bytes())
            if vram_bytes <= 0:
                vram_bytes = sum(
                    int(w.size) * 2 + (int(b.size) * 4 if b is not None else 0)
                    for w, b in router.layers.values()
                )
            slot_labels = [
                str(self._lora_adapters[i].get("alias") or f"expert_{i}")
                for i in range(router.n_experts)
            ]
            if router.has_base_slot:
                slot_labels.append("base")
            entry = {
                "loaded": True,
                "alias": alias,
                "path": str(p),
                "architecture": router.architecture,
                "n_experts": int(router.n_experts),
                "has_base_slot": bool(router.has_base_slot),
                "n_rows": int(router.n_rows),
                "top_k": int(router.top_k),
                "temperature": float(router.temperature),
                "n_embd": int(router.n_embd),
                "n_layers": len(router.layers),
                "expert_aliases": slot_labels[: router.n_experts],
                "slot_labels": slot_labels,
                "vram_bytes": vram_bytes,
            }
            self._molora_router = entry
            self._molora_active = False
        return dict(entry)

    def molora_router_status(self, *, reset_stats: bool = False) -> dict[str, Any]:
        """Return MoLoRA router config plus live GPU hardware per-expert routing counts."""
        import numpy as np

        with self._lock:
            if not getattr(self, "_molora_router", None):
                return {"loaded": False}
            out = dict(self._molora_router)
            out["active"] = bool(getattr(self, "_molora_active", False))
            n_layers = int(out.get("n_layers") or 64)
            n_rows = int(out.get("n_rows") or 0)
            labels = list(out.get("slot_labels") or [f"slot_{i}" for i in range(n_rows)])
            totals = {lbl: 0 for lbl in labels}
            per_layer: list[dict[str, int]] = []
            if self._cuda_lib is not None and hasattr(self._cuda_lib, "awzeal_cuda_molora_stats"):
                counts = np.zeros((max(1, n_layers), 9), dtype=np.uint64)
                rc = int(self._cuda_lib.awzeal_cuda_molora_stats(
                    ctypes.c_void_p(counts.ctypes.data),
                    int(n_layers),
                    1 if reset_stats else 0,
                ))
                if rc > 0:
                    eff_rows = min(rc, len(labels), 9)
                    for il in range(n_layers):
                        row_dict: dict[str, int] = {}
                        for r in range(eff_rows):
                            c = int(counts[il, r])
                            lbl = labels[r]
                            totals[lbl] += c
                            row_dict[lbl] = c
                        per_layer.append(row_dict)
            grand_total = sum(totals.values())
            out["route_counts"] = totals
            out["route_total_layer_tokens"] = grand_total
            out["route_pct"] = {
                lbl: round((100.0 * cnt / grand_total), 2) if grand_total > 0 else 0.0
                for lbl, cnt in totals.items()
            }
            out["per_layer_counts"] = per_layer
            return out

    def _parse_lora_request_spec(
        self,
        req_model: str,
        req_lora: Any = None,
        req_lora_id: Any = None,
        *,
        ignore_defaults: bool = False,
        require_known_model: bool = False,
        tenant_id: str | None = None,
    ) -> tuple[str, list[tuple[Any, float]]]:
        """Parse request LoRA fields into `("molora", [])`, `("base", [])`, or `("adapters", [(target, scale), ...])`."""
        self._ensure_lora_cache_state()
        molora = getattr(self, "_molora_router", None)

        if req_lora_id is not None:
            if isinstance(req_lora_id, bool):
                raise ValueError("invalid lora_id")
            lid_s = str(req_lora_id).strip()
            if not lid_s:
                raise ValueError("lora_id must not be empty")
            if req_lora is not None:
                if req_lora == []:
                    raise ValueError("conflicting lora=[] and lora_id in request")
                _, sub_targets = self._parse_lora_request_spec(
                    req_model, req_lora, None, ignore_defaults=True, tenant_id=tenant_id
                )
                if not sub_targets:
                    raise ValueError("conflicting lora and lora_id in request")
                for sub_t, _ in sub_targets:
                    if str(sub_t).strip().lower() != lid_s.lower():
                        raise ValueError(f"conflicting lora={sub_t!r} and lora_id={lid_s!r}")
                return "adapters", sub_targets
            return "adapters", [(lid_s, 1.0)]

        if req_lora is not None:
            if isinstance(req_lora, str) and req_lora.strip().lower() in ("auto", "molora"):
                if molora is None:
                    raise ValueError("MoLoRA requested but no --molora-router is loaded")
                return "molora", []
            if isinstance(req_lora, dict) and str(req_lora.get("mode") or "").strip().lower() in ("auto", "molora"):
                if molora is None:
                    raise ValueError("MoLoRA requested but no --molora-router is loaded")
                return "molora", []
            if req_lora == []:
                return "base", []
            items = req_lora if isinstance(req_lora, list) else [req_lora]
            targets: list[tuple[Any, float]] = []
            for item in items:
                if isinstance(item, dict):
                    target = item.get("lora_id")
                    if target is None:
                        target = item.get("id")
                    if target is None:
                        target = item.get("name") or item.get("alias") or item.get("path")
                    if target is None or isinstance(target, bool):
                        raise ValueError(f"unknown LoRA adapter in request: {target!r}")
                    sc = float(item.get("scale", 1.0))
                    if not math.isfinite(sc):
                        raise ValueError(f"invalid LoRA scale: {sc!r}")
                    sc_r = round(sc, 6)
                    if sc_r != 0.0:
                        targets.append((target, sc_r))
                elif isinstance(item, (int, str)) and not isinstance(item, bool):
                    if isinstance(item, str) and not item.strip():
                        raise ValueError("empty LoRA adapter identifier in request")
                    targets.append((item, 1.0))
                else:
                    raise ValueError(f"invalid LoRA entry in request: {item!r}")
            return ("adapters", targets) if targets else ("base", [])

        if req_model:
            rm_raw = str(req_model).strip()
            rm = rm_raw.lower()
            if molora is not None:
                malias = str(molora.get("alias") or "").strip().lower()
                if rm and (rm == malias or rm == "molora"):
                    return "molora", []
            base_aliases = {
                str(getattr(self, "alias", "") or "").strip().lower(),
                *(str(a).strip().lower() for a in (getattr(self, "extra_aliases", None) or ())),
                *(str(a).strip().lower() for a in (getattr(self, "compat_aliases", None) or ())),
            }
            if rm and rm not in base_aliases:
                with self._lock:
                    hit = self._match_resident_key_locked(rm_raw, tenant_id=tenant_id)
                if hit is not None:
                    return "adapters", [(rm_raw, 1.0)]
                found = self._resolve_lora_path_from_registry(rm_raw, tenant_id=tenant_id)
                if found is not None:
                    return "adapters", [(rm_raw, 1.0)]
                if require_known_model:
                    raise LoraAdapterNotFoundError(f"Unknown model or LoRA adapter {rm_raw!r}")

        if not ignore_defaults and self._lora_default_scales:
            defs = [
                (aid, round(sc, 6))
                for aid, sc in sorted(self._lora_default_scales.items())
                if round(sc, 6) != 0.0 and aid in self._lora_slots
            ]
            if defs:
                return "adapters", defs
        return "base", []

    def validate_lora_request(
        self,
        req_model: str,
        req_lora: Any = None,
        req_lora_id: Any = None,
        *,
        ignore_defaults: bool = False,
        require_known_model: bool = False,
        tenant_id: str | None = None,
    ) -> None:
        """Validate requested LoRA targets exist in cache/registry/lora_dir before acquiring a scheduler lease."""
        self._ensure_lora_cache_state()
        if not self._has_lora_support() and req_lora_id is None and not require_known_model:
            return
        mode, targets = self._parse_lora_request_spec(
            req_model,
            req_lora,
            req_lora_id,
            ignore_defaults=ignore_defaults,
            require_known_model=require_known_model,
            tenant_id=tenant_id,
        )
        if mode != "adapters":
            return
        for target, _sc in targets:
            if isinstance(target, int) or (isinstance(target, str) and target.strip().isdigit()):
                if tenant_id is not None:
                    raise PermissionError(f"tenant {tenant_id!r} cannot address raw LoRA slot index {target!r}")
                aid = self._match_lora_id(target)
                if aid is None:
                    raise ValueError(f"unknown LoRA adapter in request: {target!r}")
                continue
            with self._lock:
                hit = self._match_resident_key_locked(target, tenant_id=tenant_id)
            if hit is not None:
                continue
            found = self._resolve_lora_path_from_registry(str(target), tenant_id=tenant_id)
            if found is None:
                if self._lora_registry or self._lora_dir is not None or req_lora_id is not None or require_known_model:
                    raise LoraAdapterNotFoundError(f"Unknown LoRA adapter in request: {target!r}")
                raise ValueError(f"unknown LoRA adapter in request: {target!r}")

    def acquire_and_pin_lora_request(
        self,
        req_model: str,
        req_lora: Any = None,
        req_lora_id: Any = None,
        *,
        ignore_defaults: bool = False,
        wait_timeout_s: float | None = None,
        require_known_model: bool = False,
        tenant_id: str | None = None,
    ) -> tuple[tuple[tuple[int, float], ...], _LoraPinToken]:
        """Resolve, hot-swap (if needed), and pin hardware LoRA slot(s) for one inference request."""
        self._ensure_lora_cache_state()
        if not self._has_lora_support() and req_lora_id is None and not require_known_model:
            return (), _LoraPinToken(self, ())

        mode, targets = self._parse_lora_request_spec(
            req_model,
            req_lora,
            req_lora_id,
            ignore_defaults=ignore_defaults,
            require_known_model=require_known_model,
            tenant_id=tenant_id,
        )
        if mode == "base":
            return (), _LoraPinToken(self, ())
        if mode == "molora":
            molora = getattr(self, "_molora_router", None)
            if molora is None:
                raise ValueError("MoLoRA requested but no --molora-router is loaded")
            n_exp = int(molora.get("n_experts") or 0)
            pinned_exp: list[int] = []
            with self._lock:
                for aid in range(n_exp):
                    if aid in self._lora_slots:
                        self._lora_pin_counts[aid] = int(self._lora_pin_counts.get(aid, 0)) + 1
                        self._lora_slots[aid]["pin_count"] = self._lora_pin_counts[aid]
                        pinned_exp.append(aid)
            return ((-1, 1.0),), _LoraPinToken(self, tuple(pinned_exp))

        pinned_aids: list[int] = []
        resolved: dict[int, float] = {}
        try:
            for target, sc in targets:
                sc_r = round(float(sc), 6)
                if sc_r == 0.0:
                    continue
                if isinstance(target, int) or (isinstance(target, str) and target.strip().isdigit()):
                    if tenant_id is not None:
                        raise PermissionError(f"tenant {tenant_id!r} cannot address raw LoRA slot index {target!r}")
                    with self._lock:
                        hit = self._match_resident_key_locked(target)
                        if hit is None:
                            raise ValueError(f"unknown LoRA adapter in request: {target!r}")
                        can_id, aid = hit
                        self._lora_lru.move_to_end(can_id)
                        self._lora_stats["hits"] += 1
                        self._lora_pin_counts[aid] = int(self._lora_pin_counts.get(aid, 0)) + 1
                        self._lora_slots[aid]["pin_count"] = self._lora_pin_counts[aid]
                        pinned_aids.append(aid)
                else:
                    try:
                        aid, _entry, _ev = self.load_or_swap_lora(
                            str(target),
                            tenant_id=tenant_id,
                            wait_timeout_s=wait_timeout_s,
                            pin_after_load=True,
                        )
                    except LoraAdapterNotFoundError:
                        if not (self._lora_registry or self._lora_dir is not None or req_lora_id is not None or require_known_model):
                            raise ValueError(f"unknown LoRA adapter in request: {target!r}")
                        raise
                    pinned_aids.append(aid)
                resolved[aid] = sc_r
            if not resolved:
                return (), _LoraPinToken(self, ())
            return tuple(sorted(resolved.items())), _LoraPinToken(self, tuple(pinned_aids))
        except Exception:
            if pinned_aids:
                self._release_lora_pins(tuple(pinned_aids))
            raise

    def resolve_request_lora(
        self,
        req_model: str,
        req_lora: Any = None,
        req_lora_id: Any = None,
        *,
        tenant_id: str | None = None,
    ) -> tuple[tuple[int, float], ...]:
        """Resolve effective `(adapter_id, scale)` tuple for a chat request (sentinel `((-1, 1.0),)` for MoLoRA).

        Priority:
          1. Explicit `req["lora_id"]` or `req["lora"]` array/object/string.
             Passing `lora: []` forces raw base weights (`()`). Passing `lora: "auto"` enables MoLoRA.
          2. `req["model"]` matching loaded MoLoRA router alias (e.g. `aithercore/auto`) -> `((-1, 1.0),)`.
          3. `req["model"]` matching a loaded or registered LoRA adapter -> `(aid, 1.0)`.
          4. Server default scales (`POST /lora-adapters`, default `()`).
        """
        self._ensure_lora_cache_state()
        if not self._has_lora_support() and req_lora_id is None:
            return ()
        lora_key, pin_token = self.acquire_and_pin_lora_request(
            req_model,
            req_lora,
            req_lora_id,
            ignore_defaults=False,
            tenant_id=tenant_id,
        )
        pin_token.release()
        return lora_key

    def _apply_lora_key_locked(self, lora_key: tuple[tuple[int, float], ...]) -> None:
        self._ensure_lora_cache_state()
        if not self._has_lora_support():
            return
        want_molora = (len(lora_key) == 1 and int(lora_key[0][0]) == -1)
        slot_ids = sorted(set(self._lora_slots.keys()) | set(self._lora_active_scales.keys()))
        if want_molora:
            for aid in slot_ids:
                if self._lora_active_scales.get(aid, 0.0) != 0.0:
                    self._set_slot_scale_locked(aid, 0.0)
            if not getattr(self, "_molora_active", False):
                if self._cuda_lib is not None and hasattr(self._cuda_lib, "awzeal_cuda_molora_enable"):
                    rc = int(self._cuda_lib.awzeal_cuda_molora_enable(1))
                    if rc != 0:
                        raise RuntimeError(f"awzeal_cuda_molora_enable(1) failed rc={rc}")
                self._molora_active = True
            return

        if getattr(self, "_molora_active", False):
            if self._cuda_lib is not None and hasattr(self._cuda_lib, "awzeal_cuda_molora_enable"):
                rc = int(self._cuda_lib.awzeal_cuda_molora_enable(0))
                if rc != 0:
                    raise RuntimeError(f"awzeal_cuda_molora_enable(0) failed rc={rc}")
            self._molora_active = False

        wanted = dict(lora_key)
        for aid in slot_ids:
            target_scale = float(wanted.get(aid, 0.0))
            if self._lora_active_scales.get(aid, 0.0) == target_scale:
                continue
            self._set_slot_scale_locked(aid, target_scale)

    def attach_mmproj(self, mmproj_path: str) -> None:
        if not self._cuda_lib or not hasattr(self._cuda_lib, "awzeal_mmproj_load"):
            raise RuntimeError("CUDA library missing awzeal_mmproj_load")
        self._cuda_lib.awzeal_mmproj_load.argtypes = [ctypes.c_char_p]
        self._cuda_lib.awzeal_mmproj_load.restype = ctypes.c_int
        self._cuda_lib.awzeal_mmproj_dims.argtypes = [
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ]
        self._cuda_lib.awzeal_mmproj_dims.restype = ctypes.c_int
        self._cuda_lib.awzeal_mmproj_encode_rgb.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        self._cuda_lib.awzeal_mmproj_encode_rgb.restype = ctypes.c_int
        rc = int(self._cuda_lib.awzeal_mmproj_load(mmproj_path.encode("utf-8")))
        if rc != 0:
            raise RuntimeError(f"awzeal_mmproj_load failed rc={rc} for {mmproj_path}")
        p = ctypes.c_int(16)
        m = ctypes.c_int(2)
        d = ctypes.c_int(5120)
        sz = ctypes.c_int(768)
        mean3 = (ctypes.c_float * 3)()
        std3 = (ctypes.c_float * 3)()
        if int(self._cuda_lib.awzeal_mmproj_dims(
            ctypes.byref(p), ctypes.byref(m), ctypes.byref(d), ctypes.byref(sz), mean3, std3
        )) == 0:
            self.mm_patch = int(p.value)
            self.mm_merge = int(m.value)
            self.mm_proj_dim = int(d.value)
            self.mm_img_size = int(sz.value)
            self.mm_mean = (float(mean3[0]), float(mean3[1]), float(mean3[2]))
            self.mm_std = (float(std3[0]), float(std3[1]), float(std3[2]))
        self.mmproj_path = mmproj_path
        self.mmproj_ready = True

    def _build_multimodal_prefill(
        self,
        messages: list[dict[str, Any]],
        think: bool = False,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ):
        """Build spliced FP32 embeddings [N, E], IMROPE pos_thw [N, 3], and rope_delta for multimodal chat."""
        import numpy as np

        if not self.mmproj_ready:
            raise ValueError("vision input received but server was started without --mmproj")
        probe_id = (ctypes.c_int32 * 1)(0)
        probe_x = (ctypes.c_float * 8192)()
        E = int(self.lib.bz_embed_ids(probe_id, 1, probe_x))
        if E != self.mm_proj_dim:
            raise RuntimeError(f"mmproj projection_dim {self.mm_proj_dim} != LLM n_embd {E}")

        vis_s = self._get_special_id("<|vision_start|>")
        vis_e = self._get_special_id("<|vision_end|>")

        emb_chunks: list[np.ndarray] = []
        thw_chunks: list[np.ndarray] = []
        logical_pos = 0
        total_kv = 0

        def _append_token_ids(tids: list[int]) -> None:
            nonlocal logical_pos, total_kv
            if not tids:
                return
            n = len(tids)
            arr = (ctypes.c_int32 * n)(*tids)
            out = np.empty((n, E), dtype=np.float32)
            with self._lock:
                self.lib.bz_embed_ids(arr, n, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            pos_1d = np.arange(logical_pos, logical_pos + n, dtype=np.int32)
            thw = np.stack([pos_1d, pos_1d, pos_1d], axis=1)
            emb_chunks.append(out)
            thw_chunks.append(thw)
            logical_pos += n
            total_kv += n

        def _append_special(tok: str) -> None:
            tid = self._get_special_id(tok)
            if tid >= 0:
                _append_token_ids([tid])
            else:
                _append_text(tok)

        def _append_text(s: str) -> None:
            if s:
                _append_token_ids(self._tokenize_raw(s))

        def _append_segments(segs: list[tuple[str, str]]) -> None:
            for kind, val in segs:
                if kind == "special":
                    _append_special(val)
                else:
                    _append_text(val)

        norm = _normalize_messages(messages)
        active_tools, tool_directive = _resolve_tool_choice(tools, tool_choice)
        sys_content = ""
        start_idx = 0
        if norm and norm[0]["role"] == "system":
            sys_content = _extract_text_content(norm[0].get("content")).strip()
            start_idx = 1

        if active_tools:
            _append_segments(_build_tool_system_segments(active_tools, tool_directive=tool_directive, sys_content=sys_content))
        elif sys_content:
            _append_special("<|im_start|>")
            _append_text(f"system\n{sys_content}")
            _append_special("<|im_end|>")
            _append_text("\n")

        body_msgs = norm[start_idx:]
        for i, m in enumerate(body_msgs):
            role = m["role"]
            content = m.get("content", "")
            if role == "tool":
                prev_is_tool = i > 0 and body_msgs[i - 1]["role"] == "tool"
                next_is_tool = (i + 1) < len(body_msgs) and body_msgs[i + 1]["role"] == "tool"
                if not prev_is_tool:
                    _append_special("<|im_start|>")
                    _append_text("user")
                _append_text("\n")
                _append_special("<tool_response>")
                _append_text(f"\n{_extract_text_content(content).strip()}\n")
                _append_special("</tool_response>")
                if not next_is_tool:
                    _append_special("<|im_end|>")
                    _append_text("\n")
                continue

            if role == "assistant":
                _append_special("<|im_start|>")
                _append_text("assistant\n")
                reasoning = str(m.get("reasoning_content") or m.get("reasoning") or "").strip()
                if reasoning:
                    _append_special("<think>")
                    _append_text(f"\n{reasoning}\n")
                    _append_special("</think>")
                    _append_text("\n\n")
                text_c = _extract_text_content(content).strip()
                if text_c:
                    _append_text(text_c)
                tcs = m.get("tool_calls")
                if isinstance(tcs, list) and tcs:
                    tc_segs: list[tuple[str, str]] = []
                    _append_assistant_tool_call_segments(tc_segs, tcs, has_prefix_content=bool(text_c))
                    _append_segments(tc_segs)
                _append_special("<|im_end|>")
                _append_text("\n")
                continue

            # user turn (may contain images)
            _append_special("<|im_start|>")
            _append_text("user\n")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    pt = str(part.get("type") or "")
                    if pt == "text" or ("text" in part and "image_url" not in part and "image_base64" not in part):
                        _append_text(str(part.get("text") or ""))
                    elif pt in ("image_url", "image", "input_image") or "image_url" in part or "image_base64" in part:
                        raw_bytes = _decode_image_part(part)
                        chw, w_bar, h_bar = _preprocess_image_qwen3vl(
                            raw_bytes,
                            patch=self.mm_patch,
                            merge=self.mm_merge,
                            mean=self.mm_mean,
                            std=self.mm_std,
                        )
                        nx_exp = w_bar // (self.mm_patch * self.mm_merge)
                        ny_exp = h_bar // (self.mm_patch * self.mm_merge)
                        n_vis_exp = nx_exp * ny_exp
                        if total_kv + n_vis_exp + 32 >= self.ctx:
                            raise ValueError(f"Multimodal prompt exceeds context limit ({self.ctx} tokens)")
                        vis_emb = np.empty((n_vis_exp, E), dtype=np.float32)
                        c_nx, c_ny = ctypes.c_int(0), ctypes.c_int(0)
                        with self._lock:
                            n_vis = int(self._cuda_lib.awzeal_mmproj_encode_rgb(
                                chw.ctypes.data, w_bar, h_bar,
                                vis_emb.ctypes.data, ctypes.byref(c_nx), ctypes.byref(c_ny)
                            ))
                        if n_vis != n_vis_exp:
                            if n_vis <= -3:
                                _note_cuda_rc("mmproj_encode_rgb", n_vis, sticky=True)
                            raise RuntimeError(f"awzeal_mmproj_encode_rgb failed rc={n_vis} (expected {n_vis_exp})")
                        _note_cuda_rc("mmproj_encode_rgb", 0)
                        nx, ny = int(c_nx.value), int(c_ny.value)
                        if vis_s >= 0:
                            _append_token_ids([vis_s])
                        p0 = logical_pos
                        yy, xx = np.meshgrid(np.arange(ny, dtype=np.int32), np.arange(nx, dtype=np.int32), indexing="ij")
                        thw = np.stack([
                            np.full(n_vis, p0, dtype=np.int32),
                            p0 + yy.reshape(-1),
                            p0 + xx.reshape(-1),
                        ], axis=1)
                        emb_chunks.append(vis_emb)
                        thw_chunks.append(thw)
                        logical_pos += max(nx, ny)
                        total_kv += n_vis
                        if vis_e >= 0:
                            _append_token_ids([vis_e])
            else:
                _append_text(str(content or ""))
            _append_special("<|im_end|>")
            _append_text("\n")

        # Assistant generation prefix
        _append_special("<|im_start|>")
        _append_text("assistant\n")
        th_s = self._get_special_id("<think>")
        th_e = self._get_special_id("</think>")
        if th_s >= 0 and th_e >= 0:
            if think:
                _append_token_ids([th_s])
                _append_text("\n")
            else:
                _append_token_ids([th_s])
                _append_text("\n\n")
                _append_token_ids([th_e])
                _append_text("\n\n")

        if total_kv >= self.ctx:
            raise ValueError(f"Prompt ({total_kv} tokens) exceeds context limit ({self.ctx})")

        all_emb = np.ascontiguousarray(np.concatenate(emb_chunks, axis=0), dtype=np.float32)
        all_thw = np.ascontiguousarray(np.concatenate(thw_chunks, axis=0), dtype=np.int32)
        rope_delta = int(total_kv - logical_pos)
        return all_emb, all_thw, rope_delta, total_kv

    def _piece_bytes(self, tid: int, buf: Any = None) -> bytes:
        b = buf if buf is not None else ctypes.create_string_buffer(256)
        n_b = int(self.lib.bz_piece(tid, b, len(b)))
        if n_b > 0:
            return b.raw[:n_b]
        return getattr(self, "_control_piece_map", {}).get(tid, b"")

    def _piece_str(self, tid: int) -> str:
        s = self._piece_cache.get(tid)
        if s is None:
            raw = self._piece_bytes(tid)
            s = raw.decode("utf-8", errors="replace") if raw else ""
            if len(self._piece_cache) < 65536:
                self._piece_cache[tid] = s
        return s

    def add_edit(
        self,
        subject: str,
        prompt: str,
        answer: str,
        relation: str = "",
        threshold: float = 0.93,
        stop_after: bool = True,
        think: bool = False,
    ) -> dict[str, Any]:
        """Capture hidden state k_i in 1 forward pass (~15-25 ms, zero gradient step) and store fact."""
        import numpy as np
        subject = subject.strip()
        prompt = prompt.strip()
        if not subject or not prompt or not answer:
            raise ValueError("subject, prompt, and answer are required")
        if not (self._cuda_lib and hasattr(self._cuda_lib, "awzeal_cuda_capture_hidden")):
            raise RuntimeError("CUDA library missing awzeal_cuda_capture_hidden")

        t0 = time.monotonic()
        probe_id = (ctypes.c_int32 * 1)(0)
        probe_x = (ctypes.c_float * 8192)()
        E = int(self.lib.bz_embed_ids(probe_id, 1, probe_x))

        # Format prompt identically to chat completions so k_i aligns with inference h_t
        id_cap = self.ctx
        ids_buf = (ctypes.c_int32 * id_cap)()
        with self._lock:
            n_prompt = int(self.lib.bz_chat_ids(prompt.encode("utf-8"), 1 if think else 0, ids_buf, id_cap))
            if n_prompt <= 0:
                raise RuntimeError(f"bz_chat_ids failed rc={n_prompt}")
            x_in = np.empty((n_prompt, E), dtype=np.float32)
            self.lib.bz_embed_ids(ids_buf, n_prompt, x_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
            h_out = np.empty((E,), dtype=np.float32)
            rc = int(self._cuda_lib.awzeal_cuda_capture_hidden(
                x_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                n_prompt,
                h_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ))
        if rc != 0:
            if rc <= -2:
                _note_cuda_rc("capture_hidden", rc, sticky=True)
            raise RuntimeError(f"awzeal_cuda_capture_hidden failed rc={rc}")
        _note_cuda_rc("capture_hidden", 0)
        capture_ms = round((time.monotonic() - t0) * 1000.0, 2)

        # Subject variants: exact + leading-space + lowercase/titlecase variants
        var_texts = {subject, f" {subject}", subject.lower(), f" {subject.lower()}"}
        variants: list[list[int]] = []
        seen_v: set[tuple[int, ...]] = set()
        for vt in var_texts:
            tids = self._tokenize_raw(vt)
            if tids and tuple(tids) not in seen_v:
                seen_v.add(tuple(tids))
                variants.append(tids)
        ans_ids = self._tokenize_raw(answer)
        if not ans_ids:
            raise ValueError("answer tokenized to 0 tokens")

        rec = {
            "id": f"ed_{uuid.uuid4().hex[:10]}",
            "subject": subject,
            "relation": relation.strip(),
            "prompt": prompt,
            "answer": answer,
            "threshold": float(threshold),
            "stop_after": bool(stop_after),
            "subject_variants": variants,
            "answer_ids": ans_ids,
            "created_at": int(time.time()),
            "hits": 0,
        }
        stored = self._edit_bank.add(rec, h_out)
        return {
            "id": stored["id"],
            "subject": stored["subject"],
            "relation": stored["relation"],
            "answer": stored["answer"],
            "threshold": stored["threshold"],
            "stop_after": stored["stop_after"],
            "capture_ms": capture_ms,
            "total_edits": self._edit_bank.count(),
        }

    def _get_special_id(self, tok: str) -> int:
        tid = self._special_ids.get(tok)
        if tid is None:
            tid = int(self.lib.bz_token_id(tok.encode("utf-8")))
            self._special_ids[tok] = tid
        return tid

    def _tokenize_raw(self, text: str) -> list[int]:
        if not text:
            return []
        if getattr(self, "_hf_tokenizer", None) is not None:
            return [int(i) for i in self._hf_tokenizer.encode(text, add_special_tokens=False).ids]
        if not hasattr(self.lib, "bz_tokenize"):
            return []
        raw_bytes = text.encode("utf-8")
        # bz_tokenize in bonsai.c streams arbitrarily long prompts at clean word/newline
        # boundaries (no 262KB silent truncation); pass the full buffer directly.
        cap = max(64, len(raw_bytes) + 32)
        arr = (ctypes.c_int32 * cap)()
        with self._lock:
            n = int(self.lib.bz_tokenize(raw_bytes, len(raw_bytes), arr, cap))
        return [int(arr[i]) for i in range(n)] if n > 0 else []

    def _build_mistral3_chat_token_ids(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
    ) -> tuple[list[int], int]:
        """Build native Mistral 3 / Tekken token IDs including [AVAILABLE_TOOLS], [TOOL_CALLS], [ARGS], [TOOL_RESULTS]."""
        segs = _build_mistral3_chat_segments(messages, tools=tools, tool_choice=tool_choice)
        ids: list[int] = []
        text_buf: list[str] = []

        def _flush_text() -> None:
            if text_buf:
                merged = "".join(text_buf)
                text_buf.clear()
                if merged:
                    ids.extend(self._tokenize_raw(merged))

        for kind, val in segs:
            if kind == "special":
                tid = self._get_special_id(val)
                if tid >= 0:
                    _flush_text()
                    ids.append(tid)
                elif val not in ("<s>", "</s>", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"):
                    text_buf.append(val)
            elif val:
                text_buf.append(val)
        _flush_text()
        return ids, len(ids)

    def _build_chat_token_ids_ex(
        self,
        messages: list[dict[str, Any]],
        think: bool = False,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        reasoning_effort: str | None = None,
    ) -> tuple[list[int], int]:
        """Build native Qwen3.5 / Bonsai 2.5 or Mistral 3 token IDs with fail-closed assistant turn replay."""
        with self._lock:
            if getattr(self, "_is_mistral3", False):
                return self._build_mistral3_chat_token_ids(messages, tools=tools, tool_choice=tool_choice)
            return _tokenize_chat_with_replay(
                messages,
                think=think,
                tools=tools,
                tool_choice=tool_choice,
                reasoning_effort=reasoning_effort,
                get_special_id=self._get_special_id,
                tokenize_raw=self._tokenize_raw,
                replay_cache=self._turn_replay_cache,
            )

    def _build_chat_token_ids(
        self,
        messages: list[dict[str, Any]],
        think: bool = False,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        reasoning_effort: str | None = None,
    ) -> list[int]:
        ids, _ = self._build_chat_token_ids_ex(
            messages, think=think, tools=tools, tool_choice=tool_choice, reasoning_effort=reasoning_effort
        )
        return ids

    def record_assistant_turn_replay(
        self,
        prefix_ids: list[int],
        content: Any,
        tool_calls: list[Any] | None,
        reasoning: str,
        raw_turn_ids: list[int],
    ) -> None:
        self._turn_replay_cache.record(
            prefix_ids=prefix_ids,
            content=content,
            tool_calls=tool_calls,
            reasoning=reasoning,
            raw_turn_ids=raw_turn_ids,
        )

    def slot_cached_tokens(self, slot_id: int) -> list[int]:
        with self._slot_cache_lock:
            return list(self._slot_cached_ids.get(slot_id) or ())

    def slot_last_reused_tokens(self, slot_id: int) -> int:
        with self._slot_cache_lock:
            return int(self._slot_last_reused.get(slot_id, 0))

    def _chat_turn_ids(self, user_text: str) -> list[int]:
        """Encode a proper Qwen3.5 user+assistant turn using real special token IDs (not literal ASCII)."""
        im_s = int(self.lib.bz_token_id(b"<|im_start|>"))
        im_e = int(self.lib.bz_token_id(b"<|im_end|>"))
        th_s = int(self.lib.bz_token_id(b"<think>"))
        th_e = int(self.lib.bz_token_id(b"</think>"))
        ids: list[int] = []
        if im_s >= 0:
            ids.append(im_s)
        ids.extend(self._tokenize_raw(f"user\n{user_text}"))
        if im_e >= 0:
            ids.append(im_e)
        ids.extend(self._tokenize_raw("\n"))
        if im_s >= 0:
            ids.append(im_s)
        ids.extend(self._tokenize_raw("assistant\n"))
        if th_s >= 0 and th_e >= 0:
            ids.append(th_s)
            ids.extend(self._tokenize_raw("\n\n"))
            ids.append(th_e)
            ids.extend(self._tokenize_raw("\n\n"))
        return ids

    def mux_seed(self, slot: int, segments: list[dict[str, str]]) -> dict[str, Any]:
        """Seed main orchestrator slot with tagged context segments; returns exact token-span manifest."""
        if not self._batch_ready or slot < 0 or slot >= self.num_slots:
            raise RuntimeError(f"invalid mux slot {slot}")
        probe_id = (ctypes.c_int32 * 1)(0)
        probe_x = (ctypes.c_float * 8192)()
        E = int(self.lib.bz_embed_ids(probe_id, 1, probe_x))
        x_buf = (ctypes.c_float * (32 * E))()
        dummy_out = (ctypes.c_int32 * 1)()

        t0 = time.monotonic()
        all_ids: list[int] = []
        spans: dict[str, dict[str, int]] = {}
        with self._lock:
            self._cuda_lib.awzeal_cuda_slot_reset(slot)
            for seg in segments:
                tag = str(seg.get("tag") or f"seg_{len(spans)}")
                txt = str(seg.get("text") or "")
                toks = self._tokenize_raw(txt + "\n")
                spans[tag] = {"start": len(all_ids), "len": len(toks)}
                all_ids.extend(toks)
            pos = 0
            n_tot = len(all_ids)
            while pos < n_tot:
                cn = min(32, n_tot - pos)
                cids = (ctypes.c_int32 * cn)(*all_ids[pos : pos + cn])
                self.lib.bz_embed_ids(cids, cn, x_buf)
                rc = self._cuda_lib.awzeal_cuda_slot_prefill(slot, x_buf, cn, pos, 0, dummy_out)
                if rc <= -4:
                    _note_cuda_rc("mux_seed.slot_prefill", rc, sticky=True)
                if rc != 0:
                    raise RuntimeError(f"mux_seed prefill failed rc={rc}")
                _note_cuda_rc("mux_seed.slot_prefill", 0)
                pos += cn
        dt_ms = round((time.monotonic() - t0) * 1000.0, 1)
        sess = {"slot": slot, "pos": n_tot, "spans": spans, "branches": []}
        self._mux_sessions[slot] = sess
        return {"slot": slot, "global_tokens": n_tot, "spans": spans, "prefill_ms": dt_ms}

    def mux_fork_slice_run(
        self, src_slot: int, branches: list[dict[str, Any]], max_tokens: int = 64, copy_rec: bool = False
    ) -> dict[str, Any]:
        """Fork & slice ONLY relevant TurboQuant KV spans from src_slot into subagent slots, run ALL concurrently in Zeal Batch!"""
        sess = self._mux_sessions.get(src_slot)
        if not sess:
            raise RuntimeError(f"slot {src_slot} not seeded (call /v1/mux/seed first)")
        if not hasattr(self._cuda_lib, "awzeal_cuda_slot_fork_slice"):
            raise RuntimeError("awzeal_cuda_slot_fork_slice unavailable")
        avail = [s for s in range(self.num_slots) if s != src_slot]
        if len(branches) > len(avail):
            raise RuntimeError(f"requested {len(branches)} branches, only {len(avail)} subagent slots available")

        probe_id = (ctypes.c_int32 * 1)(0)
        probe_x = (ctypes.c_float * 8192)()
        E = int(self.lib.bz_embed_ids(probe_id, 1, probe_x))
        x_prefill = (ctypes.c_float * (256 * E))()
        x_batch = (ctypes.c_float * (8 * E))()
        ids_batch = (ctypes.c_int32 * 8)()
        slots_u32 = (ctypes.c_uint32 * 8)()
        pos_u32 = (ctypes.c_uint32 * 8)()
        out_ids = (ctypes.c_int32 * 8)()
        first_id = (ctypes.c_int32 * 1)()
        piece_buf = ctypes.create_string_buffer(256)
        h_buf = (ctypes.c_float * E)()
        im_end_id = int(self.lib.bz_token_id(b"<|im_end|>"))
        has_read_h = hasattr(self._cuda_lib, "awzeal_cuda_read_hidden")

        def _maybe_fire_edit(req_d: dict[str, Any], row_idx: int, cur_tid: int) -> int:
            if not has_read_h or self._edit_bank.count() == 0:
                return cur_tid
            cands = self._edit_bank.match_candidates(req_d["recent_ids"], self._piece_str, req_d["fired_edits"])
            if not cands:
                return cur_tid
            with self._lock:
                rc_h = int(self._cuda_lib.awzeal_cuda_read_hidden(row_idx, h_buf))
            if rc_h <= -2:
                _note_cuda_rc("mux_fork.read_hidden", rc_h, sticky=True)
            if rc_h != 0:
                return cur_tid
            rec, _sim = self._edit_bank.best_match(cands, h_buf)
            if rec is None:
                return cur_tid
            req_d["fired_edits"].add(rec["id"])
            q_toks = list(rec["answer_ids"])
            if rec.get("stop_after", True) and im_end_id >= 0:
                q_toks.append(im_end_id)
            if q_toks:
                new_tid = int(q_toks.pop(0))
                req_d["forced_queue"].extend(q_toks)
                return new_tid
            return cur_tid

        t0 = time.monotonic()
        active: list[dict[str, Any]] = []
        with self._lock:
            for idx, br in enumerate(branches):
                dst_slot = avail[idx]
                tags = list(br.get("tags") or [])
                starts_l: list[int] = []
                lens_l: list[int] = []
                for tg in tags:
                    sp = sess["spans"].get(tg)
                    if sp and sp["len"] > 0:
                        starts_l.append(sp["start"])
                        lens_l.append(sp["len"])
                ns = len(starts_l)
                s_arr = (ctypes.c_uint32 * max(1, ns))(*starts_l) if ns else (ctypes.c_uint32 * 1)(0)
                l_arr = (ctypes.c_uint32 * max(1, ns))(*lens_l) if ns else (ctypes.c_uint32 * 1)(0)
                sliced_len = int(self._cuda_lib.awzeal_cuda_slot_fork_slice(
                    src_slot, dst_slot, s_arr, l_arr, ns, 1 if copy_rec else 0
                ))
                if sliced_len <= -4:
                    _note_cuda_rc("mux_fork.fork_slice", sliced_len, sticky=True)
                if sliced_len < 0:
                    raise RuntimeError(f"fork_slice failed rc={sliced_len}")
                # Append ONLY the tiny subagent prompt onto the sliced KV using real special token IDs!
                p_ids = self._chat_turn_ids(str(br.get("prompt", "")))
                pos = sliced_len
                i = 0
                while i < len(p_ids):
                    cn = min(32, len(p_ids) - i)
                    cids = (ctypes.c_int32 * cn)(*p_ids[i : i + cn])
                    self.lib.bz_embed_ids(cids, cn, x_prefill)
                    want = 1 if (i + cn == len(p_ids)) else 0
                    rc = self._cuda_lib.awzeal_cuda_slot_prefill(dst_slot, x_prefill, cn, pos, want, first_id)
                    if rc <= -4:
                        _note_cuda_rc("mux_fork.slot_prefill", rc, sticky=True)
                    if rc != 0:
                        raise RuntimeError(f"branch prefill failed rc={rc}")
                    _note_cuda_rc("mux_fork.slot_prefill", 0)
                    pos += cn
                    i += cn
                tid = int(first_id[0])
                n_b = int(self.lib.bz_piece(tid, piece_buf, 256))
                ch = piece_buf.raw[:n_b].decode("utf-8", errors="replace") if n_b > 0 else ""
                active.append({
                    "id": str(br.get("id") or f"agent_{idx}"),
                    "slot": dst_slot,
                    "tags": tags,
                    "sliced_tokens": sliced_len,
                    "prompt_tokens": len(p_ids),
                    "pos": pos,
                    "last_tok": tid,
                    "chunks": [ch] if ch and tid not in self._eos_ids else [],
                    "n_gen": 1 if tid not in self._eos_ids else 0,
                    "done": tid in self._eos_ids,
                })

            t_dec0 = time.monotonic()
            # Run ALL subagents concurrently in ONE Zeal Batch CUDA Graph per step!
            for _ in range(max(0, max_tokens - 1)):
                live = [a for a in active if not a["done"] and a["n_gen"] < max_tokens and a["pos"] < self.ctx]
                if not live:
                    break
                B = len(live)
                for b, a in enumerate(live):
                    ids_batch[b] = a["last_tok"]
                    slots_u32[b] = a["slot"]
                    pos_u32[b] = a["pos"]
                self.lib.bz_embed_ids(ids_batch, B, x_batch)
                rc = self._cuda_lib.awzeal_cuda_batch_step(x_batch, slots_u32, pos_u32, B, out_ids)
                if rc <= -2:
                    _note_cuda_rc("mux_fork.batch_step", rc, sticky=True)
                if rc != 0:
                    raise RuntimeError(f"mux batch_step failed rc={rc}")
                _note_cuda_rc("mux_fork.batch_step", 0)
                for b, a in enumerate(live):
                    tid = int(out_ids[b])
                    a["pos"] += 1
                    if tid in self._eos_ids:
                        a["done"] = True
                        continue
                    n_b = int(self.lib.bz_piece(tid, piece_buf, 256))
                    ch = piece_buf.raw[:n_b].decode("utf-8", errors="replace") if n_b > 0 else ""
                    a["chunks"].append(ch)
                    a["last_tok"] = tid
                    a["n_gen"] += 1
            t_dec = max(1e-6, time.monotonic() - t_dec0)

        tot_gen = sum(a["n_gen"] for a in active)
        results = [
            {
                "id": a["id"],
                "slot": a["slot"],
                "tags": a["tags"],
                "sliced_tokens": a["sliced_tokens"],
                "global_tokens": sess["pos"],
                "context_reduction_x": round(sess["pos"] / max(1, a["sliced_tokens"]), 2),
                "output": "".join(a["chunks"]).strip(),
                "completion_tokens": a["n_gen"],
            }
            for a in active
        ]
        sess["branches"] = results
        return {
            "src_slot": src_slot,
            "global_tokens": sess["pos"],
            "branches": results,
            "agg_decode_tps": round(tot_gen / t_dec, 2),
            "wall_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }

    def mux_join(self, src_slot: int, synthesis_prompt: str, max_tokens: int = 128) -> dict[str, Any]:
        """Append all tracked subagent outputs onto src_slot's ALREADY-WARM KV cache (zero re-prefill!) and synthesize."""
        sess = self._mux_sessions.get(src_slot)
        if not sess:
            raise RuntimeError(f"slot {src_slot} not seeded")
        probe_id = (ctypes.c_int32 * 1)(0)
        probe_x = (ctypes.c_float * 8192)()
        E = int(self.lib.bz_embed_ids(probe_id, 1, probe_x))
        x_prefill = (ctypes.c_float * (256 * E))()
        x_one = (ctypes.c_float * E)()
        id_one = (ctypes.c_int32 * 1)()
        slot_one = (ctypes.c_uint32 * 1)(src_slot)
        pos_one = (ctypes.c_uint32 * 1)(0)
        out_one = (ctypes.c_int32 * 1)()
        piece_buf = ctypes.create_string_buffer(256)

        join_parts = [
            f"<agent_result id=\"{b['id']}\" tags=\"{','.join(b['tags'])}\">{b['output']}</agent_result>"
            for b in sess.get("branches", [])
        ]
        j_ids = self._chat_turn_ids("\n".join(join_parts) + f"\n{synthesis_prompt}")

        t0 = time.monotonic()
        chunks: list[str] = []
        with self._lock:
            pos = sess["pos"]
            i = 0
            while i < len(j_ids):
                cn = min(32, len(j_ids) - i)
                cids = (ctypes.c_int32 * cn)(*j_ids[i : i + cn])
                self.lib.bz_embed_ids(cids, cn, x_prefill)
                want = 1 if (i + cn == len(j_ids)) else 0
                rc = self._cuda_lib.awzeal_cuda_slot_prefill(src_slot, x_prefill, cn, pos, want, out_one)
                if rc <= -4:
                    _note_cuda_rc("mux_join.slot_prefill", rc, sticky=True)
                if rc != 0:
                    raise RuntimeError(f"mux_join prefill failed rc={rc}")
                _note_cuda_rc("mux_join.slot_prefill", 0)
                pos += cn
                i += cn
            t_dec0 = time.monotonic()
            tid = int(out_one[0])
            n_gen = 0
            while tid not in self._eos_ids and n_gen < max_tokens and pos < self.ctx:
                n_b = int(self.lib.bz_piece(tid, piece_buf, 256))
                if n_b > 0:
                    chunks.append(piece_buf.raw[:n_b].decode("utf-8", errors="replace"))
                n_gen += 1
                if n_gen >= max_tokens:
                    break
                id_one[0] = tid
                pos_one[0] = pos
                self.lib.bz_embed_ids(id_one, 1, x_one)
                rc = self._cuda_lib.awzeal_cuda_batch_step(x_one, slot_one, pos_one, 1, out_one)
                if rc <= -2:
                    _note_cuda_rc("mux_join.batch_step", rc, sticky=True)
                if rc != 0:
                    raise RuntimeError(f"mux_join decode failed rc={rc}")
                _note_cuda_rc("mux_join.batch_step", 0)
                tid = int(out_one[0])
                pos += 1
            t_dec = max(1e-6, time.monotonic() - t_dec0)
            sess["pos"] = pos
        return {
            "src_slot": src_slot,
            "reused_global_tokens": sess["pos"] - len(j_ids) - n_gen,
            "appended_join_tokens": len(j_ids),
            "completion_tokens": n_gen,
            "decode_tps": round(n_gen / t_dec, 2),
            "wall_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "synthesis": "".join(chunks).strip(),
        }

    def _start_batch_scheduler(self) -> None:
        self._sched_cond = threading.Condition()
        self._sched_pending: list[dict[str, Any]] = []
        self._sched_thread = threading.Thread(target=self._batch_loop, daemon=True)
        self._sched_thread.start()

    def _batch_loop(self) -> None:
        """vLLM-style iteration-level continuous batching loop over bucketed CUDA Graphs (B in {1,2,4,8})."""
        # Probe n_embd once via a 1-token embed into a generous buffer (max E=8192)
        probe_id = (ctypes.c_int32 * 1)(0)
        probe_x = (ctypes.c_float * 8192)()
        E = int(self.lib.bz_embed_ids(probe_id, 1, probe_x))
        if E <= 0:
            return
        max_b = min(8, self.num_slots)
        in_use_slots: set[int] = set()
        active: list[dict[str, Any]] = []
        paused_prefill: list[dict[str, Any]] = []
        x_prefill = (ctypes.c_float * (256 * E))()
        x_batch = (ctypes.c_float * (8 * E))()
        ids_batch = (ctypes.c_int32 * 8)()
        slots_u32 = (ctypes.c_uint32 * 8)()
        pos_u32 = (ctypes.c_uint32 * 8)()
        out_ids = (ctypes.c_int32 * 8)()
        first_id = (ctypes.c_int32 * 1)()
        piece_buf = ctypes.create_string_buffer(256)
        h_buf = (ctypes.c_float * E)()
        im_end_id = int(self.lib.bz_token_id(b"<|im_end|>"))
        think_end_id = int(self.lib.bz_token_id(b"</think>"))
        think_close_tail: list[int] = []
        if think_end_id >= 0:
            if hasattr(self.lib, "bz_tokenize") and hasattr(self, "_tokenize_raw"):
                try:
                    with self._lock:
                        nl1 = self._tokenize_raw("\n")
                        nl2 = self._tokenize_raw("\n\n")
                    think_close_tail = list(nl1) + [think_end_id] + list(nl2)
                except Exception:
                    think_close_tail = [think_end_id]
            else:
                think_close_tail = [think_end_id]
        has_read_h = hasattr(self._cuda_lib, "awzeal_cuda_read_hidden")
        has_sample_logits = hasattr(self._cuda_lib, "awzeal_cuda_sample_logits")
        has_batch_zos = (
            hasattr(self._cuda_lib, "awzeal_cuda_batch_step_sample_launch")
            and hasattr(self._cuda_lib, "awzeal_cuda_batch_step_sample_sync")
        )
        samp_ctrl = _AwzealBatchSampleCtrl()
        samp_out = ctypes.c_int32(0)

        def _check_stop_seqs(req_d: dict[str, Any], ch: str) -> tuple[bool, str]:
            stop_seqs = req_d["stop_seqs"]
            if not stop_seqs:
                return False, ch
            acc = req_d["acc"]
            max_s = req_d.get("_max_stop_len")
            if max_s is None:
                max_s = max((len(s) for s in stop_seqs), default=0)
                req_d["_max_stop_len"] = max_s
            win_start = max(0, len(acc) - len(ch) - max_s)
            win = acc[win_start:]
            for s in stop_seqs:
                idx = win.find(s)
                if idx >= 0:
                    cut = (win_start + idx) - (len(acc) - len(ch))
                    return True, (ch[:cut] if cut > 0 else "")
            return False, ch

        def _fill_sample_ctrl(reqs_list: list[dict[str, Any]]) -> int:
            need_sample = 0
            for b, req_d in enumerate(reqs_list):
                if req_d["forced_queue"]:
                    samp_ctrl.do_sample[b] = 0
                    samp_ctrl.n_recent[b] = 0
                    continue
                temp = float(req_d.get("temperature") or 0.0)
                rep_pen = float(req_d.get("repeat_penalty") if req_d.get("repeat_penalty") is not None else 1.0)
                pres_pen = float(req_d.get("presence_penalty") or 0.0)
                if temp <= 1e-5 and abs(rep_pen - 1.0) <= 1e-5 and abs(pres_pen) <= 1e-5:
                    samp_ctrl.do_sample[b] = 0
                    samp_ctrl.n_recent[b] = 0
                    continue
                need_sample = 1
                samp_ctrl.do_sample[b] = 1
                samp_ctrl.temperature[b] = temp
                samp_ctrl.top_k[b] = int(req_d.get("top_k") or 0)
                samp_ctrl.top_p[b] = float(req_d.get("top_p") if req_d.get("top_p") is not None else 0.95)
                samp_ctrl.min_p[b] = float(req_d.get("min_p") or 0.0)
                samp_ctrl.repeat_penalty[b] = rep_pen
                samp_ctrl.presence_penalty[b] = pres_pen
                samp_ctrl.seed[b] = (
                    int(req_d.get("rng_seed") or 1)
                    ^ ((int(req_d.get("n_gen") or 0) + 1) * 0x9E3779B97F4A7C15)
                ) & 0xFFFFFFFFFFFFFFFF
                if abs(rep_pen - 1.0) > 1e-5 or abs(pres_pen) > 1e-5:
                    rec = req_d.get("recent_ids") or []
                    n_rec = min(256, len(rec))
                    samp_ctrl.n_recent[b] = n_rec
                    if n_rec > 0:
                        arr = array.array("i", rec[-n_rec:])
                        buf_addr, _ = arr.buffer_info()
                        ctypes.memmove(ctypes.addressof(samp_ctrl.recent_ids[b]), buf_addr, n_rec * 4)
                else:
                    samp_ctrl.n_recent[b] = 0
            return need_sample

        def _launch_batch_zos(reqs_list: list[dict[str, Any]]) -> int:
            b_cnt = len(reqs_list)
            for b, req_d in enumerate(reqs_list):
                ids_batch[b] = req_d["last_tok"]
                slots_u32[b] = req_d["slot"]
                pos_u32[b] = req_d["pos"]
            need_sample = _fill_sample_ctrl(reqs_list)
            with self._lock:
                self.lib.bz_embed_ids(ids_batch, b_cnt, x_batch)
                rc_l = int(self._cuda_lib.awzeal_cuda_batch_step_sample_launch(
                    x_batch, slots_u32, pos_u32, b_cnt,
                    ctypes.byref(samp_ctrl) if need_sample else None,
                    need_sample,
                ))
            _note_cuda_rc("batch_step", rc_l, sticky=(rc_l in (-2, -3, -4, -5, -6, -9) or rc_l <= -2))
            return rc_l

        def _sample_step_token(req_d: dict[str, Any], row_idx: int, argmax_tid: int) -> int:
            if not has_sample_logits:
                return argmax_tid
            temp = float(req_d.get("temperature") or 0.0)
            rep_pen = float(req_d.get("repeat_penalty") if req_d.get("repeat_penalty") is not None else 1.0)
            pres_pen = float(req_d.get("presence_penalty") or 0.0)
            if temp <= 1e-5 and abs(rep_pen - 1.0) <= 1e-5 and abs(pres_pen) <= 1e-5:
                return argmax_tid
            top_k = int(req_d.get("top_k") or 0)
            top_p = float(req_d.get("top_p") if req_d.get("top_p") is not None else 0.95)
            min_p = float(req_d.get("min_p") or 0.0)
            rec = req_d.get("recent_ids") or []
            n_rec = min(256, len(rec))
            rec_ptr = (ctypes.c_int32 * n_rec)(*rec[-n_rec:]) if n_rec > 0 else None
            step_seed = (
                int(req_d.get("rng_seed") or 1)
                ^ ((int(req_d.get("n_gen") or 0) + 1) * 0x9E3779B97F4A7C15)
            ) & 0xFFFFFFFFFFFFFFFF
            with self._lock:
                rc_s = int(self._cuda_lib.awzeal_cuda_sample_logits(
                    int(row_idx),
                    ctypes.c_float(temp),
                    ctypes.c_int32(top_k),
                    ctypes.c_float(top_p),
                    ctypes.c_float(min_p),
                    ctypes.c_float(rep_pen),
                    ctypes.c_float(pres_pen),
                    rec_ptr,
                    ctypes.c_uint32(n_rec),
                    ctypes.c_uint64(step_seed),
                    ctypes.byref(samp_out),
                ))
            if rc_s <= -2:
                _note_cuda_rc("sample_logits", rc_s, sticky=True)
            elif rc_s == 0:
                _note_cuda_rc("sample_logits", 0)
            return int(samp_out.value) if rc_s == 0 else argmax_tid

        def _apply_reasoning_budget(req_d: dict[str, Any], tid: int) -> int:
            if not req_d.get("in_think"):
                return tid
            if think_end_id >= 0 and tid == think_end_id:
                req_d["in_think"] = False
                return tid
            if tid in self._eos_ids:
                req_d["in_think"] = False
                return tid
            req_d["think_tokens"] = int(req_d.get("think_tokens") or 0) + 1
            budget = int(req_d.get("reasoning_budget") or 0)
            if budget > 0 and req_d["think_tokens"] >= budget and think_close_tail:
                req_d["in_think"] = False
                q_close = list(think_close_tail)
                first_close = int(q_close.pop(0))
                if q_close:
                    req_d["forced_queue"].extend(q_close)
                return first_close
            return tid

        def _release_req_slot(req_d: dict[str, Any], commit_cache: bool = False) -> None:
            sid = req_d.get("slot")
            if sid is not None:
                sid_i = int(sid)
                ev_toks = req_d.get("eval_tokens")
                commit_vlk = (
                    self._versioned_lora_key(tuple(req_d.get("lora_key") or ()))
                    if (commit_cache and isinstance(ev_toks, list) and ev_toks)
                    else None
                )
                with self._slot_cache_lock:
                    if commit_vlk is not None:
                        self._slot_cached_ids[sid_i] = ev_toks
                        self._slot_cached_lora[sid_i] = commit_vlk
                    else:
                        self._slot_cached_ids[sid_i] = []
                        self._slot_cached_lora.pop(sid_i, None)
                in_use_slots.discard(sid_i)
            pin_tok = req_d.pop("pin_token", None)
            if pin_tok is not None and hasattr(pin_tok, "release"):
                try:
                    pin_tok.release()
                except Exception:
                    pass
            done_ev = req_d.get("done_event")
            if done_ev is not None:
                done_ev.set()

        def _notify_preempt(paused_bg: int, prefill_preempt: bool = False) -> None:
            cb = getattr(self, "_on_bg_preempt", None)
            if cb is not None:
                try:
                    cb(paused_bg_slots=paused_bg, prefill_preempt=prefill_preempt)
                except Exception:
                    pass

        def _check_req_abort(req_d: dict[str, Any], now_ts: float) -> str | None:
            if req_d.get("cancel"):
                return str(req_d.get("abort_reason") or "cancelled")
            cc = req_d.get("cancel_check")
            if cc is not None and (now_ts - float(req_d.get("_last_cc_ts") or 0.0)) >= 0.2:
                req_d["_last_cc_ts"] = now_ts
                try:
                    if cc():
                        req_d["cancel"] = True
                        return "client_disconnected"
                except Exception:
                    pass
            max_age = req_d.get("max_slot_age_s")
            if max_age is None:
                max_age = getattr(self, "max_slot_age_s", 600.0)
            max_age_f = float(max_age or 0.0)
            if max_age_f > 0.0:
                created_at = float(req_d.get("created_at") or now_ts)
                if (now_ts - created_at) >= max_age_f:
                    req_d["cancel"] = True
                    return "max_age"
            return None

        def _evict_req(req_d: dict[str, Any], reason: str, now_ts: float, commit_cache: bool = False) -> None:
            sid = req_d.get("slot")
            if reason == "max_age":
                max_age_f = float(req_d.get("max_slot_age_s") or getattr(self, "max_slot_age_s", 600.0) or 600.0)
                req_d["q"].put(("err", TimeoutError(f"slot max age exceeded ({max_age_f:.1f}s)")))
            else:
                req_d["q"].put(("done", None))
            _release_req_slot(req_d, commit_cache=commit_cache)
            if reason in ("client_disconnected", "max_age"):
                cb = getattr(self, "_on_slot_reaped", None)
                if cb is not None:
                    try:
                        age_s = max(0.0, now_ts - float(req_d.get("created_at") or now_ts))
                        cb(slot_id=sid, reason=reason, age_s=age_s)
                    except Exception:
                        pass

        def _has_admittable_pending_interactive(cur_lora_key: tuple[tuple[int, float], ...] | None) -> bool:
            lora_on = self._has_lora_support()
            with self._sched_cond:
                for r in self._sched_pending:
                    if not (r.get("is_interactive") and not r.get("cancel")):
                        continue
                    if lora_on and cur_lora_key is not None and tuple(r.get("lora_key") or ()) != cur_lora_key:
                        continue
                    aslot = r.get("assigned_slot")
                    if aslot is not None:
                        aslot_i = int(aslot)
                        if 0 <= aslot_i < max_b and aslot_i not in in_use_slots:
                            return True
                    elif len(in_use_slots) < max_b:
                        return True
                return False

        def _maybe_fire_edit(req_d: dict[str, Any], row_idx: int, cur_tid: int) -> int:
            if not has_read_h or self._edit_bank.count() == 0:
                return cur_tid
            cands = self._edit_bank.match_candidates(req_d["recent_ids"], self._piece_str, req_d["fired_edits"])
            if not cands:
                return cur_tid
            with self._lock:
                rc_h = int(self._cuda_lib.awzeal_cuda_read_hidden(row_idx, h_buf))
            if rc_h <= -2:
                _note_cuda_rc("mux_fork.read_hidden", rc_h, sticky=True)
            if rc_h != 0:
                return cur_tid
            rec, _sim = self._edit_bank.best_match(cands, h_buf)
            if rec is None:
                return cur_tid
            req_d["fired_edits"].add(rec["id"])
            q_toks = list(rec["answer_ids"])
            if rec.get("stop_after", True) and im_end_id >= 0:
                q_toks.append(im_end_id)
            if q_toks:
                new_tid = int(q_toks.pop(0))
                req_d["forced_queue"].extend(q_toks)
                return new_tid
            return cur_tid

        while not self._stop:
            preempt_on = bool(getattr(self, "interactive_preempt", True))
            with self._sched_cond:
                while not self._stop and not active and not paused_prefill and not self._sched_pending:
                    self._sched_cond.wait(timeout=0.05)
                if self._stop:
                    break
                has_inter_active_or_pending = (
                    any(r.get("is_interactive") and not r.get("cancel") for r in active)
                    or any(r.get("is_interactive") and not r.get("cancel") for r in self._sched_pending)
                )
                new_reqs: list[dict[str, Any]] = []
                # Resume paused background prefills only when no interactive request is active or pending
                if paused_prefill and not (preempt_on and has_inter_active_or_pending):
                    new_reqs.extend(paused_prefill)
                    paused_prefill.clear()

                now_loop = time.monotonic()
                batch_lora_key: tuple[tuple[int, float], ...] | None = None
                if active:
                    batch_lora_key = tuple(active[0].get("lora_key") or ())
                elif new_reqs:
                    batch_lora_key = tuple(new_reqs[0].get("lora_key") or ())
                remaining_pending: list[dict[str, Any]] = []
                for req in self._sched_pending:
                    abort_reason = _check_req_abort(req, now_loop)
                    if abort_reason is not None:
                        _evict_req(req, abort_reason, now_loop, commit_cache=False)
                        continue
                    if preempt_on and has_inter_active_or_pending and not req.get("is_interactive"):
                        remaining_pending.append(req)
                        continue
                    req_lk = tuple(req.get("lora_key") or ())
                    if self._has_lora_support() and batch_lora_key is not None and req_lk != batch_lora_key:
                        # Isolate distinct LoRA adapter sets at batch boundaries (zero cross-adapter bleed).
                        remaining_pending.append(req)
                        continue
                    aslot = req.get("assigned_slot")
                    if aslot is not None:
                        aslot_i = int(aslot)
                        if 0 <= aslot_i < max_b and aslot_i not in in_use_slots:
                            req["slot"] = aslot_i
                            in_use_slots.add(aslot_i)
                            if batch_lora_key is None:
                                batch_lora_key = req_lk
                            new_reqs.append(req)
                            continue
                        remaining_pending.append(req)
                    else:
                        free_slots = [s for s in range(max_b) if s not in in_use_slots]
                        free_s = None
                        if free_slots:
                            free_s = free_slots[0]
                            req_pids = req.get("prompt_ids")
                            if (
                                len(free_slots) > 1
                                and req_pids
                                and req.get("prompt_embds") is None
                                and int(req.get("rope_delta") or 0) == 0
                            ):
                                _meta = getattr(self, "_gguf_meta", None)
                                _is_pure_attn = isinstance(_meta, dict) and ("n_rec" in _meta) and int(_meta["n_rec"] or 0) == 0
                                _req_vlk = self._versioned_lora_key(req_lk)
                                best_reuse = -1
                                with self._slot_cache_lock:
                                    for cand_s in free_slots:
                                        if self._slot_cached_lora.get(cand_s, ()) != _req_vlk:
                                            continue
                                        rlen = compute_slot_prefix_reuse(
                                            req_pids,
                                            self._slot_cached_ids.get(cand_s),
                                            is_pure_attn=_is_pure_attn,
                                        )
                                        if rlen > best_reuse:
                                            best_reuse = rlen
                                            free_s = cand_s
                        if free_s is not None:
                            req["slot"] = free_s
                            in_use_slots.add(free_s)
                            if batch_lora_key is None:
                                batch_lora_key = req_lk
                            new_reqs.append(req)
                            continue
                        remaining_pending.append(req)
                self._sched_pending = remaining_pending

            if self._has_lora_support() and batch_lora_key is not None:
                with self._lock:
                    self._apply_lora_key_locked(batch_lora_key)

            # 1. Prefill newly admitted or resumed requests (chunked <= 128 tokens, DeltaNet-safe KV reuse + chunk preemption)
            preempted_this_pass = False
            for r_idx, req in enumerate(new_reqs):
                if preempted_this_pass:
                    if not req.get("is_interactive"):
                        paused_prefill.append(req)
                    else:
                        with self._sched_cond:
                            self._sched_pending.insert(0, req)
                            in_use_slots.discard(int(req["slot"]))
                    continue
                slot = req["slot"]
                now_pre = time.monotonic()
                abort_reason = _check_req_abort(req, now_pre)
                if abort_reason is not None:
                    _evict_req(req, abort_reason, now_pre, commit_cache=False)
                    continue
                pids = req.get("prompt_ids")
                pembds = req.get("prompt_embds")
                pthw = req.get("pos_thw")
                rope_delta = int(req.get("rope_delta") or 0)
                n_p = int(req["n_prompt"])

                if "prefill_pos" in req:
                    # Resuming a chunk-preempted background prefill — GPU KV+SSM [0..pos-1] is intact!
                    pos = int(req["prefill_pos"])
                    reuse_len = int(req.get("cached_tokens") or 0)
                    t0 = float(req.get("prefill_t0") or time.monotonic())
                else:
                    t0 = time.monotonic()
                    req["prefill_t0"] = t0
                    # KV prefix reuse:
                    # - Pure-attention models (n_rec == 0, e.g. AitherCore 3B/8B/14B): ANY common
                    #   prefix [0..lcp-1] is 100% bit-exact in KV cache (new conversations share the
                    #   system+tools prefix; tool follow-ups and repeated prompts reuse ~95-99%).
                    # - Hybrid DeltaNet models (n_rec > 0): recurrent SSM state cannot be rewound, so
                    #   continuation is bit-exact iff the new prompt strictly extends `cached`.
                    reuse_len = 0
                    req_vlk = self._versioned_lora_key(tuple(req.get("lora_key") or ()))
                    _meta = getattr(self, "_gguf_meta", None)
                    is_pure_attn = isinstance(_meta, dict) and ("n_rec" in _meta) and int(_meta["n_rec"] or 0) == 0
                    with self._slot_cache_lock:
                        cached = self._slot_cached_ids.get(slot)
                        cached_lk = self._slot_cached_lora.get(slot, ())
                        if (
                            pembds is None
                            and rope_delta == 0
                            and pids
                            and cached
                            and cached_lk == req_vlk
                        ):
                            reuse_len = compute_slot_prefix_reuse(pids, cached, is_pure_attn=is_pure_attn)
                        # Fail-closed: invalidate cache before mutating GPU KV/SSM state
                        self._slot_cached_ids[slot] = []
                        self._slot_cached_lora.pop(slot, None)
                        self._slot_last_reused[slot] = reuse_len

                    req["cached_tokens"] = reuse_len
                    if reuse_len == 0:
                        with self._lock:
                            self._cuda_lib.awzeal_cuda_slot_reset(slot)
                    pos = reuse_len

                last_cn = 1
                paused_mid = False
                while pos < n_p:
                    now_chk = time.monotonic()
                    abort_reason = _check_req_abort(req, now_chk)
                    if abort_reason is not None:
                        _evict_req(req, abort_reason, now_chk, commit_cache=False)
                        slot = -1
                        break
                    # Preempt background prefill between 256-token chunks if an interactive request arrives!
                    if preempt_on and not req.get("is_interactive") and _has_admittable_pending_interactive(None):
                        req["prefill_pos"] = pos
                        paused_prefill.append(req)
                        paused_mid = True
                        preempted_this_pass = True
                        bg_paused_cnt = len(paused_prefill) + sum(1 for r in active if not r.get("is_interactive"))
                        _notify_preempt(paused_bg=bg_paused_cnt, prefill_preempt=True)
                        break
                    cn = min(256, n_p - pos)
                    last_cn = cn
                    want = 1 if (pos + cn == n_p) else 0
                    if pembds is not None:
                        x_slice = pembds[pos : pos + cn]
                        thw_slice = pthw[pos : pos + cn]
                        with self._lock:
                            rc = self._cuda_lib.awzeal_cuda_slot_prefill_ex(
                                slot,
                                x_slice.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                                thw_slice.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                                cn, pos, rope_delta, want, first_id,
                            )
                    else:
                        chunk_ids = (ctypes.c_int32 * cn)(*pids[pos : pos + cn])
                        with self._lock:
                            self.lib.bz_embed_ids(chunk_ids, cn, x_prefill)
                            rc = self._cuda_lib.awzeal_cuda_slot_prefill(slot, x_prefill, cn, pos, want, first_id)
                    _note_cuda_rc("slot_prefill", rc, sticky=(rc <= -4))
                    if rc != 0:
                        req["q"].put(("err", RuntimeError(f"slot_prefill rc={rc}")))
                        _release_req_slot(req, commit_cache=False)
                        slot = -1
                        break
                    pos += cn
                if slot < 0 or paused_mid:
                    continue
                req.pop("prefill_pos", None)
                req["eval_tokens"] = list(pids) if (pembds is None and rope_delta == 0 and pids) else None
                req["cached_tokens"] = reuse_len
                req["t_prefill"] = max(1e-6, time.monotonic() - t0)
                req["t_dec0"] = time.monotonic()
                req["pos"] = n_p
                req["recent_ids"] = list(pids[-256:]) if pids else []
                req["fired_edits"] = set()
                req["forced_queue"] = []
                req["think_tokens"] = 0
                req["n_gen"] = 0
                req["utf8_dec"] = codecs.getincrementaldecoder("utf-8")("replace")
                tid = _sample_step_token(req, 0, int(first_id[0]))
                tid = _maybe_fire_edit(req, last_cn - 1, tid)
                tid = _apply_reasoning_budget(req, tid)
                if tid in self._eos_ids or req["max_tokens"] <= 0:
                    req["q"].put(("done", None))
                    _release_req_slot(req, commit_cache=True)
                    continue
                req["recent_ids"].append(tid)
                if len(req["recent_ids"]) > 256:
                    del req["recent_ids"][:-256]
                raw_b = self._piece_bytes(tid, piece_buf)
                ch = req["utf8_dec"].decode(raw_b, final=False) if raw_b else ""
                req["n_gen"] = 1
                req["acc"] = ch
                req["last_tok"] = tid
                hit_stop, ch_out = _check_stop_seqs(req, ch)
                if hit_stop or req["n_gen"] >= req["max_tokens"]:
                    if ch_out:
                        req["q"].put(("tok", (ch_out, n_p, 1, req["t_prefill"], max(1e-6, time.monotonic() - req["t_dec0"]))))
                    req["q"].put(("done", None))
                    _release_req_slot(req, commit_cache=True)
                    continue
                if ch:
                    req["q"].put(("tok", (ch, n_p, 1, req["t_prefill"], max(1e-6, time.monotonic() - req["t_dec0"]))))
                active.append(req)

            # Prune cancelled, disconnected, or max-age-exceeded requests from BOTH active and paused_prefill
            now_prune = time.monotonic()
            if paused_prefill:
                kept_pp: list[dict[str, Any]] = []
                for req in paused_prefill:
                    abort_reason = _check_req_abort(req, now_prune)
                    if abort_reason is not None:
                        _evict_req(req, abort_reason, now_prune, commit_cache=False)
                    else:
                        kept_pp.append(req)
                paused_prefill = kept_pp

            if active:
                kept: list[dict[str, Any]] = []
                for req in active:
                    abort_reason = _check_req_abort(req, now_prune)
                    if abort_reason is not None:
                        _evict_req(req, abort_reason, now_prune, commit_cache=(abort_reason == "cancelled"))
                    else:
                        kept.append(req)
                active = kept
            if not active:
                continue

            # If a pending interactive request arrived while we had background active, loop immediately to admit it first!
            cur_blk = tuple(active[0].get("lora_key") or ()) if active else None
            if preempt_on and not any(r.get("is_interactive") for r in active) and _has_admittable_pending_interactive(cur_blk):
                continue

            # 2. ONE bucketed CUDA Graph step — exclusive interactive stepping when interactive_preempt is ON!
            interactive_active = [r for r in active if r.get("is_interactive")]
            if preempt_on and interactive_active:
                step_reqs = interactive_active
                paused_bg_active = [r for r in active if not r.get("is_interactive")]
                n_paused_bg = len(paused_bg_active) + len(paused_prefill)
                if n_paused_bg > 0:
                    _notify_preempt(paused_bg=n_paused_bg, prefill_preempt=False)
            else:
                step_reqs = active
                paused_bg_active = []

            # 2. DeepInfer-derived Batched Target-Sampling CUDA Graphs + Zero-Overhead Async Scheduling (ZOS)
            if has_batch_zos:
                rc_launch = _launch_batch_zos(step_reqs)
                if rc_launch != 0:
                    for req in step_reqs:
                        req["q"].put(("err", RuntimeError(f"batch_step_launch rc={rc_launch}")))
                        _release_req_slot(req, commit_cache=False)
                    active = paused_bg_active
                    continue

                cur_reqs = step_reqs
                while True:
                    B_cur = len(cur_reqs)
                    # Wait on step_done_ev WITHOUT holding self._lock so concurrent HTTP/tokenize/status
                    # threads never starve while GPU executes the 15-18ms forward+sample graph!
                    rc_sync = int(self._cuda_lib.awzeal_cuda_batch_step_sample_sync(B_cur, out_ids))
                    _note_cuda_rc("batch_step", rc_sync, sticky=(rc_sync <= -2))
                    if rc_sync != 0:
                        for req in cur_reqs:
                            req["q"].put(("err", RuntimeError(f"batch_step_sync rc={rc_sync}")))
                            _release_req_slot(req, commit_cache=False)
                        active = paused_bg_active
                        break

                    now = time.monotonic()
                    has_edits = self._edit_bank.count() > 0
                    step_decisions: list[tuple[dict[str, Any], int, int, bool, bool]] = []
                    cand_next: list[dict[str, Any]] = []
                    any_stop_seqs = False
                    for b, req in enumerate(cur_reqs):
                        if req.get("eval_tokens") is not None:
                            req["eval_tokens"].append(int(req["last_tok"]))
                        if req["forced_queue"]:
                            tid = int(req["forced_queue"].pop(0))
                        else:
                            tid = int(out_ids[b])
                            if has_edits:
                                tid = _maybe_fire_edit(req, b, tid)
                            tid = _apply_reasoning_budget(req, tid)
                        next_pos = req["pos"] + 1
                        eos_or_ctx = (tid in self._eos_ids) or (next_pos >= self.ctx)
                        next_ngen = req["n_gen"] + 1
                        hit_max = (not eos_or_ctx) and (next_ngen >= req["max_tokens"])
                        if req["stop_seqs"]:
                            any_stop_seqs = True
                        step_decisions.append((req, tid, next_ngen, eos_or_ctx, hit_max))
                        if not eos_or_ctx and not hit_max and not req.get("cancel"):
                            cand_next.append(req)

                    # Decide whether we can overlap step(N+1) GPU execution with step(N) CPU post-processing:
                    # Safe iff no pending arrivals/prefills, no active edits, no stop_seqs, no mux sessions,
                    # and preemption ownership is unchanged.
                    can_overlap = (
                        bool(cand_next)
                        and not self._stop
                        and not has_edits
                        and not any_stop_seqs
                        and not paused_prefill
                        and not self._sched_pending
                        and not self._mux_sessions
                        and (not paused_bg_active or any(r.get("is_interactive") for r in cand_next))
                    )

                    next_reqs_launched: list[dict[str, Any]] = []
                    launch_failed_ids: set[int] = set()
                    if can_overlap:
                        # Fast <5us state advance for continuing lanes before launching step(N+1) on GPU
                        for req, tid, next_ngen, eos_or_ctx, hit_max in step_decisions:
                            if not eos_or_ctx and not hit_max and not req.get("cancel"):
                                req["pos"] += 1
                                req["n_gen"] = next_ngen
                                req["last_tok"] = tid
                                req["recent_ids"].append(tid)
                                if len(req["recent_ids"]) > 256:
                                    del req["recent_ids"][:-256]
                        rc_next = _launch_batch_zos(cand_next)
                        if rc_next == 0:
                            next_reqs_launched = cand_next
                            if paused_bg_active:
                                _notify_preempt(paused_bg=len(paused_bg_active) + len(paused_prefill), prefill_preempt=False)
                        else:
                            can_overlap = False
                            for req in cand_next:
                                launch_failed_ids.add(id(req))
                                req["q"].put(("err", RuntimeError(f"batch_step_launch rc={rc_next}")))
                                _release_req_slot(req, commit_cache=False)

                    # CPU post-processing for step(N) — runs 100% IN PARALLEL while GPU executes step(N+1)!
                    still_stepped: list[dict[str, Any]] = []
                    launched_ids = {id(r) for r in next_reqs_launched}
                    for req, tid, next_ngen, eos_or_ctx, hit_max in step_decisions:
                        if id(req) in launch_failed_ids:
                            continue
                        if eos_or_ctx:
                            req["pos"] += 1
                            tail_ch = req["utf8_dec"].decode(b"", final=True)
                            if tail_ch:
                                req["q"].put(("tok", (tail_ch, req["n_prompt"], req["n_gen"], req["t_prefill"], max(1e-6, now - req["t_dec0"]))))
                            req["q"].put(("done", None))
                            _release_req_slot(req, commit_cache=True)
                            continue

                        in_next = id(req) in launched_ids
                        if not in_next and not can_overlap:
                            # Advance state now if not already advanced above
                            if req["n_gen"] < next_ngen:
                                req["pos"] += 1
                                req["n_gen"] = next_ngen
                                req["last_tok"] = tid
                                req["recent_ids"].append(tid)
                                if len(req["recent_ids"]) > 256:
                                    del req["recent_ids"][:-256]
                        elif not in_next and can_overlap:
                            # Lane finished on hit_max or cancel while siblings overlapped
                            req["pos"] += 1
                            req["n_gen"] = next_ngen
                            req["last_tok"] = tid

                        raw_b = self._piece_bytes(tid, piece_buf)
                        ch = req["utf8_dec"].decode(raw_b, final=False) if raw_b else ""
                        req["acc"] += ch
                        hit_stop, ch_out = _check_stop_seqs(req, ch)
                        if hit_stop:
                            if ch_out:
                                req["q"].put(("tok", (ch_out, req["n_prompt"], next_ngen, req["t_prefill"], max(1e-6, now - req["t_dec0"]))))
                            req["q"].put(("done", None))
                            _release_req_slot(req, commit_cache=True)
                            continue
                        if ch:
                            req["q"].put(("tok", (ch, req["n_prompt"], next_ngen, req["t_prefill"], max(1e-6, now - req["t_dec0"]))))
                        if hit_max:
                            req["q"].put(("done", None))
                            _release_req_slot(req, commit_cache=True)
                        elif req.get("cancel"):
                            req["q"].put(("done", None))
                            _release_req_slot(req, commit_cache=True)
                        elif not in_next:
                            still_stepped.append(req)

                    if next_reqs_launched:
                        # Non-destructive disconnect/max-age probe overlapped while GPU runs step(N+1);
                        # flagged requests drain cleanly right after step(N+1) sync!
                        now_probe = time.monotonic()
                        for req in next_reqs_launched:
                            _check_req_abort(req, now_probe)
                        cur_reqs = next_reqs_launched
                        continue

                    active = still_stepped + paused_bg_active
                    break
                continue

            # Legacy fallback path (when older libawzeal_cuda.so lacks ZOS/batched graph sampling)
            B = len(step_reqs)
            for b, req in enumerate(step_reqs):
                ids_batch[b] = req["last_tok"]
                slots_u32[b] = req["slot"]
                pos_u32[b] = req["pos"]
            with self._lock:
                self.lib.bz_embed_ids(ids_batch, B, x_batch)
                rc = self._cuda_lib.awzeal_cuda_batch_step(x_batch, slots_u32, pos_u32, B, out_ids)
            _note_cuda_rc("batch_step", rc, sticky=(rc in (-2, -3, -4, -5) or rc <= -2))
            if rc != 0:
                for req in step_reqs:
                    req["q"].put(("err", RuntimeError(f"batch_step rc={rc}")))
                    _release_req_slot(req, commit_cache=False)
                active = paused_bg_active
                continue

            now = time.monotonic()
            still_stepped = []
            for b, req in enumerate(step_reqs):
                if req.get("eval_tokens") is not None:
                    req["eval_tokens"].append(int(req["last_tok"]))
                if req["forced_queue"]:
                    tid = int(req["forced_queue"].pop(0))
                else:
                    tid = _sample_step_token(req, b, int(out_ids[b]))
                    tid = _maybe_fire_edit(req, b, tid)
                    tid = _apply_reasoning_budget(req, tid)
                req["pos"] += 1
                if tid in self._eos_ids or req["pos"] >= self.ctx:
                    tail_ch = req["utf8_dec"].decode(b"", final=True)
                    if tail_ch:
                        req["q"].put(("tok", (tail_ch, req["n_prompt"], req["n_gen"], req["t_prefill"], max(1e-6, now - req["t_dec0"]))))
                    req["q"].put(("done", None))
                    _release_req_slot(req, commit_cache=True)
                    continue
                req["recent_ids"].append(tid)
                if len(req["recent_ids"]) > 256:
                    del req["recent_ids"][:-256]
                raw_b = self._piece_bytes(tid, piece_buf)
                ch = req["utf8_dec"].decode(raw_b, final=False) if raw_b else ""
                req["n_gen"] += 1
                req["acc"] += ch
                req["last_tok"] = tid
                hit_stop, ch_out = _check_stop_seqs(req, ch)
                if hit_stop:
                    if ch_out:
                        req["q"].put(("tok", (ch_out, req["n_prompt"], req["n_gen"], req["t_prefill"], max(1e-6, now - req["t_dec0"]))))
                    req["q"].put(("done", None))
                    _release_req_slot(req, commit_cache=True)
                    continue
                if ch:
                    req["q"].put(("tok", (ch, req["n_prompt"], req["n_gen"], req["t_prefill"], max(1e-6, now - req["t_dec0"]))))
                if req["n_gen"] >= req["max_tokens"]:
                    req["q"].put(("done", None))
                    _release_req_slot(req, commit_cache=True)
                else:
                    still_stepped.append(req)
            active = still_stepped + paused_bg_active

        for req_d in active:
            _release_req_slot(req_d, commit_cache=False)
        for req_d in paused_prefill:
            _release_req_slot(req_d, commit_cache=False)
        with self._sched_cond:
            for req_d in self._sched_pending:
                _release_req_slot(req_d, commit_cache=False)
            self._sched_pending.clear()

    def cuda_stats(self) -> dict[str, int]:
        if not self._cuda_lib:
            return {"gpu_permille": 0}
        u, mb, calls = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0)
        self._cuda_lib.awzeal_cuda_stats(ctypes.byref(u), ctypes.byref(mb), ctypes.byref(calls))
        return {"gpu_permille": self.gpu_permille, "tensors_cached": u.value, "vram_weights_mb": mb.value, "gpu_matmuls": calls.value}

    def _worker_loop(self, tid: int) -> None:
        while not self._stop:
            self.lib.bz_worker(tid)

    def _format_prompt(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        think: bool = False,
    ) -> str:
        """Render native Bonsai 2.5 / Qwen3.5 or Mistral 3 chat prompt string (for inspection & legacy paths)."""
        if getattr(self, "_is_mistral3", False):
            segs = _build_mistral3_chat_segments(messages, tools=tools, tool_choice=tool_choice)
        else:
            segs = _build_chat_segments(messages, think=think, tools=tools, tool_choice=tool_choice)
        return "".join(val for _kind, val in segs)

    def draft_step(self, ids: list[int], k: int = 4, reset: bool = False, restore_pos: int | None = None) -> list[int]:
        """Fast draft-model stepper: advances KV/DeltaNet on `ids`, checkpoints, and emits `k` draft token IDs."""
        with self._lock:
            if reset:
                self.lib.bz_reset()
                self._draft_pos = 0
            elif restore_pos is not None:
                if self._cuda_lib and hasattr(self._cuda_lib, "awzeal_cuda_rec_restore"):
                    self._cuda_lib.awzeal_cuda_rec_restore()
                self._draft_pos = restore_pos
            pos = self._draft_pos
            if ids:
                n = len(ids)
                arr = (ctypes.c_int32 * n)(*ids)
                i = 0
                last_out = (ctypes.c_int32 * 1)()
                while i < n:
                    cn = min(32, n - i)
                    if i + cn == n and hasattr(self.lib, "bz_eval_batch_argmax"):
                        out_arr = (ctypes.c_int32 * cn)()
                        self.lib.bz_eval_batch_argmax(
                            ctypes.cast(ctypes.byref(arr, i * 4), ctypes.POINTER(ctypes.c_int32)), cn, pos, out_arr
                        )
                        last_out[0] = out_arr[cn - 1]
                    else:
                        self.lib.bz_eval(
                            ctypes.cast(ctypes.byref(arr, i * 4), ctypes.POINTER(ctypes.c_int32)), cn, pos, 0
                        )
                    pos += cn
                    i += cn
                self._draft_pos = pos
                if self._cuda_lib and hasattr(self._cuda_lib, "awzeal_cuda_rec_checkpoint"):
                    self._cuda_lib.awzeal_cuda_rec_checkpoint()
                draft: list[int] = [int(last_out[0])]
                cur = (ctypes.c_int32 * 1)()
                out1 = (ctypes.c_int32 * 1)()
                for _ in range(max(0, k - 1)):
                    if draft[-1] in self._eos_ids or pos >= self.ctx:
                        break
                    cur[0] = draft[-1]
                    self.lib.bz_eval_batch_argmax(cur, 1, pos, out1)
                    pos += 1
                    draft.append(int(out1[0]))
                return draft
            return []

    def _generate_speculative(
        self,
        prompt: bytes,
        max_tokens: int,
        think: bool,
        stop_seqs: list[str],
        prompt_ids_override: list[int] | None = None,
        cancel_check: Any = None,
    ):
        """Lossless 4B-drafts-27B speculative decoding using bz_eval_batch_argmax + D2D DeltaNet checkpoint/restore."""
        import urllib.request
        def _is_cancelled() -> bool:
            if cancel_check is None:
                return False
            try:
                return bool(cancel_check())
            except Exception:
                return False

        buf = ctypes.create_string_buffer(256)
        t_prefill0 = time.monotonic()
        if prompt_ids_override:
            prompt_ids = list(prompt_ids_override)
            n_prompt = len(prompt_ids)
            if n_prompt >= self.ctx:
                raise ValueError(f"Prompt ({n_prompt} tokens) exceeds context limit ({self.ctx})")
            ids_buf = (ctypes.c_int32 * n_prompt)(*prompt_ids)
        else:
            id_cap = self.ctx
            ids_buf = (ctypes.c_int32 * id_cap)()
            n_prompt = int(self.lib.bz_chat_ids(prompt, 1 if think else 0, ids_buf, id_cap))
            if n_prompt <= 0:
                raise RuntimeError(f"bz_chat_ids failed rc={n_prompt}")
            prompt_ids = [int(ids_buf[i]) for i in range(n_prompt)]

        # Prefill target (all prompt tokens except last; keep last token to kick off verify)
        pos = 0
        while pos < n_prompt - 1:
            if _is_cancelled():
                return
            cn = min(32, (n_prompt - 1) - pos)
            self.lib.bz_eval(ctypes.cast(ctypes.byref(ids_buf, pos * 4), ctypes.POINTER(ctypes.c_int32)), cn, pos, 0)
            pos += cn
        cur_tok = prompt_ids[-1]
        t_prefill = max(1e-6, time.monotonic() - t_prefill0)

        # Prefill draft server + get first K draft tokens
        def _call_draft(payload: dict[str, Any]) -> list[int]:
            req = urllib.request.Request(
                f"{self.draft_url.rstrip('/')}/v1/draft_step",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            return json.loads(urllib.request.urlopen(req, timeout=30).read().decode())["draft_ids"]

        draft_ids = _call_draft({"reset": True, "ids": prompt_ids, "k": self.draft_k})
        n_gen = 0
        t_dec0 = time.monotonic()
        acc_text = ""
        k_buf = (ctypes.c_int32 * 32)()
        out_buf = (ctypes.c_int32 * 32)()
        self._last_spec_stats = {"proposed": 0, "accepted": 0, "steps": 0}

        while n_gen < max_tokens and pos < self.ctx - 1:
            if _is_cancelled():
                return
            # Checkpoint target DeltaNet state (<0.04 ms D2D)
            if self._cuda_lib and hasattr(self._cuda_lib, "awzeal_cuda_rec_checkpoint"):
                self._cuda_lib.awzeal_cuda_rec_checkpoint()
            batch = [cur_tok] + draft_ids[: min(self.draft_k, max(0, max_tokens - n_gen - 1))]
            T = len(batch)
            for i, tid in enumerate(batch):
                k_buf[i] = tid
            rc = int(self.lib.bz_eval_batch_argmax(k_buf, T, pos, out_buf))
            if rc < 0:
                raise RuntimeError(f"bz_eval_batch_argmax failed rc={rc}")
            target_next = [int(out_buf[i]) for i in range(T)]

            # Count accepted draft tokens (exact greedy match)
            n_acc = 0
            for i in range(T - 1):
                if target_next[i] == batch[i + 1]:
                    n_acc += 1
                else:
                    break
            self._last_spec_stats["proposed"] += (T - 1)
            self._last_spec_stats["accepted"] += n_acc
            self._last_spec_stats["steps"] += 1

            # Emitted tokens are target_next[0..n_acc] (always >= 1 token!)
            emitted = target_next[: n_acc + 1]
            # If partial rejection, restore target DeltaNet checkpoint and replay only [cur_tok] + draft[:n_acc]
            if n_acc < T - 1:
                if self._cuda_lib and hasattr(self._cuda_lib, "awzeal_cuda_rec_restore"):
                    self._cuda_lib.awzeal_cuda_rec_restore()
                replay = batch[: n_acc + 1]
                for i, tid in enumerate(replay):
                    k_buf[i] = tid
                self.lib.bz_eval(k_buf, len(replay), pos, 0)
            pos += (n_acc + 1)

            hit_stop = False
            for tid in emitted:
                if tid in self._eos_ids or n_gen >= max_tokens:
                    hit_stop = True
                    break
                raw_b = self._piece_bytes(tid, buf)
                chunk = raw_b.decode("utf-8", errors="replace") if raw_b else ""
                n_gen += 1
                acc_text += chunk
                for s in stop_seqs:
                    if s in acc_text:
                        cut = acc_text.index(s) - (len(acc_text) - len(chunk))
                        if cut > 0:
                            yield chunk[:cut], n_prompt, n_gen, t_prefill, max(1e-6, time.monotonic() - t_dec0)
                        hit_stop = True
                        break
                if hit_stop:
                    break
                if chunk:
                    yield chunk, n_prompt, n_gen, t_prefill, max(1e-6, time.monotonic() - t_dec0)
            if hit_stop:
                break

            cur_tok = emitted[-1]
            # Sync draft model to exact accepted prefix + bonus token
            draft_ids = _call_draft({
                "reset": False,
                "restore_pos": pos - len(emitted),
                "ids": emitted,
                "k": self.draft_k,
            })

    def generate_stream(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 128,
        think: bool = False,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        temperature: float = 0.0,
        top_p: float = 0.95,
        stop: list[str] | None = None,
        seed: int | None = None,
        slot_id: int | None = None,
        prompt_ids_override: list[int] | None = None,
        is_interactive: bool = False,
        cancel_check: Any = None,
        max_slot_age_s: float | None = None,
        top_k: int = 0,
        min_p: float = 0.0,
        repeat_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        reasoning_budget: int = 0,
        reasoning_effort: str | None = None,
        lora_key: tuple[tuple[int, float], ...] = (),
        pin_token: Any = None,
    ):
        try:
            has_images = _messages_have_images(messages)
            buf = ctypes.create_string_buffer(256)
            stop_seqs = [s for s in (stop or []) if s]
            rng_seed = int(seed) if seed is not None else (int(time.time_ns()) & 0xFFFFFFFFFFFFFFFF)
            if has_images:
                if not getattr(self, "_batch_ready", False):
                    raise ValueError("multimodal vision requires CUDA batch engine")
                all_emb, all_thw, rope_delta, n_prompt = self._build_multimodal_prefill(
                    messages, think=think, tools=tools, tool_choice=tool_choice
                )
                req_q: queue.Queue = queue.Queue()
                done_ev = threading.Event()
                req_obj = {
                    "prompt_embds": all_emb,
                    "pos_thw": all_thw,
                    "rope_delta": rope_delta,
                    "n_prompt": n_prompt,
                    "max_tokens": max_tokens,
                    "stop_seqs": stop_seqs,
                    "q": req_q,
                    "cancel": False,
                    "assigned_slot": slot_id,
                    "done_event": done_ev,
                    "is_interactive": bool(is_interactive),
                    "created_at": time.monotonic(),
                    "cancel_check": cancel_check,
                    "max_slot_age_s": max_slot_age_s,
                    "temperature": float(temperature),
                    "top_p": float(top_p),
                    "top_k": int(top_k),
                    "min_p": float(min_p),
                    "repeat_penalty": float(repeat_penalty),
                    "presence_penalty": float(presence_penalty),
                    "rng_seed": rng_seed,
                    "in_think": bool(think),
                    "reasoning_budget": int(reasoning_budget or 0),
                    "lora_key": tuple(lora_key or ()),
                    "pin_token": pin_token,
                }
                with self._sched_cond:
                    self._sched_pending.append(req_obj)
                    if pin_token is not None:
                        pin_token.handed_to_batch = True
                    pin_token = None
                    self._sched_cond.notify()
                try:
                    last_cc_ts = 0.0
                    while True:
                        if cancel_check is not None:
                            now_cc = time.monotonic()
                            if (now_cc - last_cc_ts) >= 0.05:
                                last_cc_ts = now_cc
                                try:
                                    if cancel_check():
                                        req_obj["abort_reason"] = "client_disconnected"
                                        req_obj["cancel"] = True
                                        with self._sched_cond:
                                            self._sched_cond.notify()
                                        return
                                except Exception:
                                    pass
                        try:
                            kind, payload = req_q.get(timeout=0.25)
                        except queue.Empty:
                            if cancel_check is not None:
                                last_cc_ts = time.monotonic()
                                try:
                                    if cancel_check():
                                        req_obj["abort_reason"] = "client_disconnected"
                                        req_obj["cancel"] = True
                                        with self._sched_cond:
                                            self._sched_cond.notify()
                                        return
                                except Exception:
                                    pass
                            continue
                        if kind == "tok":
                            yield payload
                        elif kind == "err":
                            raise payload
                        else:
                            return
                finally:
                    req_obj["cancel"] = True
                    with self._sched_cond:
                        self._sched_cond.notify()
                    done_ev.wait(timeout=5.0)

            has_native_tok = hasattr(self.lib, "bz_tokenize")
            prompt_ids: list[int] | None = None
            if prompt_ids_override is not None:
                prompt_ids = list(prompt_ids_override)
                if not prompt_ids:
                    raise RuntimeError("chat prompt tokenized to 0 tokens")
                if len(prompt_ids) >= self.ctx:
                    raise ValueError(f"Prompt ({len(prompt_ids)} tokens) exceeds context limit ({self.ctx})")
            elif has_native_tok:
                prompt_ids = self._build_chat_token_ids(
                    messages, think=think, tools=tools, tool_choice=tool_choice, reasoning_effort=reasoning_effort
                )
                if not prompt_ids:
                    raise RuntimeError("chat prompt tokenized to 0 tokens")
                if len(prompt_ids) >= self.ctx:
                    raise ValueError(f"Prompt ({len(prompt_ids)} tokens) exceeds context limit ({self.ctx})")

            if getattr(self, "_batch_ready", False) and not self.draft_url:
                if prompt_ids is None:
                    prompt = self._format_prompt(messages, tools=tools, tool_choice=tool_choice, think=think).encode("utf-8")
                    id_cap = self.ctx
                    ids_buf = (ctypes.c_int32 * id_cap)()
                    with self._lock:
                        n_prompt = int(self.lib.bz_chat_ids(prompt, 1 if think else 0, ids_buf, id_cap))
                    if n_prompt <= 0:
                        raise RuntimeError(f"bz_chat_ids failed rc={n_prompt}")
                    if n_prompt >= self.ctx:
                        raise ValueError(f"Prompt ({n_prompt} tokens) exceeds context limit ({self.ctx})")
                    prompt_ids = [int(ids_buf[i]) for i in range(n_prompt)]
                n_prompt = len(prompt_ids)
                req_q: queue.Queue = queue.Queue()
                done_ev = threading.Event()
                req_obj = {
                    "prompt_ids": prompt_ids,
                    "n_prompt": n_prompt,
                    "max_tokens": max_tokens,
                    "stop_seqs": stop_seqs,
                    "q": req_q,
                    "cancel": False,
                    "assigned_slot": slot_id,
                    "done_event": done_ev,
                    "is_interactive": bool(is_interactive),
                    "created_at": time.monotonic(),
                    "cancel_check": cancel_check,
                    "max_slot_age_s": max_slot_age_s,
                    "temperature": float(temperature),
                    "top_p": float(top_p),
                    "top_k": int(top_k),
                    "min_p": float(min_p),
                    "repeat_penalty": float(repeat_penalty),
                    "presence_penalty": float(presence_penalty),
                    "rng_seed": rng_seed,
                    "in_think": bool(think),
                    "reasoning_budget": int(reasoning_budget or 0),
                    "lora_key": tuple(lora_key or ()),
                    "pin_token": pin_token,
                }
                with self._sched_cond:
                    self._sched_pending.append(req_obj)
                    if pin_token is not None:
                        pin_token.handed_to_batch = True
                    pin_token = None
                    self._sched_cond.notify()
                try:
                    last_cc_ts = 0.0
                    while True:
                        if cancel_check is not None:
                            now_cc = time.monotonic()
                            if (now_cc - last_cc_ts) >= 0.05:
                                last_cc_ts = now_cc
                                try:
                                    if cancel_check():
                                        req_obj["abort_reason"] = "client_disconnected"
                                        req_obj["cancel"] = True
                                        with self._sched_cond:
                                            self._sched_cond.notify()
                                        return
                                except Exception:
                                    pass
                        try:
                            kind, payload = req_q.get(timeout=0.25)
                        except queue.Empty:
                            if cancel_check is not None:
                                last_cc_ts = time.monotonic()
                                try:
                                    if cancel_check():
                                        req_obj["abort_reason"] = "client_disconnected"
                                        req_obj["cancel"] = True
                                        with self._sched_cond:
                                            self._sched_cond.notify()
                                        return
                                except Exception:
                                    pass
                            continue
                        if kind == "tok":
                            yield payload
                        elif kind == "err":
                            raise payload
                        else:
                            return
                finally:
                    req_obj["cancel"] = True
                    with self._sched_cond:
                        self._sched_cond.notify()
                    done_ev.wait(timeout=5.0)

            def _is_cancelled() -> bool:
                if cancel_check is None:
                    return False
                try:
                    return bool(cancel_check())
                except Exception:
                    return False

            if _is_cancelled():
                return

            prompt = self._format_prompt(messages, tools=tools, tool_choice=tool_choice, think=think).encode("utf-8")
            with self._lock:
                if _is_cancelled():
                    return
                self._apply_lora_key_locked(tuple(lora_key or ()))
                self.lib.bz_reset()
                if temperature <= 0.0 and self.draft_url and hasattr(self.lib, "bz_eval_batch_argmax"):
                    yield from self._generate_speculative(
                        prompt, max_tokens, think, stop_seqs,
                        prompt_ids_override=prompt_ids,
                        cancel_check=cancel_check,
                    )
                    return
                if temperature <= 0.0 and prompt_ids is None:
                    # Fast path: 1-launch GPU-argmax CUDA Graph (4-byte D2H)
                    self.lib.bz_stat(100 + max(1, min(max_tokens, self.ctx)))
                    t_prefill0 = time.monotonic()
                    n_prompt = int(self.lib.bz_begin(prompt, 1 if think else 0))
                    t_prefill = max(1e-6, time.monotonic() - t_prefill0)
                    if n_prompt < 0:
                        raise RuntimeError(f"bz_begin failed rc={n_prompt}")
                    n_gen = 0
                    t_dec0 = time.monotonic()
                    acc_text = ""
                    while n_gen < max_tokens:
                        if _is_cancelled():
                            break
                        n = int(self.lib.bz_next(buf, 256))
                        if n < 0:
                            break
                        if n > 0:
                            chunk = buf.raw[:n].decode("utf-8", errors="replace")
                            n_gen += 1
                            acc_text += chunk
                            hit_stop = False
                            for s in stop_seqs:
                                if s in acc_text:
                                    cut = acc_text.index(s) - (len(acc_text) - len(chunk))
                                    if cut > 0:
                                        yield chunk[:cut], n_prompt, n_gen, t_prefill, max(1e-6, time.monotonic() - t_dec0)
                                    hit_stop = True
                                    break
                            if hit_stop:
                                break
                            yield chunk, n_prompt, n_gen, t_prefill, max(1e-6, time.monotonic() - t_dec0)
                    self.lib.bz_end()
                    return

                # Direct native-token eval path (handles greedy & stochastic sampling with multi-turn templates)
                rng = random.Random(seed)
                t_prefill0 = time.monotonic()
                if prompt_ids is not None:
                    n_prompt = len(prompt_ids)
                    ids_buf = (ctypes.c_int32 * n_prompt)(*prompt_ids)
                else:
                    id_cap = self.ctx
                    ids_buf = (ctypes.c_int32 * id_cap)()
                    n_prompt = int(self.lib.bz_chat_ids(prompt, 1 if think else 0, ids_buf, id_cap))
                    if n_prompt <= 0:
                        raise RuntimeError(f"bz_chat_ids failed rc={n_prompt}")
                logits = None
                pos = 0
                while pos < n_prompt:
                    if _is_cancelled():
                        return
                    chunk_n = min(256, n_prompt - pos)
                    want = 1 if (pos + chunk_n == n_prompt) else 0
                    logits = self.lib.bz_eval(ctypes.cast(ctypes.byref(ids_buf, pos * 4), ctypes.POINTER(ctypes.c_int32)), chunk_n, pos, want)
                    if not logits:
                        raise RuntimeError(f"bz_eval failed during prefill at pos={pos}")
                    pos += chunk_n
                t_prefill = max(1e-6, time.monotonic() - t_prefill0)
                n_gen = 0
                t_dec0 = time.monotonic()
                acc_text = ""
                next_arr = (ctypes.c_int32 * 1)()
                utf8_dec = codecs.getincrementaldecoder("utf-8")("replace")
                has_bz_argmax = hasattr(self.lib, "bz_argmax")
                while n_gen < max_tokens and pos < self.ctx:
                    if _is_cancelled():
                        return
                    if temperature <= 0.0:
                        if has_bz_argmax:
                            tid = int(self.lib.bz_argmax(logits))
                        else:
                            arr_f = ctypes.cast(logits, ctypes.POINTER(ctypes.c_float))
                            best_tid = 0
                            best_val = arr_f[0]
                            for vi in range(1, self.vocab_size):
                                v = arr_f[vi]
                                if v > best_val:
                                    best_val = v
                                    best_tid = vi
                            tid = best_tid
                    else:
                        tid = _sample_top_p(logits, self.vocab_size, temperature, top_p, rng)
                    if tid < 0 or tid in self._eos_ids:
                        tail_ch = utf8_dec.decode(b"", final=True)
                        if tail_ch:
                            yield tail_ch, n_prompt, n_gen, t_prefill, max(1e-6, time.monotonic() - t_dec0)
                        break
                    raw_b = self._piece_bytes(tid, buf)
                    chunk = utf8_dec.decode(raw_b, final=False) if raw_b else ""
                    n_gen += 1
                    acc_text += chunk
                    hit_stop = False
                    for s in stop_seqs:
                        if s in acc_text:
                            cut = acc_text.index(s) - (len(acc_text) - len(chunk))
                            if cut > 0:
                                yield chunk[:cut], n_prompt, n_gen, t_prefill, max(1e-6, time.monotonic() - t_dec0)
                            hit_stop = True
                            break
                    if hit_stop:
                        break
                    if chunk:
                        yield chunk, n_prompt, n_gen, t_prefill, max(1e-6, time.monotonic() - t_dec0)
                    if n_gen >= max_tokens:
                        break
                    next_arr[0] = tid
                    logits = self.lib.bz_eval(next_arr, 1, pos, 1)
                    if not logits:
                        raise RuntimeError(f"bz_eval failed during decode at pos={pos}")
                    pos += 1
        finally:
            if pin_token is not None and hasattr(pin_token, "release"):
                try:
                    pin_token.release()
                except Exception:
                    pass


_A2A_RPC_ALLOWED_METHODS: tuple[str, ...] = (
    "agent/status",
    "agent/skills",
    "plane1/status",
    "plane1/guard",
    "plane1/rerank",
)
_A2A_RPC_MAX_BODY_BYTES = 262144
_A2A_RPC_MAX_TEXT_CHARS = 16384
_A2A_RPC_MAX_RERANK_DOCS = 64
_A2A_BASE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-store",
    "Vary": "Origin",
}
_A2A_AWSEAL_CACHE: dict[str, Any] = {"loaded": False, "priv": None, "pub_hex": None}

_SLOT_ID_RE = re.compile(r"^[0-9]{1,4}$")
_SLOT_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _is_loopback_host(host: str | None) -> bool:
    """Return True only if host resolves syntactically to a loopback address."""
    h = str(host or "").strip().lower().strip("[]")
    if not h:
        return False
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _ensure_private_dir_mode(target_dir: Path) -> None:
    """Tighten target_dir to 0700 on POSIX; fail closed if group/world-writable and non-sticky."""
    if os.name == "nt":
        return
    try:
        os.chmod(target_dir, 0o700)
    except OSError as exc:
        st_mode = os.stat(target_dir).st_mode
        if (st_mode & 0o022) != 0 and (st_mode & 0o1000) == 0:
            raise PermissionError(
                f"Refusing insecure directory permissions ({oct(st_mode & 0o777)}) "
                f"on {target_dir}: {exc}"
            ) from exc
        print(
            f"[awzeal-serve] WARN: could not chmod 0700 {target_dir}: {exc}",
            file=sys.stderr,
        )


def _default_state_dir() -> Path:
    """Return a user-private (0700) state directory for awzeal tokens, slots, and models."""
    explicit = os.environ.get("AWZEAL_STATE_DIR", "").strip()
    if explicit:
        base = Path(explicit).expanduser()
    elif os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")) / "awzeal"
    else:
        xdg = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
        base = Path(xdg) / "awzeal"
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    _ensure_private_dir_mode(base)
    return base


def _get_slot_dir() -> Path:
    """Return a 0700 directory for KV-cache slot snapshots (never world-writable /tmp)."""
    explicit = os.environ.get("AWZEAL_SLOTS_DIR", "").strip()
    slot_dir = Path(explicit).expanduser() if explicit else (_default_state_dir() / "slots")
    if slot_dir.is_symlink():
        raise PermissionError("Refusing symlinked slots directory")
    slot_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name != "nt":
        os.chmod(slot_dir, 0o700)
    return slot_dir.resolve()


def _resolve_api_token(
    bind_host: str = "127.0.0.1",
    explicit_token: str | None = None,
    token_file: str | Path | None = None,
) -> str | None:
    """Resolve the Bearer API token.

    - If explicit_token or AWZEAL_API_TOKEN is set, enforce it on all bindings.
    - If bound to loopback (127.0.0.1 / ::1 / localhost) and no token is set, return None.
    - If bound non-loopback (e.g. 0.0.0.0 or LAN/Tailnet IP) and no token is set,
      auto-generate (or load) a 0600 random token file in the user state directory.
    """
    tok = (explicit_token or "").strip() or os.environ.get("AWZEAL_API_TOKEN", "").strip()
    if tok:
        return tok
    if _is_loopback_host(bind_host):
        return None

    tpath_raw = token_file or os.environ.get("AWZEAL_API_TOKEN_FILE", "").strip()
    tpath = Path(tpath_raw).expanduser() if tpath_raw else (_default_state_dir() / "api.token")
    tpath.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    _ensure_private_dir_mode(tpath.parent)
    if os.path.lexists(tpath):
        if os.path.islink(tpath):
            raise RuntimeError(f"Refusing symlinked API token file: {tpath}")
        st = os.stat(tpath)
        if os.name != "nt" and (st.st_mode & 0o077) != 0:
            raise RuntimeError(f"Refusing API token file with insecure permissions: {tpath}")
        existing = tpath.read_text(encoding="utf-8").strip()
        if len(existing) >= 16:
            return existing
        raise RuntimeError(f"API token file is empty or too short: {tpath}")

    generated = secrets.token_urlsafe(32)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(tpath), flags, 0o600)
        try:
            os.write(fd, (generated + "\n").encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)
        if os.name != "nt":
            os.chmod(tpath, 0o600)
        return generated
    except FileExistsError:
        return _resolve_api_token(bind_host=bind_host, explicit_token=None, token_file=tpath)


def _resolve_confined_path(raw_path: str, allowed_root: Path) -> Path:
    """Resolve raw_path and verify it stays strictly within allowed_root via is_relative_to()."""
    s = str(raw_path or "")
    if not s or "\x00" in s:
        raise PermissionError("invalid path")
    root = allowed_root.resolve()
    p = Path(s)
    candidate = p.resolve() if p.is_absolute() else (root / p).resolve()
    if not candidate.is_relative_to(root):
        raise PermissionError(f"path escapes allowed root directory: {root}")
    return candidate


def _is_unsafe_lora_identifier(raw: str) -> bool:
    s = str(raw or "").strip()
    if not s or "\x00" in s or "\\" in s or s.startswith("/"):
        return True
    if ".." in s.split("/"):
        return True
    return False


_SAFE_TENANT_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _is_safe_tenant_path_segment(tenant_id: str) -> bool:
    s = str(tenant_id or "")
    if (
        not s
        or s != s.strip()
        or ".." in s
        or "/" in s
        or "\\" in s
        or "\x00" in s
        or any(ch.isspace() or ord(ch) < 32 for ch in s)
        or not _SAFE_TENANT_SLUG_RE.fullmatch(s)
    ):
        return False
    return True


@dataclass(frozen=True)
class TenantAuthContext:
    tenant_id: str
    allowed_loras: frozenset[str]
    is_admin: bool = False
    allow_base: bool = True
    auth_source: str = "static"

    def allows_lora(self, lora_id: str) -> bool:
        s = str(lora_id or "").strip()
        if _is_unsafe_lora_identifier(s):
            return False
        if self.is_admin:
            return True
        if "*" in self.allowed_loras or s in self.allowed_loras:
            return True
        for pat in self.allowed_loras:
            if pat.endswith("/*") and s.startswith(pat[:-1]):
                return True
        return False


class TenantAclRegistry:
    """Per-tenant authentication and LoRA ACL registry (Bearer token map, HMAC v1 tokens, trusted gateway header)."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        tenants: dict[str, dict[str, Any]] | None = None,
        static_tokens: list[tuple[str, TenantAuthContext]] | None = None,
        sha256_tokens: list[tuple[str, TenantAuthContext]] | None = None,
        admin_tokens: list[str] | None = None,
        admin_token_sha256: list[str] | None = None,
        hmac_secret: str | None = None,
        trust_tenant_header: bool = False,
        lora_dir: Path | None = None,
        adapters: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.tenants = dict(tenants or {})
        self.static_tokens = list(static_tokens or [])
        self.sha256_tokens = list(sha256_tokens or [])
        self.admin_tokens = list(admin_tokens or [])
        self.admin_token_sha256 = [s.lower() for s in (admin_token_sha256 or []) if s]
        self.hmac_secret = (hmac_secret or "").strip() or None
        self.trust_tenant_header = bool(trust_tenant_header)
        self.lora_dir = lora_dir
        self.adapters = dict(adapters or {})

    @staticmethod
    def build_hmac_token(secret: str, payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
        sig = hmac.new(secret.encode("utf-8"), f"v1.{b64}".encode("utf-8"), hashlib.sha256).hexdigest()
        return f"v1.{b64}.{sig}"

    @classmethod
    def from_config(
        cls,
        *,
        tenant_acl: TenantAclRegistry | dict[str, Any] | str | Path | None = None,
        acl_file: str | Path | None = None,
        hmac_secret: str | None = None,
        trust_tenant_header: bool = False,
        lora_dir: str | Path | None = None,
        lora_registry: str | Path | None = None,
    ) -> TenantAclRegistry:
        if isinstance(tenant_acl, cls):
            if lora_dir and tenant_acl.lora_dir is None:
                tenant_acl.lora_dir = Path(lora_dir).resolve()
            return tenant_acl

        cfg: dict[str, Any] | None = None
        if isinstance(tenant_acl, dict):
            cfg = dict(tenant_acl)
        elif isinstance(tenant_acl, (str, Path)) and str(tenant_acl).strip():
            s_val = str(tenant_acl).strip()
            cfg = json.loads(s_val) if s_val.startswith("{") else json.loads(Path(s_val).read_text(encoding="utf-8"))

        eff_acl_file = acl_file or os.environ.get("AWZEAL_TENANT_ACL_FILE", "").strip()
        if cfg is None and eff_acl_file:
            cfg = json.loads(Path(eff_acl_file).read_text(encoding="utf-8"))

        env_json = os.environ.get("AWZEAL_TENANT_ACLS_JSON", "").strip()
        if cfg is None and env_json:
            cfg = json.loads(env_json)

        eff_hmac = (hmac_secret or "").strip() or os.environ.get("AWZEAL_TENANT_HMAC_SECRET", "").strip()
        if not eff_hmac and isinstance(cfg, dict):
            eff_hmac = str(cfg.get("hmac_secret") or "").strip()

        eff_trust_hdr = bool(
            trust_tenant_header
            or os.environ.get("AWZEAL_TRUST_TENANT_HEADER", "").strip().lower() in ("1", "true", "yes", "on")
            or (isinstance(cfg, dict) and bool(cfg.get("trust_tenant_header", False)))
        )

        eff_lora_dir_raw = str(lora_dir or os.environ.get("AWZEAL_LORA_DIR", "")).strip()
        if not eff_lora_dir_raw and isinstance(cfg, dict):
            eff_lora_dir_raw = str(cfg.get("lora_dir") or "").strip()
        eff_lora_dir = Path(eff_lora_dir_raw).resolve() if eff_lora_dir_raw else None

        tenants_map: dict[str, dict[str, Any]] = {}
        static_tokens: list[tuple[str, TenantAuthContext]] = []
        sha256_tokens: list[tuple[str, TenantAuthContext]] = []
        admin_tokens: list[str] = []
        admin_token_sha256: list[str] = []
        adapters: dict[str, dict[str, Any]] = {}

        if isinstance(cfg, dict):
            for tok in cfg.get("admin_tokens") or ():
                if isinstance(tok, str) and tok.strip():
                    admin_tokens.append(tok.strip())
            for h in cfg.get("admin_token_sha256") or ():
                if isinstance(h, str) and h.strip():
                    admin_token_sha256.append(h.strip().lower())

            top_adapters = cfg.get("adapters")
            if isinstance(top_adapters, dict):
                for lid, val in top_adapters.items():
                    if isinstance(val, dict):
                        item = dict(val)
                        item.setdefault("lora_id", str(lid))
                        adapters[str(lid)] = item
                    elif isinstance(val, str):
                        adapters[str(lid)] = {"lora_id": str(lid), "path": val}

            raw_tenants = cfg.get("tenants")
            if not isinstance(raw_tenants, dict):
                # Also accept flat {tenant_id: {tokens, allowed_loras, ...}} maps
                reserved = {"admin_tokens", "admin_token_sha256", "lora_dir", "hmac_secret", "trust_tenant_header", "adapters"}
                raw_tenants = {
                    k: v
                    for k, v in cfg.items()
                    if k not in reserved and isinstance(v, dict)
                }

            for tid, tcfg in (raw_tenants or {}).items():
                if not isinstance(tcfg, dict):
                    continue
                tid_s = str(tid).strip()
                if not tid_s:
                    continue
                allowed = frozenset(str(x).strip() for x in (tcfg.get("allowed_loras") or ()) if str(x).strip())
                is_admin = bool(tcfg.get("is_admin", False))
                allow_base = bool(tcfg.get("allow_base", True))
                tenants_map[tid_s] = {
                    "tenant_id": tid_s,
                    "allowed_loras": allowed,
                    "is_admin": is_admin,
                    "allow_base": allow_base,
                }
                ctx = TenantAuthContext(
                    tenant_id=tid_s,
                    allowed_loras=allowed,
                    is_admin=is_admin,
                    allow_base=allow_base,
                    auth_source="static",
                )
                for tok in tcfg.get("tokens") or ():
                    if isinstance(tok, str) and tok.strip():
                        static_tokens.append((tok.strip(), ctx))
                if isinstance(tcfg.get("token"), str) and tcfg["token"].strip():
                    static_tokens.append((tcfg["token"].strip(), ctx))
                for th in tcfg.get("token_sha256") or ():
                    if isinstance(th, str) and th.strip():
                        sha256_tokens.append((th.strip().lower(), ctx))
                t_adapters = tcfg.get("adapters")
                if isinstance(t_adapters, dict):
                    for lid, val in t_adapters.items():
                        if isinstance(val, dict):
                            item = dict(val)
                            item.setdefault("lora_id", str(lid))
                            item.setdefault("tenant_id", tid_s)
                            adapters[str(lid)] = item
                        elif isinstance(val, str):
                            adapters[str(lid)] = {"lora_id": str(lid), "path": val, "tenant_id": tid_s}

        eff_reg_file = lora_registry or os.environ.get("AWZEAL_LORA_REGISTRY", "").strip()
        if eff_reg_file:
            reg_data = json.loads(Path(eff_reg_file).read_text(encoding="utf-8"))
            if isinstance(reg_data, dict):
                src_map = reg_data.get("adapters") if isinstance(reg_data.get("adapters"), dict) else reg_data
                for lid, val in src_map.items():
                    if isinstance(val, dict):
                        item = dict(val)
                        item.setdefault("lora_id", str(lid))
                        adapters[str(lid)] = item
                    elif isinstance(val, str):
                        adapters[str(lid)] = {"lora_id": str(lid), "path": val}
            elif isinstance(reg_data, list):
                for item in reg_data:
                    if isinstance(item, dict):
                        lid = str(item.get("lora_id") or item.get("alias") or "").strip()
                        if lid:
                            adapters[lid] = dict(item)

        enabled = bool(cfg is not None or eff_hmac or eff_trust_hdr)
        return cls(
            enabled=enabled,
            tenants=tenants_map,
            static_tokens=static_tokens,
            sha256_tokens=sha256_tokens,
            admin_tokens=admin_tokens,
            admin_token_sha256=admin_token_sha256,
            hmac_secret=eff_hmac or None,
            trust_tenant_header=eff_trust_hdr,
            lora_dir=eff_lora_dir,
            adapters=adapters,
        )

    def adapter_entries(self) -> dict[str, dict[str, Any]]:
        return dict(self.adapters)

    def verify_hmac_token(self, token: str) -> TenantAuthContext | None:
        if not self.hmac_secret or not token.startswith("v1."):
            return None
        parts = token.split(".")
        if len(parts) != 3 or parts[0] != "v1":
            return None
        _, b64_payload, sig_hex = parts
        if not b64_payload or not sig_hex:
            return None
        expected_hex = hmac.new(
            self.hmac_secret.encode("utf-8"),
            f"v1.{b64_payload}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(sig_hex.lower(), expected_hex.lower()):
            return None
        try:
            pad = "=" * ((4 - (len(b64_payload) % 4)) % 4)
            raw_json = base64.urlsafe_b64decode(b64_payload + pad)
            claims = json.loads(raw_json.decode("utf-8"))
        except Exception:
            return None
        if not isinstance(claims, dict):
            return None
        now = time.time()
        if claims.get("exp") is not None:
            raw_exp = claims["exp"]
            if isinstance(raw_exp, bool):
                return None
            try:
                exp_val = float(raw_exp)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(exp_val) or now > exp_val:
                return None
        if claims.get("nbf") is not None:
            raw_nbf = claims["nbf"]
            if isinstance(raw_nbf, bool):
                return None
            try:
                nbf_val = float(raw_nbf)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(nbf_val) or now < nbf_val:
                return None
        tid = str(claims.get("tenant_id") or claims.get("sub") or "").strip()
        if not tid:
            return None
        is_admin = bool(claims.get("admin") or claims.get("is_admin", False))
        allow_base = bool(claims.get("allow_base", True))
        raw_loras = claims["allowed_loras"] if "allowed_loras" in claims else claims.get("loras")
        if raw_loras is None and tid in self.tenants:
            allowed = frozenset(self.tenants[tid]["allowed_loras"])
        elif isinstance(raw_loras, (list, tuple, set)):
            allowed = frozenset(str(x).strip() for x in raw_loras if str(x).strip())
        elif isinstance(raw_loras, str) and raw_loras.strip():
            allowed = frozenset(x.strip() for x in raw_loras.split(",") if x.strip())
        else:
            allowed = frozenset()
        return TenantAuthContext(
            tenant_id=tid,
            allowed_loras=allowed,
            is_admin=is_admin,
            allow_base=allow_base,
            auth_source="hmac",
        )

    def authenticate(
        self, headers: Any, gateway_token: str | None
    ) -> tuple[bool, TenantAuthContext | None, str | None]:
        auth = headers.get("Authorization", "")
        if len(auth) < 8 or auth[:7].lower() != "bearer ":
            return False, None, "missing or malformed Authorization Bearer token"
        provided = auth[7:].strip()
        if not provided:
            return False, None, "missing or malformed Authorization Bearer token"

        # 1. Opt-in trusted gateway header mode (ONLY after validating gateway Bearer token)
        if self.trust_tenant_header and gateway_token and hmac.compare_digest(provided, gateway_token):
            raw_tid = headers.get("X-Tenant-Id")
            tid = str(raw_tid or "").strip()
            if not tid:
                return False, None, "missing X-Tenant-Id header for trusted gateway request"
            if not _is_safe_tenant_path_segment(tid):
                return False, None, f"invalid X-Tenant-Id header {tid!r}"
            tcfg = self.tenants.get(tid)
            hdr_loras_raw = str(headers.get("X-Allowed-Loras") or "").strip()
            hdr_loras: frozenset[str] | None = None
            if hdr_loras_raw:
                if hdr_loras_raw.startswith("["):
                    try:
                        parsed = json.loads(hdr_loras_raw)
                        if isinstance(parsed, list):
                            hdr_loras = frozenset(str(x).strip() for x in parsed if str(x).strip())
                    except Exception:
                        hdr_loras = frozenset()
                else:
                    hdr_loras = frozenset(x.strip() for x in hdr_loras_raw.split(",") if x.strip())
            if tcfg is not None:
                cfg_loras = frozenset(tcfg["allowed_loras"])
                if hdr_loras is not None and not tcfg.get("is_admin", False):
                    eff_loras = hdr_loras if "*" in cfg_loras else (cfg_loras & hdr_loras)
                else:
                    eff_loras = cfg_loras
                return True, TenantAuthContext(
                    tenant_id=tid,
                    allowed_loras=eff_loras,
                    is_admin=bool(tcfg.get("is_admin", False)),
                    allow_base=bool(tcfg.get("allow_base", True)),
                    auth_source="trusted_header",
                ), None
            return True, TenantAuthContext(
                tenant_id=tid,
                allowed_loras=hdr_loras if hdr_loras is not None else frozenset(),
                is_admin=False,
                allow_base=True,
                auth_source="trusted_header",
            ), None

        # 2. Static admin tokens (constant-time scan)
        matched_admin = False
        for adm_tok in self.admin_tokens:
            if hmac.compare_digest(provided, adm_tok):
                matched_admin = True
        prov_sha = hashlib.sha256(provided.encode("utf-8")).hexdigest().lower()
        for adm_sha in self.admin_token_sha256:
            if hmac.compare_digest(prov_sha, adm_sha):
                matched_admin = True
        if matched_admin:
            return True, TenantAuthContext(
                tenant_id="__admin__",
                allowed_loras=frozenset({"*"}),
                is_admin=True,
                allow_base=True,
                auth_source="admin",
            ), None

        # 3. Static per-tenant tokens (constant-time scan)
        matched_ctx: TenantAuthContext | None = None
        for tok, ctx in self.static_tokens:
            if hmac.compare_digest(provided, tok):
                matched_ctx = ctx
        for tok_sha, ctx in self.sha256_tokens:
            if hmac.compare_digest(prov_sha, tok_sha):
                matched_ctx = ctx
        if matched_ctx is not None:
            return True, matched_ctx, None

        # 4. HMAC-signed v1 tenant tokens
        hmac_ctx = self.verify_hmac_token(provided)
        if hmac_ctx is not None:
            return True, hmac_ctx, None

        return False, None, "invalid API bearer token"


def _a2a_cors_headers(origin: str | None, allowed_origins: set[str] | None = None) -> dict[str, str]:
    """Build CORS headers for A2A endpoints without ever emitting wildcard '*'."""
    headers = dict(_A2A_BASE_HEADERS)
    if allowed_origins is None:
        raw_env = os.environ.get("AWZEAL_A2A_ALLOWED_ORIGINS", "")
        allowed = {o.strip() for o in raw_env.split(",") if o.strip() and o.strip() != "*"}
    else:
        allowed = {o.strip() for o in allowed_origins if o.strip() and o.strip() != "*"}
    orig = (origin or "").strip()
    if orig and orig in allowed:
        headers["Access-Control-Allow-Origin"] = orig
        headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        headers["Access-Control-Allow-Headers"] = "Content-Type, Accept, Authorization"
    return headers


def _a2a_extract_cartridges(p1_status: dict[str, Any]) -> tuple[list[str], int, int]:
    """Extract Plane-1 cartridge names cleanly from p1_reg.status() (dict or list)."""
    raw = p1_status.get("cartridges")
    if raw is None:
        raw = p1_status.get("engines")
    cartridges: list[str] = []
    if isinstance(raw, dict):
        cartridges = [str(k) for k in raw.keys()]
    elif isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, dict):
                name = item.get("name") or item.get("id")
                if name:
                    cartridges.append(str(name))
            elif item:
                cartridges.append(str(item))
    total_count = int(p1_status.get("cartridge_count") or len(cartridges) or 20)
    so_present = int(
        p1_status["so_present_count"]
        if p1_status.get("so_present_count") is not None
        else len(cartridges)
    )
    return cartridges, total_count, so_present


def _a2a_canonical_bytes(payload: dict[str, Any]) -> bytes:
    """awseal-compatible canonical JSON serialization (excludes integrity/signature)."""
    clean = {k: v for k, v in payload.items() if k not in ("integrity", "signature")}
    return json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _a2a_discover_public_key_hex() -> str | None:
    """Discover the node's awseal Ed25519 public key hex (never touches private keys)."""
    env_pk = os.environ.get("AWZEAL_A2A_PUBKEY_HEX", "").strip().lower()
    if len(env_pk) == 64 and all(c in "0123456789abcdef" for c in env_pk):
        return env_pk
    for cand in (
        "/var/lib/awzeal/ontologies/awseal.json",
        "/opt/awzeal/awseal.json",
    ):
        try:
            if os.path.isfile(cand):
                data = json.loads(Path(cand).read_text(encoding="utf-8"))
                pk = str(data.get("public_key") or "").strip().lower()
                if len(pk) == 64 and all(c in "0123456789abcdef" for c in pk):
                    return pk
        except Exception:
            pass
    return None


def _a2a_load_awseal_signer() -> tuple[Any, str | None]:
    """Load optional awseal Ed25519 private key if explicitly installed & accessible."""
    if _A2A_AWSEAL_CACHE["loaded"]:
        return _A2A_AWSEAL_CACHE["priv"], _A2A_AWSEAL_CACHE["pub_hex"]
    _A2A_AWSEAL_CACHE["loaded"] = True
    key_env = os.environ.get("AWSEAL_KEY_PATH", "").strip()
    key_path = Path(key_env) if key_env else (Path.home() / ".aither" / "awseal" / "signing.key")
    if key_path.is_file():
        try:
            from cryptography.hazmat.primitives import serialization

            priv = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
            pub_hex = priv.public_key().public_bytes(
                encoding=serialization.Encoding.Raw,
                format=serialization.PublicFormat.Raw,
            ).hex()
            _A2A_AWSEAL_CACHE["priv"] = priv
            _A2A_AWSEAL_CACHE["pub_hex"] = pub_hex
            return priv, pub_hex
        except Exception:
            pass
    _A2A_AWSEAL_CACHE["pub_hex"] = _a2a_discover_public_key_hex()
    return None, _A2A_AWSEAL_CACHE["pub_hex"]


def _a2a_sign_card_payload(card_payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build deterministic SHA-256 integrity block + Ed25519 (when available) or canonical digest signature."""
    canonical = _a2a_canonical_bytes(card_payload)
    digest_hex = hashlib.sha256(canonical).hexdigest()
    signed_fields = sorted(k for k in card_payload.keys() if k not in ("integrity", "signature"))
    priv, pub_hex = _a2a_load_awseal_signer()
    key_id = f"awseal-ed25519:{pub_hex[:16]}" if pub_hex else "plane1-canonical-sha256"

    integrity: dict[str, Any] = {
        "algorithm": "sha256",
        "canonicalization": "awseal-json-v1",
        "digest": f"sha256:{digest_hex}",
        "sha256": digest_hex,
        "signed_fields": signed_fields,
        "key_id": key_id,
    }
    if pub_hex:
        integrity["public_key"] = pub_hex

    if priv is not None and pub_hex:
        sig_bytes = priv.sign(canonical)
        signature: dict[str, Any] = {
            "algorithm": "ed25519",
            "provider": "awseal",
            "canonicalization": "awseal-json-v1",
            "key_id": key_id,
            "public_key": pub_hex,
            "payload_sha256": digest_hex,
            "value": sig_bytes.hex(),
            "value_b64": base64.b64encode(sig_bytes).decode("ascii"),
        }
    else:
        signature = {
            "algorithm": "sha256-canonical-digest",
            "provider": "awzeal-plane1",
            "canonicalization": "awseal-json-v1",
            "key_id": key_id,
            "payload_sha256": digest_hex,
            "value": digest_hex,
        }
        if pub_hex:
            signature["public_key"] = pub_hex

    return integrity, signature


def _a2a_build_skills(engine: Any, cartridges: list[str], total_cartridges: int) -> list[dict[str, Any]]:
    return [
        {"id": "llm-chat", "name": engine.alias, "description": "Continuous-batch Bonsai 2.5 27B chat + vision (/v1/chat/completions)"},
        {"id": "plane1-sana", "name": "SANA-Sprint 1.6B + LoRA Refit", "description": "1024x1024 TRT image synthesis + IRefitter LoRA (/v1/images/generations)"},
        {"id": "plane1-acestep", "name": "ACE-Step 1.5 Music", "description": "48kHz stereo music & vocal synthesis (/v1/audio/music)"},
        {
            "id": "plane1-multimodal",
            "name": f"{len(cartridges)}/{total_cartridges} Plane-1 Cartridges",
            "description": "Kimodo-SOMA 51-bone, Depth-Anything-V2, DeBERTa Guard, MiniLM Rerank, MCTS, WorldModel, Physics (/v1/plane1/*)",
        },
        {
            "id": "plane1-guard",
            "name": "DeBERTa-v3 Inline Safety Guard",
            "description": "6-category prompt-injection, jailbreak, and content safety classification via JSON-RPC plane1/guard (/a2a/rpc)",
        },
        {
            "id": "plane1-rerank",
            "name": "MiniLM Guarded Cross-Encoder Rerank",
            "description": "DeBERTa-v3 Guard-gated cross-encoder document reranking via JSON-RPC plane1/rerank (/a2a/rpc)",
        },
    ]


def _a2a_build_agent_card(engine: Any) -> dict[str, Any]:
    p1_reg = getattr(engine, "_plane1_registry", None)
    p1_status = p1_reg.status() if (p1_reg is not None and hasattr(p1_reg, "status")) else {}
    cartridges, total_cartridges, so_present = _a2a_extract_cartridges(p1_status)
    public_url = os.environ.get("AWZEAL_PUBLIC_AGENT_URL", "http://127.0.0.1:8098").rstrip("/")
    card: dict[str, Any] = {
        "protocolVersion": "0.3.0",
        "name": "AitherZeal Plane-1",
        "description": (
            f"Single-process CUDA + TensorRT 10.13 inference & Plane-1 multimodal engine "
            f"({engine.alias}, {len(cartridges)}/{total_cartridges} cartridges)"
        ),
        "url": public_url,
        "a2a_rpc": "/a2a/rpc",
        "version": "1.0.0",
        "preferredTransport": "JSONRPC",
        "provider": {"organization": "Aitherium", "url": "https://aitherium.com"},
        "capabilities": {"streaming": True, "pushNotifications": False, "stateTransitionHistory": False},
        "defaultInputModes": ["text/plain", "application/json", "image/png", "audio/wav"],
        "defaultOutputModes": ["text/plain", "application/json", "image/png", "audio/wav"],
        "skills": _a2a_build_skills(engine, cartridges, total_cartridges),
        "aithernet": {
            "node": os.environ.get("AWZEAL_NODE_NAME", ""),
            "mesh_ip": os.environ.get("AWZEAL_MESH_IP", ""),
            "cartridges": cartridges,
            "cartridge_count": len(cartridges),
            "so_present_count": so_present,
            "a2a_rpc": "/a2a/rpc",
        },
    }
    integrity, signature = _a2a_sign_card_payload(card)
    card["integrity"] = integrity
    card["signature"] = signature
    return card


def _a2a_rpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    err: dict[str, Any] = {"code": int(code), "message": str(message)}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _a2a_handle_rpc(engine: Any, plane: Any, raw_bytes: bytes) -> dict[str, Any]:
    """Scoped, fail-closed JSON-RPC 2.0 dispatcher for public A2A /a2a/rpc."""
    if len(raw_bytes) > _A2A_RPC_MAX_BODY_BYTES:
        return _a2a_rpc_error(None, -32600, f"Invalid Request: body exceeds {_A2A_RPC_MAX_BODY_BYTES} bytes")
    try:
        req = json.loads(raw_bytes.decode("utf-8")) if raw_bytes else None
    except Exception:
        return _a2a_rpc_error(None, -32700, "Parse error")

    if not isinstance(req, dict):
        return _a2a_rpc_error(None, -32600, "Invalid Request: JSON-RPC body must be an object")

    req_id = req.get("id")
    if req.get("jsonrpc") != "2.0":
        return _a2a_rpc_error(req_id, -32600, "Invalid Request: 'jsonrpc' must be '2.0'")

    raw_method = req.get("method")
    if not isinstance(raw_method, str) or not raw_method.strip():
        return _a2a_rpc_error(req_id, -32600, "Invalid Request: non-empty string 'method' is required")
    method = raw_method.strip()

    params = req.get("params")
    if params is None:
        params = {}
    elif not isinstance(params, dict):
        return _a2a_rpc_error(req_id, -32602, "Invalid params: 'params' must be an object")

    p1_reg = getattr(engine, "_plane1_registry", None)

    try:
        if method == "agent/status":
            fault_streak, poisoned_reason = _cuda_health_state()
            p1_status = p1_reg.status() if (p1_reg is not None and hasattr(p1_reg, "status")) else {}
            cartridges, total_cartridges, so_present = _a2a_extract_cartridges(p1_status)
            compute_summary = plane.telemetry.health_summary() if hasattr(plane, "telemetry") else {}
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "ok": bool(fault_streak == 0 and poisoned_reason is None),
                    "status": "ok" if (fault_streak == 0 and poisoned_reason is None) else "unhealthy",
                    "protocolVersion": "0.3.0",
                    "name": "AitherZeal Plane-1",
                    "version": "1.0.0",
                    "engine": "awzeal-bonsai-c",
                    "model": engine.alias,
                    "n_ctx": engine.ctx,
                    "total_slots": engine.num_slots,
                    "vision": bool(engine.mmproj_ready),
                    "a2a_rpc": "/a2a/rpc",
                    "preferredTransport": "JSONRPC",
                    "allowed_methods": list(_A2A_RPC_ALLOWED_METHODS),
                    "plane1": {
                        "plane": p1_status.get("plane", "plane1-cuda-trt10.13"),
                        "cartridge_count": len(cartridges),
                        "total_cartridges": total_cartridges,
                        "so_present_count": so_present,
                        "plan_present_count": int(p1_status.get("plan_present_count") or 0),
                        "loaded_count": int(p1_status.get("loaded_count") or 0),
                        "total_vram_mib": float(p1_status.get("total_vram_mib") or 0.0),
                        "cartridges": cartridges,
                    },
                    "compute": compute_summary,
                },
            }

        if method == "agent/skills":
            p1_status = p1_reg.status() if (p1_reg is not None and hasattr(p1_reg, "status")) else {}
            cartridges, total_cartridges, so_present = _a2a_extract_cartridges(p1_status)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "name": "AitherZeal Plane-1",
                    "protocolVersion": "0.3.0",
                    "a2a_rpc": "/a2a/rpc",
                    "preferredTransport": "JSONRPC",
                    "skills": _a2a_build_skills(engine, cartridges, total_cartridges),
                    "rpc_methods": [
                        {"method": "agent/status", "access": "read-only", "description": "Live AitherZeal agent, GPU compute, and Plane-1 summary"},
                        {"method": "agent/skills", "access": "read-only", "description": "Advertised A2A skills, JSON-RPC methods, and Plane-1 cartridges"},
                        {"method": "plane1/status", "access": "read-only", "description": "Detailed status of all 20 Plane-1 CUDA/TRT cartridges"},
                        {"method": "plane1/guard", "access": "inference", "description": "DeBERTa-v3 6-category safety & prompt-injection check (params: {text})"},
                        {"method": "plane1/rerank", "access": "inference", "description": "DeBERTa-v3 Guard-gated MiniLM cross-encoder rerank (params: {query, documents, top_k?})"},
                    ],
                    "cartridges": cartridges,
                    "cartridge_count": len(cartridges),
                    "so_present_count": so_present,
                },
            }

        if method == "plane1/status":
            if p1_reg is None:
                return _a2a_rpc_error(req_id, -32003, "Plane-1 registry not initialized")
            return {"jsonrpc": "2.0", "id": req_id, "result": p1_reg.status()}

        if method == "plane1/guard":
            if p1_reg is None:
                return _a2a_rpc_error(req_id, -32003, "Plane-1 registry not initialized")
            raw_text = params.get("text") if params.get("text") is not None else params.get("prompt")
            if not isinstance(raw_text, str) or not raw_text.strip():
                return _a2a_rpc_error(req_id, -32602, "Invalid params: non-empty string 'text' (or 'prompt') is required")
            if len(raw_text) > _A2A_RPC_MAX_TEXT_CHARS:
                return _a2a_rpc_error(req_id, -32602, f"Invalid params: text exceeds max length ({_A2A_RPC_MAX_TEXT_CHARS})")
            guard_req: dict[str, Any] = {
                "text": raw_text.strip(),
                "surface": str(params.get("surface") or "a2a_rpc").strip()[:32] or "a2a_rpc",
            }
            if params.get("warn_thresholds") is not None:
                guard_req["warn_thresholds"] = params["warn_thresholds"]
            if params.get("block_thresholds") is not None:
                guard_req["block_thresholds"] = params["block_thresholds"]
            res = p1_reg.handle_guard_check(guard_req)
            return {"jsonrpc": "2.0", "id": req_id, "result": res}

        if method == "plane1/rerank":
            if p1_reg is None:
                return _a2a_rpc_error(req_id, -32003, "Plane-1 registry not initialized")
            query = params.get("query")
            if not isinstance(query, str) or not query.strip():
                return _a2a_rpc_error(req_id, -32602, "Invalid params: non-empty string 'query' is required")
            if len(query) > _A2A_RPC_MAX_TEXT_CHARS:
                return _a2a_rpc_error(req_id, -32602, f"Invalid params: query exceeds max length ({_A2A_RPC_MAX_TEXT_CHARS})")
            raw_docs = params.get("documents") if params.get("documents") is not None else params.get("docs")
            if not isinstance(raw_docs, list) or not raw_docs:
                return _a2a_rpc_error(req_id, -32602, "Invalid params: non-empty list 'documents' is required")
            if len(raw_docs) > _A2A_RPC_MAX_RERANK_DOCS:
                return _a2a_rpc_error(req_id, -32602, f"Invalid params: documents count exceeds max ({_A2A_RPC_MAX_RERANK_DOCS})")
            docs: list[str] = []
            for idx, doc_item in enumerate(raw_docs):
                if not isinstance(doc_item, str) or not doc_item.strip():
                    return _a2a_rpc_error(req_id, -32602, f"Invalid params: documents[{idx}] must be a non-empty string")
                if len(doc_item) > _A2A_RPC_MAX_TEXT_CHARS:
                    return _a2a_rpc_error(req_id, -32602, f"Invalid params: documents[{idx}] exceeds max length ({_A2A_RPC_MAX_TEXT_CHARS})")
                docs.append(doc_item.strip())

            top_k = params.get("top_k")
            if top_k is not None:
                if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
                    return _a2a_rpc_error(req_id, -32602, "Invalid params: 'top_k' must be a positive integer")
            temperature = params.get("temperature")
            if temperature is not None:
                if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or float(temperature) < 0.0:
                    return _a2a_rpc_error(req_id, -32602, "Invalid params: 'temperature' must be a non-negative number")

            # Mandatory DeBERTa-v3 Guard gate on query + every document BEFORE MiniLM Rerank.
            t_g0 = time.perf_counter()
            q_guard = p1_reg.handle_guard_check({"text": query.strip(), "surface": "a2a_rpc"})
            if q_guard.get("blocked") or q_guard.get("verdict") == "block":
                return _a2a_rpc_error(
                    req_id,
                    -32001,
                    "Blocked by Plane-1 Guard (query)",
                    data={"blocked_on": "query", "guard": q_guard},
                )
            doc_guards: list[dict[str, Any]] = []
            for idx, doc_txt in enumerate(docs):
                dg = p1_reg.handle_guard_check({"text": doc_txt, "surface": "a2a_rpc"})
                doc_guards.append(dg)
                if dg.get("blocked") or dg.get("verdict") == "block":
                    return _a2a_rpc_error(
                        req_id,
                        -32001,
                        f"Blocked by Plane-1 Guard (document index {idx})",
                        data={"blocked_on": "document", "document_index": idx, "guard": dg},
                    )
            guard_ms = round((time.perf_counter() - t_g0) * 1000.0, 2)

            rerank_req: dict[str, Any] = {"query": query.strip(), "documents": docs}
            if top_k is not None:
                rerank_req["top_k"] = top_k
            if temperature is not None:
                rerank_req["temperature"] = float(temperature)
            res = p1_reg.handle_rerank(rerank_req)
            if isinstance(res, dict):
                res["guard"] = {
                    "checked": 1 + len(docs),
                    "query_verdict": q_guard.get("verdict"),
                    "documents_verdicts": [dg.get("verdict") for dg in doc_guards],
                    "blocked": False,
                    "guard_latency_ms": guard_ms,
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": res}

        return _a2a_rpc_error(
            req_id,
            -32601,
            "Method not found",
            data={"method": method, "allowed_methods": list(_A2A_RPC_ALLOWED_METHODS)},
        )
    except ValueError as exc:
        return _a2a_rpc_error(req_id, -32602, f"Invalid params: {exc}")
    except Exception as exc:
        if type(exc).__name__ in ("Plane1UnavailableError", "GuardPreemptedError", "RerankPreemptedError"):
            return _a2a_rpc_error(req_id, -32003, f"Service unavailable: {exc}")
        return _a2a_rpc_error(req_id, -32603, f"Internal error: {exc}")


def make_handler(
    engine: AwzealBonsaiEngine,
    control_plane: AwzealControlPlane | None = None,
    *,
    api_token: str | None = None,
    bind_host: str = "127.0.0.1",
    allowed_origins: set[str] | None = None,
    no_auth: bool = False,
    tenant_acl: TenantAclRegistry | dict[str, Any] | str | Path | None = None,
    tenant_acl_file: str | Path | None = None,
    tenant_hmac_secret: str | None = None,
    trust_tenant_header: bool = False,
    lora_dir: str | Path | None = None,
    lora_registry: str | Path | None = None,
):
    plane = control_plane if control_plane is not None else AwzealControlPlane(engine)
    explicit_tok = (api_token or "").strip() or os.environ.get("AWZEAL_API_TOKEN", "").strip()
    if no_auth and not explicit_tok:
        resolved_token = None
    else:
        resolved_token = _resolve_api_token(bind_host=bind_host, explicit_token=api_token)
    acl_reg = TenantAclRegistry.from_config(
        tenant_acl=tenant_acl,
        acl_file=tenant_acl_file,
        hmac_secret=tenant_hmac_secret,
        trust_tenant_header=trust_tenant_header,
        lora_dir=lora_dir,
        lora_registry=lora_registry,
    )
    if acl_reg.lora_dir is not None and hasattr(engine, "configure_lora_cache"):
        engine.configure_lora_cache(lora_dir=acl_reg.lora_dir)
    if acl_reg.adapter_entries() and hasattr(engine, "register_lora_entries"):
        engine.register_lora_entries(acl_reg.adapter_entries())

    class Handler(BaseHTTPRequestHandler):
        timeout = 30.0
        _required_api_token = resolved_token
        _tenant_acl_registry = acl_reg

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _active_api_token(self) -> str | None:
            if self._required_api_token:
                return self._required_api_token
            env_tok = os.environ.get("AWZEAL_API_TOKEN", "").strip()
            return env_tok or None

        def _authenticate_request(self, path_only: str) -> tuple[bool, TenantAuthContext | None]:
            self._auth_ctx: TenantAuthContext | None = None
            if path_only == "/health":
                return True, None
            if self._tenant_acl_registry.enabled:
                ok, ctx, err_msg = self._tenant_acl_registry.authenticate(self.headers, self._active_api_token())
                if not ok:
                    if err_msg and err_msg.startswith("invalid X-Tenant-Id"):
                        self._send_json(
                            400,
                            {"error": {"message": err_msg, "type": "invalid_request_error"}},
                        )
                        return False, None
                    self._send_json(
                        401,
                        {"error": {"message": err_msg or "unauthorized", "type": "authentication_error"}},
                        extra_headers={"WWW-Authenticate": "Bearer"},
                    )
                    return False, None
                self._auth_ctx = ctx
                return True, ctx
            expected = self._active_api_token()
            if not expected:
                return True, None
            auth = self.headers.get("Authorization", "")
            if len(auth) < 8 or auth[:7].lower() != "bearer ":
                self._send_json(
                    401,
                    {"error": {"message": "missing or malformed Authorization Bearer token", "type": "authentication_error"}},
                    extra_headers={"WWW-Authenticate": "Bearer"},
                )
                return False, None
            provided = auth[7:].strip()
            if not provided or not hmac.compare_digest(provided, expected):
                self._send_json(
                    401,
                    {"error": {"message": "invalid API bearer token", "type": "authentication_error"}},
                    extra_headers={"WWW-Authenticate": "Bearer"},
                )
                return False, None
            return True, None

        @staticmethod
        def _is_loopback_origin(origin: str) -> bool:
            try:
                parsed = urllib.parse.urlparse(origin)
                host = (parsed.hostname or "").strip().lower()
                return host in ("127.0.0.1", "localhost", "::1")
            except Exception:
                return False

        def _check_browser_csrf(self, path_only: str, *, is_mutation: bool) -> bool:
            """Reject cross-origin and simple-request browser CSRF even when --api-key is unset."""
            if path_only in ("/health", "/healthz", "/.well-known/agent.json", "/.well-known/agent-card.json"):
                return True
            origin = str(self.headers.get("Origin") or "").strip()
            if origin:
                if path_only == "/a2a/rpc":
                    cors = self._cors_headers()
                    if "Access-Control-Allow-Origin" not in cors:
                        self._send_json(
                            403,
                            {"error": {"code": "forbidden_origin", "type": "permission_error", "message": f"Cross-origin request from {origin!r} rejected."}},
                        )
                        return False
                elif not self._is_loopback_origin(origin):
                    self._send_json(
                        403,
                        {"error": {"code": "forbidden_origin", "type": "permission_error", "message": f"Cross-origin request from {origin!r} rejected."}},
                    )
                    return False
            sec_fetch = str(self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_fetch == "cross-site":
                self._send_json(
                    403,
                    {"error": {"code": "forbidden_cross_site", "type": "permission_error", "message": "Cross-site browser request rejected."}},
                )
                return False
            if is_mutation and path_only != "/v1/audio/transcriptions":
                ctype = str(self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if ctype in ("text/plain", "application/x-www-form-urlencoded", "multipart/form-data"):
                    self._send_json(
                        415,
                        {"error": {"code": "unsupported_media_type", "type": "invalid_request_error", "message": "Content-Type: application/json required."}},
                    )
                    return False
            return True

        def _require_auth(self, path_only: str, *, is_mutation: bool = False) -> bool:
            ok, ctx = self._authenticate_request(path_only)
            if not ok:
                return False
            has_key_auth = (ctx is not None) or bool(self._active_api_token())
            if not has_key_auth:
                if not self._check_browser_csrf(path_only, is_mutation=is_mutation):
                    return False
            return True

        def _send_forbidden(self, msg: str) -> bool:
            self._send_json(403, {"error": {"message": msg, "type": "forbidden"}})
            return False

        def _require_admin_in_multitenant(self, action: str) -> bool:
            ctx = getattr(self, "_auth_ctx", None)
            if ctx is not None and not ctx.is_admin:
                return self._send_forbidden(
                    f"forbidden: tenant {ctx.tenant_id!r} requires admin role for {action}"
                )
            return True

        def _authorize_lora_request(self, req: dict[str, Any]) -> bool:
            ctx = getattr(self, "_auth_ctx", None)
            if ctx is None:
                return True

            req_lora_id = req.get("lora_id")
            req_lora = req.get("lora")
            req_model = str(req.get("model") or engine.alias).strip()

            if req_lora_id is not None:
                if isinstance(req_lora_id, bool):
                    return self._send_forbidden(f"forbidden: tenant {ctx.tenant_id!r} supplied invalid lora_id")
                if isinstance(req_lora_id, int) or (isinstance(req_lora_id, str) and req_lora_id.strip().isdigit()):
                    if not ctx.is_admin:
                        return self._send_forbidden(
                            f"forbidden: tenant {ctx.tenant_id!r} cannot address raw LoRA slot index {req_lora_id!r}"
                        )
                lid_s = str(req_lora_id).strip()
                if not lid_s or not ctx.allows_lora(lid_s):
                    return self._send_forbidden(
                        f"forbidden: tenant {ctx.tenant_id!r} is not authorized for lora {lid_s!r}"
                    )

            if req_lora is not None:
                if req_lora == []:
                    if not ctx.allow_base and not ctx.is_admin:
                        return self._send_forbidden(
                            f"forbidden: tenant {ctx.tenant_id!r} is not authorized for base model"
                        )
                elif (
                    isinstance(req_lora, str) and req_lora.strip().lower() in ("auto", "molora")
                ) or (
                    isinstance(req_lora, dict)
                    and str(req_lora.get("mode") or "").strip().lower() in ("auto", "molora")
                ):
                    if not ctx.is_admin and not ctx.allows_lora("auto") and not ctx.allows_lora("molora"):
                        return self._send_forbidden(
                            f"forbidden: tenant {ctx.tenant_id!r} is not authorized for MoLoRA auto routing"
                        )
                else:
                    items = req_lora if isinstance(req_lora, list) else [req_lora]
                    effective_scales: dict[str, float] = {}
                    for item in items:
                        if isinstance(item, dict):
                            if item.get("path") is not None and not ctx.is_admin:
                                return self._send_forbidden(
                                    f"forbidden: tenant {ctx.tenant_id!r} cannot specify raw filesystem path"
                                )
                            target = item.get("lora_id")
                            if target is None:
                                target = item.get("id")
                            if target is None:
                                target = item.get("name") or item.get("alias") or item.get("path")
                        else:
                            target = item
                        if isinstance(target, bool) or target is None:
                            return self._send_forbidden(
                                f"forbidden: tenant {ctx.tenant_id!r} supplied invalid lora target"
                            )
                        if isinstance(target, int) or (isinstance(target, str) and target.strip().isdigit()):
                            if not ctx.is_admin:
                                return self._send_forbidden(
                                    f"forbidden: tenant {ctx.tenant_id!r} cannot address raw LoRA slot index {target!r}"
                                )
                            t_key = f"__slot__:{int(target)}"
                        else:
                            t_str = str(target).strip()
                            if not t_str or not ctx.allows_lora(t_str):
                                return self._send_forbidden(
                                    f"forbidden: tenant {ctx.tenant_id!r} is not authorized for lora {t_str!r}"
                                )
                            t_key = t_str
                        if isinstance(item, dict):
                            raw_sc = item.get("scale", 1.0)
                            if isinstance(raw_sc, bool):
                                return self._send_forbidden(
                                    f"forbidden: tenant {ctx.tenant_id!r} supplied invalid lora scale"
                                )
                            try:
                                sc_val = float(raw_sc)
                            except (TypeError, ValueError):
                                sc_val = None
                            if sc_val is not None and math.isfinite(sc_val):
                                sc_r = round(sc_val, 6)
                                effective_scales[t_key] = 0.0 if sc_r == 0.0 else sc_r
                            else:
                                effective_scales[t_key] = 0.0
                        else:
                            effective_scales[t_key] = 1.0
                    has_nonzero_scale = any(v != 0.0 for v in effective_scales.values())
                    if not ctx.allow_base and not ctx.is_admin and not has_nonzero_scale:
                        return self._send_forbidden(
                            f"forbidden: tenant {ctx.tenant_id!r} is not authorized for base model"
                        )

            base_aliases = {
                str(getattr(engine, "alias", "") or "").strip().lower(),
                *(str(a).strip().lower() for a in (getattr(engine, "extra_aliases", None) or ())),
                *(str(a).strip().lower() for a in (getattr(engine, "compat_aliases", None) or ())),
            }
            rm_low = req_model.lower()
            if rm_low in base_aliases:
                if req_lora_id is None and req_lora is None and not ctx.allow_base and not ctx.is_admin:
                    return self._send_forbidden(
                        f"forbidden: tenant {ctx.tenant_id!r} is not authorized for base model"
                    )
            else:
                molora = getattr(engine, "_molora_router", None)
                is_molora_alias = (
                    molora is not None and rm_low == str(molora.get("alias") or "").strip().lower()
                ) or rm_low == "molora"
                if is_molora_alias:
                    if not ctx.is_admin and not ctx.allows_lora(req_model):
                        return self._send_forbidden(
                            f"forbidden: tenant {ctx.tenant_id!r} is not authorized for model {req_model!r}"
                        )
                elif not ctx.allows_lora(req_model):
                    return self._send_forbidden(
                        f"forbidden: tenant {ctx.tenant_id!r} is not authorized for lora {req_model!r}"
                    )
            return True

        def _cors_headers(self) -> dict[str, str]:
            return _a2a_cors_headers(self.headers.get("Origin"), allowed_origins=allowed_origins)

        def _send_bytes(
            self,
            code: int,
            content_type: str,
            body: bytes,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Awzeal-Engine", "bonsai-c")
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout, OSError):
                pass

        def _send_json(self, code: int, payload: dict[str, Any], extra_headers: dict[str, str] | None = None) -> None:
            body = json.dumps(payload).encode("utf-8")
            self._send_bytes(code, "application/json", body, extra_headers=extra_headers)

        def do_OPTIONS(self) -> None:
            path_only = self.path.split("?", 1)[0]
            if path_only in ("/a2a/rpc", "/.well-known/agent.json", "/.well-known/agent-card.json"):
                cors = self._cors_headers()
                if self.headers.get("Origin") and "Access-Control-Allow-Origin" not in cors:
                    self._send_json(403, {"error": "origin not allowed"}, extra_headers=cors)
                    return
                self._send_bytes(204, "text/plain; charset=utf-8", b"", extra_headers=cors)
                return
            self._send_json(405, {"error": "method not allowed"})

        def do_GET(self) -> None:
            path_only, _, query_str = self.path.partition("?")
            if not self._require_auth(path_only):
                return
            if path_only == "/health":
                compute_summary = plane.telemetry.health_summary()
                kv_meta = _engine_kv_metadata(engine)
                fault_streak, poisoned_reason = _cuda_health_state()
                if fault_streak > 0 or poisoned_reason is not None:
                    self._send_json(503, {
                        "status": "unhealthy",
                        "ok": False,
                        "reason": poisoned_reason or f"cuda_fault_streak={fault_streak}",
                        "cuda_fault_streak": fault_streak,
                        "engine": "awzeal-bonsai-c",
                        "model": engine.alias,
                        "gguf": Path(engine.model_path).name,
                        "mmproj": Path(engine.mmproj_path).name if engine.mmproj_path else None,
                        "vision": engine.mmproj_ready,
                        "n_ctx": engine.ctx,
                        "max_ctx": engine.ctx,
                        "max_model_len": engine.ctx,
                        "context_length": engine.ctx,
                        "n_ctx_train": kv_meta["n_ctx_train"],
                        "kv_quant": kv_meta["kv_quant"],
                        "kv_bytes_per_token": kv_meta["kv_bytes_per_token"],
                        "kv_pool_gib": kv_meta["kv_pool_gib"],
                        "aitherkvcache": kv_meta["aitherkvcache"],
                        "threads": engine.threads,
                        "arena_used_mb": engine.arena_used_mb,
                        "load_ms": engine.load_ms,
                        "compute": compute_summary,
                    })
                    return
                self._send_json(200, {
                    "status": "ok",
                    "ok": True,
                    "engine": "awzeal-bonsai-c",
                    "model": engine.alias,
                    "gguf": Path(engine.model_path).name,
                    "mmproj": Path(engine.mmproj_path).name if engine.mmproj_path else None,
                    "vision": engine.mmproj_ready,
                    "n_ctx": engine.ctx,
                    "max_ctx": engine.ctx,
                    "max_model_len": engine.ctx,
                    "context_length": engine.ctx,
                    "n_ctx_train": kv_meta["n_ctx_train"],
                    "kv_quant": kv_meta["kv_quant"],
                    "kv_bytes_per_token": kv_meta["kv_bytes_per_token"],
                    "kv_pool_gib": kv_meta["kv_pool_gib"],
                    "aitherkvcache": kv_meta["aitherkvcache"],
                    "threads": engine.threads,
                    "arena_used_mb": engine.arena_used_mb,
                    "load_ms": engine.load_ms,
                    "compute": compute_summary,
                })
            elif path_only == "/v1/scheduler/status":
                self._send_json(200, plane.scheduler_status())
            elif path_only == "/llm/queue/detail":
                self._send_json(200, plane.queue_detail())
            elif path_only == "/llm/backend-health":
                self._send_json(200, plane.backend_health())
            elif path_only == "/v1/compute/status":
                self._send_json(200, plane.telemetry.status())
            elif path_only == "/v1/audio/status":
                st = plane.audio_status()
                if isinstance(st, dict):
                    st.setdefault("omni_duplex_ready", bool(st.get("duplex_ready", True)))
                    st.setdefault("mmproj_resident", bool(getattr(engine, "mmproj_ready", False)))
                self._send_json(200, st)
            elif path_only in ("/v1/omni/status", "/v1/nitrous/status"):
                from awzeal_duplex import _GLOBAL_BACKCHANNEL_BANK, OMNI_CHAN_AUDIO, OMNI_CHAN_SCREEN, OMNI_CHAN_WEBCAM
                from awzeal_nitrous import nitrous_global_status
                st = plane.audio_status()
                n_st = nitrous_global_status()
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "engine": "awzeal-nitrous" if path_only == "/v1/nitrous/status" else "awzeal-core",
                        "omni_duplex_ready": True,
                        "nitrous_ready": True,
                        "ws_endpoints": ["/v1/nitrous/duplex", "/v1/omni/duplex", "/v1/audio/duplex"],
                        "channels": {
                            "audio": OMNI_CHAN_AUDIO,
                            "screen": OMNI_CHAN_SCREEN,
                            "webcam": OMNI_CHAN_WEBCAM,
                        },
                        "mmproj_resident": bool(getattr(engine, "mmproj_ready", False)),
                        "backchannels": _GLOBAL_BACKCHANNEL_BANK.status(),
                        "nitrous": n_st,
                        "audio": st,
                    },
                )
            elif path_only in ("/v1/audio/duplex", "/v1/omni/duplex", "/v1/nitrous/duplex"):
                auth_ctx = getattr(self, "_auth_ctx", None)
                if auth_ctx is not None and not auth_ctx.is_admin and not auth_ctx.allow_base:
                    self._send_forbidden(
                        f"forbidden: tenant {auth_ctx.tenant_id!r} is not authorized for base model"
                    )
                    return
                from awzeal_duplex import DuplexSession, WebSocketHandshakeError, ws_handshake

                is_nitrous_route = (path_only == "/v1/nitrous/duplex")
                is_omni_route = (path_only in ("/v1/omni/duplex", "/v1/nitrous/duplex"))

                try:
                    ws_conn = ws_handshake(self)
                except WebSocketHandshakeError as exc:
                    extra = {"Upgrade": "websocket", "Connection": "Upgrade"} if exc.status_code == 426 else None
                    self._send_json(
                        exc.status_code,
                        {"error": {"message": exc.message, "type": "invalid_request_error"}},
                        extra_headers=extra,
                    )
                    return

                w_eng = getattr(engine, "_whisper_engine", None)
                active_whisper = w_eng if _whisper_engine_available(w_eng) else None
                p_eng = getattr(engine, "_phoneme_engine", None)
                active_phoneme = p_eng if _phoneme_engine_available(p_eng) else None

                def _duplex_llm_fn(
                    messages: list[dict[str, Any]],
                    *,
                    cancel_event: threading.Event | None = None,
                    cancel_check: Any = None,
                    max_tokens: int = 256,
                ):
                    def _is_cancelled() -> bool:
                        if cancel_event is not None and cancel_event.is_set():
                            return True
                        if callable(cancel_check) and cancel_check():
                            return True
                        if ws_conn.closed:
                            return True
                        return False

                    if _is_cancelled():
                        return

                    pretok_ids: list[int] | None = None
                    _eng_lib = getattr(engine, "lib", None)
                    _has_vision = _messages_have_images(messages)
                    if (
                        not _has_vision
                        and hasattr(engine, "_build_chat_token_ids_ex")
                        and (_eng_lib is None or hasattr(_eng_lib, "bz_tokenize"))
                    ):
                        try:
                            pretok_ids, _ = engine._build_chat_token_ids_ex(messages, think=False)
                        except Exception:
                            pretok_ids = None

                    req_id = f"duplex-{uuid.uuid4().hex[:10]}"
                    prio = PrioritySpec(label="interactive", rank=1, is_interactive=True, source="duplex")
                    lease = plane.scheduler.acquire(
                        req_id=req_id,
                        priority=prio,
                        model=getattr(engine, "alias", "awzeal"),
                        timeout_s=plane.scheduler.queue_timeout_s,
                        prompt_ids=pretok_ids,
                        cancel_check=_is_cancelled,
                    )
                    if lease is None:
                        return

                    lease_released = False

                    def _release_lease_once() -> None:
                        nonlocal lease_released
                        if lease_released:
                            return
                        lease_released = True
                        if hasattr(engine, "slot_cached_tokens"):
                            try:
                                plane.scheduler.update_slot_tokens(
                                    lease.slot_id,
                                    engine.slot_cached_tokens(lease.slot_id),
                                )
                            except Exception:
                                pass
                        plane.scheduler.release(lease)

                    gen = None
                    try:
                        gen_fn = engine.generate_stream
                        try:
                            sig = inspect.signature(gen_fn)
                            params = sig.parameters
                            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                        except (TypeError, ValueError):
                            params = {}
                            has_var_kw = True
                        cand_kw = {
                            "max_tokens": max_tokens,
                            "think": False,
                            "slot_id": lease.slot_id,
                            "prompt_ids_override": pretok_ids,
                            "is_interactive": True,
                            "cancel_check": _is_cancelled,
                            "max_slot_age_s": plane.scheduler.max_slot_age_s,
                        }
                        use_kw = {k: v for k, v in cand_kw.items() if has_var_kw or k in params}
                        gen = gen_fn(messages, **use_kw)
                        for item in gen:
                            if _is_cancelled():
                                break
                            chunk = item[0] if isinstance(item, tuple) else str(item)
                            if chunk:
                                yield chunk
                    finally:
                        if gen is not None and hasattr(gen, "close"):
                            try:
                                gen.close()
                            except Exception:
                                pass
                        _release_lease_once()

                def _duplex_tts_dispatch(
                    text_in: str,
                    *,
                    voice: str = "kokoro:af_heart",
                    ear_qa: str = "gate_reroll",
                    max_rerolls: int = 2,
                    return_phonemes: bool = True,
                    phoneme_engine: Any = None,
                    speed: float = 1.0,
                ) -> dict[str, Any]:
                    t_tts = time.monotonic()
                    k_eng = getattr(engine, "_kokoro_engine", None)
                    c_eng = getattr(engine, "_chatterbox_engine", None)
                    route_backend, voice_id = _resolve_tts_route("", voice, k_eng, c_eng)
                    if route_backend == "kokoro":
                        tts_eng = k_eng
                        if not _kokoro_engine_available(tts_eng):
                            return {"ok": False, "error": "Kokoro TTS not configured"}
                    else:
                        tts_eng = c_eng
                        if not _chatterbox_engine_available(tts_eng):
                            return {"ok": False, "error": "Chatterbox TTS not configured"}

                    pe = phoneme_engine if phoneme_engine is not None else active_phoneme
                    ok, _wait_ms = plane.audio_scheduler.acquire(EMBED_LANE_P0)
                    if not ok:
                        return {"ok": False, "error": "audio microscheduler queue timeout"}
                    try:
                        out = _call_tts_synthesize(
                            tts_eng,
                            text_in,
                            voice=voice_id,
                            speed=speed,
                            phoneme_engine=pe,
                            ear_qa=ear_qa,
                            max_rerolls=max_rerolls,
                            return_phonemes=return_phonemes,
                        )
                    except Exception as exc:
                        _maybe_note_audio_cuda_fault("/v1/audio/duplex", exc)
                        return {"ok": False, "error": str(exc)}
                    finally:
                        plane.audio_scheduler.release()

                    lat_ms = round((time.monotonic() - t_tts) * 1000.0, 2)
                    plane.record_audio_latency(route_backend, lat_ms)
                    plane.record_audio_latency("speech", lat_ms)
                    if isinstance(out, dict):
                        out.setdefault("latency_ms", lat_ms)
                        out.setdefault("voice", voice_id)
                        out.setdefault(
                            "backend",
                            "awzeal_kokoro_trt" if route_backend == "kokoro" else "awzeal_chatterbox_cuda",
                        )
                    return out

                def _duplex_kv_warm_fn(messages: list[dict[str, Any]]) -> int:
                    """Pre-warm Bonsai KV+DeltaNet slot prefix mid-rant (max_tokens=1, returns reused tokens)."""
                    if ws_conn.closed or _messages_have_images(messages):
                        return 0
                    _eng_lib = getattr(engine, "lib", None)
                    if not (hasattr(engine, "_build_chat_token_ids_ex") and (_eng_lib is None or hasattr(_eng_lib, "bz_tokenize"))):
                        return 0
                    try:
                        pretok_ids, _ = engine._build_chat_token_ids_ex(messages, think=False)
                    except Exception:
                        return 0
                    if not pretok_ids:
                        return 0
                    prio = PrioritySpec(label="interactive", rank=1, is_interactive=True, source="nitrous_kv_warm")
                    lease = plane.scheduler.acquire(
                        req_id=f"nwarm-{uuid.uuid4().hex[:8]}",
                        priority=prio,
                        model=getattr(engine, "alias", "awzeal"),
                        timeout_s=1.5,
                        prompt_ids=pretok_ids,
                        cancel_check=lambda: ws_conn.closed,
                    )
                    if lease is None:
                        return 0
                    reused = 0
                    try:
                        gen = engine.generate_stream(
                            messages,
                            max_tokens=1,
                            think=False,
                            slot_id=lease.slot_id,
                            prompt_ids_override=pretok_ids,
                            is_interactive=True,
                            cancel_check=lambda: ws_conn.closed,
                            max_slot_age_s=plane.scheduler.max_slot_age_s,
                        )
                        for _ in gen:
                            break
                        if hasattr(gen, "close"):
                            gen.close()
                        if hasattr(engine, "slot_last_reused_tokens"):
                            reused = int(engine.slot_last_reused_tokens(lease.slot_id) or 0)
                        if hasattr(engine, "slot_cached_tokens"):
                            plane.scheduler.update_slot_tokens(
                                lease.slot_id,
                                engine.slot_cached_tokens(lease.slot_id),
                            )
                    except Exception:
                        pass
                    finally:
                        plane.scheduler.release(lease)
                    return reused

                try:
                    session = DuplexSession(
                        ws_conn,
                        whisper_engine=active_whisper,
                        llm_fn=_duplex_llm_fn,
                        tts_dispatch_fn=_duplex_tts_dispatch,
                        phoneme_engine=active_phoneme,
                        plane=plane,
                        omni_mode=is_omni_route,
                        nitrous_mode=is_nitrous_route or is_omni_route,
                        kv_warm_fn=_duplex_kv_warm_fn,
                    )
                    session.run()
                finally:
                    ws_conn.close()
                return
            elif path_only == "/v1/audio/voices":
                k_eng = getattr(engine, "_kokoro_engine", None)
                c_eng = getattr(engine, "_chatterbox_engine", None)
                k_ready = _kokoro_engine_available(k_eng)
                c_ready = _chatterbox_engine_available(c_eng)
                k_voices = _list_tts_voices(k_eng) if k_ready else []
                c_voices = _list_tts_voices(c_eng) if c_ready else []
                voices_all = (
                    [{"id": f"kokoro:{v}", "name": v, "backend": "kokoro"} for v in k_voices]
                    + [{"id": f"chatterbox:{v}", "name": v, "backend": "chatterbox"} for v in c_voices]
                )
                self._send_json(200, {
                    "ok": True,
                    "kokoro_ready": k_ready,
                    "chatterbox_ready": c_ready,
                    "kokoro": k_voices,
                    "chatterbox": c_voices,
                    "voices": voices_all,
                })
            elif path_only == "/v1/flux/events":
                plane.serve_flux_sse(
                    self,
                    query_string=query_str,
                    last_event_id_hdr=self.headers.get("Last-Event-ID", ""),
                )
            elif path_only == "/props":
                kv_meta = _engine_kv_metadata(engine)
                feats = [
                    "aither-kv-mux",
                    "zeal-batch-continuous",
                    "cuda-graph-gpu-argmax",
                    "turboquant-1.58b-kv" if kv_meta["kv_quant"] == "tq2" else "fp16-kv",
                    "openai-tools",
                    "temperature-top-p",
                    "aither-kv-slots",
                    "training-free-edit-layer",
                    "native-cuda-world-model",
                    "native-priority-scheduler",
                    "native-compute-telemetry",
                    "native-flux-sse",
                ]
                if engine.mmproj_ready:
                    feats.append("native-mmproj-vision")
                _emb = getattr(engine, "_embed_engine", None)
                if _emb is not None and _emb.ready:
                    feats.extend(["co-resident-omni-embed", "gpu-surgical-kv-score", "ed25519-ontology-slab"])
                _aud = plane.audio_status()
                if _aud["whisper_ready"]:
                    feats.append("native-whisper-stt")
                if _aud["phoneme_ready"]:
                    feats.append("native-phoneme-ear")
                if _aud.get("kokoro_ready"):
                    feats.append("native-kokoro-tts")
                if _aud.get("chatterbox_ready"):
                    feats.append("native-chatterbox-tts")
                if _aud.get("duplex_ready"):
                    feats.append("native-vad-duplex")
                self._send_json(200, {
                    "model_alias": engine.alias,
                    "default_generation_settings": {"n_ctx": engine.ctx},
                    "n_ctx_train": kv_meta["n_ctx_train"],
                    "kv_quant": kv_meta["kv_quant"],
                    "aitherkvcache": kv_meta["aitherkvcache"],
                    "engine": "awzeal-bonsai-c",
                    "total_slots": engine.num_slots,
                    "interactive_slots": plane.scheduler.interactive_slots,
                    "edits_count": engine._edit_bank.count(),
                    "world_model": engine._world_model.status(),
                    "embed": _emb.status() if _emb is not None else {"ready": False},
                    "audio": _aud,
                    "modalities": {"vision": engine.mmproj_ready, "audio": bool(_aud["ready"])},
                    "features": feats,
                })
            elif path_only == "/v1/edits":
                if not self._require_admin_in_multitenant("/v1/edits"):
                    return
                recs = engine._edit_bank.list_public()
                self._send_json(200, {"object": "list", "total_edits": len(recs), "data": recs})
            elif path_only == "/v1/world/status":
                if not self._require_admin_in_multitenant("/v1/world/status"):
                    return
                self._send_json(200, engine._world_model.status())
            elif path_only == "/slots":
                if not self._require_admin_in_multitenant("/slots"):
                    return
                kv_meta = _engine_kv_metadata(engine)
                st_sz = 0
                if engine._cuda_lib and hasattr(engine._cuda_lib, "awzeal_cuda_state_size"):
                    engine._cuda_lib.awzeal_cuda_state_size.restype = ctypes.c_size_t
                    st_sz = int(engine._cuda_lib.awzeal_cuda_state_size())
                elif kv_meta["kv_bytes_per_token"] > 0:
                    st_sz = int(engine.ctx) * int(kv_meta["kv_bytes_per_token"])
                self._send_json(200, {
                    "slots": [
                        {
                            "id": i,
                            "n_ctx": engine.ctx,
                            "kv_quant": kv_meta["kv_quant"],
                            "kv_format": kv_meta["kv_format"],
                            "state_bytes": st_sz,
                            "state_mb": round(st_sz / (1024 * 1024), 2),
                            "state": engine._slot_meta[i]["state"],
                            "filename": engine._slot_meta[i]["filename"],
                        }
                        for i in range(engine.num_slots)
                    ]
                })
            elif path_only in ("/.well-known/agent.json", "/.well-known/agent-card.json"):
                self._send_json(200, _a2a_build_agent_card(engine), extra_headers=self._cors_headers())
            elif path_only == "/v1/models":
                _aud = plane.audio_status()
                _audio_ready = bool(_aud["ready"])
                kv_meta = _engine_kv_metadata(engine)
                auth_ctx = getattr(self, "_auth_ctx", None)
                if auth_ctx is not None and not auth_ctx.is_admin and not auth_ctx.allow_base:
                    all_ids: list[str] = []
                else:
                    all_ids = [engine.alias] + [a for a in engine.extra_aliases if a and a != engine.alias]
                model_rows = [
                    {
                        "id": mid,
                        "object": "model",
                        "owned_by": "aitherium-awzeal",
                        "max_model_len": engine.ctx,
                        "context_length": engine.ctx,
                        "input_modalities": ["text", "image"] if engine.mmproj_ready else ["text"],
                        "capabilities": {
                            "vision": bool(engine.mmproj_ready),
                            "audio": _audio_ready,
                            "aitherkvcache": bool(kv_meta["aitherkvcache"]["enabled"]),
                        },
                        "meta": {
                            "n_ctx": engine.ctx,
                            "max_ctx": engine.ctx,
                            "context_length": engine.ctx,
                            "n_ctx_train": kv_meta["n_ctx_train"],
                            "kv_quant": kv_meta["kv_quant"],
                            "kv_bytes_per_token": kv_meta["kv_bytes_per_token"],
                            "rope_scaling": kv_meta["rope_scaling"],
                            "aitherkvcache": kv_meta["aitherkvcache"],
                            "vocab_size": engine.vocab_size,
                            "gguf": Path(engine.model_path).name,
                            "mmproj": Path(engine.mmproj_path).name if engine.mmproj_path else None,
                            "modalities": {"vision": engine.mmproj_ready, "audio": _audio_ready},
                        },
                    }
                    for mid in all_ids
                ]
                if hasattr(engine, "list_lora_adapters"):
                    try:
                        _lad_params = inspect.signature(engine.list_lora_adapters).parameters
                    except (TypeError, ValueError):
                        _lad_params = {}
                    if "auth_ctx" in _lad_params:
                        lads = engine.list_lora_adapters(
                            auth_ctx=auth_ctx,
                            include_unloaded=(auth_ctx is not None),
                        )
                    else:
                        lads = engine.list_lora_adapters()
                    for lad in lads:
                        lalias = str(lad.get("alias") or lad.get("lora_id") or "").strip()
                        if auth_ctx is not None and not auth_ctx.is_admin and not auth_ctx.allows_lora(lalias):
                            continue
                        if lalias and lalias not in {r["id"] for r in model_rows}:
                            lad_meta: dict[str, Any] = {
                                "base_model": engine.alias,
                                "n_ctx": engine.ctx,
                                "n_ctx_train": kv_meta["n_ctx_train"],
                                "kv_quant": kv_meta["kv_quant"],
                                "aitherkvcache": kv_meta["aitherkvcache"],
                                "lora_adapter_id": lad.get("id"),
                                "lora_rank": lad.get("rank", 0),
                                "lora_alpha": lad.get("alpha", 0.0),
                                "lora_vram_bytes": lad.get("vram_bytes", 0),
                                "loaded": bool(lad.get("loaded", True)),
                                "gguf": Path(engine.model_path).name,
                            }
                            if "path" in lad and (auth_ctx is None or auth_ctx.is_admin):
                                lad_meta["lora_gguf"] = Path(str(lad["path"])).name
                            model_rows.append({
                                "id": lalias,
                                "object": "model",
                                "owned_by": "aitherium-awzeal",
                                "max_model_len": engine.ctx,
                                "context_length": engine.ctx,
                                "input_modalities": ["text", "image"] if engine.mmproj_ready else ["text"],
                                "capabilities": {
                                    "vision": bool(engine.mmproj_ready),
                                    "audio": _audio_ready,
                                    "lora": True,
                                    "aitherkvcache": bool(kv_meta["aitherkvcache"]["enabled"]),
                                },
                                "meta": lad_meta,
                            })
                _molora = getattr(engine, "_molora_router", None)
                if _molora is not None:
                    malias = str(_molora.get("alias") or "").strip()
                    if (
                        malias
                        and malias not in {r["id"] for r in model_rows}
                        and (auth_ctx is None or auth_ctx.is_admin or auth_ctx.allows_lora(malias))
                    ):
                        model_rows.append({
                            "id": malias,
                            "object": "model",
                            "owned_by": "aitherium-awzeal",
                            "max_model_len": engine.ctx,
                            "context_length": engine.ctx,
                            "input_modalities": ["text", "image"] if engine.mmproj_ready else ["text"],
                            "capabilities": {
                                "vision": bool(engine.mmproj_ready),
                                "audio": _audio_ready,
                                "lora": True,
                                "molora": True,
                                "aitherkvcache": bool(kv_meta["aitherkvcache"]["enabled"]),
                            },
                            "meta": {
                                "base_model": engine.alias,
                                "n_ctx": engine.ctx,
                                "n_ctx_train": kv_meta["n_ctx_train"],
                                "kv_quant": kv_meta["kv_quant"],
                                "aitherkvcache": kv_meta["aitherkvcache"],
                                "n_experts": _molora["n_experts"],
                                "has_base_slot": _molora["has_base_slot"],
                                "top_k": _molora["top_k"],
                                "expert_aliases": _molora["expert_aliases"],
                                "router_vram_bytes": _molora.get("vram_bytes", 0),
                                "router_gguf": Path(str(_molora["path"])).name,
                                "gguf": Path(engine.model_path).name,
                            },
                        })
                _emb = getattr(engine, "_embed_engine", None)
                if _emb is not None and _emb.ready:
                    est = _emb.status()
                    for eid in EMBED_COMPAT_ALIASES:
                        model_rows.append({
                            "id": eid,
                            "object": "model",
                            "owned_by": "aitherium-awzeal",
                            "capabilities": {"embeddings": True, "mrl64": True},
                            "meta": {
                                "primary_id": EMBED_PRIMARY_MODEL,
                                "full_dim": est["full_dim"],
                                "mrl_dim": est["mrl_dim"],
                                "gguf": est["gguf"],
                            },
                        })
                if _aud["whisper_ready"]:
                    wst = _aud["whisper"]
                    for wid in WHISPER_COMPAT_ALIASES:
                        model_rows.append({
                            "id": wid,
                            "object": "model",
                            "owned_by": "aitherium-awzeal",
                            "capabilities": {"audio_transcription": True},
                            "meta": {
                                "primary_id": WHISPER_PRIMARY_MODEL,
                                "weights": wst.get("weights"),
                                "ready": bool(wst.get("ready")),
                                "configured": bool(wst.get("configured")),
                            },
                        })
                if _aud["phoneme_ready"]:
                    pst = _aud["phoneme"]
                    model_rows.append({
                        "id": PHONEME_PRIMARY_MODEL,
                        "object": "model",
                        "owned_by": "aitherium-awzeal",
                        "capabilities": {"phoneme_timeline": True, "phoneme_verify": True},
                        "meta": {
                            "primary_id": PHONEME_PRIMARY_MODEL,
                            "loaded": bool(pst.get("loaded")),
                            "ready": bool(pst.get("ready")),
                        },
                    })
                if _aud.get("kokoro_ready"):
                    kst = _aud.get("kokoro") or {}
                    for kid in ("kokoro", KOKORO_PRIMARY_MODEL):
                        model_rows.append({
                            "id": kid,
                            "object": "model",
                            "owned_by": "aitherium-awzeal",
                            "capabilities": {
                                "audio_speech": True,
                                "zero_copy_ear_qa": bool(_aud["phoneme_ready"]),
                            },
                            "meta": {
                                "primary_id": KOKORO_PRIMARY_MODEL,
                                "loaded": bool(kst.get("loaded")),
                                "ready": bool(kst.get("ready")),
                                "vram_mb": kst.get("vram_mb"),
                            },
                        })
                if _aud.get("chatterbox_ready"):
                    cst = _aud.get("chatterbox") or {}
                    for cid in (CHATTERBOX_PRIMARY_MODEL, "chatterbox"):
                        model_rows.append({
                            "id": cid,
                            "object": "model",
                            "owned_by": "aitherium-awzeal",
                            "capabilities": {
                                "audio_speech": True,
                                "zero_copy_ear_qa": bool(_aud["phoneme_ready"]),
                            },
                            "meta": {
                                "primary_id": CHATTERBOX_PRIMARY_MODEL,
                                "loaded": bool(cst.get("loaded")),
                                "ready": bool(cst.get("ready")),
                                "vram_mb": cst.get("vram_mb"),
                            },
                        })
                _sana_eng = getattr(engine, "_sana_engine", None)
                if _sana_eng is not None:
                    sst = _sana_eng.status() if hasattr(_sana_eng, "status") else {}
                    model_rows.append({
                        "id": SANA_PRIMARY_MODEL,
                        "object": "model",
                        "owned_by": "aitherium-awzeal",
                        "capabilities": {
                            "image_generation": True,
                            "lora_refit": True,
                            "lane": "IMAGE_LANE_P2",
                        },
                        "meta": {
                            "primary_id": SANA_PRIMARY_MODEL,
                            "loaded": bool(sst.get("loaded")),
                            "ready": bool(sst.get("ready")),
                            "refittable": bool(sst.get("refittable")),
                            "active_lora": sst.get("active_lora"),
                            "on_demand": bool(sst.get("on_demand")),
                            "vram_mb": sst.get("vram_mb"),
                        },
                    })
                _acestep_eng = getattr(engine, "_acestep_engine", None)
                if _acestep_eng is not None:
                    ast = _acestep_eng.status() if hasattr(_acestep_eng, "status") else {}
                    model_rows.append({
                        "id": ACESTEP_PRIMARY_MODEL,
                        "object": "model",
                        "owned_by": "aitherium-awzeal",
                        "capabilities": {
                            "music_generation": True,
                            "lora_refit": True,
                            "lane": "MUSIC_LANE_P2",
                        },
                        "meta": {
                            "primary_id": ACESTEP_PRIMARY_MODEL,
                            "loaded": bool(ast.get("loaded")),
                            "refittable": bool(ast.get("refittable")),
                            "active_lora": ast.get("active_lora"),
                            "on_demand": bool(ast.get("on_demand")),
                            "vram_mb": ast.get("vram_mb"),
                            "sample_rate": ast.get("sample_rate", 48000),
                            "audio_channels": ast.get("audio_channels", 2),
                        },
                    })
                self._send_json(200, {"object": "list", "data": model_rows})
            elif path_only == "/lora-adapters":
                auth_ctx = getattr(self, "_auth_ctx", None)
                if hasattr(engine, "list_lora_adapters"):
                    try:
                        _lad_params = inspect.signature(engine.list_lora_adapters).parameters
                    except (TypeError, ValueError):
                        _lad_params = {}
                    if "auth_ctx" in _lad_params:
                        adapters = engine.list_lora_adapters(
                            auth_ctx=auth_ctx,
                            include_unloaded=(auth_ctx is not None),
                        )
                    else:
                        adapters = engine.list_lora_adapters()
                        if auth_ctx is not None and not auth_ctx.is_admin:
                            adapters = [
                                {k: v for k, v in dict(a).items() if k != "path"}
                                for a in adapters
                                if auth_ctx.allows_lora(str(a.get("lora_id") or a.get("alias") or a.get("name") or ""))
                            ]
                else:
                    adapters = []
                self._send_json(200, adapters)
            elif path_only in ("/v1/lora/stats", "/v1/lora/cache"):
                auth_ctx = getattr(self, "_auth_ctx", None)
                if hasattr(engine, "lora_cache_stats"):
                    self._send_json(200, engine.lora_cache_stats(auth_ctx=auth_ctx))
                else:
                    self._send_json(501, {"error": {"message": "LoRA cache stats unsupported by stub engine", "type": "not_implemented"}})
            elif path_only == "/molora-router":
                qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                reset_flag = str((qs.get("reset") or ["0"])[0]).strip().lower() in ("1", "true", "yes")
                if reset_flag and not self._require_admin_in_multitenant("/molora-router?reset=1"):
                    return
                st = engine.molora_router_status(reset_stats=reset_flag) if hasattr(engine, "molora_router_status") else {"loaded": False}
                self._send_json(200, st)
            elif self.path.split("?", 1)[0] == "/v1/audio/music/loras":
                if not self._require_admin_in_multitenant("/v1/audio/music/loras"):
                    return
                acestep_eng = getattr(engine, "_acestep_engine", None)
                if acestep_eng is None:
                    self._send_json(503, {"error": {"message": "ACE-Step music engine not configured (start awzeal with --acestep-plan)", "type": "service_unavailable"}})
                    return
                ast = acestep_eng.status() if hasattr(acestep_eng, "status") else {}
                loras = acestep_eng.list_loras() if hasattr(acestep_eng, "list_loras") else []
                self._send_json(200, {
                    "object": "list",
                    "model": ACESTEP_PRIMARY_MODEL,
                    "refittable": bool(ast.get("refittable")),
                    "loaded": bool(ast.get("loaded")),
                    "active_lora": ast.get("active_lora"),
                    "lora_scale": ast.get("active_lora_scale", 0.0),
                    "data": loras,
                })
            elif self.path.split("?", 1)[0] == "/v1/images/loras":
                if not self._require_admin_in_multitenant("/v1/images/loras"):
                    return
                sana_eng = getattr(engine, "_sana_engine", None)
                if sana_eng is None:
                    self._send_json(503, {"error": {"message": "SANA image engine not configured (start awzeal with --sana-plan)", "type": "service_unavailable"}})
                    return
                sst = sana_eng.status() if hasattr(sana_eng, "status") else {}
                loras = sana_eng.list_loras() if hasattr(sana_eng, "list_loras") else []
                self._send_json(200, {
                    "object": "list",
                    "model": SANA_PRIMARY_MODEL,
                    "refittable": bool(sst.get("refittable")),
                    "loaded": bool(sst.get("loaded")),
                    "active_lora": sst.get("active_lora"),
                    "lora_scale": sst.get("lora_scale", 0.0),
                    "lora_dir": sst.get("lora_dir"),
                    "data": loras,
                })
            elif self.path.split("?", 1)[0] == "/v1/plane1/status":
                p1_reg = getattr(engine, "_plane1_registry", None)
                if p1_reg is None:
                    self._send_json(503, {"error": {"message": "Plane-1 registry not initialized", "type": "service_unavailable"}})
                    return
                self._send_json(200, p1_reg.status())
            elif self.path.split("?", 1)[0] in ("/plane1", "/plane1/"):
                studio_path = "/opt/awzeal/plane1_studio.html"
                if not os.path.isfile(studio_path):
                    self._send_json(404, {"error": "plane1_studio.html not found"})
                    return
                try:
                    html_bytes = open(studio_path, "rb").read()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html_bytes)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(html_bytes)
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
            else:
                self._send_json(404, {"error": "not found"})

        def do_DELETE(self) -> None:
            path_only = self.path.split("?", 1)[0]
            if not self._require_auth(path_only, is_mutation=True):
                return
            if path_only in ("/v1/edits", "/v1/edits/"):
                if not self._require_admin_in_multitenant("/v1/edits"):
                    return
                n = engine._edit_bank.delete(None)
                self._send_json(200, {"deleted": n, "total_edits": engine._edit_bank.count()})
                return
            if path_only.startswith("/v1/edits/"):
                if not self._require_admin_in_multitenant("/v1/edits"):
                    return
                eid = path_only.split("/v1/edits/", 1)[1].strip()
                n = engine._edit_bank.delete(eid)
                if n == 0:
                    self._send_json(404, {"error": f"edit {eid!r} not found"})
                    return
                self._send_json(200, {"deleted": n, "id": eid, "total_edits": engine._edit_bank.count()})
                return
            if path_only.startswith("/lora-adapters/"):
                raw_lid = urllib.parse.unquote(path_only.split("/lora-adapters/", 1)[1]).strip()
                if not raw_lid:
                    self._send_json(400, {"error": {"message": "lora_id is required", "type": "invalid_request_error"}})
                    return
                auth_ctx = getattr(self, "_auth_ctx", None)
                if auth_ctx is not None:
                    if _is_unsafe_lora_identifier(raw_lid):
                        self._send_forbidden(f"forbidden: invalid lora_id {raw_lid!r}")
                        return
                    if not auth_ctx.is_admin:
                        if raw_lid.isdigit() or not auth_ctx.allows_lora(raw_lid):
                            self._send_forbidden(
                                f"forbidden: tenant {auth_ctx.tenant_id!r} is not authorized to delete lora {raw_lid!r}"
                            )
                            return
                if not hasattr(engine, "unload_lora"):
                    self._send_json(501, {"error": {"message": "LoRA unload unsupported by engine", "type": "not_implemented"}})
                    return
                caller_tenant = (
                    auth_ctx.tenant_id if (auth_ctx is not None and not auth_ctx.is_admin) else None
                )
                try:
                    try:
                        _ul_params = inspect.signature(engine.unload_lora).parameters
                    except (TypeError, ValueError):
                        _ul_params = {}
                    if "tenant_id" in _ul_params:
                        res = engine.unload_lora(raw_lid, tenant_id=caller_tenant)
                    else:
                        res = engine.unload_lora(raw_lid)
                    self._send_json(200, res)
                except PermissionError as exc:
                    self._send_forbidden(f"forbidden: {exc}")
                except LoraAdapterNotFoundError as exc:
                    self._send_json(404, {"error": {"message": str(exc), "type": "not_found"}})
                except LoraInUseError as exc:
                    self._send_json(409, {"error": {"message": str(exc), "type": "conflict"}})
                except ValueError as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception as exc:
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            path_only = self.path.split("?", 1)[0]
            if not self._require_auth(path_only, is_mutation=True):
                return
            if path_only == "/a2a/rpc":
                cors = self._cors_headers()
                try:
                    length = int(self.headers.get("Content-Length", "0") or "0")
                except ValueError:
                    self._send_json(
                        200,
                        _a2a_rpc_error(None, -32600, "Invalid Request: malformed Content-Length"),
                        extra_headers=cors,
                    )
                    return
                if length < 0 or length > _A2A_RPC_MAX_BODY_BYTES:
                    self._send_json(
                        200,
                        _a2a_rpc_error(None, -32600, f"Invalid Request: body exceeds {_A2A_RPC_MAX_BODY_BYTES} bytes"),
                        extra_headers=cors,
                    )
                    return
                raw = self.rfile.read(length) if length > 0 else b""
                rpc_resp = _a2a_handle_rpc(engine, plane, raw)
                self._send_json(200, rpc_resp, extra_headers=cors)
                return

            if path_only == "/v1/audio/transcriptions":
                length = int(self.headers.get("Content-Length", "0"))
                if length > (_MAX_AUDIO_BYTES * 2):
                    self._send_json(413, {"error": {"message": "audio request body too large", "type": "invalid_request_error"}})
                    return
                raw = self.rfile.read(length) if length > 0 else b""
                w_eng = getattr(engine, "_whisper_engine", None)
                if not _whisper_engine_available(w_eng):
                    self._send_json(503, {"error": {"message": "whisper STT not configured (start awzeal with --whisper-model)", "type": "service_unavailable"}})
                    return
                try:
                    t0 = time.monotonic()
                    ctype = self.headers.get("Content-Type", "")
                    ctype_low = ctype.lower()
                    if "multipart/form-data" in ctype_low:
                        fields, files = _parse_multipart_form_data(ctype, raw)
                        audio_bytes = files.get("file") or next(iter(files.values()), b"")
                    elif "application/json" in ctype_low or raw.lstrip().startswith(b"{"):
                        req = json.loads(raw.decode("utf-8")) if raw else {}
                        if not isinstance(req, dict):
                            raise ValueError("JSON body must be an object")
                        audio_bytes = _decode_audio_base64(req.get("audio_base64"))
                        fields = req
                    else:
                        fields = {}
                        audio_bytes = raw

                    if not audio_bytes:
                        self._send_json(400, {"error": {"message": "Missing audio file payload", "type": "invalid_request_error"}})
                        return
                    if len(audio_bytes) > _MAX_AUDIO_BYTES:
                        self._send_json(400, {"error": {"message": f"audio payload exceeds {_MAX_AUDIO_BYTES // (1024 * 1024)} MiB limit", "type": "invalid_request_error"}})
                        return

                    req_model = str(fields.get("model") or WHISPER_PRIMARY_MODEL).strip()
                    if req_model not in WHISPER_COMPAT_ALIASES:
                        self._send_json(
                            400,
                            {
                                "error": {
                                    "message": f"Unsupported audio model {req_model!r}; expected {list(WHISPER_COMPAT_ALIASES)}",
                                    "type": "invalid_request_error",
                                }
                            },
                        )
                        return

                    language = str(fields.get("language") or "en").strip() or "en"
                    resp_fmt = str(fields.get("response_format") or "json").strip().lower()
                    max_tokens = int(fields.get("max_tokens") or 224)
                    prompt_val = fields.get("prompt")
                    prompt_str = str(prompt_val) if prompt_val is not None else None
                    lane = resolve_audio_lane(headers=self.headers, body=fields if isinstance(fields, dict) else None)

                    out = _call_whisper_transcribe(
                        w_eng,
                        audio_bytes,
                        language=language,
                        max_tokens=max_tokens,
                        model=req_model,
                        prompt=prompt_str,
                        scheduler=plane.audio_scheduler,
                        lane=lane,
                    )
                    latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
                    plane.record_audio_latency("whisper", latency_ms)
                    plane.flux.emit(
                        "audio.transcribe",
                        model=req_model,
                        lane=AUDIO_LANE_NAMES[lane],
                        language=language,
                        audio_bytes=len(audio_bytes),
                        duration_s=out.get("duration") if isinstance(out, dict) else None,
                        latency_ms=latency_ms,
                        backend="awzeal_cuda",
                    )
                    extra_hdrs = {"X-Awzeal-Lane": AUDIO_LANE_NAMES[lane]}
                    text_out = str(out.get("text", "")) if isinstance(out, dict) else str(out)
                    if resp_fmt == "text":
                        self._send_bytes(200, "text/plain; charset=utf-8", (text_out + "\n").encode("utf-8"), extra_headers=extra_hdrs)
                    elif resp_fmt == "verbose_json":
                        payload = {
                            "task": "transcribe",
                            "language": out.get("language", language) if isinstance(out, dict) else language,
                            "duration": out.get("duration") if isinstance(out, dict) else None,
                            "text": text_out,
                            "model": out.get("model", req_model) if isinstance(out, dict) else req_model,
                            "timings": out.get("timings") if isinstance(out, dict) else {"total_ms": latency_ms},
                        }
                        self._send_json(200, payload, extra_headers=extra_hdrs)
                    else:
                        self._send_json(200, {"text": text_out}, extra_headers=extra_hdrs)
                except TimeoutError as exc:
                    self._send_json(503, {"error": {"message": str(exc), "type": "server_overloaded"}})
                except (ValueError, KeyError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception as exc:
                    _maybe_note_audio_cuda_fault("/v1/audio/transcriptions", exc)
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                return

            if path_only == "/v1/audio/phonemes/timeline":
                length = int(self.headers.get("Content-Length", "0"))
                if length > (_MAX_AUDIO_BYTES * 2):
                    self._send_json(413, {"error": {"message": "audio request body too large", "type": "invalid_request_error"}})
                    return
                raw = self.rfile.read(length) if length > 0 else b"{}"
                p_eng = getattr(engine, "_phoneme_engine", None)
                if not _phoneme_engine_available(p_eng):
                    self._send_json(503, {"error": {"message": "phoneme ear not configured (start awzeal with --phoneme-model)", "type": "service_unavailable"}})
                    return
                try:
                    t0 = time.monotonic()
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    if not isinstance(req, dict):
                        raise ValueError("JSON body must be an object")
                    audio_bytes = _decode_audio_base64(req.get("audio_base64"))
                    filename = str(req.get("filename") or "audio.wav").strip() or "audio.wav"
                    lane = resolve_audio_lane(headers=self.headers, body=req)
                    ok, wait_ms = plane.audio_scheduler.acquire(lane)
                    if not ok:
                        self._send_json(503, {"error": {"message": "audio microscheduler queue timeout", "type": "server_overloaded"}})
                        return
                    try:
                        out = p_eng.timeline(audio_bytes, filename=filename)
                    finally:
                        plane.audio_scheduler.release()
                    res = dict(out) if isinstance(out, dict) else {"success": True, "phones": list(out or [])}
                    res.setdefault("backend", "awzeal_cuda")
                    latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
                    res.setdefault("latency_ms", latency_ms)
                    plane.record_audio_latency("phoneme_timeline", latency_ms)
                    plane.flux.emit(
                        "audio.phoneme_timeline",
                        model=str(res.get("model") or PHONEME_PRIMARY_MODEL),
                        lane=AUDIO_LANE_NAMES[lane],
                        audio_bytes=len(audio_bytes),
                        duration_s=res.get("duration_seconds"),
                        n_phones=len(res.get("phones") or []),
                        latency_ms=latency_ms,
                        wait_ms=round(wait_ms, 2),
                        backend=str(res.get("backend") or "awzeal_cuda"),
                    )
                    self._send_json(200, res, extra_headers={"X-Awzeal-Lane": AUDIO_LANE_NAMES[lane]})
                except TimeoutError as exc:
                    self._send_json(503, {"error": {"message": str(exc), "type": "server_overloaded"}})
                except (ValueError, KeyError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception as exc:
                    _maybe_note_audio_cuda_fault("/v1/audio/phonemes/timeline", exc)
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                return

            if path_only == "/v1/audio/phonemes/verify":
                length = int(self.headers.get("Content-Length", "0"))
                if length > (_MAX_AUDIO_BYTES * 2):
                    self._send_json(413, {"error": {"message": "audio request body too large", "type": "invalid_request_error"}})
                    return
                raw = self.rfile.read(length) if length > 0 else b"{}"
                p_eng = getattr(engine, "_phoneme_engine", None)
                if not _phoneme_engine_available(p_eng):
                    self._send_json(503, {"error": {"message": "phoneme ear not configured (start awzeal with --phoneme-model)", "type": "service_unavailable"}})
                    return
                try:
                    t0 = time.monotonic()
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    if not isinstance(req, dict):
                        raise ValueError("JSON body must be an object")
                    audio_bytes = _decode_audio_base64(req.get("audio_base64"))
                    expected_text = req.get("expected_text")
                    if not isinstance(expected_text, str):
                        raise ValueError("expected_text must be a string")
                    tts_engine = str(req.get("engine") or "").strip()
                    filename = str(req.get("filename") or "audio.wav").strip() or "audio.wav"
                    check_digits = bool(req.get("check_digits", False))
                    lane = resolve_audio_lane(headers=self.headers, body=req)

                    transcriber = None
                    if check_digits:
                        w_eng = getattr(engine, "_whisper_engine", None)
                        if _whisper_engine_available(w_eng):
                            def _whisper_transcriber(raw_audio: Any) -> str:
                                if isinstance(raw_audio, (str, Path)):
                                    raw_audio = Path(raw_audio).read_bytes()
                                res_w = _call_whisper_transcribe(
                                    w_eng,
                                    raw_audio,
                                    language="en",
                                    scheduler=None,
                                    lane=lane,
                                )
                                if isinstance(res_w, dict):
                                    return str(res_w.get("text") or "").strip()
                                return str(res_w or "").strip()

                            transcriber = _whisper_transcriber

                    ok, wait_ms = plane.audio_scheduler.acquire(lane)
                    if not ok:
                        self._send_json(503, {"error": {"message": "audio microscheduler queue timeout", "type": "server_overloaded"}})
                        return
                    try:
                        out = p_eng.verify(
                            audio_bytes,
                            expected_text,
                            engine=tts_engine,
                            filename=filename,
                            transcriber=transcriber,
                        )
                    finally:
                        plane.audio_scheduler.release()
                    if hasattr(out, "to_dict"):
                        out = out.to_dict()
                    res = dict(out) if isinstance(out, dict) else {"passed": False, "measured": False}
                    res.setdefault("backend", "awzeal_cuda")
                    latency_ms = round((time.monotonic() - t0) * 1000.0, 2)
                    res.setdefault("latency_ms", latency_ms)
                    plane.record_audio_latency("phoneme_verify", latency_ms)
                    plane.flux.emit(
                        "audio.phoneme_verify",
                        model=PHONEME_PRIMARY_MODEL,
                        lane=AUDIO_LANE_NAMES[lane],
                        audio_bytes=len(audio_bytes),
                        passed=bool(res.get("passed", False)),
                        measured=bool(res.get("measured", False)),
                        failed_count=len(res.get("failed_tokens") or []),
                        check_digits=check_digits,
                        latency_ms=latency_ms,
                        wait_ms=round(wait_ms, 2),
                        backend=str(res.get("backend") or "awzeal_cuda"),
                    )
                    self._send_json(200, res, extra_headers={"X-Awzeal-Lane": AUDIO_LANE_NAMES[lane]})
                except TimeoutError as exc:
                    self._send_json(503, {"error": {"message": str(exc), "type": "server_overloaded"}})
                except (ValueError, KeyError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception as exc:
                    _maybe_note_audio_cuda_fault("/v1/audio/phonemes/verify", exc)
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                return

            if path_only == "/lora-adapters":
                auth_ctx = getattr(self, "_auth_ctx", None)
                if auth_ctx is not None and not auth_ctx.is_admin:
                    self._send_forbidden(
                        f"forbidden: tenant {auth_ctx.tenant_id!r} requires admin role to modify default lora scales"
                    )
                    return
                length = int(self.headers.get("Content-Length", "0"))
                if length > (1 * 1024 * 1024):
                    self._send_json(413, {"error": {"message": "lora request body too large", "type": "invalid_request_error"}})
                    return
                raw = self.rfile.read(length) if length > 0 else b"[]"
                try:
                    updates = json.loads(raw.decode("utf-8")) if raw else []
                    res = engine.set_default_lora_scales(updates)
                    self._send_json(200, res)
                except (ValueError, KeyError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception as exc:
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                return

            if path_only in ("/v1/lora/load", "/lora-adapters/mount"):
                length = int(self.headers.get("Content-Length", "0"))
                if length > (1 * 1024 * 1024):
                    self._send_json(413, {"error": {"message": "lora request body too large", "type": "invalid_request_error"}})
                    return
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    if not isinstance(req, dict):
                        raise ValueError("JSON body must be an object")
                    lid_raw = req.get("lora_id")
                    if lid_raw is None:
                        lid_raw = req.get("alias") or req.get("name") or req.get("id")
                    lora_id = str(lid_raw or "").strip()
                    if not lora_id:
                        raise ValueError("lora_id is required")
                    raw_path = req.get("path")
                    req_tenant = req.get("tenant_id")
                    auth_ctx = getattr(self, "_auth_ctx", None)
                    resolved_path: Path | None = None
                    if auth_ctx is not None:
                        if _is_unsafe_lora_identifier(lora_id):
                            self._send_forbidden(f"forbidden: invalid lora_id {lora_id!r}")
                            return
                        if not auth_ctx.is_admin:
                            if req_tenant is not None and str(req_tenant).strip() != auth_ctx.tenant_id:
                                self._send_forbidden(
                                    f"forbidden: tenant {auth_ctx.tenant_id!r} cannot act on tenant {req_tenant!r}"
                                )
                                return
                            if not auth_ctx.allows_lora(lora_id):
                                self._send_forbidden(
                                    f"forbidden: tenant {auth_ctx.tenant_id!r} is not authorized for lora {lora_id!r}"
                                )
                                return
                            if raw_path is not None:
                                if not _is_safe_tenant_path_segment(auth_ctx.tenant_id):
                                    self._send_forbidden(
                                        f"forbidden: invalid tenant_id {auth_ctx.tenant_id!r} for filesystem path"
                                    )
                                    return
                                base_dir = getattr(engine, "_lora_dir", None) or self._tenant_acl_registry.lora_dir
                                if base_dir is None:
                                    self._send_forbidden(
                                        f"forbidden: tenant {auth_ctx.tenant_id!r} cannot specify raw filesystem path"
                                    )
                                    return
                                tenant_root = _resolve_confined_path(auth_ctx.tenant_id, Path(base_dir))
                                p_in = Path(str(raw_path))
                                if p_in.is_absolute():
                                    resolved_path = _resolve_confined_path(str(raw_path), tenant_root)
                                else:
                                    cand = _resolve_confined_path(str(raw_path), Path(base_dir))
                                    resolved_path = _resolve_confined_path(str(cand), tenant_root)
                        else:
                            if raw_path is not None:
                                base_dir = getattr(engine, "_lora_dir", None) or self._tenant_acl_registry.lora_dir
                                p_in = Path(str(raw_path))
                                resolved_path = (
                                    _resolve_confined_path(str(raw_path), base_dir)
                                    if (base_dir is not None and not p_in.is_absolute())
                                    else p_in
                                )
                    elif raw_path is not None:
                        base_dir = getattr(engine, "_lora_dir", None) or self._tenant_acl_registry.lora_dir
                        p_in = Path(str(raw_path))
                        resolved_path = (
                            _resolve_confined_path(str(raw_path), base_dir)
                            if (base_dir is not None and not p_in.is_absolute())
                            else p_in
                        )
                    if not hasattr(engine, "load_or_swap_lora"):
                        self._send_json(501, {"error": {"message": "LoRA dynamic loading unsupported by engine", "type": "not_implemented"}})
                        return
                    is_non_admin = bool(auth_ctx is not None and not auth_ctx.is_admin)
                    eff_tenant = (
                        auth_ctx.tenant_id
                        if is_non_admin
                        else (str(req_tenant).strip() if req_tenant is not None else None)
                    )
                    try:
                        _los_params = inspect.signature(engine.load_or_swap_lora).parameters
                    except (TypeError, ValueError):
                        _los_params = {}
                    los_kwargs: dict[str, Any] = {
                        "path": resolved_path,
                        "tenant_id": eff_tenant,
                    }
                    if "allow_path_override" in _los_params:
                        los_kwargs["allow_path_override"] = not is_non_admin
                    aid, entry, evicted = engine.load_or_swap_lora(
                        lora_id,
                        **los_kwargs,
                    )
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "slot_id": aid,
                            "lora_id": entry["lora_id"],
                            "vram_bytes": entry["vram_bytes"],
                            "rank": entry["rank"],
                            "alpha": entry["alpha"],
                            "evicted": evicted,
                            "cache": engine.lora_cache_stats(auth_ctx=auth_ctx),
                        },
                    )
                except PermissionError as exc:
                    self._send_forbidden(f"forbidden: {exc}")
                except LoraInUseError as exc:
                    self._send_json(409, {"error": {"message": str(exc), "type": "conflict"}})
                except LoraAdapterNotFoundError as exc:
                    self._send_json(404, {"error": {"message": str(exc), "type": "not_found"}})
                except LoraSlotsBusyError as exc:
                    self._send_json(
                        503,
                        {"error": {"message": str(exc), "type": "server_overloaded"}},
                        extra_headers={"Retry-After": "1"},
                    )
                except (LoraVramBudgetExceededError, ValueError, KeyError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception as exc:
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                return

            if path_only == "/v1/images/loras/apply":
                if not self._require_admin_in_multitenant("/v1/images/loras/apply"):
                    return
                length = int(self.headers.get("Content-Length", "0"))
                if length > (1 * 1024 * 1024):
                    self._send_json(413, {"error": {"message": "lora request body too large", "type": "invalid_request_error"}})
                    return
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    if not isinstance(req, dict):
                        raise ValueError("JSON body must be an object")
                    sana_eng = getattr(engine, "_sana_engine", None)
                    if sana_eng is None:
                        self._send_json(503, {"error": {"message": "SANA image engine not configured (start awzeal with --sana-plan)", "type": "service_unavailable"}})
                        return
                    lora_raw = req.get("lora")
                    clear_flag = bool(req.get("clear", False))
                    if clear_flag or lora_raw is None or str(lora_raw).strip().lower() in ("", "none", "clear", "base"):
                        res = sana_eng.clear_lora()
                    else:
                        scale_in = float(req.get("scale", req.get("lora_scale", 1.0)))
                        res = sana_eng.apply_lora(str(lora_raw).strip(), scale=scale_in)
                    self._send_json(200, res)
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": {"message": str(exc), "type": "not_found"}})
                except (ValueError, KeyError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception as exc:
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                return

            if path_only == "/v1/images/generations":
                length = int(self.headers.get("Content-Length", "0"))
                if length > (4 * 1024 * 1024):
                    self._send_json(413, {"error": {"message": "image request body too large", "type": "invalid_request_error"}})
                    return
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    if not isinstance(req, dict):
                        raise ValueError("JSON body must be an object")
                    prompt_in = str(req.get("prompt") or "").strip()
                    if not prompt_in:
                        raise ValueError("prompt is required")
                    sana_eng = getattr(engine, "_sana_engine", None)
                    if sana_eng is None:
                        self._send_json(503, {"error": {"message": "SANA image engine not configured (start awzeal with --sana-plan)", "type": "service_unavailable"}})
                        return
                    size_in = str(req.get("size") or "1024x1024").strip()
                    steps_in = int(req.get("steps", req.get("num_inference_steps", 2)))
                    seed_raw = req.get("seed")
                    seed_in = int(seed_raw) if seed_raw is not None else None
                    cfg_in = float(req.get("cfg", req.get("guidance_scale", 4.5)))
                    fmt_in = str(req.get("response_format") or "b64_json").strip().lower()
                    lora_raw = req.get("lora")
                    lora_in = str(lora_raw).strip() if lora_raw is not None else None
                    lora_scale_in = float(req.get("lora_scale", 1.0)) if req.get("lora_scale") is not None else 1.0
                    p1_reg = getattr(engine, "_plane1_registry", None)
                    te_obj = getattr(sana_eng, "_text_encoder", None) or getattr(sana_eng, "_text_enc", None)
                    te_hit = False
                    if te_obj is not None and hasattr(te_obj, "has_cached"):
                        try:
                            te_hit = bool(te_obj.has_cached(prompt_in))
                        except Exception:
                            te_hit = False
                    elif te_obj is not None and hasattr(te_obj, "get_cached"):
                        try:
                            te_hit = te_obj.get_cached(prompt_in) is not None
                        except Exception:
                            te_hit = False
                    if p1_reg is not None and hasattr(p1_reg, "unload_all"):
                        if te_hit:
                            p1_reg.unload_all(exclude=("sana",))
                        else:
                            # Cache miss: free all P2 VRAM (including SANA) before Gemma-2-2B text_enc allocates
                            p1_reg.unload_all()
                    sana_loaded = getattr(sana_eng, "_ctx", None) is not None
                    need_vram_mb = 0 if (te_hit and sana_loaded) else (3600 if te_hit else 9000)
                    with _plane1_gpu_lease(need_vram_mb, f"plane1:sana-1.6b:{'hit' if te_hit else 'miss'}", job_kind="image"):
                        res = sana_eng.generate_image(
                            prompt_in,
                            size=size_in,
                            steps=steps_in,
                            seed=seed_in,
                            cfg=cfg_in,
                            response_format=fmt_in,
                            lora=lora_in,
                            lora_scale=lora_scale_in,
                        )
                    self._send_json(200, res)
                except GpuLeaseRefusedError as exc:
                    self._send_json(503, {"error": {"message": str(exc), "type": "gpu_vram_busy"}})
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": {"message": str(exc), "type": "not_found"}})
                except (ValueError, KeyError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception as exc:
                    if type(exc).__name__ == "SanaPreemptedError":
                        self._send_json(503, {"error": {"message": str(exc), "type": "image_preempted_by_p0"}})
                    else:
                        self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                return

            if path_only == "/v1/audio/music/loras/apply":
                if not self._require_admin_in_multitenant("/v1/audio/music/loras/apply"):
                    return
                length = int(self.headers.get("Content-Length", "0"))
                if length > (1 * 1024 * 1024):
                    self._send_json(413, {"error": {"message": "music lora request body too large", "type": "invalid_request_error"}})
                    return
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    if not isinstance(req, dict):
                        raise ValueError("JSON body must be an object")
                    acestep_eng = getattr(engine, "_acestep_engine", None)
                    if acestep_eng is None:
                        self._send_json(503, {"error": {"message": "ACE-Step music engine not configured (start awzeal with --acestep-plan)", "type": "service_unavailable"}})
                        return
                    lora_raw = req.get("lora")
                    clear_flag = bool(req.get("clear", False))
                    if clear_flag or lora_raw is None or str(lora_raw).strip().lower() in ("", "none", "clear", "base"):
                        res = acestep_eng.clear_lora()
                    else:
                        scale_in = float(req.get("scale", req.get("lora_scale", 1.0)))
                        res = acestep_eng.apply_lora(str(lora_raw).strip(), scale=scale_in)
                    self._send_json(200, res)
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": {"message": str(exc), "type": "not_found"}})
                except (ValueError, KeyError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception as exc:
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                return

            if path_only == "/v1/audio/music":
                length = int(self.headers.get("Content-Length", "0"))
                if length > (4 * 1024 * 1024):
                    self._send_json(413, {"error": {"message": "music request body too large", "type": "invalid_request_error"}})
                    return
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    if not isinstance(req, dict):
                        raise ValueError("JSON body must be an object")
                    prompt_in = str(req.get("prompt") or "").strip()
                    if not prompt_in:
                        raise ValueError("prompt is required")
                    acestep_eng = getattr(engine, "_acestep_engine", None)
                    if acestep_eng is None:
                        p1_reg = getattr(engine, "_plane1_registry", None)
                        if p1_reg is not None:
                            try:
                                res = p1_reg.handle_audio_music(req)
                                self._send_json(200, res)
                                return
                            except Exception as p1_exc:
                                if type(p1_exc).__name__ in ("Plane1UnavailableError", "AceStepPreemptedError"):
                                    self._send_json(503, {"error": {"message": str(p1_exc), "type": "service_unavailable"}})
                                    return
                                raise
                        self._send_json(503, {"error": {"message": "ACE-Step music engine not configured (start awzeal with --acestep-plan)", "type": "service_unavailable"}})
                        return
                    lyrics_in = str(req.get("lyrics") or "")
                    duration_in = float(req.get("duration_s", req.get("duration", 30.0)))
                    steps_raw = req.get("steps", req.get("num_inference_steps"))
                    steps_in = int(steps_raw) if steps_raw is not None else None
                    seed_raw = req.get("seed")
                    seed_in = int(seed_raw) if seed_raw is not None else None
                    cfg_in = float(req.get("cfg", req.get("guidance_scale", 7.0)))
                    lora_raw = req.get("lora")
                    lora_in = str(lora_raw).strip() if lora_raw is not None else None
                    lora_scale_in = float(req.get("lora_scale", 1.0)) if req.get("lora_scale") is not None else 1.0
                    p1_reg = getattr(engine, "_plane1_registry", None)
                    if p1_reg is not None and hasattr(p1_reg, "unload_all"):
                        p1_reg.unload_all(exclude=("acestep",))
                    acestep_loaded = getattr(acestep_eng, "_ctx", None) is not None
                    need_vram_mb = 0 if acestep_loaded else 9000
                    with _plane1_gpu_lease(need_vram_mb, "plane1:acestep-1.5", job_kind="audio"):
                        res = acestep_eng.generate_wav(
                            prompt_in,
                            lyrics=lyrics_in,
                            duration_s=duration_in,
                            steps=steps_in,
                            seed=seed_in,
                            cfg=cfg_in,
                            lora=lora_in,
                            lora_scale=lora_scale_in,
                        )
                    self._send_json(200, res)
                except GpuLeaseRefusedError as exc:
                    self._send_json(503, {"error": {"message": str(exc), "type": "gpu_vram_busy"}})
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": {"message": str(exc), "type": "not_found"}})
                except (ValueError, KeyError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception as exc:
                    if type(exc).__name__ == "AceStepPreemptedError":
                        self._send_json(503, {"error": {"message": str(exc), "type": "music_preempted_by_p0"}})
                    else:
                        self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                return

            if path_only in (
                "/v1/motion/generate",
                "/v1/audio/stems",
                "/v1/audio/sfx",
                "/v1/spatial/depth",
                "/v1/documents/parse",
                "/v1/timeseries/forecast",
                "/v1/a2f/blendshapes",
                "/v1/flow/interpolate",
                "/v1/tabular/predict",
                "/v1/gnn/analyze",
                "/v1/codec/roundtrip",
                "/v1/seg/matte",
                "/v1/bio/analyze",
                "/v1/act/policy",
                "/v1/worldmodel/rollout",
                "/v1/mcts/plan",
                "/v1/worldengine/step",
                "/v1/rerank",
                "/v1/guard/check",
                "/v1/plane1/kpop-showcase",
                "/v1/plane1/unload-all",
            ):
                length = int(self.headers.get("Content-Length", "0"))
                if length > (32 * 1024 * 1024):
                    self._send_json(413, {"error": {"message": "plane1 request body too large", "type": "invalid_request_error"}})
                    return
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    if not isinstance(req, dict):
                        raise ValueError("JSON body must be an object")
                    p1_reg = getattr(engine, "_plane1_registry", None)
                    if p1_reg is None:
                        self._send_json(503, {"error": {"message": "Plane-1 registry not initialized", "type": "service_unavailable"}})
                        return
                    res = p1_reg.handle_post(path_only, req)
                    self._send_json(200, res)
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": {"message": str(exc), "type": "not_found"}})
                except (ValueError, KeyError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception as exc:
                    if type(exc).__name__ in (
                        "Plane1UnavailableError",
                        "KimodoPreemptedError",
                        "StemsPreemptedError",
                        "SpatialPreemptedError",
                        "DocPreemptedError",
                        "TsPreemptedError",
                        "A2fPreemptedError",
                        "FlowPreemptedError",
                        "TabularPreemptedError",
                        "GnnPreemptedError",
                        "CodecPreemptedError",
                        "SegPreemptedError",
                        "BioPreemptedError",
                        "ActPreemptedError",
                        "WorldModelPreemptedError",
                        "MctsPreemptedError",
                        "WorldEnginePreemptedError",
                        "RerankPreemptedError",
                        "GuardPreemptedError",
                    ):
                        self._send_json(503, {"error": {"message": str(exc), "type": "service_unavailable"}})
                    else:
                        self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                return

            if path_only == "/v1/audio/speech":
                length = int(self.headers.get("Content-Length", "0"))
                if length > (4 * 1024 * 1024):
                    self._send_json(413, {"error": {"message": "speech request body too large", "type": "invalid_request_error"}})
                    return
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    t0 = time.monotonic()
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    if not isinstance(req, dict):
                        raise ValueError("JSON body must be an object")

                    req_model = str(req.get("model") or "").strip()
                    req_voice = str(req.get("voice") or "").strip()
                    raw_input = req.get("input")
                    if raw_input is None and "text" in req:
                        raw_input = req.get("text")
                    phonemes_in = req.get("phonemes")
                    if phonemes_in is not None and not isinstance(phonemes_in, str):
                        raise ValueError("phonemes must be a string when provided")
                    if raw_input is None:
                        if phonemes_in and phonemes_in.strip():
                            text_in = ""
                        else:
                            raise ValueError("input is required and must be a non-empty string")
                    elif not isinstance(raw_input, str):
                        raise ValueError("input must be a string")
                    else:
                        text_in = raw_input.strip()
                        if not text_in and not (phonemes_in and phonemes_in.strip()):
                            raise ValueError("input must be a non-empty string")

                    resp_fmt = str(req.get("response_format") or "wav").strip().lower()
                    if resp_fmt not in ("wav", "json"):
                        raise ValueError(f"Unsupported response_format {resp_fmt!r}; expected 'wav' or 'json'")

                    ear_qa = str(req.get("ear_qa") or "off").strip().lower()
                    if ear_qa not in _VALID_EAR_QA_MODES:
                        raise ValueError(f"Unsupported ear_qa {ear_qa!r}; expected one of {sorted(_VALID_EAR_QA_MODES)}")

                    raw_max_rerolls = req.get("max_rerolls")
                    max_rerolls = max(0, min(int(2 if raw_max_rerolls is None else raw_max_rerolls), 4))
                    return_phonemes = bool(req.get("return_phonemes", False))
                    raw_speed = req.get("speed")
                    speed = float(1.0 if raw_speed is None else raw_speed)
                    if not math.isfinite(speed) or speed <= 0.0:
                        raise ValueError("speed must be a positive number")
                    speed = max(0.5, min(2.0, speed))

                    raw_seed = req.get("seed")
                    seed = int(raw_seed) if raw_seed is not None else None
                    temperature = float(req["temperature"]) if req.get("temperature") is not None else None
                    top_p = float(req["top_p"]) if req.get("top_p") is not None else None
                    top_k = int(req["top_k"]) if req.get("top_k") is not None else None
                    repetition_penalty = float(req["repetition_penalty"]) if req.get("repetition_penalty") is not None else None

                    k_eng = getattr(engine, "_kokoro_engine", None)
                    c_eng = getattr(engine, "_chatterbox_engine", None)
                    route_backend, voice_id = _resolve_tts_route(req_model, req_voice, k_eng, c_eng)

                    if route_backend == "kokoro":
                        tts_eng = k_eng
                        if not _kokoro_engine_available(tts_eng):
                            self._send_json(503, {"error": {"message": "Kokoro TTS not configured (start awzeal with --kokoro-plan)", "type": "service_unavailable"}})
                            return
                    else:
                        tts_eng = c_eng
                        if not _chatterbox_engine_available(tts_eng):
                            self._send_json(503, {"error": {"message": "Chatterbox TTS not configured (start awzeal with --chatterbox-t3-model --chatterbox-s3gen-plan)", "type": "service_unavailable"}})
                            return

                    p_eng = getattr(engine, "_phoneme_engine", None)
                    active_phoneme_eng = p_eng if _phoneme_engine_available(p_eng) else None

                    # TTS executes under plane.audio_scheduler with interactive P0 priority
                    # (never holds Bonsai chat slot locks).
                    lane = resolve_audio_lane(headers=self.headers, body=req, default_lane=EMBED_LANE_P0)
                    ok, wait_ms = plane.audio_scheduler.acquire(lane)
                    if not ok:
                        self._send_json(503, {"error": {"message": "audio microscheduler queue timeout", "type": "server_overloaded"}})
                        return
                    try:
                        out = _call_tts_synthesize(
                            tts_eng,
                            text_in,
                            voice=voice_id,
                            speed=speed,
                            phonemes=phonemes_in,
                            seed=seed,
                            phoneme_engine=active_phoneme_eng,
                            ear_qa=ear_qa,
                            max_rerolls=max_rerolls,
                            return_phonemes=return_phonemes,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            repetition_penalty=repetition_penalty,
                        )
                    finally:
                        plane.audio_scheduler.release()

                    if out.get("ok") is False:
                        raise RuntimeError(str(out.get("error") or f"{route_backend} synthesis failed"))

                    wav_bytes = out.get("audio_bytes")
                    if isinstance(wav_bytes, bytearray):
                        wav_bytes = bytes(wav_bytes)
                    elif not isinstance(wav_bytes, bytes):
                        raw_b64 = out.get("audio_base64")
                        if isinstance(raw_b64, str) and raw_b64.strip():
                            wav_bytes = base64.b64decode(raw_b64.split(",", 1)[-1])
                        else:
                            wav_bytes = b""
                    if not wav_bytes:
                        raise RuntimeError(f"{route_backend} returned empty audio")

                    wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
                    latency_ms = wall_ms
                    sample_rate = int(out.get("sample_rate") or 24000)
                    duration_s = out.get("duration_s")
                    if duration_s is not None:
                        duration_s = round(float(duration_s), 4)
                    served_voice = str(out.get("voice") or voice_id)
                    default_backend = "awzeal_kokoro_trt" if route_backend == "kokoro" else "awzeal_chatterbox_cuda"
                    backend_name = str(out.get("backend") or default_backend)
                    ear_verdict = out.get("ear_verdict")
                    if hasattr(ear_verdict, "to_dict"):
                        ear_verdict = ear_verdict.to_dict()
                    if not isinstance(ear_verdict, dict):
                        ear_verdict = None
                    phones = out.get("phones")
                    if not isinstance(phones, list):
                        phones = []

                    plane.record_audio_latency(route_backend, latency_ms)
                    plane.record_audio_latency("speech", latency_ms)

                    ear_passed = bool(ear_verdict.get("passed")) if isinstance(ear_verdict, dict) and "passed" in ear_verdict else None
                    ear_passed_hdr = "true" if ear_passed is True else ("false" if ear_passed is False else "skipped")
                    attempts = int(ear_verdict.get("attempts") or 1) if isinstance(ear_verdict, dict) else 1

                    plane.flux.emit(
                        "audio.speech",
                        model=route_backend,
                        voice=served_voice,
                        lane=AUDIO_LANE_NAMES[lane],
                        backend=backend_name,
                        response_format=resp_fmt,
                        audio_bytes=len(wav_bytes),
                        sample_rate=sample_rate,
                        duration_s=duration_s,
                        ear_qa=ear_qa,
                        ear_passed=ear_passed,
                        passed=ear_passed,
                        measured=bool(ear_verdict.get("measured")) if isinstance(ear_verdict, dict) else False,
                        failed_count=len(ear_verdict.get("failed_tokens") or []) if isinstance(ear_verdict, dict) else 0,
                        attempts=attempts,
                        rerolls=max(0, attempts - 1),
                        n_phones=len(phones),
                        zero_copy_ear=bool(ear_verdict.get("zero_copy", active_phoneme_eng is not None and ear_qa != "off")) if isinstance(ear_verdict, dict) else False,
                        latency_ms=latency_ms,
                        wait_ms=round(wait_ms, 2),
                    )

                    extra_hdrs = {
                        "X-Awzeal-Lane": AUDIO_LANE_NAMES[lane],
                        "X-Awzeal-TTS-Backend": backend_name,
                        "X-Awzeal-TTS-Latency-Ms": str(latency_ms),
                        "X-Awzeal-Ear-Passed": ear_passed_hdr,
                        "X-Awzeal-Ear-Verdict": _compact_ear_verdict_header(ear_verdict),
                        "X-Awzeal-Phonemes-Count": str(len(phones)),
                    }
                    if resp_fmt == "wav":
                        self._send_bytes(200, "audio/wav", wav_bytes, extra_headers=extra_hdrs)
                    else:
                        payload: dict[str, Any] = {
                            "ok": True,
                            "audio_base64": base64.b64encode(wav_bytes).decode("ascii"),
                            "sample_rate": sample_rate,
                            "duration_s": duration_s,
                            "voice": served_voice,
                            "backend": backend_name,
                            "latency_ms": latency_ms,
                            "ear_verdict": ear_verdict,
                            "phones": phones,
                        }
                        if out.get("seed") is not None:
                            payload["seed"] = out["seed"]
                        self._send_json(200, payload, extra_headers=extra_hdrs)
                except TimeoutError as exc:
                    self._send_json(503, {"error": {"message": str(exc), "type": "server_overloaded"}})
                except (ValueError, KeyError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception as exc:
                    if type(exc).__name__ == "ChatterboxInsufficientVRAMError":
                        self._send_json(503, {"error": {"message": str(exc), "type": "server_overloaded"}})
                    else:
                        _maybe_note_audio_cuda_fault("/v1/audio/speech", exc)
                        self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                return

            if self.path == "/v1/embeddings":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    emb_eng = getattr(engine, "_embed_engine", None)
                    if emb_eng is None or not emb_eng.ready:
                        self._send_json(503, {"error": {"message": "aither-omni-embed not loaded (start awzeal with --embed-model)", "type": "service_unavailable"}})
                        return
                    req_model = str(req.get("model") or EMBED_PRIMARY_MODEL).strip()
                    if req_model not in EMBED_COMPAT_ALIASES:
                        self._send_json(400, {"error": {"message": f"Unsupported embedding model {req_model!r}; expected {list(EMBED_COMPAT_ALIASES)}", "type": "invalid_request_error"}})
                        return
                    raw_in = req.get("input")
                    if isinstance(raw_in, str):
                        texts = [raw_in]
                    elif isinstance(raw_in, list) and raw_in and all(isinstance(x, str) for x in raw_in):
                        texts = raw_in
                    else:
                        self._send_json(400, {"error": {"message": "input must be a non-empty string or list of strings", "type": "invalid_request_error"}})
                        return
                    dims = req.get("dimensions")
                    include_mrl64 = bool(req.get("include_mrl64", False))
                    lane = resolve_embed_lane("embeddings", headers=self.headers, body=req, n_inputs=len(texts))
                    out = emb_eng.embed_texts(
                        texts,
                        dimensions=int(dims) if dims is not None else None,
                        include_mrl64=include_mrl64,
                        embed_scheduler=plane.embed_scheduler,
                        lane=lane,
                    )
                    out["model"] = req_model
                    plane.flux.emit(
                        "embed_request",
                        model=req_model,
                        lane=EMBED_LANE_NAMES[lane],
                        n_items=len(texts),
                        prompt_tokens=out["usage"]["prompt_tokens"],
                    )
                    self._send_json(200, out, extra_headers={"X-Awzeal-Lane": EMBED_LANE_NAMES[lane]})
                except TimeoutError as exc:
                    self._send_json(503, {"error": {"message": str(exc), "type": "server_overloaded"}})
                except (ValueError, KeyError) as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception as exc:
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                return
            if self.path == "/v1/context/evict-score":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    emb_eng = getattr(engine, "_embed_engine", None)
                    if emb_eng is None:
                        self._send_json(503, {"error": {"message": "embed/scoring engine unavailable", "type": "service_unavailable"}})
                        return
                    lane = resolve_embed_lane("kv_evict_score", headers=self.headers, body=req)
                    ok, _ = plane.embed_scheduler.acquire(lane)
                    if not ok:
                        self._send_json(503, {"error": {"message": "P1 surgical scoring lane busy", "type": "server_overloaded"}})
                        return
                    try:
                        out = emb_eng.score_context_blocks(
                            query_vec=req.get("query_vec"),
                            blocks_vecs=list(req.get("blocks") or []),
                            query_text=req.get("query_text"),
                            attn_mass=req.get("attn_mass"),
                            recency=req.get("recency"),
                            noise_penalty=req.get("noise_penalty"),
                            pinned_mask=req.get("pinned_mask"),
                            w_s=float(req.get("w_s", 0.50)),
                            w_a=float(req.get("w_a", 0.25)),
                            w_r=float(req.get("w_r", 0.15)),
                            w_c=float(req.get("w_c", 0.10)),
                            keep_count=int(req["keep_count"]) if req.get("keep_count") is not None else None,
                        )
                    finally:
                        plane.embed_scheduler.release()
                    plane.flux.emit(
                        "kv_evict_score",
                        lane=EMBED_LANE_NAMES[lane],
                        n_items=out["n_blocks"],
                        kernel_us=out["elapsed_us"],
                    )
                    self._send_json(200, out, extra_headers={"X-Awzeal-Lane": EMBED_LANE_NAMES[lane]})
                except (ValueError, KeyError, RuntimeError) as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception as exc:
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                return
            if self.path == "/v1/ontology/resolve":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    emb_eng = getattr(engine, "_embed_engine", None)
                    if emb_eng is None:
                        self._send_json(503, {"error": {"message": "ontology slab engine unavailable", "type": "service_unavailable"}})
                        return
                    if "require_signature" in req and req.get("require_signature") is not True:
                        self._send_json(
                            403,
                            {
                                "error": {
                                    "message": "caller-supplied require_signature must be true",
                                    "type": "forbidden",
                                }
                            },
                        )
                        return
                    if req.get("expected_pubkey_hex") is not None:
                        self._send_json(403, {"error": {"message": "caller-supplied expected_pubkey_hex is forbidden", "type": "forbidden"}})
                        return
                    auth_ctx = getattr(self, "_auth_ctx", None)
                    req_tenant = str(req.get("tenant_id") or "").strip()
                    if auth_ctx is not None:
                        if not auth_ctx.is_admin:
                            if req_tenant and req_tenant != auth_ctx.tenant_id:
                                self._send_forbidden(
                                    f"forbidden: tenant {auth_ctx.tenant_id!r} cannot resolve ontology for tenant {req_tenant!r}"
                                )
                                return
                            if req.get("slab_path") is not None:
                                self._send_forbidden(
                                    f"forbidden: tenant {auth_ctx.tenant_id!r} cannot override slab_path"
                                )
                                return
                            tenant_id = auth_ctx.tenant_id
                        else:
                            tenant_id = req_tenant or auth_ctx.tenant_id
                    else:
                        tenant_id = req_tenant
                    if not tenant_id:
                        self._send_json(400, {"error": {"message": "tenant_id is required", "type": "invalid_request_error"}})
                        return
                    slab_dir_env = os.environ.get("AWZEAL_ONTOLOGY_SLAB_DIR", "").strip()
                    allowed_slab_root = Path(
                        slab_dir_env or getattr(emb_eng, "slab_dir", "/var/lib/awzeal/ontologies")
                    ).resolve()
                    safe_slab_path: str | None = None
                    if req.get("slab_path") is not None:
                        safe_slab_path = str(
                            _resolve_confined_path(str(req["slab_path"]), allowed_slab_root)
                        )
                    lane = resolve_embed_lane("ontology_resolve", headers=self.headers, body=req)
                    ok, _ = plane.embed_scheduler.acquire(lane)
                    if not ok:
                        self._send_json(503, {"error": {"message": "P0 ontology resolve lane busy", "type": "server_overloaded"}})
                        return
                    try:
                        out = emb_eng.resolve_ontology(
                            tenant_id=tenant_id,
                            query_vec=req.get("query_vec"),
                            query_text=req.get("query_text"),
                            top_k=int(req.get("top_k", 5)),
                            use_full=bool(req.get("use_full", False)),
                            clarify_max_dist=float(req.get("clarify_max_distance", DEFAULT_CLARIFY_MAX_DISTANCE)),
                            slab_path=safe_slab_path,
                            expected_pubkey_hex=None,
                            require_signature=True,
                        )
                    finally:
                        plane.embed_scheduler.release()
                    plane.flux.emit(
                        "ontology_resolve",
                        lane=EMBED_LANE_NAMES[lane],
                        tenant_id=out["tenant_id"],
                        n_items=out["n_terms"],
                        kernel_us=out["kernel_us"],
                    )
                    self._send_json(200, out, extra_headers={"X-Awzeal-Lane": EMBED_LANE_NAMES[lane]})
                except PermissionError as exc:
                    self._send_json(403, {"error": {"message": str(exc), "type": "signature_verification_failed"}})
                except FileNotFoundError as exc:
                    self._send_json(404, {"error": {"message": str(exc), "type": "slab_not_found"}})
                except (ValueError, KeyError, RuntimeError) as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception as exc:
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                return
            if self.path == "/v1/world/load":
                if not self._require_admin_in_multitenant("/v1/world/load"):
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    if "weights" in req:
                        st = engine._world_model.load_weights(
                            engine._cuda_lib, engine._lock,
                            action_index=req["action_index"],
                            agent_index=req["agent_index"],
                            weights=req["weights"],
                            persist=bool(req.get("persist", True)),
                        )
                    else:
                        if req.get("dir") is not None:
                            wm_root_env = os.environ.get("AWZEAL_WORLD_MODEL_ROOT", "").strip()
                            allowed_wm_root = (
                                Path(wm_root_env).expanduser().resolve()
                                if wm_root_env
                                else (
                                    getattr(engine._world_model, "_allowed_root", None)
                                    or (_default_state_dir() / "world_models").resolve()
                                )
                            )
                            confined_dir = _resolve_confined_path(str(req["dir"]), allowed_wm_root)
                            engine._world_model._dir = confined_dir
                        engine._world_model.load_from_dir(engine._cuda_lib, engine._lock)
                        st = engine._world_model.status()
                    if req.get("transitions"):
                        engine._world_model.observe(list(req["transitions"]))
                        st = engine._world_model.status()
                    self._send_json(200, st)
                except PermissionError as exc:
                    self._send_json(403, {"error": {"message": str(exc), "type": "forbidden"}})
                except ValueError as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception as exc:
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                return
            if self.path == "/v1/world/observe":
                if not self._require_admin_in_multitenant("/v1/world/observe"):
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    trs = req.get("transitions") if isinstance(req.get("transitions"), list) else [req]
                    out = engine._world_model.observe(trs)
                    self._send_json(200, out)
                except ValueError as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception as exc:
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                return
            if self.path == "/v1/world/predict":
                if not self._require_admin_in_multitenant("/v1/world/predict"):
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    out = engine._world_model.predict(
                        engine._cuda_lib, engine._lock,
                        state=list(req["state"]),
                        action=str(req["action"]),
                        agent_id=str(req.get("agent_id") or "agent.unknown"),
                        engram_threshold=float(req.get("engram_threshold", 0.96)),
                    )
                    self._send_json(200, out)
                except (KeyError, ValueError) as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception as exc:
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                return
            if self.path == "/v1/world/rollout":
                if not self._require_admin_in_multitenant("/v1/world/rollout"):
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    out = engine._world_model.rollout(
                        engine._cuda_lib, engine._lock,
                        state=list(req["state"]),
                        branches=list(req["branches"]),
                    )
                    self._send_json(200, out)
                except (KeyError, ValueError) as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception as exc:
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                return
            if path_only == "/v1/edits":
                if not self._require_admin_in_multitenant("/v1/edits"):
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8")) if raw else {}
                    out = engine.add_edit(
                        subject=str(req.get("subject") or ""),
                        prompt=str(req.get("prompt") or ""),
                        answer=str(req.get("answer") or ""),
                        relation=str(req.get("relation") or ""),
                        threshold=float(req.get("threshold", 0.93)),
                        stop_after=bool(req.get("stop_after", True)),
                        think=bool(req.get("enable_thinking", False)),
                    )
                    self._send_json(200, out)
                except ValueError as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                except Exception as exc:
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                return
            if path_only.startswith("/slots/"):
                if not self._require_admin_in_multitenant("/slots"):
                    return
                slot_part = path_only.split("/slots/", 1)[1]
                if not _SLOT_ID_RE.fullmatch(slot_part):
                    self._send_json(400, {"error": f"invalid slot id: {slot_part}"})
                    return
                slot_id = int(slot_part)
                if slot_id < 0 or slot_id >= engine.num_slots:
                    self._send_json(404, {"error": f"slot {slot_id} out of range (0..{engine.num_slots - 1})"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw.decode("utf-8")) if raw else {}
                raw_fname = req.get("filename")
                fname = f"slot{slot_id}.aqkv" if raw_fname is None else str(raw_fname).strip()
                if not _SLOT_FILENAME_RE.fullmatch(fname) or ".." in fname:
                    self._send_json(400, {"error": f"invalid slot filename: {fname}"})
                    return
                try:
                    slot_dir = _get_slot_dir()
                    raw_fpath = slot_dir / fname
                    if raw_fpath.is_symlink():
                        self._send_json(403, {"error": "refusing symlinked slot file"})
                        return
                    fpath = _resolve_confined_path(fname, slot_dir)
                except PermissionError as exc:
                    self._send_json(403, {"error": str(exc)})
                    return
                if not (engine._cuda_lib and hasattr(engine._cuda_lib, "awzeal_cuda_state_size")):
                    self._send_json(501, {"error": "cuda state hooks unavailable"})
                    return
                engine._cuda_lib.awzeal_cuda_state_size.restype = ctypes.c_size_t
                engine._cuda_lib.awzeal_cuda_dump_state.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                engine._cuda_lib.awzeal_cuda_dump_state.restype = ctypes.c_int
                engine._cuda_lib.awzeal_cuda_load_state.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                engine._cuda_lib.awzeal_cuda_load_state.restype = ctypes.c_int
                with engine._lock:
                    sz = int(engine._cuda_lib.awzeal_cuda_state_size())
                    if "action=save" in self.path:
                        if raw_fpath.is_symlink():
                            self._send_json(403, {"error": "refusing symlinked slot file"})
                            return
                        buf = ctypes.create_string_buffer(sz)
                        rc = engine._cuda_lib.awzeal_cuda_dump_state(ctypes.byref(buf), sz)
                        if rc != 0:
                            self._send_json(500, {"error": f"dump failed rc={rc}"})
                            return
                        tmp_path = slot_dir / f".{fname}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
                        flags = (
                            os.O_WRONLY
                            | os.O_CREAT
                            | os.O_EXCL
                            | getattr(os, "O_NOFOLLOW", 0)
                            | getattr(os, "O_BINARY", 0)
                        )
                        fd = os.open(str(tmp_path), flags, 0o600)
                        try:
                            try:
                                os.write(fd, buf.raw)
                                os.fsync(fd)
                            finally:
                                os.close(fd)
                            if os.name != "nt":
                                os.chmod(tmp_path, 0o600)
                            os.replace(tmp_path, fpath)
                        except Exception:
                            try:
                                tmp_path.unlink(missing_ok=True)
                            except OSError as cleanup_exc:
                                print(
                                    f"[awzeal-serve] WARN: failed to remove temp slot file "
                                    f"{tmp_path}: {cleanup_exc}",
                                    file=sys.stderr,
                                )
                            raise
                        engine._slot_meta[slot_id] = {"id": slot_id, "state": "saved", "filename": fname, "bytes": sz}
                        self._send_json(200, {"status": "saved", "slot_id": slot_id, "filename": fname, "bytes": sz, "kv_format": "turboquant-ternary-1.58b"})
                        return
                    if "action=restore" in self.path:
                        if raw_fpath.is_symlink():
                            self._send_json(403, {"error": "refusing symlinked slot file"})
                            return
                        if not fpath.exists():
                            self._send_json(404, {"error": "slot snapshot not found"})
                            return
                        rflags = (
                            os.O_RDONLY
                            | getattr(os, "O_NOFOLLOW", 0)
                            | getattr(os, "O_BINARY", 0)
                        )
                        try:
                            fd = os.open(str(raw_fpath), rflags)
                        except OSError as exc:
                            if exc.errno == errno.ELOOP:
                                self._send_json(403, {"error": "refusing symlinked slot file"})
                                return
                            if exc.errno == errno.ENOENT:
                                self._send_json(404, {"error": "slot snapshot not found"})
                                return
                            if exc.errno == errno.EISDIR or (
                                os.name == "nt" and raw_fpath.is_dir()
                            ):
                                self._send_json(403, {"error": "refusing non-regular slot file"})
                                return
                            raise
                        rf = None
                        err_msg: str | None = None
                        try:
                            st = os.fstat(fd)
                            if not stat.S_ISREG(st.st_mode):
                                err_msg = "refusing non-regular slot file"
                            elif os.name != "nt" and (st.st_mode & 0o077) != 0:
                                err_msg = "refusing slot snapshot with insecure permissions"
                            else:
                                rf = os.fdopen(fd, "rb")
                        finally:
                            if rf is None:
                                os.close(fd)
                        if err_msg is not None:
                            self._send_json(403, {"error": err_msg})
                            return
                        with rf:
                            data = rf.read()
                        buf = ctypes.create_string_buffer(data, len(data))
                        rc = engine._cuda_lib.awzeal_cuda_load_state(ctypes.byref(buf), len(data))
                        if rc != 0:
                            self._send_json(500, {"error": f"restore failed rc={rc}"})
                            return
                        engine._slot_meta[slot_id] = {"id": slot_id, "state": "active", "filename": fname, "bytes": len(data)}
                        self._send_json(200, {"status": "restored", "slot_id": slot_id, "filename": fname, "bytes": len(data)})
                        return
                self._send_json(400, {"error": "specify ?action=save or ?action=restore"})
                return
            if path_only == "/v1/mux/seed":
                if not self._require_admin_in_multitenant("/v1/mux/seed"):
                    return
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode("utf-8"))
                out = engine.mux_seed(int(req.get("slot", 0)), list(req.get("segments") or []))
                self._send_json(200, out)
                return
            if path_only == "/v1/mux/fork_slice":
                if not self._require_admin_in_multitenant("/v1/mux/fork_slice"):
                    return
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode("utf-8"))
                out = engine.mux_fork_slice_run(
                    int(req.get("src_slot", 0)),
                    list(req.get("branches") or []),
                    max_tokens=int(req.get("max_tokens") or 64),
                    copy_rec=bool(req.get("copy_rec", False)),
                )
                self._send_json(200, out)
                return
            if path_only == "/v1/mux/join":
                if not self._require_admin_in_multitenant("/v1/mux/join"):
                    return
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode("utf-8"))
                out = engine.mux_join(
                    int(req.get("src_slot", 0)),
                    str(req.get("prompt") or "Synthesize the agent findings concisely."),
                    max_tokens=int(req.get("max_tokens") or 128),
                )
                self._send_json(200, out)
                return
            if path_only == "/v1/draft_step":
                if not self._require_admin_in_multitenant("/v1/draft_step"):
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                req = json.loads(raw.decode("utf-8")) if raw else {}
                d_ids = engine.draft_step(
                    ids=[int(x) for x in (req.get("ids") or [])],
                    k=int(req.get("k") or 4),
                    reset=bool(req.get("reset", False)),
                    restore_pos=req.get("restore_pos"),
                )
                self._send_json(200, {"draft_ids": d_ids})
                return
            if path_only not in ("/v1/chat/completions", "/v1/completions"):
                self._send_json(404, {"error": "not found"})
                return
            is_raw_completion = (path_only == "/v1/completions")
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"Invalid JSON body: {exc}", "type": "invalid_request_error"}})
                return
            if not isinstance(req, dict):
                self._send_json(400, {"error": {"message": "Request body must be a JSON object", "type": "invalid_request_error"}})
                return
            raw_prompt = ""
            if is_raw_completion:
                rp = req.get("prompt")
                if isinstance(rp, list) and len(rp) == 1 and isinstance(rp[0], str):
                    rp = rp[0]
                if not isinstance(rp, str) or not rp:
                    self._send_json(400, {"error": {"message": "prompt must be a non-empty string", "type": "invalid_request_error"}})
                    return
                raw_prompt = rp
                messages = [{"role": "user", "content": raw_prompt}]
            else:
                messages = req.get("messages") or []
                if not isinstance(messages, list) or not messages:
                    self._send_json(400, {"error": {"message": "messages must be a non-empty list", "type": "invalid_request_error"}})
                    return
            raw_max_tokens = req.get("max_tokens")
            if raw_max_tokens is None:
                raw_max_tokens = req.get("max_completion_tokens")
            max_tokens = int(raw_max_tokens) if raw_max_tokens is not None else 128
            stream = bool(req.get("stream", False))
            stream_options = req.get("stream_options") or {}
            include_usage = bool(isinstance(stream_options, dict) and stream_options.get("include_usage", False))
            if is_raw_completion:
                think = False
                reasoning_budget = 0
                reasoning_effort = None
                raw_tools = None
                tool_choice = None
                active_tools = []
            else:
                ctk = req.get("chat_template_kwargs") or {}
                if not isinstance(ctk, dict):
                    ctk = {}
                raw_rb = req.get("reasoning_budget")
                if raw_rb is None:
                    raw_rb = req.get("max_thinking_tokens")
                if raw_rb is None:
                    raw_rb = ctk.get("reasoning_budget")
                if raw_rb is None:
                    raw_rb = ctk.get("max_thinking_tokens")
                reasoning_budget = max(0, int(raw_rb)) if raw_rb is not None else 0
                raw_re = req.get("reasoning_effort") or ctk.get("reasoning_effort")
                reasoning_effort = str(raw_re).strip().lower() if raw_re else None

                if "enable_thinking" in req:
                    think = bool(req["enable_thinking"])
                elif "enable_thinking" in ctk:
                    think = bool(ctk["enable_thinking"])
                elif raw_rb is not None:
                    think = reasoning_budget > 0
                else:
                    think = False
                raw_tools = req.get("tools") or None
                tool_choice = req.get("tool_choice")
                active_tools, _ = _resolve_tool_choice(raw_tools, tool_choice)
            temperature = float(req.get("temperature") or 0.0)
            top_p = float(req.get("top_p") if req.get("top_p") is not None else 0.95)
            top_k = max(0, int(req.get("top_k") if req.get("top_k") is not None else 0))
            min_p = max(0.0, float(req.get("min_p") if req.get("min_p") is not None else 0.0))
            repeat_penalty = max(0.1, float(req.get("repeat_penalty") if req.get("repeat_penalty") is not None else 1.0))
            presence_penalty = float(req.get("presence_penalty") if req.get("presence_penalty") is not None else 0.0)
            raw_stop = req.get("stop")
            stop = [raw_stop] if isinstance(raw_stop, str) else (list(raw_stop) if isinstance(raw_stop, list) else None)
            seed = req.get("seed")
            req_id = f"{'cmpl' if is_raw_completion else 'chatcmpl'}-awzeal-{uuid.uuid4().hex[:10]}"
            created = int(time.time())
            req_model = str(req.get("model") or engine.alias)
            req_lora = req.get("lora")
            req_lora_id = req.get("lora_id")
            auth_ctx = getattr(self, "_auth_ctx", None)
            is_multitenant = auth_ctx is not None
            caller_tenant = (
                auth_ctx.tenant_id if (auth_ctx is not None and not auth_ctx.is_admin) else None
            )
            if not self._authorize_lora_request(req):
                return
            if hasattr(engine, "validate_lora_request"):
                try:
                    try:
                        _vlr_params = inspect.signature(engine.validate_lora_request).parameters
                    except (TypeError, ValueError):
                        _vlr_params = {}
                    vlr_kwargs: dict[str, Any] = {
                        "ignore_defaults": is_multitenant,
                        "require_known_model": is_multitenant,
                    }
                    if "tenant_id" in _vlr_params:
                        vlr_kwargs["tenant_id"] = caller_tenant
                    engine.validate_lora_request(
                        req_model,
                        req_lora,
                        req_lora_id,
                        **vlr_kwargs,
                    )
                except PermissionError as exc:
                    self._send_forbidden(f"forbidden: {exc}")
                    return
                except LoraAdapterNotFoundError as exc:
                    self._send_json(404, {"error": {"message": str(exc), "type": "not_found"}})
                    return
                except ValueError as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                    return
            elif hasattr(engine, "resolve_request_lora"):
                try:
                    engine.resolve_request_lora(req_model, req_lora)
                except ValueError as exc:
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                    return
            priority = parse_request_priority(self.headers, req)
            t_req_start = time.monotonic()

            plane.flux.emit(
                "request_start",
                req_id=req_id,
                priority=priority.label,
                model=req_model,
                source=priority.source,
            )

            # 1. Explicit cascade routing (e.g. direct Spark :8124 escalation)
            explicit_target = plane.router.select_explicit_cascade(self.headers, req)
            if explicit_target is not None:
                target_url, target_model = explicit_target
                plane.scheduler.record_overflow()
                plane.flux.emit(
                    "cascade_overflow",
                    req_id=req_id,
                    priority=priority.label,
                    model=target_model,
                    target_url=target_url,
                    reason="explicit_cascade",
                    source=priority.source,
                )
                try:
                    status_code, _ = plane.router.proxy_chat_completions(self, target_url, target_model, req)
                except Exception as exc:
                    plane.flux.emit(
                        "request_done",
                        req_id=req_id,
                        priority=priority.label,
                        model=target_model,
                        finish_reason="cascade_error",
                        source=priority.source,
                    )
                    self._send_json(502, {"error": {"message": f"Cascade upstream failed: {exc}", "type": "upstream_error"}})
                    return
                plane.flux.emit(
                    "request_done",
                    req_id=req_id,
                    priority=priority.label,
                    model=target_model,
                    finish_reason=f"cascade_{status_code}",
                    source=priority.source,
                )
                return

            # 2. Pre-tokenize text prompt for exact-tail KV+DeltaNet slot affinity + turn replay
            pretok_ids: list[int] | None = None
            pretok_gen_start: int | None = None
            _eng_lib = getattr(engine, "lib", None)
            if is_raw_completion:
                if hasattr(engine, "_tokenize_raw") and (_eng_lib is None or hasattr(_eng_lib, "bz_tokenize")):
                    try:
                        toks = engine._tokenize_raw(raw_prompt)
                        if toks:
                            pretok_ids = toks
                    except Exception:
                        pretok_ids = None
            elif (
                not _messages_have_images(messages)
                and hasattr(engine, "_build_chat_token_ids_ex")
                and (_eng_lib is None or hasattr(_eng_lib, "bz_tokenize"))
            ):
                try:
                    if reasoning_effort is not None:
                        pretok_ids, pretok_gen_start = engine._build_chat_token_ids_ex(
                            messages,
                            think=think,
                            tools=raw_tools,
                            tool_choice=tool_choice,
                            reasoning_effort=reasoning_effort,
                        )
                    else:
                        pretok_ids, pretok_gen_start = engine._build_chat_token_ids_ex(
                            messages,
                            think=think,
                            tools=raw_tools,
                            tool_choice=tool_choice,
                        )
                except Exception:
                    pretok_ids = None
                    pretok_gen_start = None

            def _client_disconnected() -> bool:
                return _is_socket_disconnected(getattr(self, "connection", None))

            # 3. Priority-lane slot acquisition with interactive reservation + prefix affinity
            under_general_pressure = plane.scheduler.is_under_general_pressure()
            wait_budget = plane.router.acquire_wait_budget(
                plane.scheduler.queue_timeout_s,
                is_interactive=priority.is_interactive,
            )
            lease = plane.scheduler.acquire(
                req_id=req_id,
                priority=priority,
                model=req_model,
                timeout_s=wait_budget,
                prompt_ids=pretok_ids,
                cancel_check=_client_disconnected,
            )
            if lease is None:
                if _client_disconnected():
                    plane.flux.emit(
                        "request_done",
                        req_id=req_id,
                        priority=priority.label,
                        model=req_model,
                        finish_reason="client_disconnected",
                        source=priority.source,
                    )
                    return
                overflow = plane.router.select_overflow_target(
                    req_model,
                    is_interactive=priority.is_interactive,
                )
                if overflow is not None:
                    target_url, target_model, target_kind = overflow
                    plane.scheduler.record_overflow()
                    plane.flux.emit(
                        "cascade_overflow",
                        req_id=req_id,
                        priority=priority.label,
                        model=target_model,
                        target_url=target_url,
                        reason=f"queue_saturated:{target_kind}",
                        source=priority.source,
                    )
                    try:
                        status_code, _ = plane.router.proxy_chat_completions(self, target_url, target_model, req)
                    except Exception as exc:
                        plane.flux.emit(
                            "request_done",
                            req_id=req_id,
                            priority=priority.label,
                            model=target_model,
                            finish_reason="overflow_error",
                            source=priority.source,
                        )
                        self._send_json(502, {"error": {"message": f"Overflow upstream failed: {exc}", "type": "upstream_error"}})
                        return
                    plane.flux.emit(
                        "request_done",
                        req_id=req_id,
                        priority=priority.label,
                        model=target_model,
                        finish_reason=f"overflow_{status_code}",
                        source=priority.source,
                    )
                    return
                plane.flux.emit(
                    "request_done",
                    req_id=req_id,
                    priority=priority.label,
                    model=req_model,
                    finish_reason="queue_timeout",
                    source=priority.source,
                )
                self._send_json(
                    503,
                    {"error": {"message": f"All eligible slots busy after {wait_budget:.1f}s (priority={priority.label})", "type": "server_overloaded"}},
                    extra_headers={"Retry-After": "2"},
                )
                return

            shed_mode: str | None = None
            waited_s = lease.wait_ms / 1000.0
            if (
                plane.scheduler.busy_no_think
                and not priority.is_interactive
                and (think or reasoning_budget > 0)
                and (under_general_pressure or waited_s >= plane.router.busy_wait_s)
            ):
                shed_mode = "no-think"
                think = False
                reasoning_budget = 0
                reasoning_effort = None
                if (
                    not _messages_have_images(messages)
                    and hasattr(engine, "_build_chat_token_ids_ex")
                    and (_eng_lib is None or hasattr(_eng_lib, "bz_tokenize"))
                ):
                    try:
                        pretok_ids, pretok_gen_start = engine._build_chat_token_ids_ex(
                            messages, think=False, tools=raw_tools, tool_choice=tool_choice
                        )
                    except Exception:
                        pretok_ids = None
                        pretok_gen_start = None
                plane.on_busy_no_think_shed(
                    req_id=req_id,
                    priority=priority.label,
                    slot_id=lease.slot_id,
                    wait_ms=lease.wait_ms,
                    reason="queue_pressure" if under_general_pressure else "busy_wait",
                    source=priority.source,
                )

            plane.flux.emit(
                "slot_acquired",
                req_id=req_id,
                priority=priority.label,
                slot_id=lease.slot_id,
                wait_ms=lease.wait_ms,
                model=engine.alias,
                source=priority.source,
                shed=shed_mode,
            )

            lease_released = False

            def _release_lease_once() -> None:
                nonlocal lease_released
                if lease_released:
                    return
                lease_released = True
                if hasattr(engine, "slot_cached_tokens"):
                    plane.scheduler.update_slot_tokens(lease.slot_id, engine.slot_cached_tokens(lease.slot_id))
                plane.scheduler.release(lease)

            lora_key: tuple[tuple[int, float], ...] = ()
            pin_token: Any = None

            def _release_pin_once() -> None:
                if (
                    pin_token is not None
                    and not getattr(pin_token, "handed_to_batch", False)
                    and hasattr(pin_token, "release")
                ):
                    try:
                        pin_token.release()
                    except Exception:
                        pass
            try:
                if hasattr(engine, "acquire_and_pin_lora_request"):
                    try:
                        try:
                            _aplr_params = inspect.signature(engine.acquire_and_pin_lora_request).parameters
                        except (TypeError, ValueError):
                            _aplr_params = {}
                        aplr_kwargs: dict[str, Any] = {
                            "ignore_defaults": is_multitenant,
                            "require_known_model": is_multitenant,
                        }
                        if "tenant_id" in _aplr_params:
                            aplr_kwargs["tenant_id"] = caller_tenant
                        lora_key, pin_token = engine.acquire_and_pin_lora_request(
                            req_model,
                            req_lora,
                            req_lora_id,
                            **aplr_kwargs,
                        )
                    except LoraSlotsBusyError as exc:
                        _release_lease_once()
                        self._send_json(
                            503,
                            {"error": {"message": str(exc), "type": "server_overloaded"}},
                            extra_headers={"Retry-After": "1"},
                        )
                        return
                    except LoraInUseError as exc:
                        _release_lease_once()
                        self._send_json(409, {"error": {"message": str(exc), "type": "conflict"}})
                        return
                    except LoraAdapterNotFoundError as exc:
                        _release_lease_once()
                        self._send_json(404, {"error": {"message": str(exc), "type": "not_found"}})
                        return
                    except PermissionError as exc:
                        _release_lease_once()
                        self._send_forbidden(f"forbidden: {exc}")
                        return
                    except (LoraVramBudgetExceededError, ValueError) as exc:
                        _release_lease_once()
                        self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                        return
                elif hasattr(engine, "resolve_request_lora"):
                    try:
                        lora_key = engine.resolve_request_lora(req_model, req_lora)
                    except ValueError as exc:
                        _release_lease_once()
                        self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                        return

                gen_kwargs: dict[str, Any] = {}
                try:
                    _g_params = inspect.signature(engine.generate_stream).parameters
                    _g_has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _g_params.values())
                except (TypeError, ValueError):
                    _g_params = {}
                    _g_has_kw = False
                if (_g_has_kw or "lora_key" in _g_params) and (
                    hasattr(engine, "resolve_request_lora") or hasattr(engine, "acquire_and_pin_lora_request")
                ):
                    gen_kwargs["lora_key"] = lora_key
                if _g_has_kw or "pin_token" in _g_params:
                    gen_kwargs["pin_token"] = pin_token

                gen = engine.generate_stream(
                    messages,
                    max_tokens=max_tokens,
                    think=think,
                    tools=raw_tools,
                    tool_choice=tool_choice,
                    temperature=temperature,
                    top_p=top_p,
                    stop=stop,
                    seed=int(seed) if seed is not None else None,
                    slot_id=lease.slot_id,
                    prompt_ids_override=pretok_ids,
                    is_interactive=priority.is_interactive,
                    cancel_check=_client_disconnected,
                    max_slot_age_s=plane.scheduler.max_slot_age_s,
                    top_k=top_k,
                    min_p=min_p,
                    repeat_penalty=repeat_penalty,
                    presence_penalty=presence_penalty,
                    reasoning_budget=reasoning_budget,
                    reasoning_effort=reasoning_effort,
                    **gen_kwargs,
                )

                if stream:
                    try:
                        first_item = next(gen, None)
                    except ValueError as exc:
                        gen.close()
                        _release_lease_once()
                        plane.flux.emit(
                            "request_done",
                            req_id=req_id,
                            priority=priority.label,
                            slot_id=lease.slot_id,
                            model=engine.alias,
                            finish_reason="invalid_request",
                            source=priority.source,
                        )
                        self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                        return
                    except TimeoutError as exc:
                        gen.close()
                        _release_lease_once()
                        plane.flux.emit(
                            "request_done",
                            req_id=req_id,
                            priority=priority.label,
                            slot_id=lease.slot_id,
                            model=engine.alias,
                            finish_reason="slot_max_age",
                            source=priority.source,
                        )
                        if not _client_disconnected():
                            self._send_json(504, {"error": {"message": str(exc), "type": "timeout_error"}})
                        return
                    except Exception as exc:
                        gen.close()
                        _release_lease_once()
                        plane.flux.emit(
                            "request_done",
                            req_id=req_id,
                            priority=priority.label,
                            slot_id=lease.slot_id,
                            model=engine.alias,
                            finish_reason="error",
                            source=priority.source,
                        )
                        self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                        return

                    if first_item is None and _client_disconnected():
                        gen.close()
                        _release_lease_once()
                        plane.flux.emit(
                            "request_done",
                            req_id=req_id,
                            priority=priority.label,
                            slot_id=lease.slot_id,
                            model=engine.alias,
                            finish_reason="client_disconnected",
                            source=priority.source,
                        )
                        return

                    ttft_ms: float | None = None
                    if first_item is not None:
                        ttft_ms = round((time.monotonic() - t_req_start) * 1000.0, 2)
                        plane.flux.emit(
                            "first_token",
                            req_id=req_id,
                            priority=priority.label,
                            slot_id=lease.slot_id,
                            ttft_ms=ttft_ms,
                            model=engine.alias,
                        )

                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("X-Awzeal-Engine", "bonsai-c")
                    self.send_header("X-Awzeal-Slot", str(lease.slot_id))
                    self.send_header("X-Awzeal-Priority", priority.label)
                    if shed_mode:
                        self.send_header("X-Awzeal-Shed", shed_mode)
                    self.end_headers()

                    started_in_think = bool(think and not getattr(engine, "_is_mistral3", False))
                    parser = _StreamToolParser(tools=active_tools, started_in_think=started_in_think)
                    tc_index = 0
                    last_np = last_ng = 0
                    last_td = 1e-6
                    last_sse_write = time.monotonic()
                    stream_reasoning_parts: list[str] = []
                    stream_content_parts: list[str] = []
                    stream_tool_calls: list[dict[str, Any]] = []

                    def _emit_delta(delta_obj: dict[str, Any]) -> None:
                        nonlocal last_sse_write
                        if is_raw_completion:
                            ev = {
                                "id": req_id,
                                "object": "text_completion",
                                "created": created,
                                "model": engine.alias,
                                "choices": [
                                    {
                                        "text": str(delta_obj.get("content") or ""),
                                        "index": 0,
                                        "logprobs": None,
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        else:
                            ev = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": engine.alias,
                                "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                            }
                        self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                        last_sse_write = time.monotonic()

                    def _emit_parser_events(evts: list[tuple[str, Any]]) -> None:
                        nonlocal tc_index
                        for kind, payload in evts:
                            if kind == "reasoning":
                                stream_reasoning_parts.append(payload)
                                _emit_delta({"reasoning_content": payload})
                            elif kind == "content":
                                stream_content_parts.append(payload)
                                _emit_delta({"content": payload})
                            elif kind == "tool_call":
                                stream_tool_calls.append(payload)
                                _emit_delta({"tool_calls": [{**payload, "index": tc_index}]})
                                plane.flux.emit(
                                    "tool_call",
                                    req_id=req_id,
                                    priority=priority.label,
                                    slot_id=lease.slot_id,
                                    tool_name=payload["function"]["name"],
                                    tool_index=tc_index,
                                    model=engine.alias,
                                )
                                tc_index += 1

                    disconnected = False
                    slot_timed_out = False
                    stream_runtime_error: str | None = None
                    try:
                        if not is_raw_completion:
                            _emit_delta({"role": "assistant"})

                        def _iter_items():
                            if first_item is not None:
                                yield first_item
                            yield from gen

                        for chunk, _np, _ng, _tp, _td in _iter_items():
                            last_np = _np
                            last_ng = _ng
                            last_td = _td
                            if is_raw_completion:
                                if chunk:
                                    stream_content_parts.append(chunk)
                                    _emit_delta({"content": chunk})
                                elif time.monotonic() - last_sse_write >= 2.0:
                                    self.wfile.write(b": keepalive\n\n")
                                    self.wfile.flush()
                                    last_sse_write = time.monotonic()
                            else:
                                evts = parser.feed(chunk)
                                if evts:
                                    _emit_parser_events(evts)
                                elif time.monotonic() - last_sse_write >= 2.0:
                                    self.wfile.write(b": keepalive\n\n")
                                    self.wfile.flush()
                                    last_sse_write = time.monotonic()
                        if _client_disconnected():
                            disconnected = True
                        elif not is_raw_completion:
                            _emit_parser_events(parser.finalize())
                    except TimeoutError:
                        if _client_disconnected():
                            disconnected = True
                        else:
                            slot_timed_out = True
                    except RuntimeError as exc:
                        stream_runtime_error = str(exc)
                        sys.stderr.write(f"[awzeal-serve] stream runtime error req={req_id}: {stream_runtime_error}\n")
                        sys.stderr.flush()
                    except (BrokenPipeError, ConnectionResetError, socket.timeout, OSError):
                        disconnected = True
                    finally:
                        try:
                            gen.close()
                        except Exception:
                            pass

                    decode_tps = round(last_ng / max(1e-6, last_td), 2) if last_ng > 0 else None
                    dropped_tc = int(getattr(parser, "dropped_tool_calls", 0) or 0)
                    if dropped_tc > 0:
                        sys.stderr.write(
                            f"[awzeal-serve] dropped {dropped_tc} unreadable tool call(s) in stream req={req_id}\n"
                        )
                        sys.stderr.flush()
                    if stream_runtime_error is not None:
                        finish_reason = "error"
                    elif slot_timed_out:
                        finish_reason = "slot_max_age"
                    elif disconnected:
                        finish_reason = "client_disconnected"
                    elif tc_index > 0:
                        finish_reason = "tool_calls"
                    elif dropped_tc > 0:
                        finish_reason = "tool_call_parse_error"
                    elif last_ng >= max_tokens and max_tokens > 0:
                        finish_reason = "length"
                    else:
                        finish_reason = "stop"

                    cached_tokens = (
                        engine.slot_last_reused_tokens(lease.slot_id)
                        if hasattr(engine, "slot_last_reused_tokens")
                        else 0
                    )
                    if (
                        not disconnected
                        and not slot_timed_out
                        and stream_runtime_error is None
                        and pretok_ids is not None
                        and pretok_gen_start is not None
                        and hasattr(engine, "slot_cached_tokens")
                        and hasattr(engine, "record_assistant_turn_replay")
                    ):
                        eval_toks = engine.slot_cached_tokens(lease.slot_id)
                        if len(eval_toks) > pretok_gen_start and eval_toks[: len(pretok_ids)] == pretok_ids:
                            engine.record_assistant_turn_replay(
                                prefix_ids=pretok_ids[:pretok_gen_start],
                                content="".join(stream_content_parts),
                                tool_calls=stream_tool_calls,
                                reasoning="".join(stream_reasoning_parts),
                                raw_turn_ids=eval_toks[pretok_gen_start:],
                            )
                    _release_pin_once()
                    _release_lease_once()
                    plane.scheduler.record_prefix_reuse(cached_tokens)
                    plane.telemetry.perf.record(
                        ttft_ms=ttft_ms,
                        decode_tps=decode_tps,
                        concurrent_at_start=lease.concurrent_at_start,
                    )
                    plane.flux.emit(
                        "request_done",
                        req_id=req_id,
                        priority=priority.label,
                        slot_id=lease.slot_id,
                        ttft_ms=ttft_ms,
                        decode_tps=decode_tps,
                        model=engine.alias,
                        prompt_tokens=last_np,
                        cached_tokens=cached_tokens,
                        completion_tokens=last_ng,
                        finish_reason=finish_reason,
                        tool_count=tc_index,
                        source=priority.source,
                        shed=shed_mode,
                    )
                    if disconnected:
                        return

                    if is_raw_completion:
                        done: dict[str, Any] = {
                            "id": req_id,
                            "object": "text_completion",
                            "created": created,
                            "model": engine.alias,
                            "choices": [{"text": "", "index": 0, "logprobs": None, "finish_reason": finish_reason}],
                        }
                    else:
                        done = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": engine.alias,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        }
                        if dropped_tc > 0:
                            done["tool_call_parse_errors"] = dropped_tc
                    if include_usage:
                        done["usage"] = {
                            "prompt_tokens": last_np,
                            "completion_tokens": last_ng,
                            "total_tokens": last_np + last_ng,
                            "prompt_tokens_details": {"cached_tokens": cached_tokens},
                        }
                    try:
                        self.wfile.write(f"data: {json.dumps(done)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout, OSError):
                        pass
                    return

                chunks: list[str] = []
                n_prompt = n_gen = 0
                t_prefill = t_dec = 1e-6
                ttft_ms = None
                try:
                    for chunk, n_prompt, n_gen, t_prefill, t_dec in gen:
                        if _client_disconnected():
                            break
                        if ttft_ms is None:
                            ttft_ms = round((time.monotonic() - t_req_start) * 1000.0, 2)
                            plane.flux.emit(
                                "first_token",
                                req_id=req_id,
                                priority=priority.label,
                                slot_id=lease.slot_id,
                                ttft_ms=ttft_ms,
                                model=engine.alias,
                            )
                        chunks.append(chunk)
                except ValueError as exc:
                    gen.close()
                    _release_lease_once()
                    plane.flux.emit(
                        "request_done",
                        req_id=req_id,
                        priority=priority.label,
                        slot_id=lease.slot_id,
                        model=engine.alias,
                        finish_reason="invalid_request",
                        source=priority.source,
                    )
                    self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                    return
                except TimeoutError as exc:
                    gen.close()
                    _release_lease_once()
                    plane.flux.emit(
                        "request_done",
                        req_id=req_id,
                        priority=priority.label,
                        slot_id=lease.slot_id,
                        model=engine.alias,
                        finish_reason="slot_max_age",
                        source=priority.source,
                    )
                    if not _client_disconnected():
                        self._send_json(504, {"error": {"message": str(exc), "type": "timeout_error"}})
                    return
                except Exception as exc:
                    gen.close()
                    _release_lease_once()
                    plane.flux.emit(
                        "request_done",
                        req_id=req_id,
                        priority=priority.label,
                        slot_id=lease.slot_id,
                        model=engine.alias,
                        finish_reason="error",
                        source=priority.source,
                    )
                    self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})
                    return
                finally:
                    gen.close()

                if _client_disconnected():
                    _release_lease_once()
                    plane.flux.emit(
                        "request_done",
                        req_id=req_id,
                        priority=priority.label,
                        slot_id=lease.slot_id,
                        ttft_ms=ttft_ms,
                        model=engine.alias,
                        prompt_tokens=n_prompt,
                        completion_tokens=n_gen,
                        finish_reason="client_disconnected",
                        source=priority.source,
                    )
                    return

                text = "".join(chunks)
                if is_raw_completion:
                    cleaned = text
                    reasoning_content = ""
                    tool_calls = []
                    msg = {"role": "assistant", "content": cleaned}
                    finish_reason = "length" if (n_gen >= max_tokens and max_tokens > 0) else "stop"
                else:
                    started_in_think = bool(think and not getattr(engine, "_is_mistral3", False))
                    reasoning_content, visible_text = _split_thinking(text, started_in_think=started_in_think)
                    dropped_tc = 0
                    if active_tools:
                        cleaned, tool_calls, dropped_tc = _parse_tool_calls_detailed(visible_text, tools=active_tools)
                    else:
                        cleaned, tool_calls = visible_text, []
                    if dropped_tc > 0:
                        sys.stderr.write(
                            f"[awzeal-serve] dropped {dropped_tc} unreadable tool call(s) in req={req_id}\n"
                        )
                        sys.stderr.flush()
                    if tool_calls:
                        msg: dict[str, Any] = {"role": "assistant", "content": cleaned or None, "tool_calls": tool_calls}
                        finish_reason = "tool_calls"
                        for idx, tc in enumerate(tool_calls):
                            plane.flux.emit(
                                "tool_call",
                                req_id=req_id,
                                priority=priority.label,
                                slot_id=lease.slot_id,
                                tool_name=tc["function"]["name"],
                                tool_index=idx,
                                model=engine.alias,
                            )
                    else:
                        msg = {"role": "assistant", "content": cleaned}
                        if dropped_tc > 0:
                            finish_reason = "tool_call_parse_error"
                        else:
                            finish_reason = "length" if (n_gen >= max_tokens and max_tokens > 0) else "stop"
                    if reasoning_content:
                        msg["reasoning_content"] = reasoning_content

                cached_tokens = (
                    engine.slot_last_reused_tokens(lease.slot_id)
                    if hasattr(engine, "slot_last_reused_tokens")
                    else 0
                )
                if (
                    pretok_ids is not None
                    and pretok_gen_start is not None
                    and hasattr(engine, "slot_cached_tokens")
                    and hasattr(engine, "record_assistant_turn_replay")
                ):
                    eval_toks = engine.slot_cached_tokens(lease.slot_id)
                    if len(eval_toks) > pretok_gen_start and eval_toks[: len(pretok_ids)] == pretok_ids:
                        engine.record_assistant_turn_replay(
                            prefix_ids=pretok_ids[:pretok_gen_start],
                            content=cleaned or "",
                            tool_calls=tool_calls,
                            reasoning=reasoning_content,
                            raw_turn_ids=eval_toks[pretok_gen_start:],
                        )
                # Release GPU slot & LoRA pin BEFORE socket write so a stalled/CLOSE_WAIT peer or fast follow-up probe never sees a still-pinned slot!
                _release_pin_once()
                _release_lease_once()
                plane.scheduler.record_prefix_reuse(cached_tokens)
                decode_tps = round(n_gen / max(1e-6, t_dec), 2) if n_gen > 0 else None
                plane.telemetry.perf.record(
                    ttft_ms=ttft_ms,
                    decode_tps=decode_tps,
                    concurrent_at_start=lease.concurrent_at_start,
                )
                plane.flux.emit(
                    "request_done",
                    req_id=req_id,
                    priority=priority.label,
                    slot_id=lease.slot_id,
                    ttft_ms=ttft_ms,
                    decode_tps=decode_tps,
                    model=engine.alias,
                    prompt_tokens=n_prompt,
                    cached_tokens=cached_tokens,
                    completion_tokens=n_gen,
                    finish_reason=finish_reason,
                    tool_count=len(tool_calls),
                    source=priority.source,
                    shed=shed_mode,
                )
                extra_hdrs = {
                    "X-Awzeal-Slot": str(lease.slot_id),
                    "X-Awzeal-Priority": priority.label,
                }
                if shed_mode:
                    extra_hdrs["X-Awzeal-Shed"] = shed_mode
                if is_raw_completion:
                    resp_body = {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": engine.alias,
                        "choices": [{
                            "text": cleaned,
                            "index": 0,
                            "logprobs": None,
                            "finish_reason": finish_reason,
                        }],
                        "usage": {
                            "prompt_tokens": n_prompt,
                            "completion_tokens": n_gen,
                            "total_tokens": n_prompt + n_gen,
                            "prompt_tokens_details": {"cached_tokens": cached_tokens},
                        },
                        "timings": {
                            "prompt_per_second": round(n_prompt / t_prefill, 2),
                            "predicted_per_second": round(n_gen / t_dec, 2),
                            "predicted_ms": round(t_dec * 1000, 1),
                        },
                    }
                else:
                    resp_body = {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": engine.alias,
                        "choices": [{
                            "index": 0,
                            "message": msg,
                            "finish_reason": finish_reason,
                        }],
                        "usage": {
                            "prompt_tokens": n_prompt,
                            "completion_tokens": n_gen,
                            "total_tokens": n_prompt + n_gen,
                            "prompt_tokens_details": {"cached_tokens": cached_tokens},
                        },
                        "timings": {
                            "prompt_per_second": round(n_prompt / t_prefill, 2),
                            "predicted_per_second": round(n_gen / t_dec, 2),
                            "predicted_ms": round(t_dec * 1000, 1),
                        },
                    }
                    if dropped_tc > 0:
                        resp_body["tool_call_parse_errors"] = dropped_tc
                self._send_json(
                    200,
                    resp_body,
                    extra_headers=extra_hdrs,
                )
            finally:
                _release_pin_once()
                _release_lease_once()

    return Handler


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="awzeal-serve OpenAI shadow server")
    ap.add_argument("--lib", default="/opt/awzeal/out-bonsai/libawzeal_bonsai.so")
    ap.add_argument("--model", required=True)
    ap.add_argument("--alias", default="", help="OpenAI model alias (default: GGUF filename stem)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8093)
    ap.add_argument(
        "--ctx",
        default=os.environ.get("AWZEAL_CTX", "auto"),
        help="Context window in tokens, or 'auto' (default) to size dynamically from free VRAM/RAM up to model n_ctx_train",
    )
    ap.add_argument(
        "--kv-quant",
        "--kv-cache",
        dest="kv_quant",
        default=os.environ.get("AWZEAL_KV_QUANT", "fp16"),
        choices=["fp16", "tq2", "auto"],
        help="AitherKVCache format (default: fp16 exact for full answer and tool-call accuracy; "
             "opt-in tq2 for 1.58-bit Hadamard TurboQuant low-VRAM mode, ~7.5x-7.8x smaller KV with accuracy/tool-call trade-off)",
    )
    ap.add_argument("--arena-mb", type=int, default=0, help="CPU arena size in MiB (0 = auto-size for ctx + KV cache)")
    ap.add_argument("--vram-headroom-gib", type=float, default=float(os.environ.get("AWZEAL_VRAM_HEADROOM_GIB", "0.75")), help="VRAM headroom in GiB reserved during --ctx auto sizing")
    ap.add_argument("--ram-headroom-gib", type=float, default=float(os.environ.get("AWZEAL_RAM_HEADROOM_GIB", "1.0")), help="RAM headroom in GiB reserved during CPU --ctx auto sizing")
    ap.add_argument("--threads", type=int, default=0, help="CPU worker threads (0 = auto-size to available CPU cores, avoiding oversubscription)")
    ap.add_argument("--cpu-only", action="store_true", default=False, help="Force CPU-only execution even if libawzeal_cuda is present alongside --lib")
    ap.add_argument("--slots", type=int, default=4, help="Number of AitherKVCache slots")
    ap.add_argument("--interactive-slots", type=int, default=None, help="Reserved interactive slot count (default: AWZEAL_INTERACTIVE_SLOTS or 1 when --slots >= 2)")
    ap.add_argument("--interactive-preempt", dest="interactive_preempt", action="store_true", default=None, help="Pause background GPU decode/prefill steps while interactive slots are active (env: AWZEAL_INTERACTIVE_PREEMPT, default ON when interactive_slots >= 1)")
    ap.add_argument("--no-interactive-preempt", dest="interactive_preempt", action="store_false", help="Disable interactive GPU-step preemption")
    ap.add_argument("--busy-no-think", dest="busy_no_think", action="store_true", default=None, help="Shed thinking (enable_thinking=False, reasoning_budget=0) on non-interactive requests under queue pressure instead of downgrading to a smaller model (env: AWZEAL_BUSY_NO_THINK, default ON)")
    ap.add_argument("--no-busy-no-think", dest="busy_no_think", action="store_false", help="Disable busy no-think shedding")
    ap.add_argument("--max-slot-age-s", type=float, default=None, help="Hard max age (seconds) a slot may remain held before reaping (env: AWZEAL_MAX_SLOT_AGE_S, default 600)")
    ap.add_argument("--queue-timeout-s", type=float, default=60.0, help="Max wait seconds in priority queue before overflow/503 (env: AWZEAL_QUEUE_TIMEOUT_S)")
    ap.add_argument("--busy-fallback-url", default="", help="Upstream OpenAI base URL for fast saturation overflow (env: AWZEAL_BUSY_FALLBACK_URL)")
    ap.add_argument("--busy-fallback-model", default="", help="Model ID for busy-fallback upstream (env: AWZEAL_BUSY_FALLBACK_MODEL)")
    ap.add_argument("--busy-wait-s", type=float, default=3.0, help="Seconds to wait before overflowing to --busy-fallback-url (env: AWZEAL_BUSY_WAIT_S)")
    ap.add_argument("--cascade-url", default="", help="Explicit cascade upstream OpenAI base URL, e.g. http://<upstream-host>:8124/v1 (env: AWZEAL_CASCADE_URL)")
    ap.add_argument("--cascade-model", default="", help="Explicit cascade upstream model ID, e.g. deepseek-v4-flash (env: AWZEAL_CASCADE_MODEL)")
    ap.add_argument("--draft-url", default="", help="Draft server URL (e.g. http://127.0.0.1:8098) for lossless speculative decoding")
    ap.add_argument("--draft-k", type=int, default=4, help="Draft lookahead tokens K for speculative decoding")
    ap.add_argument("--cuda-lib", default=None, help="Path to libawzeal_cuda.so to enable Blackwell/Ada CUDA hooks")
    ap.add_argument("--lora", action="append", default=[], help="Pre-Hadamard LoRA adapter GGUF (repeatable, up to 8): PATH or ALIAS=PATH")
    ap.add_argument("--lora-dir", default=os.environ.get("AWZEAL_LORA_DIR") or None, help="Confined directory for dynamic multi-tenant LoRA hot-swap (env: AWZEAL_LORA_DIR)")
    ap.add_argument("--lora-registry", default=os.environ.get("AWZEAL_LORA_REGISTRY") or None, help="JSON mapping lora_id -> path for dynamic LoRA hot-swap (env: AWZEAL_LORA_REGISTRY)")
    ap.add_argument("--lora-cache-slots", type=int, default=int(os.environ.get("AWZEAL_LORA_MAX_SLOTS", "8") or 8), help="Bounded LRU hardware LoRA cache slot count (1..8, default 8)")
    ap.add_argument("--lora-vram-budget-mb", type=int, default=int(os.environ.get("AWZEAL_LORA_VRAM_BUDGET_MB", "1024") or 1024), help="Max VRAM budget in MiB for cached LoRAs (0 = slot-cap only, default 1024)")
    ap.add_argument("--tenant-acl-file", default=os.environ.get("AWZEAL_TENANT_ACL_FILE") or None, help="JSON file defining per-tenant Bearer/SHA-256 tokens and allowed_loras ACLs (env: AWZEAL_TENANT_ACL_FILE)")
    ap.add_argument("--tenant-hmac-secret", default=os.environ.get("AWZEAL_TENANT_HMAC_SECRET") or None, help="HMAC-SHA256 secret for v1.<b64>.<sig> per-tenant tokens (env: AWZEAL_TENANT_HMAC_SECRET)")
    ap.add_argument("--trust-tenant-header", action="store_true", default=os.environ.get("AWZEAL_TRUST_TENANT_HEADER", "").strip().lower() in ("1", "true", "yes", "on"), help="Trust X-Tenant-Id / X-Allowed-Loras headers ONLY after validating gateway AWZEAL_API_TOKEN (env: AWZEAL_TRUST_TENANT_HEADER=1)")
    ap.add_argument("--molora-router", default=None, help="Token-Level MoLoRA per-layer router GGUF: PATH or ALIAS=PATH (requires --lora experts)")
    ap.add_argument("--molora-alias", default="aithercore/auto", help="Default OpenAI model alias for --molora-router when ALIAS= is omitted")
    ap.add_argument("--tokenizer-json", default=None, help="Optional HuggingFace tokenizer.json for exact Tekken/BPE pre-tokenization")
    ap.add_argument("--mmproj", default=None, help="Path to Qwen3-VL mmproj GGUF to enable native CUDA multimodal vision")
    ap.add_argument("--embed-model", default=os.environ.get("AWZEAL_EMBED_MODEL") or None, help="Optional path to aither-omni-embed Q8_0 GGUF for co-resident /v1/embeddings (omitted = Bonsai-2.5-27B untouched)")
    ap.add_argument("--embed-port", type=int, default=int(os.environ.get("AWZEAL_EMBED_PORT") or 0), help="Optional secondary HTTP port (e.g. 8229) for drop-in aither-code-embed-gguf compatibility")
    ap.add_argument("--embed-lib", default="/opt/awzeal/out-bonsai/libawzeal_embed.so", help="Path to libawzeal_embed.so for co-resident embed, surgical KV scoring, and ontology slab resolution")
    ap.add_argument("--whisper-lib", default=DEFAULT_WHISPER_LIB, help="Path to libawzeal_whisper.so for Plane 1 CUDA Whisper STT")
    ap.add_argument("--whisper-model", default=os.environ.get("AWZEAL_WHISPER_MODEL") or None, help="Optional path to Whisper GGML/GGUF weights for /v1/audio/transcriptions (env: AWZEAL_WHISPER_MODEL)")
    ap.add_argument("--phoneme-lib", default=DEFAULT_PHONEME_LIB, help="Path to libawzeal_phoneme.so for Plane 1 CUDA Phoneme Ear QA")
    ap.add_argument("--phoneme-model", default=os.environ.get("AWZEAL_PHONEME_MODEL") or None, help="Optional path to wav2vec2 espeak GGUF weights for /v1/audio/phonemes/* (env: AWZEAL_PHONEME_MODEL)")
    ap.add_argument("--phoneme-vocab", default=os.environ.get("AWZEAL_PHONEME_VOCAB") or None, help="Optional path to wav2vec2 espeak vocab.json (env: AWZEAL_PHONEME_VOCAB)")
    ap.add_argument("--voice-lexicon", default=os.environ.get("AWZEAL_VOICE_LEXICON") or None, help="Optional path to voice_lexicon.yaml for /v1/audio/phonemes/verify (env: AWZEAL_VOICE_LEXICON)")
    _default_phoneme_resident = os.environ.get("AWZEAL_PHONEME_RESIDENT", "0").strip().lower() in ("1", "true", "yes", "on")
    ap.add_argument("--phoneme-resident", dest="phoneme_resident", action="store_true", default=_default_phoneme_resident, help="Keep Phoneme Ear resident in VRAM instead of on-demand load + idle eviction (env: AWZEAL_PHONEME_RESIDENT=1)")
    ap.add_argument("--no-phoneme-resident", dest="phoneme_resident", action="store_false", help="Use on-demand load + idle VRAM eviction for Phoneme Ear (default)")
    ap.add_argument("--kokoro-lib", default=DEFAULT_KOKORO_LIB, help="Path to libawzeal_kokoro.so for Plane 1 TRT Kokoro-82M TTS")
    ap.add_argument("--kokoro-plan", default=os.environ.get("AWZEAL_KOKORO_PLAN") or None, help="Optional path to Kokoro TensorRT .plan for /v1/audio/speech (env: AWZEAL_KOKORO_PLAN)")
    ap.add_argument("--kokoro-voices", default=os.environ.get("AWZEAL_KOKORO_VOICES") or None, help="Optional path to Kokoro voices-v1.0.bin bank (env: AWZEAL_KOKORO_VOICES)")
    _default_kokoro_resident = os.environ.get("AWZEAL_KOKORO_RESIDENT", "0").strip().lower() in ("1", "true", "yes", "on")
    ap.add_argument("--kokoro-resident", dest="kokoro_resident", action="store_true", default=_default_kokoro_resident, help="Keep Kokoro TRT engine resident in VRAM instead of on-demand load + idle eviction (env: AWZEAL_KOKORO_RESIDENT=1)")
    ap.add_argument("--no-kokoro-resident", dest="kokoro_resident", action="store_false", help="Use on-demand load + idle VRAM eviction for Kokoro TTS (default)")
    ap.add_argument("--chatterbox-t3-lib", default=DEFAULT_CHATTERBOX_T3_LIB, help="Path to libawzeal_chatterbox_t3.so for Plane 1 CUDA Chatterbox-Turbo T3")
    ap.add_argument("--chatterbox-s3gen-lib", default=DEFAULT_CHATTERBOX_S3GEN_LIB, help="Path to libawzeal_chatterbox_s3gen.so for Plane 1 TRT Chatterbox-Turbo S3Gen")
    ap.add_argument("--chatterbox-t3-model", default=os.environ.get("AWZEAL_CHATTERBOX_T3_MODEL") or None, help="Optional path to Chatterbox-Turbo T3 GGUF weights (env: AWZEAL_CHATTERBOX_T3_MODEL)")
    ap.add_argument("--chatterbox-s3gen-plan", default=os.environ.get("AWZEAL_CHATTERBOX_S3GEN_PLAN") or None, help="Optional path to Chatterbox-Turbo S3Gen TRT .plan (env: AWZEAL_CHATTERBOX_S3GEN_PLAN)")
    ap.add_argument("--chatterbox-voices-dir", default=os.environ.get("AWZEAL_CHATTERBOX_VOICES_DIR") or None, help="Optional directory of Chatterbox voice .npz conditioning files (env: AWZEAL_CHATTERBOX_VOICES_DIR)")
    ap.add_argument("--chatterbox-tokenizer-dir", default=os.environ.get("AWZEAL_CHATTERBOX_TOKENIZER_DIR") or None, help="Optional directory with Chatterbox BPE vocab.json/merges.txt (env: AWZEAL_CHATTERBOX_TOKENIZER_DIR)")
    _default_chatterbox_resident = os.environ.get("AWZEAL_CHATTERBOX_RESIDENT", "0").strip().lower() in ("1", "true", "yes", "on")
    ap.add_argument("--chatterbox-resident", dest="chatterbox_resident", action="store_true", default=_default_chatterbox_resident, help="Keep Chatterbox-Turbo resident in VRAM instead of on-demand load + idle eviction (env: AWZEAL_CHATTERBOX_RESIDENT=1)")
    ap.add_argument("--no-chatterbox-resident", dest="chatterbox_resident", action="store_false", help="Use on-demand load + idle VRAM eviction for Chatterbox-Turbo TTS (default)")
    ap.add_argument("--sana-lib", default=DEFAULT_SANA_LIB, help="Path to libawzeal_sana.so for Plane 1 CUDA/TRT SANA-Sprint image generation")
    ap.add_argument("--sana-plan", default=os.environ.get("AWZEAL_SANA_PLAN") or None, help="Optional path to SANA-Sprint AWSA TRT .plan for /v1/images/generations (env: AWZEAL_SANA_PLAN)")
    ap.add_argument("--sana-text-enc-plan", default=os.environ.get("AWZEAL_SANA_TEXT_ENC_PLAN") or None, help="Optional path to standalone Gemma-2-2B TRT text_enc.plan for live arbitrary prompts (env: AWZEAL_SANA_TEXT_ENC_PLAN)")
    _default_sana_on_demand = os.environ.get("AWZEAL_SANA_ON_DEMAND", "1").strip().lower() not in ("0", "false", "no", "off")
    ap.add_argument("--sana-on-demand", dest="sana_on_demand", action="store_true", default=_default_sana_on_demand, help="Lazy-load SANA TRT .plan on demand and release VRAM when idle (default ON)")
    ap.add_argument("--no-sana-on-demand", dest="sana_on_demand", action="store_false", help="Keep SANA TRT .plan resident in VRAM")
    ap.add_argument("--acestep-lib", default=DEFAULT_ACESTEP_LIB, help="Path to libawzeal_acestep.so for Plane 1 CUDA/TRT ACE-Step-1.5 music generation")
    ap.add_argument("--acestep-plan", default=os.environ.get("AWZEAL_ACESTEP_PLAN") or None, help="Optional path to ACE-Step-1.5 AWAC TRT .plan for /v1/audio/music (env: AWZEAL_ACESTEP_PLAN)")
    _default_acestep_on_demand = os.environ.get("AWZEAL_ACESTEP_ON_DEMAND", "1").strip().lower() not in ("0", "false", "no", "off")
    ap.add_argument("--acestep-on-demand", dest="acestep_on_demand", action="store_true", default=_default_acestep_on_demand, help="Lazy-load ACE-Step TRT .plan on demand and release VRAM when idle (default ON)")
    ap.add_argument("--no-acestep-on-demand", dest="acestep_on_demand", action="store_false", help="Keep ACE-Step TRT .plan resident in VRAM")
    try:
        _default_audio_idle = float(os.environ.get("AWZEAL_AUDIO_IDLE_UNLOAD_S", "300.0") or 300.0)
    except ValueError:
        _default_audio_idle = 300.0
    ap.add_argument("--audio-idle-unload-s", type=float, default=_default_audio_idle, help="Idle seconds before evicting Whisper/Phoneme/TTS weights from VRAM (default 300.0)")
    _default_bc_prewarm = os.environ.get("AWZEAL_BACKCHANNEL_PREWARM", "1").strip().lower() not in ("0", "false", "no", "off")
    ap.add_argument("--backchannel-prewarm", dest="backchannel_prewarm", action="store_true", default=_default_bc_prewarm, help="Auto-prewarm BackchannelBank on startup so cached_clips > 0 after restart (env: AWZEAL_BACKCHANNEL_PREWARM, default ON)")
    ap.add_argument("--no-backchannel-prewarm", dest="backchannel_prewarm", action="store_false", help="Disable startup BackchannelBank auto-prewarm")
    ap.add_argument("--backchannel-prewarm-voices", default=os.environ.get("AWZEAL_BACKCHANNEL_PREWARM_VOICES", ""), help="Comma-separated voices to prewarm in BackchannelBank on startup (default: auto-select chatterbox:aither or kokoro:af_heart)")
    ap.add_argument("--ontology-slab-dir", default=DEFAULT_SLAB_DIR, help="Read-only directory of Ed25519-signed <tenant>.ont.bin ontology slabs")
    ap.add_argument("--ontology-pubkey", default=os.environ.get("AWZEAL_ONTOLOGY_PUBKEY", ""), help="Optional 64-hex pinned Ed25519 pubkey for fail-closed .ont.bin verification")
    ap.add_argument("--extra-aliases", default="", help="Comma-separated additional model IDs advertised in /v1/models")
    ap.add_argument("--compat-aliases", default="", help="Comma-separated silent inbound backward-compat model aliases (accepted on requests, never advertised in /v1/models)")
    ap.add_argument("--edits-dir", default="/var/lib/awzeal/edits", help="Directory for persistent training-free hidden-state Edit Layer records")
    ap.add_argument("--world-model-dir", default="/var/lib/awzeal/worldmodel", help="Directory for persistent World Model Engram tables + AgentConditionedDynamics weights")
    ap.add_argument("--gpu-permille", type=int, default=1000, help="Fraction of matmul rows offloaded to GPU (0-1000)")
    ap.add_argument("--no-auth", action="store_true", help="Disable auto-generated Bearer auth on non-loopback binds (e.g., local Docker -p 127.0.0.1:8000:8000)")
    ap.add_argument("--self-test", action="store_true", help="Run live HTTP + SSE self-test and exit")
    return ap


def _init_audio_engines(eng: Any, a: argparse.Namespace) -> None:
    """Attach optional Plane 1 Whisper STT, Phoneme Ear, Kokoro TRT, and Chatterbox CUDA engines gracefully."""
    eng._whisper_engine = None
    eng._phoneme_engine = None
    eng._kokoro_engine = None
    eng._chatterbox_engine = None
    idle_s = max(0.0, float(getattr(a, "audio_idle_unload_s", 300.0) or 0.0))

    whisper_model = getattr(a, "whisper_model", None)
    whisper_lib = getattr(a, "whisper_lib", DEFAULT_WHISPER_LIB)
    if whisper_model:
        if not os.path.isfile(whisper_model):
            print(f"[awzeal-serve] WARN --whisper-model not found ({whisper_model}); Whisper STT disabled", flush=True)
        elif not os.path.exists(whisper_lib):
            print(f"[awzeal-serve] WARN --whisper-lib not found ({whisper_lib}); Whisper STT disabled", flush=True)
        else:
            try:
                from awzeal_audio_engine import AwzealAudioEngine
                eng._whisper_engine = AwzealAudioEngine(
                    lib_path=whisper_lib,
                    model_path=whisper_model,
                    idle_evict_s=idle_s,
                )
                print(f"[awzeal-serve] WHISPER STT READY (on-demand) {eng._whisper_engine.status()}", flush=True)
            except Exception as exc:
                print(f"[awzeal-serve] WARN failed initializing Whisper STT: {exc}", flush=True)
                eng._whisper_engine = None

    phoneme_model = getattr(a, "phoneme_model", None)
    phoneme_lib = getattr(a, "phoneme_lib", DEFAULT_PHONEME_LIB)
    phoneme_vocab = getattr(a, "phoneme_vocab", None)
    voice_lexicon = getattr(a, "voice_lexicon", None)
    phoneme_resident = bool(getattr(a, "phoneme_resident", False))
    if phoneme_model:
        if not os.path.isfile(phoneme_model):
            print(f"[awzeal-serve] WARN --phoneme-model not found ({phoneme_model}); Phoneme Ear disabled", flush=True)
        elif not os.path.exists(phoneme_lib):
            print(f"[awzeal-serve] WARN --phoneme-lib not found ({phoneme_lib}); Phoneme Ear disabled", flush=True)
        else:
            if not phoneme_vocab:
                sibling = Path(phoneme_model).parent / "vocab.json"
                if sibling.is_file():
                    phoneme_vocab = str(sibling)
            try:
                from awzeal_phoneme_engine import PhonemeEngine
                eng._phoneme_engine = PhonemeEngine(
                    lib_path=phoneme_lib,
                    model_path=phoneme_model,
                    vocab_path=phoneme_vocab,
                    lexicon_path=voice_lexicon,
                    idle_unload_s=idle_s,
                    resident=phoneme_resident,
                )
                if phoneme_resident and not getattr(eng._phoneme_engine, "loaded", False) and hasattr(eng._phoneme_engine, "load"):
                    eng._phoneme_engine.load()
                print(f"[awzeal-serve] PHONEME EAR READY (resident={phoneme_resident}) {eng._phoneme_engine.status()}", flush=True)
            except Exception as exc:
                print(f"[awzeal-serve] WARN failed initializing Phoneme Ear: {exc}", flush=True)
                eng._phoneme_engine = None

    kokoro_plan = getattr(a, "kokoro_plan", None)
    kokoro_lib = getattr(a, "kokoro_lib", DEFAULT_KOKORO_LIB)
    kokoro_voices = getattr(a, "kokoro_voices", None)
    kokoro_resident = bool(getattr(a, "kokoro_resident", False))
    if kokoro_plan:
        if not os.path.isfile(kokoro_plan):
            print(f"[awzeal-serve] WARN --kokoro-plan not found ({kokoro_plan}); Kokoro TTS disabled", flush=True)
        elif not os.path.exists(kokoro_lib):
            print(f"[awzeal-serve] WARN --kokoro-lib not found ({kokoro_lib}); Kokoro TTS disabled", flush=True)
        else:
            if not kokoro_voices:
                sibling = Path(kokoro_plan).parent / "voices-v1.0.bin"
                if sibling.is_file():
                    kokoro_voices = str(sibling)
            if not kokoro_voices or not os.path.isfile(kokoro_voices):
                print(f"[awzeal-serve] WARN --kokoro-voices not found ({kokoro_voices}); Kokoro TTS disabled", flush=True)
            else:
                try:
                    from awzeal_kokoro_engine import KokoroEngine
                    eng._kokoro_engine = KokoroEngine(
                        lib_path=kokoro_lib,
                        plan_path=kokoro_plan,
                        voices_path=kokoro_voices,
                        lexicon_path=voice_lexicon,
                        idle_unload_s=idle_s,
                        resident=kokoro_resident,
                    )
                    if kokoro_resident and not getattr(eng._kokoro_engine, "loaded", False) and hasattr(eng._kokoro_engine, "load"):
                        eng._kokoro_engine.load()
                    print(f"[awzeal-serve] KOKORO TTS READY (resident={kokoro_resident}) {eng._kokoro_engine.status()}", flush=True)
                except Exception as exc:
                    print(f"[awzeal-serve] WARN failed initializing Kokoro TTS: {exc}", flush=True)
                    eng._kokoro_engine = None

    cb_t3_model = getattr(a, "chatterbox_t3_model", None)
    cb_s3gen_plan = getattr(a, "chatterbox_s3gen_plan", None)
    cb_t3_lib = getattr(a, "chatterbox_t3_lib", DEFAULT_CHATTERBOX_T3_LIB)
    cb_s3gen_lib = getattr(a, "chatterbox_s3gen_lib", DEFAULT_CHATTERBOX_S3GEN_LIB)
    cb_voices_dir = getattr(a, "chatterbox_voices_dir", None)
    cb_tok_dir = getattr(a, "chatterbox_tokenizer_dir", None)
    cb_resident = bool(getattr(a, "chatterbox_resident", False))
    if cb_t3_model or cb_s3gen_plan:
        if cb_t3_model and not cb_s3gen_plan:
            cand_plan = Path(cb_t3_model).parent / "s3gen-meanflow-sm120.plan"
            if cand_plan.is_file():
                cb_s3gen_plan = str(cand_plan)
        if cb_t3_model and not cb_voices_dir:
            cand_voices = Path(cb_t3_model).parent / "voices"
            if cand_voices.is_dir():
                cb_voices_dir = str(cand_voices)
        if cb_t3_model and not cb_tok_dir:
            for sub in ("tokenizer", "raw", "."):
                cand_tok = Path(cb_t3_model).parent / sub
                if (cand_tok / "vocab.json").is_file():
                    cb_tok_dir = str(cand_tok)
                    break
        if not cb_t3_model or not os.path.isfile(cb_t3_model):
            print(f"[awzeal-serve] WARN --chatterbox-t3-model not found ({cb_t3_model}); Chatterbox TTS disabled", flush=True)
        elif not cb_s3gen_plan or not os.path.isfile(cb_s3gen_plan):
            print(f"[awzeal-serve] WARN --chatterbox-s3gen-plan not found ({cb_s3gen_plan}); Chatterbox TTS disabled", flush=True)
        elif not os.path.exists(cb_t3_lib):
            print(f"[awzeal-serve] WARN --chatterbox-t3-lib not found ({cb_t3_lib}); Chatterbox TTS disabled", flush=True)
        elif not os.path.exists(cb_s3gen_lib):
            print(f"[awzeal-serve] WARN --chatterbox-s3gen-lib not found ({cb_s3gen_lib}); Chatterbox TTS disabled", flush=True)
        elif not cb_voices_dir or not os.path.isdir(cb_voices_dir):
            print(f"[awzeal-serve] WARN --chatterbox-voices-dir not found ({cb_voices_dir}); Chatterbox TTS disabled", flush=True)
        elif not cb_tok_dir or not os.path.isdir(cb_tok_dir):
            print(f"[awzeal-serve] WARN --chatterbox-tokenizer-dir not found ({cb_tok_dir}); Chatterbox TTS disabled", flush=True)
        else:
            try:
                from awzeal_chatterbox_engine import ChatterboxEngine
                eng._chatterbox_engine = ChatterboxEngine(
                    t3_lib=cb_t3_lib,
                    s3gen_lib=cb_s3gen_lib,
                    t3_model=cb_t3_model,
                    s3gen_plan=cb_s3gen_plan,
                    voices_dir=cb_voices_dir,
                    tokenizer_dir=cb_tok_dir,
                    lexicon_path=voice_lexicon,
                    idle_unload_s=idle_s,
                    resident=cb_resident,
                )
                if cb_resident and not getattr(eng._chatterbox_engine, "loaded", False) and hasattr(eng._chatterbox_engine, "load"):
                    eng._chatterbox_engine.load()
                print(f"[awzeal-serve] CHATTERBOX TTS READY (resident={cb_resident}) {eng._chatterbox_engine.status()}", flush=True)
            except Exception as exc:
                print(f"[awzeal-serve] WARN failed initializing Chatterbox TTS: {exc}", flush=True)
                eng._chatterbox_engine = None

    eng._sana_engine = None
    sana_plan = getattr(a, "sana_plan", None)
    sana_text_enc_plan = getattr(a, "sana_text_enc_plan", None)
    sana_lib = getattr(a, "sana_lib", DEFAULT_SANA_LIB)
    sana_on_demand = bool(getattr(a, "sana_on_demand", True))
    if sana_plan:
        if not os.path.isfile(sana_plan):
            print(f"[awzeal-serve] WARN --sana-plan not found ({sana_plan}); SANA image gen disabled", flush=True)
        elif not os.path.exists(sana_lib):
            print(f"[awzeal-serve] WARN --sana-lib not found ({sana_lib}); SANA image gen disabled", flush=True)
        else:
            try:
                from awzeal_sana_engine import AwzealSanaEngine
                eng._sana_engine = AwzealSanaEngine(
                    plan_path=sana_plan,
                    lib_path=sana_lib,
                    on_demand=sana_on_demand,
                    idle_unload_s=idle_s,
                    text_enc_plan_path=sana_text_enc_plan,
                )
                print(f"[awzeal-serve] SANA IMAGE READY (on_demand={sana_on_demand}) {eng._sana_engine.status()}", flush=True)
            except Exception as exc:
                print(f"[awzeal-serve] WARN failed initializing SANA image engine: {exc}", flush=True)
                eng._sana_engine = None

    eng._acestep_engine = None
    acestep_plan = getattr(a, "acestep_plan", None)
    acestep_lib = getattr(a, "acestep_lib", DEFAULT_ACESTEP_LIB)
    acestep_on_demand = bool(getattr(a, "acestep_on_demand", True))
    if acestep_plan:
        if not os.path.isfile(acestep_plan):
            print(f"[awzeal-serve] WARN --acestep-plan not found ({acestep_plan}); ACE-Step music gen disabled", flush=True)
        elif not os.path.exists(acestep_lib):
            print(f"[awzeal-serve] WARN --acestep-lib not found ({acestep_lib}); ACE-Step music gen disabled", flush=True)
        else:
            try:
                from awzeal_acestep_engine import AwzealAceStepEngine
                eng._acestep_engine = AwzealAceStepEngine(
                    plan_path=acestep_plan,
                    lib_path=acestep_lib,
                    on_demand=acestep_on_demand,
                )
                print(f"[awzeal-serve] ACESTEP MUSIC READY (on_demand={acestep_on_demand}) {eng._acestep_engine.status()}", flush=True)
            except Exception as exc:
                print(f"[awzeal-serve] WARN failed initializing ACE-Step music engine: {exc}", flush=True)
                eng._acestep_engine = None

    eng._plane1_registry = None
    try:
        from awzeal_plane1_registry import Plane1Registry
        eng._plane1_registry = Plane1Registry(
            sana_engine=eng._sana_engine,
            acestep_engine=eng._acestep_engine,
            idle_unload_s=idle_s,
        )
        p1_st = eng._plane1_registry.status()
        print(
            f"[awzeal-serve] PLANE1 REGISTRY READY (so={p1_st['so_present_count']}/{p1_st['cartridge_count']}, "
            f"plans={p1_st['plan_present_count']}/{p1_st['cartridge_count']}, vram={p1_st['total_vram_mib']} MiB)",
            flush=True,
        )
    except Exception as exc:
        print(f"[awzeal-serve] WARN failed initializing Plane-1 registry: {exc}", flush=True)
        eng._plane1_registry = None


def _prewarm_backchannel_bank(
    eng: Any,
    plane: Any = None,
    *,
    voices: list[str] | tuple[str, ...] | None = None,
    kinds: tuple[str, ...] = ("ack", "action"),
    speed: float = 1.0,
    bank: Any = None,
    async_bg: bool = True,
) -> Any:
    """Auto-prewarm the process-wide BackchannelBank on startup so cached_clips > 0 after restart.

    Runs in a daemon background thread by default (async_bg=True) using EMBED_LANE_P1 so
    server readiness and interactive P0 audio requests are never blocked. When async_bg=False,
    runs synchronously and returns the number of clips warmed.
    """
    k_eng = getattr(eng, "_kokoro_engine", None)
    c_eng = getattr(eng, "_chatterbox_engine", None)
    has_cb = _chatterbox_engine_available(c_eng)
    has_ko = _kokoro_engine_available(k_eng)
    if not (has_cb or has_ko):
        return None if async_bg else 0

    explicit_voices = [str(v).strip() for v in (voices or ()) if str(v).strip()]
    if explicit_voices:
        target_voices = explicit_voices
    elif has_cb:
        target_voices = ["chatterbox:aither"]
    else:
        target_voices = ["kokoro:af_heart"]

    if bank is None:
        from awzeal_duplex import _GLOBAL_BACKCHANNEL_BANK
        target_bank = _GLOBAL_BACKCHANNEL_BANK
    else:
        target_bank = bank

    def _startup_tts_dispatch(
        text_in: str,
        *,
        voice: str = "chatterbox:aither",
        ear_qa: str = "off",
        max_rerolls: int = 0,
        return_phonemes: bool = False,
        speed: float = 1.0,
    ) -> dict[str, Any]:
        route_backend, voice_id = _resolve_tts_route("", voice, k_eng, c_eng)
        if route_backend == "kokoro":
            tts_eng = k_eng
            if not _kokoro_engine_available(tts_eng):
                return {"ok": False, "error": "Kokoro TTS not configured"}
        else:
            tts_eng = c_eng
            if not _chatterbox_engine_available(tts_eng):
                return {"ok": False, "error": "Chatterbox TTS not configured"}

        audio_sched = getattr(plane, "audio_scheduler", None) if plane is not None else None
        if audio_sched is not None:
            ok, _wait_ms = audio_sched.acquire(EMBED_LANE_P1)
            if not ok:
                return {"ok": False, "error": "audio microscheduler queue timeout"}
        try:
            return _call_tts_synthesize(
                tts_eng,
                text_in,
                voice=voice_id,
                speed=speed,
                phoneme_engine=None,
                ear_qa="off",
                max_rerolls=0,
                return_phonemes=False,
            )
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        finally:
            if audio_sched is not None:
                audio_sched.release()

    def _run_warm() -> int:
        t0 = time.monotonic()
        total = 0
        tried: list[str] = []
        for v in target_voices:
            tried.append(v)
            try:
                total += int(target_bank.warm(_startup_tts_dispatch, voice=v, speed=speed, kinds=kinds) or 0)
            except Exception as exc:
                print(f"[awzeal-serve] WARN backchannel prewarm failed for voice={v}: {exc}", flush=True)
        # If auto-selected Chatterbox voice produced 0 clips and Kokoro is available, fall back so cached_clips > 0.
        if total == 0 and not explicit_voices and has_ko and "kokoro:af_heart" not in tried:
            tried.append("kokoro:af_heart")
            try:
                total += int(target_bank.warm(_startup_tts_dispatch, voice="kokoro:af_heart", speed=speed, kinds=kinds) or 0)
            except Exception as exc:
                print(f"[awzeal-serve] WARN backchannel prewarm fallback failed for kokoro:af_heart: {exc}", flush=True)
        st = target_bank.status()
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
        print(
            f"[awzeal-serve] BACKCHANNEL BANK PREWARMED voices={tried} warmed={total} "
            f"cached_clips={st.get('cached_clips', 0)} elapsed_ms={elapsed_ms}",
            flush=True,
        )
        return total

    if not async_bg:
        return _run_warm()

    th = threading.Thread(target=_run_warm, daemon=True, name="awzeal-bc-prewarm")
    th.start()
    return th


def main() -> int:
    ap = build_arg_parser()
    a = ap.parse_args()
    a.alias = default_model_alias(a.model, a.alias)
    if not a.threads or int(a.threads) <= 0:
        a.threads = default_cpu_threads()
    if not a.cuda_lib and not getattr(a, "cpu_only", False):
        auto_cuda = auto_discover_cuda_lib(a.lib)
        if auto_cuda:
            a.cuda_lib = auto_cuda
    register_windows_dll_dirs(a.lib, a.cuda_lib)

    lora_hotswap_enabled = bool(
        getattr(a, "lora", None)
        or getattr(a, "lora_dir", None)
        or getattr(a, "lora_registry", None)
        or getattr(a, "tenant_acl_file", None)
        or getattr(a, "tenant_hmac_secret", None)
        or getattr(a, "trust_tenant_header", False)
        or os.environ.get("AWZEAL_TENANT_ACL_FILE", "").strip()
        or os.environ.get("AWZEAL_TENANT_ACLS_JSON", "").strip()
        or os.environ.get("AWZEAL_LORA_DIR", "").strip()
        or os.environ.get("AWZEAL_LORA_REGISTRY", "").strip()
    )
    eng = AwzealBonsaiEngine(
        a.lib,
        a.model,
        a.alias,
        ctx=a.ctx,
        arena_mb=a.arena_mb,
        threads=a.threads,
        cuda_lib_path=a.cuda_lib,
        kv_quant=a.kv_quant,
        slots=a.slots,
        vram_headroom_gib=a.vram_headroom_gib,
        ram_headroom_gib=a.ram_headroom_gib,
        lora_vram_budget_mb=(a.lora_vram_budget_mb if lora_hotswap_enabled else 0),
    )
    eng.configure_lora_cache(
        max_slots=a.lora_cache_slots,
        vram_budget_mb=a.lora_vram_budget_mb,
        lora_dir=a.lora_dir,
    )
    eng.num_slots = max(1, a.slots)
    eng.draft_url = a.draft_url
    eng.draft_k = max(1, min(16, a.draft_k))
    eng.extra_aliases = [x.strip() for x in a.extra_aliases.split(",") if x.strip()]
    eng.compat_aliases = [x.strip() for x in a.compat_aliases.split(",") if x.strip()]
    eng._edit_bank = EditBank(a.edits_dir)
    eng._world_model = WorldModelEngine(a.world_model_dir)
    eng._embed_engine = OmniEmbedEngine(
        lib_path=a.embed_lib,
        slab_dir=a.ontology_slab_dir,
        expected_pubkey_hex=a.ontology_pubkey or None,
    ) if os.path.exists(a.embed_lib) else None
    if eng._embed_engine is not None:
        print(f"[awzeal-serve] EMBED LIB READY path={a.embed_lib} slab_dir={a.ontology_slab_dir}", flush=True)
    eng._slot_meta = {i: {"id": i, "state": "idle", "filename": None, "bytes": 0} for i in range(eng.num_slots)}
    if a.cuda_lib:
        eng.attach_cuda(a.cuda_lib, gpu_permille=a.gpu_permille, kv_quant=a.kv_quant, slots=a.slots)
        print(
            f"[awzeal-serve] CUDA ATTACHED gpu_permille={a.gpu_permille} ctx={eng.ctx:,} "
            f"kv={eng.kv_quant} ({eng.kv_bytes_per_token} B/tok, slots={eng.num_slots})",
            flush=True,
        )
        if eng._world_model.load_from_dir(eng._cuda_lib, eng._lock):
            print(f"[awzeal-serve] WORLD MODEL LOADED {eng._world_model.status()}", flush=True)
    for lora_spec in getattr(a, "lora", None) or []:
        try:
            lad = eng.attach_lora(lora_spec)
        except ImportError as exc:
            sys.stderr.write(f"[awzeal-serve] error: {exc}\n")
            sys.stderr.flush()
            sys.exit(2)
        print(
            f"[awzeal-serve] LORA ATTACHED id={lad['id']} alias={lad['alias']} rank={lad['rank']} "
            f"alpha={lad['alpha']} tensors={lad['n_tensors']} vram_mib={lad['vram_bytes'] / (1024 * 1024):.1f}",
            flush=True,
        )
    if getattr(a, "molora_router", None):
        mr = eng.attach_molora_router(a.molora_router, default_alias=getattr(a, "molora_alias", "aithercore/auto"))
        print(
            f"[awzeal-serve] MOLORA ROUTER ATTACHED alias={mr['alias']} experts={mr['expert_aliases']} "
            f"base_slot={mr['has_base_slot']} top_k={mr['top_k']} layers={mr['n_layers']} "
            f"vram_mib={mr['vram_bytes'] / (1024 * 1024):.2f}",
            flush=True,
        )
    if getattr(a, "tokenizer_json", None):
        eng.attach_tokenizer_json(a.tokenizer_json)
        print(f"[awzeal-serve] HF TOKENIZER ATTACHED path={a.tokenizer_json}", flush=True)
    if a.mmproj:
        eng.attach_mmproj(a.mmproj)
        print(f"[awzeal-serve] MMPROJ ATTACHED path={a.mmproj} patch={eng.mm_patch} merge={eng.mm_merge} proj_dim={eng.mm_proj_dim}", flush=True)
    if a.embed_model and eng._embed_engine is not None:
        est = eng._embed_engine.load_model(a.embed_model, q8_resident=1)
        print(f"[awzeal-serve] OMNI-EMBED LOADED {est}", flush=True)
    _init_audio_engines(eng, a)
    plane = AwzealControlPlane(
        eng,
        interactive_slots=a.interactive_slots,
        queue_timeout_s=a.queue_timeout_s,
        busy_fallback_url=a.busy_fallback_url,
        busy_fallback_model=a.busy_fallback_model,
        busy_wait_s=a.busy_wait_s,
        cascade_url=a.cascade_url,
        cascade_model=a.cascade_model,
        interactive_preempt=a.interactive_preempt,
        max_slot_age_s=a.max_slot_age_s,
        busy_no_think=a.busy_no_think,
    )
    if getattr(eng, "_chatterbox_engine", None) is not None:
        eng._chatterbox_engine._vram_free_mb_fn = lambda: plane.telemetry._nvml.read().get("vram_free_mb")
    if getattr(a, "backchannel_prewarm", True) and not a.self_test:
        bc_voices = [v.strip() for v in str(getattr(a, "backchannel_prewarm_voices", "") or "").split(",") if v.strip()]
        _prewarm_backchannel_bank(eng, plane, voices=bc_voices or None, async_bg=True)
    print(
        f"[awzeal-serve] READY http://{a.host}:{a.port} model={eng.alias} gguf={Path(a.model).name} "
        f"ctx={eng.ctx:,} n_ctx_train={eng.n_ctx_train:,} kv={eng.kv_quant} ({eng.kv_bytes_per_token} B/tok) "
        f"load_ms={eng.load_ms} arena={eng.arena_used_mb}MB threads={eng.threads} "
        f"slots={plane.scheduler.total_slots} interactive_reserved={plane.scheduler.interactive_slots} "
        f"interactive_preempt={plane.scheduler.interactive_preempt} busy_no_think={plane.scheduler.busy_no_think} "
        f"max_slot_age_s={plane.scheduler.max_slot_age_s}",
        flush=True,
    )
    handler_cls = make_handler(
        eng,
        control_plane=plane,
        bind_host=a.host,
        no_auth=bool(getattr(a, "no_auth", False)),
        tenant_acl_file=getattr(a, "tenant_acl_file", None),
        tenant_hmac_secret=getattr(a, "tenant_hmac_secret", None),
        trust_tenant_header=bool(getattr(a, "trust_tenant_header", False)),
        lora_dir=getattr(a, "lora_dir", None),
        lora_registry=getattr(a, "lora_registry", None),
    )
    if getattr(handler_cls, "_required_api_token", None):
        print("[awzeal-serve] API Bearer authentication ENABLED", flush=True)
    if getattr(getattr(handler_cls, "_tenant_acl_registry", None), "enabled", False):
        print("[awzeal-serve] Multi-tenant LoRA ACL enforcement ENABLED", flush=True)
    srv = ThreadingHTTPServer((a.host, a.port), handler_cls)
    embed_srv = None
    if getattr(a, "embed_port", 0) and int(a.embed_port) != int(a.port):
        embed_srv = ThreadingHTTPServer((a.host, int(a.embed_port)), handler_cls)
        threading.Thread(target=embed_srv.serve_forever, daemon=True, name="awzeal-embed-http").start()
        print(f"[awzeal-serve] EMBED COMPAT PORT READY http://{a.host}:{a.embed_port}", flush=True)
    if a.self_test:
        import urllib.request
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        base = f"http://{a.host}:{srv.server_address[1]}"
        try:
            health = urllib.request.urlopen(f"{base}/health", timeout=10).read().decode()
            print("HEALTH:", health)
            models = urllib.request.urlopen(f"{base}/v1/models", timeout=10).read().decode()
            print("MODELS:", models)
            body = json.dumps({
                "model": eng.alias,
                "messages": [{"role": "user", "content": "What is the capital of France? Answer in one short sentence."}],
                "max_tokens": 24,
            }).encode()
            req = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
            resp = urllib.request.urlopen(req, timeout=180).read().decode()
            print("CHAT:", resp)
            req2 = urllib.request.Request(f"{base}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
            resp2 = urllib.request.urlopen(req2, timeout=180).read().decode()
            print("CHAT_WARM:", resp2)
            sse_body = json.dumps({
                "model": eng.alias,
                "messages": [{"role": "user", "content": "Say hello in 3 words."}],
                "max_tokens": 12,
                "stream": True,
            }).encode()
            sse_req = urllib.request.Request(f"{base}/v1/chat/completions", data=sse_body, headers={"Content-Type": "application/json"})
            sse_lines = urllib.request.urlopen(sse_req, timeout=180).read().decode().splitlines()
            print("SSE_LINES:", len(sse_lines), "FIRST:", sse_lines[0] if sse_lines else "", "LAST:", sse_lines[-1] if sse_lines else "")
            assert '"finish_reason": "stop"' in resp
            assert any("[DONE]" in l for l in sse_lines)
            if a.cuda_lib:
                print("CUDA_STATS:", json.dumps(eng.cuda_stats()))
            print("AWZEAL_SERVE_E2E=PASS")
        finally:
            eng._stop = True
            srv.shutdown()
            for _aeng in (
                getattr(eng, "_whisper_engine", None),
                getattr(eng, "_phoneme_engine", None),
                getattr(eng, "_kokoro_engine", None),
                getattr(eng, "_chatterbox_engine", None),
            ):
                if _aeng is not None and hasattr(_aeng, "close"):
                    try:
                        _aeng.close()
                    except Exception:
                        pass
        return 0
    import signal
    _shutdown_once = threading.Event()

    def _drain_and_shutdown(sig_name: str) -> None:
        print(f"[awzeal-serve] {sig_name} received; draining HTTP + Plane-1 CUDA engines...", flush=True)
        try:
            eng._stop = True
        except Exception:
            pass
        for _s in (srv, embed_srv):
            if _s is not None:
                try:
                    _s.shutdown()
                except Exception:
                    pass
        p1_reg = getattr(eng, "_plane1_registry", None)
        if p1_reg is not None and hasattr(p1_reg, "close_all"):
            try:
                p1_reg.close_all()
            except Exception:
                pass
        for _aeng in (
            getattr(eng, "_whisper_engine", None),
            getattr(eng, "_phoneme_engine", None),
            getattr(eng, "_kokoro_engine", None),
            getattr(eng, "_chatterbox_engine", None),
            getattr(eng, "_sana_engine", None),
            getattr(eng, "_acestep_engine", None),
        ):
            if _aeng is not None and hasattr(_aeng, "close"):
                try:
                    _aeng.close()
                except Exception:
                    pass
        print(f"[awzeal-serve] {sig_name} drain complete; exiting 0", flush=True)

    def _on_signal(signum: int, _frame: Any) -> None:
        if _shutdown_once.is_set():
            return
        _shutdown_once.set()
        sig_name = signal.Signals(signum).name
        # Hard safety watchdog so podman stop never times out into SIGKILL/219
        def _watchdog() -> None:
            time.sleep(4.0)
            os._exit(0)
        threading.Thread(target=_watchdog, daemon=True, name="awzeal-sigterm-watchdog").start()
        threading.Thread(target=_drain_and_shutdown, args=(sig_name,), daemon=True, name="awzeal-sigterm-drain").start()

    try:
        signal.signal(signal.SIGTERM, _on_signal)
        signal.signal(signal.SIGINT, _on_signal)
    except Exception:
        pass

    try:
        srv.serve_forever()
    finally:
        if not _shutdown_once.is_set():
            _shutdown_once.set()
            _drain_and_shutdown("FINALLY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
