#!/usr/bin/env python3
"""awzeal_duplex — Pure-Stdlib RFC 6455 WebSocket + Continuous Real-Time Voice Duplex Loop.

Implements:
  - Zero-dependency RFC 6455 WebSocket framing (`ws_handshake`, `ws_read_frame`,
    `ws_send_text`, `ws_send_binary`, `ws_send_close`, ping/pong, fragmentation,
    masked client frames — zero external `websockets` package required).
  - Crisp clause/sentence chunking (blocking + streaming token iterator) with
    `<think>...</think>` stripping so internal reasoning is never spoken.
  - `DuplexSession` full-duplex voice loop over Plane 1:
      Client PCM16 -> EnergySpectralVAD -> Whisper STT -> Bonsai LLM ->
      Sentence Chunks -> Kokoro/Chatterbox TTS (+ Zero-Copy GPU Ear QA & phones)
      with real-time mid-speech barge-in cancellation & `[EAR_QA_SELF_CORRECTION]`
      history injection.

Strict 3-Plane TCB boundary:
  - Plane 1 ONLY (stdlib + numpy; zero PyTorch, zero external WS deps, zero DB/secrets).
"""
from __future__ import annotations

import base64
import hashlib
import inspect
import io
import json
import os
import re
import secrets
import socket
import struct
import threading
import time
import uuid
import wave
from typing import Any, Callable, Iterable, Iterator

import numpy as np

from awzeal_vad import EnergySpectralVAD, VadEvent
from awzeal_nitrous import (
    AmbientArbiter,
    BrierTurnCalibrator,
    EpisodicVisionMemory,
    IncrementalRantTracker,
    NitrousDSP,
    SpeculativeProbePlanner,
    TruthGroundingGate,
    VoiceprintLock,
    _GLOBAL_NITROUS_SESSIONS,
    compute_fused_eot_probability,
    nitrous_global_status,
)


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib RFC 6455 WebSocket Framing
# ---------------------------------------------------------------------------

WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

WS_OP_CONT = 0x0
WS_OP_TEXT = 0x1
WS_OP_BINARY = 0x2
WS_OP_CLOSE = 0x8
WS_OP_PING = 0x9
WS_OP_PONG = 0xA

_DEFAULT_MAX_WS_PAYLOAD = 16 * 1024 * 1024  # 16 MiB safety cap


class WebSocketError(Exception):
    """Base error for RFC 6455 WebSocket framing or protocol violations."""


class WebSocketHandshakeError(WebSocketError):
    """Raised when an HTTP Upgrade request is not a valid RFC 6455 handshake."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.message = str(message)


class WebSocketClosed(WebSocketError):
    """Raised when attempting to read/write on a closed WebSocket."""


def ws_accept_key(sec_websocket_key: str) -> str:
    """Compute RFC 6455 Sec-WebSocket-Accept value from client Sec-WebSocket-Key."""
    raw = (sec_websocket_key.strip() + WS_MAGIC_GUID).encode("ascii")
    return base64.b64encode(hashlib.sha1(raw).digest()).decode("ascii")


def _get_header_ci(headers: Any, name: str) -> str:
    if headers is None:
        return ""
    if hasattr(headers, "get"):
        val = headers.get(name)
        if val is not None:
            return str(val).strip()
        low = name.lower()
        for k in headers.keys():
            if str(k).lower() == low:
                v = headers.get(k)
                return str(v).strip() if v is not None else ""
    return ""


def _apply_ws_mask(data: bytes, mask_key: bytes) -> bytes:
    """Fast RFC 6455 4-byte XOR masking/unmasking (numpy vectorized for >=64 B)."""
    n = len(data)
    if n == 0:
        return b""
    if n >= 64:
        arr = np.frombuffer(data, dtype=np.uint8)
        m = np.frombuffer(mask_key, dtype=np.uint8)
        # Tile/broadcast across 4-byte strides without full-size mask allocation when possible
        rem = n & 3
        main_n = n - rem
        out = np.empty(n, dtype=np.uint8)
        if main_n:
            np.bitwise_xor(arr[:main_n].reshape(-1, 4), m, out=out[:main_n].reshape(-1, 4))
        if rem:
            np.bitwise_xor(arr[main_n:], m[:rem], out=out[main_n:])
        return out.tobytes()
    m0, m1, m2, m3 = mask_key[0], mask_key[1], mask_key[2], mask_key[3]
    key = (m0, m1, m2, m3)
    return bytes(b ^ key[i & 3] for i, b in enumerate(data))


def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
    """Read exactly `n` bytes from socket; returns None on clean EOF before first byte."""
    if n <= 0:
        return b""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            if not buf:
                return None
            raise WebSocketClosed("unexpected EOF mid-frame")
        buf.extend(chunk)
    return bytes(buf)


class WebSocketConnection:
    """Thread-safe RFC 6455 WebSocket connection wrapper over a standard TCP socket."""

    def __init__(
        self,
        sock: socket.socket,
        *,
        is_client: bool = False,
        initial_buf: bytes = b"",
    ) -> None:
        self.sock = sock
        self.is_client = bool(is_client)
        self._rx_buf = bytearray(initial_buf)
        self._write_lock = threading.Lock()
        self._closed = False
        self._close_sent = False

    def _read_exact(self, n: int) -> bytes | None:
        if n <= 0:
            return b""
        if len(self._rx_buf) >= n:
            out = bytes(self._rx_buf[:n])
            del self._rx_buf[:n]
            return out
        buf = bytearray(self._rx_buf)
        self._rx_buf.clear()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                if not buf:
                    return None
                raise WebSocketClosed("unexpected EOF mid-frame")
            buf.extend(chunk)
        return bytes(buf)

    @property
    def closed(self) -> bool:
        return self._closed

    def send_frame(self, opcode: int, payload: bytes = b"", *, masked: bool | None = None) -> None:
        if self._closed:
            raise WebSocketClosed("WebSocket connection is closed")
        use_mask = self.is_client if masked is None else bool(masked)
        data = bytes(payload)
        length = len(data)
        b0 = 0x80 | (opcode & 0x0F)
        mask_bit = 0x80 if use_mask else 0x00

        header = bytearray([b0])
        if length < 126:
            header.append(mask_bit | length)
        elif length < 65536:
            header.append(mask_bit | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(mask_bit | 127)
            header.extend(struct.pack("!Q", length))

        if use_mask:
            mask_key = os.urandom(4)
            header.extend(mask_key)
            body = _apply_ws_mask(data, mask_key)
        else:
            body = data

        wire = bytes(header) + body
        with self._write_lock:
            if self._closed:
                raise WebSocketClosed("WebSocket connection is closed")
            try:
                self.sock.sendall(wire)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError) as exc:
                self._closed = True
                raise WebSocketClosed(str(exc)) from exc

    def send_text(self, text: str | dict[str, Any], *, masked: bool | None = None) -> None:
        if isinstance(text, dict):
            s = json.dumps(text, separators=(",", ":"), ensure_ascii=False)
        else:
            s = str(text)
        self.send_frame(WS_OP_TEXT, s.encode("utf-8"), masked=masked)

    def send_binary(self, data: bytes | bytearray | memoryview, *, masked: bool | None = None) -> None:
        self.send_frame(WS_OP_BINARY, bytes(data), masked=masked)

    def send_ping(self, data: bytes = b"", *, masked: bool | None = None) -> None:
        self.send_frame(WS_OP_PING, bytes(data)[:125], masked=masked)

    def send_pong(self, data: bytes = b"", *, masked: bool | None = None) -> None:
        self.send_frame(WS_OP_PONG, bytes(data)[:125], masked=masked)

    def send_close(self, code: int = 1000, reason: str = "", *, masked: bool | None = None) -> None:
        if self._close_sent:
            self._closed = True
            return
        self._close_sent = True
        payload = struct.pack("!H", int(code)) + reason.encode("utf-8")[:123]
        try:
            self.send_frame(WS_OP_CLOSE, payload, masked=masked)
        except Exception:
            pass
        finally:
            self._closed = True

    def read_raw_frame(
        self,
        *,
        max_payload_bytes: int = _DEFAULT_MAX_WS_PAYLOAD,
        timeout: float | None = None,
    ) -> tuple[bool, int, bytes] | None:
        """Read a single RFC 6455 frame -> (fin, opcode, payload) or None on EOF."""
        prev_timeout = self.sock.gettimeout()
        if timeout is not None:
            self.sock.settimeout(timeout)
        try:
            hdr = self._read_exact(2)
            if hdr is None:
                return None
            b0, b1 = hdr[0], hdr[1]
            fin = (b0 & 0x80) != 0
            opcode = b0 & 0x0F
            masked = (b1 & 0x80) != 0
            length = b1 & 0x7F

            if length == 126:
                ext = self._read_exact(2)
                if ext is None:
                    raise WebSocketClosed("EOF reading 16-bit frame length")
                length = struct.unpack("!H", ext)[0]
            elif length == 127:
                ext = self._read_exact(8)
                if ext is None:
                    raise WebSocketClosed("EOF reading 64-bit frame length")
                length = struct.unpack("!Q", ext)[0]

            if length > max_payload_bytes:
                self.send_close(1009, "message too large")
                raise WebSocketError(f"WebSocket frame exceeds {max_payload_bytes} bytes ({length})")

            mask_key = b""
            if masked:
                mk = self._read_exact(4)
                if mk is None:
                    raise WebSocketClosed("EOF reading mask key")
                mask_key = mk

            payload = self._read_exact(length) if length > 0 else b""
            if payload is None:
                raise WebSocketClosed("EOF reading frame payload")
            if masked and length > 0:
                payload = _apply_ws_mask(payload, mask_key)
            return fin, opcode, payload
        finally:
            if timeout is not None:
                try:
                    self.sock.settimeout(prev_timeout)
                except OSError:
                    pass

    def read_frame(
        self,
        *,
        max_payload_bytes: int = _DEFAULT_MAX_WS_PAYLOAD,
        timeout: float | None = None,
        auto_pong: bool = True,
    ) -> tuple[int, bytes] | None:
        """Read one full WebSocket message (reassembling fragments, handling ping/pong/close)."""
        frag_opcode: int | None = None
        frag_buf = bytearray()

        while True:
            raw = self.read_raw_frame(max_payload_bytes=max_payload_bytes, timeout=timeout)
            if raw is None:
                return None
            fin, opcode, payload = raw

            # Control frames may appear interleaved inside fragmented messages
            if opcode == WS_OP_PING:
                if auto_pong and not self._closed:
                    try:
                        self.send_pong(payload)
                    except WebSocketClosed:
                        return None
                if frag_opcode is not None:
                    continue
                if auto_pong:
                    continue
                return opcode, payload

            if opcode == WS_OP_PONG:
                if frag_opcode is not None:
                    continue
                if auto_pong:
                    continue
                return opcode, payload

            if opcode == WS_OP_CLOSE:
                if not self._close_sent:
                    code = struct.unpack("!H", payload[:2])[0] if len(payload) >= 2 else 1000
                    self.send_close(code)
                self._closed = True
                return WS_OP_CLOSE, payload

            if opcode == WS_OP_CONT:
                if frag_opcode is None:
                    self.send_close(1002, "unexpected continuation frame")
                    raise WebSocketError("unexpected continuation frame")
                frag_buf.extend(payload)
                if len(frag_buf) > max_payload_bytes:
                    self.send_close(1009, "fragmented message too large")
                    raise WebSocketError("fragmented message exceeds limit")
                if fin:
                    return frag_opcode, bytes(frag_buf)
                continue

            # Data frame (TEXT or BINARY)
            if not fin:
                frag_opcode = opcode
                frag_buf = bytearray(payload)
                continue

            return opcode, payload

    def close(self) -> None:
        self._closed = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


def _as_ws_conn(conn: WebSocketConnection | socket.socket) -> WebSocketConnection:
    if isinstance(conn, WebSocketConnection):
        return conn
    return WebSocketConnection(conn)


def ws_handshake(
    handler_or_sock: Any,
    headers: Any = None,
    *,
    extra_headers: dict[str, str] | None = None,
) -> WebSocketConnection:
    """Validate an HTTP Upgrade request and complete the RFC 6455 101 Switching Protocols handshake.

    Accepts either a `BaseHTTPRequestHandler` instance OR a raw `(socket, headers)` pair.
    """
    is_handler = hasattr(handler_or_sock, "connection") and hasattr(handler_or_sock, "headers")
    sock: socket.socket = handler_or_sock.connection if is_handler else handler_or_sock
    hdrs = handler_or_sock.headers if (headers is None and is_handler) else headers

    upgrade = _get_header_ci(hdrs, "Upgrade").lower()
    connection = _get_header_ci(hdrs, "Connection").lower()
    ws_key = _get_header_ci(hdrs, "Sec-WebSocket-Key")
    ws_ver = _get_header_ci(hdrs, "Sec-WebSocket-Version")

    if upgrade != "websocket" or "upgrade" not in connection:
        raise WebSocketHandshakeError(426, "WebSocket upgrade required (Upgrade: websocket, Connection: Upgrade)")
    if not ws_key:
        raise WebSocketHandshakeError(400, "Missing Sec-WebSocket-Key header")
    if ws_ver and ws_ver != "13":
        raise WebSocketHandshakeError(426, f"Unsupported Sec-WebSocket-Version {ws_ver!r}; expected '13'")

    accept = ws_accept_key(ws_key)
    resp_lines = [
        "HTTP/1.1 101 Switching Protocols",
        "Upgrade: websocket",
        "Connection: Upgrade",
        f"Sec-WebSocket-Accept: {accept}",
        "X-Awzeal-Engine: bonsai-c",
    ]
    if extra_headers:
        for k, v in extra_headers.items():
            resp_lines.append(f"{k}: {v}")
    resp_bytes = ("\r\n".join(resp_lines) + "\r\n\r\n").encode("ascii")

    if is_handler:
        handler_or_sock.close_connection = True
        try:
            handler_or_sock.wfile.write(resp_bytes)
            handler_or_sock.wfile.flush()
        except Exception:
            sock.sendall(resp_bytes)
    else:
        sock.sendall(resp_bytes)

    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass
    return WebSocketConnection(sock, is_client=False)


def ws_read_frame(
    conn: WebSocketConnection | socket.socket,
    *,
    max_payload_bytes: int = _DEFAULT_MAX_WS_PAYLOAD,
    timeout: float | None = None,
    auto_pong: bool = True,
) -> tuple[int, bytes] | None:
    return _as_ws_conn(conn).read_frame(
        max_payload_bytes=max_payload_bytes,
        timeout=timeout,
        auto_pong=auto_pong,
    )


def ws_send_frame(
    conn: WebSocketConnection | socket.socket,
    opcode: int,
    payload: bytes = b"",
    *,
    masked: bool | None = None,
) -> None:
    _as_ws_conn(conn).send_frame(opcode, payload, masked=masked)


def ws_send_text(
    conn: WebSocketConnection | socket.socket,
    text: str | dict[str, Any],
    *,
    masked: bool | None = None,
) -> None:
    _as_ws_conn(conn).send_text(text, masked=masked)


def ws_send_binary(
    conn: WebSocketConnection | socket.socket,
    data: bytes | bytearray | memoryview,
    *,
    masked: bool | None = None,
) -> None:
    _as_ws_conn(conn).send_binary(data, masked=masked)


def ws_send_ping(
    conn: WebSocketConnection | socket.socket,
    data: bytes = b"",
    *,
    masked: bool | None = None,
) -> None:
    _as_ws_conn(conn).send_ping(data, masked=masked)


def ws_send_pong(
    conn: WebSocketConnection | socket.socket,
    data: bytes = b"",
    *,
    masked: bool | None = None,
) -> None:
    _as_ws_conn(conn).send_pong(data, masked=masked)


def ws_send_close(
    conn: WebSocketConnection | socket.socket,
    code: int = 1000,
    reason: str = "",
    *,
    masked: bool | None = None,
) -> None:
    _as_ws_conn(conn).send_close(code=code, reason=reason, masked=masked)


def ws_client_connect(
    host: str,
    port: int,
    path: str = "/v1/audio/duplex",
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
) -> WebSocketConnection:
    """Pure-stdlib RFC 6455 client connector (useful for CLI tools & integration tests)."""
    sock = socket.create_connection((host, int(port)), timeout=timeout)
    try:
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        key = base64.b64encode(secrets.token_bytes(16)).decode("ascii")
        expected_accept = ws_accept_key(key)
        req_lines = [
            f"GET {path} HTTP/1.1",
            f"Host: {host}:{port}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key}",
            "Sec-WebSocket-Version: 13",
        ]
        if headers:
            for k, v in headers.items():
                req_lines.append(f"{k}: {v}")
        sock.sendall(("\r\n".join(req_lines) + "\r\n\r\n").encode("ascii"))

        resp = bytearray()
        while b"\r\n\r\n" not in resp:
            chunk = sock.recv(4096)
            if not chunk:
                raise WebSocketHandshakeError(502, "EOF during WebSocket handshake")
            resp.extend(chunk)
            if len(resp) > 65536:
                raise WebSocketHandshakeError(431, "Handshake response headers too large")

        head_bytes, leftover = bytes(resp).split(b"\r\n\r\n", 1)
        head_raw = head_bytes.decode("latin-1", errors="replace")
        lines = head_raw.split("\r\n")
        status_line = lines[0] if lines else ""
        parts = status_line.split(" ", 2)
        status_code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
        resp_hdrs: dict[str, str] = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                resp_hdrs[k.strip().lower()] = v.strip()
        if status_code != 101:
            raise WebSocketHandshakeError(status_code or 502, f"Expected 101 Switching Protocols, got {status_line!r}")
        if resp_hdrs.get("sec-websocket-accept") != expected_accept:
            raise WebSocketHandshakeError(502, "Sec-WebSocket-Accept mismatch")
        return WebSocketConnection(sock, is_client=True, initial_buf=leftover)
    except Exception:
        try:
            sock.close()
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# 2. Audio Encoding & Sentence/Clause Chunking Helpers
# ---------------------------------------------------------------------------

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_ABBREV_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|Fig|No)\.$", re.IGNORECASE)
_CLAUSE_BREAK_RE = re.compile(r"(?<=[;:,—])\s+")


def pcm16_to_wav(pcm16_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw 16 kHz mono signed-16-bit little-endian PCM bytes in a RIFF/WAVE header."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16_bytes)
    return buf.getvalue()


def strip_think_blocks(text: str) -> str:
    """Remove `<think>...</think>` blocks so TTS never speaks internal reasoning."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub(" ", text)
    cleaned = _THINK_OPEN_RE.sub(" ", cleaned)
    return " ".join(cleaned.split()).strip()


def split_speech_chunks(text: str, *, min_chars: int = 10, max_chars: int = 160) -> list[str]:
    """Split LLM response text into crisp spoken sentences/clauses for low-latency TTS."""
    cleaned = strip_think_blocks(text)
    if not cleaned:
        return []

    raw_sentences: list[str] = []
    cur: list[str] = []
    n = len(cleaned)
    i = 0
    while i < n:
        ch = cleaned[i]
        cur.append(ch)
        if ch in ".!?":
            # Consume consecutive punctuation like "..." or "?!"
            while i + 1 < n and cleaned[i + 1] in ".!?\"')]}":
                i += 1
                cur.append(cleaned[i])
            at_end = (i + 1 >= n)
            next_is_space = (not at_end) and cleaned[i + 1].isspace()
            if at_end or next_is_space:
                cand = "".join(cur).strip()
                # Avoid splitting on decimals (3.14) or common abbreviations (Dr. Smith)
                is_decimal = (
                    ch == "."
                    and not at_end
                    and i >= 1
                    and cleaned[i - 1].isdigit()
                    and i + 1 < n
                    and cleaned[i + 1].isdigit()
                )
                is_abbrev = bool(_ABBREV_RE.search(cand)) and not at_end
                if not is_decimal and not is_abbrev and cand:
                    raw_sentences.append(cand)
                    cur = []
        i += 1

    tail = "".join(cur).strip()
    if tail:
        raw_sentences.append(tail)

    # Sub-split overlong sentences on clause boundaries (; : ,)
    expanded: list[str] = []
    for sent in raw_sentences:
        if len(sent) <= max_chars:
            expanded.append(sent)
            continue
        clauses = _CLAUSE_BREAK_RE.split(sent)
        acc = ""
        for cl in clauses:
            cl = cl.strip()
            if not cl:
                continue
            if not acc:
                acc = cl
            elif len(acc) + 1 + len(cl) <= max_chars:
                acc = f"{acc} {cl}"
            else:
                expanded.append(acc)
                acc = cl
        if acc:
            expanded.append(acc)

    # Merge tiny trailing fragments (< min_chars) into previous chunk unless oversized
    merged: list[str] = []
    for chunk in expanded:
        chunk = chunk.strip()
        if not chunk:
            continue
        if merged and len(chunk) < min_chars and len(merged[-1]) + 1 + len(chunk) <= max_chars:
            merged[-1] = f"{merged[-1]} {chunk}"
        else:
            merged.append(chunk)
    return merged


class SentenceChunker:
    """Incremental token-to-clause chunker for streaming LLM -> chunked TTS synthesis."""

    def __init__(self, *, min_chars: int = 12, max_chars: int = 160) -> None:
        self.min_chars = max(1, int(min_chars))
        self.max_chars = max(40, int(max_chars))
        self._buf = ""
        self._in_think = False

    def feed(self, delta: str) -> list[str]:
        if not delta:
            return []
        self._buf += delta
        ready: list[str] = []

        while True:
            if self._in_think:
                end_idx = self._buf.lower().find("</think>")
                if end_idx < 0:
                    # Keep short suffix in case </think> spans chunks
                    if len(self._buf) > 16:
                        self._buf = self._buf[-16:]
                    break
                self._buf = self._buf[end_idx + len("</think>") :]
                self._in_think = False
                continue

            open_idx = self._buf.lower().find("<think>")
            if open_idx >= 0:
                before = self._buf[:open_idx].strip()
                if before:
                    ready.extend(split_speech_chunks(before, min_chars=1, max_chars=self.max_chars))
                self._buf = self._buf[open_idx + len("<think>") :]
                self._in_think = True
                continue

            # Look for a completed sentence boundary followed by whitespace
            m = re.search(r"([.!?]+(?:[\"'\)\]]+)?)\s+", self._buf)
            if m and m.end() >= self.min_chars:
                cand = self._buf[: m.end()].strip()
                if not _ABBREV_RE.search(cand):
                    ready.extend(split_speech_chunks(cand, min_chars=1, max_chars=self.max_chars))
                    self._buf = self._buf[m.end() :]
                    continue

            # Fallback clause break for very long streaming runs without period
            if len(self._buf) >= self.max_chars:
                cm = None
                for m_cl in re.finditer(r"[,;:]\s+", self._buf[: self.max_chars]):
                    cm = m_cl
                cut = cm.end() if cm is not None and cm.end() >= self.min_chars else self._buf.rfind(" ", 0, self.max_chars)
                if cut <= 0:
                    cut = self.max_chars
                part = self._buf[:cut].strip()
                if part:
                    ready.append(part)
                self._buf = self._buf[cut:].lstrip()
                continue
            break

        return ready

    def flush(self) -> list[str]:
        if self._in_think:
            self._buf = ""
            self._in_think = False
            return []
        rem = strip_think_blocks(self._buf)
        self._buf = ""
        if not rem:
            return []
        return split_speech_chunks(rem, min_chars=1, max_chars=self.max_chars)


# ---------------------------------------------------------------------------
# 3. Inspect-Safe Engine Invokers
# ---------------------------------------------------------------------------

def _invoke_with_supported_kwargs(fn: Callable[..., Any], *args: Any, **candidate_kwargs: Any) -> Any:
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params = {}
        has_var_kw = True
    kwargs = {k: v for k, v in candidate_kwargs.items() if has_var_kw or k in params}
    return fn(*args, **kwargs)


# ---------------------------------------------------------------------------
# 3.5. Omni-Duplex Cortex: Backchannels, Dual Vision Ring & Speculative Gate
# ---------------------------------------------------------------------------

OMNI_CHAN_AUDIO = 0x01
OMNI_CHAN_SCREEN = 0x02
OMNI_CHAN_WEBCAM = 0x03

_BACKCHANNEL_PHRASES: dict[str, tuple[str, ...]] = {
    "ack": ("mhm.", "yeah.", "right.", "gotcha.", "mm."),
    "thinking": ("mm, okay.", "got it.", "right, keep going."),
    "action": ("on it.", "yeah, gotcha.", "yep, tracking that."),
}

_TRAILING_CONTINUATION_WORDS = frozenset({
    "and", "but", "so", "or", "because", "like", "then", "also", "plus",
    "uh", "um", "wait", "actually", "basically", "well", "if", "when",
    "while", "that", "which", "to", "for", "with", "of", "the", "a",
})

_ACTION_VERBS_RE = re.compile(
    r"\b(fix|deploy|restart|build|run|check|open|make|create|update|ship|push|wire|"
    r"kill|stop|start|test|verify|clean|refactor|add|remove|delete|sync|send|post|launch)\b",
    re.I,
)

_FLOOR_YIELD_RE = re.compile(
    r"(\?\s*$|^(hey\s+aither\b.{0,40})$|\b(what do you think|go ahead|make it happen|"
    r"do it|handle it|take care of it|can you|could you|thoughts|sound good|right\?)\b)",
    re.I,
)


def _detect_image_mime(raw: bytes) -> str | None:
    if len(raw) < 4:
        return None
    if raw[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if raw[:4] == b"\x89PNG":
        return "image/png"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return None


def split_omni_binary_frame(payload: bytes) -> tuple[str, bytes, str]:
    """Demultiplex a binary WS frame into `(channel, body, mime)`.

    Supports both:
      - Omni tagged frames:
          0x01 + PCM16 bytes          -> ("audio", pcm16, "audio/pcm")
          0x02 + JPEG/PNG/WebP bytes  -> ("screen", img, mime)
          0x03 + JPEG/PNG/WebP bytes  -> ("webcam", img, mime)
      - Legacy untagged raw PCM16 binary frames -> ("audio", payload, "audio/pcm")
    Magic-byte verification on 0x02/0x03 prevents accidental collision with raw PCM16 samples.
    """
    if len(payload) >= 5 and payload[0] in (OMNI_CHAN_SCREEN, OMNI_CHAN_WEBCAM):
        mime = _detect_image_mime(payload[1:])
        if mime is not None:
            ch = "screen" if payload[0] == OMNI_CHAN_SCREEN else "webcam"
            return ch, payload[1:], mime
    if len(payload) >= 3 and payload[0] == OMNI_CHAN_AUDIO and (len(payload) & 1) == 1:
        # Odd byte count with 0x01 prefix -> unambiguous tagged 16-bit PCM frame
        return "audio", payload[1:], "audio/pcm"
    return "audio", payload, "audio/pcm"


def _attenuate_wav_db(wav_bytes: bytes, gain_db: float = -6.0) -> bytes:
    """Attenuate a mono/stereo 16-bit PCM WAV by `gain_db` so backchannels sit subtly under speech."""
    if not wav_bytes or abs(gain_db) < 0.05:
        return wav_bytes
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as rf:
            params = rf.getparams()
            if params.sampwidth != 2:
                return wav_bytes
            frames = rf.readframes(params.nframes)
        if not frames:
            return wav_bytes
        scale = float(10.0 ** (float(gain_db) / 20.0))
        arr = np.frombuffer(frames, dtype="<i2").astype(np.float32)
        arr *= scale
        np.clip(arr, -32768.0, 32767.0, out=arr)
        out_buf = io.BytesIO()
        with wave.open(out_buf, "wb") as wf:
            wf.setparams(params)
            wf.writeframes(arr.astype("<i2").tobytes())
        return out_buf.getvalue()
    except Exception:
        return wav_bytes


def _normalize_spec_text(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9\s]+", " ", (text or "").lower()).split())


def evaluate_turn_decision(
    text: str,
    *,
    silence_s: float = 0.0,
    duration_s: float = 0.0,
    rant_mode: bool = True,
) -> dict[str, Any]:
    """Ultra-fast (<0.1ms) prosody/syntax gate deciding HOLD vs BACKCHANNEL vs COMMIT."""
    clean = " ".join((text or "").split()).strip()
    words = clean.split()
    n_words = len(words)
    last_word = re.sub(r"[^a-z0-9']+", "", words[-1].lower()) if words else ""
    actionable = bool(_ACTION_VERBS_RE.search(clean))
    yielded = bool(_FLOOR_YIELD_RE.search(clean)) and n_words >= 3
    trailing_cont = last_word in _TRAILING_CONTINUATION_WORDS or clean.endswith((",", "—", "-", "..."))

    if n_words < 2:
        decision = "HOLD"
        reason = "too_short"
    elif trailing_cont:
        decision = "BACKCHANNEL" if (n_words >= 5 and silence_s >= 0.25) else "HOLD"
        reason = "mid_clause_continuation"
    elif yielded and silence_s >= 0.35:
        decision = "COMMIT"
        reason = "explicit_floor_yield"
    elif rant_mode:
        if silence_s >= 1.15:
            decision = "COMMIT"
            reason = "rant_pause_commit"
        elif n_words >= 4 and silence_s >= 0.25:
            decision = "BACKCHANNEL"
            reason = "rant_listening_affirm"
        else:
            decision = "HOLD"
            reason = "rant_accumulating"
    else:
        decision = "COMMIT" if silence_s >= 0.45 else "HOLD"
        reason = "standard_pause"

    backchannel_kind = "action" if actionable else ("thinking" if n_words >= 14 else "ack")
    return {
        "decision": decision,
        "reason": reason,
        "word_count": n_words,
        "actionable": actionable,
        "backchannel_kind": backchannel_kind,
        "duration_s": round(float(duration_s), 3),
        "silence_s": round(float(silence_s), 3),
    }


class BackchannelBank:
    """Process-wide RAM cache of pre-baked, attenuated human listening cues (0ms hot path)."""

    def __init__(self, *, gain_db: float = -6.0) -> None:
        self.gain_db = float(gain_db)
        self._lock = threading.Lock()
        self._cache: dict[tuple[str, str, float], dict[str, Any]] = {}
        self._rr: dict[str, int] = {}

    def _synthesize_and_cache(
        self,
        tts_dispatch_fn: Callable[..., Any],
        *,
        voice: str,
        phrase: str,
        speed: float = 1.0,
    ) -> dict[str, Any] | None:
        key = (str(voice), str(phrase), round(float(speed), 2))
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                return dict(hit, cached=True)
        out = _invoke_with_supported_kwargs(
            tts_dispatch_fn,
            phrase,
            voice=voice,
            ear_qa="off",
            max_rerolls=0,
            return_phonemes=False,
            speed=speed,
        )
        if not isinstance(out, dict) or out.get("ok") is False:
            return None
        wav_bytes = out.get("audio_bytes")
        audio_b64 = out.get("audio_base64")
        if isinstance(wav_bytes, bytearray):
            wav_bytes = bytes(wav_bytes)
        if not wav_bytes and isinstance(audio_b64, str) and audio_b64:
            try:
                wav_bytes = base64.b64decode(audio_b64.split(",", 1)[-1])
            except Exception:
                wav_bytes = b""
        if not wav_bytes:
            return None
        soft_wav = _attenuate_wav_db(wav_bytes, gain_db=self.gain_db)
        soft_b64 = base64.b64encode(soft_wav).decode("ascii")
        entry = {
            "phrase": phrase,
            "voice": str(out.get("voice") or voice),
            "audio_bytes": soft_wav,
            "audio_base64": soft_b64,
            "sample_rate": int(out.get("sample_rate") or 24000),
            "duration_s": round(float(out.get("duration_s") or 0.35), 3),
        }
        with self._lock:
            self._cache[key] = entry
        return dict(entry, cached=False)

    def warm(
        self,
        tts_dispatch_fn: Callable[..., Any],
        *,
        voice: str,
        speed: float = 1.0,
        kinds: tuple[str, ...] = ("ack", "action"),
    ) -> int:
        count = 0
        for kind in kinds:
            for phrase in _BACKCHANNEL_PHRASES.get(kind, ()):
                if self._synthesize_and_cache(tts_dispatch_fn, voice=voice, phrase=phrase, speed=speed) is not None:
                    count += 1
        return count

    def next_clip(
        self,
        tts_dispatch_fn: Callable[..., Any],
        *,
        voice: str,
        kind: str = "ack",
        speed: float = 1.0,
        allow_synth: bool = True,
    ) -> dict[str, Any] | None:
        phrases = _BACKCHANNEL_PHRASES.get(kind) or _BACKCHANNEL_PHRASES["ack"]
        with self._lock:
            idx = self._rr.get(kind, 0)
            self._rr[kind] = (idx + 1) % len(phrases)
            phrase = phrases[idx % len(phrases)]
            key = (str(voice), str(phrase), round(float(speed), 2))
            hit = self._cache.get(key)
            if hit is not None:
                return dict(hit, kind=kind, cached=True)
            # Check if ANY phrase in this kind is already hot in RAM for 0ms emission
            for alt in phrases:
                alt_hit = self._cache.get((str(voice), str(alt), round(float(speed), 2)))
                if alt_hit is not None:
                    return dict(alt_hit, kind=kind, cached=True)
        if not allow_synth:
            return None
        res = self._synthesize_and_cache(tts_dispatch_fn, voice=voice, phrase=phrase, speed=speed)
        if res is not None:
            res["kind"] = kind
        return res

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "cached_clips": len(self._cache),
                "gain_db": self.gain_db,
                "voices": sorted({k[0] for k in self._cache}),
            }


_GLOBAL_BACKCHANNEL_BANK = BackchannelBank(gain_db=-6.0)


class VisionRingBuffer:
    """Bounded dual-stream (`screen` + `webcam`) ring buffer with <0.2ms change-gating."""

    def __init__(
        self,
        *,
        max_per_channel: int = 2,
        ttl_s: float = 30.0,
        max_frame_bytes: int = 4 * 1024 * 1024,
    ) -> None:
        self.max_per_channel = max(1, int(max_per_channel))
        self.ttl_s = max(1.0, float(ttl_s))
        self.max_frame_bytes = max(65536, int(max_frame_bytes))
        self._lock = threading.Lock()
        self._frames: dict[str, list[dict[str, Any]]] = {"screen": [], "webcam": []}
        self._last_sig: dict[str, str] = {}
        self._seq = 0
        self._accepted = 0
        self._deduped = 0

    @staticmethod
    def _fast_sig(raw: bytes) -> str:
        # Sample up to 4 KiB strided across payload for <0.15ms change detection
        n = len(raw)
        if n <= 4096:
            sample = raw
        else:
            step = max(1, n // 4096)
            sample = raw[::step][:4096]
        h = hashlib.blake2b(sample, digest_size=12)
        h.update(struct.pack("<I", n))
        return h.hexdigest()

    def push(
        self,
        source: str,
        raw_bytes: bytes,
        *,
        mime: str | None = None,
        ts: float | None = None,
    ) -> dict[str, Any]:
        src = str(source or "screen").strip().lower()
        if src not in ("screen", "webcam"):
            src = "screen"
        if not raw_bytes or len(raw_bytes) > self.max_frame_bytes:
            raise ValueError(f"vision frame size invalid ({len(raw_bytes)} bytes)")
        resolved_mime = mime or _detect_image_mime(raw_bytes) or "image/jpeg"
        now_mono = time.monotonic()
        sig = self._fast_sig(raw_bytes)
        with self._lock:
            if self._last_sig.get(src) == sig and self._frames[src]:
                self._deduped += 1
                self._frames[src][-1]["mono"] = now_mono
                return {
                    "source": src,
                    "changed": False,
                    "seq": self._seq,
                    "bytes": len(raw_bytes),
                    "mime": resolved_mime,
                }
            self._seq += 1
            self._accepted += 1
            self._last_sig[src] = sig
            b64 = base64.b64encode(raw_bytes).decode("ascii")
            entry = {
                "seq": self._seq,
                "source": src,
                "mime": resolved_mime,
                "bytes": len(raw_bytes),
                "sig": sig,
                "ts": round(float(ts if ts is not None else time.time()), 3),
                "mono": now_mono,
                "data_url": f"data:{resolved_mime};base64,{b64}",
            }
            ring = self._frames[src]
            ring.append(entry)
            if len(ring) > self.max_per_channel:
                del ring[: len(ring) - self.max_per_channel]
            return {
                "source": src,
                "changed": True,
                "seq": self._seq,
                "bytes": len(raw_bytes),
                "mime": resolved_mime,
            }

    @property
    def seq(self) -> int:
        with self._lock:
            return self._seq

    def build_multimodal_parts(
        self,
        *,
        max_screen: int = 1,
        max_webcam: int = 1,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return `(openai_image_parts, frame_meta)` for fresh screen + webcam keyframes."""
        cutoff = time.monotonic() - self.ttl_s
        parts: list[dict[str, Any]] = []
        meta: list[dict[str, Any]] = []
        with self._lock:
            for src, lim in (("screen", max_screen), ("webcam", max_webcam)):
                fresh = [f for f in self._frames[src] if f["mono"] >= cutoff]
                self._frames[src] = fresh
                for item in fresh[-lim:]:
                    parts.append({"type": "text", "text": f"[LIVE {src.upper()} FRAME seq={item['seq']}]"})
                    parts.append({"type": "image_url", "image_url": {"url": item["data_url"]}})
                    meta.append({"source": src, "seq": item["seq"], "bytes": item["bytes"], "mime": item["mime"]})
        return parts, meta

    def status(self) -> dict[str, Any]:
        cutoff = time.monotonic() - self.ttl_s
        with self._lock:
            return {
                "seq": self._seq,
                "accepted": self._accepted,
                "deduped": self._deduped,
                "screen_buffered": sum(1 for f in self._frames["screen"] if f["mono"] >= cutoff),
                "webcam_buffered": sum(1 for f in self._frames["webcam"] if f["mono"] >= cutoff),
            }


# ---------------------------------------------------------------------------
# 4. Continuous Full-Duplex Session (Voice + Speculative Rant + Parallel Vision)
# ---------------------------------------------------------------------------

_VALID_EAR_QA_MODES = frozenset({"off", "async_audit", "gate_reroll"})


class DuplexSession:
    """Continuous real-time voice + speculative rant + parallel vision duplex loop over RFC 6455 WS."""

    def __init__(
        self,
        ws_conn: WebSocketConnection | socket.socket,
        *,
        whisper_engine: Any,
        llm_fn: Callable[..., Any],
        tts_dispatch_fn: Callable[..., Any],
        phoneme_engine: Any = None,
        vad: EnergySpectralVAD | None = None,
        plane: Any = None,
        session_id: str | None = None,
        read_timeout_s: float = 0.5,
        omni_mode: bool = False,
        nitrous_mode: bool = False,
        backchannel_bank: BackchannelBank | None = None,
        kv_warm_fn: Callable[[list[dict[str, Any]]], int] | None = None,
    ) -> None:
        self.ws = _as_ws_conn(ws_conn)
        self.whisper_engine = whisper_engine
        self.llm_fn = llm_fn
        self.tts_dispatch_fn = tts_dispatch_fn
        self.phoneme_engine = phoneme_engine
        self.vad = vad if vad is not None else EnergySpectralVAD()
        self.plane = plane
        self.nitrous_mode = bool(nitrous_mode or omni_mode)
        self.omni_mode = bool(omni_mode or nitrous_mode)
        self.kv_warm_fn = kv_warm_fn
        self.backchannel_bank = backchannel_bank if backchannel_bank is not None else _GLOBAL_BACKCHANNEL_BANK
        self.vision_ring = VisionRingBuffer(max_per_channel=2, ttl_s=30.0)
        prefix = "nitrous" if nitrous_mode else ("omni" if self.omni_mode else "duplex")
        self.session_id = session_id or f"{prefix}-{uuid.uuid4().hex[:12]}"
        self.read_timeout_s = max(0.05, float(read_timeout_s))

        # awzeal-nitrous 8-pillar real-time sensory-motor subsystem
        self.dsp = NitrousDSP(sample_rate=self.vad.sample_rate, aec_taps=512)
        self.rant_tracker = IncrementalRantTracker(sample_rate=self.vad.sample_rate)
        self.voiceprint = VoiceprintLock(mode="auto" if self.nitrous_mode else "off")
        self.probe_planner = SpeculativeProbePlanner()
        self.episodic_vision = EpisodicVisionMemory(max_entries=24, ttl_s=300.0)
        self.truth_gate = TruthGroundingGate()
        self.ambient = AmbientArbiter("open")
        self.brier = BrierTurnCalibrator()
        self.resume_token = _GLOBAL_NITROUS_SESSIONS.register(self.session_id)
        self._last_prosody: dict[str, Any] = dict(self.dsp._last_prosody)
        self._last_aec: dict[str, Any] = dict(self.dsp._last_aec)
        self._last_eot_prob: float = 0.72
        self._last_utterance_pcm16: bytes = b""
        self._waveform_qa_rerolls: int = 0

        self.config: dict[str, Any] = {
            "voice": "chatterbox:aither" if self.omni_mode else "kokoro:af_heart",
            "ear_qa": "async_audit" if self.omni_mode else "gate_reroll",
            "max_rerolls": 2,
            "return_phonemes": True,
            "barge_in": True,
            "system_prompt": (
                "You are Aither, the live local-first voice partner on awzeal-nitrous. "
                "Keep spoken replies concise, sharp, and direct (1-3 short sentences). "
                "Any [BACKGROUND_ACTION_RESULT ...] or [EPISODIC VISUAL MEMORY] blocks in your system context "
                "are REAL live telemetry collected from the owner's machines moments ago — cite those exact numbers directly "
                "and never claim you lack access to system telemetry."
            ) if self.nitrous_mode else "",
            "language": "en",
            "binary_audio": False,
            "speed": 1.0,
            # Omni-Duplex / Nitrous sensory-motor flags
            "omni_mode": self.omni_mode,
            "nitrous_mode": self.nitrous_mode,
            "rant_mode": self.omni_mode,
            "speculative": self.omni_mode,
            "backchannel": self.omni_mode,
            "vision": self.omni_mode,
            "self_listen_live": self.omni_mode,
            "inline_self_repair": False,
            "aec": self.nitrous_mode,
            "prosody_eot": self.nitrous_mode,
            "waveform_qa": self.nitrous_mode,
            "truth_grounding": self.nitrous_mode,
            "ambient_mode": "open",
            "voiceprint_mode": "auto" if self.nitrous_mode else "off",
            "backchannel_cooldown_s": 3.0,
            "rant_hangover_ms": 1200,
            "micro_pause_ms": 320,
            "speech_tick_ms": 550,
        }

        self.history: list[dict[str, Any]] = []
        self._history_lock = threading.Lock()
        self._turn_lock = threading.Lock()
        self._emit_lock = threading.Lock()
        self._spec_lock = threading.Lock()

        self._turn_seq = 0
        self._active_turn_id: str | None = None
        self._active_cancel: threading.Event | None = None
        self._active_thread: threading.Thread | None = None
        self._active_turn_spoke = False
        self._active_turn_user_text = ""
        self._ai_speaking = False
        self._closed = False

        # Speculative rant + backchannel + self-listening state
        self._spec_gen = 0
        self._spec_busy = False
        self._spec_cancel: threading.Event | None = None
        self._spec_partial_text = ""
        self._spec_draft_chunks: list[str] = []
        self._spec_draft_norm_input = ""
        self._spec_draft_vision_seq = -1
        self._rant_segments: list[str] = []
        self._last_backchannel_mono = 0.0
        self._backchannels_sent = 0
        self._speculative_runs = 0
        self._speculative_hits = 0
        self._self_corrections = 0
        self._action_results_ingested = 0

        self._started_mono = time.monotonic()
        self._turns_completed = 0
        self._barge_in_count = 0
        self._base_hangover_ms = int(self.vad.silence_hangover_ms)
        self._sync_vad_rant_tuning()

    def _sync_vad_rant_tuning(self) -> None:
        if self.config.get("rant_mode") or self.config.get("speculative") or self.config.get("backchannel"):
            if hasattr(self.vad, "set_micro_pause_ms"):
                self.vad.set_micro_pause_ms(int(self.config.get("micro_pause_ms") or 320))
            if hasattr(self.vad, "set_speech_tick_ms"):
                self.vad.set_speech_tick_ms(int(self.config.get("speech_tick_ms") or 550))
            if self.config.get("rant_mode") and hasattr(self.vad, "set_silence_hangover_ms"):
                base_h = int(self.config.get("rant_hangover_ms") or 1200)
                tuned_h = max(450, min(3500, base_h + self.brier.hangover_delta_ms))
                self.vad.set_silence_hangover_ms(tuned_h)
        else:
            if hasattr(self.vad, "set_micro_pause_ms"):
                self.vad.set_micro_pause_ms(0)
            if hasattr(self.vad, "set_speech_tick_ms"):
                self.vad.set_speech_tick_ms(0)
            if hasattr(self.vad, "set_silence_hangover_ms"):
                self.vad.set_silence_hangover_ms(self._base_hangover_ms)

    def _save_nitrous_snapshot(self) -> None:
        if not self.config.get("nitrous_mode"):
            return
        with self._history_lock:
            hist_copy = [dict(m) for m in self.history[-24:]]
        with self._spec_lock:
            segs = list(self._rant_segments)
        _GLOBAL_NITROUS_SESSIONS.save(
            self.session_id,
            self.resume_token,
            {
                "history": hist_copy,
                "rant_segments": segs,
                "rant_tracker": self.rant_tracker.snapshot(),
                "episodic_vision": self.episodic_vision.snapshot(),
                "voiceprint_vec": list(self.voiceprint.owner_vec) if self.voiceprint.owner_vec else None,
                "voiceprint_mode": self.voiceprint.mode,
                "ambient_mode": self.ambient.mode,
                "brier_hangover_delta_ms": self.brier.hangover_delta_ms,
                "brier_eot_threshold": self.brier.eot_threshold,
            },
        )

    def _omni_status_payload(self) -> dict[str, Any]:
        with self._spec_lock:
            rant_preview = " ".join(self._rant_segments + ([self._spec_partial_text] if self._spec_partial_text else [])).strip()
            spec_state = {
                "speculative_runs": self._speculative_runs,
                "speculative_hits": self._speculative_hits,
                "backchannels_sent": self._backchannels_sent,
                "self_corrections": self._self_corrections,
                "action_results_ingested": self._action_results_ingested,
                "pending_rant_segments": len(self._rant_segments),
                "active_rant_preview": rant_preview[:240],
                "spec_draft_ready": bool(self._spec_draft_chunks),
                "kv_warm_calls": self.rant_tracker.kv_warm_calls,
                "kv_reused_tokens": self.rant_tracker.kv_reused_tokens_total,
                "waveform_qa_rerolls": self._waveform_qa_rerolls,
            }
        return {
            "type": "omni.status",
            "session_id": self.session_id,
            "omni_mode": bool(self.config.get("omni_mode")),
            "nitrous_mode": bool(self.config.get("nitrous_mode")),
            "config": dict(self.config),
            "vision": self.vision_ring.status(),
            "episodic_vision": {
                "shutter": self.episodic_vision.shutter_state(),
                "entries": len(self.episodic_vision.recent_entries(limit=24)),
            },
            "backchannels": self.backchannel_bank.status(),
            "speculative": spec_state,
            "dsp": self.dsp.status(),
            "voiceprint": self.voiceprint.status(),
            "ambient": self.ambient.status(),
            "brier": self.brier.status(),
            "truth_gate": self.truth_gate.status(),
            "turns_completed": self._turns_completed,
            "barge_ins": self._barge_in_count,
        }

    def _is_ai_speaking(self) -> bool:
        with self._turn_lock:
            return self._ai_speaking

    def _send_json_safe(self, payload: dict[str, Any]) -> bool:
        with self._emit_lock:
            if self._closed or self.ws.closed:
                return False
            try:
                self.ws.send_text(payload)
                return True
            except WebSocketClosed:
                self._closed = True
                return False
            except Exception:
                self._closed = True
                return False

    def _send_turn_json(self, turn_id: str, cancel_evt: threading.Event, payload: dict[str, Any]) -> bool:
        """Atomically verify turn is still active & uncancelled before emitting a wire frame."""
        with self._emit_lock:
            if self._closed or self.ws.closed or cancel_evt.is_set():
                return False
            with self._turn_lock:
                if self._active_turn_id != turn_id:
                    return False
            try:
                self.ws.send_text(payload)
                return True
            except WebSocketClosed:
                self._closed = True
                return False
            except Exception:
                self._closed = True
                return False

    def _send_turn_binary(self, turn_id: str, cancel_evt: threading.Event, data: bytes) -> bool:
        with self._emit_lock:
            if self._closed or self.ws.closed or cancel_evt.is_set():
                return False
            with self._turn_lock:
                if self._active_turn_id != turn_id:
                    return False
            try:
                self.ws.send_binary(data)
                return True
            except WebSocketClosed:
                self._closed = True
                return False
            except Exception:
                self._closed = True
                return False

    def _cancel_active_turn(self, *, reason: str = "barge_in", emit_event: bool = True) -> str | None:
        preserve_rant_text = ""
        with self._emit_lock:
            with self._turn_lock:
                turn_id = self._active_turn_id
                cancel_evt = self._active_cancel
                was_active = turn_id is not None or self._ai_speaking
                if (
                    was_active
                    and self.config.get("rant_mode")
                    and not self._active_turn_spoke
                    and self._active_turn_user_text
                    and reason in ("vad_barge_in", "vad_speech_start")
                ):
                    preserve_rant_text = self._active_turn_user_text
                if cancel_evt is not None:
                    cancel_evt.set()
                self._ai_speaking = False
                self._active_turn_id = None
                self._active_cancel = None
                self._active_turn_spoke = False
                self._active_turn_user_text = ""
            self.vad.set_ai_speaking(False)
            if preserve_rant_text:
                with self._spec_lock:
                    if not self._rant_segments or self._rant_segments[-1] != preserve_rant_text:
                        self._rant_segments.append(preserve_rant_text)

            if was_active:
                self._barge_in_count += 1
                if emit_event and not self._closed and not self.ws.closed:
                    try:
                        self.ws.send_text({
                            "type": "duplex.barge_in",
                            "turn_id": turn_id,
                            "reason": reason,
                            "rant_preserved": bool(preserve_rant_text),
                        })
                    except Exception:
                        self._closed = True
                if self.plane is not None and hasattr(self.plane, "record_duplex_barge_in"):
                    try:
                        self.plane.record_duplex_barge_in(
                            self.session_id,
                            turn_id=turn_id,
                            reason=reason,
                        )
                    except Exception:
                        pass
                return turn_id
        return None

    def _apply_config(self, msg: dict[str, Any]) -> None:
        if "voice" in msg and isinstance(msg["voice"], str) and msg["voice"].strip():
            self.config["voice"] = msg["voice"].strip()
        if "ear_qa" in msg and isinstance(msg["ear_qa"], str):
            mode = msg["ear_qa"].strip().lower()
            if mode in _VALID_EAR_QA_MODES:
                self.config["ear_qa"] = mode
        if "max_rerolls" in msg and msg["max_rerolls"] is not None:
            try:
                self.config["max_rerolls"] = max(0, min(4, int(msg["max_rerolls"])))
            except (TypeError, ValueError):
                pass
        if "return_phonemes" in msg:
            self.config["return_phonemes"] = bool(msg["return_phonemes"])
        if "barge_in" in msg:
            self.config["barge_in"] = bool(msg["barge_in"])
        if "system_prompt" in msg and isinstance(msg["system_prompt"], str):
            self.config["system_prompt"] = msg["system_prompt"]
        if "language" in msg and isinstance(msg["language"], str) and msg["language"].strip():
            self.config["language"] = msg["language"].strip()
        if "binary_audio" in msg:
            self.config["binary_audio"] = bool(msg["binary_audio"])
        if "speed" in msg and msg["speed"] is not None:
            try:
                spd = float(msg["speed"])
                if 0.5 <= spd <= 2.0:
                    self.config["speed"] = spd
            except (TypeError, ValueError):
                pass
        if "speech_threshold_db" in msg and msg["speech_threshold_db"] is not None:
            try:
                self.vad.speech_threshold_db = float(msg["speech_threshold_db"])
            except (TypeError, ValueError):
                pass
        for bkey in (
            "omni_mode", "nitrous_mode", "rant_mode", "speculative", "backchannel",
            "vision", "self_listen_live", "inline_self_repair",
            "aec", "prosody_eot", "waveform_qa", "truth_grounding",
        ):
            if bkey in msg:
                self.config[bkey] = bool(msg[bkey])
        if msg.get("omni_mode") is True or msg.get("nitrous_mode") is True:
            for k in ("rant_mode", "speculative", "backchannel", "vision", "self_listen_live", "nitrous_mode", "aec", "prosody_eot", "waveform_qa", "truth_grounding"):
                if k not in msg:
                    self.config[k] = True
        if "ambient_mode" in msg:
            self.config["ambient_mode"] = self.ambient.set_mode(str(msg["ambient_mode"] or "open").strip().lower())
        if "voiceprint_mode" in msg:
            vm = str(msg["voiceprint_mode"] or "auto").strip().lower()
            self.voiceprint.set_mode(vm)
            self.config["voiceprint_mode"] = self.voiceprint.mode
        for ikey, lo, hi in (("rant_hangover_ms", 400, 4000), ("micro_pause_ms", 120, 1200), ("speech_tick_ms", 160, 2500)):
            if ikey in msg and msg[ikey] is not None:
                try:
                    self.config[ikey] = max(lo, min(hi, int(msg[ikey])))
                except (TypeError, ValueError):
                    pass
        if "backchannel_cooldown_s" in msg and msg["backchannel_cooldown_s"] is not None:
            try:
                self.config["backchannel_cooldown_s"] = max(0.2, min(30.0, float(msg["backchannel_cooldown_s"])))
            except (TypeError, ValueError):
                pass
        self._sync_vad_rant_tuning()
        self._send_json_safe({
            "type": "config.ack",
            "session_id": self.session_id,
            "config": dict(self.config),
        })

    def _snapshot_messages(self) -> list[dict[str, Any]]:
        sys_parts: list[str] = []
        sys_prompt = str(self.config.get("system_prompt") or "").strip()
        if sys_prompt:
            sys_parts.append(sys_prompt)
        convo: list[dict[str, Any]] = []
        with self._history_lock:
            for m in self.history:
                if m.get("role") == "system":
                    c = str(m.get("content") or "").strip()
                    if c:
                        sys_parts.append(c)
                else:
                    convo.append(dict(m))
        msgs: list[dict[str, Any]] = []
        if sys_parts:
            msgs.append({"role": "system", "content": "\n\n".join(sys_parts)})
        msgs.extend(convo)
        return msgs

    def _build_turn_messages(
        self,
        user_text: str,
        *,
        include_vision: bool,
        append_live_user: bool = False,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Build message list for LLM, fusing episodic visual memory + fresh screen/webcam frames."""
        msgs = self._snapshot_messages()
        vision_meta: list[dict[str, Any]] = []
        img_parts: list[dict[str, Any]] = []
        if include_vision:
            ep_block = self.episodic_vision.format_context_block(limit=8)
            if ep_block:
                if msgs and msgs[0].get("role") == "system":
                    msgs[0] = {"role": "system", "content": f"{msgs[0]['content']}\n\n{ep_block}"}
                else:
                    msgs.insert(0, {"role": "system", "content": ep_block})
            img_parts, vision_meta = self.vision_ring.build_multimodal_parts(max_screen=1, max_webcam=1)

        if append_live_user:
            if img_parts:
                msgs.append({"role": "user", "content": [{"type": "text", "text": user_text}, *img_parts]})
            else:
                msgs.append({"role": "user", "content": user_text})
            return msgs, vision_meta

        if img_parts and msgs and msgs[-1].get("role") == "user":
            txt = str(msgs[-1].get("content") or user_text)
            msgs[-1] = {"role": "user", "content": [{"type": "text", "text": txt}, *img_parts]}
        return msgs, vision_meta

    def _cancel_speculative(self) -> None:
        with self._spec_lock:
            self._spec_gen += 1
            if self._spec_cancel is not None:
                self._spec_cancel.set()
            self._spec_cancel = None

    def _maybe_emit_backchannel(
        self,
        kind: str = "ack",
        *,
        reason: str = "listening",
        actionable: bool = False,
    ) -> bool:
        if not self.config.get("backchannel") or self._is_ai_speaking() or self._closed:
            return False
        now = time.monotonic()
        cooldown = float(self.config.get("backchannel_cooldown_s") or 3.0)
        with self._spec_lock:
            if (now - self._last_backchannel_mono) < cooldown:
                return False
            self._last_backchannel_mono = now

        route = self.ambient.route_backchannel(actionable=actionable)
        haptic_sent = False
        if self.config.get("nitrous_mode") and route.get("emit_haptic"):
            haptic_sent = self._send_json_safe({
                "type": "backchannel.haptic",
                "pattern": route.get("haptic_pattern") or "heard",
                "ambient_mode": self.ambient.mode,
                "reason": reason,
                "actionable": bool(actionable),
            })
        if self.config.get("nitrous_mode") and not route.get("speak_audio", True):
            if haptic_sent:
                with self._spec_lock:
                    self._backchannels_sent += 1
            return haptic_sent

        clip = self.backchannel_bank.next_clip(
            self.tts_dispatch_fn,
            voice=str(self.config.get("voice") or "chatterbox:aither"),
            kind=kind,
            speed=float(self.config.get("speed") or 1.0),
            allow_synth=True,
        )
        if clip is None:
            return haptic_sent
        with self._spec_lock:
            self._backchannels_sent += 1
        # Feed outgoing backchannel WAV into C NLMS AEC far-end reference ring!
        if self.config.get("aec") and clip.get("audio_bytes"):
            self.dsp.feed_far_end_wav(clip["audio_bytes"])
        sent = self._send_json_safe({
            "type": "backchannel.audio",
            "phrase": clip["phrase"],
            "kind": clip.get("kind", kind),
            "reason": reason,
            "voice": clip["voice"],
            "audio_base64": clip["audio_base64"],
            "sample_rate": clip["sample_rate"],
            "duration_s": clip["duration_s"],
            "cached": bool(clip.get("cached")),
            "ambient_mode": self.ambient.mode,
        })
        if sent and self.config.get("binary_audio") and clip.get("audio_bytes"):
            with self._emit_lock:
                if not self._closed and not self.ws.closed:
                    try:
                        self.ws.send_binary(clip["audio_bytes"])
                    except Exception:
                        pass
        return sent or haptic_sent

    def _schedule_speculative_pass(
        self,
        pcm16_bytes: bytes,
        duration_s: float,
        silence_s: float,
        *,
        trigger: str,
    ) -> None:
        if self._closed or not pcm16_bytes or self.whisper_engine is None:
            return
        if not (self.config.get("speculative") or self.config.get("backchannel") or self.config.get("rant_mode")):
            return
        with self._spec_lock:
            if self._spec_busy and trigger == "speech_tick":
                # Coalesce overlapping ticks so rolling Whisper never queues up
                return
            self._spec_gen += 1
            gen = self._spec_gen
            if self._spec_cancel is not None:
                self._spec_cancel.set()
            spec_cancel = threading.Event()
            self._spec_cancel = spec_cancel
            self._spec_busy = True
            cfg_snap = dict(self.config)
            prior_segs = list(self._rant_segments)
        th = threading.Thread(
            target=self._run_speculative_worker,
            args=(gen, spec_cancel, cfg_snap, pcm16_bytes, duration_s, silence_s, trigger, prior_segs),
            daemon=True,
            name=f"awzeal-spec-{self.session_id}-{gen}",
        )
        th.start()

    def _run_speculative_worker(
        self,
        gen: int,
        spec_cancel: threading.Event,
        cfg: dict[str, Any],
        pcm16_bytes: bytes,
        duration_s: float,
        silence_s: float,
        trigger: str,
        prior_segs: list[str],
    ) -> None:
        try:
            if spec_cancel.is_set() or self._closed:
                return
            # Pillar #2: bounded O(1) sliding Whisper tail window on long rants
            if cfg.get("nitrous_mode"):
                tail_pcm, _ = self.rant_tracker.slice_tail_pcm16(pcm16_bytes)
                stt_in = tail_pcm if len(tail_pcm) >= 640 else pcm16_bytes
            else:
                stt_in = pcm16_bytes
            partial_seg, stt_ms = self._transcribe_audio(stt_in, cfg["language"])
            if spec_cancel.is_set() or self._closed or not partial_seg:
                return
            if cfg.get("nitrous_mode"):
                tracked_full, _locked = self.rant_tracker.update_tail_transcript(
                    partial_seg,
                    len(pcm16_bytes) // 2,
                    force_lock=(trigger == "micro_pause"),
                )
                combined = " ".join(prior_segs + ([tracked_full] if tracked_full else [partial_seg])).strip()
                warm_cand = self.rant_tracker.kv_warm_candidate()
                if warm_cand and callable(self.kv_warm_fn) and not self._is_ai_speaking():
                    try:
                        warm_msgs, _ = self._build_turn_messages(warm_cand, include_vision=False, append_live_user=True)
                        reused = int(self.kv_warm_fn(warm_msgs) or 0)
                        self.rant_tracker.mark_kv_warmed(warm_cand, reused_tokens=reused)
                        self._send_json_safe({
                            "type": "kv.warmed",
                            "chars": len(warm_cand),
                            "reused_tokens": reused,
                        })
                    except Exception:
                        pass
            else:
                combined = " ".join(prior_segs + [partial_seg]).strip()
            with self._spec_lock:
                prev = self._spec_partial_text
                self._spec_partial_text = combined
                self._speculative_runs += 1
            delta = combined[len(prev):].strip() if prev and combined.startswith(prev) else partial_seg
            gate = evaluate_turn_decision(
                combined,
                silence_s=silence_s,
                duration_s=duration_s,
                rant_mode=bool(cfg.get("rant_mode")),
            )
            pros_snap = dict(self._last_prosody)
            eot_prob = compute_fused_eot_probability(
                text_decision=gate["decision"],
                prosody_eot=float(pros_snap.get("eot_prosody_score", 0.5)),
                pause_ms=silence_s * 1000.0,
                hangover_ms=float(self.vad.silence_hangover_ms),
                actionable=bool(gate.get("actionable")),
            )
            self._last_eot_prob = eot_prob
            gate["eot_prob"] = eot_prob
            self._send_json_safe({
                "type": "stt.partial",
                "text": combined,
                "delta": delta,
                "trigger": trigger,
                "latency_ms": round(stt_ms, 2),
                "duration_s": round(duration_s, 3),
                "turn_decision": gate,
                "prosody": pros_snap if cfg.get("nitrous_mode") else None,
            })

            # Pillar #4: Plane-1 speculative probe & reversibility tier emitter (zero execution inside awzeal-core)
            probe_plan = self.probe_planner.plan(combined) if cfg.get("nitrous_mode") else {"tier": 0, "probes": [], "new_probes": [], "requires_approval": False, "irreversible_verbs": []}
            if gate.get("actionable") or probe_plan.get("new_probes") or probe_plan.get("requires_approval"):
                self._send_json_safe({
                    "type": "intent.speculative",
                    "text": combined,
                    "delta": delta,
                    "decision": gate["decision"],
                    "reason": gate["reason"],
                    "actionable": bool(gate.get("actionable") or probe_plan.get("probes")),
                    "action_tier": probe_plan["tier"],
                    "probes": probe_plan["probes"],
                    "new_probes": probe_plan["new_probes"],
                    "requires_approval": probe_plan["requires_approval"],
                    "irreversible_verbs": probe_plan["irreversible_verbs"],
                    "vision_seq": self.vision_ring.seq,
                })
                if probe_plan.get("requires_approval"):
                    self._send_json_safe({
                        "type": "action.approval_required",
                        "tier": 2,
                        "text": combined,
                        "verbs": probe_plan["irreversible_verbs"],
                    })

            # Subtle 0ms human listening affirmation / haptic tick on micro-pauses inside a rant
            if trigger == "micro_pause" and cfg.get("backchannel") and gate["decision"] in ("BACKCHANNEL", "HOLD"):
                if gate["word_count"] >= 4:
                    self._maybe_emit_backchannel(
                        kind=gate["backchannel_kind"],
                        reason=gate["reason"],
                        actionable=bool(gate.get("actionable") or probe_plan.get("probes")),
                    )

            # Speculatively warm KV + draft response while the user is still talking!
            if cfg.get("speculative") and gate["word_count"] >= 3 and not self._is_ai_speaking():
                norm_in = _normalize_spec_text(combined)
                vis_seq = self.vision_ring.seq
                with self._spec_lock:
                    already_drafted = (
                        self._spec_draft_norm_input == norm_in
                        and self._spec_draft_vision_seq == vis_seq
                        and bool(self._spec_draft_chunks)
                    )
                if not already_drafted and not spec_cancel.is_set():
                    spec_msgs, vmeta = self._build_turn_messages(
                        combined,
                        include_vision=bool(cfg.get("vision")),
                        append_live_user=True,
                    )
                    draft_chunks: list[str] = []
                    t_d0 = time.monotonic()
                    for ch in self._iter_llm_chunks(spec_msgs, spec_cancel):
                        if spec_cancel.is_set() or self._closed or self._is_ai_speaking():
                            return
                        if ch.strip():
                            draft_chunks.append(ch.strip())
                    if draft_chunks and not spec_cancel.is_set():
                        with self._spec_lock:
                            if gen == self._spec_gen:
                                self._spec_draft_chunks = list(draft_chunks)
                                self._spec_draft_norm_input = norm_in
                                self._spec_draft_vision_seq = vis_seq
                        self._send_json_safe({
                            "type": "speculative.draft",
                            "input_text": combined,
                            "draft_text": " ".join(draft_chunks),
                            "chunks": len(draft_chunks),
                            "vision_frames": len(vmeta),
                            "latency_ms": round((time.monotonic() - t_d0) * 1000.0, 2),
                        })
        except Exception:
            pass
        finally:
            with self._spec_lock:
                if gen == self._spec_gen:
                    self._spec_busy = False

    def _run_parallel_self_listen(
        self,
        *,
        turn_id: str,
        cancel_evt: threading.Event,
        chunk_idx: int,
        chunk_text: str,
        wav_bytes: bytes,
        cfg: dict[str, Any],
    ) -> None:
        """Listen to our own outgoing WAV in parallel via libawzeal_phoneme.so and self-correct live if off."""
        if not wav_bytes or self.phoneme_engine is None or cancel_evt.is_set() or self._closed:
            return
        verify_fn = getattr(self.phoneme_engine, "verify_text", None) or getattr(self.phoneme_engine, "verify", None)
        if not callable(verify_fn):
            return
        try:
            verdict = _invoke_with_supported_kwargs(verify_fn, wav_bytes, expected_text=chunk_text, text=chunk_text)
            if hasattr(verdict, "to_dict"):
                verdict = verdict.to_dict()
            if not isinstance(verdict, dict) or verdict.get("passed") is not False:
                return
            with self._spec_lock:
                self._self_corrections += 1
            hint = str(verdict.get("repair_hint") or "").strip()
            failed_tokens = verdict.get("failed_tokens") or []
            details = hint or "; ".join(
                f"{ft.get('token', '?')}: {ft.get('reason', 'failed')}"
                for ft in failed_tokens
                if isinstance(ft, dict)
            ) or "live self-listen pronunciation mismatch"
            note = f"[SELF_LISTEN_CORRECTION] Chunk {chunk_idx} ({chunk_text!r}) drifted while speaking: {details}"
            self._append_history("system", note)
            self._send_json_safe({
                "type": "self.correction",
                "turn_id": turn_id,
                "chunk_index": chunk_idx,
                "text": chunk_text,
                "verdict": verdict,
                "note": note,
                "parallel": True,
            })
            if cfg.get("inline_self_repair") and not cancel_evt.is_set() and not self._closed:
                repair_phrase = f"Sorry, {chunk_text}"
                rep_out = self._synthesize_chunk(repair_phrase, {**cfg, "ear_qa": "off", "max_rerolls": 0})
                rep_b64 = rep_out.get("audio_base64")
                if not rep_b64 and isinstance(rep_out.get("audio_bytes"), (bytes, bytearray)):
                    rep_b64 = base64.b64encode(bytes(rep_out["audio_bytes"])).decode("ascii")
                if rep_b64:
                    self._send_json_safe({
                        "type": "tts.chunk",
                        "turn_id": turn_id,
                        "chunk_index": chunk_idx,
                        "text": repair_phrase,
                        "audio_base64": rep_b64,
                        "sample_rate": int(rep_out.get("sample_rate") or 24000),
                        "duration_s": round(float(rep_out.get("duration_s") or 0.6), 4),
                        "voice": str(rep_out.get("voice") or cfg["voice"]),
                        "backend": str(rep_out.get("backend") or ""),
                        "self_repair": True,
                        "ear_verdict": None,
                        "phones": [],
                    })
        except Exception:
            pass

    def _handle_vision_frame(
        self,
        source: str,
        raw_bytes: bytes,
        *,
        mime: str | None = None,
        ts: float | None = None,
        summary: str = "",
    ) -> None:
        src = str(source or "screen").strip().lower()
        if src not in ("screen", "webcam"):
            src = "screen"
        if self.config.get("nitrous_mode") and not self.episodic_vision.is_open(src):
            self._send_json_safe({
                "type": "vision.dropped",
                "source": src,
                "reason": "shutter_closed",
                "shutter": self.episodic_vision.shutter_state(),
            })
            return
        if not self.config.get("vision"):
            # Auto-enable vision cleanly if the client explicitly streams frames
            self.config["vision"] = True
        try:
            info = self.vision_ring.push(src, raw_bytes, mime=mime, ts=ts)
        except Exception as exc:
            self._send_json_safe({"type": "error", "stage": "vision", "message": str(exc)})
            return
        ep = None
        if self.config.get("nitrous_mode"):
            ep = self.episodic_vision.record_frame_event(src, raw_bytes, summary=summary)
        self._send_json_safe({
            "type": "vision.accepted",
            **info,
            "episodic_logged": ep is not None,
            "shutter": self.episodic_vision.shutter_state(),
        })

    def _handle_action_result(self, msg: dict[str, Any]) -> None:
        tool = str(msg.get("tool") or msg.get("probe") or "action").strip()[:64]
        action_id = str(msg.get("action_id") or tool).strip()[:64]
        summary = str(msg.get("summary") or msg.get("output") or "").strip()[:800]
        ok = bool(msg.get("ok", True))
        tier = int(msg.get("tier") or 0)
        if not summary:
            self._send_json_safe({"type": "error", "message": "action.result requires non-empty 'summary'"})
            return
        self.truth_gate.update_action(action_id, status="done" if ok else "failed", ok=ok, summary=summary)
        note = f"[BACKGROUND_ACTION_RESULT tool={tool} ok={ok} tier={tier}] {summary}"
        self._append_history("system", note)
        with self._spec_lock:
            self._action_results_ingested += 1
        self._send_json_safe({
            "type": "action.result.ack",
            "action_id": action_id,
            "tool": tool,
            "tier": tier,
            "ok": ok,
            "summary": summary,
        })

    def _append_history(self, role: str, content: str) -> None:
        with self._history_lock:
            self.history.append({"role": role, "content": content})

    def _start_turn(
        self,
        *,
        pcm16_bytes: bytes | None = None,
        duration_s: float = 0.0,
        text_input: str | None = None,
    ) -> str:
        # Cancel any prior turn cleanly before launching a new turn
        with self._turn_lock:
            if self._active_cancel is not None:
                self._active_cancel.set()
            self._turn_seq += 1
            turn_id = f"{self.session_id}-t{self._turn_seq}"
            cancel_evt = threading.Event()
            self._active_turn_id = turn_id
            self._active_cancel = cancel_evt
            self._ai_speaking = True
            cfg_snapshot = dict(self.config)
        self.vad.set_ai_speaking(True)

        th = threading.Thread(
            target=self._run_turn_worker,
            args=(turn_id, cancel_evt, cfg_snapshot, pcm16_bytes, duration_s, text_input),
            daemon=True,
            name=f"awzeal-{turn_id}",
        )
        with self._turn_lock:
            self._active_thread = th
        th.start()
        return turn_id

    def _finish_turn_state(self, turn_id: str) -> None:
        with self._turn_lock:
            if self._active_turn_id == turn_id:
                self._ai_speaking = False
                self._active_turn_id = None
                self._active_cancel = None
        if not self._is_ai_speaking():
            self.vad.set_ai_speaking(False)

    def _transcribe_audio(self, pcm16_bytes: bytes, language: str) -> tuple[str, float]:
        if self.whisper_engine is None:
            raise RuntimeError("Whisper STT engine is not configured")
        wav_bytes = pcm16_to_wav(pcm16_bytes, sample_rate=self.vad.sample_rate)
        t0 = time.monotonic()

        audio_sched = getattr(self.plane, "audio_scheduler", None) if self.plane is not None else None
        fn = self.whisper_engine.transcribe
        try:
            sig = inspect.signature(fn)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            params = {}
            has_var_kw = True

        if audio_sched is not None and (has_var_kw or "scheduler" in params):
            out = _invoke_with_supported_kwargs(
                fn,
                wav_bytes,
                language=language,
                scheduler=audio_sched,
                lane=0,
            )
        elif audio_sched is not None:
            ok, _ = audio_sched.acquire(0)
            if not ok:
                raise TimeoutError("audio microscheduler queue timeout")
            try:
                out = _invoke_with_supported_kwargs(fn, wav_bytes, language=language)
            finally:
                audio_sched.release()
        else:
            out = _invoke_with_supported_kwargs(fn, wav_bytes, language=language)

        lat_ms = (time.monotonic() - t0) * 1000.0
        if self.plane is not None and hasattr(self.plane, "record_audio_latency"):
            try:
                self.plane.record_audio_latency("whisper", lat_ms)
            except Exception:
                pass
        if isinstance(out, dict):
            text = str(out.get("text") or "").strip()
        else:
            text = str(out or "").strip()
        return text, lat_ms

    def _iter_llm_chunks(
        self,
        messages: list[dict[str, str]],
        cancel_evt: threading.Event,
    ) -> Iterator[str]:
        """Run llm_fn (blocking string OR streaming token iterator) and yield speech chunks."""
        res = _invoke_with_supported_kwargs(
            self.llm_fn,
            messages,
            cancel_event=cancel_evt,
            cancel_check=cancel_evt.is_set,
        )
        if isinstance(res, str):
            for ch in split_speech_chunks(res):
                if cancel_evt.is_set() or self._closed:
                    return
                yield ch
            return

        if isinstance(res, dict):
            txt = str(res.get("text") or res.get("content") or "")
            for ch in split_speech_chunks(txt):
                if cancel_evt.is_set() or self._closed:
                    return
                yield ch
            return

        # Streaming token/delta iterator
        chunker = SentenceChunker()
        try:
            for item in res:
                if cancel_evt.is_set() or self._closed:
                    return
                tok = item[0] if isinstance(item, tuple) else str(item)
                for ch in chunker.feed(tok):
                    if cancel_evt.is_set() or self._closed:
                        return
                    yield ch
            if not cancel_evt.is_set() and not self._closed:
                for ch in chunker.flush():
                    if cancel_evt.is_set() or self._closed:
                        return
                    yield ch
        finally:
            if hasattr(res, "close"):
                try:
                    res.close()
                except Exception:
                    pass

    def _synthesize_chunk(
        self,
        chunk_text: str,
        cfg: dict[str, Any],
    ) -> dict[str, Any]:
        out = _invoke_with_supported_kwargs(
            self.tts_dispatch_fn,
            chunk_text,
            voice=cfg["voice"],
            ear_qa=cfg["ear_qa"],
            max_rerolls=cfg["max_rerolls"],
            return_phonemes=cfg["return_phonemes"],
            phoneme_engine=self.phoneme_engine,
            speed=cfg["speed"],
        )
        if not isinstance(out, dict):
            return {"ok": False, "error": "tts_dispatch_fn returned non-dict"}
        return dict(out)

    def _run_turn_worker(
        self,
        turn_id: str,
        cancel_evt: threading.Event,
        cfg: dict[str, Any],
        pcm16_bytes: bytes | None,
        duration_s: float,
        text_input: str | None,
    ) -> None:
        t_turn0 = time.monotonic()
        chunks_sent = 0
        total_audio_dur = 0.0
        any_ear_failed = False
        any_ear_checked = False
        assistant_chunks: list[str] = []

        try:
            # 1. Resolve user text (STT for audio turns, direct text for text_turn)
            self._cancel_speculative()
            if text_input is not None:
                user_text = text_input.strip()
            else:
                if not pcm16_bytes:
                    return
                self._last_utterance_pcm16 = pcm16_bytes
                # Pillar #3: Speaker voiceprint verification / auto-enrollment
                if cfg.get("nitrous_mode") and self.voiceprint.mode != "off":
                    vp_vec = self.dsp.extract_voiceprint(pcm16_bytes)
                    vp_res = self.voiceprint.verify_or_enroll(vp_vec, duration_s=duration_s)
                    if not vp_res.get("accepted", True):
                        self._send_turn_json(
                            turn_id,
                            cancel_evt,
                            {
                                "type": "voiceprint.rejected",
                                "turn_id": turn_id,
                                "similarity": vp_res.get("similarity"),
                                "threshold": self.voiceprint.threshold,
                            },
                        )
                        return
                user_text, stt_ms = self._transcribe_audio(pcm16_bytes, cfg["language"])
                if cancel_evt.is_set() or self._closed:
                    return
                self._send_turn_json(
                    turn_id,
                    cancel_evt,
                    {
                        "type": "stt.final",
                        "turn_id": turn_id,
                        "text": user_text,
                        "latency_ms": round(stt_ms, 2),
                        "duration_s": round(duration_s, 3),
                        "language": cfg["language"],
                    },
                )

            # In rant_mode, merge any preserved pre-audio segments into one unified rant utterance
            with self._spec_lock:
                pending_segs = list(self._rant_segments)
                self._rant_segments.clear()
                self._spec_partial_text = ""
                cached_draft_chunks = list(self._spec_draft_chunks)
                cached_draft_norm = self._spec_draft_norm_input
                cached_draft_vseq = self._spec_draft_vision_seq
                self._spec_draft_chunks.clear()
                self._spec_draft_norm_input = ""
                self._spec_draft_vision_seq = -1
            self.rant_tracker.reset()
            self.probe_planner.reset_turn()
            if cfg.get("nitrous_mode"):
                self.brier.on_commit(self._last_eot_prob)

            if pending_segs:
                if user_text:
                    user_text = " ".join(pending_segs + [user_text]).strip()
                else:
                    user_text = " ".join(pending_segs).strip()

            if not user_text:
                total_ms = round((time.monotonic() - t_turn0) * 1000.0, 2)
                self._send_turn_json(
                    turn_id,
                    cancel_evt,
                    {"type": "turn.done", "turn_id": turn_id, "total_ms": total_ms, "chunks": 0, "empty": True},
                )
                return

            with self._turn_lock:
                if self._active_turn_id == turn_id:
                    self._active_turn_user_text = user_text
                    self._active_turn_spoke = False

            self._append_history("user", user_text)
            cur_vision_seq = self.vision_ring.seq
            messages, vision_meta = self._build_turn_messages(
                user_text,
                include_vision=bool(cfg.get("vision")),
                append_live_user=False,
            )

            spec_hit = (
                bool(cfg.get("speculative"))
                and bool(cached_draft_chunks)
                and cached_draft_norm == _normalize_spec_text(user_text)
                and cached_draft_vseq == cur_vision_seq
            )
            if spec_hit:
                with self._spec_lock:
                    self._speculative_hits += 1

            if cfg.get("rant_mode") or cfg.get("speculative") or vision_meta:
                self._send_turn_json(
                    turn_id,
                    cancel_evt,
                    {
                        "type": "intent.commit",
                        "turn_id": turn_id,
                        "text": user_text,
                        "actionable": bool(_ACTION_VERBS_RE.search(user_text)),
                        "speculative_hit": spec_hit,
                        "vision_frames": vision_meta,
                    },
                )

            # 2. Stream LLM (or 0ms speculative draft reuse!) -> Clause/Sentence Chunks -> TTS + Ear QA
            chunk_iter = iter(cached_draft_chunks) if spec_hit else self._iter_llm_chunks(messages, cancel_evt)
            for chunk_idx, chunk_text in enumerate(chunk_iter):
                if cancel_evt.is_set() or self._closed:
                    return
                if not chunk_text.strip():
                    continue

                # Pillar #6: Truth-Grounding Gate (never bluff "deployed/done" while Plane 2 is pending/failed)
                if cfg.get("nitrous_mode") and cfg.get("truth_grounding", True):
                    chunk_text, tg_info = self.truth_gate.gate_spoken_text(chunk_text)
                    if tg_info.get("triggered"):
                        self._send_turn_json(
                            turn_id,
                            cancel_evt,
                            {
                                "type": "truth.gated",
                                "turn_id": turn_id,
                                "chunk_index": chunk_idx,
                                "text": chunk_text,
                                **tg_info,
                            },
                        )

                # Pillar #8: Ambient reply audio routing (e.g. meeting mode -> text + haptic only)
                reply_route = self.ambient.route_reply() if cfg.get("nitrous_mode") else {"speak_audio": True}
                if not reply_route.get("speak_audio", True):
                    self._send_turn_json(
                        turn_id,
                        cancel_evt,
                        {
                            "type": "tts.chunk",
                            "turn_id": turn_id,
                            "chunk_index": chunk_idx,
                            "text": chunk_text,
                            "audio_base64": "",
                            "sample_rate": 24000,
                            "duration_s": 0.0,
                            "voice": str(cfg["voice"]),
                            "backend": "ambient_muted",
                            "latency_ms": 0.0,
                            "speculative_hit": spec_hit,
                            "ambient_muted": True,
                            "ear_verdict": None,
                            "phones": [],
                        },
                    )
                    if reply_route.get("emit_haptic"):
                        self._send_turn_json(
                            turn_id,
                            cancel_evt,
                            {"type": "backchannel.haptic", "pattern": reply_route.get("haptic_pattern") or "confirm", "ambient_mode": self.ambient.mode},
                        )
                    assistant_chunks.append(chunk_text)
                    chunks_sent += 1
                    continue

                t_tts0 = time.monotonic()
                tts_out = self._synthesize_chunk(chunk_text, cfg)
                tts_ms = round((time.monotonic() - t_tts0) * 1000.0, 2)

                if cancel_evt.is_set() or self._closed:
                    return
                if tts_out.get("ok") is False:
                    self._send_turn_json(
                        turn_id,
                        cancel_evt,
                        {
                            "type": "error",
                            "turn_id": turn_id,
                            "stage": "tts",
                            "message": str(tts_out.get("error") or "TTS synthesis failed"),
                        },
                    )
                    continue

                wav_bytes = tts_out.get("audio_bytes")
                audio_b64 = tts_out.get("audio_base64")
                if isinstance(wav_bytes, bytearray):
                    wav_bytes = bytes(wav_bytes)
                if isinstance(wav_bytes, bytes) and wav_bytes:
                    if not isinstance(audio_b64, str) or not audio_b64:
                        audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
                elif isinstance(audio_b64, str) and audio_b64:
                    try:
                        wav_bytes = base64.b64decode(audio_b64.split(",", 1)[-1])
                    except Exception:
                        wav_bytes = b""
                else:
                    wav_bytes = b""
                    audio_b64 = ""

                # Pillar #6: Sub-millisecond C Waveform QA Gate (catches TRT cutoff / silence / clipping)
                waveform_qa = None
                if cfg.get("nitrous_mode") and cfg.get("waveform_qa", True) and wav_bytes:
                    waveform_qa = self.dsp.verify_wav_qa(wav_bytes, chunk_text)
                    if not waveform_qa.get("ok") and not cancel_evt.is_set() and not self._closed:
                        # One clean auto-reroll on abrupt truncation / silent output
                        if any(r in ("truncated", "silent", "clipped") for r in (waveform_qa.get("reasons") or [])):
                            reroll_out = self._synthesize_chunk(chunk_text, {**cfg, "ear_qa": "off", "max_rerolls": 0})
                            rr_wav = reroll_out.get("audio_bytes")
                            rr_b64 = reroll_out.get("audio_base64")
                            if isinstance(rr_wav, bytearray):
                                rr_wav = bytes(rr_wav)
                            if (not rr_wav) and isinstance(rr_b64, str) and rr_b64:
                                try:
                                    rr_wav = base64.b64decode(rr_b64.split(",", 1)[-1])
                                except Exception:
                                    rr_wav = b""
                            if isinstance(rr_wav, bytes) and rr_wav:
                                rr_qa = self.dsp.verify_wav_qa(rr_wav, chunk_text)
                                if rr_qa.get("ok") or len(rr_qa.get("reasons") or []) < len(waveform_qa.get("reasons") or []):
                                    wav_bytes = rr_wav
                                    audio_b64 = rr_b64 if (isinstance(rr_b64, str) and rr_b64) else base64.b64encode(rr_wav).decode("ascii")
                                    tts_out = reroll_out
                                    waveform_qa = {**rr_qa, "rerolled": True}
                                    self._waveform_qa_rerolls += 1

                # Pillar #1: Feed outgoing TTS WAV into C NLMS AEC far-end reference ring!
                if cfg.get("aec") and wav_bytes:
                    self.dsp.feed_far_end_wav(wav_bytes)

                sample_rate = int(tts_out.get("sample_rate") or 24000)
                chunk_dur = tts_out.get("duration_s")
                if chunk_dur is not None:
                    chunk_dur = round(float(chunk_dur), 4)
                    total_audio_dur += chunk_dur
                ear_verdict = tts_out.get("ear_verdict")
                if hasattr(ear_verdict, "to_dict"):
                    ear_verdict = ear_verdict.to_dict()
                if not isinstance(ear_verdict, dict):
                    ear_verdict = None
                phones = tts_out.get("phones")
                if not isinstance(phones, list):
                    phones = []

                chunk_msg: dict[str, Any] = {
                    "type": "tts.chunk",
                    "turn_id": turn_id,
                    "chunk_index": chunk_idx,
                    "text": chunk_text,
                    "audio_base64": audio_b64,
                    "sample_rate": sample_rate,
                    "duration_s": chunk_dur,
                    "voice": str(tts_out.get("voice") or cfg["voice"]),
                    "backend": str(tts_out.get("backend") or ""),
                    "latency_ms": float(tts_out.get("latency_ms") or tts_ms),
                    "speculative_hit": spec_hit,
                    "ear_verdict": ear_verdict,
                    "waveform_qa": waveform_qa,
                    "phones": phones,
                }
                if not self._send_turn_json(turn_id, cancel_evt, chunk_msg):
                    return
                if cfg.get("binary_audio") and wav_bytes:
                    if not self._send_turn_binary(turn_id, cancel_evt, wav_bytes):
                        return

                with self._turn_lock:
                    if self._active_turn_id == turn_id:
                        self._active_turn_spoke = True

                assistant_chunks.append(chunk_text)
                chunks_sent += 1

                # Simultaneous parallel self-listening when TTS did not already run blocking Ear QA
                if (
                    cfg.get("self_listen_live")
                    and ear_verdict is None
                    and wav_bytes
                    and self.phoneme_engine is not None
                ):
                    threading.Thread(
                        target=self._run_parallel_self_listen,
                        kwargs={
                            "turn_id": turn_id,
                            "cancel_evt": cancel_evt,
                            "chunk_idx": chunk_idx,
                            "chunk_text": chunk_text,
                            "wav_bytes": wav_bytes,
                            "cfg": cfg,
                        },
                        daemon=True,
                        name=f"awzeal-selfear-{turn_id}-{chunk_idx}",
                    ).start()

                # Ear QA failure -> inject [EAR_QA_SELF_CORRECTION] into session history & notify client
                if isinstance(ear_verdict, dict) and "passed" in ear_verdict:
                    any_ear_checked = True
                    if ear_verdict.get("passed") is False:
                        any_ear_failed = True
                        with self._spec_lock:
                            self._self_corrections += 1
                        failed_tokens = ear_verdict.get("failed_tokens") or []
                        hint = str(ear_verdict.get("repair_hint") or "").strip()
                        details = hint or "; ".join(
                            f"{ft.get('token', '?')}: {ft.get('reason', 'failed')}"
                            for ft in failed_tokens
                            if isinstance(ft, dict)
                        ) or "pronunciation verification failed"
                        note = (
                            f"[EAR_QA_SELF_CORRECTION] Chunk {chunk_idx} ({chunk_text!r}) "
                            f"failed Ear QA: {details}"
                        )
                        self._append_history("system", note)
                        self._send_turn_json(
                            turn_id,
                            cancel_evt,
                            {
                                "type": "ear.self_correction",
                                "turn_id": turn_id,
                                "chunk_index": chunk_idx,
                                "text": chunk_text,
                                "verdict": ear_verdict,
                                "note": note,
                            },
                        )

            if assistant_chunks:
                self._append_history("assistant", " ".join(assistant_chunks))
            self._save_nitrous_snapshot()

            if cancel_evt.is_set() or self._closed:
                return

            total_ms = round((time.monotonic() - t_turn0) * 1000.0, 2)
            self._turns_completed += 1
            self._send_turn_json(
                turn_id,
                cancel_evt,
                {
                    "type": "turn.done",
                    "turn_id": turn_id,
                    "total_ms": total_ms,
                    "chunks": chunks_sent,
                    "duration_s": round(total_audio_dur, 4),
                    "speculative_hit": spec_hit,
                    "vision_frames": len(vision_meta),
                    "cancelled": False,
                },
            )
            if self.plane is not None and hasattr(self.plane, "record_duplex_turn"):
                try:
                    self.plane.record_duplex_turn(
                        self.session_id,
                        turn_id=turn_id,
                        latency_ms=total_ms,
                        voice=cfg["voice"],
                        ear_qa=cfg["ear_qa"],
                        ear_passed=(not any_ear_failed) if any_ear_checked else None,
                        chunks=chunks_sent,
                        duration_s=round(total_audio_dur, 4),
                        cancelled=False,
                    )
                except Exception:
                    pass
        except Exception as exc:
            if not cancel_evt.is_set() and not self._closed:
                self._send_turn_json(
                    turn_id,
                    cancel_evt,
                    {
                        "type": "error",
                        "turn_id": turn_id,
                        "message": str(exc),
                    },
                )
        finally:
            self._finish_turn_state(turn_id)

    def _handle_vad_events(self, events: list[VadEvent]) -> None:
        for ev in events:
            if ev.type == "barge_in":
                if self.config.get("nitrous_mode") and self.brier.on_user_speech_start():
                    self._sync_vad_rant_tuning()
                if self.config.get("barge_in", True) and self._is_ai_speaking():
                    self._cancel_active_turn(reason="vad_barge_in")
            elif ev.type == "speech_start":
                if self.config.get("nitrous_mode") and self.brier.on_user_speech_start():
                    self._sync_vad_rant_tuning()
                self._send_json_safe({
                    "type": "vad.speech_start",
                    "rms_db": ev.rms_db,
                    "speech_ratio": ev.speech_ratio,
                    "timestamp_s": ev.timestamp_s,
                })
                if self.config.get("barge_in", True) and self._is_ai_speaking():
                    self._cancel_active_turn(reason="vad_speech_start")
            elif ev.type == "speech_tick":
                if ev.pcm16_bytes and not self._is_ai_speaking():
                    self._schedule_speculative_pass(ev.pcm16_bytes, ev.duration_s, 0.0, trigger="speech_tick")
            elif ev.type == "micro_pause":
                if ev.pcm16_bytes and not self._is_ai_speaking():
                    sil_s = float(getattr(self.vad, "micro_pause_ms", 320)) / 1000.0
                    self._schedule_speculative_pass(ev.pcm16_bytes, ev.duration_s, sil_s, trigger="micro_pause")
            elif ev.type == "speech_end":
                self._send_json_safe({
                    "type": "vad.speech_end",
                    "duration_s": ev.duration_s,
                })
                if ev.pcm16_bytes:
                    self._start_turn(pcm16_bytes=ev.pcm16_bytes, duration_s=ev.duration_s)

    def _handle_text_message(self, raw_text: str) -> None:
        try:
            msg = json.loads(raw_text)
        except Exception as exc:
            self._send_json_safe({"type": "error", "message": f"Invalid JSON control frame: {exc}"})
            return
        if not isinstance(msg, dict):
            self._send_json_safe({"type": "error", "message": "Control frame must be a JSON object"})
            return

        mtype = str(msg.get("type") or "").strip().lower()
        if mtype == "config":
            self._apply_config(msg)
        elif mtype in ("text_turn", "text"):
            txt = str(msg.get("text") or "").strip()
            if not txt:
                self._send_json_safe({"type": "error", "message": "text_turn requires non-empty 'text'"})
                return
            if self.config.get("barge_in", True) and self._is_ai_speaking():
                self._cancel_active_turn(reason="text_turn_barge_in")
            self._start_turn(text_input=txt)
        elif mtype == "rant.append":
            txt = str(msg.get("text") or "").strip()
            if not txt:
                self._send_json_safe({"type": "error", "message": "rant.append requires non-empty 'text'"})
                return
            with self._spec_lock:
                self._rant_segments.append(txt)
                combined = " ".join(self._rant_segments).strip()
            gate = evaluate_turn_decision(combined, silence_s=0.35, duration_s=0.0, rant_mode=True)
            probe_plan = self.probe_planner.plan(combined) if self.config.get("nitrous_mode") else {"tier": 0, "probes": [], "new_probes": [], "requires_approval": False, "irreversible_verbs": []}
            self._send_json_safe({"type": "stt.partial", "text": combined, "delta": txt, "trigger": "rant.append", "turn_decision": gate})
            if gate.get("actionable") or probe_plan.get("new_probes") or probe_plan.get("requires_approval"):
                self._send_json_safe({
                    "type": "intent.speculative",
                    "text": combined,
                    "delta": txt,
                    "decision": gate["decision"],
                    "reason": gate["reason"],
                    "actionable": bool(gate.get("actionable") or probe_plan.get("probes")),
                    "action_tier": probe_plan["tier"],
                    "probes": probe_plan["probes"],
                    "new_probes": probe_plan["new_probes"],
                    "requires_approval": probe_plan["requires_approval"],
                    "irreversible_verbs": probe_plan["irreversible_verbs"],
                    "vision_seq": self.vision_ring.seq,
                })
                if probe_plan.get("requires_approval"):
                    self._send_json_safe({
                        "type": "action.approval_required",
                        "tier": 2,
                        "text": combined,
                        "verbs": probe_plan["irreversible_verbs"],
                    })
            if self.config.get("backchannel") and gate["decision"] in ("BACKCHANNEL", "HOLD") and gate["word_count"] >= 4:
                self._maybe_emit_backchannel(
                    kind=gate["backchannel_kind"],
                    reason=gate["reason"],
                    actionable=bool(gate.get("actionable") or probe_plan.get("probes")),
                )
            self._save_nitrous_snapshot()
        elif mtype == "vision.frame":
            b64 = str(msg.get("image_base64") or msg.get("data") or "").strip()
            if not b64:
                self._send_json_safe({"type": "error", "stage": "vision", "message": "vision.frame requires 'image_base64'"})
                return
            if "," in b64 and b64.lower().startswith("data:"):
                b64 = b64.split(",", 1)[1]
            try:
                raw_img = base64.b64decode(b64)
            except Exception as exc:
                self._send_json_safe({"type": "error", "stage": "vision", "message": f"Invalid base64 image: {exc}"})
                return
            self._handle_vision_frame(
                str(msg.get("source") or "screen"),
                raw_img,
                mime=str(msg.get("mime") or "").strip() or None,
                ts=msg.get("ts"),
                summary=str(msg.get("summary") or ""),
            )
        elif mtype == "action.result":
            self._handle_action_result(msg)
        elif mtype == "action.status":
            aid = str(msg.get("action_id") or msg.get("tool") or "action").strip()[:64]
            st = str(msg.get("status") or "pending").strip().lower()
            ok_v = msg.get("ok")
            self.truth_gate.update_action(aid, status=st, ok=(bool(ok_v) if ok_v is not None else None), summary=str(msg.get("summary") or ""))
            self._send_json_safe({"type": "action.status.ack", "action_id": aid, "status": st})
        elif mtype == "shutter.set":
            st = self.episodic_vision.set_shutter(
                screen=msg.get("screen") if "screen" in msg else None,
                webcam=msg.get("webcam") if "webcam" in msg else None,
            )
            self._save_nitrous_snapshot()
            self._send_json_safe({"type": "shutter.state", "shutter": st})
        elif mtype == "ambient.set":
            mode = self.ambient.set_mode(str(msg.get("mode") or "open").strip().lower())
            self.config["ambient_mode"] = mode
            self._save_nitrous_snapshot()
            self._send_json_safe({"type": "ambient.state", **self.ambient.status()})
        elif mtype == "voiceprint.mode":
            self.voiceprint.set_mode(str(msg.get("mode") or "auto").strip().lower())
            self.config["voiceprint_mode"] = self.voiceprint.mode
            self._send_json_safe({"type": "voiceprint.state", **self.voiceprint.status()})
        elif mtype == "voiceprint.clear":
            self.voiceprint.clear()
            self._send_json_safe({"type": "voiceprint.state", **self.voiceprint.status()})
        elif mtype == "voiceprint.enroll":
            src_pcm = self._last_utterance_pcm16
            if not src_pcm and hasattr(self.vad, "active_utterance_snapshot"):
                src_pcm, _ = self.vad.active_utterance_snapshot()
            vec = self.dsp.extract_voiceprint(src_pcm) if src_pcm else None
            ok_en = self.voiceprint.enroll(vec) if vec else False
            self._save_nitrous_snapshot()
            self._send_json_safe({"type": "voiceprint.state", "enrolled_now": ok_en, **self.voiceprint.status()})
        elif mtype == "session.resume":
            target_sid = str(msg.get("session_id") or "").strip()
            target_tok = str(msg.get("resume_token") or "").strip()
            snap = _GLOBAL_NITROUS_SESSIONS.resume(target_sid, target_tok)
            if snap is None:
                self._send_json_safe({"type": "session.resume_failed", "session_id": target_sid, "reason": "invalid_or_expired"})
            else:
                with self._history_lock:
                    self.history = [dict(m) for m in (snap.get("history") or []) if isinstance(m, dict)]
                with self._spec_lock:
                    self._rant_segments = [str(s) for s in (snap.get("rant_segments") or []) if str(s).strip()]
                if isinstance(snap.get("rant_tracker"), dict):
                    self.rant_tracker.restore(snap["rant_tracker"])
                if isinstance(snap.get("episodic_vision"), dict):
                    self.episodic_vision.restore(snap["episodic_vision"])
                if snap.get("voiceprint_vec"):
                    self.voiceprint.enroll(list(snap["voiceprint_vec"]))
                if snap.get("voiceprint_mode"):
                    self.voiceprint.set_mode(str(snap["voiceprint_mode"]))
                if snap.get("ambient_mode"):
                    self.config["ambient_mode"] = self.ambient.set_mode(str(snap["ambient_mode"]))
                if snap.get("brier_hangover_delta_ms") is not None:
                    self.brier.hangover_delta_ms = int(snap["brier_hangover_delta_ms"])
                    self._sync_vad_rant_tuning()
                self.session_id = target_sid
                self.resume_token = target_tok
                self._send_json_safe({
                    "type": "session.resumed",
                    "session_id": self.session_id,
                    "resume_token": self.resume_token,
                    "history_turns": len(self.history),
                    "pending_rant_segments": len(self._rant_segments),
                    "episodic_entries": len(self.episodic_vision.recent_entries(limit=24)),
                    "ambient_mode": self.ambient.mode,
                    "shutter": self.episodic_vision.shutter_state(),
                })
        elif mtype == "backchannel.warm":
            voice = str(msg.get("voice") or self.config.get("voice") or "chatterbox:aither")
            speed = float(self.config.get("speed") or 1.0)
            def _warm_bg() -> None:
                n = self.backchannel_bank.warm(self.tts_dispatch_fn, voice=voice, speed=speed)
                self._send_json_safe({"type": "backchannel.warmed", "voice": voice, "clips": n})
            threading.Thread(target=_warm_bg, daemon=True, name=f"awzeal-bcwarm-{self.session_id}").start()
        elif mtype in ("omni.status", "nitrous.status"):
            payload = self._omni_status_payload()
            if mtype == "nitrous.status":
                payload["type"] = "nitrous.status"
            self._send_json_safe(payload)
        elif mtype in ("commit", "flush"):
            events = self.vad.flush(force=True)
            if events:
                self._handle_vad_events(events)
            else:
                # Commit any text segments accumulated via rant.append even with no pending PCM
                with self._spec_lock:
                    has_rant = bool(self._rant_segments)
                if has_rant:
                    self._start_turn(text_input="")
        elif mtype in ("cancel", "barge_in"):
            self._cancel_speculative()
            cancelled_id = self._cancel_active_turn(reason="client_cancel")
            if cancelled_id is None:
                # Still acknowledge explicit cancel cleanly even when idle
                self._send_json_safe({"type": "duplex.barge_in", "turn_id": None, "reason": "client_cancel"})
        elif mtype == "ping":
            self._send_json_safe({"type": "pong", "ts": round(time.time(), 3)})
        else:
            self._send_json_safe({"type": "error", "message": f"Unknown control frame type {mtype!r}"})

    def run(self) -> None:
        """Run the continuous WebSocket duplex session until close, EOF, or error."""
        close_reason = "closed"
        if self.plane is not None and hasattr(self.plane, "register_duplex_session"):
            try:
                self.plane.register_duplex_session(self.session_id, voice=self.config["voice"])
            except Exception:
                pass

        try:
            self._send_json_safe({
                "type": "session.ready",
                "session_id": self.session_id,
                "resume_token": self.resume_token,
                "omni_mode": self.omni_mode,
                "nitrous_mode": self.nitrous_mode,
                "dsp_backend": self.dsp.backend,
                "ambient_mode": self.ambient.mode,
                "shutter": self.episodic_vision.shutter_state(),
                "sample_rate": self.vad.sample_rate,
                "frame_ms": self.vad.frame_ms,
                "channels": {"audio": OMNI_CHAN_AUDIO, "screen": OMNI_CHAN_SCREEN, "webcam": OMNI_CHAN_WEBCAM},
                "config": dict(self.config),
            })

            while not self._closed and not self.ws.closed:
                try:
                    frame = self.ws.read_frame(timeout=self.read_timeout_s)
                except socket.timeout:
                    continue
                except (WebSocketClosed, ConnectionResetError, BrokenPipeError, OSError):
                    close_reason = "eof"
                    break
                except WebSocketError:
                    close_reason = "protocol_error"
                    break

                if frame is None:
                    close_reason = "eof"
                    break

                opcode, payload = frame
                if opcode == WS_OP_CLOSE:
                    close_reason = "client_close"
                    break
                if opcode == WS_OP_BINARY:
                    chan, body, mime = split_omni_binary_frame(payload)
                    if chan in ("screen", "webcam"):
                        self._handle_vision_frame(chan, body, mime=mime)
                    else:
                        if self.config.get("nitrous_mode") and body:
                            clean_body, aec_m, pros_m = self.dsp.process_mic_pcm16(
                                body,
                                enable_aec=bool(self.config.get("aec", True)),
                                enable_prosody=bool(self.config.get("prosody_eot", True)),
                            )
                            self._last_aec = aec_m
                            self._last_prosody = pros_m
                            body_for_vad = clean_body
                        else:
                            body_for_vad = body
                        events = self.vad.feed(body_for_vad, ai_speaking=self._is_ai_speaking())
                        if events:
                            self._handle_vad_events(events)
                elif opcode == WS_OP_TEXT:
                    self._handle_text_message(payload.decode("utf-8", errors="replace"))
        finally:
            self._closed = True
            self._save_nitrous_snapshot()
            self._cancel_speculative()
            self._cancel_active_turn(reason="session_end", emit_event=False)
            with self._turn_lock:
                worker = self._active_thread
            if worker is not None and worker.is_alive():
                worker.join(timeout=2.0)
            self.dsp.close()
            self.ws.close()
            if self.plane is not None and hasattr(self.plane, "unregister_duplex_session"):
                try:
                    self.plane.unregister_duplex_session(
                        self.session_id,
                        turns=self._turns_completed,
                        barge_ins=self._barge_in_count,
                        duration_s=round(time.monotonic() - self._started_mono, 3),
                        reason=close_reason,
                    )
                except Exception:
                    pass
