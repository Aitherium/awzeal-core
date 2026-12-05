#!/usr/bin/env python3
"""awzeal_vad — Zero-PyTorch Plane 1 Real-Time Voice Activity Detection.

Fast (<0.15 ms/frame on CPU) pure-numpy + stdlib streaming VAD combining:
  - Frame RMS energy (dBFS)
  - Zero-crossing rate (ZCR)
  - Speech-band (300–3400 Hz) FFT energy ratio
  - Adaptive stationary noise floor tracking (rejects fan/HVAC hum & broadband noise)
  - Optional pluggable `prob_fn(frame_f32) -> float` hook for drop-in TRT Silero VAD `.plan`

Strict 3-Plane TCB boundary:
  - Plane 1 ONLY (stdlib + numpy; zero PyTorch, zero ONNXRuntime, zero DB/secrets/ops).
"""
from __future__ import annotations

import collections
import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


@dataclass
class VadEvent:
    """Typed streaming event emitted by EnergySpectralVAD.feed() / flush()."""

    type: str  # "speech_start" | "barge_in" | "speech_tick" | "micro_pause" | "speech_end"
    pcm16_bytes: bytes = b""
    duration_s: float = 0.0
    rms_db: float = -100.0
    speech_ratio: float = 0.0
    zcr: float = 0.0
    prob: float | None = None
    timestamp_s: float = 0.0


class EnergySpectralVAD:
    """Pure-numpy + stdlib real-time streaming VAD with pluggable neural `prob_fn` hook."""

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_ms: int = 32,
        speech_threshold_db: float = -38.0,
        min_speech_ms: int = 160,
        silence_hangover_ms: int = 550,
        pre_roll_ms: int = 160,
        barge_in_ms: int = 128,
        *,
        speech_band_hz: tuple[float, float] = (300.0, 3400.0),
        min_speech_band_ratio: float = 0.45,
        min_zcr: float = 0.005,
        max_zcr: float = 0.38,
        snr_margin_db: float = 6.0,
        initial_noise_floor_db: float = -60.0,
        noise_alpha_up: float = 0.06,
        noise_alpha_down: float = 0.18,
        max_utterance_s: float = 28.0,
        micro_pause_ms: int = 0,
        speech_tick_ms: int = 0,
        prob_fn: Callable[[np.ndarray], float] | None = None,
        prob_threshold: float = 0.5,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if frame_ms <= 0:
            raise ValueError(f"frame_ms must be positive, got {frame_ms}")

        self.sample_rate = int(sample_rate)
        self.frame_ms = int(frame_ms)
        self.frame_samples = max(16, int(round(self.sample_rate * self.frame_ms / 1000.0)))
        self.frame_bytes = self.frame_samples * 2  # 16-bit signed little-endian mono PCM

        self.speech_threshold_db = float(speech_threshold_db)
        self.min_speech_ms = max(0, int(min_speech_ms))
        self.silence_hangover_ms = max(self.frame_ms, int(silence_hangover_ms))
        self.pre_roll_ms = max(0, int(pre_roll_ms))
        self.barge_in_ms = max(self.frame_ms, int(barge_in_ms))

        self.min_speech_frames = max(1, int(math.ceil(self.min_speech_ms / float(self.frame_ms))))
        self.hangover_frames = max(1, int(math.ceil(self.silence_hangover_ms / float(self.frame_ms))))
        self.pre_roll_frames = max(0, int(math.ceil(self.pre_roll_ms / float(self.frame_ms))))
        self.barge_in_frames = max(1, int(math.ceil(self.barge_in_ms / float(self.frame_ms))))
        self.micro_pause_ms = max(0, int(micro_pause_ms))
        self.speech_tick_ms = max(0, int(speech_tick_ms))
        self.micro_pause_frames = (
            max(1, int(math.ceil(self.micro_pause_ms / float(self.frame_ms))))
            if self.micro_pause_ms > 0
            else 0
        )
        self.speech_tick_frames = (
            max(1, int(math.ceil(self.speech_tick_ms / float(self.frame_ms))))
            if self.speech_tick_ms > 0
            else 0
        )

        self.speech_band_hz = (float(speech_band_hz[0]), float(speech_band_hz[1]))
        self.min_speech_band_ratio = float(min_speech_band_ratio)
        self.min_zcr = float(min_zcr)
        self.max_zcr = float(max_zcr)
        self.snr_margin_db = float(snr_margin_db)
        self.initial_noise_floor_db = float(initial_noise_floor_db)
        self.noise_alpha_up = max(0.001, min(1.0, float(noise_alpha_up)))
        self.noise_alpha_down = max(0.001, min(1.0, float(noise_alpha_down)))
        self.max_utterance_s = max(1.0, float(max_utterance_s))

        self.prob_fn = prob_fn
        self.prob_threshold = float(prob_threshold)

        # Precompute Hann window and FFT speech-band bin slice for <0.06 ms/frame execution
        self._window = np.hanning(self.frame_samples).astype(np.float32)
        freqs = np.fft.rfftfreq(self.frame_samples, d=1.0 / float(self.sample_rate))
        band_indices = np.nonzero(
            (freqs >= self.speech_band_hz[0]) & (freqs <= self.speech_band_hz[1])
        )[0]
        if band_indices.size > 0:
            self._band_lo = int(band_indices[0])
            self._band_hi = int(band_indices[-1]) + 1
        else:
            self._band_lo = 1
            self._band_hi = len(freqs)

        self._inv_scale = np.float32(1.0 / 32768.0)
        self._ai_speaking = False

        # Mutable streaming state
        self._byte_buf = bytearray()
        self._pre_roll: collections.deque[bytes] = collections.deque(maxlen=max(1, self.pre_roll_frames))
        self._pending_frames: list[bytes] = []
        self._utterance_buf = bytearray()
        self._recent_pcm_buf = bytearray()
        self._state = "idle"  # "idle" | "maybe_speech" | "speech"
        self._speech_frames = 0
        self._silence_frames = 0
        self._frames_since_tick = 0
        self._micro_pause_emitted = False
        self._barge_in_emitted = False
        self._noise_floor_db = self.initial_noise_floor_db

        # Telemetry counters
        self._frames_processed = 0
        self._utterances_completed = 0
        self._barge_ins = 0
        self._last_rms_db = -100.0
        self._last_speech_ratio = 0.0
        self._last_zcr = 0.0
        self._last_prob: float | None = None
        self._last_frame_proc_ms = 0.0

    @property
    def effective_threshold_db(self) -> float:
        return max(self.speech_threshold_db, self._noise_floor_db + self.snr_margin_db)

    def set_ai_speaking(self, speaking: bool) -> None:
        self._ai_speaking = bool(speaking)

    def set_silence_hangover_ms(self, ms: int) -> None:
        self.silence_hangover_ms = max(self.frame_ms, int(ms))
        self.hangover_frames = max(1, int(math.ceil(self.silence_hangover_ms / float(self.frame_ms))))

    def set_micro_pause_ms(self, ms: int) -> None:
        self.micro_pause_ms = max(0, int(ms))
        self.micro_pause_frames = (
            max(1, int(math.ceil(self.micro_pause_ms / float(self.frame_ms))))
            if self.micro_pause_ms > 0
            else 0
        )

    def set_speech_tick_ms(self, ms: int) -> None:
        self.speech_tick_ms = max(0, int(ms))
        self.speech_tick_frames = (
            max(1, int(math.ceil(self.speech_tick_ms / float(self.frame_ms))))
            if self.speech_tick_ms > 0
            else 0
        )

    def active_utterance_snapshot(self) -> tuple[bytes, float, float]:
        """Non-destructively peek `(pcm16_bytes, duration_s, silence_s)` while speech is active."""
        pcm = bytes(self._utterance_buf)
        dur_s = len(pcm) / float(2 * self.sample_rate) if pcm else 0.0
        sil_s = (self._silence_frames * self.frame_samples) / float(self.sample_rate)
        return pcm, round(dur_s, 4), round(sil_s, 4)

    def reset(self) -> None:
        """Reset streaming buffers, utterance state, and adaptive noise floor."""
        self._byte_buf.clear()
        self._pre_roll.clear()
        self._pending_frames.clear()
        self._utterance_buf.clear()
        self._recent_pcm_buf.clear()
        self._state = "idle"
        self._speech_frames = 0
        self._silence_frames = 0
        self._frames_since_tick = 0
        self._micro_pause_emitted = False
        self._barge_in_emitted = False
        self._noise_floor_db = self.initial_noise_floor_db
        self._last_rms_db = -100.0
        self._last_speech_ratio = 0.0
        self._last_zcr = 0.0
        self._last_prob = None

    def _analyze_frame(self, frame_bytes: bytes) -> tuple[bool, float, float, float, float | None]:
        """Classify one PCM16 frame in pure numpy (<0.15 ms/frame)."""
        x = np.frombuffer(frame_bytes, dtype="<i2").astype(np.float32)
        x *= self._inv_scale

        n = x.shape[0]
        # 1. RMS energy in dBFS (dot product avoids temporary array allocation)
        mean_sq = float(np.dot(x, x)) / float(n)
        rms = math.sqrt(mean_sq) if mean_sq > 0.0 else 0.0
        rms_db = 20.0 * math.log10(rms + 1e-10) if rms > 0.0 else -100.0

        # 2. Zero-crossing rate (sign transitions / (n - 1))
        signs = x >= 0.0
        zcr = float(np.count_nonzero(signs[:-1] != signs[1:])) / float(max(1, n - 1))

        # 3. 300–3400 Hz speech-band spectral energy ratio
        spec = np.fft.rfft(x * self._window)
        power = spec.real * spec.real + spec.imag * spec.imag
        total_power = float(power.sum())
        if total_power > 1e-12:
            band_power = float(power[self._band_lo : self._band_hi].sum())
            speech_ratio = band_power / total_power
        else:
            speech_ratio = 0.0

        # 4. Optional drop-in neural VAD hook (e.g. TRT Silero VAD .plan)
        prob: float | None = None
        if self.prob_fn is not None:
            prob = float(self.prob_fn(x))
            is_speech = prob >= self.prob_threshold
            return is_speech, rms_db, speech_ratio, zcr, prob

        eff_thresh = self.effective_threshold_db
        if self._state == "speech":
            # Mild hysteresis during active speech so fricatives & brief consonant dips stay intact
            is_speech = (
                rms_db >= (eff_thresh - 3.0)
                and speech_ratio >= (self.min_speech_band_ratio * 0.65)
                and (self.min_zcr * 0.5) <= zcr <= min(0.65, self.max_zcr * 1.45)
            )
        else:
            is_speech = (
                rms_db >= eff_thresh
                and speech_ratio >= self.min_speech_band_ratio
                and self.min_zcr <= zcr <= self.max_zcr
            )

        return is_speech, rms_db, speech_ratio, zcr, prob

    def _update_noise_floor(self, rms_db: float) -> None:
        """Slowly track stationary background noise so fan/HVAC noise won't false-trigger."""
        clamped = max(-85.0, min(-18.0, rms_db))
        if clamped > self._noise_floor_db:
            self._noise_floor_db += self.noise_alpha_up * (clamped - self._noise_floor_db)
        else:
            self._noise_floor_db += self.noise_alpha_down * (clamped - self._noise_floor_db)
        self._noise_floor_db = max(-85.0, min(-18.0, self._noise_floor_db))

    def _process_frame(self, frame_bytes: bytes, ai_speaking: bool) -> list[VadEvent]:
        t0 = time.perf_counter()
        is_speech, rms_db, speech_ratio, zcr, prob = self._analyze_frame(frame_bytes)
        self._frames_processed += 1
        self._last_rms_db = rms_db
        self._last_speech_ratio = speech_ratio
        self._last_zcr = zcr
        self._last_prob = prob
        ts_s = round((self._frames_processed * self.frame_samples) / float(self.sample_rate), 4)

        events: list[VadEvent] = []

        if self._state == "idle":
            if is_speech:
                self._state = "maybe_speech"
                self._speech_frames = 1
                self._silence_frames = 0
                self._barge_in_emitted = False
                self._pending_frames = [frame_bytes]
                self._check_onset_transitions(events, ai_speaking, rms_db, speech_ratio, zcr, prob, ts_s)
            else:
                self._update_noise_floor(rms_db)
                if self.pre_roll_frames > 0:
                    self._pre_roll.append(frame_bytes)
                # Keep bounded raw audio for manual `commit` even if below threshold
                if len(self._recent_pcm_buf) < int(self.max_utterance_s * self.sample_rate * 2):
                    self._recent_pcm_buf.extend(frame_bytes)

        elif self._state == "maybe_speech":
            if is_speech:
                self._speech_frames += 1
                self._pending_frames.append(frame_bytes)
                self._check_onset_transitions(events, ai_speaking, rms_db, speech_ratio, zcr, prob, ts_s)
            else:
                # Transient click / impulse — drop back to idle and adapt noise floor
                self._update_noise_floor(rms_db)
                if self.pre_roll_frames > 0:
                    for fb in self._pending_frames:
                        self._pre_roll.append(fb)
                    self._pre_roll.append(frame_bytes)
                self._pending_frames.clear()
                self._state = "idle"
                self._speech_frames = 0
                self._barge_in_emitted = False

        elif self._state == "speech":
            self._utterance_buf.extend(frame_bytes)
            dur_s = len(self._utterance_buf) / float(2 * self.sample_rate)
            if is_speech:
                self._silence_frames = 0
                self._micro_pause_emitted = False
                self._speech_frames += 1
                self._frames_since_tick += 1
                if ai_speaking and not self._barge_in_emitted and self._speech_frames >= self.barge_in_frames:
                    self._barge_in_emitted = True
                    self._barge_ins += 1
                    events.append(
                        VadEvent(
                            type="barge_in",
                            rms_db=round(rms_db, 2),
                            speech_ratio=round(speech_ratio, 4),
                            zcr=round(zcr, 4),
                            prob=prob,
                            timestamp_s=ts_s,
                        )
                    )
                if self.speech_tick_frames > 0 and self._frames_since_tick >= self.speech_tick_frames:
                    self._frames_since_tick = 0
                    events.append(
                        VadEvent(
                            type="speech_tick",
                            pcm16_bytes=bytes(self._utterance_buf),
                            duration_s=round(dur_s, 4),
                            rms_db=round(rms_db, 2),
                            speech_ratio=round(speech_ratio, 4),
                            zcr=round(zcr, 4),
                            prob=prob,
                            timestamp_s=ts_s,
                        )
                    )
            else:
                self._silence_frames += 1
                if (
                    self.micro_pause_frames > 0
                    and not self._micro_pause_emitted
                    and self.micro_pause_frames <= self._silence_frames < self.hangover_frames
                ):
                    self._micro_pause_emitted = True
                    events.append(
                        VadEvent(
                            type="micro_pause",
                            pcm16_bytes=bytes(self._utterance_buf),
                            duration_s=round(dur_s, 4),
                            rms_db=round(rms_db, 2),
                            speech_ratio=round(speech_ratio, 4),
                            zcr=round(zcr, 4),
                            prob=prob,
                            timestamp_s=ts_s,
                        )
                    )

            if self._silence_frames >= self.hangover_frames or dur_s >= self.max_utterance_s:
                pcm_out = bytes(self._utterance_buf)
                self._utterance_buf.clear()
                self._recent_pcm_buf.clear()
                self._state = "idle"
                self._speech_frames = 0
                self._silence_frames = 0
                self._frames_since_tick = 0
                self._micro_pause_emitted = False
                self._barge_in_emitted = False
                self._utterances_completed += 1
                events.append(
                    VadEvent(
                        type="speech_end",
                        pcm16_bytes=pcm_out,
                        duration_s=round(dur_s, 4),
                        rms_db=round(rms_db, 2),
                        speech_ratio=round(speech_ratio, 4),
                        zcr=round(zcr, 4),
                        prob=prob,
                        timestamp_s=ts_s,
                    )
                )

        self._last_frame_proc_ms = (time.perf_counter() - t0) * 1000.0
        return events

    def _check_onset_transitions(
        self,
        events: list[VadEvent],
        ai_speaking: bool,
        rms_db: float,
        speech_ratio: float,
        zcr: float,
        prob: float | None,
        ts_s: float,
    ) -> None:
        if ai_speaking and not self._barge_in_emitted and self._speech_frames >= self.barge_in_frames:
            self._barge_in_emitted = True
            self._barge_ins += 1
            events.append(
                VadEvent(
                    type="barge_in",
                    rms_db=round(rms_db, 2),
                    speech_ratio=round(speech_ratio, 4),
                    zcr=round(zcr, 4),
                    prob=prob,
                    timestamp_s=ts_s,
                )
            )
        if self._speech_frames >= self.min_speech_frames:
            self._state = "speech"
            self._utterance_buf.clear()
            for fb in self._pre_roll:
                self._utterance_buf.extend(fb)
            for fb in self._pending_frames:
                self._utterance_buf.extend(fb)
            self._pre_roll.clear()
            self._pending_frames.clear()
            self._recent_pcm_buf.clear()
            events.append(
                VadEvent(
                    type="speech_start",
                    rms_db=round(rms_db, 2),
                    speech_ratio=round(speech_ratio, 4),
                    zcr=round(zcr, 4),
                    prob=prob,
                    timestamp_s=ts_s,
                )
            )

    def feed(self, pcm16_bytes: bytes | bytearray | memoryview, *, ai_speaking: bool | None = None) -> list[VadEvent]:
        """Feed arbitrary-length 16 kHz mono PCM16 bytes and return any triggered VadEvents."""
        if not pcm16_bytes:
            return []
        speaking = self._ai_speaking if ai_speaking is None else bool(ai_speaking)
        self._byte_buf.extend(pcm16_bytes)
        events: list[VadEvent] = []
        fb_len = self.frame_bytes
        offset = 0
        total = len(self._byte_buf)
        while offset + fb_len <= total:
            frame = bytes(self._byte_buf[offset : offset + fb_len])
            offset += fb_len
            events.extend(self._process_frame(frame, speaking))
        if offset > 0:
            del self._byte_buf[:offset]
        return events

    def flush(self, *, force: bool = True) -> list[VadEvent]:
        """Force end-of-utterance on buffered PCM (used by client `commit` control frame)."""
        pcm_parts = bytearray()
        if self._state == "speech" and self._utterance_buf:
            pcm_parts.extend(self._utterance_buf)
        elif self._state == "maybe_speech" and self._pending_frames:
            for fb in self._pre_roll:
                pcm_parts.extend(fb)
            for fb in self._pending_frames:
                pcm_parts.extend(fb)
        elif force and (self._recent_pcm_buf or self._byte_buf):
            pcm_parts.extend(self._recent_pcm_buf)

        if self._byte_buf:
            # Align to even int16 sample boundary
            even = len(self._byte_buf) & ~1
            if even > 0:
                pcm_parts.extend(self._byte_buf[:even])
            self._byte_buf.clear()

        self._utterance_buf.clear()
        self._pending_frames.clear()
        self._pre_roll.clear()
        self._recent_pcm_buf.clear()
        self._state = "idle"
        self._speech_frames = 0
        self._silence_frames = 0
        self._frames_since_tick = 0
        self._micro_pause_emitted = False
        self._barge_in_emitted = False

        if not pcm_parts:
            return []

        dur_s = len(pcm_parts) / float(2 * self.sample_rate)
        self._utterances_completed += 1
        ts_s = round((self._frames_processed * self.frame_samples) / float(self.sample_rate), 4)
        return [
            VadEvent(
                type="speech_end",
                pcm16_bytes=bytes(pcm_parts),
                duration_s=round(dur_s, 4),
                rms_db=round(self._last_rms_db, 2),
                speech_ratio=round(self._last_speech_ratio, 4),
                zcr=round(self._last_zcr, 4),
                prob=self._last_prob,
                timestamp_s=ts_s,
            )
        ]

    def status(self) -> dict[str, Any]:
        return {
            "state": self._state,
            "sample_rate": self.sample_rate,
            "frame_ms": self.frame_ms,
            "frame_samples": self.frame_samples,
            "speech_threshold_db": self.speech_threshold_db,
            "effective_threshold_db": round(self.effective_threshold_db, 2),
            "noise_floor_db": round(self._noise_floor_db, 2),
            "min_speech_ms": self.min_speech_ms,
            "silence_hangover_ms": self.silence_hangover_ms,
            "pre_roll_ms": self.pre_roll_ms,
            "barge_in_ms": self.barge_in_ms,
            "frames_processed": self._frames_processed,
            "utterances_completed": self._utterances_completed,
            "barge_ins": self._barge_ins,
            "last_rms_db": round(self._last_rms_db, 2),
            "last_speech_ratio": round(self._last_speech_ratio, 4),
            "last_zcr": round(self._last_zcr, 4),
            "last_prob": self._last_prob,
            "last_frame_ms": round(self._last_frame_proc_ms, 4),
            "has_prob_fn": self.prob_fn is not None,
            "ai_speaking": self._ai_speaking,
        }
