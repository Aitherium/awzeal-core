#!/usr/bin/env python3
"""awzeal_a2f_engine — Plane 1 Native CUDA + TensorRT 10.13 Audio-to-52-ARKit
Blendshapes + 2-Axis Gaze + 6-Emotion Engine (`A2F_LANE_P2`).

Wraps `/opt/awzeal/out-bonsai/libawzeal_a2f.so` (single mmap'd `"AWAF"` v1 `.plan`
bundle: CUDA PCM16-to-log-mel/energy feature kernel + optional TRT audio encoder
+ TRT 10.13 52-ARKit + 2-gaze + 6-emotion frame decoder + pure-C temporal EMA
smoother clamped to `[0, 1]`, emitting VRM/ARKit JSON tracks).

Features:
  - Zero PyTorch, zero onnxruntime at inference time.
  - `A2F_LANE_P2` priority lane with atomic P0 preemption (`preempt()`).
  - `--on-demand` instant VRAM release (`unload()` -> 0 MiB VRAM when idle).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_A2F_LIB = "/opt/awzeal/out-bonsai/libawzeal_a2f.so"
DEFAULT_A2F_PLAN = "/opt/awzeal/out-bonsai/a2f-selftest-sm120.plan"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"

AWAF_MAGIC = 0x46415741  # "AWAF" little-endian
AWAF_VERSION = 1
AWAF_HEADER_SIZE = 128
AWAF_HEADER_FMT = "<IIQQQQIIIIIIIIIff44s"
assert struct.calcsize(AWAF_HEADER_FMT) == AWAF_HEADER_SIZE

A2F_NUM_ARKIT = 52
A2F_NUM_GAZE = 2
A2F_NUM_EMOTION = 6
A2F_TOTAL_OUT = 60

A2F_LANE_P2 = 2
AWZEAL_A2F_ERR_PREEMPTED = -100

ARKIT_BLENDSHAPES: tuple[str, ...] = (
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
)
assert len(ARKIT_BLENDSHAPES) == A2F_NUM_ARKIT

GAZE_AXES: tuple[str, ...] = ("yaw", "pitch")
EMOTION_NAMES: tuple[str, ...] = ("neutral", "happy", "sad", "angry", "surprised", "disgusted")


class A2fPreemptedError(RuntimeError):
    """Raised when P0 interactive voice/LLM preempts an in-flight P2 A2F job."""


class A2fInsufficientVRAMError(RuntimeError):
    """Raised when free GPU VRAM is below the safety floor."""


def _preload_trt_libs() -> None:
    """Ensure libnvinfer.so.10 is loaded with RTLD_GLOBAL before loading libawzeal_a2f.so."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    lib_p = trt_dir / "libnvinfer.so.10"
    if lib_p.is_file():
        try:
            ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _bind_a2f_lib(lib_path: str | Path) -> ctypes.CDLL:
    _preload_trt_libs()
    lib = ctypes.CDLL(str(lib_path))

    lib.awzeal_a2f_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_a2f_load.restype = ctypes.c_void_p

    lib.awzeal_a2f_reload.argtypes = [ctypes.c_void_p]
    lib.awzeal_a2f_reload.restype = ctypes.c_int

    lib.awzeal_a2f_is_loaded.argtypes = [ctypes.c_void_p]
    lib.awzeal_a2f_is_loaded.restype = ctypes.c_int

    lib.awzeal_a2f_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.awzeal_a2f_vram_bytes.restype = ctypes.c_size_t

    lib.awzeal_a2f_reset_ema.argtypes = [ctypes.c_void_p]
    lib.awzeal_a2f_reset_ema.restype = None

    lib.awzeal_a2f_get_dims.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_a2f_get_dims.restype = ctypes.c_int

    lib.awzeal_a2f_infer_pcm16.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int16),
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.awzeal_a2f_infer_pcm16.restype = ctypes.c_int

    lib.awzeal_a2f_ema_smooth.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.awzeal_a2f_ema_smooth.restype = None

    lib.awzeal_a2f_unload.argtypes = [ctypes.c_void_p]
    lib.awzeal_a2f_unload.restype = None

    lib.awzeal_a2f_close.argtypes = [ctypes.c_void_p]
    lib.awzeal_a2f_close.restype = None

    if hasattr(lib, "awzeal_a2f_build_selftest_plan"):
        lib.awzeal_a2f_build_selftest_plan.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.awzeal_a2f_build_selftest_plan.restype = ctypes.c_int

    return lib


def _coerce_pcm16(audio: Any) -> np.ndarray:
    """Coerce PCM16 bytes, int16 array, or float32 [-1, 1] audio to contiguous int16 1D."""
    if isinstance(audio, (bytes, bytearray, memoryview)):
        arr = np.frombuffer(audio, dtype=np.int16)
        if arr.size == 0:
            raise ValueError("PCM16 audio buffer is empty")
        return np.ascontiguousarray(arr, dtype=np.int16)

    arr = np.asarray(audio)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    if arr.size == 0:
        raise ValueError("Audio array is empty")
    if arr.dtype == np.int16:
        return np.ascontiguousarray(arr, dtype=np.int16)
    if np.issubdtype(arr.dtype, np.floating):
        clipped = np.clip(arr.astype(np.float32), -1.0, 1.0)
        return np.ascontiguousarray(np.round(clipped * 32767.0).astype(np.int16))
    return np.ascontiguousarray(np.clip(arr, -32768, 32767).astype(np.int16))


def _clamp01(v: float) -> float:
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


def arkit_to_vrm_expressions(
    arkit: dict[str, float],
    gaze: dict[str, float],
    emotions: dict[str, float],
) -> dict[str, float]:
    """Project 52 ARKit blendshapes + gaze + emotions onto VRM 1.0 preset expressions."""
    jaw = arkit["jawOpen"]
    smile = 0.5 * (arkit["mouthSmileLeft"] + arkit["mouthSmileRight"])
    funnel = arkit["mouthFunnel"]
    pucker = arkit["mouthPucker"]
    stretch = 0.5 * (arkit["mouthStretchLeft"] + arkit["mouthStretchRight"])
    yaw = gaze["yaw"]
    pitch = gaze["pitch"]

    return {
        "aa": round(_clamp01(jaw), 5),
        "ih": round(_clamp01(0.5 * stretch + 0.35 * jaw), 5),
        "ou": round(_clamp01(0.7 * pucker + 0.3 * funnel), 5),
        "ee": round(_clamp01(0.6 * smile + 0.4 * stretch), 5),
        "oh": round(_clamp01(0.6 * funnel + 0.4 * jaw), 5),
        "blink": round(_clamp01(0.5 * (arkit["eyeBlinkLeft"] + arkit["eyeBlinkRight"])), 5),
        "blinkLeft": round(_clamp01(arkit["eyeBlinkLeft"]), 5),
        "blinkRight": round(_clamp01(arkit["eyeBlinkRight"]), 5),
        "happy": round(_clamp01(max(emotions["happy"], smile)), 5),
        "angry": round(_clamp01(emotions["angry"]), 5),
        "sad": round(_clamp01(emotions["sad"]), 5),
        "relaxed": round(_clamp01(emotions["neutral"]), 5),
        "surprised": round(_clamp01(emotions["surprised"]), 5),
        "lookUp": round(_clamp01(max(0.0, pitch)), 5),
        "lookDown": round(_clamp01(max(0.0, -pitch)), 5),
        "lookLeft": round(_clamp01(max(0.0, -yaw)), 5),
        "lookRight": round(_clamp01(max(0.0, yaw)), 5),
    }


class AwzealA2fEngine:
    """Plane 1 Native CUDA + TensorRT 10.13 Audio-to-52-ARKit Engine (`A2F_LANE_P2`)."""

    def __init__(
        self,
        plan_path: str | Path,
        lib_path: str | Path = DEFAULT_A2F_LIB,
        *,
        device_id: int = 0,
        on_demand: bool = True,
        idle_unload_s: float = 60.0,
        release_after_infer: bool = False,
    ) -> None:
        self.plan_path = str(plan_path)
        self.lib_path = str(lib_path)
        self.device_id = int(device_id)
        self.on_demand = bool(on_demand)
        self.idle_unload_s = max(0.0, float(idle_unload_s))
        self.release_after_infer = bool(release_after_infer)

        if not Path(self.plan_path).is_file():
            raise FileNotFoundError(f"AWAF .plan not found: {self.plan_path}")
        if not Path(self.lib_path).is_file():
            raise FileNotFoundError(f"libawzeal_a2f.so not found: {self.lib_path}")

        self._lib = _bind_a2f_lib(self.lib_path)
        self._ctx: int | None = None
        self._lock = threading.Lock()
        self._preempt_flag = ctypes.c_int(0)

        self.sample_rate = 16000
        self.fps = 30
        self.n_mels = 64
        self.n_features = 68
        self.max_frames = 600
        self.ema_alpha = 0.35
        self.has_encoder = False
        self._peek_awaf_header()

        self._last_used = 0.0
        self._total_calls = 0
        self._total_frames = 0
        self._total_preempted = 0
        self._last_latency_ms = 0.0
        self._last_ms_per_frame = 0.0
        self._closed = False

        if not self.on_demand:
            with self._lock:
                self._ensure_loaded_locked()

    def _peek_awaf_header(self) -> None:
        """Read 128-byte AWAF header without touching GPU VRAM."""
        try:
            with open(self.plan_path, "rb") as fp:
                raw = fp.read(AWAF_HEADER_SIZE)
            if len(raw) < AWAF_HEADER_SIZE:
                return
            (
                magic,
                _ver,
                _enc_off,
                enc_sz,
                _dec_off,
                _dec_sz,
                sr,
                fps,
                nm,
                nf,
                mf,
                _nbs,
                _ng,
                _ne,
                _flags,
                ema_a,
                _nf_db,
                _res,
            ) = struct.unpack(AWAF_HEADER_FMT, raw)
            if magic == AWAF_MAGIC:
                if sr > 0:
                    self.sample_rate = int(sr)
                if fps > 0:
                    self.fps = int(fps)
                if nm > 0:
                    self.n_mels = int(nm)
                if nf > 0:
                    self.n_features = int(nf)
                if mf > 0:
                    self.max_frames = int(mf)
                if 0.0 < ema_a <= 1.0:
                    self.ema_alpha = float(ema_a)
                self.has_encoder = bool(enc_sz > 0)
        except Exception:
            pass

    def _query_dims_locked(self) -> None:
        if not self._ctx:
            return
        sr = ctypes.c_int(0)
        fps = ctypes.c_int(0)
        nm = ctypes.c_int(0)
        nf = ctypes.c_int(0)
        mf = ctypes.c_int(0)
        ema_a = ctypes.c_float(0.0)
        rc = self._lib.awzeal_a2f_get_dims(
            self._ctx,
            ctypes.byref(sr),
            ctypes.byref(fps),
            ctypes.byref(nm),
            ctypes.byref(nf),
            ctypes.byref(mf),
            ctypes.byref(ema_a),
        )
        if rc == 0:
            self.sample_rate = int(sr.value)
            self.fps = int(fps.value)
            self.n_mels = int(nm.value)
            self.n_features = int(nf.value)
            self.max_frames = int(mf.value)
            if 0.0 < ema_a.value <= 1.0:
                self.ema_alpha = float(ema_a.value)

    def _ensure_loaded_locked(self) -> None:
        if self._closed:
            raise RuntimeError("AwzealA2fEngine is closed")
        if self._ctx is None:
            ctx = self._lib.awzeal_a2f_load(self.plan_path.encode("utf-8"), self.device_id)
            if not ctx:
                raise RuntimeError(f"awzeal_a2f_load failed for {self.plan_path}")
            self._ctx = int(ctx)
            self._query_dims_locked()
        elif not self._lib.awzeal_a2f_is_loaded(self._ctx):
            rc = self._lib.awzeal_a2f_reload(self._ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_a2f_reload failed (rc={rc})")
            self._query_dims_locked()

    def preempt(self) -> None:
        """Signal atomic P0 preemption to abort an in-flight P2 A2F job."""
        self._preempt_flag.value = 1

    def clear_preempt(self) -> None:
        self._preempt_flag.value = 0

    def reset_ema(self) -> None:
        """Reset pure-C temporal EMA smoothing state."""
        with self._lock:
            if self._ctx:
                self._lib.awzeal_a2f_reset_ema(self._ctx)

    def is_loaded(self) -> bool:
        return bool(self._ctx and self._lib.awzeal_a2f_is_loaded(self._ctx))

    def vram_bytes(self) -> int:
        if not self._ctx:
            return 0
        return int(self._lib.awzeal_a2f_vram_bytes(self._ctx))

    def unload(self) -> None:
        """Release all GPU VRAM immediately (0 MiB idle) while keeping mmap ready."""
        with self._lock:
            if self._ctx:
                self._lib.awzeal_a2f_unload(self._ctx)

    def maybe_evict_idle(self) -> bool:
        if not self.on_demand or self.idle_unload_s <= 0.0:
            return False
        if not self.is_loaded() or self._last_used <= 0.0:
            return False
        if (time.monotonic() - self._last_used) >= self.idle_unload_s:
            self.unload()
            return True
        return False

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._ctx:
                self._lib.awzeal_a2f_close(self._ctx)
                self._ctx = None

    def infer_pcm16(
        self,
        pcm16: Any,
        *,
        ema_alpha: float = 0.0,
        reset_ema: bool = True,
        include_vrm: bool = True,
        preempt_flag: ctypes.c_int | None = None,
    ) -> dict[str, Any]:
        """Run CUDA PCM16->log-mel + TRT 52-ARKit/gaze/emotion decoder + pure-C EMA."""
        arr = _coerce_pcm16(pcm16)
        num_samples = int(arr.size)
        hop = max(1, self.sample_rate // self.fps)
        est_frames = min(self.max_frames, max(1, (num_samples + hop - 1) // hop))
        eff_alpha = float(ema_alpha) if 0.0 < ema_alpha <= 1.0 else self.ema_alpha
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag

        out_buf = np.empty((est_frames, A2F_TOTAL_OUT), dtype=np.float32)

        t0 = time.perf_counter()
        with self._lock:
            self._ensure_loaded_locked()
            t_exec0 = time.perf_counter()
            n_out = self._lib.awzeal_a2f_infer_pcm16(
                self._ctx,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                num_samples,
                ctypes.c_float(eff_alpha),
                1 if reset_ema else 0,
                ctypes.byref(pflag),
                out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                est_frames,
            )
            exec_ms = (time.perf_counter() - t_exec0) * 1000.0
            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if n_out == AWZEAL_A2F_ERR_PREEMPTED:
                self._total_preempted += 1
                raise A2fPreemptedError("A2F blendshape inference preempted by P0 interactive lane")
            if n_out <= 0:
                raise RuntimeError(f"awzeal_a2f_infer_pcm16 failed (rc={n_out})")

            ms_per_frame = exec_ms / float(n_out)
            self._total_calls += 1
            self._total_frames += int(n_out)
            self._last_latency_ms = round(exec_ms, 3)
            self._last_ms_per_frame = round(ms_per_frame, 4)

            if self.on_demand and self.release_after_infer:
                self._lib.awzeal_a2f_unload(self._ctx)

        out_valid = out_buf[:n_out]
        bs_arr = out_valid[:, :A2F_NUM_ARKIT].copy()
        gaze_arr = out_valid[:, A2F_NUM_ARKIT : A2F_NUM_ARKIT + A2F_NUM_GAZE].copy()
        emo_arr = out_valid[:, A2F_NUM_ARKIT + A2F_NUM_GAZE : A2F_TOTAL_OUT].copy()

        frames: list[dict[str, Any]] = []
        inv_fps = 1.0 / float(self.fps)
        for t in range(n_out):
            arkit_dict = {
                name: round(float(bs_arr[t, i]), 5) for i, name in enumerate(ARKIT_BLENDSHAPES)
            }
            gaze_dict = {
                "yaw": round(float(gaze_arr[t, 0]), 5),
                "pitch": round(float(gaze_arr[t, 1]), 5),
            }
            emo_dict = {
                name: round(float(emo_arr[t, i]), 5) for i, name in enumerate(EMOTION_NAMES)
            }
            frame_obj: dict[str, Any] = {
                "frame": t,
                "time_s": round(t * inv_fps, 4),
                "arkit": arkit_dict,
                "gaze": gaze_dict,
                "emotions": emo_dict,
            }
            if include_vrm:
                frame_obj["vrm"] = arkit_to_vrm_expressions(arkit_dict, gaze_dict, emo_dict)
            frames.append(frame_obj)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "fps": self.fps,
            "sample_rate": self.sample_rate,
            "num_frames": int(n_out),
            "arkit_names": list(ARKIT_BLENDSHAPES),
            "emotion_names": list(EMOTION_NAMES),
            "blendshapes": bs_arr,
            "gaze": gaze_arr,
            "emotions": emo_arr,
            "frames": frames,
            "awzeal": {
                "backend": "awzeal_a2f_trt",
                "lane": "A2F_LANE_P2",
                "num_frames": int(n_out),
                "latency_ms": round(exec_ms, 3),
                "ms_per_frame": round(ms_per_frame, 4),
                "total_ms": total_ms,
                "vram_mb": vram_mb,
                "ema_alpha": round(eff_alpha, 4),
            },
        }

    @staticmethod
    def to_json_track(result: dict[str, Any]) -> str:
        """Serialize an infer_pcm16() result into a compact VRM/ARKit JSON track."""
        payload = {
            "schema": "awzeal.a2f.vrm_arkit.v1",
            "fps": result["fps"],
            "sample_rate": result["sample_rate"],
            "num_frames": result["num_frames"],
            "arkit_names": result["arkit_names"],
            "emotion_names": result["emotion_names"],
            "frames": result["frames"],
            "awzeal": result["awzeal"],
        }
        return json.dumps(payload, separators=(",", ":"))

    def status(self) -> dict[str, Any]:
        return {
            "plan_path": self.plan_path,
            "lib_path": self.lib_path,
            "device_id": self.device_id,
            "lane": "A2F_LANE_P2",
            "loaded": self.is_loaded(),
            "on_demand": self.on_demand,
            "vram_bytes": self.vram_bytes(),
            "vram_mb": round(self.vram_bytes() / 1048576.0, 2),
            "sample_rate": self.sample_rate,
            "fps": self.fps,
            "n_mels": self.n_mels,
            "n_features": self.n_features,
            "max_frames": self.max_frames,
            "ema_alpha": self.ema_alpha,
            "total_calls": self._total_calls,
            "total_frames": self._total_frames,
            "total_preempted": self._total_preempted,
            "last_latency_ms": self._last_latency_ms,
            "last_ms_per_frame": self._last_ms_per_frame,
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="AwzealA2fEngine CLI smoke benchmark")
    ap.add_argument("--plan", default=DEFAULT_A2F_PLAN, help="Path to AWAF v1 .plan bundle")
    ap.add_argument("--lib", default=DEFAULT_A2F_LIB, help="Path to libawzeal_a2f.so")
    ap.add_argument("--on-demand", action="store_true", default=False, help="Enable on-demand 0 MiB idle VRAM")
    ap.add_argument("--duration-s", type=float, default=1.0, help="Synthetic speech duration in seconds")
    ap.add_argument("--iters", type=int, default=10, help="Benchmark iterations")
    args = ap.parse_args()

    eng = AwzealA2fEngine(args.plan, lib_path=args.lib, on_demand=args.on_demand)
    try:
        n_samp = max(512, int(round(args.duration_s * eng.sample_rate)))
        t = np.arange(n_samp, dtype=np.float32) / float(eng.sample_rate)
        wav = 0.55 * np.sin(2.0 * np.pi * 220.0 * t) + 0.25 * np.sin(2.0 * np.pi * 660.0 * t)
        pcm16 = np.round(np.clip(wav, -1.0, 1.0) * 32767.0).astype(np.int16)

        eng.infer_pcm16(pcm16)  # warmup
        ms_per_frames = []
        for _ in range(max(1, args.iters)):
            res = eng.infer_pcm16(pcm16)
            ms_per_frames.append(res["awzeal"]["ms_per_frame"])
        summary = {
            "status": eng.status(),
            "num_frames": res["num_frames"],
            "median_ms_per_frame": round(float(np.median(ms_per_frames)), 4),
            "min_ms_per_frame": round(float(np.min(ms_per_frames)), 4),
            "sample_jawOpen": res["frames"][-1]["arkit"]["jawOpen"],
            "sample_mouthSmileLeft": res["frames"][-1]["arkit"]["mouthSmileLeft"],
            "sample_gaze": res["frames"][-1]["gaze"],
        }
        if args.on_demand:
            eng.unload()
            summary["vram_after_unload_bytes"] = eng.vram_bytes()
        print(json.dumps(summary, indent=2))
    finally:
        eng.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
