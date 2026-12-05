#!/usr/bin/env python3
"""awzeal_kimodo_engine — Plane 1 Native CUDA + TensorRT 10.13 3D Skeletal Motion
/ Mocap-Out Engine (Kimodo 51-Bone SOMA/VRM Humanoid Diffusion).

Wraps `/opt/awzeal/out-bonsai/libawzeal_kimodo.so` (single mmap'd `"AWKM"` v1
`.plan` bundle: optional `text_enc` + refittable Motion DiT `dit_step` + optional
kinematic/VAE `dec_step` + pure-C `.vrma` GLB & glTF-JSON bone-track emitter).

Features:
  - Zero PyTorch, zero onnxruntime, zero external glTF/JSON libs at inference time.
  - 51-bone SOMA/VRM 1.0 humanoid skeleton with exact unit quaternion normalization.
  - `MOTION_LANE_P2` priority lane with atomic P0 preemption flag (`preempt()`)
    checked between diffusion steps so interactive voice/LLM never stalls.
  - `--on-demand` instant VRAM release (`unload()` -> 0 MiB VRAM when idle).
  - `nvinfer1::IRefitter` + `AWLR` v1 style LoRA hot-swap and bit-exact clear.
"""
from __future__ import annotations

import base64
import ctypes
import hashlib
import os
import secrets
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_KIMODO_LIB = "/opt/awzeal/out-bonsai/libawzeal_kimodo.so"
DEFAULT_KIMODO_PLAN = "/opt/awzeal/out-bonsai/kimodo-soma51-sm120.plan"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"
DEFAULT_KIMODO_LORA_DIR = "/var/lib/awzeal/kimodo-loras"

AWKM_MAGIC = 0x4D4B5741  # "AWKM" little-endian
AWKM_VERSION = 1
AWKM_HEADER_SIZE = 128
AWKM_HEADER_FMT = "<IIQQQQQQIIIIIIIfI36s"
assert struct.calcsize(AWKM_HEADER_FMT) == AWKM_HEADER_SIZE

AWLR_MAGIC = 0x524C5741  # "AWLR" little-endian
AWLR_VERSION = 1
AWLR_HEADER_SIZE = 64
AWLR_HEADER_FMT = "<IIIIfI32s8s"

MOTION_LANE_P2 = 2
AWZEAL_KIMODO_ERR_PREEMPTED = -100
AWZEAL_KIMODO_NUM_BONES = 51

SOMA_VRM_51_BONES: tuple[str, ...] = (
    # Core Torso + Head (5)
    "hips",
    "spine",
    "chest",
    "neck",
    "head",
    # Left Leg (4)
    "leftUpperLeg",
    "leftLowerLeg",
    "leftFoot",
    "leftToes",
    # Right Leg (4)
    "rightUpperLeg",
    "rightLowerLeg",
    "rightFoot",
    "rightToes",
    # Left Arm + Hand (4)
    "leftShoulder",
    "leftUpperArm",
    "leftLowerArm",
    "leftHand",
    # Left Fingers (15)
    "leftThumbMetacarpal",
    "leftThumbProximal",
    "leftThumbDistal",
    "leftIndexProximal",
    "leftIndexIntermediate",
    "leftIndexDistal",
    "leftMiddleProximal",
    "leftMiddleIntermediate",
    "leftMiddleDistal",
    "leftRingProximal",
    "leftRingIntermediate",
    "leftRingDistal",
    "leftLittleProximal",
    "leftLittleIntermediate",
    "leftLittleDistal",
    # Right Arm + Hand (4)
    "rightShoulder",
    "rightUpperArm",
    "rightLowerArm",
    "rightHand",
    # Right Fingers (15)
    "rightThumbMetacarpal",
    "rightThumbProximal",
    "rightThumbDistal",
    "rightIndexProximal",
    "rightIndexIntermediate",
    "rightIndexDistal",
    "rightMiddleProximal",
    "rightMiddleIntermediate",
    "rightMiddleDistal",
    "rightRingProximal",
    "rightRingIntermediate",
    "rightRingDistal",
    "rightLittleProximal",
    "rightLittleIntermediate",
    "rightLittleDistal",
)
assert len(SOMA_VRM_51_BONES) == AWZEAL_KIMODO_NUM_BONES


class AwzealKimodoLoraRegistry:
    """Scans `AWZEAL_KIMODO_LORA_DIR` for `*.awlora` motion style adapters."""

    def __init__(self, lora_dir: str | Path | None = None) -> None:
        self.lora_dir = Path(lora_dir) if lora_dir is not None else Path(
            os.environ.get("AWZEAL_KIMODO_LORA_DIR", DEFAULT_KIMODO_LORA_DIR)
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
        """Resolve a LoRA name/id or direct `.awlora` path into `(display_id, Path)`."""
        raw = str(lora).strip()
        if not raw:
            raise ValueError("Empty LoRA name")
        direct = Path(raw)
        if direct.is_file():
            return direct.stem, direct.resolve()
        cand1 = self.lora_dir / raw
        if cand1.is_file():
            return cand1.stem, cand1.resolve()
        cand2 = self.lora_dir / f"{raw}.awlora"
        if cand2.is_file():
            return cand2.stem, cand2.resolve()
        low = raw.lower()
        for item in self.list_loras():
            if item["id"].lower() == low or item["name"].lower() == low:
                return item["id"], Path(item["path"]).resolve()
        raise FileNotFoundError(f"Motion LoRA '{raw}' not found in {self.lora_dir}")


class KimodoPreemptedError(RuntimeError):
    """Raised when P0 interactive voice/LLM preempts an in-flight P2 motion generation."""


class KimodoInsufficientVRAMError(RuntimeError):
    """Raised when free GPU VRAM is below the safety floor."""


def _preload_trt_libs() -> None:
    """Ensure libnvinfer.so.10 is loaded with RTLD_GLOBAL before loading libawzeal_kimodo.so."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    lib_p = trt_dir / "libnvinfer.so.10"
    if lib_p.is_file():
        try:
            ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass


def _bind_kimodo_lib(lib_path: str | Path) -> ctypes.CDLL:
    _preload_trt_libs()
    lib = ctypes.CDLL(str(lib_path))

    lib.awzeal_kimodo_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_kimodo_load.restype = ctypes.c_void_p

    lib.awzeal_kimodo_reload.argtypes = [ctypes.c_void_p]
    lib.awzeal_kimodo_reload.restype = ctypes.c_int

    lib.awzeal_kimodo_is_loaded.argtypes = [ctypes.c_void_p]
    lib.awzeal_kimodo_is_loaded.restype = ctypes.c_int

    lib.awzeal_kimodo_vram_bytes.argtypes = [ctypes.c_void_p]
    lib.awzeal_kimodo_vram_bytes.restype = ctypes.c_size_t

    lib.awzeal_kimodo_get_dims.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.awzeal_kimodo_get_dims.restype = ctypes.c_int

    lib.awzeal_kimodo_generate.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.awzeal_kimodo_generate.restype = ctypes.c_int

    lib.awzeal_kimodo_generate_tokens.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.awzeal_kimodo_generate_tokens.restype = ctypes.c_int

    lib.awzeal_kimodo_encode_gltf_json.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.awzeal_kimodo_encode_gltf_json.restype = ctypes.c_int

    lib.awzeal_kimodo_encode_vrma_glb.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.awzeal_kimodo_encode_vrma_glb.restype = ctypes.c_int

    lib.awzeal_kimodo_bone_name.argtypes = [ctypes.c_int]
    lib.awzeal_kimodo_bone_name.restype = ctypes.c_char_p

    lib.awzeal_kimodo_unload.argtypes = [ctypes.c_void_p]
    lib.awzeal_kimodo_unload.restype = None

    lib.awzeal_kimodo_close.argtypes = [ctypes.c_void_p]
    lib.awzeal_kimodo_close.restype = None

    lib.awzeal_kimodo_is_refittable.argtypes = [ctypes.c_void_p]
    lib.awzeal_kimodo_is_refittable.restype = ctypes.c_int

    lib.awzeal_kimodo_list_refittable_weights.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
    ]
    lib.awzeal_kimodo_list_refittable_weights.restype = ctypes.c_int

    lib.awzeal_kimodo_lora_apply_file.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_float,
    ]
    lib.awzeal_kimodo_lora_apply_file.restype = ctypes.c_int

    lib.awzeal_kimodo_lora_clear.argtypes = [ctypes.c_void_p]
    lib.awzeal_kimodo_lora_clear.restype = ctypes.c_int

    lib.awzeal_kimodo_build_selftest_plan.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.awzeal_kimodo_build_selftest_plan.restype = ctypes.c_int

    return lib


def encode_motion_tokens(prompt: str, max_len: int) -> np.ndarray:
    """Deterministic zero-dependency prompt -> int32 token IDs for text_enc TRT engine."""
    words = (prompt or "").strip().split()
    if not words:
        words = ["idle", "wave"]
    toks: list[int] = []
    for w in words[: max(1, max_len)]:
        h = int.from_bytes(hashlib.blake2b(w.encode("utf-8"), digest_size=4).digest(), "little")
        toks.append((h % 31999) + 1)
    return np.asarray(toks, dtype=np.int32)


def encode_motion_cond(prompt: str, max_len: int, cond_dim: int) -> np.ndarray:
    """Deterministic zero-dependency prompt -> float32 conditioning tensor [L, cond_dim]."""
    toks = encode_motion_tokens(prompt, max_len)
    L = int(toks.shape[0])
    out = np.empty((L, cond_dim), dtype=np.float32)
    for i, tid in enumerate(toks):
        rng = np.random.default_rng(int(tid) ^ (i * 0x9E3779B9))
        out[i] = rng.standard_normal(cond_dim, dtype=np.float32) * 0.25
    return np.ascontiguousarray(out, dtype=np.float32)


class AwzealKimodoEngine:
    """Plane 1 Native CUDA + TensorRT 10.13 3D Skeletal Motion Engine (MOTION_LANE_P2)."""

    def __init__(
        self,
        plan_path: str | Path,
        lib_path: str | Path = DEFAULT_KIMODO_LIB,
        *,
        device_id: int = 0,
        on_demand: bool = True,
        idle_unload_s: float = 60.0,
        release_after_generate: bool = False,
        lora_dir: str | Path | None = None,
    ) -> None:
        self.plan_path = str(plan_path)
        self.lib_path = str(lib_path)
        self.device_id = int(device_id)
        self.on_demand = bool(on_demand)
        self.idle_unload_s = max(0.0, float(idle_unload_s))
        self.release_after_generate = bool(release_after_generate)

        if not Path(self.plan_path).is_file():
            raise FileNotFoundError(f"Kimodo AWKM .plan not found: {self.plan_path}")
        if not Path(self.lib_path).is_file():
            raise FileNotFoundError(f"libawzeal_kimodo.so not found: {self.lib_path}")

        self._lib = _bind_kimodo_lib(self.lib_path)
        self._ctx: int | None = None
        self._lock = threading.Lock()
        self._preempt_flag = ctypes.c_int(0)
        self._lora_registry = AwzealKimodoLoraRegistry(lora_dir)

        self.num_bones = AWZEAL_KIMODO_NUM_BONES
        self.pose_dim = 3 + AWZEAL_KIMODO_NUM_BONES * 4
        self.max_frames = 120
        self.fps = 30
        self.cond_dim = 64
        self.max_cond_len = 16
        self.has_text_enc = False
        self._peek_awkm_header()

        self._last_used = 0.0
        self._total_generated = 0
        self._total_preempted = 0
        self._last_latency_ms = 0.0
        self._active_lora: str | None = None
        self._active_lora_path: str | None = None
        self._active_lora_scale: float = 0.0
        self._last_refit_ms: float = 0.0
        self._closed = False

        if not self.on_demand:
            self._ensure_loaded_locked()

    def _peek_awkm_header(self) -> None:
        """Read the 128-byte AWKM header without loading GPU engines (0 MiB idle VRAM)."""
        try:
            with open(self.plan_path, "rb") as fp:
                raw = fp.read(AWKM_HEADER_SIZE)
            if len(raw) < AWKM_HEADER_SIZE:
                return
            (
                magic,
                _ver,
                _te_off,
                te_sz,
                _dit_off,
                _dit_sz,
                _dec_off,
                _dec_sz,
                nb,
                pd,
                _ld,
                mf,
                fps,
                cd,
                ml,
                _sd,
                _fl,
                _res,
            ) = struct.unpack(AWKM_HEADER_FMT, raw)
            if magic == AWKM_MAGIC:
                if nb > 0:
                    self.num_bones = int(nb)
                if pd > 0:
                    self.pose_dim = int(pd)
                if mf > 0:
                    self.max_frames = int(mf)
                if fps > 0:
                    self.fps = int(fps)
                if cd > 0:
                    self.cond_dim = int(cd)
                if ml > 0:
                    self.max_cond_len = int(ml)
                self.has_text_enc = bool(te_sz > 0)
        except Exception:
            pass

    def _query_dims_locked(self) -> None:
        if not self._ctx:
            return
        nb = ctypes.c_int(0)
        pd = ctypes.c_int(0)
        mf = ctypes.c_int(0)
        fps = ctypes.c_int(0)
        cd = ctypes.c_int(0)
        ml = ctypes.c_int(0)
        hte = ctypes.c_int(0)
        rc = self._lib.awzeal_kimodo_get_dims(
            self._ctx,
            ctypes.byref(nb),
            ctypes.byref(pd),
            ctypes.byref(mf),
            ctypes.byref(fps),
            ctypes.byref(cd),
            ctypes.byref(ml),
            ctypes.byref(hte),
        )
        if rc == 0:
            self.num_bones = int(nb.value)
            self.pose_dim = int(pd.value)
            self.max_frames = int(mf.value)
            self.fps = int(fps.value)
            self.cond_dim = int(cd.value)
            self.max_cond_len = int(ml.value)
            self.has_text_enc = bool(hte.value)

    def _ensure_loaded_locked(self) -> None:
        if self._closed:
            raise RuntimeError("AwzealKimodoEngine is closed")
        if self._ctx is None:
            ctx = self._lib.awzeal_kimodo_load(self.plan_path.encode("utf-8"), self.device_id)
            if not ctx:
                raise RuntimeError(f"awzeal_kimodo_load failed for {self.plan_path}")
            self._ctx = int(ctx)
            self._query_dims_locked()
        elif not self._lib.awzeal_kimodo_is_loaded(self._ctx):
            rc = self._lib.awzeal_kimodo_reload(self._ctx)
            if rc != 0:
                raise RuntimeError(f"awzeal_kimodo_reload failed (rc={rc})")
            self._query_dims_locked()

    def preempt(self) -> None:
        """Signal P0 preemption to abort an in-flight P2 motion diffusion between steps."""
        self._preempt_flag.value = 1

    def clear_preempt(self) -> None:
        self._preempt_flag.value = 0

    def is_loaded(self) -> bool:
        return bool(self._ctx and self._lib.awzeal_kimodo_is_loaded(self._ctx))

    def vram_bytes(self) -> int:
        if not self._ctx:
            return 0
        return int(self._lib.awzeal_kimodo_vram_bytes(self._ctx))

    def unload(self) -> None:
        """Release all GPU VRAM immediately (0 MiB) while keeping mmap ready for fast reload."""
        with self._lock:
            if self._ctx:
                self._lib.awzeal_kimodo_unload(self._ctx)
            self._active_lora = None
            self._active_lora_path = None
            self._active_lora_scale = 0.0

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
                self._lib.awzeal_kimodo_close(self._ctx)
                self._ctx = None
            self._active_lora = None
            self._active_lora_path = None
            self._active_lora_scale = 0.0

    def is_refittable(self) -> bool:
        if not self._ctx or not self.is_loaded():
            return False
        return bool(self._lib.awzeal_kimodo_is_refittable(self._ctx))

    def list_refittable_weights(self) -> list[str]:
        with self._lock:
            self._ensure_loaded_locked()
            if not self._lib.awzeal_kimodo_is_refittable(self._ctx):
                return []
            cap = 262144
            buf = ctypes.create_string_buffer(cap)
            rc = self._lib.awzeal_kimodo_list_refittable_weights(self._ctx, buf, ctypes.c_size_t(cap))
            if rc <= 0:
                return []
            raw = buf.value.decode("utf-8", errors="replace")
            return [line for line in raw.splitlines() if line]

    def list_loras(self) -> list[dict[str, Any]]:
        return self._lora_registry.list_loras()

    def _apply_lora_locked(self, lora: str | Path, scale: float = 1.0) -> dict[str, Any]:
        self._ensure_loaded_locked()
        if not self._lib.awzeal_kimodo_is_refittable(self._ctx):
            raise RuntimeError("Loaded Kimodo dit_step engine was not built with BuilderFlag.REFIT")
        lora_id, lora_path = self._lora_registry.resolve(lora)
        eff_scale = float(scale)
        path_str = str(lora_path)
        if self._active_lora_path == path_str and abs(self._active_lora_scale - eff_scale) < 1e-6:
            return {
                "ok": True,
                "lora": lora_id,
                "path": path_str,
                "scale": eff_scale,
                "refitted_weights": 0,
                "refit_ms": 0.0,
                "cached": True,
            }
        t0 = time.perf_counter()
        rc = self._lib.awzeal_kimodo_lora_apply_file(
            self._ctx,
            path_str.encode("utf-8"),
            ctypes.c_float(eff_scale),
        )
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if rc < 0:
            raise RuntimeError(f"awzeal_kimodo_lora_apply_file failed (rc={rc}) for {path_str}")
        self._active_lora = lora_id
        self._active_lora_path = path_str
        self._active_lora_scale = eff_scale
        self._last_refit_ms = dt_ms
        return {
            "ok": True,
            "lora": lora_id,
            "path": path_str,
            "scale": eff_scale,
            "refitted_weights": int(rc),
            "refit_ms": dt_ms,
            "cached": False,
        }

    def apply_lora(self, lora: str | Path, scale: float = 1.0) -> dict[str, Any]:
        """Apply an `.awlora` motion style adapter to live dit_step via TRT IRefitter."""
        with self._lock:
            return self._apply_lora_locked(lora, scale=scale)

    def _clear_lora_locked(self) -> dict[str, Any]:
        if not self._ctx or not self.is_loaded():
            self._active_lora = None
            self._active_lora_path = None
            self._active_lora_scale = 0.0
            return {"ok": True, "cleared": False, "refit_ms": 0.0}
        was_active = self._active_lora is not None
        t0 = time.perf_counter()
        rc = self._lib.awzeal_kimodo_lora_clear(self._ctx)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if rc != 0:
            raise RuntimeError(f"awzeal_kimodo_lora_clear failed (rc={rc})")
        self._active_lora = None
        self._active_lora_path = None
        self._active_lora_scale = 0.0
        self._last_refit_ms = dt_ms if was_active else 0.0
        return {"ok": True, "cleared": was_active, "refit_ms": dt_ms}

    def clear_lora(self) -> dict[str, Any]:
        """Restore exact base weights W_base on dit_step."""
        with self._lock:
            return self._clear_lora_locked()

    def encode_gltf_json(self, pose_tc: np.ndarray, *, fps: int | None = None) -> bytes:
        """Encode [T, 3 + B*4] pose array to UTF-8 glTF 2.0 + VRMC_vrm_animation JSON in pure C."""
        arr = np.ascontiguousarray(pose_tc, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 3 + self.num_bones * 4:
            raise ValueError(f"Expected pose shape [T, {self.pose_dim}], got {tuple(arr.shape)}")
        num_frames = int(arr.shape[0])
        eff_fps = int(fps) if fps is not None else self.fps
        out_len = ctypes.c_size_t(0)
        rc = self._lib.awzeal_kimodo_encode_gltf_json(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            num_frames,
            self.num_bones,
            eff_fps,
            ctypes.POINTER(ctypes.c_uint8)(),
            ctypes.c_size_t(0),
            ctypes.byref(out_len),
        )
        if rc != 0 or out_len.value == 0:
            raise RuntimeError(f"awzeal_kimodo_encode_gltf_json size query failed (rc={rc})")
        buf = np.empty((int(out_len.value),), dtype=np.uint8)
        rc = self._lib.awzeal_kimodo_encode_gltf_json(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            num_frames,
            self.num_bones,
            eff_fps,
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(buf.size),
            ctypes.byref(out_len),
        )
        if rc != 0:
            raise RuntimeError(f"awzeal_kimodo_encode_gltf_json failed (rc={rc})")
        return buf[: int(out_len.value)].tobytes()

    def encode_vrma_glb(self, pose_tc: np.ndarray, *, fps: int | None = None) -> bytes:
        """Encode [T, 3 + B*4] pose array to binary .vrma (GLB 2.0 + VRMC_vrm_animation) in pure C."""
        arr = np.ascontiguousarray(pose_tc, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 3 + self.num_bones * 4:
            raise ValueError(f"Expected pose shape [T, {self.pose_dim}], got {tuple(arr.shape)}")
        num_frames = int(arr.shape[0])
        eff_fps = int(fps) if fps is not None else self.fps
        out_len = ctypes.c_size_t(0)
        rc = self._lib.awzeal_kimodo_encode_vrma_glb(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            num_frames,
            self.num_bones,
            eff_fps,
            ctypes.POINTER(ctypes.c_uint8)(),
            ctypes.c_size_t(0),
            ctypes.byref(out_len),
        )
        if rc != 0 or out_len.value == 0:
            raise RuntimeError(f"awzeal_kimodo_encode_vrma_glb size query failed (rc={rc})")
        buf = np.empty((int(out_len.value),), dtype=np.uint8)
        rc = self._lib.awzeal_kimodo_encode_vrma_glb(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            num_frames,
            self.num_bones,
            eff_fps,
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_size_t(buf.size),
            ctypes.byref(out_len),
        )
        if rc != 0:
            raise RuntimeError(f"awzeal_kimodo_encode_vrma_glb failed (rc={rc})")
        return buf[: int(out_len.value)].tobytes()

    def generate_motion(
        self,
        prompt: str,
        *,
        frames: int = 60,
        fps: int | None = None,
        steps: int = 8,
        seed: int | None = None,
        cfg: float = 3.5,
        cond_embeddings: np.ndarray | None = None,
        preempt_flag: ctypes.c_int | None = None,
        lora: str | None = None,
        lora_scale: float = 1.0,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Run native CUDA+TRT Kimodo motion diffusion and return (pose_tc [T, 207], meta)."""
        t0 = time.perf_counter()
        eff_seed = int(seed) if seed is not None else secrets.randbits(63)
        eff_steps = max(1, min(64, int(steps)))
        eff_frames = max(1, min(self.max_frames, int(frames)))
        eff_fps = int(fps) if fps is not None else self.fps
        pflag = preempt_flag if preempt_flag is not None else self._preempt_flag
        refit_ms = 0.0

        with self._lock:
            self._ensure_loaded_locked()
            if lora is not None:
                lora_norm = str(lora).strip()
                if not lora_norm or lora_norm.lower() in ("none", "clear", "base"):
                    if self._active_lora is not None:
                        cres = self._clear_lora_locked()
                        refit_ms = float(cres.get("refit_ms", 0.0))
                else:
                    ares = self._apply_lora_locked(lora_norm, scale=float(lora_scale))
                    refit_ms = float(ares.get("refit_ms", 0.0))

            out_pose = np.empty((eff_frames, self.pose_dim), dtype=np.float32)
            out_elems = ctypes.c_size_t(out_pose.size)

            if cond_embeddings is not None or not self.has_text_enc:
                if cond_embeddings is not None:
                    cond = np.ascontiguousarray(cond_embeddings, dtype=np.float32)
                    if cond.ndim == 3 and cond.shape[0] == 1:
                        cond = cond[0]
                else:
                    cond = encode_motion_cond(prompt, self.max_cond_len, self.cond_dim)
                if cond.ndim != 2 or cond.shape[1] != self.cond_dim:
                    raise ValueError(f"Expected cond shape [L, {self.cond_dim}], got {tuple(cond.shape)}")
                cond_len = min(int(cond.shape[0]), self.max_cond_len)
                rc = self._lib.awzeal_kimodo_generate(
                    self._ctx,
                    cond.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    int(cond_len),
                    int(eff_frames),
                    int(eff_steps),
                    ctypes.c_uint64(eff_seed),
                    ctypes.c_float(float(cfg)),
                    ctypes.byref(pflag),
                    out_pose.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.byref(out_elems),
                )
            else:
                toks = encode_motion_tokens(prompt, self.max_cond_len)
                rc = self._lib.awzeal_kimodo_generate_tokens(
                    self._ctx,
                    toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    int(toks.shape[0]),
                    int(eff_frames),
                    int(eff_steps),
                    ctypes.c_uint64(eff_seed),
                    ctypes.c_float(float(cfg)),
                    ctypes.byref(pflag),
                    out_pose.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    ctypes.byref(out_elems),
                )

            vram_mb = round(self.vram_bytes() / 1048576.0, 2)
            self._last_used = time.monotonic()

            if rc == AWZEAL_KIMODO_ERR_PREEMPTED:
                self._total_preempted += 1
                raise KimodoPreemptedError("Kimodo motion generation preempted by P0 interactive lane")
            if rc != 0:
                raise RuntimeError(f"awzeal_kimodo_generate failed (rc={rc})")

            dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._total_generated += 1
            self._last_latency_ms = dt_ms

            is_refit = self.is_refittable()
            active_lora = self._active_lora
            active_scale = self._active_lora_scale if active_lora is not None else 0.0

            if self.on_demand and self.release_after_generate:
                self._lib.awzeal_kimodo_unload(self._ctx)
                self._active_lora = None
                self._active_lora_path = None
                self._active_lora_scale = 0.0

        return out_pose, {
            "backend": "awzeal_kimodo_trt",
            "lane": "MOTION_LANE_P2",
            "num_bones": self.num_bones,
            "pose_dim": self.pose_dim,
            "frames": eff_frames,
            "fps": eff_fps,
            "duration_s": round(eff_frames / max(1, eff_fps), 3),
            "steps": eff_steps,
            "seed": eff_seed,
            "cfg": float(cfg),
            "latency_ms": dt_ms,
            "vram_mb": vram_mb,
            "refittable": is_refit,
            "active_lora": active_lora,
            "lora_scale": active_scale,
            "refit_ms": refit_ms,
        }

    def generate_vrma(
        self,
        prompt: str,
        *,
        frames: int = 60,
        fps: int | None = None,
        steps: int = 8,
        seed: int | None = None,
        cfg: float = 3.5,
        response_format: str = "glb",
        cond_embeddings: np.ndarray | None = None,
        preempt_flag: ctypes.c_int | None = None,
        lora: str | None = None,
        lora_scale: float = 1.0,
    ) -> dict[str, Any]:
        """Generate 51-bone SOMA/VRM motion and encode as .vrma (GLB) or glTF-JSON."""
        pose, meta = self.generate_motion(
            prompt,
            frames=frames,
            fps=fps,
            steps=steps,
            seed=seed,
            cfg=cfg,
            cond_embeddings=cond_embeddings,
            preempt_flag=preempt_flag,
            lora=lora,
            lora_scale=lora_scale,
        )
        fmt = (response_format or "glb").strip().lower()
        if fmt in ("gltf", "json", "gltf_json"):
            payload = self.encode_gltf_json(pose, fps=meta["fps"])
            meta["gltf_bytes"] = len(payload)
            item: dict[str, Any] = {
                "format": "gltf_json",
                "gltf_json": payload.decode("utf-8"),
                "b64_vrma": base64.b64encode(payload).decode("ascii"),
            }
        else:
            payload = self.encode_vrma_glb(pose, fps=meta["fps"])
            meta["vrma_bytes"] = len(payload)
            item = {
                "format": "vrma_glb",
                "b64_vrma": base64.b64encode(payload).decode("ascii"),
            }

        return {
            "created": int(time.time()),
            "bones": list(SOMA_VRM_51_BONES[: self.num_bones]),
            "data": [item],
            "awzeal": meta,
        }

    def status(self) -> dict[str, Any]:
        return {
            "ready": not self._closed,
            "loaded": self.is_loaded(),
            "on_demand": self.on_demand,
            "plan_path": self.plan_path,
            "lane": "MOTION_LANE_P2",
            "num_bones": self.num_bones,
            "pose_dim": self.pose_dim,
            "max_frames": self.max_frames,
            "fps": self.fps,
            "has_text_enc": self.has_text_enc,
            "refittable": self.is_refittable(),
            "active_lora": self._active_lora,
            "lora_scale": self._active_lora_scale if self._active_lora is not None else 0.0,
            "refit_ms": self._last_refit_ms,
            "lora_dir": str(self._lora_registry.lora_dir),
            "loras_available": len(self.list_loras()),
            "vram_mb": round(self.vram_bytes() / 1048576.0, 2),
            "total_generated": self._total_generated,
            "total_preempted": self._total_preempted,
            "last_latency_ms": self._last_latency_ms,
        }
