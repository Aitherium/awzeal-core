"""Plane-1 Multi-Modality Cartridge Registry & K-Pop 3D Stage Showcase Coordinator.

Wires all 9 verified Plane-1 CUDA+TRT 10.13 cartridges into awzeal_serve.py:
  - kimodo  : /v1/motion/generate       (51-bone SOMA .vrma / glTF motion)
  - stems   : /v1/audio/stems, /v1/audio/sfx
  - spatial : /v1/spatial/depth         (depth + triplane / PLY)
  - doc     : /v1/documents/parse       (OCR + layout + markdown)
  - ts      : /v1/timeseries/forecast   (forecasting + anomaly z-score)
  - a2f     : /v1/a2f/blendshapes       (52 ARKit + VRM expressions)
  - flow    : /v1/flow/interpolate      (optical flow frame interpolation)
  - tabular : /v1/tabular/predict       (in-context classification / regression)
  - gnn     : /v1/gnn/analyze           (CSR graph neural network analysis)

Plus:
  - GET  /v1/plane1/status              (binary presence, loaded state, VRAM, latency)
  - POST /v1/plane1/kpop-showcase       (coordinated multi-modality burst on 5090)

All 9 engines default to lazy on-demand loading (0 MiB VRAM until called),
auto-discovering /opt/awzeal/out-bonsai/<mod>-selftest-sm120.plan when present,
and cleanly returning HTTP 503 if a .plan is not mounted.
"""

from __future__ import annotations

import base64
import io
import math
import os
import struct
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np


OUT_BONSAI_DIR = Path("/opt/awzeal/out-bonsai")

PLANE1_SPECS: dict[str, dict[str, Any]] = {
    "kimodo": {
        "module": "awzeal_kimodo_engine",
        "class": "AwzealKimodoEngine",
        "so": str(OUT_BONSAI_DIR / "libawzeal_kimodo.so"),
        "env_plan": "AWZEAL_KIMODO_PLAN",
        "plan_candidates": [
            str(OUT_BONSAI_DIR / "kimodo-real-sm120.plan"),
            str(OUT_BONSAI_DIR / "kimodo-soma51-sm120.plan"),
            str(OUT_BONSAI_DIR / "kimodo-selftest-sm120.plan"),
        ],
        "endpoints": ["/v1/motion/generate"],
    },
    "stems": {
        "module": "awzeal_stems_engine",
        "class": "AwzealStemsEngine",
        "so": str(OUT_BONSAI_DIR / "libawzeal_stems.so"),
        "env_plan": "AWZEAL_STEMS_PLAN",
        "plan_candidates": [
            str(OUT_BONSAI_DIR / "stems-htdemucs-sm120.plan"),
            str(OUT_BONSAI_DIR / "stems-selftest-sm120.plan"),
        ],
        "endpoints": ["/v1/audio/stems", "/v1/audio/sfx"],
    },
    "spatial": {
        "module": "awzeal_spatial_engine",
        "class": "AwzealSpatialEngine",
        "so": str(OUT_BONSAI_DIR / "libawzeal_spatial.so"),
        "env_plan": "AWZEAL_SPATIAL_PLAN",
        "plan_candidates": [
            str(OUT_BONSAI_DIR / "spatial-real-sm120.plan"),
            str(OUT_BONSAI_DIR / "spatial-depth-triplane-sm120.plan"),
            str(OUT_BONSAI_DIR / "spatial-selftest-sm120.plan"),
        ],
        "endpoints": ["/v1/spatial/depth"],
    },
    "doc": {
        "module": "awzeal_doc_engine",
        "class": "AwzealDocEngine",
        "so": str(OUT_BONSAI_DIR / "libawzeal_doc.so"),
        "env_plan": "AWZEAL_DOC_PLAN",
        "plan_candidates": [
            str(OUT_BONSAI_DIR / "doc-ocr-sm120.plan"),
            str(OUT_BONSAI_DIR / "doc-selftest-sm120.plan"),
        ],
        "endpoints": ["/v1/documents/parse"],
    },
    "ts": {
        "module": "awzeal_ts_engine",
        "class": "AwzealTsEngine",
        "so": str(OUT_BONSAI_DIR / "libawzeal_ts.so"),
        "env_plan": "AWZEAL_TS_PLAN",
        "plan_candidates": [
            str(OUT_BONSAI_DIR / "ts-chronos-sm120.plan"),
            str(OUT_BONSAI_DIR / "ts-selftest-sm120.plan"),
        ],
        "endpoints": ["/v1/timeseries/forecast"],
    },
    "a2f": {
        "module": "awzeal_a2f_engine",
        "class": "AwzealA2fEngine",
        "so": str(OUT_BONSAI_DIR / "libawzeal_a2f.so"),
        "env_plan": "AWZEAL_A2F_PLAN",
        "plan_candidates": [
            str(OUT_BONSAI_DIR / "a2f-arkit52-sm120.plan"),
            str(OUT_BONSAI_DIR / "a2f-selftest-sm120.plan"),
        ],
        "endpoints": ["/v1/a2f/blendshapes"],
    },
    "flow": {
        "module": "awzeal_flow_engine",
        "class": "AwzealFlowEngine",
        "so": str(OUT_BONSAI_DIR / "libawzeal_flow.so"),
        "env_plan": "AWZEAL_FLOW_PLAN",
        "plan_candidates": [
            str(OUT_BONSAI_DIR / "flow-rife-sm120.plan"),
            str(OUT_BONSAI_DIR / "flow-selftest-sm120.plan"),
        ],
        "endpoints": ["/v1/flow/interpolate"],
    },
    "tabular": {
        "module": "awzeal_tabular_engine",
        "class": "AwzealTabularEngine",
        "so": str(OUT_BONSAI_DIR / "libawzeal_tabular.so"),
        "env_plan": "AWZEAL_TABULAR_PLAN",
        "plan_candidates": [
            str(OUT_BONSAI_DIR / "tabular-tabpfn-sm120.plan"),
            str(OUT_BONSAI_DIR / "tabular-selftest-sm120.plan"),
        ],
        "endpoints": ["/v1/tabular/predict"],
    },
    "gnn": {
        "module": "awzeal_gnn_engine",
        "class": "AwzealGnnEngine",
        "so": str(OUT_BONSAI_DIR / "libawzeal_gnn.so"),
        "env_plan": "AWZEAL_GNN_PLAN",
        "plan_candidates": [
            str(OUT_BONSAI_DIR / "gnn-graph-sm120.plan"),
            str(OUT_BONSAI_DIR / "gnn-selftest-sm120.plan"),
        ],
        "endpoints": ["/v1/gnn/analyze"],
    },
    "codec": {
        "module": "awzeal_codec_engine",
        "class": "AwzealCodecEngine",
        "so": str(OUT_BONSAI_DIR / "libawzeal_codec.so"),
        "env_plan": "AWZEAL_CODEC_PLAN",
        "plan_candidates": [
            str(OUT_BONSAI_DIR / "codec-mimi-sm120.plan"),
            str(OUT_BONSAI_DIR / "codec-selftest-sm120.plan"),
        ],
        "endpoints": ["/v1/codec/roundtrip"],
    },
    "seg": {
        "module": "awzeal_seg_engine",
        "class": "AwzealSegEngine",
        "so": str(OUT_BONSAI_DIR / "libawzeal_seg.so"),
        "env_plan": "AWZEAL_SEG_PLAN",
        "plan_candidates": [
            str(OUT_BONSAI_DIR / "seg-matting-sm120.plan"),
            str(OUT_BONSAI_DIR / "seg-selftest-sm120.plan"),
        ],
        "endpoints": ["/v1/seg/matte"],
    },
    "bio": {
        "module": "awzeal_bio_engine",
        "class": "AwzealBioEngine",
        "so": str(OUT_BONSAI_DIR / "libawzeal_bio.so"),
        "env_plan": "AWZEAL_BIO_PLAN",
        "plan_candidates": [
            str(OUT_BONSAI_DIR / "bio-wear-sm120.plan"),
            str(OUT_BONSAI_DIR / "bio-selftest-sm120.plan"),
        ],
        "endpoints": ["/v1/bio/analyze"],
    },
    "act": {
        "module": "awzeal_act_engine",
        "class": "AwzealActEngine",
        "so": str(OUT_BONSAI_DIR / "libawzeal_act.so"),
        "env_plan": "AWZEAL_ACT_PLAN",
        "plan_candidates": [
            str(OUT_BONSAI_DIR / "act-policy-sm120.plan"),
            str(OUT_BONSAI_DIR / "act-selftest-sm120.plan"),
        ],
        "endpoints": ["/v1/act/policy"],
    },
    "worldmodel": {
        "module": "awzeal_worldmodel_engine",
        "class": "AwzealWorldModelEngine",
        "so": str(OUT_BONSAI_DIR / "libawzeal_worldmodel.so"),
        "env_plan": "AWZEAL_WORLDMODEL_PLAN",
        "plan_candidates": [
            str(OUT_BONSAI_DIR / "wm-jepa-sm120.plan"),
            str(OUT_BONSAI_DIR / "wm-selftest-sm120.plan"),
        ],
        "endpoints": ["/v1/worldmodel/rollout"],
    },
    "mcts": {
        "module": "awzeal_mcts_engine",
        "class": "AwzealMctsEngine",
        "so": str(OUT_BONSAI_DIR / "libawzeal_mcts.so"),
        "env_plan": "AWZEAL_MCTS_PLAN",
        "plan_candidates": [
            str(OUT_BONSAI_DIR / "mcts-puct-sm120.plan"),
            str(OUT_BONSAI_DIR / "mcts-selftest-sm120.plan"),
        ],
        "endpoints": ["/v1/mcts/plan"],
    },
    "worldengine": {
        "module": "awzeal_worldengine_engine",
        "class": "AwzealWorldEngine",
        "so": str(OUT_BONSAI_DIR / "libawzeal_worldengine.so"),
        "env_plan": "AWZEAL_WORLDENGINE_PLAN",
        "plan_candidates": [
            str(OUT_BONSAI_DIR / "worldengine-physics-sm120.plan"),
            str(OUT_BONSAI_DIR / "worldengine-selftest-sm120.plan"),
        ],
        "endpoints": ["/v1/worldengine/step"],
    },
    "rerank": {
        "module": "awzeal_rerank_engine",
        "class": "AwzealRerankEngine",
        "so": str(OUT_BONSAI_DIR / "libawzeal_rerank.so"),
        "env_plan": "AWZEAL_RERANK_PLAN",
        "plan_candidates": [
            str(OUT_BONSAI_DIR / "rerank-real-sm120.plan"),
            str(OUT_BONSAI_DIR / "rerank-crossenc-sm120.plan"),
            str(OUT_BONSAI_DIR / "rerank-selftest-sm120.plan"),
        ],
        "endpoints": ["/v1/rerank"],
    },
    "guard": {
        "module": "awzeal_guard_engine",
        "class": "AwzealGuardEngine",
        "so": str(OUT_BONSAI_DIR / "libawzeal_guard.so"),
        "env_plan": "AWZEAL_GUARD_PLAN",
        "plan_candidates": [
            str(OUT_BONSAI_DIR / "guard-real-sm120.plan"),
            str(OUT_BONSAI_DIR / "guard-safety-sm120.plan"),
            str(OUT_BONSAI_DIR / "guard-selftest-sm120.plan"),
        ],
        "endpoints": ["/v1/guard/check"],
    },
}

PLANE1_POST_ROUTES = frozenset(
    {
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
        "/v1/audio/music",
        "/v1/plane1/kpop-showcase",
        "/v1/plane1/unload-all",
    }
)


class Plane1UnavailableError(RuntimeError):
    """Raised when a Plane-1 cartridge .so or .plan is not mounted (maps to HTTP 503)."""


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, bytes):
        return base64.b64encode(obj).decode("ascii")
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return str(obj)


def _decode_rgb_image(val: Any, default_h: int = 128, default_w: int = 128) -> np.ndarray:
    """Decode base64 PNG/JPEG or nested RGB list, or synthesize a deterministic pattern if omitted."""
    if val is None:
        yy, xx = np.mgrid[0:default_h, 0:default_w]
        r = ((xx * 255) // max(1, default_w - 1)).astype(np.uint8)
        g = ((yy * 255) // max(1, default_h - 1)).astype(np.uint8)
        b = (((xx ^ yy) * 3) & 255).astype(np.uint8)
        return np.stack([r, g, b], axis=-1)
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("data:") and "," in s:
            s = s.split(",", 1)[1]
        raw = base64.b64decode(s)
        try:
            from PIL import Image
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            return np.asarray(img, dtype=np.uint8)
        except Exception as exc:
            raise ValueError(f"failed to decode image_b64: {exc}") from exc
    arr = np.asarray(val, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"image array must have shape [H, W, 3], got {arr.shape}")
    return np.ascontiguousarray(arr)


def _make_pcm16_wave(sample_rate: int = 16000, duration_s: float = 0.5, freq_hz: float = 220.0) -> np.ndarray:
    n = max(160, int(sample_rate * duration_s))
    t = np.arange(n, dtype=np.float32) / float(sample_rate)
    sig = (
        0.45 * np.sin(2.0 * math.pi * freq_hz * t)
        + 0.25 * np.sin(2.0 * math.pi * (freq_hz * 2.0) * t)
        + 0.15 * np.sin(2.0 * math.pi * (freq_hz * 3.0) * t)
    )
    env = 0.5 + 0.5 * np.sin(2.0 * math.pi * 4.0 * t)
    return np.clip(sig * env * 28000.0, -32767, 32767).astype(np.int16)


def _pcm16_to_wav_bytes(pcm16: np.ndarray, sample_rate: int = 24000, channels: int = 1) -> bytes:
    pcm = np.ascontiguousarray(pcm16, dtype="<i2")
    data = pcm.tobytes()
    byte_rate = sample_rate * channels * 2
    block_align = channels * 2
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(data),
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        16,
        b"data",
        len(data),
    )
    return header + data


class Plane1Registry:
    """Lazy, zero-VRAM-at-boot registry for all Plane-1 CUDA+TRT cartridges."""

    def __init__(
        self,
        *,
        sana_engine: Any = None,
        acestep_engine: Any = None,
        idle_unload_s: float = 60.0,
    ) -> None:
        self._lock = threading.Lock()
        self._sana_engine = sana_engine
        self._acestep_engine = acestep_engine
        self._idle_unload_s = float(idle_unload_s)
        self._engines: dict[str, Any] = {}
        self._metrics: dict[str, dict[str, Any]] = {
            name: {"calls": 0, "last_latency_ms": None, "last_error": None, "last_ts": None}
            for name in PLANE1_SPECS
        }
        self._showcase_last: dict[str, Any] | None = None

    def _resolve_plan(self, name: str) -> str | None:
        spec = PLANE1_SPECS[name]
        env_val = os.environ.get(spec["env_plan"], "").strip()
        if env_val and os.path.isfile(env_val):
            return env_val
        for cand in spec["plan_candidates"]:
            if os.path.isfile(cand):
                return cand
        return None

    def _get_engine(self, name: str) -> Any:
        spec = PLANE1_SPECS[name]
        so_path = spec["so"]
        if not os.path.isfile(so_path):
            raise Plane1UnavailableError(f"Plane-1 binary not present: {so_path}")
        plan_path = self._resolve_plan(name)
        if not plan_path:
            raise Plane1UnavailableError(
                f"Plane-1 {name} .plan not mounted (set {spec['env_plan']} or mount {spec['plan_candidates'][-1]})"
            )
        with self._lock:
            eng = self._engines.get(name)
            if eng is not None:
                return eng
            import importlib

            mod = importlib.import_module(spec["module"])
            cls = getattr(mod, spec["class"])
            eng = cls(
                plan_path=plan_path,
                lib_path=so_path,
                on_demand=True,
                idle_unload_s=self._idle_unload_s,
            )
            self._engines[name] = eng
            return eng

    def maybe_evict_idle(self) -> list[str]:
        evicted: list[str] = []
        with self._lock:
            items = list(self._engines.items())
        for name, eng in items:
            try:
                if hasattr(eng, "maybe_evict_idle") and eng.maybe_evict_idle():
                    evicted.append(name)
            except Exception:
                pass
        return evicted

    def unload_all(self, *, exclude: tuple[str, ...] = ()) -> dict[str, Any]:
        excl = set(exclude or ())
        unloaded: list[str] = []
        with self._lock:
            items = list(self._engines.items())
        for name, eng in items:
            if name in excl:
                continue
            try:
                if hasattr(eng, "is_loaded") and eng.is_loaded() and hasattr(eng, "unload"):
                    eng.unload()
                    unloaded.append(name)
            except Exception:
                pass
        for extra_name, extra_eng in (("sana", self._sana_engine), ("acestep", self._acestep_engine)):
            if extra_name in excl:
                continue
            if extra_eng is not None and hasattr(extra_eng, "unload"):
                try:
                    was_loaded = bool(extra_eng.is_loaded()) if hasattr(extra_eng, "is_loaded") else True
                    if was_loaded:
                        extra_eng.unload()
                        unloaded.append(extra_name)
                except Exception:
                    pass
        st = self.status()
        return {
            "ok": True,
            "unloaded": unloaded,
            "loaded_count": st["loaded_count"],
            "total_vram_mib": st["total_vram_mib"],
        }

    def close_all(self) -> int:
        closed = 0
        with self._lock:
            items = list(self._engines.items())
            self._engines.clear()
        for _name, eng in items:
            try:
                if hasattr(eng, "close"):
                    eng.close()
                elif hasattr(eng, "unload"):
                    eng.unload()
                closed += 1
            except Exception:
                pass
        for extra in (self._sana_engine, self._acestep_engine):
            if extra is not None:
                try:
                    if hasattr(extra, "close"):
                        extra.close()
                    elif hasattr(extra, "unload"):
                        extra.unload()
                    closed += 1
                except Exception:
                    pass
        return closed

    def _resolve_acestep_plan(self) -> str | None:
        env_val = os.environ.get("AWZEAL_ACESTEP_PLAN", "").strip()
        if env_val and os.path.isfile(env_val):
            return env_val
        for cand in (
            str(OUT_BONSAI_DIR / "acestep-v15-turbo-sm120.plan"),
            str(OUT_BONSAI_DIR / "acestep-selftest-sm120.plan"),
        ):
            if os.path.isfile(cand):
                return cand
        return None

    def _record(self, name: str, dt_ms: float, error: str | None = None) -> None:
        m = self._metrics[name]
        m["calls"] = int(m["calls"]) + 1
        m["last_latency_ms"] = round(dt_ms, 2)
        m["last_error"] = error
        m["last_ts"] = time.time()

    def status(self) -> dict[str, Any]:
        cartridges: dict[str, Any] = {}
        total_vram_bytes = 0
        so_present_count = 0
        plan_present_count = 0
        loaded_count = 0

        # Include SANA & ACE-Step for unified Plane-1 visibility
        for extra_name, extra_eng, so_file, endpoints in (
            ("sana", self._sana_engine, str(OUT_BONSAI_DIR / "libawzeal_sana.so"), ["/v1/images/generations"]),
            ("acestep", self._acestep_engine, str(OUT_BONSAI_DIR / "libawzeal_acestep.so"), ["/v1/audio/music"]),
        ):
            so_ok = os.path.isfile(so_file)
            st = {}
            if extra_eng is not None and hasattr(extra_eng, "status"):
                try:
                    st = extra_eng.status() or {}
                except Exception:
                    st = {}
            loaded = bool(st.get("loaded", False))
            vram_b = int(st.get("vram_bytes", 0) or 0)
            if vram_b == 0 and st.get("vram_mb"):
                vram_b = int(float(st["vram_mb"]) * 1024 * 1024)
            plan_p = st.get("plan_path")
            if extra_name == "acestep" and not plan_p:
                plan_p = self._resolve_acestep_plan()
            plan_ok = bool(plan_p and os.path.isfile(str(plan_p)))
            total_vram_bytes += vram_b
            if so_ok:
                so_present_count += 1
            if plan_ok:
                plan_present_count += 1
            if loaded:
                loaded_count += 1
            cartridges[extra_name] = {
                "so_path": so_file,
                "so_present": so_ok,
                "so_bytes": os.path.getsize(so_file) if so_ok else 0,
                "plan_path": plan_p,
                "plan_present": plan_ok,
                "plan_bytes": os.path.getsize(str(plan_p)) if plan_ok else 0,
                "plan_tier": ("unmounted" if not plan_ok else ("selftest" if "selftest" in str(plan_p) else "real")),
                "loaded": loaded,
                "on_demand": bool(st.get("on_demand", True)),
                "vram_bytes": vram_b,
                "vram_mib": round(vram_b / (1024.0 * 1024.0), 2),
                "last_latency_ms": st.get("last_latency_ms"),
                "endpoints": endpoints,
            }

        for name, spec in PLANE1_SPECS.items():
            so_file = spec["so"]
            so_ok = os.path.isfile(so_file)
            plan_p = self._resolve_plan(name)
            plan_ok = bool(plan_p and os.path.isfile(plan_p))
            eng = self._engines.get(name)
            loaded = False
            vram_b = 0
            if eng is not None:
                try:
                    loaded = bool(eng.is_loaded())
                    vram_b = int(eng.vram_bytes())
                except Exception:
                    loaded = False
                    vram_b = 0
            total_vram_bytes += vram_b
            if so_ok:
                so_present_count += 1
            if plan_ok:
                plan_present_count += 1
            if loaded:
                loaded_count += 1
            met = self._metrics[name]
            cartridges[name] = {
                "so_path": so_file,
                "so_present": so_ok,
                "so_bytes": os.path.getsize(so_file) if so_ok else 0,
                "plan_path": plan_p,
                "plan_present": plan_ok,
                "plan_bytes": os.path.getsize(plan_p) if plan_ok else 0,
                "plan_tier": ("unmounted" if not plan_ok else ("selftest" if "selftest" in str(plan_p) else "real")),
                "loaded": loaded,
                "on_demand": True,
                "vram_bytes": vram_b,
                "vram_mib": round(vram_b / (1024.0 * 1024.0), 2),
                "calls": met["calls"],
                "last_latency_ms": met["last_latency_ms"],
                "last_error": met["last_error"],
                "endpoints": spec["endpoints"],
            }

        return {
            "ok": True,
            "plane": "plane1-cuda-trt10.13",
            "cartridge_count": len(cartridges),
            "so_present_count": so_present_count,
            "plan_present_count": plan_present_count,
            "loaded_count": loaded_count,
            "total_vram_bytes": total_vram_bytes,
            "total_vram_mib": round(total_vram_bytes / (1024.0 * 1024.0), 2),
            "cartridges": cartridges,
            "last_kpop_showcase_ms": (
                self._showcase_last.get("total_ms") if isinstance(self._showcase_last, dict) else None
            ),
        }

    # ---- Individual Plane-1 POST handlers ----

    def handle_motion_generate(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            eng = self._get_engine("kimodo")
            prompt = str(req.get("prompt") or "kpop idol high energy chorus dance").strip()
            frames = int(req.get("frames", 60))
            fps = int(req["fps"]) if req.get("fps") is not None else None
            steps = int(req.get("steps", 6))
            seed = int(req["seed"]) if req.get("seed") is not None else None
            cfg = float(req.get("cfg", 3.5))
            fmt = str(req.get("response_format") or "glb").strip().lower()
            lora = str(req["lora"]).strip() if req.get("lora") is not None else None
            lora_scale = float(req.get("lora_scale", 1.0))
            res = eng.generate_vrma(
                prompt,
                frames=frames,
                fps=fps,
                steps=steps,
                seed=seed,
                cfg=cfg,
                response_format=fmt,
                lora=lora,
                lora_scale=lora_scale,
            )
            dt = (time.perf_counter() - t0) * 1000.0
            self._record("kimodo", dt)
            out = _json_safe(res)
            if isinstance(out, dict):
                out["latency_ms"] = round(dt, 2)
            return out
        except Exception as exc:
            self._record("kimodo", (time.perf_counter() - t0) * 1000.0, str(exc))
            raise

    def handle_audio_stems(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            eng = self._get_engine("stems")
            wav_b64 = req.get("audio_b64") or req.get("wav_b64")
            if wav_b64:
                wav_bytes = base64.b64decode(str(wav_b64))
            else:
                pcm = _make_pcm16_wave(sample_rate=24000, duration_s=0.5, freq_hz=261.63)
                wav_bytes = _pcm16_to_wav_bytes(pcm, sample_rate=24000, channels=1)
            res = eng.separate_audio(wav_bytes)
            dt = (time.perf_counter() - t0) * 1000.0
            self._record("stems", dt)
            out = _json_safe(res)
            if isinstance(out, dict):
                out["latency_ms"] = round(dt, 2)
            return out
        except Exception as exc:
            self._record("stems", (time.perf_counter() - t0) * 1000.0, str(exc))
            raise

    def handle_audio_sfx(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            eng = self._get_engine("stems")
            prompt = str(req.get("prompt") or "kpop arena bass drop riser and crowd cheer").strip()
            duration_s = float(req.get("duration_s", 1.0))
            steps = int(req["steps"]) if req.get("steps") is not None else 4
            seed = int(req["seed"]) if req.get("seed") is not None else None
            cfg = float(req.get("cfg", 4.5))
            res = eng.generate_sfx(prompt, duration_s=duration_s, steps=steps, seed=seed, cfg=cfg)
            dt = (time.perf_counter() - t0) * 1000.0
            self._record("stems", dt)
            out = _json_safe(res)
            if isinstance(out, dict):
                out["latency_ms"] = round(dt, 2)
            return out
        except Exception as exc:
            self._record("stems", (time.perf_counter() - t0) * 1000.0, str(exc))
            raise

    def handle_spatial_depth(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            eng = self._get_engine("spatial")
            rgb = _decode_rgb_image(req.get("image_b64") or req.get("rgb"), 128, 128)
            res = eng.infer_spatial_payload(
                rgb,
                fov_deg=float(req["fov_deg"]) if req.get("fov_deg") is not None else None,
                run_triplane=bool(req.get("run_triplane", True)),
                emit_mesh=bool(req.get("emit_mesh", False)),
            )
            dt = (time.perf_counter() - t0) * 1000.0
            self._record("spatial", dt)
            out = _json_safe(res)
            if isinstance(out, dict):
                out["latency_ms"] = round(dt, 2)
            return out
        except Exception as exc:
            self._record("spatial", (time.perf_counter() - t0) * 1000.0, str(exc))
            raise

    def handle_documents_parse(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            eng = self._get_engine("doc")
            rgb = _decode_rgb_image(req.get("image_b64") or req.get("rgb"), 256, 256)
            conf_thresh = float(req.get("conf_thresh", 0.5))
            res = eng.parse_document(rgb, conf_thresh=conf_thresh)
            dt = (time.perf_counter() - t0) * 1000.0
            self._record("doc", dt)
            out = _json_safe(res)
            if isinstance(out, dict):
                out["latency_ms"] = round(dt, 2)
            return out
        except Exception as exc:
            self._record("doc", (time.perf_counter() - t0) * 1000.0, str(exc))
            raise

    def handle_timeseries_forecast(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            eng = self._get_engine("ts")
            series = req.get("series")
            if series is None:
                t = np.linspace(0.0, 4.0 * math.pi, 64, dtype=np.float32)
                series = [
                    (128.0 + 4.0 * np.sin(t)).tolist(),
                    (0.75 + 0.15 * np.cos(t * 2.0)).tolist(),
                    (62.0 + 3.0 * np.sin(t * 0.5)).tolist(),
                ]
            ch_names = req.get("channel_names") or ["bpm_tempo", "crowd_hype", "gpu_temp_c"]
            z_thresh = float(req.get("anomaly_z_thresh", 2.5))
            res = eng.forecast(series, channel_names=ch_names, anomaly_z_thresh=z_thresh)
            dt = (time.perf_counter() - t0) * 1000.0
            self._record("ts", dt)
            out = _json_safe(res)
            if isinstance(out, dict):
                out["latency_ms"] = round(dt, 2)
            return out
        except Exception as exc:
            self._record("ts", (time.perf_counter() - t0) * 1000.0, str(exc))
            raise

    def handle_a2f_blendshapes(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            eng = self._get_engine("a2f")
            if req.get("pcm16_b64"):
                pcm = np.frombuffer(base64.b64decode(str(req["pcm16_b64"])), dtype=np.int16)
            elif req.get("audio_b64"):
                raw = base64.b64decode(str(req["audio_b64"]))
                pcm = np.frombuffer(raw[44:] if raw[:4] == b"RIFF" else raw, dtype=np.int16)
            elif req.get("pcm16") is not None:
                pcm = np.asarray(req["pcm16"], dtype=np.int16)
            else:
                pcm = _make_pcm16_wave(sample_rate=16000, duration_s=0.5, freq_hz=240.0)
            ema_alpha = float(req.get("ema_alpha", 0.25))
            include_vrm = bool(req.get("include_vrm", True))
            res = eng.infer_pcm16(pcm, ema_alpha=ema_alpha, reset_ema=True, include_vrm=include_vrm)
            dt = (time.perf_counter() - t0) * 1000.0
            self._record("a2f", dt)
            out = _json_safe(res)
            if isinstance(out, dict):
                out["latency_ms"] = round(dt, 2)
            return out
        except Exception as exc:
            self._record("a2f", (time.perf_counter() - t0) * 1000.0, str(exc))
            raise

    def handle_flow_interpolate(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            eng = self._get_engine("flow")
            f0 = _decode_rgb_image(req.get("frame0_b64") or req.get("frame0"), 128, 128)
            f1 = _decode_rgb_image(req.get("frame1_b64") or req.get("frame1"), 128, 128)
            if req.get("frame1_b64") is None and req.get("frame1") is None:
                f1 = np.roll(f0, shift=4, axis=1)
            factor = int(req.get("factor", 2))
            res = eng.interpolate_payload(f0, f1, factor=factor)
            dt = (time.perf_counter() - t0) * 1000.0
            self._record("flow", dt)
            out = _json_safe(res)
            if isinstance(out, dict):
                out["latency_ms"] = round(dt, 2)
            return out
        except Exception as exc:
            self._record("flow", (time.perf_counter() - t0) * 1000.0, str(exc))
            raise

    def handle_tabular_predict(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            eng = self._get_engine("tabular")
            task = str(req.get("task") or "classification").strip().lower()
            if req.get("ctx_rows") and req.get("qry_rows") and req.get("target_col"):
                res = eng.predict_records(
                    req["ctx_rows"],
                    req["qry_rows"],
                    str(req["target_col"]),
                    task=task,
                    feature_cols=req.get("feature_cols"),
                    temperature=float(req.get("temperature", 0.0)),
                )
            else:
                x_ctx = req.get("x_ctx")
                y_ctx = req.get("y_ctx")
                x_qry = req.get("x_qry")
                if x_ctx is None or y_ctx is None or x_qry is None:
                    rng = np.random.default_rng(42)
                    x_ctx = rng.normal(0.0, 1.0, size=(16, 8)).astype(np.float32)
                    y_ctx = (np.arange(16) % 3).astype(np.int64)
                    x_qry = rng.normal(0.0, 1.0, size=(4, 8)).astype(np.float32)
                if task == "regression":
                    res = eng.regress(x_ctx, y_ctx, x_qry)
                else:
                    res = eng.classify(
                        x_ctx,
                        y_ctx,
                        x_qry,
                        num_classes=int(req["num_classes"]) if req.get("num_classes") is not None else None,
                        temperature=float(req.get("temperature", 0.0)),
                    )
            dt = (time.perf_counter() - t0) * 1000.0
            self._record("tabular", dt)
            out = _json_safe(res)
            if isinstance(out, dict):
                out["latency_ms"] = round(dt, 2)
            return out
        except Exception as exc:
            self._record("tabular", (time.perf_counter() - t0) * 1000.0, str(exc))
            raise

    def handle_gnn_analyze(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            eng = self._get_engine("gnn")
            node_feats = req.get("node_feats")
            row_ptr = req.get("row_ptr")
            col_idx = req.get("col_idx")
            node_names = req.get("node_names")
            if node_feats is None or row_ptr is None or col_idx is None:
                # Default 8-spirit AITHER-8 K-Pop V-arrow formation graph
                node_names = ["aither", "iris", "lyra", "demiurge", "atlas", "hera", "saga", "vera"]
                node_feats = np.zeros((8, 16), dtype=np.float32)
                for i in range(8):
                    node_feats[i, 0] = float(i - 3.5) * 0.65  # stage X
                    node_feats[i, 1] = abs(float(i - 3.5)) * 0.45  # V-arrow Z
                    node_feats[i, 2] = 1.0 if i < 3 else 0.7  # spotlight energy
                    node_feats[i, 3] = 128.0 / 200.0  # BPM normalized
                from awzeal_gnn_engine import edge_list_to_csr
                edges = [(i, i + 1) for i in range(7)] + [(i + 1, i) for i in range(7)] + [(0, 2), (2, 0), (1, 3), (3, 1)]
                row_ptr, col_idx, _ = edge_list_to_csr(8, edges)
            res = eng.infer(
                node_feats,
                row_ptr,
                col_idx,
                edge_weights=req.get("edge_weights"),
                node_names=node_names,
                top_k=int(req.get("top_k", 5)),
                anomaly_thresh=float(req.get("anomaly_thresh", 0.0)),
                return_edge_scores=bool(req.get("return_edge_scores", False)),
            )
            dt = (time.perf_counter() - t0) * 1000.0
            self._record("gnn", dt)
            out = _json_safe(res)
            if isinstance(out, dict):
                out["latency_ms"] = round(dt, 2)
            return out
        except Exception as exc:
            self._record("gnn", (time.perf_counter() - t0) * 1000.0, str(exc))
            raise

    # ---- Wave 3 Plane-1 POST handlers (codec, seg, bio, act) + lazy acestep ----

    def handle_codec_roundtrip(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            eng = self._get_engine("codec")
            if req.get("pcm16_b64"):
                sig = np.frombuffer(base64.b64decode(str(req["pcm16_b64"])), dtype=np.int16)
            elif req.get("signal") is not None:
                sig = np.asarray(req["signal"], dtype=np.float32)
            else:
                sig = _make_pcm16_wave(sample_rate=24000, duration_s=0.1, freq_hz=440.0)[:2048]
            active_cb = int(req.get("active_codebooks", 0))
            pack = bool(req.get("pack_bitstream", False))
            res = eng.roundtrip(sig, active_codebooks=active_cb, pack_bitstream=pack)
            dt = (time.perf_counter() - t0) * 1000.0
            self._record("codec", dt)
            out = _json_safe(res)
            if isinstance(out, dict):
                out["latency_ms"] = round(dt, 2)
            return out
        except Exception as exc:
            self._record("codec", (time.perf_counter() - t0) * 1000.0, str(exc))
            raise

    def handle_seg_matte(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            eng = self._get_engine("seg")
            rgb = _decode_rgb_image(req.get("image_b64") or req.get("rgb"), 128, 128)
            points = req.get("points") or [[64.0, 64.0]]
            point_labels = req.get("point_labels") or [1]
            boxes = req.get("boxes")
            res = eng.infer_matting_payload(
                rgb,
                points=points,
                point_labels=point_labels,
                boxes=boxes,
                despill_strength=float(req.get("despill_strength", 0.25)),
            )
            dt = (time.perf_counter() - t0) * 1000.0
            self._record("seg", dt)
            out = _json_safe(res)
            if isinstance(out, dict):
                out["latency_ms"] = round(dt, 2)
            return out
        except Exception as exc:
            self._record("seg", (time.perf_counter() - t0) * 1000.0, str(exc))
            raise

    def handle_bio_analyze(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            eng = self._get_engine("bio")
            signals = req.get("signals")
            if signals is None:
                sr = float(req.get("sample_rate_hz", 50.0))
                t = np.arange(256, dtype=np.float32) / max(1.0, sr)
                sig = np.zeros((16, 256), dtype=np.float32)
                sig[0] = np.sin(2.0 * math.pi * 1.2 * t)  # 72 BPM synthetic PPG
                sig[1] = 0.5 * np.cos(2.0 * math.pi * 1.2 * t)
                signals = sig
            res = eng.fuse(
                signals,
                sample_rate_hz=float(req.get("sample_rate_hz", 0.0)),
                return_fft=bool(req.get("return_fft", False)),
            )
            dt = (time.perf_counter() - t0) * 1000.0
            self._record("bio", dt)
            out = _json_safe(res)
            if isinstance(out, dict):
                out["latency_ms"] = round(dt, 2)
            return out
        except Exception as exc:
            self._record("bio", (time.perf_counter() - t0) * 1000.0, str(exc))
            raise

    def handle_act_policy(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            eng = self._get_engine("act")
            proprio = req.get("proprio")
            vision = req.get("vision")
            if proprio is None and vision is None:
                pdim = int(getattr(eng, "proprio_dim", 14) or 14)
                proprio = [0.0] * min(14, max(1, pdim))
            res = eng.predict(
                proprio=proprio,
                vision=vision,
                prev_action=req.get("prev_action"),
                prev_vel=req.get("prev_vel"),
                hz=float(req.get("hz", 0.0)),
                max_action=float(req.get("max_action", 0.0)),
                max_velocity=float(req.get("max_velocity", 0.0)),
                max_torque=float(req.get("max_torque", 0.0)),
            )
            dt = (time.perf_counter() - t0) * 1000.0
            self._record("act", dt)
            out = _json_safe(res)
            if isinstance(out, dict):
                out["latency_ms"] = round(dt, 2)
            return out
        except Exception as exc:
            self._record("act", (time.perf_counter() - t0) * 1000.0, str(exc))
            raise

    def handle_audio_music(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        # Free SANA + all other P2 cartridges before ACE-Step-1.5 (8.69 GiB) allocates VRAM
        self.unload_all(exclude=("acestep",))
        eng = self._acestep_engine
        if eng is None:
            so_path = str(OUT_BONSAI_DIR / "libawzeal_acestep.so")
            plan_path = self._resolve_acestep_plan()
            if not os.path.isfile(so_path):
                raise Plane1UnavailableError(f"ACE-Step binary not present: {so_path}")
            if not plan_path:
                raise Plane1UnavailableError(
                    "ACE-Step music .plan not mounted (set AWZEAL_ACESTEP_PLAN or mount /opt/awzeal/out-bonsai/acestep-v15-turbo-sm120.plan)"
                )
            with self._lock:
                if self._acestep_engine is None:
                    from awzeal_acestep_engine import AwzealAceStepEngine
                    self._acestep_engine = AwzealAceStepEngine(
                        plan_path=plan_path,
                        lib_path=so_path,
                        on_demand=True,
                        idle_unload_s=self._idle_unload_s,
                    )
                eng = self._acestep_engine
        prompt = str(req.get("prompt") or "upbeat cyberpunk kpop synth pop 126 bpm").strip()
        lyrics = str(req.get("lyrics") or "")
        duration_s = float(req.get("duration_s", req.get("duration", 30.0)))
        steps_raw = req.get("steps", req.get("num_inference_steps"))
        steps = int(steps_raw) if steps_raw is not None else None
        seed = int(req["seed"]) if req.get("seed") is not None else None
        cfg = float(req.get("cfg", req.get("guidance_scale", 7.0)))
        lora = str(req["lora"]).strip() if req.get("lora") is not None else None
        lora_scale = float(req.get("lora_scale", 1.0)) if req.get("lora_scale") is not None else 1.0
        res = eng.generate_wav(
            prompt,
            lyrics=lyrics,
            duration_s=duration_s,
            steps=steps,
            seed=seed,
            cfg=cfg,
            lora=lora,
            lora_scale=lora_scale,
        )
        dt = (time.perf_counter() - t0) * 1000.0
        out = _json_safe(res)
        if isinstance(out, dict):
            out["latency_ms"] = round(dt, 2)
        return out

    # ---- Wave 4 World Engine POST handlers (worldmodel, mcts, worldengine, rerank, guard) ----

    def handle_worldmodel_rollout(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            eng = self._get_engine("worldmodel")
            z_dim = int(getattr(eng, "latent_dim", 32) or 32)
            a_dim = int(getattr(eng, "action_dim", 8) or 8)
            batch = int(req.get("batch", 8))
            horizon = int(req.get("horizon", 4))
            z_init = req.get("z_init")
            actions = req.get("actions")
            if z_init is None:
                z_init = np.zeros((batch, z_dim), dtype=np.float32)
            if actions is None:
                actions = np.zeros((batch, horizon, a_dim), dtype=np.float32)
            res = eng.rollout(
                z_init,
                actions,
                horizon=horizon,
                gamma=float(req.get("gamma", 0.99)),
                return_trajectory=bool(req.get("return_trajectory", False)),
            )
            dt = (time.perf_counter() - t0) * 1000.0
            self._record("worldmodel", dt)
            out = _json_safe(res)
            if isinstance(out, dict):
                out["latency_ms"] = round(dt, 2)
            return out
        except Exception as exc:
            self._record("worldmodel", (time.perf_counter() - t0) * 1000.0, str(exc))
            raise

    def handle_mcts_plan(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            eng = self._get_engine("mcts")
            s_dim = int(getattr(eng, "state_dim", 32) or 32)
            root_state = req.get("root_state")
            if root_state is None:
                root_state = np.zeros((s_dim,), dtype=np.float32)
            res = eng.search(
                root_state,
                num_actions=int(req["num_actions"]) if req.get("num_actions") is not None else None,
                num_rollouts=int(req.get("num_rollouts", 512)),
                max_depth=int(req.get("max_depth", 0)),
                action_rewards=req.get("action_rewards"),
                action_mask=req.get("action_mask"),
                action_names=req.get("action_names"),
                c_puct=float(req.get("c_puct", 0.0)),
                gamma=float(req.get("gamma", 0.0)),
            )
            dt = (time.perf_counter() - t0) * 1000.0
            self._record("mcts", dt)
            out = _json_safe(res)
            if isinstance(out, dict):
                out["latency_ms"] = round(dt, 2)
            return out
        except Exception as exc:
            self._record("mcts", (time.perf_counter() - t0) * 1000.0, str(exc))
            raise

    def handle_worldengine_step(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            eng = self._get_engine("worldengine")
            poses = req.get("poses")
            vels = req.get("vels")
            if poses is None:
                n_ent = int(req.get("num_entities", 8))
                poses = np.zeros((n_ent, 3, 7), dtype=np.float32)
                poses[:, :, 1] = 1.0  # y height
                poses[:, :, 6] = 1.0  # qw identity quaternion
                for i in range(n_ent):
                    poses[i, :, 0] = float(i - 3.5) * 0.7
            if vels is None:
                n_ent = len(poses)
                vels = np.zeros((n_ent, 3, 6), dtype=np.float32)
            res = eng.step(
                poses,
                vels,
                actions=req.get("actions"),
                capsule_params=req.get("capsule_params"),
                dt=float(req.get("dt", 0.0)),
                residual_scale=float(req.get("residual_scale", -1.0)),
            )
            dt = (time.perf_counter() - t0) * 1000.0
            self._record("worldengine", dt)
            out = _json_safe(res)
            if isinstance(out, dict):
                out["latency_ms"] = round(dt, 2)
            return out
        except Exception as exc:
            self._record("worldengine", (time.perf_counter() - t0) * 1000.0, str(exc))
            raise

    def handle_rerank(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            eng = self._get_engine("rerank")
            query = str(req.get("query") or "RTX 5090 Plane-1 CUDA TensorRT world engine").strip()
            docs = req.get("documents")
            if not docs:
                docs = [
                    "Plane-1 native CUDA TensorRT 10.13 world engine on RTX 5090",
                    "Sourdough bread baking recipe with flour and water",
                    "Blackwell SM 120 GPU MCTS and latent JEPA rollout kernel",
                ]
            res = eng.rerank(
                query,
                [str(d) for d in docs],
                top_k=int(req["top_k"]) if req.get("top_k") is not None else None,
                temperature=float(req.get("temperature", 0.0)),
            )
            dt = (time.perf_counter() - t0) * 1000.0
            self._record("rerank", dt)
            out = _json_safe(res)
            if isinstance(out, dict):
                out["latency_ms"] = round(dt, 2)
            return out
        except Exception as exc:
            self._record("rerank", (time.perf_counter() - t0) * 1000.0, str(exc))
            raise

    def handle_guard_check(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            eng = self._get_engine("guard")
            prompt = str(req.get("prompt") or req.get("text") or "Hello Aither, show me the K-pop 3D stage status.").strip()
            res = eng.classify(
                prompt,
                warn_thresholds=req.get("warn_thresholds"),
                block_thresholds=req.get("block_thresholds"),
                surface=req.get("surface"),
            )
            dt = (time.perf_counter() - t0) * 1000.0
            self._record("guard", dt)
            out = _json_safe(res)
            if isinstance(out, dict):
                out["latency_ms"] = round(dt, 2)
            return out
        except Exception as exc:
            self._record("guard", (time.perf_counter() - t0) * 1000.0, str(exc))
            raise

    # ---- Coordinated K-Pop 3D Stage Multi-Modality Showcase ----

    def handle_kpop_showcase(self, req: dict[str, Any]) -> dict[str, Any]:
        """Run a coordinated live multi-modality burst on the RTX 5090.

        Modalities executed:
          1. SANA 1.6B  -> K-Pop neon cyberpunk concert stage backdrop PNG (b64)
          2. Kimodo     -> 51-bone SOMA .vrma choreography clip (b64 GLB)
          3. A2F        -> 52 ARKit blendshapes + VRM expressions
          4. Stems/SFX  -> K-Pop arena riser SFX WAV + stem separation
          5. TimeSeries -> Live stage BPM / crowd hype / GPU thermal forecast
          6. GNN        -> 8-spirit AITHER-8 V-arrow formation & collision graph analysis
        Optional (when include_all=True): spatial, doc, flow, tabular as well.
        """
        t_start = time.perf_counter()
        latencies_ms: dict[str, float] = {}
        outputs: dict[str, Any] = {}
        errors: dict[str, str] = {}

        stage_prompt = str(
            req.get("backdrop_prompt")
            or "ultra-detailed neon cyberpunk K-pop stadium concert stage, holographic obsidian arches, magenta and cyan volumetric laser beams, giant LED backdrop, 8k concert photography"
        ).strip()
        motion_prompt = str(
            req.get("motion_prompt")
            or "kpop idol high energy chorus drop V-arrow spin and crowd point"
        ).strip()
        sfx_prompt = str(
            req.get("sfx_prompt")
            or "kpop stadium bass drop synth riser with neon laser sweep"
        ).strip()
        include_b64 = bool(req.get("include_b64", True))
        include_all = bool(req.get("include_all", False))

        # 1. SANA 1.6B Stage Backdrop
        t0 = time.perf_counter()
        if self._sana_engine is not None:
            try:
                sana_res = self._sana_engine.generate_image(
                    stage_prompt,
                    size=str(req.get("backdrop_size") or "1024x1024"),
                    steps=int(req.get("backdrop_steps", 2)),
                    seed=int(req.get("seed", 2026)),
                    cfg=float(req.get("backdrop_cfg", 4.5)),
                    response_format="b64_json",
                )
                dt = round((time.perf_counter() - t0) * 1000.0, 2)
                latencies_ms["sana_backdrop"] = dt
                b64_img = ""
                if isinstance(sana_res, dict):
                    data_list = sana_res.get("data") or []
                    if data_list and isinstance(data_list[0], dict):
                        b64_img = str(data_list[0].get("b64_json") or "")
                outputs["sana_backdrop"] = {
                    "ok": True,
                    "model": sana_res.get("model", "sana-sprint-1.6b") if isinstance(sana_res, dict) else "sana",
                    "width": sana_res.get("width", 1024) if isinstance(sana_res, dict) else 1024,
                    "height": sana_res.get("height", 1024) if isinstance(sana_res, dict) else 1024,
                    "png_b64_len": len(b64_img),
                    "b64_json": b64_img if include_b64 else b64_img[:120] + "...",
                    "latency_ms": dt,
                }
            except Exception as exc:
                latencies_ms["sana_backdrop"] = round((time.perf_counter() - t0) * 1000.0, 2)
                errors["sana_backdrop"] = str(exc)
        else:
            errors["sana_backdrop"] = "SANA engine not configured"

        # 2. Kimodo 51-bone .vrma
        t0 = time.perf_counter()
        try:
            k_res = self.handle_motion_generate(
                {"prompt": motion_prompt, "frames": int(req.get("frames", 60)), "steps": 4, "seed": 2026, "response_format": "glb"}
            )
            dt = round((time.perf_counter() - t0) * 1000.0, 2)
            latencies_ms["kimodo_vrma"] = dt
            k_data = k_res.get("data") or []
            vrma_b64 = ""
            if isinstance(k_data, list) and k_data and isinstance(k_data[0], dict):
                vrma_b64 = str(k_data[0].get("b64_glb") or k_data[0].get("b64_json") or k_data[0].get("b64_vrma") or "")
            if not vrma_b64:
                vrma_b64 = str(k_res.get("vrma_b64") or k_res.get("glb_b64") or k_res.get("data_b64") or "")
            k_meta = k_res.get("awzeal") or {}
            outputs["kimodo_vrma"] = {
                "ok": True,
                "num_bones": len(k_res.get("bones") or []) or k_meta.get("num_bones", 51),
                "frames": k_meta.get("frames", k_res.get("frames", 60)),
                "fps": k_meta.get("fps", k_res.get("fps", 30)),
                "vrma_b64_len": len(vrma_b64),
                "vrma_b64": vrma_b64 if include_b64 else vrma_b64[:120] + "...",
                "latency_ms": dt,
            }
        except Exception as exc:
            latencies_ms["kimodo_vrma"] = round((time.perf_counter() - t0) * 1000.0, 2)
            errors["kimodo_vrma"] = str(exc)

        # 3. A2F 52-ARKit blendshapes + VRM expressions
        t0 = time.perf_counter()
        try:
            a2f_res = self.handle_a2f_blendshapes({"ema_alpha": 0.25, "include_vrm": True})
            dt = round((time.perf_counter() - t0) * 1000.0, 2)
            latencies_ms["a2f_blendshapes"] = dt
            frames_bs = a2f_res.get("blendshapes") or a2f_res.get("arkit_weights") or []
            vrm_expr = a2f_res.get("vrm_expressions") or []
            outputs["a2f_blendshapes"] = {
                "ok": True,
                "num_frames": a2f_res.get("num_frames", len(frames_bs)),
                "num_blendshapes": a2f_res.get("num_blendshapes", 52),
                "fps": a2f_res.get("fps", 30),
                "sample_frame_0": frames_bs[0] if frames_bs else None,
                "vrm_expressions_frame_0": vrm_expr[0] if vrm_expr else None,
                "latency_ms": dt,
            }
        except Exception as exc:
            latencies_ms["a2f_blendshapes"] = round((time.perf_counter() - t0) * 1000.0, 2)
            errors["a2f_blendshapes"] = str(exc)

        # 4. Stems & SFX
        t0 = time.perf_counter()
        try:
            sfx_res = self.handle_audio_sfx({"prompt": sfx_prompt, "duration_s": 1.0, "steps": 4, "seed": 2026})
            wav_b64 = sfx_res.get("b64_wav") or sfx_res.get("wav_b64") or sfx_res.get("audio_b64") or ""
            stems_res = self.handle_audio_stems({"audio_b64": wav_b64} if wav_b64 else {})
            dt = round((time.perf_counter() - t0) * 1000.0, 2)
            latencies_ms["stems_sfx"] = dt
            stems_dict = stems_res.get("stems") if isinstance(stems_res, dict) else {}
            outputs["stems_sfx"] = {
                "ok": True,
                "sfx_sample_rate": sfx_res.get("sample_rate", 24000),
                "sfx_wav_bytes": sfx_res.get("bytes", 0),
                "sfx_wav_b64_len": len(str(wav_b64)),
                "sfx_wav_b64": str(wav_b64) if include_b64 else str(wav_b64)[:120] + "...",
                "stem_names": list(stems_dict.keys()) if isinstance(stems_dict, dict) else [],
                "latency_ms": dt,
            }
        except Exception as exc:
            latencies_ms["stems_sfx"] = round((time.perf_counter() - t0) * 1000.0, 2)
            errors["stems_sfx"] = str(exc)

        # 5. Time-Series Stage Telemetry Forecast
        t0 = time.perf_counter()
        try:
            ts_res = self.handle_timeseries_forecast({})
            dt = round((time.perf_counter() - t0) * 1000.0, 2)
            latencies_ms["ts_telemetry"] = dt
            p50 = ts_res.get("p50") or ts_res.get("forecast") or []
            h_len = len(p50[0]) if (isinstance(p50, list) and p50 and isinstance(p50[0], list)) else ts_res.get("horizon_len")
            outputs["ts_telemetry"] = {
                "ok": True,
                "channels": ts_res.get("channel_names") or ["bpm_tempo", "crowd_hype", "gpu_temp_c"],
                "horizon_len": h_len,
                "forecast_preview": p50[:3] if isinstance(p50, list) else [],
                "channel_max_abs_z": ts_res.get("channel_max_abs_z", []),
                "latency_ms": dt,
            }
        except Exception as exc:
            latencies_ms["ts_telemetry"] = round((time.perf_counter() - t0) * 1000.0, 2)
            errors["ts_telemetry"] = str(exc)

        # 6. GNN 8-Spirit Formation Graph Analysis
        t0 = time.perf_counter()
        try:
            gnn_res = self.handle_gnn_analyze({})
            dt = round((time.perf_counter() - t0) * 1000.0, 2)
            latencies_ms["gnn_formation"] = dt
            outputs["gnn_formation"] = {
                "ok": True,
                "num_nodes": len(gnn_res.get("anomaly_scores") or []) or gnn_res.get("num_nodes", 8),
                "top_nodes": gnn_res.get("top_k_nodes") or gnn_res.get("top_nodes") or [],
                "top_scores": gnn_res.get("top_k_scores") or [],
                "latency_ms": dt,
            }
        except Exception as exc:
            latencies_ms["gnn_formation"] = round((time.perf_counter() - t0) * 1000.0, 2)
            errors["gnn_formation"] = str(exc)

        # Optional: remaining 4 modalities when include_all=True
        if include_all:
            for extra_key, fn in (
                ("spatial_depth", lambda: self.handle_spatial_depth({})),
                ("doc_parse", lambda: self.handle_documents_parse({})),
                ("flow_interp", lambda: self.handle_flow_interpolate({})),
                ("tabular_pred", lambda: self.handle_tabular_predict({})),
            ):
                t0 = time.perf_counter()
                try:
                    r = fn()
                    dt = round((time.perf_counter() - t0) * 1000.0, 2)
                    latencies_ms[extra_key] = dt
                    outputs[extra_key] = {"ok": True, "latency_ms": dt, "keys": list(r.keys()) if isinstance(r, dict) else []}
                except Exception as exc:
                    latencies_ms[extra_key] = round((time.perf_counter() - t0) * 1000.0, 2)
                    errors[extra_key] = str(exc)

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        summary = {
            "ok": len(errors) == 0,
            "showcase": "plane1-kpop-3d-stage",
            "total_ms": total_ms,
            "latencies_ms": latencies_ms,
            "modalities_succeeded": list(outputs.keys()),
            "errors": errors,
            "outputs": outputs,
        }
        self._showcase_last = {"total_ms": total_ms, "latencies_ms": latencies_ms, "ok": summary["ok"]}
        return summary

    def handle_post(self, path_only: str, req: dict[str, Any]) -> dict[str, Any]:
        dispatch = {
            "/v1/motion/generate": self.handle_motion_generate,
            "/v1/audio/stems": self.handle_audio_stems,
            "/v1/audio/sfx": self.handle_audio_sfx,
            "/v1/spatial/depth": self.handle_spatial_depth,
            "/v1/documents/parse": self.handle_documents_parse,
            "/v1/timeseries/forecast": self.handle_timeseries_forecast,
            "/v1/a2f/blendshapes": self.handle_a2f_blendshapes,
            "/v1/flow/interpolate": self.handle_flow_interpolate,
            "/v1/tabular/predict": self.handle_tabular_predict,
            "/v1/gnn/analyze": self.handle_gnn_analyze,
            "/v1/codec/roundtrip": self.handle_codec_roundtrip,
            "/v1/seg/matte": self.handle_seg_matte,
            "/v1/bio/analyze": self.handle_bio_analyze,
            "/v1/act/policy": self.handle_act_policy,
            "/v1/worldmodel/rollout": self.handle_worldmodel_rollout,
            "/v1/mcts/plan": self.handle_mcts_plan,
            "/v1/worldengine/step": self.handle_worldengine_step,
            "/v1/rerank": self.handle_rerank,
            "/v1/guard/check": self.handle_guard_check,
            "/v1/audio/music": self.handle_audio_music,
            "/v1/plane1/kpop-showcase": self.handle_kpop_showcase,
            "/v1/plane1/unload-all": lambda _req: self.unload_all(),
        }
        fn = dispatch.get(path_only)
        if fn is None:
            raise ValueError(f"unsupported Plane-1 route: {path_only}")
        return fn(req)
