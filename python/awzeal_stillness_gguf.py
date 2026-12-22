#!/usr/bin/env python3
"""awzeal_stillness_gguf.py — dependency-light GGUF v3 writer/reader for Anima Stillness sidecars.

Anima Stillness = Level 2 Latent Recurrent-Depth Bridge + coupled JEPA energy / halting head
(reference: AitherOS ``lib/training/aithercore_recurrent_bridge.py``).

A ``*.anima-stillness.gguf`` sidecar carries, with exact source dtypes (bit-identical to the
PyTorch checkpoint):

* ``stillness.bridge.*``  — zero-init gated residual bridge (BF16 in the GB10 checkpoint)
      h_in^(k) = h_prelude + sigmoid(gate) * (up(silu(down(rmsnorm(h^(k-1))))) + step_embed[min(k, K)])
* ``stillness.wm.*``      — JEPA latent energy + Brier-calibrated correctness head (F32)
* ``stillness.lora.<layer>.<proj>.{a,b}`` — rank-r core Loop-LoRA (scale alpha/r/K on K-loop runs)

Only numpy is required (torch is needed solely by the converter that reads ``.pt`` checkpoints).
"""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

# GGUF metadata value types
GGUF_UINT8, GGUF_INT8, GGUF_UINT16, GGUF_INT16 = 0, 1, 2, 3
GGUF_UINT32, GGUF_INT32, GGUF_FLOAT32, GGUF_BOOL = 4, 5, 6, 7
GGUF_STRING, GGUF_ARRAY, GGUF_UINT64, GGUF_INT64, GGUF_FLOAT64 = 8, 9, 10, 11, 12

# ggml tensor types used by Stillness sidecars / parity fixtures
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_I32 = 26
GGML_TYPE_BF16 = 30

_GGML_ITEMSIZE = {GGML_TYPE_F32: 4, GGML_TYPE_F16: 2, GGML_TYPE_I32: 4, GGML_TYPE_BF16: 2}
_GGML_NP = {
    GGML_TYPE_F32: np.float32,
    GGML_TYPE_F16: np.float16,
    GGML_TYPE_I32: np.int32,
    GGML_TYPE_BF16: np.uint16,  # raw bf16 bit patterns
}

STILLNESS_ARCH = "anima-stillness"
STILLNESS_FORMAT_VERSION = 1
STILLNESS_SUFFIX = ".anima-stillness.gguf"

# Order of projections inside each core layer, exactly as RecurrentDepthSpineWrapper wraps them
# (self_attn then mlp, each filtered through TARGET_PROJS order).
LORA_PROJS: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

# checkpoint state_dict key -> sidecar tensor name
BRIDGE_TENSORS: Tuple[Tuple[str, str], ...] = (
    ("gate_logit", "stillness.bridge.gate_logit"),
    ("norm_prev.weight", "stillness.bridge.norm_prev.weight"),
    ("norm_out.weight", "stillness.bridge.norm_out.weight"),
    ("down.weight", "stillness.bridge.down.weight"),
    ("up.weight", "stillness.bridge.up.weight"),
    ("step_embed.weight", "stillness.bridge.step_embed.weight"),
)
WM_TENSORS: Tuple[Tuple[str, str], ...] = (
    ("encoder.0.weight", "stillness.wm.enc_norm.weight"),
    ("encoder.1.weight", "stillness.wm.enc1.weight"),
    ("encoder.1.bias", "stillness.wm.enc1.bias"),
    ("encoder.3.weight", "stillness.wm.enc2.weight"),
    ("encoder.3.bias", "stillness.wm.enc2.bias"),
    ("predictor.0.weight", "stillness.wm.pred1.weight"),
    ("predictor.0.bias", "stillness.wm.pred1.bias"),
    ("predictor.2.weight", "stillness.wm.pred2.weight"),
    ("predictor.2.bias", "stillness.wm.pred2.bias"),
    ("halt_head.0.weight", "stillness.wm.halt1.weight"),
    ("halt_head.0.bias", "stillness.wm.halt1.bias"),
    ("halt_head.2.weight", "stillness.wm.halt2.weight"),
    ("halt_head.2.bias", "stillness.wm.halt2.bias"),
)


def lora_tensor_name(layer: int, proj: str, side: str) -> str:
    return f"stillness.lora.{layer}.{proj}.{side}"


@dataclass
class GgufTensorData:
    name: str
    ggml_type: int
    shape: Tuple[int, ...]  # row-major (PyTorch) order; GGUF stores reversed (ne0 innermost)
    data: np.ndarray        # contiguous, dtype per _GGML_NP

    def nbytes(self) -> int:
        return int(self.data.nbytes)


@dataclass
class GgufContents:
    version: int
    alignment: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    metadata_types: Dict[str, int] = field(default_factory=dict)
    tensors: Dict[str, GgufTensorData] = field(default_factory=dict)
    tensor_order: List[str] = field(default_factory=list)


# ----------------------------------------------------------------------------------- writing
def _pack_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_scalar(vtype: int, v: Any) -> bytes:
    fmt = {
        GGUF_UINT8: "<B", GGUF_INT8: "<b", GGUF_UINT16: "<H", GGUF_INT16: "<h",
        GGUF_UINT32: "<I", GGUF_INT32: "<i", GGUF_FLOAT32: "<f", GGUF_BOOL: "<?",
        GGUF_UINT64: "<Q", GGUF_INT64: "<q", GGUF_FLOAT64: "<d",
    }
    if vtype == GGUF_STRING:
        return _pack_str(str(v))
    return struct.pack(fmt[vtype], v)


def _pack_kv(key: str, vtype: int, value: Any) -> bytes:
    out = _pack_str(key) + struct.pack("<I", vtype)
    if vtype == GGUF_ARRAY:
        etype, items = value
        out += struct.pack("<IQ", etype, len(items))
        for it in items:
            out += _pack_scalar(etype, it)
        return out
    return out + _pack_scalar(vtype, value)


def write_gguf(
    path: Path,
    metadata: Sequence[Tuple[str, int, Any]],
    tensors: Sequence[GgufTensorData],
    alignment: int = GGUF_ALIGNMENT,
) -> str:
    """Write a GGUF v3 file. ``metadata`` entries are (key, gguf_type, value); arrays use
    (GGUF_ARRAY, (elem_type, list)). Returns the SHA-256 of the written file."""
    kvs = [("general.alignment", GGUF_UINT32, int(alignment))] + list(metadata)
    header = GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs))
    body = b"".join(_pack_kv(k, t, v) for k, t, v in kvs)

    infos = b""
    offset = 0
    offsets: List[int] = []
    for t in tensors:
        if t.ggml_type not in _GGML_ITEMSIZE:
            raise ValueError(f"unsupported ggml type {t.ggml_type} for {t.name}")
        expect = int(np.prod(t.shape)) * _GGML_ITEMSIZE[t.ggml_type] if t.shape else _GGML_ITEMSIZE[t.ggml_type]
        if t.nbytes() != expect:
            raise ValueError(f"{t.name}: {t.nbytes()} bytes != expected {expect}")
        dims = list(reversed(t.shape)) if t.shape else [1]
        infos += _pack_str(t.name) + struct.pack("<I", len(dims))
        infos += b"".join(struct.pack("<Q", int(d)) for d in dims)
        infos += struct.pack("<IQ", t.ggml_type, offset)
        offsets.append(offset)
        offset += t.nbytes()
        offset = (offset + alignment - 1) // alignment * alignment

    meta_blob = header + body + infos
    pad = (-len(meta_blob)) % alignment
    h = hashlib.sha256()
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        def _w(b: bytes) -> None:
            f.write(b)
            h.update(b)

        _w(meta_blob + b"\x00" * pad)
        pos = 0
        for t, off in zip(tensors, offsets):
            if off > pos:
                _w(b"\x00" * (off - pos))
                pos = off
            raw = np.ascontiguousarray(t.data).tobytes()
            _w(raw)
            pos += len(raw)
        tail = (-pos) % alignment
        if tail:
            _w(b"\x00" * tail)
    tmp.replace(path)
    return h.hexdigest()


# ----------------------------------------------------------------------------------- reading
class _Reader:
    def __init__(self, buf: memoryview) -> None:
        self.buf = buf
        self.pos = 0

    def take(self, fmt: str) -> Any:
        size = struct.calcsize(fmt)
        if self.pos + size > len(self.buf):
            raise ValueError("truncated GGUF")
        v = struct.unpack_from(fmt, self.buf, self.pos)
        self.pos += size
        return v[0] if len(v) == 1 else v

    def string(self) -> str:
        n = self.take("<Q")
        if self.pos + n > len(self.buf):
            raise ValueError("truncated GGUF string")
        s = bytes(self.buf[self.pos:self.pos + n]).decode("utf-8")
        self.pos += n
        return s

    def scalar(self, vtype: int) -> Any:
        fmt = {
            GGUF_UINT8: "<B", GGUF_INT8: "<b", GGUF_UINT16: "<H", GGUF_INT16: "<h",
            GGUF_UINT32: "<I", GGUF_INT32: "<i", GGUF_FLOAT32: "<f", GGUF_BOOL: "<?",
            GGUF_UINT64: "<Q", GGUF_INT64: "<q", GGUF_FLOAT64: "<d",
        }
        if vtype == GGUF_STRING:
            return self.string()
        if vtype not in fmt:
            raise ValueError(f"bad GGUF value type {vtype}")
        return self.take(fmt[vtype])


def read_gguf(path: Path) -> GgufContents:
    raw = Path(path).read_bytes()
    buf = memoryview(raw)
    if bytes(buf[:4]) != GGUF_MAGIC:
        raise ValueError(f"{path}: not a GGUF file")
    r = _Reader(buf)
    r.pos = 4
    version, n_tensors, n_kv = r.take("<IQQ")
    out = GgufContents(version=version, alignment=GGUF_ALIGNMENT)
    for _ in range(n_kv):
        key = r.string()
        vtype = r.take("<I")
        if vtype == GGUF_ARRAY:
            etype, n = r.take("<IQ")
            out.metadata[key] = [r.scalar(etype) for _ in range(n)]
        else:
            out.metadata[key] = r.scalar(vtype)
        out.metadata_types[key] = vtype
    out.alignment = int(out.metadata.get("general.alignment", GGUF_ALIGNMENT))
    infos = []
    for _ in range(n_tensors):
        name = r.string()
        nd = r.take("<I")
        dims = [r.take("<Q") for _ in range(nd)]
        gtype, off = r.take("<IQ")
        infos.append((name, dims, gtype, off))
    data_start = (r.pos + out.alignment - 1) // out.alignment * out.alignment
    for name, dims, gtype, off in infos:
        shape = tuple(reversed(dims))
        n = int(np.prod(shape))
        nbytes = n * _GGML_ITEMSIZE[gtype]
        start = data_start + off
        if start + nbytes > len(raw):
            raise ValueError(f"{name}: tensor data out of bounds")
        arr = np.frombuffer(raw, dtype=_GGML_NP[gtype], count=n, offset=start).reshape(shape)
        out.tensors[name] = GgufTensorData(name=name, ggml_type=gtype, shape=shape, data=arr)
        out.tensor_order.append(name)
    return out


def bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def tensor_as_f32(t: GgufTensorData) -> np.ndarray:
    if t.ggml_type == GGML_TYPE_BF16:
        return bf16_bits_to_f32(np.asarray(t.data))
    return np.asarray(t.data, dtype=np.float32)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stillness_metadata(
    *,
    name: str,
    base_model_id: str,
    hidden_size: int,
    bottleneck: int,
    latent_dim: int,
    halt_hidden: int,
    trained_max_loops: int,
    core_start: int,
    core_end: int,
    num_layers: int,
    lora_rank: int,
    lora_alpha: float,
    lora_count: int,
    halt_prob_threshold: float,
    abstain_prob_threshold: float,
    jepa_energy_threshold: float,
    abstain_energy_mult: float,
    bridge_rms_eps: float,
    wm_rms_eps: float,
    bridge_dtype: str,
    source_sha256: str,
    source_bytes: int,
    source_format: str,
) -> List[Tuple[str, int, Any]]:
    a = "anima_stillness"
    return [
        ("general.architecture", GGUF_STRING, STILLNESS_ARCH),
        ("general.name", GGUF_STRING, name),
        (f"{a}.format_version", GGUF_UINT32, STILLNESS_FORMAT_VERSION),
        (f"{a}.base_model_id", GGUF_STRING, base_model_id),
        (f"{a}.hidden_size", GGUF_UINT32, hidden_size),
        (f"{a}.bridge_bottleneck", GGUF_UINT32, bottleneck),
        (f"{a}.wm_latent_dim", GGUF_UINT32, latent_dim),
        (f"{a}.halt_hidden", GGUF_UINT32, halt_hidden),
        (f"{a}.trained_max_loops", GGUF_UINT32, trained_max_loops),
        (f"{a}.core_start", GGUF_UINT32, core_start),
        (f"{a}.core_end", GGUF_UINT32, core_end),
        (f"{a}.num_layers", GGUF_UINT32, num_layers),
        (f"{a}.lora_rank", GGUF_UINT32, lora_rank),
        (f"{a}.lora_alpha", GGUF_FLOAT64, float(lora_alpha)),
        (f"{a}.lora_count", GGUF_UINT32, lora_count),
        (f"{a}.lora_projs", GGUF_ARRAY, (GGUF_STRING, list(LORA_PROJS))),
        # thresholds kept as float64 so the native comparisons match Python float semantics exactly
        (f"{a}.halt_prob_threshold", GGUF_FLOAT64, float(halt_prob_threshold)),
        (f"{a}.abstain_prob_threshold", GGUF_FLOAT64, float(abstain_prob_threshold)),
        (f"{a}.jepa_energy_threshold", GGUF_FLOAT64, float(jepa_energy_threshold)),
        (f"{a}.abstain_energy_mult", GGUF_FLOAT64, float(abstain_energy_mult)),
        (f"{a}.bridge_rms_eps", GGUF_FLOAT32, float(bridge_rms_eps)),
        (f"{a}.wm_rms_eps", GGUF_FLOAT32, float(wm_rms_eps)),
        (f"{a}.bridge_dtype", GGUF_STRING, bridge_dtype),
        (f"{a}.source.sha256", GGUF_STRING, source_sha256),
        (f"{a}.source.bytes", GGUF_UINT64, int(source_bytes)),
        (f"{a}.source.format", GGUF_STRING, source_format),
    ]


def make_synthetic_zero_init(
    path: Path,
    hidden_size: int = 64,
    bottleneck: int = 16,
    latent_dim: int = 16,
    max_loops: int = 3,
    n_core_layers: int = 2,
    lora_rank: int = 4,
    seed: int = 7,
    trained_like: bool = False,
) -> str:
    """Numpy-only synthetic sidecar matching RecurrentResidualBridge's zero-init (up=0, step=0,
    gate=-2) so native identity can be unit-tested without torch. ``trained_like`` fills up/step
    with small non-zero values to exercise the full bridge path."""
    rng = np.random.default_rng(seed)

    def bf16(x: np.ndarray) -> np.ndarray:
        f = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
        # round-to-nearest-even into bf16 bit patterns
        rounding = ((f >> 16) & 1) + 0x7FFF
        return ((f + rounding) >> 16).astype(np.uint16)

    H, B, L = hidden_size, bottleneck, latent_dim
    up = rng.normal(0, 0.02, (H, B)) if trained_like else np.zeros((H, B))
    step = rng.normal(0, 0.01, (max_loops + 1, H)) if trained_like else np.zeros((max_loops + 1, H))
    if trained_like:
        step[0] = 0.0
    bridge = {
        "stillness.bridge.gate_logit": bf16(np.array(-2.0 if not trained_like else -1.5)).reshape(()),
        "stillness.bridge.norm_prev.weight": bf16(np.ones(H) if not trained_like else 1 + rng.normal(0, 0.05, H)),
        "stillness.bridge.norm_out.weight": bf16(np.ones(H)),
        "stillness.bridge.down.weight": bf16(rng.normal(0, 0.02, (B, H))),
        "stillness.bridge.up.weight": bf16(up),
        "stillness.bridge.step_embed.weight": bf16(step),
    }

    def lin(o: int, i: int) -> Tuple[np.ndarray, np.ndarray]:
        bound = 1.0 / np.sqrt(i)
        return (rng.uniform(-bound, bound, (o, i)).astype(np.float32),
                rng.uniform(-bound, bound, (o,)).astype(np.float32))

    e1w, e1b = lin(L, H)
    e2w, e2b = lin(L, L)
    p1w, p1b = lin(L, L)
    p2w, p2b = lin(L, L)
    h1w, h1b = lin(64, L + 2)
    h2w, h2b = lin(1, 64)
    wm = {
        "stillness.wm.enc_norm.weight": np.ones(H, np.float32),
        "stillness.wm.enc1.weight": e1w, "stillness.wm.enc1.bias": e1b,
        "stillness.wm.enc2.weight": e2w, "stillness.wm.enc2.bias": e2b,
        "stillness.wm.pred1.weight": p1w, "stillness.wm.pred1.bias": p1b,
        "stillness.wm.pred2.weight": p2w, "stillness.wm.pred2.bias": p2b,
        "stillness.wm.halt1.weight": h1w, "stillness.wm.halt1.bias": h1b,
        "stillness.wm.halt2.weight": h2w, "stillness.wm.halt2.bias": h2b,
    }
    tensors: List[GgufTensorData] = []
    for k, v in bridge.items():
        shape = tuple(v.shape) if v.ndim else ()
        tensors.append(GgufTensorData(k, GGML_TYPE_BF16, shape, v.reshape(shape) if shape else v.reshape(1)))
    for k, v in wm.items():
        tensors.append(GgufTensorData(k, GGML_TYPE_F32, tuple(v.shape), np.ascontiguousarray(v)))
    core_start = 1
    for li in range(core_start, core_start + n_core_layers):
        for proj in LORA_PROJS:
            a = bf16(rng.normal(0, 0.05, (lora_rank, H)))
            b = bf16(rng.normal(0, 0.05, (H, lora_rank)) if trained_like else np.zeros((H, lora_rank)))
            tensors.append(GgufTensorData(lora_tensor_name(li, proj, "a"), GGML_TYPE_BF16, a.shape, a))
            tensors.append(GgufTensorData(lora_tensor_name(li, proj, "b"), GGML_TYPE_BF16, b.shape, b))
    meta = stillness_metadata(
        name="synthetic-zero-init" if not trained_like else "synthetic-trained-like",
        base_model_id="synthetic", hidden_size=H, bottleneck=B, latent_dim=L, halt_hidden=64,
        trained_max_loops=max_loops, core_start=core_start, core_end=core_start + n_core_layers,
        num_layers=core_start + n_core_layers + 1, lora_rank=lora_rank, lora_alpha=2.0 * lora_rank,
        lora_count=n_core_layers * len(LORA_PROJS), halt_prob_threshold=0.72,
        abstain_prob_threshold=0.45, jepa_energy_threshold=0.35, abstain_energy_mult=1.6,
        bridge_rms_eps=0.0078125, wm_rms_eps=float(np.finfo(np.float32).eps),
        bridge_dtype="bf16", source_sha256="0" * 64, source_bytes=0, source_format="synthetic",
    )
    return write_gguf(path, meta, tensors)


def _main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    import json

    p = argparse.ArgumentParser(description="Inspect or synthesize Anima Stillness GGUF sidecars")
    sub = p.add_subparsers(dest="cmd", required=True)
    s_info = sub.add_parser("info")
    s_info.add_argument("path")
    s_syn = sub.add_parser("synthetic")
    s_syn.add_argument("path")
    s_syn.add_argument("--trained-like", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "info":
        g = read_gguf(Path(args.path))
        print(json.dumps({"version": g.version, "metadata": g.metadata,
                          "tensors": {n: [g.tensors[n].ggml_type, list(g.tensors[n].shape)]
                                      for n in g.tensor_order},
                          "sha256": sha256_file(Path(args.path))}, indent=2, default=str))
        return 0
    sha = make_synthetic_zero_init(Path(args.path), trained_like=args.trained_like)
    print(f"{args.path} sha256={sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
