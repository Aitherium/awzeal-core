"""awzeal_lora_gguf.py — Pure-Python (zero-PyTorch) GGUF v3 LoRA adapter reader/writer.

Supports llama.cpp-compatible adapter GGUFs for awzeal_qwen4_v2 (AitherZeal-35B /
Qwen4-35B-A3B `qwen4exp`) and dense `qwen3` models:

  Metadata keys:
    general.type         = "adapter"
    adapter.type         = "lora"
    general.architecture = "qwen4exp" | "qwen3"
    adapter.lora.alpha   = float32 (global default; per-tensor override optional)

  Supported Qwen4-35B-A3B targets (pre-Hadamard, unrotated input basis):
    0: attn_q          (full-attention QSA layers, in=2048, out=8192)
    1: attn_k          (full-attention QSA layers, in=2048, out=512)
    2: attn_v          (full-attention QSA layers, in=2048, out=512)
    3: attn_output     (full-attention QSA layers, in=4096, out=2048)
    4: ssm_qkv_gate    (Gated-DeltaNet layers, alias attn_qkv_gate, in=2048, out=12288)
    5: ssm_out         (Gated-DeltaNet layers, in=4096, out=2048)
    6: ffn_gate_shexp  (shared expert gate, in=2048, out=512)
    7: ffn_up_shexp    (shared expert up, in=2048, out=512)
    8: ffn_down_shexp  (shared expert down, in=512, out=2048)

  Routed PTQ1_0 experts (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`) are
  explicitly rejected — a merged low-rank delta cannot be represented accurately
  at 1.75 bits across 256 routed experts.
"""
from __future__ import annotations

import array
import ctypes
import json
import math
import os
import re
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:
    np = None  # type: ignore[assignment]


class _StdlibCtypesView:
    """Minimal numpy-compatible `.ctypes` facade (`data`, `data_as`) over a contiguous `array.array`."""

    __slots__ = ("_buf", "_c_buf")

    def __init__(self, buf: array.array, c_type: Any) -> None:
        self._buf = buf
        self._c_buf = (c_type * len(buf)).from_buffer(buf)

    @property
    def data(self) -> int:
        return int(self._buf.buffer_info()[0])

    def data_as(self, ptr_type: Any) -> Any:
        return ctypes.cast(self._c_buf, ptr_type)


class StdlibArray:
    """Zero-dependency contiguous float32/float16 tensor fallback when `numpy` is unavailable.

    Exposes the subset of `numpy.ndarray` attributes/methods used by `LoraPair`,
    `awzeal_qwen4_v2_serve.py`, `awzeal_serve.py`, and GGUF writers:
    `.shape`, `.ndim`, `.size`, `.dtype`, `.ctypes.data`, `.ctypes.data_as()`,
    `.tobytes()`, `.tolist()`, `len()`, and indexing.
    """

    __slots__ = ("_buf", "shape", "dtype", "_ctypes_view")

    def __init__(self, buf: array.array, shape: Tuple[int, ...], dtype: str = "float32") -> None:
        self._buf = buf
        self.shape = tuple(int(d) for d in shape)
        self.dtype = dtype
        self._ctypes_view: Optional[_StdlibCtypesView] = None

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return len(self._buf)

    @property
    def ctypes(self) -> _StdlibCtypesView:
        if self._ctypes_view is None:
            c_type = ctypes.c_uint16 if self.dtype == "float16" else ctypes.c_float
            self._ctypes_view = _StdlibCtypesView(self._buf, c_type)
        return self._ctypes_view

    def tobytes(self) -> bytes:
        if sys.byteorder != "little":
            tmp = array.array(self._buf.typecode, self._buf)
            tmp.byteswap()
            return tmp.tobytes()
        return self._buf.tobytes()

    def _flat_floats(self) -> List[float]:
        if self.dtype == "float16":
            raw = self.tobytes()
            n = len(self._buf)
            return list(struct.unpack_from(f"<{n}e", raw, 0)) if n else []
        return list(self._buf)

    def tolist(self) -> List[Any]:
        flat = self._flat_floats()
        if len(self.shape) == 1:
            return flat
        if len(self.shape) == 2:
            rows, cols = self.shape
            return [flat[r * cols : (r + 1) * cols] for r in range(rows)]
        return flat

    def __len__(self) -> int:
        return self.shape[0] if self.shape else 0

    def __getitem__(self, idx: Any) -> Any:
        if len(self.shape) == 1:
            if self.dtype == "float16":
                return self._flat_floats()[idx]
            return self._buf[idx]
        if len(self.shape) == 2:
            rows, cols = self.shape
            if isinstance(idx, tuple) and len(idx) == 2:
                r, c = int(idx[0]), int(idx[1])
                if r < 0:
                    r += rows
                if c < 0:
                    c += cols
                if not (0 <= r < rows and 0 <= c < cols):
                    raise IndexError(idx)
                pos = r * cols + c
                if self.dtype == "float16":
                    return struct.unpack("<e", struct.pack("<H", self._buf[pos]))[0]
                return self._buf[pos]
            if isinstance(idx, int):
                r = idx + rows if idx < 0 else idx
                if not (0 <= r < rows):
                    raise IndexError(idx)
                if self.dtype == "float16":
                    row_u16 = self._buf[r * cols : (r + 1) * cols]
                    return [struct.unpack("<e", struct.pack("<H", u))[0] for u in row_u16]
                return list(self._buf[r * cols : (r + 1) * cols])
        raise TypeError(f"Unsupported index {idx!r} for StdlibArray of shape {self.shape}")

    def __repr__(self) -> str:
        return f"StdlibArray(shape={self.shape}, dtype={self.dtype!r})"

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# GGML tensor dtypes supported for LoRA factors
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_BF16 = 30

# Canonical target IDs matching enum Q4LoraTarget / enum bz_lora_target
LORA_TARGET_IDS: Dict[str, int] = {
    "attn_q": 0,
    "attn_k": 1,
    "attn_v": 2,
    "attn_output": 3,
    "ssm_qkv_gate": 4,
    "attn_qkv_gate": 4,
    "ssm_out": 5,
    "ffn_gate_shexp": 6,
    "ffn_up_shexp": 7,
    "ffn_down_shexp": 8,
    "ffn_gate": 6,
    "ffn_up": 7,
    "ffn_down": 8,
}

# Expected (in_dim, out_dim) for Qwen4-35B-A3B (`qwen4exp`)
QWEN4_TARGET_DIMS: Dict[int, Tuple[int, int]] = {
    0: (2048, 8192),
    1: (2048, 512),
    2: (2048, 512),
    3: (4096, 2048),
    4: (2048, 12288),
    5: (4096, 2048),
    6: (2048, 512),
    7: (2048, 512),
    8: (512, 2048),
}

_ROUTED_EXPERT_RE = re.compile(r"^blk\.\d+\.ffn_(gate|up|down)_exps\.")
_LORA_TENSOR_RE = re.compile(
    r"^blk\.(?P<layer>\d+)\.(?P<target>[a-z0-9_]+)(?:\.weight)?\.lora_(?P<side>[ab])$"
)


@dataclass
class LoraPair:
    layer: int
    target_name: str
    target_id: int
    lora_a: np.ndarray  # shape [rank, in_dim], float32
    lora_b: np.ndarray  # shape [out_dim, rank], float32

    @property
    def rank(self) -> int:
        return int(self.lora_a.shape[0])

    @property
    def in_dim(self) -> int:
        return int(self.lora_a.shape[1])

    @property
    def out_dim(self) -> int:
        return int(self.lora_b.shape[0])


@dataclass
class LoraAdapterGGUF:
    path: str
    architecture: str
    alpha: float
    rank: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    pairs: List[LoraPair] = field(default_factory=list)


def _align(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _read_u32(buf: memoryview, pos: int) -> Tuple[int, int]:
    return struct.unpack_from("<I", buf, pos)[0], pos + 4


def _read_u64(buf: memoryview, pos: int) -> Tuple[int, int]:
    return struct.unpack_from("<Q", buf, pos)[0], pos + 8


def _read_str(buf: memoryview, pos: int) -> Tuple[str, int]:
    n, pos = _read_u64(buf, pos)
    s = bytes(buf[pos : pos + n]).decode("utf-8", errors="replace")
    return s, pos + n


def _read_meta_value(buf: memoryview, pos: int, vtype: int) -> Tuple[Any, int]:
    if vtype == GGUF_TYPE_UINT8:
        return struct.unpack_from("<B", buf, pos)[0], pos + 1
    if vtype == GGUF_TYPE_INT8:
        return struct.unpack_from("<b", buf, pos)[0], pos + 1
    if vtype == GGUF_TYPE_UINT16:
        return struct.unpack_from("<H", buf, pos)[0], pos + 2
    if vtype == GGUF_TYPE_INT16:
        return struct.unpack_from("<h", buf, pos)[0], pos + 2
    if vtype == GGUF_TYPE_UINT32:
        return struct.unpack_from("<I", buf, pos)[0], pos + 4
    if vtype == GGUF_TYPE_INT32:
        return struct.unpack_from("<i", buf, pos)[0], pos + 4
    if vtype == GGUF_TYPE_FLOAT32:
        return struct.unpack_from("<f", buf, pos)[0], pos + 4
    if vtype == GGUF_TYPE_BOOL:
        return bool(struct.unpack_from("<B", buf, pos)[0]), pos + 1
    if vtype == GGUF_TYPE_STRING:
        return _read_str(buf, pos)
    if vtype == GGUF_TYPE_UINT64:
        return struct.unpack_from("<Q", buf, pos)[0], pos + 8
    if vtype == GGUF_TYPE_INT64:
        return struct.unpack_from("<q", buf, pos)[0], pos + 8
    if vtype == GGUF_TYPE_FLOAT64:
        return struct.unpack_from("<d", buf, pos)[0], pos + 8
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, pos = _read_u32(buf, pos)
        count, pos = _read_u64(buf, pos)
        items = []
        for _ in range(count):
            v, pos = _read_meta_value(buf, pos, elem_type)
            items.append(v)
        return items, pos
    raise ValueError(f"Unsupported GGUF metadata type {vtype}")


def _decode_f32_stdlib(raw: memoryview, numel: int) -> array.array:
    nbytes = numel * 4
    if len(raw) < nbytes:
        raise ValueError(f"Truncated F32 LoRA tensor data: need {nbytes} bytes, got {len(raw)}")
    arr = array.array("f")
    arr.frombytes(raw[:nbytes])
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def _decode_f16_stdlib(raw: memoryview, numel: int) -> array.array:
    nbytes = numel * 2
    if len(raw) < nbytes:
        raise ValueError(f"Truncated F16 LoRA tensor data: need {nbytes} bytes, got {len(raw)}")
    if numel == 0:
        return array.array("f")
    return array.array("f", struct.unpack_from(f"<{numel}e", raw, 0))


def _decode_bf16_stdlib(raw: memoryview, numel: int) -> array.array:
    nbytes = numel * 2
    if len(raw) < nbytes:
        raise ValueError(f"Truncated BF16 LoRA tensor data: need {nbytes} bytes, got {len(raw)}")
    if numel == 0:
        return array.array("f")
    out = bytearray(numel * 4)
    src = raw[:nbytes]
    # Little-endian IEEE-754 float32 stores its upper 16 bits (BF16) in bytes [2, 3], [6, 7], ...
    out[2::4] = src[0::2]
    out[3::4] = src[1::2]
    arr = array.array("f")
    arr.frombytes(out)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def _pack_f16_stdlib(vals: List[float]) -> bytes:
    if not vals:
        return b""
    try:
        return struct.pack(f"<{len(vals)}e", *vals)
    except OverflowError:
        parts: List[bytes] = []
        for v in vals:
            fv = float(v)
            try:
                parts.append(struct.pack("<e", fv))
            except OverflowError:
                parts.append(struct.pack("<e", math.copysign(math.inf, fv)))
        return b"".join(parts)


def _extract_2d_stdlib(mat: Any, dtype_norm: str) -> Tuple[Tuple[int, int], bytes]:
    if isinstance(mat, StdlibArray):
        if mat.ndim != 2:
            raise ValueError(f"Expected 2D tensor, got shape {mat.shape}")
        rows, cols = mat.shape
        if dtype_norm == "f32" and mat.dtype == "float32":
            return (rows, cols), mat.tobytes()
        if dtype_norm == "f16" and mat.dtype == "float16":
            return (rows, cols), mat.tobytes()
        flat = mat._flat_floats()
    else:
        if not isinstance(mat, (list, tuple)) or not mat:
            raise ValueError("Expected non-empty 2D sequence for LoRA tensor")
        rows = len(mat)
        first = mat[0]
        if not isinstance(first, (list, tuple)):
            raise ValueError("Expected 2D sequence for LoRA tensor")
        cols = len(first)
        flat = []
        for row in mat:
            if not isinstance(row, (list, tuple)) or len(row) != cols:
                raise ValueError("Ragged 2D sequence for LoRA tensor")
            flat.extend(float(x) for x in row)
    if dtype_norm == "f32":
        return (rows, cols), struct.pack(f"<{rows * cols}f", *flat)
    return (rows, cols), _pack_f16_stdlib(flat)


def _extract_1d_f32_stdlib(vec: Any) -> Tuple[int, bytes]:
    if isinstance(vec, StdlibArray):
        flat = vec._flat_floats()
    elif isinstance(vec, (list, tuple)):
        flat = [float(x) for x in vec]
    else:
        raise ValueError("Expected 1D sequence for router bias tensor")
    return len(flat), struct.pack(f"<{len(flat)}f", *flat)


def _decode_tensor_f32(raw: memoryview, ggml_type: int, ne: Tuple[int, ...]) -> Any:
    """Decode a 2D GGUF tensor into C-contiguous float32 [rows, cols].

    GGUF stores dimensions in ggml order (ne[0] = innermost/cols, ne[1] = rows),
    so the C-order array has shape (ne[1], ne[0]). Uses numpy when installed and
    falls back transparently to pure-stdlib `StdlibArray` otherwise.
    """
    if len(ne) != 2:
        raise ValueError(f"LoRA tensor must be 2D, got dims {ne}")
    cols, rows = int(ne[0]), int(ne[1])
    numel = rows * cols
    if ggml_type == GGML_TYPE_F32:
        if np is not None:
            nbytes = numel * 4
            if len(raw) < nbytes:
                raise ValueError(f"Truncated F32 LoRA tensor data: need {nbytes} bytes, got {len(raw)}")
            return np.frombuffer(raw[:nbytes], dtype="<f4").reshape(rows, cols).copy()
        return StdlibArray(_decode_f32_stdlib(raw, numel), (rows, cols), "float32")
    if ggml_type == GGML_TYPE_F16:
        if np is not None:
            nbytes = numel * 2
            if len(raw) < nbytes:
                raise ValueError(f"Truncated F16 LoRA tensor data: need {nbytes} bytes, got {len(raw)}")
            arr = np.frombuffer(raw[:nbytes], dtype="<f2").reshape(rows, cols).astype(np.float32)
            return np.ascontiguousarray(arr)
        return StdlibArray(_decode_f16_stdlib(raw, numel), (rows, cols), "float32")
    if ggml_type == GGML_TYPE_BF16:
        if np is not None:
            nbytes = numel * 2
            if len(raw) < nbytes:
                raise ValueError(f"Truncated BF16 LoRA tensor data: need {nbytes} bytes, got {len(raw)}")
            u16 = np.frombuffer(raw[:nbytes], dtype="<u2").reshape(rows, cols)
            u32 = u16.astype(np.uint32) << 16
            return np.ascontiguousarray(u32.view(np.float32))
        return StdlibArray(_decode_bf16_stdlib(raw, numel), (rows, cols), "float32")
    raise ValueError(f"Unsupported LoRA tensor dtype {ggml_type}; expected F32(0), F16(1), or BF16(30)")


def load_lora_gguf(
    path: str | os.PathLike[str],
    *,
    validate_qwen4_dims: bool = False,
) -> LoraAdapterGGUF:
    """Read and validate an awzeal/llama.cpp LoRA adapter GGUF."""
    p = Path(path)
    data = p.read_bytes()
    mv = memoryview(data)
    if len(mv) < 24 or bytes(mv[:4]) != GGUF_MAGIC:
        raise ValueError(f"{p}: not a GGUF file (bad magic)")
    version, pos = _read_u32(mv, 4)
    if version not in (2, 3):
        raise ValueError(f"{p}: unsupported GGUF version {version}")
    n_tensors, pos = _read_u64(mv, pos)
    n_kv, pos = _read_u64(mv, pos)

    meta: Dict[str, Any] = {}
    for _ in range(n_kv):
        k, pos = _read_str(mv, pos)
        vtype, pos = _read_u32(mv, pos)
        val, pos = _read_meta_value(mv, pos, vtype)
        meta[k] = val

    gtype = str(meta.get("general.type") or "").strip().lower()
    if gtype != "adapter":
        raise ValueError(f"{p}: expected general.type='adapter', got {gtype!r}")
    arch = str(meta.get("general.architecture") or "qwen4exp").strip()
    alpha = float(meta.get("adapter.lora.alpha", 0.0))
    alignment = int(meta.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))

    tensor_infos: List[Tuple[str, Tuple[int, ...], int, int]] = []
    for _ in range(n_tensors):
        name, pos = _read_str(mv, pos)
        ndims, pos = _read_u32(mv, pos)
        dims = []
        for _ in range(ndims):
            d, pos = _read_u64(mv, pos)
            dims.append(d)
        ttype, pos = _read_u32(mv, pos)
        offset, pos = _read_u64(mv, pos)
        tensor_infos.append((name, tuple(dims), ttype, offset))

    data_start = _align(pos, alignment)

    grouped: Dict[Tuple[int, str], Dict[str, np.ndarray]] = {}
    for name, dims, ttype, rel_off in tensor_infos:
        if _ROUTED_EXPERT_RE.match(name):
            raise ValueError(
                f"{p}: tensor {name!r} targets routed PTQ1_0 MoE experts, which are unsupported "
                f"in awzeal LoRA (use attn_q/k/v/output, ssm_qkv_gate/ssm_out, or ffn_*_shexp)"
            )
        m = _LORA_TENSOR_RE.match(name)
        if not m:
            raise ValueError(f"{p}: unrecognized LoRA tensor name {name!r}")
        layer = int(m.group("layer"))
        target_name = m.group("target")
        if target_name not in LORA_TARGET_IDS:
            raise ValueError(f"{p}: unsupported LoRA target {target_name!r} in {name!r}")
        side = m.group("side")
        arr = _decode_tensor_f32(mv[data_start + rel_off :], ttype, dims)
        grouped.setdefault((layer, target_name), {})[side] = arr

    pairs: List[LoraPair] = []
    global_rank = 0
    for (layer, target_name), ab in sorted(grouped.items()):
        if "a" not in ab or "b" not in ab:
            raise ValueError(f"{p}: incomplete LoRA pair for blk.{layer}.{target_name} (need both lora_a and lora_b)")
        a_mat = ab["a"]  # [rank, in_dim]
        b_mat = ab["b"]  # [out_dim, rank]
        if a_mat.shape[0] != b_mat.shape[1]:
            raise ValueError(
                f"{p}: rank mismatch for blk.{layer}.{target_name}: "
                f"lora_a={a_mat.shape}, lora_b={b_mat.shape}"
            )
        tid = LORA_TARGET_IDS[target_name]
        if validate_qwen4_dims and tid in QWEN4_TARGET_DIMS:
            exp_in, exp_out = QWEN4_TARGET_DIMS[tid]
            if (a_mat.shape[1], b_mat.shape[0]) != (exp_in, exp_out):
                raise ValueError(
                    f"{p}: shape mismatch for blk.{layer}.{target_name}: "
                    f"got in={a_mat.shape[1]}, out={b_mat.shape[0]}; expected ({exp_in}, {exp_out})"
                )
        global_rank = global_rank or int(a_mat.shape[0])
        pairs.append(
            LoraPair(
                layer=layer,
                target_name=target_name,
                target_id=tid,
                lora_a=np.ascontiguousarray(a_mat, dtype=np.float32) if np is not None else a_mat,
                lora_b=np.ascontiguousarray(b_mat, dtype=np.float32) if np is not None else b_mat,
            )
        )

    if alpha <= 0.0 and global_rank > 0:
        alpha = float(global_rank)

    return LoraAdapterGGUF(
        path=str(p),
        architecture=arch,
        alpha=alpha,
        rank=global_rank,
        metadata=meta,
        pairs=pairs,
    )


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(key: str, vtype: int, value: Any) -> bytes:
    out = _pack_str(key) + struct.pack("<I", vtype)
    if vtype == GGUF_TYPE_STRING:
        return out + _pack_str(str(value))
    if vtype == GGUF_TYPE_FLOAT32:
        return out + struct.pack("<f", float(value))
    if vtype == GGUF_TYPE_UINT32:
        return out + struct.pack("<I", int(value))
    raise ValueError(f"Unsupported write metadata type {vtype}")


def write_lora_gguf(
    out_path: str | os.PathLike[str],
    pairs: Iterable[Tuple[int, str, np.ndarray, np.ndarray]],
    *,
    alpha: float,
    architecture: str = "qwen4exp",
    dtype: str = "f16",
    extra_metadata: Optional[Dict[str, str]] = None,
) -> Path:
    """Write an awzeal/llama.cpp-compatible LoRA adapter GGUF v3 file.

    Each item in *pairs* is `(layer, target_name, lora_a [r, in], lora_b [out, r])`.
    """
    dtype_norm = dtype.lower().strip()
    if dtype_norm == "f32":
        ggml_t, np_dt = GGML_TYPE_F32, "<f4"
    elif dtype_norm == "f16":
        ggml_t, np_dt = GGML_TYPE_F16, "<f2"
    else:
        raise ValueError(f"Unsupported output dtype {dtype!r}; choose 'f16' or 'f32'")

    kvs: List[Tuple[str, int, Any]] = [
        ("general.type", GGUF_TYPE_STRING, "adapter"),
        ("general.architecture", GGUF_TYPE_STRING, architecture),
        ("adapter.type", GGUF_TYPE_STRING, "lora"),
        ("adapter.lora.alpha", GGUF_TYPE_FLOAT32, float(alpha)),
        ("general.alignment", GGUF_TYPE_UINT32, GGUF_DEFAULT_ALIGNMENT),
    ]
    for k, v in sorted((extra_metadata or {}).items()):
        kvs.append((k, GGUF_TYPE_STRING, str(v)))

    tensors: List[Tuple[str, Tuple[int, int], bytes]] = []
    for layer, target_name, a_mat, b_mat in pairs:
        if target_name not in LORA_TARGET_IDS:
            raise ValueError(f"Unsupported LoRA target {target_name!r}")
        if np is not None and not isinstance(a_mat, StdlibArray) and not isinstance(b_mat, StdlibArray):
            a = np.ascontiguousarray(a_mat, dtype=np_dt)
            b = np.ascontiguousarray(b_mat, dtype=np_dt)
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
                raise ValueError(
                    f"Invalid LoRA shapes for blk.{layer}.{target_name}: a={a.shape}, b={b.shape}"
                )
            a_shape, a_bytes = (int(a.shape[0]), int(a.shape[1])), a.tobytes()
            b_shape, b_bytes = (int(b.shape[0]), int(b.shape[1])), b.tobytes()
        else:
            a_shape, a_bytes = _extract_2d_stdlib(a_mat, dtype_norm)
            b_shape, b_bytes = _extract_2d_stdlib(b_mat, dtype_norm)
            if a_shape[0] != b_shape[1]:
                raise ValueError(
                    f"Invalid LoRA shapes for blk.{layer}.{target_name}: a={a_shape}, b={b_shape}"
                )
        # GGUF dims are (ne0=cols, ne1=rows)
        tensors.append((f"blk.{layer}.{target_name}.weight.lora_a", (a_shape[1], a_shape[0]), a_bytes))
        tensors.append((f"blk.{layer}.{target_name}.weight.lora_b", (b_shape[1], b_shape[0]), b_bytes))

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs))
    for k, vt, val in kvs:
        header += _pack_kv(k, vt, val)

    rel_offset = 0
    for name, (ne0, ne1), raw in tensors:
        header += _pack_str(name)
        header += struct.pack("<IQQIQ", 2, ne0, ne1, ggml_t, rel_offset)
        rel_offset = _align(rel_offset + len(raw), GGUF_DEFAULT_ALIGNMENT)

    pad_len = _align(len(header), GGUF_DEFAULT_ALIGNMENT) - len(header)
    header += b"\x00" * pad_len

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(header)
        for _name, _dims, raw in tensors:
            f.write(raw)
            tpad = _align(len(raw), GGUF_DEFAULT_ALIGNMENT) - len(raw)
            if tpad:
                f.write(b"\x00" * tpad)
    return out


_MOLORA_ROUTER_TENSOR_RE = re.compile(
    r"^blk\.(?P<layer>\d+)\.molora_router\.(?P<part>weight|bias)$"
)


@dataclass
class MoLoraRouterGGUF:
    path: str
    architecture: str
    n_experts: int
    has_base_slot: bool
    top_k: int
    temperature: float
    n_embd: int
    expert_aliases: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    layers: Dict[int, Tuple[np.ndarray, Optional[np.ndarray]]] = field(default_factory=dict)

    @property
    def n_rows(self) -> int:
        return int(self.n_experts) + (1 if self.has_base_slot else 0)


def _decode_tensor_1d_f32(raw: memoryview, ggml_type: int, ne: Tuple[int, ...]) -> Any:
    if len(ne) != 1:
        raise ValueError(f"Expected 1D tensor, got dims {ne}")
    n = int(ne[0])
    if ggml_type == GGML_TYPE_F32:
        if np is not None:
            nbytes = n * 4
            if len(raw) < nbytes:
                raise ValueError(f"Truncated F32 1D tensor: need {nbytes} bytes, got {len(raw)}")
            return np.frombuffer(raw[:nbytes], dtype="<f4").reshape(n).copy()
        return StdlibArray(_decode_f32_stdlib(raw, n), (n,), "float32")
    if ggml_type == GGML_TYPE_F16:
        if np is not None:
            nbytes = n * 2
            if len(raw) < nbytes:
                raise ValueError(f"Truncated F16 1D tensor: need {nbytes} bytes, got {len(raw)}")
            return np.frombuffer(raw[:nbytes], dtype="<f2").reshape(n).astype(np.float32)
        return StdlibArray(_decode_f16_stdlib(raw, n), (n,), "float32")
    if ggml_type == GGML_TYPE_BF16:
        if np is not None:
            nbytes = n * 2
            if len(raw) < nbytes:
                raise ValueError(f"Truncated BF16 1D tensor: need {nbytes} bytes, got {len(raw)}")
            u16 = np.frombuffer(raw[:nbytes], dtype="<u2").reshape(n)
            return np.ascontiguousarray((u16.astype(np.uint32) << 16).view(np.float32))
        return StdlibArray(_decode_bf16_stdlib(raw, n), (n,), "float32")
    raise ValueError(f"Unsupported 1D router tensor dtype {ggml_type}")


def write_molora_router_gguf(
    out_path: str | os.PathLike[str],
    layers: Dict[int, Tuple[np.ndarray, Optional[np.ndarray]]],
    *,
    n_experts: int,
    has_base_slot: bool = True,
    top_k: int = 1,
    temperature: float = 1.0,
    architecture: str = "mistral3",
    expert_aliases: Optional[List[str]] = None,
    extra_metadata: Optional[Dict[str, str]] = None,
) -> Path:
    """Write a Token-Level MoLoRA per-layer linear router GGUF v3 file (~1.6 MiB for 40L x 4 x 5120)."""
    if n_experts <= 0 or n_experts > 8:
        raise ValueError(f"n_experts must be in 1..8, got {n_experts}")
    n_rows = int(n_experts) + (1 if has_base_slot else 0)
    if top_k <= 0 or top_k > n_rows:
        raise ValueError(f"top_k must be in 1..{n_rows}, got {top_k}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not layers:
        raise ValueError("layers must be non-empty")

    n_embd = 0
    tensors: List[Tuple[str, Tuple[int, ...], int, bytes]] = []
    for il in sorted(layers.keys()):
        w_in, b_in = layers[il]
        if np is not None and not isinstance(w_in, StdlibArray):
            w = np.ascontiguousarray(w_in, dtype="<f2")
            if w.ndim != 2 or w.shape[0] != n_rows:
                raise ValueError(f"blk.{il}.molora_router.weight must have shape ({n_rows}, n_embd), got {w.shape}")
            w_rows, w_cols = int(w.shape[0]), int(w.shape[1])
            w_bytes = w.tobytes()
        else:
            (w_rows, w_cols), w_bytes = _extract_2d_stdlib(w_in, "f16")
            if w_rows != n_rows:
                raise ValueError(
                    f"blk.{il}.molora_router.weight must have shape ({n_rows}, n_embd), got {(w_rows, w_cols)}"
                )
        if n_embd == 0:
            n_embd = w_cols
        elif w_cols != n_embd:
            raise ValueError(f"blk.{il}.molora_router.weight n_embd mismatch: {w_cols} != {n_embd}")
        tensors.append((f"blk.{il}.molora_router.weight", (w_cols, w_rows), GGML_TYPE_F16, w_bytes))
        if b_in is not None:
            if np is not None and not isinstance(b_in, StdlibArray):
                b = np.ascontiguousarray(b_in, dtype="<f4").reshape(-1)
                b_len, b_bytes = int(b.shape[0]), b.tobytes()
            else:
                b_len, b_bytes = _extract_1d_f32_stdlib(b_in)
            if b_len != n_rows:
                raise ValueError(f"blk.{il}.molora_router.bias must have length {n_rows}, got ({b_len},)")
            tensors.append((f"blk.{il}.molora_router.bias", (b_len,), GGML_TYPE_F32, b_bytes))

    aliases = [str(a) for a in (expert_aliases or [f"expert_{i}" for i in range(n_experts)])]
    kvs: List[Tuple[str, int, Any]] = [
        ("general.type", GGUF_TYPE_STRING, "molora_router"),
        ("general.architecture", GGUF_TYPE_STRING, architecture),
        ("molora.n_experts", GGUF_TYPE_UINT32, int(n_experts)),
        ("molora.has_base_slot", GGUF_TYPE_UINT32, 1 if has_base_slot else 0),
        ("molora.top_k", GGUF_TYPE_UINT32, int(top_k)),
        ("molora.temperature", GGUF_TYPE_FLOAT32, float(temperature)),
        ("molora.n_embd", GGUF_TYPE_UINT32, int(n_embd)),
        ("molora.expert_aliases", GGUF_TYPE_STRING, json.dumps(aliases)),
        ("general.alignment", GGUF_TYPE_UINT32, GGUF_DEFAULT_ALIGNMENT),
    ]
    for k, v in sorted((extra_metadata or {}).items()):
        kvs.append((k, GGUF_TYPE_STRING, str(v)))

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs))
    for k, vt, val in kvs:
        header += _pack_kv(k, vt, val)

    rel_offset = 0
    for name, dims, ggml_t, raw in tensors:
        header += _pack_str(name)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", int(d))
        header += struct.pack("<IQ", ggml_t, rel_offset)
        rel_offset = _align(rel_offset + len(raw), GGUF_DEFAULT_ALIGNMENT)

    pad_len = _align(len(header), GGUF_DEFAULT_ALIGNMENT) - len(header)
    header += b"\x00" * pad_len

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(header)
        for _name, _dims, _gt, raw in tensors:
            f.write(raw)
            tpad = _align(len(raw), GGUF_DEFAULT_ALIGNMENT) - len(raw)
            if tpad:
                f.write(b"\x00" * tpad)
    return out


def load_molora_router_gguf(path: str | os.PathLike[str]) -> MoLoraRouterGGUF:
    """Read and validate a Token-Level MoLoRA router GGUF v3 file."""
    p = Path(path)
    data = p.read_bytes()
    mv = memoryview(data)
    if len(mv) < 24 or bytes(mv[:4]) != GGUF_MAGIC:
        raise ValueError(f"{p}: not a GGUF file (bad magic)")
    version, pos = _read_u32(mv, 4)
    if version not in (2, 3):
        raise ValueError(f"{p}: unsupported GGUF version {version}")
    n_tensors, pos = _read_u64(mv, pos)
    n_kv, pos = _read_u64(mv, pos)

    meta: Dict[str, Any] = {}
    for _ in range(n_kv):
        k, pos = _read_str(mv, pos)
        vtype, pos = _read_u32(mv, pos)
        val, pos = _read_meta_value(mv, pos, vtype)
        meta[k] = val

    gtype = str(meta.get("general.type") or "").strip().lower()
    if gtype != "molora_router":
        raise ValueError(f"{p}: expected general.type='molora_router', got {gtype!r}")
    arch = str(meta.get("general.architecture") or "mistral3").strip()
    n_experts = int(meta.get("molora.n_experts", 0))
    has_base_slot = bool(int(meta.get("molora.has_base_slot", 1)))
    top_k = int(meta.get("molora.top_k", 1))
    temperature = float(meta.get("molora.temperature", 1.0))
    n_embd = int(meta.get("molora.n_embd", 0))
    alignment = int(meta.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
    raw_aliases = meta.get("molora.expert_aliases", "[]")
    try:
        aliases = [str(x) for x in json.loads(raw_aliases)] if isinstance(raw_aliases, str) else []
    except Exception:
        aliases = []

    tensor_infos: List[Tuple[str, Tuple[int, ...], int, int]] = []
    for _ in range(n_tensors):
        name, pos = _read_str(mv, pos)
        ndims, pos = _read_u32(mv, pos)
        dims = []
        for _ in range(ndims):
            d, pos = _read_u64(mv, pos)
            dims.append(d)
        ttype, pos = _read_u32(mv, pos)
        offset, pos = _read_u64(mv, pos)
        tensor_infos.append((name, tuple(dims), ttype, offset))

    data_start = _align(pos, alignment)
    grouped: Dict[int, Dict[str, np.ndarray]] = {}
    for name, dims, ttype, rel_off in tensor_infos:
        m = _MOLORA_ROUTER_TENSOR_RE.match(name)
        if not m:
            raise ValueError(f"{p}: unrecognized molora_router tensor {name!r}")
        il = int(m.group("layer"))
        part = m.group("part")
        if part == "weight":
            if np is not None:
                arr = _decode_tensor_f32(mv[data_start + rel_off :], ttype, dims).astype(np.float16)
                grouped.setdefault(il, {})["weight"] = np.ascontiguousarray(arr, dtype=np.float16)
            else:
                if len(dims) != 2:
                    raise ValueError(f"{p}: molora_router weight must be 2D, got dims {dims}")
                cols, rows = int(dims[0]), int(dims[1])
                numel = rows * cols
                if ttype == GGML_TYPE_F16:
                    slice_mv = mv[data_start + rel_off :]
                    if len(slice_mv) < numel * 2:
                        raise ValueError(
                            f"{p}: truncated F16 molora_router weight: need {numel * 2} bytes, got {len(slice_mv)}"
                        )
                    u16 = array.array("H")
                    u16.frombytes(slice_mv[: numel * 2])
                    if sys.byteorder != "little":
                        u16.byteswap()
                else:
                    dec = _decode_tensor_f32(mv[data_start + rel_off :], ttype, dims)
                    raw_f16 = _pack_f16_stdlib(dec._flat_floats())
                    u16 = array.array("H")
                    u16.frombytes(raw_f16)
                    if sys.byteorder != "little":
                        u16.byteswap()
                grouped.setdefault(il, {})["weight"] = StdlibArray(u16, (rows, cols), "float16")
        else:
            arr = _decode_tensor_1d_f32(mv[data_start + rel_off :], ttype, dims)
            grouped.setdefault(il, {})["bias"] = (
                np.ascontiguousarray(arr, dtype=np.float32) if np is not None else arr
            )

    n_rows = n_experts + (1 if has_base_slot else 0)
    layers: Dict[int, Tuple[np.ndarray, Optional[np.ndarray]]] = {}
    for il, parts in sorted(grouped.items()):
        if "weight" not in parts:
            raise ValueError(f"{p}: missing weight tensor for layer {il}")
        w = parts["weight"]
        b = parts.get("bias")
        if w.shape[0] != n_rows:
            raise ValueError(f"{p}: layer {il} weight rows {w.shape[0]} != expected {n_rows}")
        if n_embd == 0:
            n_embd = int(w.shape[1])
        elif int(w.shape[1]) != n_embd:
            raise ValueError(f"{p}: layer {il} n_embd {w.shape[1]} != {n_embd}")
        if b is not None and b.shape[0] != n_rows:
            raise ValueError(f"{p}: layer {il} bias len {b.shape[0]} != {n_rows}")
        layers[il] = (w, b)

    return MoLoraRouterGGUF(
        path=str(p),
        architecture=arch,
        n_experts=n_experts,
        has_base_slot=has_base_slot,
        top_k=top_k,
        temperature=temperature,
        n_embd=n_embd,
        expert_aliases=aliases,
        metadata=meta,
        layers=layers,
    )
