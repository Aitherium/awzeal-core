#!/usr/bin/env python3
"""pack_whisper_gguf.py — Pure-Python + NumPy CTranslate2 -> GGUF v3 Q8_0 packer
for deepdml/faster-whisper-large-v3-turbo-ct2 -> Plane 1 Native CUDA (`libawzeal_whisper.so`).

Reads a CTranslate2 Whisper `model.bin` directly (binary format v4..v6, zero PyTorch /
zero ctranslate2 runtime dependency), unfuses CTranslate2's concatenated QKV / KV
projection matrices and verifies zero key biases, quantizes transformer encoder/decoder
linear weights and token embeddings to GGML Q8_0 (34 B / 32 elements), keeps conv1/conv2,
positional embeddings, LayerNorm weights/biases, and linear biases in F32, and writes an
alignment-32 GGUF v3 binary matching every `wh_find(...)` tensor name, `ne` dimension
order, and metadata key expected by `src/cuda/awzeal_whisper.cu`.

Also copies `tokenizer.json`, `config.json`, and `preprocessor_config.json` alongside the
output GGUF so `WhisperTokenizer` in `/opt/awzeal/awzeal_audio_engine.py` can load
directly from the GGUF directory.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

GGUF_MAGIC = 0x46554747  # "GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

# GGML tensor dtypes (matches WhGgmlType in awzeal_whisper.cu)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8

# GGUF metadata value types (matches WhGgufValType in awzeal_whisper.cu)
GT_UINT8 = 0
GT_INT8 = 1
GT_UINT16 = 2
GT_INT16 = 3
GT_UINT32 = 4
GT_INT32 = 5
GT_FLOAT32 = 6
GT_BOOL = 7
GT_STRING = 8
GT_ARRAY = 9
GT_UINT64 = 10
GT_INT64 = 11
GT_FLOAT64 = 12

DEFAULT_CT2_SNAPSHOT = (
    "/srv/aither-models/whisper-hf/"
    "models--deepdml--faster-whisper-large-v3-turbo-ct2/snapshots/"
    "4df90f75321148c3a29a9e2351b7ddf8f5b115a8"
)
DEFAULT_OUT_DIR = "/srv/aither-models/whisper-gguf"
DEFAULT_OUT_FILE = "whisper-large-v3-turbo-q8_0.gguf"

SIDE_FILES = (
    "tokenizer.json",
    "config.json",
    "preprocessor_config.json",
)


# ---------------------------------------------------------------------------
# 1. Pure-Python + NumPy CTranslate2 `model.bin` Binary Parser
# ---------------------------------------------------------------------------

# CTranslate2 DataType enum (include/ctranslate2/types.h)
CT2_DTYPE_FLOAT32 = 0
CT2_DTYPE_INT8 = 1
CT2_DTYPE_INT16 = 2
CT2_DTYPE_INT32 = 3
CT2_DTYPE_FLOAT16 = 4
CT2_DTYPE_BFLOAT16 = 5

_CT2_DTYPE_INFO: dict[int, tuple[str, Any, int]] = {
    CT2_DTYPE_FLOAT32: ("FLOAT32", np.float32, 4),
    CT2_DTYPE_INT8: ("INT8", np.int8, 1),
    CT2_DTYPE_INT16: ("INT16", np.int16, 2),
    CT2_DTYPE_INT32: ("INT32", np.int32, 4),
    CT2_DTYPE_FLOAT16: ("FLOAT16", np.float16, 2),
    CT2_DTYPE_BFLOAT16: ("BFLOAT16", np.uint16, 2),
}


@dataclass(frozen=True)
class CT2Variable:
    name: str
    shape: tuple[int, ...]
    dtype_id: int
    dtype_name: str
    data_offset: int
    nbytes: int


class CT2ModelReader:
    """Zero-dependency streaming reader for CTranslate2 `model.bin` (binary v4..v6)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fp = open(self.path, "rb")
        self.file_size = os.fstat(self._fp.fileno()).st_size
        self.binary_version: int = 0
        self.spec: str = ""
        self.spec_revision: int = 0
        self.variables: dict[str, CT2Variable] = {}
        self.aliases: dict[str, str] = {}
        self._parse_index()

    def close(self) -> None:
        self._fp.close()

    def __enter__(self) -> "CT2ModelReader":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _read_exact(self, n: int) -> bytes:
        data = self._fp.read(n)
        if len(data) != n:
            raise EOFError(f"Unexpected EOF in {self.path} (wanted {n} B, got {len(data)} B)")
        return data

    def _read_str_u16(self) -> str:
        slen = struct.unpack("<H", self._read_exact(2))[0]
        return self._read_exact(slen).rstrip(b"\x00").decode("utf-8")

    def _parse_index(self) -> None:
        self._fp.seek(0)
        self.binary_version = struct.unpack("<I", self._read_exact(4))[0]
        if self.binary_version < 4 or self.binary_version > 6:
            raise ValueError(
                f"Unsupported CTranslate2 binary version {self.binary_version} (expected 4..6)"
            )

        self.spec = self._read_str_u16()
        self.spec_revision = struct.unpack("<I", self._read_exact(4))[0]
        n_vars = struct.unpack("<I", self._read_exact(4))[0]

        for _ in range(n_vars):
            name = self._read_str_u16()
            rank = struct.unpack("<B", self._read_exact(1))[0]
            dims = struct.unpack(f"<{rank}I", self._read_exact(4 * rank)) if rank > 0 else ()
            dtype_id = struct.unpack("<B", self._read_exact(1))[0]
            if dtype_id not in _CT2_DTYPE_INFO:
                raise ValueError(f"Unknown CT2 dtype id {dtype_id} for variable {name!r}")
            dtype_name, _, itemsize = _CT2_DTYPE_INFO[dtype_id]
            nbytes = struct.unpack("<I", self._read_exact(4))[0]
            nelem = 1
            for d in dims:
                nelem *= d
            if nelem * itemsize != nbytes:
                raise ValueError(
                    f"CT2 size mismatch for {name!r}: shape={dims} * {itemsize} != {nbytes}"
                )
            data_offset = self._fp.tell()
            self._fp.seek(nbytes, os.SEEK_CUR)
            self.variables[name] = CT2Variable(
                name=name,
                shape=dims,
                dtype_id=dtype_id,
                dtype_name=dtype_name,
                data_offset=data_offset,
                nbytes=nbytes,
            )

        if self._fp.tell() < self.file_size:
            n_aliases = struct.unpack("<I", self._read_exact(4))[0]
            for _ in range(n_aliases):
                alias = self._read_str_u16()
                target = self._read_str_u16()
                self.aliases[alias] = target

        if self._fp.tell() != self.file_size:
            raise ValueError(
                f"Trailing unparsed bytes in {self.path}: "
                f"pos={self._fp.tell()} != size={self.file_size}"
            )

    def has_var(self, name: str) -> bool:
        return name in self.variables

    def resolve_alias(self, name: str) -> str:
        cur = name
        seen: set[str] = set()
        while cur in self.aliases and cur not in seen:
            seen.add(cur)
            cur = self.aliases[cur]
        return cur

    def get_scalar(self, name: str, default: int | None = None) -> int:
        if name not in self.variables:
            if default is not None:
                return default
            raise KeyError(f"Missing CT2 scalar {name!r}")
        v = self.variables[name]
        if v.shape != ():
            raise ValueError(f"Expected scalar for {name!r}, got shape {v.shape}")
        _, np_dt, _ = _CT2_DTYPE_INFO[v.dtype_id]
        self._fp.seek(v.data_offset)
        raw = self._read_exact(v.nbytes)
        return int(np.frombuffer(raw, dtype=np_dt)[0])

    def get_f32(self, name: str) -> np.ndarray:
        resolved = self.resolve_alias(name)
        if resolved not in self.variables:
            raise KeyError(f"Missing CT2 variable {name!r} (resolved={resolved!r})")
        v = self.variables[resolved]
        self._fp.seek(v.data_offset)
        raw = self._read_exact(v.nbytes)

        if v.dtype_id == CT2_DTYPE_BFLOAT16:
            u16 = np.frombuffer(raw, dtype="<u2")
            u32 = u16.astype(np.uint32) << 16
            arr = u32.view(np.float32).reshape(v.shape).copy()
        elif v.dtype_id == CT2_DTYPE_INT8:
            # Handle optional CT2 int8 quantization scale (`<var>_scale`) if ever used
            scale_name = f"{resolved}_scale"
            arr = np.frombuffer(raw, dtype=np.int8).reshape(v.shape).astype(np.float32)
            if scale_name in self.variables:
                scale = self.get_f32(scale_name)
                if scale.ndim == 1 and arr.ndim == 2 and scale.shape[0] == arr.shape[0]:
                    arr = arr / scale[:, None]
                else:
                    arr = arr / scale
        else:
            _, np_dt, _ = _CT2_DTYPE_INFO[v.dtype_id]
            arr = np.frombuffer(raw, dtype=np_dt).reshape(v.shape).astype(np.float32, copy=True)

        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values detected in CT2 tensor {name!r}")
        return arr


# ---------------------------------------------------------------------------
# 2. Vectorized GGML Q8_0 Quantizer & GGUF v3 Binary Encoding Helpers
# ---------------------------------------------------------------------------

def quantize_q8_0(arr: np.ndarray) -> bytes:
    """Vectorized GGML Q8_0 quantization (32-element blocks: f16 scale + 32x int8)."""
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if flat.size % 32 != 0:
        raise ValueError(f"Q8_0 requires element count divisible by 32, got {flat.size}")
    blocks = flat.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    scales_f16 = np.where(amax > 0.0, amax / 127.0, 0.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    inv = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)
    qs = np.clip(np.rint(blocks * inv[:, None]), -127, 127).astype(np.int8)

    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = scales_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs.view(np.uint8)
    return out.tobytes()


def dequantize_q8_0(raw: bytes, nelem: int) -> np.ndarray:
    """Inverse of quantize_q8_0 -> float32 1D array of length nelem."""
    n_blocks = nelem // 32
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    scales = buf[:, :2].copy().view(np.float16).reshape(n_blocks, 1).astype(np.float32)
    qs = buf[:, 2:].view(np.int8).astype(np.float32)
    return (scales * qs).reshape(-1)


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _gguf_kv(key: str, vtype: int, value: Any) -> bytes:
    buf = bytearray(_gguf_str(key))
    buf.extend(struct.pack("<I", vtype))
    if vtype == GT_UINT32:
        buf.extend(struct.pack("<I", int(value)))
    elif vtype == GT_INT32:
        buf.extend(struct.pack("<i", int(value)))
    elif vtype == GT_FLOAT32:
        buf.extend(struct.pack("<f", float(value)))
    elif vtype == GT_BOOL:
        buf.extend(struct.pack("<B", 1 if value else 0))
    elif vtype == GT_STRING:
        buf.extend(_gguf_str(str(value)))
    elif vtype == GT_UINT64:
        buf.extend(struct.pack("<Q", int(value)))
    else:
        raise ValueError(f"Unsupported GGUF vtype {vtype}")
    return bytes(buf)


def _align(n: int, alignment: int = GGUF_ALIGNMENT) -> int:
    return ((n + alignment - 1) // alignment) * alignment


# ---------------------------------------------------------------------------
# 3. Whisper CT2 -> GGUF v3 Packer
# ---------------------------------------------------------------------------

def _detect_layer_count(var_names: Any, prefix: str) -> int:
    pat = re.compile(rf"^{re.escape(prefix)}/layer_(\d+)/")
    indices: set[int] = set()
    for name in var_names:
        m = pat.match(name)
        if m:
            indices.add(int(m.group(1)))
    if not indices:
        raise ValueError(f"No layers found under prefix {prefix!r}")
    n = max(indices) + 1
    if indices != set(range(n)):
        raise ValueError(f"Non-contiguous layer indices under {prefix!r}: {sorted(indices)}")
    return n


def pack_whisper_ct2_to_gguf(
    ct2_dir: str | Path,
    out_gguf_path: str | Path,
    *,
    quantize_q8: bool = True,
    copy_side_files: bool = True,
) -> dict[str, Any]:
    """Convert a CTranslate2 Whisper snapshot directory into a libawzeal_whisper.so GGUF v3."""
    t0 = time.monotonic()
    src_dir = Path(ct2_dir)
    model_bin = src_dir / "model.bin"
    if not model_bin.is_file():
        raise FileNotFoundError(f"Missing CTranslate2 model.bin at {model_bin}")

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
    consumed_vars: set[str] = set()

    def add_f32(name: str, arr: np.ndarray, ne: tuple[int, ...]) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        expected_nelem = 1
        for d in ne:
            expected_nelem *= d
        if a.size != expected_nelem:
            raise ValueError(f"Shape mismatch for {name}: arr.size={a.size} != ne={ne}")
        tensors.append((name, ne, GGML_TYPE_F32, a.tobytes()))

    def add_weight(name: str, arr: np.ndarray, use_q8: bool) -> None:
        # Row-major [N_out, K_in] -> GGML ne=(K_in, N_out) matching wh_upload_weight()
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D weight for {name}, got {arr.shape}")
        n_out, k_in = arr.shape
        a = np.ascontiguousarray(arr, dtype=np.float32)
        if use_q8 and (k_in % 32 == 0):
            tensors.append((name, (k_in, n_out), GGML_TYPE_Q8_0, quantize_q8_0(a)))
        else:
            tensors.append((name, (k_in, n_out), GGML_TYPE_F16, a.astype(np.float16).tobytes()))

    with CT2ModelReader(model_bin) as r:
        if r.spec != "WhisperSpec":
            raise ValueError(f"Expected WhisperSpec in {model_bin}, got {r.spec!r}")

        def load(vname: str) -> np.ndarray:
            consumed_vars.add(r.resolve_alias(vname))
            return r.get_f32(vname)

        # Infer architecture hyperparameters directly from CT2 tensors + metadata scalars
        conv1_w = load("encoder/conv1/weight")  # [D, n_mels, 3]
        conv1_b = load("encoder/conv1/bias")    # [D]
        conv2_w = load("encoder/conv2/weight")  # [D, D, 3]
        conv2_b = load("encoder/conv2/bias")    # [D]
        enc_pos = load("encoder/position_encodings/encodings")  # [n_audio_ctx, D]
        enc_ln_w = load("encoder/layer_norm/gamma")             # [D]
        enc_ln_b = load("encoder/layer_norm/beta")              # [D]

        d_model, n_mels, k1 = conv1_w.shape
        if k1 != 3 or conv2_w.shape != (d_model, d_model, 3):
            raise ValueError(f"Unexpected conv shapes: conv1={conv1_w.shape}, conv2={conv2_w.shape}")
        n_audio_ctx, enc_pos_d = enc_pos.shape
        if enc_pos_d != d_model:
            raise ValueError(f"enc_pos dim mismatch: {enc_pos.shape} vs d_model={d_model}")

        n_enc_layers = _detect_layer_count(r.variables.keys(), "encoder")
        n_dec_layers = _detect_layer_count(r.variables.keys(), "decoder")
        n_head_enc = r.get_scalar("encoder/num_heads")
        n_head_dec = r.get_scalar("decoder/num_heads")
        if n_head_enc != n_head_dec:
            raise ValueError(f"Mismatched head counts: enc={n_head_enc}, dec={n_head_dec}")
        n_head = n_head_enc

        scale_emb = r.get_scalar("decoder/scale_embeddings", default=0)
        if scale_emb != 0:
            raise ValueError(f"Unsupported decoder/scale_embeddings={scale_emb} (expected 0)")

        tok_emb = load("decoder/embeddings/weight")              # [n_vocab, D]
        dec_pos = load("decoder/position_encodings/encodings")   # [n_text_ctx, D]
        dec_ln_w = load("decoder/layer_norm/gamma")              # [D]
        dec_ln_b = load("decoder/layer_norm/beta")               # [D]
        n_vocab, tok_d = tok_emb.shape
        n_text_ctx, dec_pos_d = dec_pos.shape
        if tok_d != d_model or dec_pos_d != d_model:
            raise ValueError(f"Decoder dim mismatch: tok={tok_emb.shape}, pos={dec_pos.shape}")

        # Infer n_ff from encoder layer 0 ffn/linear_0/weight [n_ff, d_model]
        n_ff = int(r.variables["encoder/layer_0/ffn/linear_0/weight"].shape[0])

        # ---- 1. Encoder frontend & post-norm (all F32, matching wh_upload_f32) ----
        add_f32("encoder.conv1.weight", conv1_w, (3, n_mels, d_model))
        add_f32("encoder.conv1.bias", conv1_b, (d_model,))
        add_f32("encoder.conv2.weight", conv2_w, (3, d_model, d_model))
        add_f32("encoder.conv2.bias", conv2_b, (d_model,))
        add_f32("encoder.positional_embedding", enc_pos, (d_model, n_audio_ctx))
        add_f32("encoder.ln_post.weight", enc_ln_w, (d_model,))
        add_f32("encoder.ln_post.bias", enc_ln_b, (d_model,))

        # ---- 2. Encoder Transformer layers ----
        for l in range(n_enc_layers):
            cp = f"encoder/layer_{l}"
            p = f"encoder.blocks.{l}"

            add_f32(f"{p}.attn_ln.weight", load(f"{cp}/self_attention/layer_norm/gamma"), (d_model,))
            add_f32(f"{p}.attn_ln.bias", load(f"{cp}/self_attention/layer_norm/beta"), (d_model,))

            # CT2 fuses [Q; K; V] along axis 0 in self_attention/linear_0
            qkv_w = load(f"{cp}/self_attention/linear_0/weight")
            qkv_b = load(f"{cp}/self_attention/linear_0/bias")
            if qkv_w.shape != (3 * d_model, d_model) or qkv_b.shape != (3 * d_model,):
                raise ValueError(f"Unexpected fused QKV shape in {cp}: w={qkv_w.shape}, b={qkv_b.shape}")
            k_bias_max = float(np.max(np.abs(qkv_b[d_model : 2 * d_model])))
            if k_bias_max > 1e-6:
                raise ValueError(f"Non-zero encoder key bias in {cp}: max={k_bias_max}")

            add_weight(f"{p}.attn.query.weight", qkv_w[0:d_model, :], quantize_q8)
            add_f32(f"{p}.attn.query.bias", qkv_b[0:d_model], (d_model,))
            add_weight(f"{p}.attn.key.weight", qkv_w[d_model : 2 * d_model, :], quantize_q8)
            add_weight(f"{p}.attn.value.weight", qkv_w[2 * d_model : 3 * d_model, :], quantize_q8)
            add_f32(f"{p}.attn.value.bias", qkv_b[2 * d_model : 3 * d_model], (d_model,))

            add_weight(f"{p}.attn.out.weight", load(f"{cp}/self_attention/linear_1/weight"), quantize_q8)
            add_f32(f"{p}.attn.out.bias", load(f"{cp}/self_attention/linear_1/bias"), (d_model,))

            add_f32(f"{p}.mlp_ln.weight", load(f"{cp}/ffn/layer_norm/gamma"), (d_model,))
            add_f32(f"{p}.mlp_ln.bias", load(f"{cp}/ffn/layer_norm/beta"), (d_model,))
            add_weight(f"{p}.mlp.0.weight", load(f"{cp}/ffn/linear_0/weight"), quantize_q8)
            add_f32(f"{p}.mlp.0.bias", load(f"{cp}/ffn/linear_0/bias"), (n_ff,))
            add_weight(f"{p}.mlp.2.weight", load(f"{cp}/ffn/linear_1/weight"), quantize_q8)
            add_f32(f"{p}.mlp.2.bias", load(f"{cp}/ffn/linear_1/bias"), (d_model,))

        # ---- 3. Decoder embeddings, positional embedding, final norm & optional untied proj ----
        add_weight("decoder.token_embedding.weight", tok_emb, quantize_q8)
        add_f32("decoder.positional_embedding", dec_pos, (d_model, n_text_ctx))
        add_f32("decoder.ln.weight", dec_ln_w, (d_model,))
        add_f32("decoder.ln.bias", dec_ln_b, (d_model,))

        proj_tied = (r.resolve_alias("decoder/projection/weight") == "decoder/embeddings/weight")
        if not proj_tied and r.has_var("decoder/projection/weight"):
            add_weight("decoder.proj.weight", load("decoder/projection/weight"), quantize_q8)

        # ---- 4. Decoder Transformer layers ----
        for l in range(n_dec_layers):
            cp = f"decoder/layer_{l}"
            p = f"decoder.blocks.{l}"

            # 4a. Causal self-attention
            add_f32(f"{p}.attn_ln.weight", load(f"{cp}/self_attention/layer_norm/gamma"), (d_model,))
            add_f32(f"{p}.attn_ln.bias", load(f"{cp}/self_attention/layer_norm/beta"), (d_model,))

            qkv_w = load(f"{cp}/self_attention/linear_0/weight")
            qkv_b = load(f"{cp}/self_attention/linear_0/bias")
            if qkv_w.shape != (3 * d_model, d_model) or qkv_b.shape != (3 * d_model,):
                raise ValueError(f"Unexpected fused self-attn QKV shape in {cp}: w={qkv_w.shape}, b={qkv_b.shape}")
            k_bias_max = float(np.max(np.abs(qkv_b[d_model : 2 * d_model])))
            if k_bias_max > 1e-6:
                raise ValueError(f"Non-zero decoder self-attn key bias in {cp}: max={k_bias_max}")

            add_weight(f"{p}.attn.query.weight", qkv_w[0:d_model, :], quantize_q8)
            add_f32(f"{p}.attn.query.bias", qkv_b[0:d_model], (d_model,))
            add_weight(f"{p}.attn.key.weight", qkv_w[d_model : 2 * d_model, :], quantize_q8)
            add_weight(f"{p}.attn.value.weight", qkv_w[2 * d_model : 3 * d_model, :], quantize_q8)
            add_f32(f"{p}.attn.value.bias", qkv_b[2 * d_model : 3 * d_model], (d_model,))

            add_weight(f"{p}.attn.out.weight", load(f"{cp}/self_attention/linear_1/weight"), quantize_q8)
            add_f32(f"{p}.attn.out.bias", load(f"{cp}/self_attention/linear_1/bias"), (d_model,))

            # 4b. Cross-attention (CT2 stores Q in linear_0, fused [K; V] in linear_1, O in linear_2)
            add_f32(f"{p}.cross_attn_ln.weight", load(f"{cp}/attention/layer_norm/gamma"), (d_model,))
            add_f32(f"{p}.cross_attn_ln.bias", load(f"{cp}/attention/layer_norm/beta"), (d_model,))

            add_weight(f"{p}.cross_attn.query.weight", load(f"{cp}/attention/linear_0/weight"), quantize_q8)
            add_f32(f"{p}.cross_attn.query.bias", load(f"{cp}/attention/linear_0/bias"), (d_model,))

            kv_w = load(f"{cp}/attention/linear_1/weight")
            kv_b = load(f"{cp}/attention/linear_1/bias")
            if kv_w.shape != (2 * d_model, d_model) or kv_b.shape != (2 * d_model,):
                raise ValueError(f"Unexpected fused cross-attn KV shape in {cp}: w={kv_w.shape}, b={kv_b.shape}")
            ck_bias_max = float(np.max(np.abs(kv_b[0:d_model])))
            if ck_bias_max > 1e-6:
                raise ValueError(f"Non-zero decoder cross-attn key bias in {cp}: max={ck_bias_max}")

            add_weight(f"{p}.cross_attn.key.weight", kv_w[0:d_model, :], quantize_q8)
            add_weight(f"{p}.cross_attn.value.weight", kv_w[d_model : 2 * d_model, :], quantize_q8)
            add_f32(f"{p}.cross_attn.value.bias", kv_b[d_model : 2 * d_model], (d_model,))

            add_weight(f"{p}.cross_attn.out.weight", load(f"{cp}/attention/linear_2/weight"), quantize_q8)
            add_f32(f"{p}.cross_attn.out.bias", load(f"{cp}/attention/linear_2/bias"), (d_model,))

            # 4c. MLP
            add_f32(f"{p}.mlp_ln.weight", load(f"{cp}/ffn/layer_norm/gamma"), (d_model,))
            add_f32(f"{p}.mlp_ln.bias", load(f"{cp}/ffn/layer_norm/beta"), (d_model,))
            add_weight(f"{p}.mlp.0.weight", load(f"{cp}/ffn/linear_0/weight"), quantize_q8)
            add_f32(f"{p}.mlp.0.bias", load(f"{cp}/ffn/linear_0/bias"), (n_ff,))
            add_weight(f"{p}.mlp.2.weight", load(f"{cp}/ffn/linear_1/weight"), quantize_q8)
            add_f32(f"{p}.mlp.2.bias", load(f"{cp}/ffn/linear_1/bias"), (d_model,))

        # Ensure zero unmapped non-scalar tensors were left behind
        all_tensor_vars = {k for k, v in r.variables.items() if len(v.shape) > 0}
        unmapped = sorted(all_tensor_vars - consumed_vars)
        if unmapped:
            raise ValueError(f"Unmapped CT2 tensor variables: {unmapped[:10]}")

    # Build GGUF metadata KVs (exact keys parsed by wh_parse_gguf in awzeal_whisper.cu)
    kvs = [
        ("general.architecture", GT_STRING, "whisper"),
        ("general.name", GT_STRING, "whisper-large-v3-turbo"),
        ("general.alignment", GT_UINT32, GGUF_ALIGNMENT),
        ("general.file_type", GT_UINT32, 7 if quantize_q8 else 1),
        ("whisper.encoder.block_count", GT_UINT32, n_enc_layers),
        ("whisper.decoder.block_count", GT_UINT32, n_dec_layers),
        ("whisper.embedding_length", GT_UINT32, d_model),
        ("whisper.feed_forward_length", GT_UINT32, n_ff),
        ("whisper.attention.head_count", GT_UINT32, n_head),
        ("whisper.n_mels", GT_UINT32, n_mels),
        ("whisper.n_audio_ctx", GT_UINT32, n_audio_ctx),
        ("whisper.n_text_ctx", GT_UINT32, n_text_ctx),
        ("whisper.vocab_size", GT_UINT32, n_vocab),
    ]

    # Assemble GGUF v3 header + tensor directory
    hdr = bytearray()
    hdr.extend(struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensors), len(kvs)))
    for k, vt, val in kvs:
        hdr.extend(_gguf_kv(k, vt, val))

    data_offset = 0
    tensor_offsets: list[int] = []
    for name, ne, gtype, raw in tensors:
        aligned_off = _align(data_offset, GGUF_ALIGNMENT)
        tensor_offsets.append(aligned_off)
        data_offset = aligned_off + len(raw)

        hdr.extend(_gguf_str(name))
        hdr.extend(struct.pack("<I", len(ne)))
        for d in ne:
            hdr.extend(struct.pack("<Q", int(d)))
        hdr.extend(struct.pack("<IQ", gtype, aligned_off))

    data_base = _align(len(hdr), GGUF_ALIGNMENT)
    out_path = Path(out_gguf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    with open(tmp_path, "wb") as out_f:
        out_f.write(hdr)
        if data_base > len(hdr):
            out_f.write(b"\x00" * (data_base - len(hdr)))
        cur = 0
        for (_, _, _, raw), off in zip(tensors, tensor_offsets):
            if off > cur:
                out_f.write(b"\x00" * (off - cur))
                cur = off
            out_f.write(raw)
            cur += len(raw)
        end_aligned = _align(cur, GGUF_ALIGNMENT)
        if end_aligned > cur:
            out_f.write(b"\x00" * (end_aligned - cur))

    os.replace(tmp_path, out_path)

    copied_files: list[str] = []
    if copy_side_files:
        for fname in SIDE_FILES:
            src_f = src_dir / fname
            if not src_f.is_file():
                raise FileNotFoundError(f"Missing expected side file {src_f}")
            dst_f = out_path.parent / fname
            if src_f.resolve() != dst_f.resolve():
                shutil.copy2(src_f, dst_f)
            copied_files.append(str(dst_f))

    size_bytes = out_path.stat().st_size
    elapsed = time.monotonic() - t0
    q8_count = sum(1 for _, _, t, _ in tensors if t == GGML_TYPE_Q8_0)
    f32_count = sum(1 for _, _, t, _ in tensors if t == GGML_TYPE_F32)
    f16_count = sum(1 for _, _, t, _ in tensors if t == GGML_TYPE_F16)

    return {
        "source_model_bin": str(model_bin),
        "out_gguf": str(out_path),
        "copied_files": copied_files,
        "n_tensors": len(tensors),
        "n_q8_0": q8_count,
        "n_f32": f32_count,
        "n_f16": f16_count,
        "proj_tied": proj_tied,
        "dims": {
            "n_mels": n_mels,
            "n_audio_ctx": n_audio_ctx,
            "d_model": d_model,
            "n_ff": n_ff,
            "n_head": n_head,
            "n_enc_layers": n_enc_layers,
            "n_dec_layers": n_dec_layers,
            "n_text_ctx": n_text_ctx,
            "n_vocab": n_vocab,
        },
        "size_bytes": size_bytes,
        "size_mib": round(size_bytes / (1024 * 1024), 2),
        "elapsed_s": round(elapsed, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Pack CTranslate2 Whisper-large-v3-turbo model.bin to libawzeal_whisper.so GGUF v3 Q8_0"
    )
    ap.add_argument("--ct2-dir", default=DEFAULT_CT2_SNAPSHOT, help="Source CT2 snapshot directory")
    ap.add_argument("--out", default=os.path.join(DEFAULT_OUT_DIR, DEFAULT_OUT_FILE), help="Output .gguf path")
    ap.add_argument("--f16", action="store_true", help="Pack transformer linears as F16 instead of Q8_0")
    ap.add_argument("--no-copy-side-files", action="store_true", help="Skip copying tokenizer/config JSON files")
    args = ap.parse_args(argv)

    res = pack_whisper_ct2_to_gguf(
        args.ct2_dir,
        args.out,
        quantize_q8=not args.f16,
        copy_side_files=not args.no_copy_side_files,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
