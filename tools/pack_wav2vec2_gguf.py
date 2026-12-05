#!/usr/bin/env python3
"""pack_wav2vec2_gguf.py — Pure-Python + NumPy GGUF v3 packer for
facebook/wav2vec2-lv-60-espeak-cv-ft -> Plane 1 Native CUDA Phoneme Ear.

Converts HuggingFace `model.safetensors` + `config.json` + `vocab.json` into a
single alignment-32 GGUF v3 binary (`wav2vec2-espeak-q8_0.gguf`) and copies
`vocab.json` alongside it:
  - 24x Transformer linear weights (Q/K/V/O/FC1/FC2): Q8_0 (34 B / 32 elems)
  - Conv1D frontend (layers 1..6), folded pos_conv_embed, feature_projection,
    and lm_head: F16
  - Conv0 weight, all LayerNorm weights/biases, and all biases: F32

Pre-folds `encoder.pos_conv_embed.conv` weight_norm (`weight_g` + `weight_v`)
in float64 and transposes conv weights into GPU-optimal layouts:
  - feat_conv.0.weight:  [512, 10]                (F32, ne=(10, 512))
  - feat_conv.1..6.weight: [K, C_out, C_in]       (F16, ne=(C_in, C_out, K))
  - pos_conv.weight:     [16_g, 128_k, 64_ic, 64_oc] (F16, ne=(64, 64, 128, 16))

Zero PyTorch / zero transformers dependency.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

GGUF_MAGIC = 0x46554747  # "GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

# GGML tensor dtypes
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8

# GGUF metadata value types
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

DEFAULT_SAFETENSORS = (
    os.path.expanduser("~/.cache/huggingface/hub/") +
    "models--facebook--wav2vec2-lv-60-espeak-cv-ft/snapshots/"
    "0c380a877907192512147c466ead03055f200cad/model.safetensors"
)
DEFAULT_CONFIG_DIR = (
    os.path.expanduser("~/.cache/huggingface/hub/") +
    "models--facebook--wav2vec2-lv-60-espeak-cv-ft/snapshots/"
    "ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4"
)
DEFAULT_OUT_DIR = "/srv/aither-models/phoneme-ear"
DEFAULT_OUT_FILE = "wav2vec2-espeak-q8_0.gguf"


class SafeTensorsReader:
    """Zero-dependency mmap/seek reader for HuggingFace .safetensors files."""

    _DTYPE_MAP = {
        "F32": np.float32,
        "F16": np.float16,
        "F64": np.float64,
        "I32": np.int32,
        "I64": np.int64,
    }

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fp = open(self.path, "rb")
        header_len = struct.unpack("<Q", self._fp.read(8))[0]
        self._header = json.loads(self._fp.read(header_len).decode("utf-8"))
        self._data_offset = 8 + header_len

    def close(self) -> None:
        self._fp.close()

    def __enter__(self) -> "SafeTensorsReader":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def has(self, name: str) -> bool:
        return name in self._header

    def get_f32(self, name: str) -> np.ndarray:
        info = self._header[name]
        dtype_str = info["dtype"]
        shape = tuple(info["shape"])
        start, end = info["data_offsets"]
        self._fp.seek(self._data_offset + start)
        raw = self._fp.read(end - start)
        if dtype_str == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            u32 = u16.astype(np.uint32) << 16
            arr = u32.view(np.float32).reshape(shape).copy()
        else:
            dt = self._DTYPE_MAP[dtype_str]
            arr = np.frombuffer(raw, dtype=dt).reshape(shape).astype(np.float32, copy=True)
        return np.ascontiguousarray(arr, dtype=np.float32)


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
    elif vtype == GT_ARRAY:
        elem_type, items = value
        buf.extend(struct.pack("<IQ", elem_type, len(items)))
        for item in items:
            if elem_type == GT_UINT32:
                buf.extend(struct.pack("<I", int(item)))
            elif elem_type == GT_FLOAT32:
                buf.extend(struct.pack("<f", float(item)))
            elif elem_type == GT_STRING:
                buf.extend(_gguf_str(str(item)))
            else:
                raise ValueError(f"Unsupported array elem_type {elem_type}")
    else:
        raise ValueError(f"Unsupported GGUF vtype {vtype}")
    return bytes(buf)


def _align(n: int, alignment: int = GGUF_ALIGNMENT) -> int:
    return ((n + alignment - 1) // alignment) * alignment


def pack_wav2vec2(
    safetensors_path: str | Path,
    config_path: str | Path,
    vocab_path: str | Path,
    out_gguf_path: str | Path,
    *,
    quantize_transformer_q8: bool = True,
) -> dict[str, Any]:
    t0 = time.monotonic()
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))

    conv_dim = [int(x) for x in cfg["conv_dim"]]
    conv_kernel = [int(x) for x in cfg["conv_kernel"]]
    conv_stride = [int(x) for x in cfg["conv_stride"]]
    n_conv = len(conv_dim)
    hidden_size = int(cfg["hidden_size"])
    intermediate_size = int(cfg["intermediate_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    pos_kernel = int(cfg["num_conv_pos_embeddings"])
    pos_groups = int(cfg["num_conv_pos_embedding_groups"])
    vocab_size = int(cfg["vocab_size"])
    ln_eps = float(cfg.get("layer_norm_eps", 1e-5))
    pad_token_id = int(cfg.get("pad_token_id", 0))
    do_stable_ln = bool(cfg.get("do_stable_layer_norm", True))
    feat_extract_norm = str(cfg.get("feat_extract_norm", "layer"))

    if len(vocab) != vocab_size:
        raise ValueError(f"vocab.json len {len(vocab)} != config vocab_size {vocab_size}")
    if not do_stable_ln:
        raise ValueError("Expected do_stable_layer_norm=True for wav2vec2-lv-60-espeak-cv-ft")
    if feat_extract_norm != "layer":
        raise ValueError(f"Expected feat_extract_norm='layer', got {feat_extract_norm!r}")

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add_f32(name: str, arr: np.ndarray, ne: tuple[int, ...]) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        tensors.append((name, ne, GGML_TYPE_F32, a.tobytes()))

    def add_f16(name: str, arr: np.ndarray, ne: tuple[int, ...]) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float16)
        tensors.append((name, ne, GGML_TYPE_F16, a.tobytes()))

    def add_linear(name: str, arr: np.ndarray, use_q8: bool) -> None:
        # PyTorch Linear weight is [N_out, K_in]; GGML ne = (K_in, N_out)
        n_out, k_in = arr.shape
        if use_q8 and (k_in % 32 == 0):
            tensors.append((name, (k_in, n_out), GGML_TYPE_Q8_0, quantize_q8_0(arr)))
        else:
            add_f16(name, arr, (k_in, n_out))

    with SafeTensorsReader(safetensors_path) as st:
        # 1. 7-layer CNN feature_extractor
        for i in range(n_conv):
            p = f"wav2vec2.feature_extractor.conv_layers.{i}"
            w = st.get_f32(f"{p}.conv.weight")  # [C_out, C_in, K]
            b = st.get_f32(f"{p}.conv.bias")    # [C_out]
            ln_w = st.get_f32(f"{p}.layer_norm.weight")  # [C_out]
            ln_b = st.get_f32(f"{p}.layer_norm.bias")    # [C_out]

            c_out, c_in, k = w.shape
            if i == 0:
                # [512, 1, 10] -> [512, 10] F32 (20 KB)
                if c_in != 1:
                    raise ValueError(f"Expected conv0 C_in=1, got {c_in}")
                add_f32(f"feat_conv.{i}.weight", w.reshape(c_out, k), (k, c_out))
            else:
                # [C_out, C_in, K] -> [K, C_out, C_in] F16 for zero-im2col tap-wise cuBLAS GEMM
                w_koc = np.ascontiguousarray(np.transpose(w, (2, 0, 1)))
                add_f16(f"feat_conv.{i}.weight", w_koc, (c_in, c_out, k))

            add_f32(f"feat_conv.{i}.bias", b, (c_out,))
            add_f32(f"feat_conv.{i}.ln.weight", ln_w, (c_out,))
            add_f32(f"feat_conv.{i}.ln.bias", ln_b, (c_out,))

        # 2. feature_projection
        add_f32("feat_proj.ln.weight", st.get_f32("wav2vec2.feature_projection.layer_norm.weight"), (conv_dim[-1],))
        add_f32("feat_proj.ln.bias", st.get_f32("wav2vec2.feature_projection.layer_norm.bias"), (conv_dim[-1],))
        add_linear("feat_proj.weight", st.get_f32("wav2vec2.feature_projection.projection.weight"), use_q8=False)
        add_f32("feat_proj.bias", st.get_f32("wav2vec2.feature_projection.projection.bias"), (hidden_size,))

        # 3. encoder.pos_conv_embed (pre-fold weight_norm in float64)
        wg = st.get_f32("wav2vec2.encoder.pos_conv_embed.conv.weight_g").astype(np.float64)  # [1, 1, 128]
        wv = st.get_f32("wav2vec2.encoder.pos_conv_embed.conv.weight_v").astype(np.float64)  # [1024, 64, 128]
        norm = np.sqrt(np.sum(wv * wv, axis=(0, 1), keepdims=True) + 1e-12)
        w_pos = (wv * (wg / norm)).astype(np.float32)  # [1024, 64, 128]

        c_per_g = hidden_size // pos_groups
        # Reshape [16_g, 64_oc, 64_ic, 128_k] -> transpose to [16_g, 128_k, 64_ic, 64_oc]
        # Innermost contiguous dim = oc (64) -> 100% coalesced 128B reads by 2 warps!
        w_pos_gpu = np.ascontiguousarray(
            w_pos.reshape(pos_groups, c_per_g, c_per_g, pos_kernel).transpose(0, 3, 2, 1)
        )
        add_f16("pos_conv.weight", w_pos_gpu, (c_per_g, c_per_g, pos_kernel, pos_groups))
        add_f32("pos_conv.bias", st.get_f32("wav2vec2.encoder.pos_conv_embed.conv.bias"), (hidden_size,))

        # 4. 24 Pre-LN Transformer Encoder Layers
        for l in range(n_layers):
            p = f"wav2vec2.encoder.layers.{l}"
            add_f32(f"enc.{l}.ln1.weight", st.get_f32(f"{p}.layer_norm.weight"), (hidden_size,))
            add_f32(f"enc.{l}.ln1.bias", st.get_f32(f"{p}.layer_norm.bias"), (hidden_size,))

            add_linear(f"enc.{l}.attn.q.weight", st.get_f32(f"{p}.attention.q_proj.weight"), quantize_transformer_q8)
            add_f32(f"enc.{l}.attn.q.bias", st.get_f32(f"{p}.attention.q_proj.bias"), (hidden_size,))
            add_linear(f"enc.{l}.attn.k.weight", st.get_f32(f"{p}.attention.k_proj.weight"), quantize_transformer_q8)
            add_f32(f"enc.{l}.attn.k.bias", st.get_f32(f"{p}.attention.k_proj.bias"), (hidden_size,))
            add_linear(f"enc.{l}.attn.v.weight", st.get_f32(f"{p}.attention.v_proj.weight"), quantize_transformer_q8)
            add_f32(f"enc.{l}.attn.v.bias", st.get_f32(f"{p}.attention.v_proj.bias"), (hidden_size,))
            add_linear(f"enc.{l}.attn.o.weight", st.get_f32(f"{p}.attention.out_proj.weight"), quantize_transformer_q8)
            add_f32(f"enc.{l}.attn.o.bias", st.get_f32(f"{p}.attention.out_proj.bias"), (hidden_size,))

            add_f32(f"enc.{l}.ln2.weight", st.get_f32(f"{p}.final_layer_norm.weight"), (hidden_size,))
            add_f32(f"enc.{l}.ln2.bias", st.get_f32(f"{p}.final_layer_norm.bias"), (hidden_size,))

            add_linear(
                f"enc.{l}.ffn.fc1.weight",
                st.get_f32(f"{p}.feed_forward.intermediate_dense.weight"),
                quantize_transformer_q8,
            )
            add_f32(f"enc.{l}.ffn.fc1.bias", st.get_f32(f"{p}.feed_forward.intermediate_dense.bias"), (intermediate_size,))
            add_linear(
                f"enc.{l}.ffn.fc2.weight",
                st.get_f32(f"{p}.feed_forward.output_dense.weight"),
                quantize_transformer_q8,
            )
            add_f32(f"enc.{l}.ffn.fc2.bias", st.get_f32(f"{p}.feed_forward.output_dense.bias"), (hidden_size,))

        # 5. Final encoder LayerNorm + lm_head
        add_f32("enc.ln.weight", st.get_f32("wav2vec2.encoder.layer_norm.weight"), (hidden_size,))
        add_f32("enc.ln.bias", st.get_f32("wav2vec2.encoder.layer_norm.bias"), (hidden_size,))
        add_linear("lm_head.weight", st.get_f32("lm_head.weight"), use_q8=False)
        add_f32("lm_head.bias", st.get_f32("lm_head.bias"), (vocab_size,))

    # Build metadata KV list
    kvs = [
        ("general.architecture", GT_STRING, "wav2vec2"),
        ("general.name", GT_STRING, "wav2vec2-lv-60-espeak-cv-ft"),
        ("general.alignment", GT_UINT32, GGUF_ALIGNMENT),
        ("wav2vec2.conv_layers", GT_UINT32, n_conv),
        ("wav2vec2.conv_dim", GT_ARRAY, (GT_UINT32, conv_dim)),
        ("wav2vec2.conv_kernel", GT_ARRAY, (GT_UINT32, conv_kernel)),
        ("wav2vec2.conv_stride", GT_ARRAY, (GT_UINT32, conv_stride)),
        ("wav2vec2.hidden_size", GT_UINT32, hidden_size),
        ("wav2vec2.intermediate_size", GT_UINT32, intermediate_size),
        ("wav2vec2.num_hidden_layers", GT_UINT32, n_layers),
        ("wav2vec2.num_attention_heads", GT_UINT32, n_heads),
        ("wav2vec2.num_conv_pos_embeddings", GT_UINT32, pos_kernel),
        ("wav2vec2.num_conv_pos_embedding_groups", GT_UINT32, pos_groups),
        ("wav2vec2.vocab_size", GT_UINT32, vocab_size),
        ("wav2vec2.layer_norm_eps", GT_FLOAT32, ln_eps),
        ("wav2vec2.pad_token_id", GT_UINT32, pad_token_id),
        ("wav2vec2.do_stable_layer_norm", GT_BOOL, do_stable_ln),
        ("wav2vec2.feat_extract_norm", GT_STRING, feat_extract_norm),
    ]

    # Assemble GGUF v3 header + tensor infos + aligned data blob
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
        # Pad final file size to alignment boundary
        end_aligned = _align(cur, GGUF_ALIGNMENT)
        if end_aligned > cur:
            out_f.write(b"\x00" * (end_aligned - cur))

    os.replace(tmp_path, out_path)

    # Copy vocab.json alongside output GGUF
    out_vocab = out_path.parent / "vocab.json"
    if Path(vocab_path).resolve() != out_vocab.resolve():
        shutil.copy2(vocab_path, out_vocab)

    size_bytes = out_path.stat().st_size
    elapsed = time.monotonic() - t0
    return {
        "out_gguf": str(out_path),
        "out_vocab": str(out_vocab),
        "n_tensors": len(tensors),
        "size_bytes": size_bytes,
        "size_mib": round(size_bytes / (1024 * 1024), 2),
        "elapsed_s": round(elapsed, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pack wav2vec2-lv-60-espeak-cv-ft to GGUF v3 Q8_0")
    ap.add_argument("--safetensors", default=DEFAULT_SAFETENSORS)
    ap.add_argument("--config", default=os.path.join(DEFAULT_CONFIG_DIR, "config.json"))
    ap.add_argument("--vocab", default=os.path.join(DEFAULT_CONFIG_DIR, "vocab.json"))
    ap.add_argument("--out", default=os.path.join(DEFAULT_OUT_DIR, DEFAULT_OUT_FILE))
    ap.add_argument("--f16", action="store_true", help="Pack transformer linears as F16 instead of Q8_0")
    args = ap.parse_args(argv)

    res = pack_wav2vec2(
        args.safetensors,
        args.config,
        args.vocab,
        args.out,
        quantize_transformer_q8=not args.f16,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
