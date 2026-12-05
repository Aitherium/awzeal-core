#!/usr/bin/env python3
"""pack_chatterbox_t3_gguf.py — Pure-Python + NumPy GGUF v3 packer for
ResembleAI/chatterbox-turbo T3 (`t3_turbo_v1.safetensors`) -> Plane 1 Native CUDA.

Drops inference-unused `text_head.weight` (205 MB) and `tfmr.wte.weight` (205 MB),
transposes HuggingFace GPT-2 `Conv1D` weights (`[K, N]` -> `[N, K]`), and packs
all 24 GPT-2 Medium layers + `text_emb` in GGML Q8_0 (34 B / 32 elems) while
keeping `speech_emb`, `wpe`, `spkr_enc`, `speech_head` in F16 and all LayerNorms
and biases in F32.

Output size: ~422 MB (down from 1.8 GB FP32 safetensors).
Zero PyTorch / zero transformers dependency.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

GGUF_MAGIC = 0x46554747  # "GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8

GT_UINT32 = 4
GT_INT32 = 5
GT_FLOAT32 = 6
GT_BOOL = 7
GT_STRING = 8

DEFAULT_RAW_DIR = "/srv/aither-models/chatterbox-turbo/raw"
DEFAULT_OUT_GGUF = "/srv/aither-models/chatterbox-turbo/t3-turbo-q8_0.gguf"
DEFAULT_TOKENIZER_DIR = "/srv/aither-models/chatterbox-turbo/tokenizer"

TOKENIZER_FILES = (
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


class SafeTensorsReader:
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
    else:
        raise ValueError(f"Unsupported GGUF vtype {vtype}")
    return bytes(buf)


def _align(n: int, alignment: int = GGUF_ALIGNMENT) -> int:
    return ((n + alignment - 1) // alignment) * alignment


def pack_chatterbox_t3(
    safetensors_path: str | Path,
    out_gguf_path: str | Path,
    *,
    quantize_q8: bool = True,
    tokenizer_src_dir: str | Path | None = None,
    tokenizer_dst_dir: str | Path | None = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add_f32(name: str, arr: np.ndarray, ne: tuple[int, ...]) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        tensors.append((name, ne, GGML_TYPE_F32, a.tobytes()))

    def add_f16(name: str, arr: np.ndarray, ne: tuple[int, ...]) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float16)
        tensors.append((name, ne, GGML_TYPE_F16, a.tobytes()))

    def add_mat(name: str, arr_nk: np.ndarray, use_q8: bool) -> None:
        # Row-major [N_out, K_in] -> GGUF ne=(K_in, N_out)
        n_out, k_in = arr_nk.shape
        if use_q8 and (k_in % 32 == 0):
            tensors.append((name, (k_in, n_out), GGML_TYPE_Q8_0, quantize_q8_0(arr_nk)))
        else:
            add_f16(name, arr_nk, (k_in, n_out))

    with SafeTensorsReader(safetensors_path) as st:
        spkr_w = st.get_f32("cond_enc.spkr_enc.weight")  # [1024, 256]
        spkr_b = st.get_f32("cond_enc.spkr_enc.bias")    # [1024]
        text_emb = st.get_f32("text_emb.weight")         # [50276, 1024]
        speech_emb = st.get_f32("speech_emb.weight")     # [6563, 1024]
        wpe = st.get_f32("tfmr.wpe.weight")              # [8196, 1024]
        ln_f_w = st.get_f32("tfmr.ln_f.weight")          # [1024]
        ln_f_b = st.get_f32("tfmr.ln_f.bias")            # [1024]
        speech_head_w = st.get_f32("speech_head.weight") # [6563, 1024]
        speech_head_b = st.get_f32("speech_head.bias")   # [6563]

        d_model = int(spkr_w.shape[0])
        speaker_dim = int(spkr_w.shape[1])
        text_vocab = int(text_emb.shape[0])
        speech_vocab = int(speech_emb.shape[0])
        max_pos = int(wpe.shape[0])

        # Count transformer layers
        n_layers = 0
        while st.has(f"tfmr.h.{n_layers}.ln_1.weight"):
            n_layers += 1
        if n_layers <= 0:
            raise ValueError("No tfmr.h.* layers found in safetensors")

        c_fc_sample = st.get_f32("tfmr.h.0.mlp.c_fc.weight")  # [1024, 4096]
        n_ff = int(c_fc_sample.shape[1])
        n_heads = 16

        add_f16("cond_enc.spkr_enc.weight", spkr_w, (speaker_dim, d_model))
        add_f32("cond_enc.spkr_enc.bias", spkr_b, (d_model,))

        # Text embedding [50276, 1024]: Q8_0 saves ~48 MB with negligible loss
        add_mat("text_emb.weight", text_emb, use_q8=quantize_q8)
        # Speech embedding [6563, 1024] & wpe [8196, 1024]: F16 (~30 MB total)
        add_f16("speech_emb.weight", speech_emb, (d_model, speech_vocab))
        add_f16("tfmr.wpe.weight", wpe, (d_model, max_pos))

        for i in range(n_layers):
            p = f"tfmr.h.{i}"
            add_f32(f"blk.{i}.ln1.weight", st.get_f32(f"{p}.ln_1.weight"), (d_model,))
            add_f32(f"blk.{i}.ln1.bias", st.get_f32(f"{p}.ln_1.bias"), (d_model,))

            # HF GPT-2 Conv1D weights are [K_in, N_out]; transpose to [N_out, K_in]
            c_attn_w = np.ascontiguousarray(st.get_f32(f"{p}.attn.c_attn.weight").T)  # [3*D, D]
            c_proj_w = np.ascontiguousarray(st.get_f32(f"{p}.attn.c_proj.weight").T)  # [D, D]
            fc_w = np.ascontiguousarray(st.get_f32(f"{p}.mlp.c_fc.weight").T)         # [F, D]
            proj_w = np.ascontiguousarray(st.get_f32(f"{p}.mlp.c_proj.weight").T)     # [D, F]

            add_mat(f"blk.{i}.attn_qkv.weight", c_attn_w, use_q8=quantize_q8)
            add_f32(f"blk.{i}.attn_qkv.bias", st.get_f32(f"{p}.attn.c_attn.bias"), (3 * d_model,))
            add_mat(f"blk.{i}.attn_o.weight", c_proj_w, use_q8=quantize_q8)
            add_f32(f"blk.{i}.attn_o.bias", st.get_f32(f"{p}.attn.c_proj.bias"), (d_model,))

            add_f32(f"blk.{i}.ln2.weight", st.get_f32(f"{p}.ln_2.weight"), (d_model,))
            add_f32(f"blk.{i}.ln2.bias", st.get_f32(f"{p}.ln_2.bias"), (d_model,))

            add_mat(f"blk.{i}.ffn_up.weight", fc_w, use_q8=quantize_q8)
            add_f32(f"blk.{i}.ffn_up.bias", st.get_f32(f"{p}.mlp.c_fc.bias"), (n_ff,))
            add_mat(f"blk.{i}.ffn_down.weight", proj_w, use_q8=quantize_q8)
            add_f32(f"blk.{i}.ffn_down.bias", st.get_f32(f"{p}.mlp.c_proj.bias"), (d_model,))

        add_f32("ln_f.weight", ln_f_w, (d_model,))
        add_f32("ln_f.bias", ln_f_b, (d_model,))
        add_f16("speech_head.weight", speech_head_w, (d_model, speech_vocab))
        add_f32("speech_head.bias", speech_head_b, (speech_vocab,))

    kvs = [
        _gguf_kv("general.architecture", GT_STRING, "chatterbox_t3_turbo"),
        _gguf_kv("general.name", GT_STRING, "ResembleAI/chatterbox-turbo-t3"),
        _gguf_kv("general.alignment", GT_UINT32, GGUF_ALIGNMENT),
        _gguf_kv("t3.d_model", GT_UINT32, d_model),
        _gguf_kv("t3.n_ff", GT_UINT32, n_ff),
        _gguf_kv("t3.n_layers", GT_UINT32, n_layers),
        _gguf_kv("t3.n_heads", GT_UINT32, n_heads),
        _gguf_kv("t3.speaker_dim", GT_UINT32, speaker_dim),
        _gguf_kv("t3.text_vocab", GT_UINT32, text_vocab),
        _gguf_kv("t3.speech_vocab", GT_UINT32, speech_vocab),
        _gguf_kv("t3.max_pos", GT_UINT32, max_pos),
        _gguf_kv("t3.start_speech_token", GT_UINT32, 6561),
        _gguf_kv("t3.stop_speech_token", GT_UINT32, 6562),
        _gguf_kv("t3.eps", GT_FLOAT32, 1e-5),
    ]

    header = bytearray()
    header.extend(struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensors), len(kvs)))
    for kv in kvs:
        header.extend(kv)

    # Tensor infos with alignment-32 offsets
    rel_offset = 0
    tensor_offsets: list[int] = []
    for name, ne, gtype, raw_bytes in tensors:
        rel_offset = _align(rel_offset, GGUF_ALIGNMENT)
        tensor_offsets.append(rel_offset)
        header.extend(_gguf_str(name))
        header.extend(struct.pack("<I", len(ne)))
        for d in ne:
            header.extend(struct.pack("<Q", int(d)))
        header.extend(struct.pack("<IQ", gtype, rel_offset))
        rel_offset += len(raw_bytes)

    data_base = _align(len(header), GGUF_ALIGNMENT)
    out_path = Path(out_gguf_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    with open(tmp_path, "wb") as fp:
        fp.write(header)
        if data_base > len(header):
            fp.write(b"\x00" * (data_base - len(header)))
        written_rel = 0
        for (_, _, _, raw_bytes), off in zip(tensors, tensor_offsets):
            if off > written_rel:
                fp.write(b"\x00" * (off - written_rel))
                written_rel = off
            fp.write(raw_bytes)
            written_rel += len(raw_bytes)
    os.replace(tmp_path, out_path)

    if tokenizer_src_dir and tokenizer_dst_dir:
        src = Path(tokenizer_src_dir)
        dst = Path(tokenizer_dst_dir)
        dst.mkdir(parents=True, exist_ok=True)
        for fname in TOKENIZER_FILES:
            sp = src / fname
            if sp.is_file():
                shutil.copy2(sp, dst / fname)

    elapsed_s = time.monotonic() - t0
    size_mb = out_path.stat().st_size / (1024 * 1024)
    return {
        "ok": True,
        "out_path": str(out_path),
        "n_tensors": len(tensors),
        "n_layers": n_layers,
        "d_model": d_model,
        "n_ff": n_ff,
        "text_vocab": text_vocab,
        "speech_vocab": speech_vocab,
        "quantize_q8": quantize_q8,
        "size_mb": round(size_mb, 2),
        "elapsed_s": round(elapsed_s, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Pack Chatterbox-Turbo T3 to Q8_0 GGUF v3")
    ap.add_argument("--raw-dir", default=DEFAULT_RAW_DIR)
    ap.add_argument("--safetensors", default=None)
    ap.add_argument("--out", default=DEFAULT_OUT_GGUF)
    ap.add_argument("--tokenizer-dst", default=DEFAULT_TOKENIZER_DIR)
    ap.add_argument("--f16", action="store_true", help="Keep transformer weights in F16 instead of Q8_0")
    args = ap.parse_args()

    st_path = args.safetensors or str(Path(args.raw_dir) / "t3_turbo_v1.safetensors")
    res = pack_chatterbox_t3(
        st_path,
        args.out,
        quantize_q8=not args.f16,
        tokenizer_src_dir=args.raw_dir,
        tokenizer_dst_dir=args.tokenizer_dst,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
