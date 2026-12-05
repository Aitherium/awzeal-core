#!/usr/bin/env python3
"""export_kimodo_trt.py — Pack & build Plane-1 TensorRT 10.13 `"AWKM"` v1 `.plan`
bundles and `"AWLR"` v1 style LoRA `.awlora` files for `libawzeal_kimodo.so`.

AWKM v1 Header (128 bytes, little-endian):
    uint32 magic             = 0x4D4B5741 ("AWKM")
    uint32 version           = 1
    uint64 text_enc_offset, text_enc_size   (Engine 0: optional)
    uint64 dit_offset,      dit_size        (Engine 1: Motion DiT denoiser, refittable)
    uint64 dec_offset,      dec_size        (Engine 2: optional kinematic/VAE decoder)
    uint32 num_bones         (51 SOMA/VRM humanoid bones)
    uint32 pose_dim          (207 = 3 root xyz + 51*4 unit quaternions)
    uint32 latent_dim        (diffusion channel dim)
    uint32 max_frames        (max motion clip frames)
    uint32 fps               (30)
    uint32 cond_dim          (text embedding dim)
    uint32 max_cond_len      (max prompt tokens)
    float  sigma_data        (1.0)
    uint32 flags             (0)
    uint8  reserved[36]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

AWKM_MAGIC = 0x4D4B5741  # "AWKM" little-endian
AWKM_VERSION = 1
AWKM_HEADER_SIZE = 128
AWKM_HEADER_FMT = "<IIQQQQQQIIIIIIIfI36s"
assert struct.calcsize(AWKM_HEADER_FMT) == AWKM_HEADER_SIZE

AWLR_MAGIC = 0x524C5741  # "AWLR" little-endian
AWLR_VERSION = 1
AWLR_HEADER_SIZE = 64
AWLR_HEADER_FMT = "<IIIIfI32s8s"
AWLR_ENTRY_SIZE = 40
AWLR_ENTRY_FMT = "<IIIIIfQQ"
AWLR_DTYPE_FP32 = 0
AWLR_DTYPE_FP16 = 1
assert struct.calcsize(AWLR_HEADER_FMT) == AWLR_HEADER_SIZE
assert struct.calcsize(AWLR_ENTRY_FMT) == AWLR_ENTRY_SIZE

DEFAULT_KIMODO_LIB = "/opt/awzeal/out-bonsai/libawzeal_kimodo.so"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"


def _align16(n: int) -> int:
    return ((n + 15) // 16) * 16


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def pack_awkm_bundle(
    out_path: Path | str,
    *,
    dit_bytes: bytes,
    dec_bytes: bytes = b"",
    text_enc_bytes: bytes = b"",
    num_bones: int = 51,
    pose_dim: int | None = None,
    latent_dim: int = 64,
    max_frames: int = 120,
    fps: int = 30,
    cond_dim: int = 64,
    max_cond_len: int = 16,
    sigma_data: float = 1.0,
    flags: int = 0,
) -> dict[str, Any]:
    """Pack serialized TRT engine blobs into a 128-byte aligned AWKM v1 `.plan` bundle."""
    if not dit_bytes:
        raise ValueError("dit_bytes must be non-empty")
    eff_pose_dim = int(pose_dim) if pose_dim is not None else (3 + int(num_bones) * 4)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cur = AWKM_HEADER_SIZE
    if text_enc_bytes:
        text_off = _align128(cur)
        cur = text_off + len(text_enc_bytes)
    else:
        text_off = 0

    dit_off = _align128(cur)
    cur = dit_off + len(dit_bytes)

    if dec_bytes:
        dec_off = _align128(cur)
        cur = dec_off + len(dec_bytes)
    else:
        dec_off = 0

    hdr = struct.pack(
        AWKM_HEADER_FMT,
        AWKM_MAGIC,
        AWKM_VERSION,
        text_off,
        len(text_enc_bytes),
        dit_off,
        len(dit_bytes),
        dec_off,
        len(dec_bytes),
        int(num_bones),
        eff_pose_dim,
        int(latent_dim),
        int(max_frames),
        int(fps),
        int(cond_dim),
        int(max_cond_len),
        float(sigma_data),
        int(flags),
        b"\x00" * 36,
    )
    assert len(hdr) == AWKM_HEADER_SIZE

    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWKM_HEADER_SIZE
        for off, blob in ((text_off, text_enc_bytes), (dit_off, dit_bytes), (dec_off, dec_bytes)):
            if not blob:
                continue
            if off > pos:
                fp.write(b"\x00" * (off - pos))
                pos = off
            fp.write(blob)
            pos += len(blob)
    os.replace(tmp, out_p)

    return {
        "ok": True,
        "path": str(out_p),
        "total_bytes": out_p.stat().st_size,
        "num_bones": int(num_bones),
        "pose_dim": eff_pose_dim,
        "latent_dim": int(latent_dim),
        "max_frames": int(max_frames),
        "fps": int(fps),
    }


def read_awkm_header(path: Path | str) -> dict[str, Any]:
    """Read and validate a 128-byte AWKM v1 `.plan` bundle header."""
    p = Path(path)
    with open(p, "rb") as fp:
        raw = fp.read(AWKM_HEADER_SIZE)
    if len(raw) < AWKM_HEADER_SIZE:
        raise ValueError(f"AWKM file too short: {len(raw)} bytes")
    (
        magic,
        version,
        text_off,
        text_sz,
        dit_off,
        dit_sz,
        dec_off,
        dec_sz,
        num_bones,
        pose_dim,
        latent_dim,
        max_frames,
        fps,
        cond_dim,
        max_cond_len,
        sigma_data,
        flags,
        _res,
    ) = struct.unpack(AWKM_HEADER_FMT, raw)
    if magic != AWKM_MAGIC:
        raise ValueError(f"Invalid AWKM magic: 0x{magic:08x}")
    if version != AWKM_VERSION:
        raise ValueError(f"Unsupported AWKM version: {version}")
    return {
        "magic": magic,
        "version": version,
        "text_enc_offset": text_off,
        "text_enc_size": text_sz,
        "dit_offset": dit_off,
        "dit_size": dit_sz,
        "dec_offset": dec_off,
        "dec_size": dec_sz,
        "num_bones": num_bones,
        "pose_dim": pose_dim,
        "latent_dim": latent_dim,
        "max_frames": max_frames,
        "fps": fps,
        "cond_dim": cond_dim,
        "max_cond_len": max_cond_len,
        "sigma_data": sigma_data,
        "flags": flags,
        "size_bytes": p.stat().st_size,
    }


def _normalize_awlr_dtype(dtype: str | int | None, sample_arr: np.ndarray | None = None) -> tuple[int, np.dtype]:
    if dtype is None:
        if sample_arr is not None and np.asarray(sample_arr).dtype == np.float16:
            return AWLR_DTYPE_FP16, np.dtype("<f2")
        return AWLR_DTYPE_FP32, np.dtype("<f4")
    if isinstance(dtype, int):
        if dtype == AWLR_DTYPE_FP32:
            return AWLR_DTYPE_FP32, np.dtype("<f4")
        if dtype == AWLR_DTYPE_FP16:
            return AWLR_DTYPE_FP16, np.dtype("<f2")
        raise ValueError(f"Unsupported AWLR dtype code: {dtype}")
    s = str(dtype).strip().lower()
    if s in ("fp32", "float32", "f32"):
        return AWLR_DTYPE_FP32, np.dtype("<f4")
    if s in ("fp16", "float16", "f16"):
        return AWLR_DTYPE_FP16, np.dtype("<f2")
    raise ValueError(f"Unsupported AWLR dtype: {dtype!r}")


def pack_awlora(
    out_path: Path | str,
    entries: list[dict[str, Any]],
    *,
    name: str = "",
    default_rank: int = 0,
    default_alpha: float = 1.0,
    flags: int = 0,
) -> dict[str, Any]:
    """Pack low-rank (A, B) or dense delta entries into an AWLR v1 `.awlora` binary file."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if not name:
        name = out_p.stem

    prepared: list[dict[str, Any]] = []
    inferred_rank = int(default_rank)

    for idx, ent in enumerate(entries):
        wname = str(ent.get("name") or "").strip()
        if not wname:
            raise ValueError(f"Entry {idx} missing non-empty 'name'")
        wname_b = wname.encode("utf-8")
        if len(wname_b) > 4096:
            raise ValueError(f"Entry {idx} weight name exceeds 4096 bytes")

        has_ab = ("A" in ent and ent["A"] is not None) or ("B" in ent and ent["B"] is not None)
        if has_ab:
            A = np.asarray(ent["A"])
            B = np.asarray(ent["B"])
            if A.ndim > 2:
                A = A.reshape(A.shape[0], -1)
            if B.ndim > 2:
                B = B.reshape(B.shape[0], -1)
            if A.ndim != 2 or B.ndim != 2:
                raise ValueError(f"Entry '{wname}' A/B must be 2D, got {A.shape} and {B.shape}")
            if A.shape[0] != B.shape[1]:
                raise ValueError(f"Entry '{wname}' rank mismatch: A={A.shape}, B={B.shape}")
            rank = int(A.shape[0])
            cols = int(A.shape[1])
            rows = int(B.shape[0])
            if rank <= 0:
                raise ValueError(f"Entry '{wname}' rank must be > 0")
            dtype_code, np_dt = _normalize_awlr_dtype(ent.get("dtype"), A)
            blob = np.ascontiguousarray(A, dtype=np_dt).tobytes() + np.ascontiguousarray(B, dtype=np_dt).tobytes()
            if inferred_rank == 0:
                inferred_rank = rank
        else:
            if "delta" not in ent or ent["delta"] is None:
                raise ValueError(f"Entry '{wname}' requires either (A, B) or 'delta'")
            D = np.asarray(ent["delta"])
            if D.ndim == 1:
                rows = int(ent.get("rows", 1))
                cols = int(ent.get("cols", D.shape[0] // max(1, rows)))
            elif D.ndim == 2:
                rows, cols = int(D.shape[0]), int(D.shape[1])
            else:
                rows = int(ent.get("rows", D.shape[0]))
                cols = int(ent.get("cols", D.size // max(1, rows)))
            if rows * cols != D.size:
                raise ValueError(f"Entry '{wname}' delta size {D.size} != {rows}*{cols}")
            rank = 0
            dtype_code, np_dt = _normalize_awlr_dtype(ent.get("dtype"), D)
            blob = np.ascontiguousarray(D.reshape(rows, cols), dtype=np_dt).tobytes()

        alpha_val = float(ent.get("alpha", default_alpha if default_alpha > 0 else (float(rank) if rank > 0 else 1.0)))
        prepared.append({
            "name": wname,
            "name_bytes": wname_b,
            "dtype": dtype_code,
            "rows": rows,
            "cols": cols,
            "rank": rank,
            "alpha": alpha_val,
            "blob": blob,
        })

    table_bytes = sum(AWLR_ENTRY_SIZE + len(p["name_bytes"]) for p in prepared)
    cur_off = _align16(AWLR_HEADER_SIZE + table_bytes)
    for p in prepared:
        cur_off = _align16(cur_off)
        p["data_offset"] = cur_off
        p["data_bytes"] = len(p["blob"])
        cur_off += p["data_bytes"]

    name_raw = name.encode("utf-8")[:31]
    name_padded = name_raw + b"\x00" * (32 - len(name_raw))
    hdr = struct.pack(
        AWLR_HEADER_FMT,
        AWLR_MAGIC,
        AWLR_VERSION,
        len(prepared),
        int(inferred_rank),
        float(default_alpha),
        int(flags),
        name_padded,
        b"\x00" * 8,
    )
    assert len(hdr) == AWLR_HEADER_SIZE

    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWLR_HEADER_SIZE
        for p in prepared:
            eh = struct.pack(
                AWLR_ENTRY_FMT,
                len(p["name_bytes"]),
                p["dtype"],
                p["rows"],
                p["cols"],
                p["rank"],
                float(p["alpha"]),
                p["data_offset"],
                p["data_bytes"],
            )
            fp.write(eh)
            fp.write(p["name_bytes"])
            pos += AWLR_ENTRY_SIZE + len(p["name_bytes"])
        for p in prepared:
            if p["data_offset"] > pos:
                fp.write(b"\x00" * (p["data_offset"] - pos))
                pos = p["data_offset"]
            fp.write(p["blob"])
            pos += p["data_bytes"]
    os.replace(tmp, out_p)

    return {
        "ok": True,
        "path": str(out_p),
        "name": name_raw.decode("utf-8", errors="replace"),
        "num_entries": len(prepared),
        "default_rank": int(inferred_rank),
        "default_alpha": float(default_alpha),
        "total_bytes": out_p.stat().st_size,
    }


def read_awlora_header(path: Path | str) -> dict[str, Any]:
    """Read and validate an AWLR v1 `.awlora` header and entry directory."""
    p = Path(path)
    raw = p.read_bytes()
    if len(raw) < AWLR_HEADER_SIZE:
        raise ValueError(f"AWLR file too short: {len(raw)} bytes")
    magic, version, num_entries, default_rank, default_alpha, flags, name_b, _ = struct.unpack(
        AWLR_HEADER_FMT, raw[:AWLR_HEADER_SIZE]
    )
    if magic != AWLR_MAGIC:
        raise ValueError(f"Invalid AWLR magic: 0x{magic:08x}")
    if version != AWLR_VERSION:
        raise ValueError(f"Unsupported AWLR version: {version}")

    name = name_b.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
    entries: list[dict[str, Any]] = []
    cursor = AWLR_HEADER_SIZE
    for _ in range(num_entries):
        if cursor + AWLR_ENTRY_SIZE > len(raw):
            raise ValueError("Truncated AWLR entry header")
        name_len, dtype, rows, cols, rank, alpha, data_offset, data_bytes = struct.unpack(
            AWLR_ENTRY_FMT, raw[cursor : cursor + AWLR_ENTRY_SIZE]
        )
        cursor += AWLR_ENTRY_SIZE
        if cursor + name_len > len(raw):
            raise ValueError("Truncated AWLR weight name")
        wname = raw[cursor : cursor + name_len].decode("utf-8")
        cursor += name_len
        entries.append({
            "name": wname,
            "dtype": "fp16" if dtype == AWLR_DTYPE_FP16 else "fp32",
            "dtype_code": dtype,
            "rows": rows,
            "cols": cols,
            "rank": rank,
            "alpha": alpha,
            "data_offset": data_offset,
            "data_bytes": data_bytes,
        })

    return {
        "magic": magic,
        "version": version,
        "name": name,
        "num_entries": num_entries,
        "default_rank": default_rank,
        "default_alpha": default_alpha,
        "flags": flags,
        "size_bytes": len(raw),
        "entries": entries,
    }


def _read_safetensors_numpy(safetensors_path: Path | str) -> dict[str, np.ndarray]:
    """Pure stdlib + NumPy `.safetensors` reader (zero PyTorch required)."""
    p = Path(safetensors_path)
    with open(p, "rb") as fp:
        hdr_len_b = fp.read(8)
        if len(hdr_len_b) < 8:
            raise ValueError(f"Invalid safetensors file: {p}")
        hdr_len = struct.unpack("<Q", hdr_len_b)[0]
        hdr_raw = fp.read(hdr_len)
        if len(hdr_raw) < hdr_len:
            raise ValueError(f"Truncated safetensors header: {p}")
        meta = json.loads(hdr_raw.decode("utf-8"))
        data_base = 8 + hdr_len
        tensors: dict[str, np.ndarray] = {}
        dtype_map = {
            "F32": np.dtype("<f4"),
            "F16": np.dtype("<f2"),
            "F64": np.dtype("<f8"),
            "I32": np.dtype("<i4"),
            "I64": np.dtype("<i8"),
            "I16": np.dtype("<i2"),
            "I8": np.dtype("<i1"),
            "U8": np.dtype("<u1"),
        }
        for key, info in meta.items():
            if key == "__metadata__" or not isinstance(info, dict):
                continue
            dt_str = str(info["dtype"]).upper()
            shape = tuple(int(d) for d in info["shape"])
            start, end = info["data_offsets"]
            fp.seek(data_base + int(start))
            buf = fp.read(int(end) - int(start))
            if dt_str == "BF16":
                u16 = np.frombuffer(buf, dtype="<u2")
                tensors[key] = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape).copy()
            elif dt_str in dtype_map:
                tensors[key] = np.frombuffer(buf, dtype=dtype_map[dt_str]).reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype '{dt_str}' for '{key}'")
        return tensors


def convert_safetensors_lora_to_awlora(
    safetensors_path: Path | str,
    out_path: Path | str,
    *,
    weight_name_map: dict[str, str] | Callable[[str], str] | None = None,
    name: str | None = None,
    default_alpha: float | None = None,
    dtype: str = "fp16",
) -> dict[str, Any]:
    """Convert `.safetensors` LoRA (`lora_A`/`lora_B` or `lora_down`/`lora_up`) to AWLR v1 `.awlora`."""
    tensors = _read_safetensors_numpy(safetensors_path)

    groups: dict[str, dict[str, Any]] = {}
    a_suffixes = (".lora_A.weight", ".lora_A", ".lora_down.weight", ".lora_down")
    b_suffixes = (".lora_B.weight", ".lora_B", ".lora_up.weight", ".lora_up")

    for k, arr in tensors.items():
        matched = False
        for suf in a_suffixes:
            if k.endswith(suf):
                groups.setdefault(k[: -len(suf)], {})["A"] = arr
                matched = True
                break
        if matched:
            continue
        for suf in b_suffixes:
            if k.endswith(suf):
                groups.setdefault(k[: -len(suf)], {})["B"] = arr
                matched = True
                break
        if matched:
            continue
        if k.endswith(".alpha"):
            groups.setdefault(k[: -len(".alpha")], {})["alpha"] = float(np.asarray(arr).reshape(-1)[0])

    entries: list[dict[str, Any]] = []
    first_rank = 0
    first_alpha: float | None = default_alpha
    for base in sorted(groups.keys()):
        g = groups[base]
        if "A" not in g or "B" not in g:
            continue
        A = np.asarray(g["A"])
        B = np.asarray(g["B"])
        if A.ndim > 2:
            A = A.reshape(A.shape[0], -1)
        if B.ndim > 2:
            B = B.reshape(B.shape[0], -1)
        rank = int(A.shape[0])
        if first_rank == 0:
            first_rank = rank
        alpha_val = g.get("alpha")
        if alpha_val is None:
            alpha_val = default_alpha if default_alpha is not None else float(rank)
        if first_alpha is None:
            first_alpha = float(alpha_val)

        if callable(weight_name_map):
            target_name = weight_name_map(base)
        elif isinstance(weight_name_map, dict):
            target_name = weight_name_map.get(base, weight_name_map.get(f"{base}.weight", f"{base}.weight"))
        else:
            target_name = f"{base}.weight"

        entries.append({
            "name": target_name,
            "A": A,
            "B": B,
            "alpha": float(alpha_val),
            "dtype": dtype,
        })

    if not entries:
        raise ValueError(f"No LoRA A/B or down/up pairs found in {safetensors_path}")

    return pack_awlora(
        out_path,
        entries,
        name=name or Path(safetensors_path).stem,
        default_rank=first_rank,
        default_alpha=float(first_alpha if first_alpha is not None else first_rank),
    )


def build_selftest_plan_native(
    out_plan: Path | str,
    *,
    num_bones: int = 51,
    latent_dim: int = 64,
    max_frames: int = 120,
    fps: int = 30,
    cond_dim: int = 64,
    max_cond_len: int = 16,
    fp16: bool = True,
    refittable: bool = True,
    lib_path: Path | str = DEFAULT_KIMODO_LIB,
) -> dict[str, Any]:
    """Build a real GPU-compiled TRT 10.13 sm_120 AWKM self-test bundle via libawzeal_kimodo.so."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    nvinfer = trt_dir / "libnvinfer.so.10"
    if nvinfer.is_file():
        try:
            ctypes.CDLL(str(nvinfer), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass

    lib = ctypes.CDLL(str(lib_path))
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

    out_p = Path(out_plan)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rc = lib.awzeal_kimodo_build_selftest_plan(
        str(out_p).encode("utf-8"),
        int(num_bones),
        int(latent_dim),
        int(max_frames),
        int(fps),
        int(cond_dim),
        int(max_cond_len),
        1 if fp16 else 0,
        1 if refittable else 0,
    )
    if rc != 0:
        raise RuntimeError(f"awzeal_kimodo_build_selftest_plan failed (rc={rc})")

    hdr = read_awkm_header(out_p)
    return {
        "ok": True,
        "path": str(out_p),
        "total_bytes": out_p.stat().st_size,
        "refittable": bool(refittable),
        "fp16": bool(fp16),
        "header": hdr,
    }


AWKM_FLAG_DDIM_X0 = 1
DEFAULT_KIMODO_CKPT_DIR = "/srv/aither-models/kimodo/kimodo-soma-rp-v1.2"
DEFAULT_TRTEXEC_BIN = "/opt/awzeal/bin/trtexec"

# SOMASkeleton30 parent index per joint (0=Hips root)
_SOMA30_PARENTS = [
    0, 0, 1, 2, 3, 4, 5, 6, 6, 6,
    3, 10, 11, 12, 13, 13,
    3, 16, 17, 18, 19, 19,
    0, 22, 23, 24,
    0, 26, 27, 28,
]


def export_real_kimodo_plan(
    out_plan: Path | str,
    *,
    ckpt_dir: Path | str = DEFAULT_KIMODO_CKPT_DIR,
    trtexec_bin: Path | str = DEFAULT_TRTEXEC_BIN,
    max_frames: int = 180,
    opt_frames: int = 60,
    min_frames: int = 16,
    fp16: bool = True,
    refittable: bool = True,
    opt_level: int = 2,
    keep_tmp: bool = False,
) -> dict[str, Any]:
    """Export REAL NVIDIA Kimodo-SOMA-RP-v1.2 (model.safetensors + stats/motion/)
    to a Plane-1 TensorRT 10.13 sm_120 AWKM v1 bundle (dit_step + dec_step)."""
    import math
    import shutil
    import subprocess
    import tempfile
    import time

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    t_start = time.perf_counter()
    ckpt_p = Path(ckpt_dir)
    st_path = ckpt_p / "model.safetensors"
    stats_dir = ckpt_p / "stats" / "motion"
    if not st_path.is_file():
        raise FileNotFoundError(f"Kimodo model.safetensors not found: {st_path}")
    if not stats_dir.is_dir():
        raise FileNotFoundError(f"Kimodo stats/motion dir not found: {stats_dir}")

    trtexec_p = Path(trtexec_bin)
    if not trtexec_p.is_file():
        raise FileNotFoundError(f"trtexec not found: {trtexec_p}")

    # Load weights and motion normalization statistics (pure numpy -> torch, zero hydra/omegaconf)
    raw_tensors = _read_safetensors_numpy(st_path)
    state_dict = {
        k.replace("denoiser.backbone.", ""): torch.from_numpy(v.copy())
        for k, v in raw_tensors.items()
    }
    gr_mean = torch.from_numpy(np.load(stats_dir / "global_root" / "mean.npy").astype(np.float32))
    gr_std = torch.from_numpy(np.load(stats_dir / "global_root" / "std.npy").astype(np.float32))
    lr_mean = torch.from_numpy(np.load(stats_dir / "local_root" / "mean.npy").astype(np.float32))
    lr_std = torch.from_numpy(np.load(stats_dir / "local_root" / "std.npy").astype(np.float32))
    body_mean = torch.from_numpy(np.load(stats_dir / "body" / "mean.npy").astype(np.float32))
    body_std = torch.from_numpy(np.load(stats_dir / "body" / "std.npy").astype(np.float32))

    class _ExplicitEncLayer(nn.Module):
        def __init__(self, d_model: int = 1024, nhead: int = 8, ff_size: int = 2048):
            super().__init__()
            self.d_model = d_model
            self.nhead = nhead
            self.head_dim = d_model // nhead
            self.scale = self.head_dim ** -0.5
            self.in_proj_weight = nn.Parameter(torch.empty(3 * d_model, d_model))
            self.in_proj_bias = nn.Parameter(torch.empty(3 * d_model))
            self.out_proj = nn.Linear(d_model, d_model)
            self.linear1 = nn.Linear(d_model, ff_size)
            self.linear2 = nn.Linear(ff_size, d_model)
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, S, D = x.shape
            qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias)
            q, k, v = qkv.chunk(3, dim=-1)
            q = q.reshape(B, S, self.nhead, self.head_dim).transpose(1, 2)
            k = k.reshape(B, S, self.nhead, self.head_dim).transpose(1, 2)
            v = v.reshape(B, S, self.nhead, self.head_dim).transpose(1, 2)
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(attn, v).transpose(1, 2).reshape(B, S, D)
            x = self.norm1(x + self.out_proj(ctx))
            ff = self.linear2(F.gelu(self.linear1(x)))
            return self.norm2(x + ff)

    class _KimodoStageBlock(nn.Module):
        def __init__(self, input_dim: int, output_dim: int, d_model: int = 1024, nhead: int = 8, ff_size: int = 2048, num_layers: int = 16, num_text_tokens: int = 50):
            super().__init__()
            self.num_text_tokens = num_text_tokens
            self.embed_text = nn.Linear(4096, d_model)
            self.input_linear = nn.Linear(input_dim, d_model)
            self.output_linear = nn.Linear(d_model, output_dim)
            self.linear_first_heading_angle = nn.Linear(2, d_model)
            self.time_fc1 = nn.Linear(d_model, d_model)
            self.time_fc2 = nn.Linear(d_model, d_model)
            self.layers = nn.ModuleList([_ExplicitEncLayer(d_model, nhead, ff_size) for _ in range(num_layers)])

            pe = torch.zeros(1200, d_model, dtype=torch.float32)
            pos = torch.arange(0, 1200, dtype=torch.float32).unsqueeze(1)
            div = torch.pow(10000.0, -torch.arange(0, d_model, 2, dtype=torch.float32) / d_model)
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer("pe", pe.unsqueeze(0), persistent=False)
            self.register_buffer("zero_heading_cs", torch.tensor([[1.0, 0.0]], dtype=torch.float32), persistent=False)

        def load_from_sd(self, sd: dict[str, torch.Tensor], prefix: str) -> None:
            def _cp(mod_p: torch.Tensor, key: str) -> None:
                mod_p.data.copy_(sd[f"{prefix}{key}"])

            _cp(self.embed_text.weight, "embed_text.weight")
            _cp(self.embed_text.bias, "embed_text.bias")
            _cp(self.input_linear.weight, "input_linear.weight")
            _cp(self.input_linear.bias, "input_linear.bias")
            _cp(self.output_linear.weight, "output_linear.weight")
            _cp(self.output_linear.bias, "output_linear.bias")
            _cp(self.linear_first_heading_angle.weight, "linear_first_heading_angle.weight")
            _cp(self.linear_first_heading_angle.bias, "linear_first_heading_angle.bias")
            _cp(self.time_fc1.weight, "embed_timestep.time_embed.0.weight")
            _cp(self.time_fc1.bias, "embed_timestep.time_embed.0.bias")
            _cp(self.time_fc2.weight, "embed_timestep.time_embed.2.weight")
            _cp(self.time_fc2.bias, "embed_timestep.time_embed.2.bias")
            for i, layer in enumerate(self.layers):
                lp = f"seqTransEncoder.layers.{i}."
                _cp(layer.in_proj_weight, lp + "self_attn.in_proj_weight")
                _cp(layer.in_proj_bias, lp + "self_attn.in_proj_bias")
                _cp(layer.out_proj.weight, lp + "self_attn.out_proj.weight")
                _cp(layer.out_proj.bias, lp + "self_attn.out_proj.bias")
                _cp(layer.linear1.weight, lp + "linear1.weight")
                _cp(layer.linear1.bias, lp + "linear1.bias")
                _cp(layer.linear2.weight, lp + "linear2.weight")
                _cp(layer.linear2.bias, lp + "linear2.bias")
                _cp(layer.norm1.weight, lp + "norm1.weight")
                _cp(layer.norm1.bias, lp + "norm1.bias")
                _cp(layer.norm2.weight, lp + "norm2.weight")
                _cp(layer.norm2.bias, lp + "norm2.bias")

        def forward(self, x_in: torch.Tensor, text_50: torch.Tensor, t_idx: torch.Tensor) -> torch.Tensor:
            B = x_in.shape[0]
            xh = self.input_linear(x_in)
            emb_text = self.embed_text(text_50)
            pe_t = self.pe[0, t_idx, :].unsqueeze(1)  # [B, 1, D]
            emb_time = self.time_fc2(F.silu(self.time_fc1(pe_t)))
            emb_head = self.linear_first_heading_angle(self.zero_heading_cs).unsqueeze(1).expand(B, 1, -1)
            prefix = torch.cat([emb_text, emb_time, emb_head], dim=1)  # [B, 52, D]
            xseq = torch.cat([prefix, xh], dim=1)
            xseq = xseq + self.pe[:, : xseq.shape[1], :]
            for layer in self.layers:
                xseq = layer(xseq)
            out = xseq[:, self.num_text_tokens + 2 :, :]
            return self.output_linear(out)

    class _KimodoTwoStageONNX(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.root_model = _KimodoStageBlock(input_dim=738, output_dim=5)
            self.body_model = _KimodoStageBlock(input_dim=737, output_dim=364)
            self.root_model.load_from_sd(state_dict, "root_model.")
            self.body_model.load_from_sd(state_dict, "body_model.")
            self.register_buffer("gr_mean", gr_mean.view(1, 1, 5), persistent=False)
            self.register_buffer("gr_std", gr_std.view(1, 1, 5), persistent=False)
            self.register_buffer("lr_mean", lr_mean.view(1, 1, 4), persistent=False)
            self.register_buffer("lr_std", lr_std.view(1, 1, 4), persistent=False)
            self.register_buffer("pad50_zeros", torch.zeros(1, 50, 4096, dtype=torch.float32), persistent=False)

        @staticmethod
        def _atan2_onnx(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            base = torch.atan(y / (x.abs() + 1e-7))
            pi = float(math.pi)
            return torch.where(x >= 0.0, base, torch.where(y >= 0.0, pi - base, -pi - base))

        def _global_to_local_root(self, root_norm: torch.Tensor) -> torch.Tensor:
            rf = root_norm * self.gr_std + self.gr_mean
            rpos = rf[:, :, 0:3]
            h = rf[:, :, 3:5]
            h_norm = torch.sqrt((h * h).sum(dim=-1, keepdim=True) + 1e-8)
            h_u = h / h_norm
            c = h_u[:, :, 0]
            s = h_u[:, :, 1]
            cos_d = c[:, 1:] * c[:, :-1] + s[:, 1:] * s[:, :-1]
            sin_d = s[:, 1:] * c[:, :-1] - c[:, 1:] * s[:, :-1]
            rot_vel_0 = 30.0 * self._atan2_onnx(sin_d, cos_d)
            rot_vel = torch.cat([rot_vel_0, rot_vel_0[:, -1:]], dim=1).unsqueeze(-1)
            vel_xz_0 = 30.0 * (rpos[:, 1:, 0::2] - rpos[:, :-1, 0::2])
            vel_xz = torch.cat([vel_xz_0, vel_xz_0[:, -1:, :]], dim=1)
            root_y = rpos[:, :, 1:2]
            loc = torch.cat([rot_vel, vel_xz, root_y], dim=-1)
            return (loc - self.lr_mean) / self.lr_std

        def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, cfg: torch.Tensor) -> torch.Tensor:
            # x: [1, 369, T], t: [1], cond: [1, L, 4096], cfg: [1]
            xt = x.transpose(1, 2)  # [1, T, 369]
            cond_50 = torch.cat([cond, self.pad50_zeros], dim=1)[:, :50, :]  # [1, 50, 4096]
            cond_b = torch.cat([cond_50, self.pad50_zeros], dim=0)  # [2, 50, 4096] (0=cond, 1=uncond)
            x_b = torch.cat([xt, xt], dim=0)  # [2, T, 369]
            t_idx = t.round().clamp(0.0, 999.0).to(torch.long)
            t_b = torch.cat([t_idx, t_idx], dim=0)  # [2]
            z_mask = torch.zeros_like(x_b)

            root_pred = self.root_model(torch.cat([x_b, z_mask], dim=-1), cond_b, t_b)
            local_root = self._global_to_local_root(root_pred)
            body_x = x_b[:, :, 5:]
            body_pred = self.body_model(torch.cat([local_root, body_x, z_mask], dim=-1), cond_b, t_b)
            out_b = torch.cat([root_pred, body_pred], dim=-1)  # [2, T, 369]
            # Classifier-Free Guidance: pred = uncond + cfg * (cond - uncond)
            pred = out_b[1:2] + cfg.view(1, 1, 1) * (out_b[0:1] - out_b[1:2])
            return pred.transpose(1, 2)  # [1, 369, T]

    class _KimodoPoseDecoderONNX(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            full_mean = torch.cat([gr_mean, body_mean], dim=0).view(1, 1, 369)
            full_std = torch.cat([gr_std, body_std], dim=0).view(1, 1, 369)
            self.register_buffer("full_mean", full_mean, persistent=False)
            self.register_buffer("full_std", full_std, persistent=False)
            self.register_buffer("eye3", torch.eye(3, dtype=torch.float32).view(1, 1, 1, 3, 3), persistent=False)
            self.register_buffer("parent_idx", torch.tensor(_SOMA30_PARENTS, dtype=torch.long), persistent=False)

        @staticmethod
        def _cont6d_to_matrix(c6: torch.Tensor) -> torch.Tensor:
            x_raw = c6[..., 0:3]
            y_raw = c6[..., 3:6]
            x = x_raw / (torch.sqrt((x_raw * x_raw).sum(dim=-1, keepdim=True) + 1e-8))
            z = torch.cross(x, y_raw, dim=-1)
            z = z / (torch.sqrt((z * z).sum(dim=-1, keepdim=True) + 1e-8))
            y = torch.cross(z, x, dim=-1)
            return torch.stack([x, y, z], dim=-1)

        @staticmethod
        def _mat_to_quat_xyzw(m: torch.Tensor) -> torch.Tensor:
            # Stable Shepperd branchless matrix -> quaternion (xyzw)
            m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
            m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
            m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
            q0 = torch.sqrt(torch.clamp(1.0 + m00 + m11 + m22, min=0.0))
            q1 = torch.sqrt(torch.clamp(1.0 + m00 - m11 - m22, min=0.0))
            q2 = torch.sqrt(torch.clamp(1.0 - m00 + m11 - m22, min=0.0))
            q3 = torch.sqrt(torch.clamp(1.0 - m00 - m11 + m22, min=0.0))
            q_abs = torch.stack([q0, q1, q2, q3], dim=-1)
            c0 = torch.stack([q0 * q0, m21 - m12, m02 - m20, m10 - m01], dim=-1)
            c1 = torch.stack([m21 - m12, q1 * q1, m10 + m01, m02 + m20], dim=-1)
            c2 = torch.stack([m02 - m20, m10 + m01, q2 * q2, m12 + m21], dim=-1)
            c3 = torch.stack([m10 - m01, m20 + m02, m21 + m12, q3 * q3], dim=-1)
            cands = torch.stack([c0, c1, c2, c3], dim=-2)  # [..., 4, 4]
            denom = 2.0 * torch.clamp(q_abs, min=0.1).unsqueeze(-1)
            cands = cands / denom
            best = q_abs.argmax(dim=-1)
            oh = F.one_hot(best, num_classes=4).to(cands.dtype).unsqueeze(-1)
            q_wxyz = (oh * cands).sum(dim=-2)
            # Reorder (w, x, y, z) -> (x, y, z, w)
            return torch.cat([q_wxyz[..., 1:4], q_wxyz[..., 0:1]], dim=-1)

        def forward(self, latent: torch.Tensor) -> torch.Tensor:
            # latent: [1, 369, T] -> pose: [1, 207, T]
            feat = latent.transpose(1, 2) * self.full_std + self.full_mean  # [1, T, 369]
            T = feat.shape[1]
            smooth_root = feat[:, :, 0:3]
            local_hips = feat[:, :, 5:8]
            root_pos = torch.stack([
                local_hips[:, :, 0] + smooth_root[:, :, 0],
                local_hips[:, :, 1],
                local_hips[:, :, 2] + smooth_root[:, :, 2],
            ], dim=-1)  # [1, T, 3]

            rot6d = feat[:, :, 95:275].reshape(1, T, 30, 6)
            g_mats = self._cont6d_to_matrix(rot6d)  # [1, T, 30, 3, 3]
            p_mats = torch.index_select(g_mats, 2, self.parent_idx)
            # Root joint 0 has identity parent
            l_root = g_mats[:, :, 0:1]
            l_children = torch.matmul(p_mats[:, :, 1:].transpose(-2, -1), g_mats[:, :, 1:])
            loc = torch.cat([l_root, l_children], dim=2)  # [1, T, 30, 3, 3]

            eye_f15 = self.eye3.expand(1, T, 15, 3, 3)
            spine_m = torch.matmul(loc[:, :, 1:2], loc[:, :, 2:3])
            neck_m = torch.matmul(loc[:, :, 4:5], loc[:, :, 5:6])
            vrm51_mats = torch.cat([
                loc[:, :, 0:1],    # 0 hips
                spine_m,           # 1 spine (Spine1 @ Spine2)
                loc[:, :, 3:4],    # 2 chest
                neck_m,            # 3 neck (Neck1 @ Neck2)
                loc[:, :, 6:7],    # 4 head
                loc[:, :, 22:26],  # 5..8 leftUpperLeg..leftToes
                loc[:, :, 26:30],  # 9..12 rightUpperLeg..rightToes
                loc[:, :, 10:14],  # 13..16 leftShoulder..leftHand
                eye_f15,           # 17..31 left fingers (15)
                loc[:, :, 16:20],  # 32..35 rightShoulder..rightHand
                eye_f15,           # 36..50 right fingers (15)
            ], dim=2)  # [1, T, 51, 3, 3]

            quats = self._mat_to_quat_xyzw(vrm51_mats).reshape(1, T, 51 * 4)
            pose = torch.cat([root_pos, quats], dim=-1)  # [1, T, 207]
            return pose.transpose(1, 2)  # [1, 207, T]

    tmp_dir = Path(tempfile.mkdtemp(prefix="kimodo_real_export_"))
    try:
        dit_mod = _KimodoTwoStageONNX().eval()
        dec_mod = _KimodoPoseDecoderONNX().eval()

        dit_onnx = tmp_dir / "dit_step.onnx"
        dec_onnx = tmp_dir / "dec_step.onnx"
        dit_plan = tmp_dir / "dit_step.plan"
        dec_plan = tmp_dir / "dec_step.plan"

        with torch.no_grad():
            dummy_x = torch.randn(1, 369, opt_frames, dtype=torch.float32)
            dummy_t = torch.tensor([500.0], dtype=torch.float32)
            dummy_cond = torch.randn(1, 1, 4096, dtype=torch.float32)
            dummy_cfg = torch.tensor([2.0], dtype=torch.float32)

            torch.onnx.export(
                dit_mod,
                (dummy_x, dummy_t, dummy_cond, dummy_cfg),
                str(dit_onnx),
                opset_version=17,
                input_names=["x", "t", "cond", "cfg"],
                output_names=["pred"],
                dynamic_axes={"x": {2: "T"}, "cond": {1: "L"}, "pred": {2: "T"}},
                dynamo=False,
            )
            torch.onnx.export(
                dec_mod,
                (dummy_x,),
                str(dec_onnx),
                opset_version=17,
                input_names=["latent"],
                output_names=["pose"],
                dynamic_axes={"latent": {2: "T"}, "pose": {2: "T"}},
                dynamo=False,
            )

        # Release PyTorch model RAM before invoking trtexec
        del dit_mod, dec_mod, state_dict, raw_tensors

        env = os.environ.copy()
        trt_lib_dir = os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR)
        env["LD_LIBRARY_PATH"] = f"{trt_lib_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")

        dit_cmd = [
            str(trtexec_p),
            f"--onnx={dit_onnx}",
            f"--saveEngine={dit_plan}",
            f"--builderOptimizationLevel={int(opt_level)}",
            "--memPoolSize=workspace:2048M",
            f"--minShapes=x:1x369x{min_frames},t:1,cond:1x1x4096,cfg:1",
            f"--optShapes=x:1x369x{opt_frames},t:1,cond:1x1x4096,cfg:1",
            f"--maxShapes=x:1x369x{max_frames},t:1,cond:1x50x4096,cfg:1",
        ]
        if fp16:
            dit_cmd.append("--fp16")
        if refittable:
            dit_cmd.append("--refit")
        subprocess.run(dit_cmd, env=env, check=True)

        dec_cmd = [
            str(trtexec_p),
            f"--onnx={dec_onnx}",
            f"--saveEngine={dec_plan}",
            f"--builderOptimizationLevel={int(opt_level)}",
            "--memPoolSize=workspace:512M",
            f"--minShapes=latent:1x369x{min_frames}",
            f"--optShapes=latent:1x369x{opt_frames}",
            f"--maxShapes=latent:1x369x{max_frames}",
        ]
        subprocess.run(dec_cmd, env=env, check=True)

        dit_bytes = dit_plan.read_bytes()
        dec_bytes = dec_plan.read_bytes()
        pack_res = pack_awkm_bundle(
            out_plan,
            dit_bytes=dit_bytes,
            dec_bytes=dec_bytes,
            text_enc_bytes=b"",
            num_bones=51,
            pose_dim=207,
            latent_dim=369,
            max_frames=int(max_frames),
            fps=30,
            cond_dim=4096,
            max_cond_len=50,
            sigma_data=1.0,
            flags=AWKM_FLAG_DDIM_X0,
        )
        pack_res["dit_bytes"] = len(dit_bytes)
        pack_res["dec_bytes"] = len(dec_bytes)
        pack_res["fp16"] = bool(fp16)
        pack_res["refittable"] = bool(refittable)
        pack_res["export_s"] = round(time.perf_counter() - t_start, 2)
        return pack_res
    finally:
        if not keep_tmp:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export/pack AWKM v1 TRT plans and AWLR v1 motion LoRAs")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("selftest", help="Build a real GPU-compiled TRT 10.13 refittable AWKM self-test bundle")
    p_st.add_argument("-o", "--out", required=True, help="Output .plan path")
    p_st.add_argument("--num-bones", type=int, default=51)
    p_st.add_argument("--latent-dim", type=int, default=64)
    p_st.add_argument("--max-frames", type=int, default=120)
    p_st.add_argument("--fps", type=int, default=30)
    p_st.add_argument("--cond-dim", type=int, default=64)
    p_st.add_argument("--max-cond-len", type=int, default=16)
    p_st.add_argument("--no-fp16", action="store_true")
    p_st.add_argument("--no-refit", action="store_true")

    p_in = sub.add_parser("inspect", help="Inspect an AWKM .plan or AWLR .awlora header")
    p_in.add_argument("path", help="Path to .plan or .awlora")

    p_lo = sub.add_parser("convert-lora", help="Convert .safetensors LoRA to AWLR v1 .awlora")
    p_lo.add_argument("src", help="Source .safetensors path")
    p_lo.add_argument("-o", "--out", required=True, help="Destination .awlora path")
    p_lo.add_argument("--dtype", choices=("fp16", "fp32"), default="fp16")

    p_real = sub.add_parser("export-real", help="Export REAL NVIDIA Kimodo-SOMA-RP-v1.2 weights to sm_120 AWKM v1 .plan")
    p_real.add_argument("-o", "--out", default="/opt/awzeal/out-bonsai/kimodo-real-sm120.plan", help="Output .plan path")
    p_real.add_argument("--ckpt-dir", default=DEFAULT_KIMODO_CKPT_DIR, help="Kimodo checkpoint directory")
    p_real.add_argument("--max-frames", type=int, default=180)
    p_real.add_argument("--opt-frames", type=int, default=60)
    p_real.add_argument("--min-frames", type=int, default=16)
    p_real.add_argument("--opt-level", type=int, default=2)
    p_real.add_argument("--no-fp16", action="store_true")
    p_real.add_argument("--no-refit", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "selftest":
        res = build_selftest_plan_native(
            args.out,
            num_bones=args.num_bones,
            latent_dim=args.latent_dim,
            max_frames=args.max_frames,
            fps=args.fps,
            cond_dim=args.cond_dim,
            max_cond_len=args.max_cond_len,
            fp16=not args.no_fp16,
            refittable=not args.no_refit,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "export-real":
        res = export_real_kimodo_plan(
            args.out,
            ckpt_dir=args.ckpt_dir,
            max_frames=args.max_frames,
            opt_frames=args.opt_frames,
            min_frames=args.min_frames,
            fp16=not args.no_fp16,
            refittable=not args.no_refit,
            opt_level=args.opt_level,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "inspect":
        p = Path(args.path)
        magic = struct.unpack("<I", p.read_bytes()[:4])[0]
        info = read_awkm_header(p) if magic == AWKM_MAGIC else read_awlora_header(p)
        print(json.dumps(info, indent=2))
        return 0
    if args.cmd == "convert-lora":
        res = convert_safetensors_lora_to_awlora(args.src, args.out, dtype=args.dtype)
        print(json.dumps(res, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
