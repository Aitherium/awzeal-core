#!/usr/bin/env python3
"""export_sana_trt.py — Export SANA-Sprint 0.6B (`Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers`)
or a real GPU-compiled TensorRT 10.13 `sm_120` self-test bundle into a single
alignment-128 `"AWSA"` v1 `.plan` bundle loaded via POSIX mmap by `libawzeal_sana.so`.

AWSA v1 Header (128 bytes, little-endian):
    uint32 magic             = 0x41535741 ("AWSA")
    uint32 version           = 1
    uint64 text_enc_offset, text_enc_size   (Engine 0: optional; 0 if pre-encoded)
    uint64 dit_offset,      dit_size        (Engine 1: TrigFlow/sCM Linear DiT step)
    uint64 dcae_offset,     dcae_size       (Engine 2: DC-AE 32x decoder -> RGB [-1,1])
    uint32 latent_channels   (32)
    uint32 latent_h          (32 for 1024px)
    uint32 latent_w          (32 for 1024px)
    uint32 vae_scale         (32 for DC-AE 32x)
    uint32 cond_dim          (2304 for Gemma-2-2B)
    uint32 max_cond_len      (300)
    float  sigma_data        (0.5)
    float  vae_scaling_factor (0.41407)
    uint8  reserved[40]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np

AWSA_MAGIC = 0x41535741  # "AWSA" little-endian
AWSA_VERSION = 1
AWSA_HEADER_SIZE = 128
AWSA_HEADER_FMT = "<IIQQQQQQIIIIIIff40s"
assert struct.calcsize(AWSA_HEADER_FMT) == AWSA_HEADER_SIZE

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


def _align16(n: int) -> int:
    return ((n + 15) // 16) * 16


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
                raise ValueError(f"Entry '{wname}' rank must be > 0 for A/B pair")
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
    """Convert standard Diffusers / CivitAI `.safetensors` LoRA (`lora_A`/`lora_B` or
    `lora_down`/`lora_up` + `.alpha`) to AWLR v1 `.awlora` without PyTorch."""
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
    latent_channels: int = 32,
    latent_h: int = 32,
    latent_w: int = 32,
    vae_scale: int = 32,
    cond_dim: int = 64,
    max_cond_len: int = 16,
    fp16: bool = True,
    refittable: bool = False,
    lib_path: Path | str = "/opt/awzeal/out-bonsai/libawzeal_sana.so",
) -> dict[str, Any]:
    """Build a real GPU-compiled TRT 10.13 sm_120 self-test AWSA bundle via `libawzeal_sana.so`
    (zero Python `tensorrt` wheel required)."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", "/opt/awzeal/trtlibs/tensorrt_libs"))
    for so_name in ("libnvinfer_builder_resource.so.10.13.3", "libnvinfer.so.10"):
        so_p = trt_dir / so_name
        if so_p.is_file():
            try:
                ctypes.CDLL(str(so_p), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass
    lib = ctypes.CDLL(str(lib_path))
    lib.awzeal_sana_build_selftest_plan.argtypes = [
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
    lib.awzeal_sana_build_selftest_plan.restype = ctypes.c_int
    out_p = Path(out_plan)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rc = lib.awzeal_sana_build_selftest_plan(
        str(out_p).encode("utf-8"),
        int(latent_channels),
        int(latent_h),
        int(latent_w),
        int(vae_scale),
        int(cond_dim),
        int(max_cond_len),
        1 if fp16 else 0,
        1 if refittable else 0,
    )
    if rc != 0:
        raise RuntimeError(f"awzeal_sana_build_selftest_plan failed (rc={rc})")
    hdr = read_awsa_header(out_p)
    return {
        "ok": True,
        "out_plan": str(out_p),
        "refittable": bool(refittable),
        "img_w": int(hdr["latent_w"] * hdr["vae_scale"]),
        "img_h": int(hdr["latent_h"] * hdr["vae_scale"]),
        "total_bytes": out_p.stat().st_size,
    }


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def pack_awsa_bundle(
    out_plan: Path,
    dit_bytes: bytes,
    dcae_bytes: bytes,
    *,
    text_enc_bytes: bytes = b"",
    latent_channels: int = 32,
    latent_h: int = 32,
    latent_w: int = 32,
    vae_scale: int = 32,
    cond_dim: int = 2304,
    max_cond_len: int = 300,
    sigma_data: float = 0.5,
    vae_scaling_factor: float = 0.41407,
) -> dict[str, Any]:
    if not dit_bytes or not dcae_bytes:
        raise ValueError("dit_bytes and dcae_bytes must be non-empty")

    cur = AWSA_HEADER_SIZE
    text_off = 0
    text_sz = len(text_enc_bytes)
    if text_sz > 0:
        cur = _align128(cur)
        text_off = cur
        cur += text_sz

    cur = _align128(cur)
    dit_off = cur
    dit_sz = len(dit_bytes)
    cur += dit_sz

    cur = _align128(cur)
    dcae_off = cur
    dcae_sz = len(dcae_bytes)
    cur += dcae_sz

    hdr = struct.pack(
        AWSA_HEADER_FMT,
        AWSA_MAGIC,
        AWSA_VERSION,
        text_off, text_sz,
        dit_off, dit_sz,
        dcae_off, dcae_sz,
        int(latent_channels),
        int(latent_h),
        int(latent_w),
        int(vae_scale),
        int(cond_dim),
        int(max_cond_len),
        float(sigma_data),
        float(vae_scaling_factor),
        b"\x00" * 40,
    )
    assert len(hdr) == AWSA_HEADER_SIZE

    out_plan = Path(out_plan)
    out_plan.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_plan.with_suffix(out_plan.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWSA_HEADER_SIZE
        for off, blob in ((text_off, text_enc_bytes), (dit_off, dit_bytes), (dcae_off, dcae_bytes)):
            if not blob:
                continue
            if off > pos:
                fp.write(b"\x00" * (off - pos))
                pos = off
            fp.write(blob)
            pos += len(blob)
    os.replace(tmp, out_plan)

    return {
        "ok": True,
        "out_plan": str(out_plan),
        "img_w": int(latent_w * vae_scale),
        "img_h": int(latent_h * vae_scale),
        "latent_shape": [1, int(latent_channels), int(latent_h), int(latent_w)],
        "cond_dim": int(cond_dim),
        "max_cond_len": int(max_cond_len),
        "text_enc_bytes": text_sz,
        "dit_bytes": dit_sz,
        "dcae_bytes": dcae_sz,
        "total_bytes": out_plan.stat().st_size,
    }


def read_awsa_header(plan_path: Path | str) -> dict[str, Any]:
    data = Path(plan_path).read_bytes()[:AWSA_HEADER_SIZE]
    if len(data) < AWSA_HEADER_SIZE:
        raise ValueError(f"AWSA file too short: {len(data)} bytes")
    fields = struct.unpack(AWSA_HEADER_FMT, data)
    return {
        "magic": fields[0],
        "version": fields[1],
        "text_enc_offset": fields[2],
        "text_enc_size": fields[3],
        "dit_offset": fields[4],
        "dit_size": fields[5],
        "dcae_offset": fields[6],
        "dcae_size": fields[7],
        "latent_channels": fields[8],
        "latent_h": fields[9],
        "latent_w": fields[10],
        "vae_scale": fields[11],
        "cond_dim": fields[12],
        "max_cond_len": fields[13],
        "sigma_data": fields[14],
        "vae_scaling_factor": fields[15],
    }


def _build_self_test_trt_engines(
    *,
    latent_channels: int = 32,
    latent_h: int = 32,
    latent_w: int = 32,
    vae_scale: int = 32,
    cond_dim: int = 64,
    max_cond_len: int = 16,
    fp16: bool = True,
    refittable: bool = False,
) -> tuple[bytes, bytes, bytes]:
    """Compile 3 real TensorRT 10.13 GPU engines (text_enc, dit_step, dcae_dec)
    using TensorRT's native INetworkDefinition API (zero PyTorch required)."""
    import numpy as np
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    rng = np.random.default_rng(20261203)

    def _compile_net(build_fn, *, make_refittable: bool = False) -> bytes:
        builder = trt.Builder(logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 256 << 20)
        if fp16 and builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        if make_refittable:
            config.set_flag(trt.BuilderFlag.REFIT)
        build_fn(builder, network, config)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError("TensorRT build_serialized_network returned None")
        return bytes(plan)

    # 1. text_enc: input_ids [1, L] (INT32) -> cond [1, L, cond_dim] (FLOAT)
    def _build_text_enc(builder, network, config):
        inp = network.add_input("input_ids", trt.int32, (1, -1))
        profile = builder.create_optimization_profile()
        profile.set_shape("input_ids", (1, 1), (1, max(1, max_cond_len // 2)), (1, max_cond_len))
        config.add_optimization_profile(profile)

        cast = network.add_cast(inp, trt.float32)
        scale_w = np.array([[[0.01]]], dtype=np.float32)
        c_scale = network.add_constant((1, 1, 1), trt.Weights(scale_w))
        shuf = network.add_shuffle(cast.get_output(0))
        shuf.reshape_dims = trt.Dims((1, -1, 1))
        mul = network.add_elementwise(shuf.get_output(0), c_scale.get_output(0), trt.ElementWiseOperation.PROD)

        proj_w = rng.normal(0.0, 0.05, size=(1, 1, cond_dim)).astype(np.float32)
        c_proj = network.add_constant((1, 1, cond_dim), trt.Weights(proj_w))
        out_mul = network.add_elementwise(mul.get_output(0), c_proj.get_output(0), trt.ElementWiseOperation.PROD)
        act = network.add_activation(out_mul.get_output(0), trt.ActivationType.TANH)
        out = act.get_output(0)
        out.name = "cond"
        network.mark_output(out)

    # 2. dit_step: x [1, C, H, W], t [1], cond [1, L, D], cfg [1] -> pred [1, C, H, W]
    def _build_dit(builder, network, config):
        x = network.add_input("x", trt.float32, (1, latent_channels, latent_h, latent_w))
        t = network.add_input("t", trt.float32, (1,))
        cond = network.add_input("cond", trt.float32, (1, -1, cond_dim))
        cfg = network.add_input("cfg", trt.float32, (1,))

        profile = builder.create_optimization_profile()
        profile.set_shape("cond", (1, 1, cond_dim), (1, max(1, max_cond_len // 2), cond_dim), (1, max_cond_len, cond_dim))
        config.add_optimization_profile(profile)

        # 3x3 Conv2d on latent (simulates Linear DiT spatial mixing)
        conv_w = rng.normal(0.0, 0.04, size=(latent_channels, latent_channels, 3, 3)).astype(np.float32)
        conv_b = np.zeros((latent_channels,), dtype=np.float32)
        w_conv = trt.Weights(conv_w)
        b_conv = trt.Weights(conv_b)
        conv = network.add_convolution_nd(x, latent_channels, (3, 3), w_conv, b_conv)
        conv.padding_nd = (1, 1)
        conv.name = "dit.conv"
        if hasattr(network, "set_weights_name"):
            network.set_weights_name(w_conv, "dit.conv.weight")
            network.set_weights_name(b_conv, "dit.conv.bias")

        # Pool cond over sequence [1, L, D] -> [1, 1, D] -> project to [1, C, 1, 1]
        red = network.add_reduce(cond, trt.ReduceOperation.AVG, 1 << 1, keep_dims=False)  # [1, D]
        cproj_w = rng.normal(0.0, 0.05, size=(cond_dim, latent_channels)).astype(np.float32)
        w_cproj = trt.Weights(cproj_w)
        cproj_c = network.add_constant((cond_dim, latent_channels), w_cproj)
        cproj_c.name = "dit.cproj"
        if hasattr(network, "set_weights_name"):
            network.set_weights_name(w_cproj, "dit.cproj.weight")
        mm = network.add_matrix_multiply(
            red.get_output(0), trt.MatrixOperation.NONE,
            cproj_c.get_output(0), trt.MatrixOperation.NONE,
        )  # [1, C]
        mm_4d = network.add_shuffle(mm.get_output(0))
        mm_4d.reshape_dims = trt.Dims((1, latent_channels, 1, 1))

        # Modulate by t and cfg: scale = 0.1 * t * (0.1 * cfg)
        t_4d = network.add_shuffle(t)
        t_4d.reshape_dims = trt.Dims((1, 1, 1, 1))
        cfg_4d = network.add_shuffle(cfg)
        cfg_4d.reshape_dims = trt.Dims((1, 1, 1, 1))
        t_cfg = network.add_elementwise(t_4d.get_output(0), cfg_4d.get_output(0), trt.ElementWiseOperation.PROD)
        c_gain = network.add_constant((1, 1, 1, 1), trt.Weights(np.array([[[[0.05]]]], dtype=np.float32)))
        mod = network.add_elementwise(t_cfg.get_output(0), c_gain.get_output(0), trt.ElementWiseOperation.PROD)

        cond_mod = network.add_elementwise(mm_4d.get_output(0), mod.get_output(0), trt.ElementWiseOperation.PROD)
        summed = network.add_elementwise(conv.get_output(0), cond_mod.get_output(0), trt.ElementWiseOperation.SUM)
        act = network.add_activation(summed.get_output(0), trt.ActivationType.TANH)
        out = act.get_output(0)
        out.name = "pred"
        network.mark_output(out)

    # 3. dcae_dec: latent [1, C, H, W] -> rgb [1, 3, H*S, W*S] in [-1, 1]
    def _build_dcae(builder, network, config):
        lat = network.add_input("latent", trt.float32, (1, latent_channels, latent_h, latent_w))
        # 3x3 Conv C -> 3
        conv_w = rng.normal(0.0, 0.15, size=(3, latent_channels, 3, 3)).astype(np.float32)
        conv_b = np.array([0.05, -0.02, 0.08], dtype=np.float32)
        conv = network.add_convolution_nd(lat, 3, (3, 3), trt.Weights(conv_w), trt.Weights(conv_b))
        conv.padding_nd = (1, 1)

        # Upsample 32x (DC-AE spatial ratio) -> [1, 3, H*S, W*S]
        resize = network.add_resize(conv.get_output(0))
        resize.resize_mode = trt.InterpolationMode.LINEAR
        resize.shape = (1, 3, latent_h * vae_scale, latent_w * vae_scale)

        act = network.add_activation(resize.get_output(0), trt.ActivationType.TANH)
        out = act.get_output(0)
        out.name = "rgb"
        network.mark_output(out)

    text_plan = _compile_net(_build_text_enc)
    dit_plan = _compile_net(_build_dit, make_refittable=refittable)
    dcae_plan = _compile_net(_build_dcae)
    return text_plan, dit_plan, dcae_plan


def _onnx_to_trt_plan(
    onnx_path: Path,
    fp16: bool = True,
    dynamic_shapes: dict[str, tuple] | None = None,
    refittable: bool = False,
) -> bytes:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as fp:
        if not parser.parse(fp.read()):
            errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError(f"ONNX parse failed for {onnx_path}: {errs}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    if refittable:
        config.set_flag(trt.BuilderFlag.REFIT)
    if dynamic_shapes:
        profile = builder.create_optimization_profile()
        for name, (mn, opt, mx) in dynamic_shapes.items():
            profile.set_shape(name, mn, opt, mx)
        config.add_optimization_profile(profile)

    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError(f"TRT build failed for {onnx_path}")
    return bytes(plan)


def export_diffusers_sana_sprint(
    model_dir: str,
    out_plan: Path,
    *,
    latent_h: int = 32,
    latent_w: int = 32,
    max_cond_len: int = 300,
    fp16: bool = True,
    refittable: bool = False,
) -> dict[str, Any]:
    """Export real `Sana_Sprint_0.6B_1024px_diffusers` transformer + DC-AE decoder to AWSA TRT bundle."""
    import torch
    from diffusers import SanaSprintPipeline

    pipe = SanaSprintPipeline.from_pretrained(model_dir, torch_dtype=torch.float16)
    pipe.to("cuda")
    transformer = pipe.transformer.eval()
    vae = pipe.vae.eval()

    cond_dim = int(getattr(transformer.config, "caption_channels", 2304))
    latent_ch = int(getattr(transformer.config, "in_channels", 32))
    vae_scale = int(getattr(pipe, "vae_scale_factor", 32))
    vae_scaling_factor = float(getattr(vae.config, "scaling_factor", 0.41407))

    class _DitWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x, t, cond):
            return self.m(hidden_states=x, timestep=t, encoder_hidden_states=cond, return_dict=False)[0]

    class _DcaeWrapper(torch.nn.Module):
        def __init__(self, v):
            super().__init__()
            self.v = v

        def forward(self, latent):
            return self.v.decode(latent, return_dict=False)[0]

    with tempfile.TemporaryDirectory(prefix="awzeal_sana_onnx_") as td:
        tdp = Path(td)
        dit_onnx = tdp / "dit_step.onnx"
        dcae_onnx = tdp / "dcae_dec.onnx"

        x_dummy = torch.randn(1, latent_ch, latent_h, latent_w, device="cuda", dtype=torch.float16)
        t_dummy = torch.tensor([1.5707963], device="cuda", dtype=torch.float16)
        c_dummy = torch.randn(1, 32, cond_dim, device="cuda", dtype=torch.float16)

        with torch.no_grad():
            torch.onnx.export(
                _DitWrapper(transformer),
                (x_dummy, t_dummy, c_dummy),
                str(dit_onnx),
                input_names=["x", "t", "cond"],
                output_names=["pred"],
                dynamic_axes={"cond": {1: "seq"}},
                opset_version=17,
            )
            torch.onnx.export(
                _DcaeWrapper(vae),
                (x_dummy,),
                str(dcae_onnx),
                input_names=["latent"],
                output_names=["rgb"],
                opset_version=17,
            )

        dit_plan = _onnx_to_trt_plan(
            dit_onnx,
            fp16=fp16,
            dynamic_shapes={"cond": ((1, 1, cond_dim), (1, 64, cond_dim), (1, max_cond_len, cond_dim))},
            refittable=refittable,
        )
        dcae_plan = _onnx_to_trt_plan(dcae_onnx, fp16=fp16)

    return pack_awsa_bundle(
        out_plan,
        dit_plan,
        dcae_plan,
        latent_channels=latent_ch,
        latent_h=latent_h,
        latent_w=latent_w,
        vae_scale=vae_scale,
        cond_dim=cond_dim,
        max_cond_len=max_cond_len,
        sigma_data=0.5,
        vae_scaling_factor=vae_scaling_factor,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Export SANA-Sprint 0.6B or TRT self-test bundle to AWSA .plan")
    ap.add_argument("--model-dir", default="Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers")
    ap.add_argument("--out", required=True, help="Output AWSA .plan path")
    ap.add_argument("--self-test-bundle", action="store_true", help="Compile a real GPU TRT 10.13 3-engine AWSA bundle without HF download")
    ap.add_argument("--latent-h", type=int, default=32)
    ap.add_argument("--latent-w", type=int, default=32)
    ap.add_argument("--vae-scale", type=int, default=32)
    ap.add_argument("--cond-dim", type=int, default=64)
    ap.add_argument("--max-cond-len", type=int, default=16)
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--refittable", action="store_true", help="Set TRT BuilderFlag.REFIT on dit_step engine for runtime AWLR LoRA refit")
    args = ap.parse_args()

    out_plan = Path(args.out)
    if args.self_test_bundle:
        try:
            text_plan, dit_plan, dcae_plan = _build_self_test_trt_engines(
                latent_channels=32,
                latent_h=args.latent_h,
                latent_w=args.latent_w,
                vae_scale=args.vae_scale,
                cond_dim=args.cond_dim,
                max_cond_len=args.max_cond_len,
                fp16=not args.no_fp16,
                refittable=args.refittable,
            )
            res = pack_awsa_bundle(
                out_plan,
                dit_plan,
                dcae_plan,
                text_enc_bytes=text_plan,
                latent_channels=32,
                latent_h=args.latent_h,
                latent_w=args.latent_w,
                vae_scale=args.vae_scale,
                cond_dim=args.cond_dim,
                max_cond_len=args.max_cond_len,
            )
        except ModuleNotFoundError:
            res = build_selftest_plan_native(
                out_plan,
                latent_channels=32,
                latent_h=args.latent_h,
                latent_w=args.latent_w,
                vae_scale=args.vae_scale,
                cond_dim=args.cond_dim,
                max_cond_len=args.max_cond_len,
                fp16=not args.no_fp16,
                refittable=args.refittable,
            )
    else:
        res = export_diffusers_sana_sprint(
            args.model_dir,
            out_plan,
            latent_h=args.latent_h,
            latent_w=args.latent_w,
            max_cond_len=args.max_cond_len,
            fp16=not args.no_fp16,
            refittable=args.refittable,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
