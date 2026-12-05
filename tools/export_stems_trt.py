#!/usr/bin/env python3
"""export_stems_trt.py — Pack or build Plane-1 `"AWST"` v1 TensorRT 10.13 `.plan`
bundles for 4-Stem Audio Separation (`sep_net`) + 48 kHz Foley/SFX (`sfx_dit` + `sfx_vae`).

AWST v1 Header (128 bytes, little-endian):
    uint32 magic             = 0x54535741 ("AWST")
    uint32 version           = 1
    uint64 sep_net_offset,   sep_net_size    (Engine 0: 4-stem separator)
    uint64 sfx_dit_offset,   sfx_dit_size    (Engine 1: Rectified-Flow SFX DiT)
    uint64 sfx_vae_offset,   sfx_vae_size    (Engine 2: 48 kHz Stereo SFX VAE)
    uint32 sample_rate       (48000)
    uint32 audio_channels    (2)
    uint32 num_stems         (4: vocals, drums, bass, other)
    uint32 sep_chunk_samples (e.g. 48000)
    uint32 sfx_latent_ch     (e.g. 64 / 16 selftest)
    uint32 sfx_latent_rate   (e.g. 25 Hz -> hop=1920)
    uint32 sfx_max_frames    (e.g. 250)
    uint32 sfx_cond_dim      (e.g. 512 / 64 selftest)
    uint32 sfx_max_cond_len  (e.g. 64)
    uint32 sfx_default_steps (e.g. 8)
    uint8  reserved[32]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any

AWST_MAGIC = 0x54535741  # "AWST" little-endian
AWST_VERSION = 1
AWST_HEADER_SIZE = 128
AWST_HEADER_FMT = "<IIQQQQQQIIIIIIIIII32s"
assert struct.calcsize(AWST_HEADER_FMT) == AWST_HEADER_SIZE

DEFAULT_STEMS_LIB = "/opt/awzeal/out-bonsai/libawzeal_stems.so"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"
DEFAULT_SELFTEST_OUT = "/opt/awzeal/out-bonsai/stems-selftest-sm120.plan"


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def pack_awst_bundle(
    out_path: str | Path,
    *,
    sep_net_bytes: bytes,
    sfx_dit_bytes: bytes,
    sfx_vae_bytes: bytes,
    sample_rate: int = 48000,
    audio_channels: int = 2,
    num_stems: int = 4,
    sep_chunk_samples: int = 48000,
    sfx_latent_ch: int = 64,
    sfx_latent_rate: int = 25,
    sfx_max_frames: int = 250,
    sfx_cond_dim: int = 512,
    sfx_max_cond_len: int = 64,
    sfx_default_steps: int = 8,
) -> dict[str, Any]:
    """Pack 3 serialized TensorRT engines into a single 128-byte aligned AWST v1 bundle."""
    if not sep_net_bytes or not sfx_dit_bytes or not sfx_vae_bytes:
        raise ValueError("sep_net_bytes, sfx_dit_bytes, and sfx_vae_bytes must all be non-empty")
    if sample_rate <= 0 or sfx_latent_rate <= 0 or (sample_rate % sfx_latent_rate) != 0:
        raise ValueError(f"sample_rate ({sample_rate}) must be divisible by sfx_latent_rate ({sfx_latent_rate})")
    if num_stems != 4:
        raise ValueError(f"AWST v1 requires num_stems == 4, got {num_stems}")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cur = AWST_HEADER_SIZE
    sep_off = _align128(cur)
    cur = sep_off + len(sep_net_bytes)
    dit_off = _align128(cur)
    cur = dit_off + len(sfx_dit_bytes)
    vae_off = _align128(cur)
    total_sz = vae_off + len(sfx_vae_bytes)

    hdr = struct.pack(
        AWST_HEADER_FMT,
        AWST_MAGIC,
        AWST_VERSION,
        sep_off,
        len(sep_net_bytes),
        dit_off,
        len(sfx_dit_bytes),
        vae_off,
        len(sfx_vae_bytes),
        int(sample_rate),
        int(audio_channels),
        int(num_stems),
        int(sep_chunk_samples),
        int(sfx_latent_ch),
        int(sfx_latent_rate),
        int(sfx_max_frames),
        int(sfx_cond_dim),
        int(sfx_max_cond_len),
        int(sfx_default_steps),
        b"\x00" * 32,
    )
    assert len(hdr) == AWST_HEADER_SIZE

    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp_p, "wb") as fp:
        fp.write(hdr)
        pos = AWST_HEADER_SIZE
        for off, blob in (
            (sep_off, sep_net_bytes),
            (dit_off, sfx_dit_bytes),
            (vae_off, sfx_vae_bytes),
        ):
            if off > pos:
                fp.write(b"\x00" * (off - pos))
                pos = off
            fp.write(blob)
            pos += len(blob)
    os.replace(tmp_p, out_p)

    return {
        "ok": True,
        "path": str(out_p),
        "total_bytes": total_sz,
        "sep_net_offset": sep_off,
        "sep_net_size": len(sep_net_bytes),
        "sfx_dit_offset": dit_off,
        "sfx_dit_size": len(sfx_dit_bytes),
        "sfx_vae_offset": vae_off,
        "sfx_vae_size": len(sfx_vae_bytes),
    }


def read_awst_header(path: str | Path) -> dict[str, Any]:
    """Parse and validate the 128-byte AWST v1 header."""
    p = Path(path)
    with open(p, "rb") as fp:
        raw = fp.read(AWST_HEADER_SIZE)
    if len(raw) < AWST_HEADER_SIZE:
        raise ValueError(f"AWST bundle too short ({len(raw)} bytes): {p}")

    (
        magic,
        version,
        sep_off,
        sep_sz,
        dit_off,
        dit_sz,
        vae_off,
        vae_sz,
        sample_rate,
        audio_channels,
        num_stems,
        sep_chunk_samples,
        sfx_latent_ch,
        sfx_latent_rate,
        sfx_max_frames,
        sfx_cond_dim,
        sfx_max_cond_len,
        sfx_default_steps,
        _reserved,
    ) = struct.unpack(AWST_HEADER_FMT, raw)

    if magic != AWST_MAGIC or version != AWST_VERSION:
        raise ValueError(f"Invalid AWST header (magic=0x{magic:08x}, version={version}) in {p}")

    return {
        "magic": int(magic),
        "version": int(version),
        "sep_net_offset": int(sep_off),
        "sep_net_size": int(sep_sz),
        "sfx_dit_offset": int(dit_off),
        "sfx_dit_size": int(dit_sz),
        "sfx_vae_offset": int(vae_off),
        "sfx_vae_size": int(vae_sz),
        "sample_rate": int(sample_rate),
        "audio_channels": int(audio_channels),
        "num_stems": int(num_stems),
        "sep_chunk_samples": int(sep_chunk_samples),
        "sfx_latent_ch": int(sfx_latent_ch),
        "sfx_latent_rate": int(sfx_latent_rate),
        "sfx_max_frames": int(sfx_max_frames),
        "sfx_cond_dim": int(sfx_cond_dim),
        "sfx_max_cond_len": int(sfx_max_cond_len),
        "sfx_default_steps": int(sfx_default_steps),
        "hop_samples": int(sample_rate // sfx_latent_rate) if sfx_latent_rate > 0 else 0,
        "file_size": p.stat().st_size,
    }


def _preload_trt_libs() -> None:
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    for name in ("libnvinfer.so.10", "libnvinfer_builder_resource.so.10"):
        lib_p = trt_dir / name
        if lib_p.is_file():
            try:
                ctypes.CDLL(str(lib_p), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


def build_selftest_plan(
    out_path: str | Path = DEFAULT_SELFTEST_OUT,
    *,
    lib_path: str | Path = DEFAULT_STEMS_LIB,
    sample_rate: int = 48000,
    audio_channels: int = 2,
    sep_chunk_samples: int = 24000,
    sfx_latent_ch: int = 16,
    sfx_latent_rate: int = 25,
    sfx_max_frames: int = 50,
    sfx_cond_dim: int = 64,
    sfx_max_cond_len: int = 32,
    fp16: bool = True,
) -> dict[str, Any]:
    """Build a real GPU-compiled TensorRT 10.13 sm_120 AWST v1 self-test bundle (<120 MiB VRAM)."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lib_p = Path(lib_path)
    if not lib_p.is_file():
        raise FileNotFoundError(f"libawzeal_stems.so not found: {lib_p}")

    _preload_trt_libs()
    lib = ctypes.CDLL(str(lib_p))
    lib.awzeal_stems_build_selftest_plan.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.awzeal_stems_build_selftest_plan.restype = ctypes.c_int

    rc = lib.awzeal_stems_build_selftest_plan(
        str(out_p).encode("utf-8"),
        int(sample_rate),
        int(audio_channels),
        int(sep_chunk_samples),
        int(sfx_latent_ch),
        int(sfx_latent_rate),
        int(sfx_max_frames),
        int(sfx_cond_dim),
        int(sfx_max_cond_len),
        1 if fp16 else 0,
    )
    if rc != 0:
        raise RuntimeError(f"awzeal_stems_build_selftest_plan failed (rc={rc})")

    hdr = read_awst_header(out_p)
    return {"ok": True, "path": str(out_p), "header": hdr}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build or pack Plane-1 AWST v1 TensorRT 10.13 4-Stem + 48kHz SFX bundles."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("selftest", help="Build a live GPU TRT 10.13 sm_120 self-test AWST bundle")
    p_st.add_argument("--out", default=DEFAULT_SELFTEST_OUT)
    p_st.add_argument("--lib", default=DEFAULT_STEMS_LIB)
    p_st.add_argument("--sample-rate", type=int, default=48000)
    p_st.add_argument("--audio-channels", type=int, default=2)
    p_st.add_argument("--sep-chunk-samples", type=int, default=24000)
    p_st.add_argument("--sfx-latent-ch", type=int, default=16)
    p_st.add_argument("--sfx-latent-rate", type=int, default=25)
    p_st.add_argument("--sfx-max-frames", type=int, default=50)
    p_st.add_argument("--sfx-cond-dim", type=int, default=64)
    p_st.add_argument("--sfx-max-cond-len", type=int, default=32)
    p_st.add_argument("--no-fp16", action="store_true")

    p_pk = sub.add_parser("pack", help="Pack pre-built sep_net, sfx_dit, sfx_vae .plan files into AWST v1")
    p_pk.add_argument("--sep-net", required=True)
    p_pk.add_argument("--sfx-dit", required=True)
    p_pk.add_argument("--sfx-vae", required=True)
    p_pk.add_argument("--out", required=True)
    p_pk.add_argument("--sample-rate", type=int, default=48000)
    p_pk.add_argument("--audio-channels", type=int, default=2)
    p_pk.add_argument("--sep-chunk-samples", type=int, default=48000)
    p_pk.add_argument("--sfx-latent-ch", type=int, default=64)
    p_pk.add_argument("--sfx-latent-rate", type=int, default=25)
    p_pk.add_argument("--sfx-max-frames", type=int, default=250)
    p_pk.add_argument("--sfx-cond-dim", type=int, default=512)
    p_pk.add_argument("--sfx-max-cond-len", type=int, default=64)
    p_pk.add_argument("--sfx-default-steps", type=int, default=8)

    p_in = sub.add_parser("inspect", help="Inspect an AWST v1 bundle header")
    p_in.add_argument("plan")

    args = parser.parse_args(argv)
    if args.cmd == "selftest":
        res = build_selftest_plan(
            args.out,
            lib_path=args.lib,
            sample_rate=args.sample_rate,
            audio_channels=args.audio_channels,
            sep_chunk_samples=args.sep_chunk_samples,
            sfx_latent_ch=args.sfx_latent_ch,
            sfx_latent_rate=args.sfx_latent_rate,
            sfx_max_frames=args.sfx_max_frames,
            sfx_cond_dim=args.sfx_cond_dim,
            sfx_max_cond_len=args.sfx_max_cond_len,
            fp16=not args.no_fp16,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "pack":
        res = pack_awst_bundle(
            args.out,
            sep_net_bytes=Path(args.sep_net).read_bytes(),
            sfx_dit_bytes=Path(args.sfx_dit).read_bytes(),
            sfx_vae_bytes=Path(args.sfx_vae).read_bytes(),
            sample_rate=args.sample_rate,
            audio_channels=args.audio_channels,
            sep_chunk_samples=args.sep_chunk_samples,
            sfx_latent_ch=args.sfx_latent_ch,
            sfx_latent_rate=args.sfx_latent_rate,
            sfx_max_frames=args.sfx_max_frames,
            sfx_cond_dim=args.sfx_cond_dim,
            sfx_max_cond_len=args.sfx_max_cond_len,
            sfx_default_steps=args.sfx_default_steps,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "inspect":
        print(json.dumps(read_awst_header(args.plan), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
