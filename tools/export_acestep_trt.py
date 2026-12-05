#!/usr/bin/env python3
"""export_acestep_trt.py — Export ACE-Step-1.5 (`acestep-v15-turbo` + `AutoencoderOobleck`
VAE + `Qwen3-Embedding-0.6B` + optional `acestep-5Hz-lm-1.7B`) or a real GPU-compiled
TensorRT 10.13 `sm_120` self-test bundle into a single 128-byte-aligned `"AWAC"` v1
`.plan` bundle loaded via POSIX mmap by `libawzeal_acestep.so`.

AWAC v1 Header (128 bytes, little-endian):
    uint32 magic             = 0x43415741 ("AWAC")
    uint32 version           = 1
    uint64 text_enc_offset, text_enc_size   (Engine 0: optional Qwen3-Embedding-0.6B)
    uint64 lm_5hz_offset,   lm_5hz_size     (Engine 1: optional 5Hz semantic LM)
    uint64 dit_offset,      dit_size        (Engine 2: 8-step turbo Rectified-Flow DiT)
    uint64 vae_offset,      vae_size        (Engine 3: AutoencoderOobleck 48kHz stereo VAE)
    uint32 latent_channels   (64)
    uint32 latent_rate_hz    (25 = 48000 / 1920)
    uint32 sample_rate       (48000)
    uint32 audio_channels    (2)
    uint32 cond_dim          (1024)
    uint32 max_frames        (750 for 30s @ 25Hz)
    uint32 default_steps     (8)
    uint32 audio_code_offset (151669)
    uint32 audio_code_count  (65535)
    uint32 max_cond_len      (256)
    uint8  reserved[16]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

AWAC_MAGIC = 0x43415741  # "AWAC" little-endian
AWAC_VERSION = 1
AWAC_HEADER_SIZE = 128
AWAC_HEADER_FMT = "<IIQQQQQQQQIIIIIIIIII16s"
assert struct.calcsize(AWAC_HEADER_FMT) == AWAC_HEADER_SIZE

AWLR_MAGIC = 0x524C5741  # "AWLR" little-endian
AWLR_VERSION = 1
AWLR_HEADER_SIZE = 64
AWLR_HEADER_FMT = "<IIIIfI32s8s"
AWLR_ENTRY_SIZE = 40
AWLR_ENTRY_FMT = "<IIIIIfQQ"
AWLR_DTYPE_FP32 = 0
AWLR_DTYPE_FP16 = 1

DEFAULT_ACESTEP_LIB = "/opt/awzeal/out-bonsai/libawzeal_acestep.so"
DEFAULT_TRT_LIB_DIR = "/opt/awzeal/trtlibs/tensorrt_libs"


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def _align16(n: int) -> int:
    return ((n + 15) // 16) * 16


def pack_awac_bundle(
    out_path: Path | str,
    dit_engine_bytes: bytes,
    vae_engine_bytes: bytes,
    *,
    text_enc_bytes: bytes = b"",
    lm_5hz_bytes: bytes = b"",
    latent_channels: int = 64,
    latent_rate_hz: int = 25,
    sample_rate: int = 48000,
    audio_channels: int = 2,
    cond_dim: int = 1024,
    max_frames: int = 750,
    default_steps: int = 8,
    audio_code_offset: int = 151669,
    audio_code_count: int = 65535,
    max_cond_len: int = 256,
) -> dict[str, Any]:
    """Pack TensorRT engine blobs into a single 128-byte-aligned AWAC v1 `.plan` bundle."""
    if not dit_engine_bytes or not vae_engine_bytes:
        raise ValueError("dit_engine_bytes and vae_engine_bytes must be non-empty")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    cur = AWAC_HEADER_SIZE
    text_off = 0
    if text_enc_bytes:
        text_off = _align128(cur)
        cur = text_off + len(text_enc_bytes)

    lm_off = 0
    if lm_5hz_bytes:
        lm_off = _align128(cur)
        cur = lm_off + len(lm_5hz_bytes)

    dit_off = _align128(cur)
    cur = dit_off + len(dit_engine_bytes)

    vae_off = _align128(cur)
    total_size = vae_off + len(vae_engine_bytes)

    hdr = struct.pack(
        AWAC_HEADER_FMT,
        AWAC_MAGIC,
        AWAC_VERSION,
        text_off,
        len(text_enc_bytes),
        lm_off,
        len(lm_5hz_bytes),
        dit_off,
        len(dit_engine_bytes),
        vae_off,
        len(vae_engine_bytes),
        int(latent_channels),
        int(latent_rate_hz),
        int(sample_rate),
        int(audio_channels),
        int(cond_dim),
        int(max_frames),
        int(default_steps),
        int(audio_code_offset),
        int(audio_code_count),
        int(max_cond_len),
        b"\x00" * 16,
    )
    assert len(hdr) == AWAC_HEADER_SIZE

    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWAC_HEADER_SIZE
        for off, blob in (
            (text_off, text_enc_bytes),
            (lm_off, lm_5hz_bytes),
            (dit_off, dit_engine_bytes),
            (vae_off, vae_engine_bytes),
        ):
            if not blob:
                continue
            if off > pos:
                fp.write(b"\x00" * (off - pos))
                pos = off
            fp.write(blob)
            pos += len(blob)
    os.replace(tmp, out_p)

    return {
        "path": str(out_p),
        "total_bytes": total_size,
        "text_enc_offset": text_off,
        "text_enc_size": len(text_enc_bytes),
        "lm_5hz_offset": lm_off,
        "lm_5hz_size": len(lm_5hz_bytes),
        "dit_offset": dit_off,
        "dit_size": len(dit_engine_bytes),
        "vae_offset": vae_off,
        "vae_size": len(vae_engine_bytes),
        "latent_channels": int(latent_channels),
        "latent_rate_hz": int(latent_rate_hz),
        "sample_rate": int(sample_rate),
        "audio_channels": int(audio_channels),
        "cond_dim": int(cond_dim),
        "max_frames": int(max_frames),
        "default_steps": int(default_steps),
        "audio_code_offset": int(audio_code_offset),
        "audio_code_count": int(audio_code_count),
        "max_cond_len": int(max_cond_len),
    }


def read_awac_header(plan_path: Path | str) -> dict[str, Any]:
    """Read and validate a 128-byte AWAC v1 header."""
    p = Path(plan_path)
    with open(p, "rb") as fp:
        raw = fp.read(AWAC_HEADER_SIZE)
    if len(raw) < AWAC_HEADER_SIZE:
        raise ValueError(f"AWAC file too short ({len(raw)} bytes): {p}")
    fields = struct.unpack(AWAC_HEADER_FMT, raw)
    magic, version = fields[0], fields[1]
    if magic != AWAC_MAGIC or version != AWAC_VERSION:
        raise ValueError(f"Invalid AWAC header: magic=0x{magic:08x}, version={version}")
    return {
        "magic": magic,
        "version": version,
        "text_enc_offset": fields[2],
        "text_enc_size": fields[3],
        "lm_5hz_offset": fields[4],
        "lm_5hz_size": fields[5],
        "dit_offset": fields[6],
        "dit_size": fields[7],
        "vae_offset": fields[8],
        "vae_size": fields[9],
        "latent_channels": fields[10],
        "latent_rate_hz": fields[11],
        "sample_rate": fields[12],
        "audio_channels": fields[13],
        "cond_dim": fields[14],
        "max_frames": fields[15],
        "default_steps": fields[16],
        "audio_code_offset": fields[17],
        "audio_code_count": fields[18],
        "max_cond_len": fields[19],
        "file_bytes": p.stat().st_size,
    }


def pack_awlora(
    out_path: Path | str,
    entries: list[dict[str, Any]],
    *,
    name: str = "",
    default_rank: int = 0,
    default_alpha: float = 1.0,
    flags: int = 0,
) -> dict[str, Any]:
    """Pack low-rank (A, B) or dense delta entries into an AWLR v1 `.awlora` file."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if not name:
        name = out_p.stem

    prepared: list[dict[str, Any]] = []
    inferred_rank = int(default_rank)
    for idx, ent in enumerate(entries):
        wname = str(ent.get("name") or "").strip()
        if not wname:
            raise ValueError(f"Entry {idx} missing name")
        wname_b = wname.encode("utf-8")
        if "A" in ent and ent["A"] is not None and "B" in ent and ent["B"] is not None:
            A = np.asarray(ent["A"], dtype=np.float32)
            B = np.asarray(ent["B"], dtype=np.float32)
            rank, cols = int(A.shape[0]), int(A.shape[1])
            rows = int(B.shape[0])
            dtype_code = AWLR_DTYPE_FP16 if str(ent.get("dtype", "")).lower() in ("fp16", "float16") else AWLR_DTYPE_FP32
            np_dt = np.dtype("<f2") if dtype_code == AWLR_DTYPE_FP16 else np.dtype("<f4")
            blob = np.ascontiguousarray(A, dtype=np_dt).tobytes() + np.ascontiguousarray(B, dtype=np_dt).tobytes()
            if inferred_rank == 0:
                inferred_rank = rank
        else:
            D = np.asarray(ent["delta"], dtype=np.float32)
            if D.ndim == 2:
                rows, cols = int(D.shape[0]), int(D.shape[1])
            else:
                rows = int(ent.get("rows", 1))
                cols = int(ent.get("cols", D.size // max(1, rows)))
            rank = 0
            dtype_code = AWLR_DTYPE_FP16 if str(ent.get("dtype", "")).lower() in ("fp16", "float16") else AWLR_DTYPE_FP32
            np_dt = np.dtype("<f2") if dtype_code == AWLR_DTYPE_FP16 else np.dtype("<f4")
            blob = np.ascontiguousarray(D.reshape(rows, cols), dtype=np_dt).tobytes()
        alpha_val = float(ent.get("alpha", default_alpha if default_alpha > 0 else 1.0))
        prepared.append({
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
        inferred_rank,
        float(default_alpha),
        int(flags),
        name_padded,
        b"\x00" * 8,
    )
    tmp = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp, "wb") as fp:
        fp.write(hdr)
        pos = AWLR_HEADER_SIZE
        for p in prepared:
            fp.write(struct.pack(
                AWLR_ENTRY_FMT,
                len(p["name_bytes"]),
                p["dtype"],
                p["rows"],
                p["cols"],
                p["rank"],
                p["alpha"],
                p["data_offset"],
                p["data_bytes"],
            ))
            fp.write(p["name_bytes"])
            pos += AWLR_ENTRY_SIZE + len(p["name_bytes"])
        for p in prepared:
            if p["data_offset"] > pos:
                fp.write(b"\x00" * (p["data_offset"] - pos))
                pos = p["data_offset"]
            fp.write(p["blob"])
            pos += p["data_bytes"]
    os.replace(tmp, out_p)
    return {"path": str(out_p), "num_entries": len(prepared), "size_bytes": out_p.stat().st_size}


def build_acestep_selftest_plan_native(
    out_path: Path | str,
    *,
    lib_path: Path | str = DEFAULT_ACESTEP_LIB,
    latent_channels: int = 16,
    latent_rate_hz: int = 25,
    sample_rate: int = 48000,
    audio_channels: int = 2,
    cond_dim: int = 64,
    max_frames: int = 100,
    max_cond_len: int = 64,
    default_steps: int = 8,
    fp16: bool = True,
    refittable: bool = True,
) -> dict[str, Any]:
    """Compile a real GPU TensorRT 10.13 sm_120 AWAC v1 selftest bundle via libawzeal_acestep.so."""
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", DEFAULT_TRT_LIB_DIR))
    nvinfer_so = trt_dir / "libnvinfer.so.10"
    if nvinfer_so.is_file():
        ctypes.CDLL(str(nvinfer_so), mode=ctypes.RTLD_GLOBAL)

    lib = ctypes.CDLL(str(lib_path))
    lib.awzeal_acestep_build_selftest_plan.argtypes = [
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
        ctypes.c_int,
    ]
    lib.awzeal_acestep_build_selftest_plan.restype = ctypes.c_int

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rc = lib.awzeal_acestep_build_selftest_plan(
        str(out_p).encode("utf-8"),
        int(latent_channels),
        int(latent_rate_hz),
        int(sample_rate),
        int(audio_channels),
        int(cond_dim),
        int(max_frames),
        int(max_cond_len),
        int(default_steps),
        1 if fp16 else 0,
        1 if refittable else 0,
    )
    if rc != 0:
        raise RuntimeError(f"awzeal_acestep_build_selftest_plan failed with rc={rc}")
    return read_awac_header(out_p)


def inspect_checkpoint_geometry(checkpoint_dir: Path | str) -> dict[str, Any]:
    """Read ACE-Step-1.5 checkpoint configs without touching GPU VRAM."""
    ckpt = Path(checkpoint_dir)
    dit_cfg = json.loads((ckpt / "acestep-v15-turbo" / "config.json").read_text())
    vae_cfg = json.loads((ckpt / "vae" / "config.json").read_text())
    txt_cfg = json.loads((ckpt / "Qwen3-Embedding-0.6B" / "config.json").read_text())
    lm_cfg = json.loads((ckpt / "acestep-5Hz-lm-1.7B" / "config.json").read_text())

    hop = 1
    for r in vae_cfg.get("downsampling_ratios", [2, 4, 4, 6, 10]):
        hop *= int(r)
    sample_rate = int(vae_cfg.get("sampling_rate", 48000))
    latent_rate_hz = sample_rate // hop

    return {
        "latent_channels": int(vae_cfg.get("decoder_input_channels", dit_cfg.get("audio_acoustic_hidden_dim", 64))),
        "latent_rate_hz": int(latent_rate_hz),
        "hop_samples": int(hop),
        "sample_rate": sample_rate,
        "audio_channels": int(vae_cfg.get("audio_channels", 2)),
        "cond_dim": int(txt_cfg.get("hidden_size", dit_cfg.get("text_hidden_dim", 1024))),
        "default_steps": 8 if dit_cfg.get("is_turbo", True) else 50,
        "dit_hidden_size": int(dit_cfg.get("hidden_size", 2048)),
        "dit_layers": int(dit_cfg.get("num_hidden_layers", 24)),
        "dit_in_channels": int(dit_cfg.get("in_channels", 192)),
        "lm_5hz_vocab_size": int(lm_cfg.get("vocab_size", 217204)),
        "audio_code_offset": int(txt_cfg.get("vocab_size", 151669)),
        "audio_code_count": int(lm_cfg.get("vocab_size", 217204)) - int(txt_cfg.get("vocab_size", 151669)),
    }


def export_acestep_turbo_onnx(
    checkpoint_dir: Path | str,
    out_plan: Path | str,
    *,
    work_dir: Path | str | None = None,
    max_frames: int = 750,
    max_cond_len: int = 256,
    fp16: bool = True,
    refittable: bool = True,
    trtexec_bin: str = "trtexec",
) -> dict[str, Any]:
    """Export real ACE-Step-1.5 (`vae`, `acestep-v15-turbo`, `Qwen3-Embedding-0.6B`) to ONNX
    and compile to a single `sm_120` TensorRT 10.13 `AWAC` v1 `.plan` bundle.

    Requires torch/diffusers/transformers + `trtexec` in the build container/venv;
    inference itself (`libawzeal_acestep.so`) has zero PyTorch dependencies.
    """
    ckpt = Path(checkpoint_dir)
    if not ckpt.is_dir():
        raise FileNotFoundError(f"Checkpoint dir not found: {ckpt}")
    geom = inspect_checkpoint_geometry(ckpt)

    wdir = Path(work_dir) if work_dir else Path(out_plan).parent / ".acestep_onnx_work"
    wdir.mkdir(parents=True, exist_ok=True)

    import torch  # noqa: PLC0415  (build-time only)
    from diffusers import AutoencoderOobleck  # noqa: PLC0415
    from transformers import AutoModel  # noqa: PLC0415

    # 1. Export AutoencoderOobleck VAE decoder -> vae_dec.onnx
    vae_onnx = wdir / "vae_dec.onnx"
    if not vae_onnx.is_file():
        vae = AutoencoderOobleck.from_pretrained(str(ckpt / "vae"), torch_dtype=torch.float32).eval()

        class _VaeDecWrapper(torch.nn.Module):
            def __init__(self, m: Any) -> None:
                super().__init__()
                self.decoder = m.decoder

            def forward(self, latent: torch.Tensor) -> torch.Tensor:
                return self.decoder(latent)

        dummy_lat = torch.randn(1, geom["latent_channels"], 25, dtype=torch.float32)
        torch.onnx.export(
            _VaeDecWrapper(vae),
            (dummy_lat,),
            str(vae_onnx),
            input_names=["latent"],
            output_names=["audio"],
            dynamic_axes={"latent": {2: "T"}, "audio": {2: "samples"}},
            opset_version=17,
        )
        del vae

    # 2. Export Qwen3-Embedding-0.6B text encoder -> text_enc.onnx
    txt_onnx = wdir / "text_enc.onnx"
    if not txt_onnx.is_file():
        txt = AutoModel.from_pretrained(str(ckpt / "Qwen3-Embedding-0.6B"), torch_dtype=torch.float32).eval()

        class _TextEncWrapper(torch.nn.Module):
            def __init__(self, m: Any) -> None:
                super().__init__()
                self.m = m

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                return self.m(input_ids=input_ids, use_cache=False).last_hidden_state

        dummy_ids = torch.ones(1, 32, dtype=torch.int64)
        torch.onnx.export(
            _TextEncWrapper(txt),
            (dummy_ids,),
            str(txt_onnx),
            input_names=["input_ids"],
            output_names=["cond"],
            dynamic_axes={"input_ids": {1: "L"}, "cond": {1: "L"}},
            opset_version=17,
        )
        del txt

    # 3. Export acestep-v15-turbo DiT step -> dit_step.onnx
    dit_onnx = wdir / "dit_step.onnx"
    if not dit_onnx.is_file():
        dit = AutoModel.from_pretrained(
            str(ckpt / "acestep-v15-turbo"), trust_remote_code=True, torch_dtype=torch.float32
        ).eval()

        class _DitStepWrapper(torch.nn.Module):
            def __init__(self, m: Any) -> None:
                super().__init__()
                self.decoder = getattr(m, "decoder", m)

            def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
                out = self.decoder(hidden_states=x.transpose(1, 2), timestep=t, encoder_hidden_states=cond)
                if isinstance(out, tuple):
                    out = out[0]
                return out.transpose(1, 2)

        dummy_x = torch.randn(1, geom["latent_channels"], 25, dtype=torch.float32)
        dummy_t = torch.tensor([0.5], dtype=torch.float32)
        dummy_c = torch.randn(1, 32, geom["cond_dim"], dtype=torch.float32)
        torch.onnx.export(
            _DitStepWrapper(dit),
            (dummy_x, dummy_t, dummy_c),
            str(dit_onnx),
            input_names=["x", "t", "cond"],
            output_names=["v_pred"],
            dynamic_axes={"x": {2: "T"}, "cond": {1: "L"}, "v_pred": {2: "T"}},
            opset_version=17,
        )
        del dit

    # 4. Compile ONNX -> TRT .plan via trtexec
    trtexec = shutil.which(trtexec_bin) or trtexec_bin

    def _run_trtexec(onnx_p: Path, eng_p: Path, shapes: list[str], allow_refit: bool) -> bytes:
        cmd = [trtexec, f"--onnx={onnx_p}", f"--saveEngine={eng_p}"]
        if fp16:
            cmd.append("--fp16")
        if allow_refit and refittable:
            cmd.append("--refit")
        cmd.extend(shapes)
        subprocess.run(cmd, check=True)
        return eng_p.read_bytes()

    opt_t = max(1, max_frames // 2)
    opt_l = max(1, max_cond_len // 2)
    text_bytes = _run_trtexec(
        txt_onnx,
        wdir / "text_enc.engine",
        [f"--minShapes=input_ids:1x1", f"--optShapes=input_ids:1x{opt_l}", f"--maxShapes=input_ids:1x{max_cond_len}"],
        allow_refit=False,
    )
    dit_bytes = _run_trtexec(
        dit_onnx,
        wdir / "dit_step.engine",
        [
            f"--minShapes=x:1x{geom['latent_channels']}x1,cond:1x1x{geom['cond_dim']}",
            f"--optShapes=x:1x{geom['latent_channels']}x{opt_t},cond:1x{opt_l}x{geom['cond_dim']}",
            f"--maxShapes=x:1x{geom['latent_channels']}x{max_frames},cond:1x{max_cond_len}x{geom['cond_dim']}",
        ],
        allow_refit=True,
    )
    vae_bytes = _run_trtexec(
        vae_onnx,
        wdir / "vae_dec.engine",
        [
            f"--minShapes=latent:1x{geom['latent_channels']}x1",
            f"--optShapes=latent:1x{geom['latent_channels']}x{opt_t}",
            f"--maxShapes=latent:1x{geom['latent_channels']}x{max_frames}",
        ],
        allow_refit=False,
    )

    return pack_awac_bundle(
        out_plan,
        dit_bytes,
        vae_bytes,
        text_enc_bytes=text_bytes,
        latent_channels=geom["latent_channels"],
        latent_rate_hz=geom["latent_rate_hz"],
        sample_rate=geom["sample_rate"],
        audio_channels=geom["audio_channels"],
        cond_dim=geom["cond_dim"],
        max_frames=max_frames,
        default_steps=geom["default_steps"],
        audio_code_offset=geom["audio_code_offset"],
        audio_code_count=geom["audio_code_count"],
        max_cond_len=max_cond_len,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export ACE-Step-1.5 to Plane-1 TensorRT 10.13 AWAC v1 .plan")
    ap.add_argument("--selftest", action="store_true", help="Build fast GPU TRT 10.13 selftest AWAC bundle")
    ap.add_argument("--checkpoint-dir", default="/var/cache/acestep/ACE-Step-1.5/checkpoints")
    ap.add_argument("--out-plan", required=True, help="Output AWAC v1 .plan path")
    ap.add_argument("--lib-path", default=DEFAULT_ACESTEP_LIB)
    ap.add_argument("--max-frames", type=int, default=750)
    ap.add_argument("--max-cond-len", type=int, default=256)
    ap.add_argument("--fp16", action="store_true", default=True)
    ap.add_argument("--no-fp16", dest="fp16", action="store_false")
    ap.add_argument("--refittable", action="store_true", default=True)
    ap.add_argument("--no-refittable", dest="refittable", action="store_false")
    ap.add_argument("--inspect-only", action="store_true", help="Print checkpoint geometry JSON and exit")
    args = ap.parse_args(argv)

    if args.inspect_only:
        print(json.dumps(inspect_checkpoint_geometry(args.checkpoint_dir), indent=2))
        return 0
    if args.selftest:
        info = build_acestep_selftest_plan_native(
            args.out_plan,
            lib_path=args.lib_path,
            max_frames=min(args.max_frames, 100),
            max_cond_len=min(args.max_cond_len, 64),
            fp16=args.fp16,
            refittable=args.refittable,
        )
        print(json.dumps(info, indent=2))
        return 0

    info = export_acestep_turbo_onnx(
        args.checkpoint_dir,
        args.out_plan,
        max_frames=args.max_frames,
        max_cond_len=args.max_cond_len,
        fp16=args.fp16,
        refittable=args.refittable,
    )
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
