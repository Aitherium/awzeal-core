#!/usr/bin/env python3
"""Turnkey Docker entrypoint for AitherCore (3B / 8B / 14B) on awzeal-core.

Resolves short model presets (`3b`, `8b`, `14b`, `3b-ptq2`, `8b-ptq2`, `14b-ptq2`)
or a custom local `.gguf` path, downloads from HuggingFace into `/models` with
SHA-256 verification, auto-detects NVIDIA CUDA vs. CPU, and execs `awzeal_serve.py`
as an OpenAI-compatible API server on `http://0.0.0.0:${PORT}/v1`.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shlex
import sys
from pathlib import Path
from typing import Dict

CATALOG: Dict[str, Dict[str, str]] = {
    "3b": {
        "repo": "Aitherium/AitherCore-3B-Hadamard-PTQ2_A32",
        "filename": "AitherCore-3B-Hadamard-Mixed.gguf",
        "sha256": "df367e4b25dd40097839ec0be6e8077c6d4a2c165440201fafe8c62aef3c9a71",
        "alias": "aithercore-3b-mixed",
        "desc": "1.77 GiB · Q8_0-Attn + H_128 PTQ2_A32 · ~103 tok/s b=1",
    },
    "3b-ptq2": {
        "repo": "Aitherium/AitherCore-3B-Hadamard-PTQ2_A32",
        "filename": "AitherCore-3B-Hadamard-PTQ2_A32.gguf",
        "sha256": "b90a25a543821a8748bd8a15696be3f21eed513aba167fbe91127bcfa889b473",
        "alias": "aithercore-3b-ptq2",
        "desc": "1.20 GiB · Pure H_128 PTQ2_A32 · ~117 tok/s b=1",
    },
    "8b": {
        "repo": "Aitherium/AitherCore-8B-Hadamard-PTQ2_A32",
        "filename": "AitherCore-8B-Hadamard-Mixed.gguf",
        "sha256": "6185f9e1a0775dcd8f537785f86a84616aad15f754429d560e81cdbf132f175c",
        "alias": "aithercore-8b-mixed",
        "desc": "3.98 GiB · Q8_0-Attn + H_128 PTQ2_A32 · 0.6397 AitherBench · ~46 tok/s b=1",
    },
    "8b-ptq2": {
        "repo": "Aitherium/AitherCore-8B-Hadamard-PTQ2_A32",
        "filename": "AitherCore-8B-Hadamard-PTQ2_A32.gguf",
        "sha256": "43139a25fe52381a1c2b9a461d94e7748771c74dd2d1c66883b10208ed1087b3",
        "alias": "aithercore-8b-ptq2",
        "desc": "2.99 GiB · Pure H_128 PTQ2_A32 · ~58 tok/s b=1",
    },
    "14b": {
        "repo": "Aitherium/AitherCore-14B-Hadamard-PTQ2_A32",
        "filename": "AitherCore-14B-Hadamard-Mixed.gguf",
        "sha256": "4c8774d3fad7a75957283eec70d3f52ceed1a304aedc445adf854ebe7ecb34b6",
        "alias": "aithercore-14b-mixed",
        "desc": "6.04 GiB · Q8_0-Attn + H_128 PTQ2_A32 Flagship · 0.6636 AitherBench · ~31 tok/s b=1",
    },
    "14b-ptq2": {
        "repo": "Aitherium/AitherCore-14B-Hadamard-PTQ2_A32",
        "filename": "AitherCore-14B-Hadamard-PTQ2_A32.gguf",
        "sha256": "8eec4ed82bb5e1e0196c641ab946499a0d7a3fe028b00a908e875ff227fba24d",
        "alias": "aithercore-14b-ptq2",
        "desc": "4.57 GiB · Pure H_128 PTQ2_A32 · ~32 tok/s b=1",
    },
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_or_stamp(path: Path, expected_sha: str) -> None:
    if os.environ.get("SKIP_SHA256", "").strip() in ("1", "true", "yes"):
        return
    stamp = path.with_suffix(path.suffix + ".sha256.ok")
    st = path.stat()
    sig = f"{expected_sha}:{st.st_size}:{int(st.st_mtime)}"
    if stamp.is_file() and stamp.read_text(encoding="utf-8").strip() == sig:
        print(f"[aithercore] SHA-256 cached OK ({expected_sha[:16]}...)", flush=True)
        return
    print(f"[aithercore] Verifying SHA-256 of {path.name} ({st.st_size:,} B)...", flush=True)
    actual = _sha256_file(path)
    if actual != expected_sha:
        raise RuntimeError(
            f"SHA-256 mismatch for {path}: got {actual}, expected {expected_sha}. "
            "Delete the partial file and re-run."
        )
    try:
        stamp.write_text(sig + "\n", encoding="utf-8")
    except OSError:
        pass
    print(f"[aithercore] SHA-256 verified OK ({actual[:16]}...)", flush=True)


def _ensure_model(model_spec: str, models_dir: Path) -> tuple[Path, str]:
    key = model_spec.strip().lower()
    if key in CATALOG:
        entry = CATALOG[key]
        models_dir.mkdir(parents=True, exist_ok=True)
        dest = models_dir / entry["filename"]
        if not dest.is_file():
            from huggingface_hub import hf_hub_download

            print(
                f"[aithercore] Downloading {entry['repo']}/{entry['filename']} "
                f"({entry['desc']}) -> {dest}",
                flush=True,
            )
            hf_hub_download(
                repo_id=entry["repo"],
                filename=entry["filename"],
                local_dir=str(models_dir),
                token=os.environ.get("HF_TOKEN") or None,
            )
        _verify_or_stamp(dest, entry["sha256"])
        alias = os.environ.get("MODEL_ALIAS", "").strip() or entry["alias"]
        return dest, alias

    custom = Path(model_spec)
    if not custom.is_file():
        valid = ", ".join(sorted(CATALOG.keys()))
        raise FileNotFoundError(
            f"Unknown MODEL={model_spec!r}. Use a built-in preset ({valid}) "
            "or mount a local GGUF file path (e.g. /models/my-model.gguf)."
        )
    alias = os.environ.get("MODEL_ALIAS", "").strip() or custom.stem.lower()
    return custom, alias


def _has_nvidia_gpu() -> bool:
    if os.environ.get("FORCE_CPU", "").strip() in ("1", "true", "yes"):
        return False
    return Path("/dev/nvidia0").exists() or Path("/dev/dxg").exists()


def main() -> int:
    prefix = Path(os.environ.get("AWZEAL_PREFIX", "/opt/awzeal"))
    bonsai_so = prefix / "out-bonsai" / "libawzeal_bonsai.so"
    cuda_so = prefix / "out-bonsai" / "libawzeal_cuda.so"
    serve_py = prefix / "awzeal_serve.py"

    if "--smoke-test" in sys.argv:
        ctypes.CDLL(str(bonsai_so))
        print(
            f"[aithercore] SMOKE OK: libawzeal_bonsai.so loaded, "
            f"cuda_so_present={cuda_so.is_file()}, presets={sorted(CATALOG.keys())}",
            flush=True,
        )
        return 0

    if "--list-models" in sys.argv:
        for k, v in CATALOG.items():
            print(f"  {k:10s} -> {v['filename']} ({v['desc']})")
        return 0

    model_spec = os.environ.get("MODEL", "8b").strip()
    models_dir = Path(os.environ.get("MODELS_DIR", "/models"))
    host = os.environ.get("HOST", "0.0.0.0").strip()
    port = int(os.environ.get("PORT", "8000"))
    ctx = int(os.environ.get("CTX", "4096"))
    slots = int(os.environ.get("SLOTS", "1"))
    threads = int(os.environ.get("THREADS", str(min(8, os.cpu_count() or 4))))
    gpu_permille = int(os.environ.get("GPU_PERMILLE", "1000"))

    model_path, alias = _ensure_model(model_spec, models_dir)

    cmd = [
        sys.executable,
        str(serve_py),
        "--model",
        str(model_path),
        "--lib",
        str(bonsai_so),
        "--alias",
        alias,
        "--host",
        host,
        "--port",
        str(port),
        "--ctx",
        str(ctx),
        "--slots",
        str(slots),
        "--threads",
        str(threads),
    ]

    if cuda_so.is_file() and _has_nvidia_gpu():
        cmd.extend(["--cuda-lib", str(cuda_so), "--gpu-permille", str(gpu_permille)])
        backend = f"CUDA (gpu_permille={gpu_permille})"
    else:
        backend = f"CPU ({threads} threads)"

    api_key = (os.environ.get("API_KEY") or os.environ.get("AWZEAL_API_TOKEN") or "").strip()
    require_auth = os.environ.get("REQUIRE_AUTH", "").strip().lower() in ("1", "true", "yes")
    if api_key:
        os.environ["AWZEAL_API_TOKEN"] = api_key
    elif not require_auth:
        cmd.append("--no-auth")

    extra = os.environ.get("EXTRA_ARGS", "").strip()
    if extra:
        cmd.extend(shlex.split(extra))
    if len(sys.argv) > 1:
        cmd.extend(sys.argv[1:])

    print("=" * 72, flush=True)
    print(f"  AitherCore on awzeal-core | {alias} ({backend})", flush=True)
    print(f"  Model:   {model_path} ({model_path.stat().st_size:,} B)", flush=True)
    print(f"  OpenAI:  http://localhost:{port}/v1/chat/completions", flush=True)
    print(f"  Health:  http://localhost:{port}/health", flush=True)
    print("=" * 72, flush=True)

    os.execv(sys.executable, cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
