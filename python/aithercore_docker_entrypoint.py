#!/usr/bin/env python3
"""Turnkey Docker entrypoint for the Aither Model Family on awzeal-core.

Resolves built-in presets across AitherCore (3B / 8B / 14B), AitherBits (4B v2 / v3-Omni),
and AitherZeal-35B (LB2 / 128E / v2.1 / Orchestrator / Engineer) — or a custom local
``.gguf`` path — downloads from HuggingFace into ``/models`` with SHA-256 verification,
selects the matching native C/CUDA engine (``awzeal_serve.py`` or ``awzeal_qwen4_v2_serve.py``),
and execs an OpenAI-compatible API server on ``http://0.0.0.0:${PORT}/v1``.

Optional bonsai sidecars (``engine == "bonsai"``):
  - ``LORA``: comma-separated ``PATH`` or ``ALIAS=PATH`` pre-Hadamard LoRA GGUF(s),
    wired via ``--lora`` on both CPU (``bz_lora_*``, dense GQA + FFN targets) and CUDA.
    Note: ``AitherBits-4B-v3-Omni-AudioVision-LoRA.gguf`` targets GDN recurrent projections
    alongside ``AudioProj`` + ``mmproj`` and is not used by ``awzeal_serve.py`` CPU text mode.
  - ``MMPROJ``: Qwen3-VL vision projector GGUF, wired via ``--mmproj`` when CUDA
    (``libawzeal_cuda.so``) is active; ignored with a warning on CPU (CUDA-only).
  - ``AUDIO_PROJ``: native ``.audioproj.gguf`` audio grafting is not yet supported in
    ``awzeal_serve.py`` (CPU or CUDA); ignored with a warning so text/tool-calling stays healthy.
  - ``ARENA_MB``: optional override for ``awzeal_serve.py --arena-mb`` (default 512).
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shlex
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Tuple

CATALOG: Dict[str, Dict[str, str]] = {
    # ── AitherCore (Dense Hadamard — CPU & CUDA) ─────────────────────────────
    "3b": {
        "engine": "bonsai",
        "repo": "Aitherium/AitherCore-3B-Hadamard-PTQ2_A32",
        "filename": "AitherCore-3B-Hadamard-Mixed.gguf",
        "sha256": "df367e4b25dd40097839ec0be6e8077c6d4a2c165440201fafe8c62aef3c9a71",
        "alias": "aithercore-3b-mixed",
        "desc": "1.77 GiB · AitherCore-3B Q8_0-Attn + H_128 PTQ2_A32 · ~103 tok/s b=1",
    },
    "3b-ptq2": {
        "engine": "bonsai",
        "repo": "Aitherium/AitherCore-3B-Hadamard-PTQ2_A32",
        "filename": "AitherCore-3B-Hadamard-PTQ2_A32.gguf",
        "sha256": "b90a25a543821a8748bd8a15696be3f21eed513aba167fbe91127bcfa889b473",
        "alias": "aithercore-3b-ptq2",
        "desc": "1.20 GiB · AitherCore-3B Pure H_128 PTQ2_A32 · ~117 tok/s b=1",
    },
    "8b": {
        "engine": "bonsai",
        "repo": "Aitherium/AitherCore-8B-Hadamard-PTQ2_A32",
        "filename": "AitherCore-8B-Hadamard-Mixed.gguf",
        "sha256": "6185f9e1a0775dcd8f537785f86a84616aad15f754429d560e81cdbf132f175c",
        "alias": "aithercore-8b-mixed",
        "desc": "3.98 GiB · AitherCore-8B Q8_0-Attn + H_128 PTQ2_A32 · 0.6397 AitherBench · ~46 tok/s b=1",
    },
    "8b-ptq2": {
        "engine": "bonsai",
        "repo": "Aitherium/AitherCore-8B-Hadamard-PTQ2_A32",
        "filename": "AitherCore-8B-Hadamard-PTQ2_A32.gguf",
        "sha256": "43139a25fe52381a1c2b9a461d94e7748771c74dd2d1c66883b10208ed1087b3",
        "alias": "aithercore-8b-ptq2",
        "desc": "2.99 GiB · AitherCore-8B Pure H_128 PTQ2_A32 · ~58 tok/s b=1",
    },
    "14b": {
        "engine": "bonsai",
        "repo": "Aitherium/AitherCore-14B-Hadamard-PTQ2_A32",
        "filename": "AitherCore-14B-Hadamard-Mixed.gguf",
        "sha256": "4c8774d3fad7a75957283eec70d3f52ceed1a304aedc445adf854ebe7ecb34b6",
        "alias": "aithercore-14b-mixed",
        "desc": "6.04 GiB · AitherCore-14B Q8_0-Attn + H_128 PTQ2_A32 Flagship · 0.6636 AitherBench · ~31 tok/s b=1",
    },
    "14b-ptq2": {
        "engine": "bonsai",
        "repo": "Aitherium/AitherCore-14B-Hadamard-PTQ2_A32",
        "filename": "AitherCore-14B-Hadamard-PTQ2_A32.gguf",
        "sha256": "8eec4ed82bb5e1e0196c641ab946499a0d7a3fe028b00a908e875ff227fba24d",
        "alias": "aithercore-14b-ptq2",
        "desc": "4.57 GiB · AitherCore-14B Pure H_128 PTQ2_A32 · ~32 tok/s b=1",
    },
    # ── AitherBits (4B Edge / Omni — CPU & CUDA) ─────────────────────────────
    "aitherbits-4b-omni": {
        "engine": "bonsai",
        "repo": "Aitherium/AitherBits-4B-v3-Omni",
        "filename": "AitherBits-4B-v3-Hadamard-PTQ2_A32.gguf",
        "sha256": "475215361d12bd5661977426f3c5d2839916cee3aab791e8cc64036e645d3125",
        "alias": "aitherbits-4b-v3-omni",
        "desc": "1.40 GiB · AitherBits-4B-v3-Omni Hadamard PTQ2_A32 (CPU text/tools or GPU)",
    },
    "aitherbits-4b": {
        "engine": "bonsai",
        "repo": "Aitherium/AitherBits-4B-v2-PTQ1_0",
        "filename": "AitherBits-4B-v2-Qwen35-PTQ1_0.gguf",
        "sha256": "3b50ace7772c2f734a830ea460130c45f2d2ef26c703a49fd9d247cdfc6e5b48",
        "alias": "aitherbits-4b-v2",
        "desc": "2.39 GiB · AitherBits-4B-v2 Qwen3.5 Ternary PTQ1_0 (CPU or GPU)",
    },
    # ── AitherZeal-35B (Qwen4 35B-A3B MoE — NVIDIA CUDA, PLE streaming) ─────
    "aitherzeal-35b-lb2": {
        "engine": "qwen4_v2",
        "repo": "Aitherium/AitherZeal-35B-v2-LB2-v2",
        "filename": "AitherZeal-35B-v2-LB2-v2.gguf",
        "sha256": "53b1cc51655e4080f90eda69f98c4a35583608b947bc0af53e259da7e3346327",
        "alias": "aitherzeal-35b-lb2",
        "desc": "5.21 GiB · AitherZeal-35B-LB2 sub-1-bit 35B MoE (3B active, 8 GB+ GPU)",
    },
    "aitherzeal-35b-128e": {
        "engine": "qwen4_v2",
        "repo": "Aitherium/AitherZeal-35B-Orchestrator-v2-PTQ1_0-MoTE",
        "filename": "AitherZeal-35B-v2-128E-PTQ1_0-MoTE.gguf",
        "sha256": "15c9ff240fca1ebaa101db0e1dd1c2770a4a30c1660be2b53095eda1d1391dcd",
        "alias": "aitherzeal-35b-128e",
        "desc": "18.61 GiB disk (~5.5 GiB VRAM via PLE) · AitherZeal-35B 128E MoTE (12 GB+ GPU)",
    },
    "aitherzeal-35b": {
        "engine": "qwen4_v2",
        "repo": "Aitherium/AitherZeal-35B-v2.1-PTQ1_0-MoTE",
        "filename": "AitherZeal-35B-v2.1-PTQ1_0-MoTE.gguf",
        "sha256": "803c874467dad2fce052e506d6e9902158dabe9e75a5de6ba4dd8c20cf112d1d",
        "alias": "aitherzeal-35b-v2.1",
        "desc": "21.93 GiB disk (~8.8 GiB VRAM via PLE) · AitherZeal-35B-v2.1 256E MoTE (16 GB+ GPU)",
    },
    "aitherzeal-35b-orchestrator": {
        "engine": "qwen4_v2",
        "repo": "Aitherium/AitherZeal-35B-Orchestrator-v2-PTQ1_0-MoTE",
        "filename": "AitherZeal-35B-v2-PTQ1_0-MoTE.gguf",
        "sha256": "100ba4d5f1bcc919d419416a03ae137d26d902785e11f52207d28cbfbf97c637",
        "alias": "aitherzeal-35b-orchestrator",
        "desc": "21.93 GiB disk (~8.8 GiB VRAM via PLE) · AitherZeal-35B Orchestrator v2 MoTE (16 GB+ GPU)",
    },
    "aitherzeal-35b-engineer": {
        "engine": "qwen4_v2",
        "repo": "Aitherium/AitherZeal-35B-Engineer-v1-Mixed",
        "filename": "AitherZeal-35B-Engineer-v1-Mixed.gguf",
        "sha256": "2c9662b3b254eaf6d72f273c469d0a968c683d5a4f7e2c152f6931c91da11d99",
        "alias": "aitherzeal-35b-engineer",
        "desc": "27.43 GiB disk (~14.3 GiB VRAM body) · AitherZeal-35B Engineer v1 Mixed (24 GB+ GPU)",
    },
}

PRESET_ALIASES: Dict[str, str] = {
    "aithercore-3b": "3b",
    "aithercore-8b": "8b",
    "aithercore-14b": "14b",
    "aitherbits-4b-v3-omni": "aitherbits-4b-omni",
    "aitherbits-4b-v2": "aitherbits-4b",
    "bits": "aitherbits-4b-omni",
    "zeal": "aitherzeal-35b",
    "zeal-lb2": "aitherzeal-35b-lb2",
    "zeal-128e": "aitherzeal-35b-128e",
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


def _ensure_model(model_spec: str, models_dir: Path) -> tuple[Path, str, str]:
    raw_key = model_spec.strip().lower()
    key = PRESET_ALIASES.get(raw_key, raw_key)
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
        return dest, alias, entry.get("engine", "bonsai")

    custom = Path(model_spec)
    if not custom.is_file():
        valid = ", ".join(sorted(CATALOG.keys()))
        raise FileNotFoundError(
            f"Unknown MODEL={model_spec!r}. Use a built-in preset ({valid}) "
            "or mount a local GGUF file path (e.g. /models/my-model.gguf)."
        )
    alias = os.environ.get("MODEL_ALIAS", "").strip() or custom.stem.lower()
    engine = os.environ.get("ENGINE", "bonsai").strip().lower()
    return custom, alias, engine


def _has_nvidia_gpu() -> bool:
    if os.environ.get("FORCE_CPU", "").strip() in ("1", "true", "yes"):
        return False
    return Path("/dev/nvidia0").exists() or Path("/dev/dxg").exists()


def _build_bonsai_cmd(
    *,
    python_exe: str,
    serve_py: Path,
    bonsai_so: Path,
    cuda_so: Path,
    model_path: Path,
    alias: str,
    host: str,
    port: int,
    ctx: int,
    slots: int,
    threads: int,
    gpu_permille: int,
    use_cuda: bool,
    env: Mapping[str, str],
) -> Tuple[List[str], str, List[str], str | None]:
    """Build the ``awzeal_serve.py`` command line with safe CPU/CUDA sidecar handling."""
    warnings: List[str] = []
    cmd: List[str] = [
        python_exe,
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
    arena_mb_raw = (env.get("ARENA_MB") or "").strip()
    if arena_mb_raw:
        cmd.extend(["--arena-mb", str(int(arena_mb_raw))])

    if use_cuda:
        cmd.extend(["--cuda-lib", str(cuda_so), "--gpu-permille", str(gpu_permille)])
        backend = f"CUDA (gpu_permille={gpu_permille})"
    else:
        backend = f"CPU ({threads} threads)"

    lora_raw = (env.get("LORA") or "").strip()
    if lora_raw:
        for spec in (part.strip() for part in lora_raw.split(",")):
            if spec:
                cmd.extend(["--lora", spec])

    mmproj_raw = (env.get("MMPROJ") or "").strip()
    if mmproj_raw:
        if use_cuda:
            cmd.extend(["--mmproj", mmproj_raw])
        else:
            warnings.append(
                f"MMPROJ={mmproj_raw!r} ignored on CPU: awzeal_serve.py vision mmproj requires "
                "CUDA (libawzeal_cuda.so); serving text/tool-calling on CPU."
            )

    audio_proj_raw = (env.get("AUDIO_PROJ") or "").strip()
    if audio_proj_raw:
        warnings.append(
            f"AUDIO_PROJ={audio_proj_raw!r} ignored: native .audioproj.gguf audio grafting is "
            "not supported by awzeal_serve.py; serving text/tool-calling."
        )

    api_key = (env.get("API_KEY") or env.get("AWZEAL_API_TOKEN") or "").strip()
    require_auth = (env.get("REQUIRE_AUTH") or "").strip().lower() in ("1", "true", "yes")
    api_key_out: str | None = None
    if api_key:
        api_key_out = api_key
    elif not require_auth:
        cmd.append("--no-auth")

    return cmd, backend, warnings, api_key_out


def main() -> int:
    prefix = Path(os.environ.get("AWZEAL_PREFIX", "/opt/awzeal"))
    bonsai_so = prefix / "out-bonsai" / "libawzeal_bonsai.so"
    cuda_so = prefix / "out-bonsai" / "libawzeal_cuda.so"
    qwen4_so = prefix / "out-bonsai" / "libawzeal_qwen4_v2.so"
    serve_py = prefix / "awzeal_serve.py"
    qwen4_serve_py = prefix / "awzeal_qwen4_v2_serve.py"

    if "--smoke-test" in sys.argv:
        ctypes.CDLL(str(bonsai_so))
        print(
            f"[aithercore] SMOKE OK: libawzeal_bonsai.so loaded, "
            f"cuda_so={cuda_so.is_file()}, qwen4_v2_so={qwen4_so.is_file()}, "
            f"presets={len(CATALOG)}",
            flush=True,
        )
        return 0

    if "--list-models" in sys.argv:
        for k, v in CATALOG.items():
            print(f"  {k:28s} [{v['engine']:8s}] -> {v['filename']} ({v['desc']})")
        return 0

    model_spec = os.environ.get("MODEL", "8b").strip()
    models_dir = Path(os.environ.get("MODELS_DIR", "/models"))
    host = os.environ.get("HOST", "0.0.0.0").strip()
    port = int(os.environ.get("PORT", "8000"))
    ctx = int(os.environ.get("CTX", "4096"))
    slots = int(os.environ.get("SLOTS", "1"))
    threads = int(os.environ.get("THREADS", str(min(8, os.cpu_count() or 4))))
    gpu_permille = int(os.environ.get("GPU_PERMILLE", "1000"))

    model_path, alias, engine = _ensure_model(model_spec, models_dir)

    if engine == "qwen4_v2":
        if not (qwen4_so.is_file() and _has_nvidia_gpu()):
            raise RuntimeError(
                f"Model {alias!r} requires the NVIDIA CUDA image (ghcr.io/aitherium/aithercore:latest) "
                "with --gpus all (libawzeal_qwen4_v2.so)."
            )
        kv_quant = os.environ.get("KV_QUANT", "tq2").strip() or "tq2"
        cmd = [
            sys.executable,
            str(qwen4_serve_py),
            "--gguf",
            str(model_path),
            "--lib",
            str(qwen4_so),
            "--model-id",
            alias,
            "--host",
            host,
            "--port",
            str(port),
            "--max-ctx",
            str(max(ctx, 8192)),
            "--n-slots",
            str(slots),
            "--kv-quant",
            kv_quant,
        ]
        backend = f"CUDA Qwen4-v2 MoE (kv={kv_quant})"
    else:
        use_cuda = bool(cuda_so.is_file() and _has_nvidia_gpu())
        cmd, backend, warnings, api_key_out = _build_bonsai_cmd(
            python_exe=sys.executable,
            serve_py=serve_py,
            bonsai_so=bonsai_so,
            cuda_so=cuda_so,
            model_path=model_path,
            alias=alias,
            host=host,
            port=port,
            ctx=ctx,
            slots=slots,
            threads=threads,
            gpu_permille=gpu_permille,
            use_cuda=use_cuda,
            env=os.environ,
        )
        for msg in warnings:
            print(f"[aithercore] WARNING: {msg}", flush=True)
        if api_key_out:
            os.environ["AWZEAL_API_TOKEN"] = api_key_out

    extra = os.environ.get("EXTRA_ARGS", "").strip()
    if extra:
        cmd.extend(shlex.split(extra))
    if len(sys.argv) > 1:
        cmd.extend(sys.argv[1:])

    print("=" * 72, flush=True)
    print(f"  Aither Model Family on awzeal-core | {alias} ({backend})", flush=True)
    print(f"  Model:   {model_path} ({model_path.stat().st_size:,} B)", flush=True)
    print(f"  OpenAI:  http://localhost:{port}/v1/chat/completions", flush=True)
    print(f"  Health:  http://localhost:{port}/health", flush=True)
    print("=" * 72, flush=True)

    os.execv(sys.executable, cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
