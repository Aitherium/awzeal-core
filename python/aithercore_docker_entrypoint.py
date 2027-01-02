#!/usr/bin/env python3
"""Turnkey Docker entrypoint for the Aither Model Family on awzeal-core.

Resolves built-in presets across AitherCore (3B / 8B / 14B), AitherBits (4B v2 / v3-Omni),
Bonsai-2.5-27B, and AitherZeal-35B (LB2 / 128E / v3 / Orchestrator / Engineer) — or a custom local
``.gguf`` path — downloads from HuggingFace or GitHub Releases into ``/models`` with SHA-256
verification, selects the matching native C/CUDA engine (``awzeal_serve.py`` or
``awzeal_qwen4_v2_serve.py``) with ``aitherkvcache`` (``KV_QUANT=tq2``) and dynamic ``CTX=auto``
context sizing, and execs an OpenAI-compatible API server on ``http://0.0.0.0:${PORT}/v1``.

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
import shutil
import struct
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

CATALOG: Dict[str, Dict[str, Any]] = {
    # ── AitherCore (Dense Hadamard Mistral 3 — CPU & CUDA, 262K YaRN) ────────
    "3b": {
        "engine": "bonsai",
        "repo": "Aitherium/AitherCore-3B-Hadamard-PTQ2_A32",
        "filename": "AitherCore-3B-Hadamard-Mixed.gguf",
        "sha256": "df367e4b25dd40097839ec0be6e8077c6d4a2c165440201fafe8c62aef3c9a71",
        "alias": "aithercore-3b-mixed",
        "n_ctx_train": 262144,
        "default_kv_quant": "tq2",
        "desc": "1.77 GiB · AitherCore-3B Q8_0-Attn + H_128 PTQ2_A32 · 262K YaRN · ~103 tok/s b=1",
    },
    "3b-ptq2": {
        "engine": "bonsai",
        "repo": "Aitherium/AitherCore-3B-Hadamard-PTQ2_A32",
        "filename": "AitherCore-3B-Hadamard-PTQ2_A32.gguf",
        "sha256": "b90a25a543821a8748bd8a15696be3f21eed513aba167fbe91127bcfa889b473",
        "alias": "aithercore-3b-ptq2",
        "n_ctx_train": 262144,
        "default_kv_quant": "tq2",
        "desc": "1.20 GiB · AitherCore-3B Pure H_128 PTQ2_A32 · 262K YaRN · ~117 tok/s b=1",
    },
    "8b": {
        "engine": "bonsai",
        "repo": "Aitherium/AitherCore-8B-Hadamard-PTQ2_A32",
        "filename": "AitherCore-8B-Hadamard-Mixed.gguf",
        "sha256": "6185f9e1a0775dcd8f537785f86a84616aad15f754429d560e81cdbf132f175c",
        "alias": "aithercore-8b-mixed",
        "n_ctx_train": 262144,
        "default_kv_quant": "tq2",
        "desc": "3.98 GiB · AitherCore-8B Q8_0-Attn + H_128 PTQ2_A32 · 262K YaRN · 0.6397 AitherBench · ~46 tok/s b=1",
    },
    "8b-ptq2": {
        "engine": "bonsai",
        "repo": "Aitherium/AitherCore-8B-Hadamard-PTQ2_A32",
        "filename": "AitherCore-8B-Hadamard-PTQ2_A32.gguf",
        "sha256": "43139a25fe52381a1c2b9a461d94e7748771c74dd2d1c66883b10208ed1087b3",
        "alias": "aithercore-8b-ptq2",
        "n_ctx_train": 262144,
        "default_kv_quant": "tq2",
        "desc": "2.99 GiB · AitherCore-8B Pure H_128 PTQ2_A32 · 262K YaRN · ~58 tok/s b=1",
    },
    "14b": {
        "engine": "bonsai",
        "repo": "Aitherium/AitherCore-14B-Hadamard-PTQ2_A32",
        "filename": "AitherCore-14B-Hadamard-Mixed.gguf",
        "sha256": "4c8774d3fad7a75957283eec70d3f52ceed1a304aedc445adf854ebe7ecb34b6",
        "alias": "aithercore-14b-mixed",
        "n_ctx_train": 262144,
        "default_kv_quant": "tq2",
        "desc": "6.04 GiB · AitherCore-14B Q8_0-Attn + H_128 PTQ2_A32 Flagship · 262K YaRN · 0.6636 AitherBench · ~31 tok/s b=1",
    },
    "14b-ptq2": {
        "engine": "bonsai",
        "repo": "Aitherium/AitherCore-14B-Hadamard-PTQ2_A32",
        "filename": "AitherCore-14B-Hadamard-PTQ2_A32.gguf",
        "sha256": "8eec4ed82bb5e1e0196c641ab946499a0d7a3fe028b00a908e875ff227fba24d",
        "alias": "aithercore-14b-ptq2",
        "n_ctx_train": 262144,
        "default_kv_quant": "tq2",
        "desc": "4.57 GiB · AitherCore-14B Pure H_128 PTQ2_A32 · 262K YaRN · ~32 tok/s b=1",
    },
    # ── AitherBits (4B Edge / Omni Qwen3.5 Hybrid — CPU & CUDA, 262K native) ─
    "aitherbits-4b-omni": {
        "engine": "bonsai",
        "repo": "Aitherium/AitherBits-4B-v3-Omni",
        "filename": "AitherBits-4B-v3-Hadamard-PTQ2_A32.gguf",
        "sha256": "475215361d12bd5661977426f3c5d2839916cee3aab791e8cc64036e645d3125",
        "alias": "aitherbits-4b-v3-omni",
        "n_ctx_train": 262144,
        "default_kv_quant": "tq2",
        "desc": "1.40 GiB · AitherBits-4B-v3-Omni Hadamard PTQ2_A32 · 262K native (1.03 GiB TQ2 KV @ 262K, CPU text/tools or GPU)",
    },
    "aitherbits-4b": {
        "engine": "bonsai",
        "repo": "Aitherium/AitherBits-4B-v2-PTQ1_0",
        "filename": "AitherBits-4B-v2-Qwen35-PTQ1_0.gguf",
        "sha256": "3b50ace7772c2f734a830ea460130c45f2d2ef26c703a49fd9d247cdfc6e5b48",
        "alias": "aitherbits-4b-v2",
        "n_ctx_train": 262144,
        "default_kv_quant": "tq2",
        "desc": "2.39 GiB · AitherBits-4B-v2 Qwen3.5 Ternary PTQ1_0 · 262K native (CPU or GPU)",
    },
    # ── AitherZeal-35B (Qwen4 35B-A3B MoE — NVIDIA CUDA, PLE streaming, 1M) ──
    "aitherzeal-35b-lb2": {
        "engine": "qwen4_v2",
        "repo": "Aitherium/AitherZeal-35B-v2-LB2-v2",
        "filename": "AitherZeal-35B-v2-LB2-v2.gguf",
        "sha256": "53b1cc51655e4080f90eda69f98c4a35583608b947bc0af53e259da7e3346327",
        "alias": "aitherzeal-35b-lb2",
        "n_ctx_train": 1048576,
        "default_kv_quant": "tq2",
        "desc": "5.21 GiB · AitherZeal-35B-LB2 sub-1-bit 35B MoE · up to 1M ctx (3.20 GiB TQ2 KV @ 1M, 8 GB+ GPU)",
    },
    "aitherzeal-35b-128e": {
        "engine": "qwen4_v2",
        "repo": "Aitherium/AitherZeal-35B-Orchestrator-v2-PTQ1_0-MoTE",
        "filename": "AitherZeal-35B-v2-128E-PTQ1_0-MoTE.gguf",
        "sha256": "15c9ff240fca1ebaa101db0e1dd1c2770a4a30c1660be2b53095eda1d1391dcd",
        "alias": "aitherzeal-35b-128e",
        "n_ctx_train": 1048576,
        "default_kv_quant": "tq2",
        "desc": "18.61 GiB disk (~5.5 GiB VRAM via PLE) · AitherZeal-35B 128E MoTE · up to 1M ctx (12 GB+ GPU)",
    },
    "aitherzeal-35b": {
        "engine": "qwen4_v2",
        "repo": "Aitherium/aitherkvcache",
        "github_release_repo": "Aitherium/aitherkvcache",
        "github_release_tag": "aitherzeal-35b-v3-ptq1-mote",
        "github_release_parts": 13,
        "filename": "AitherZeal-35B-v3-PTQ1_0-MoTE.gguf",
        "sha256": "11022ceccf08c8683fe437a8c4809d7d927c7fcb1db2dcb1f62c364d2a6c5a9f",
        "alias": "aitherzeal-35b-v3",
        "n_ctx_train": 1048576,
        "default_kv_quant": "tq2",
        "desc": "21.93 GiB disk (~8.8 GiB VRAM via PLE) · AitherZeal-35B-v3 256E MoTE · up to 1M ctx (16 GB+ GPU)",
    },
    "aitherzeal-35b-orchestrator": {
        "engine": "qwen4_v2",
        "repo": "Aitherium/AitherZeal-35B-Orchestrator-v2-PTQ1_0-MoTE",
        "filename": "AitherZeal-35B-v2-PTQ1_0-MoTE.gguf",
        "sha256": "100ba4d5f1bcc919d419416a03ae137d26d902785e11f52207d28cbfbf97c637",
        "alias": "aitherzeal-35b-orchestrator",
        "n_ctx_train": 1048576,
        "default_kv_quant": "tq2",
        "desc": "21.93 GiB disk (~8.8 GiB VRAM via PLE) · AitherZeal-35B Orchestrator MoTE · up to 1M ctx (16 GB+ GPU)",
    },
    "aitherzeal-35b-engineer": {
        "engine": "qwen4_v2",
        "repo": "Aitherium/AitherZeal-35B-Engineer-v1-Mixed",
        "filename": "AitherZeal-35B-Engineer-v1-Mixed.gguf",
        "sha256": "2c9662b3b254eaf6d72f273c469d0a968c683d5a4f7e2c152f6931c91da11d99",
        "alias": "aitherzeal-35b-engineer",
        "n_ctx_train": 1048576,
        "default_kv_quant": "tq2",
        "desc": "27.43 GiB disk (~14.3 GiB VRAM body) · AitherZeal-35B Engineer v1 Mixed · up to 1M ctx (24 GB+ GPU)",
    },
    "bonsai2.5-27b": {
        "engine": "bonsai",
        "repo": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
        "filename": "Ternary-Bonsai-2.5-27B-PQ2_0.gguf",
        "sha256": "103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85",
        "alias": "bonsai2.5-27b",
        "n_ctx_train": 262144,
        "default_kv_quant": "tq2",
        "desc": "6.76 GiB · Ternary-Bonsai-2.5-27B PQ2_0 · up to 256K ctx (12 GB+ GPU)",
    },
}

PRESET_ALIASES: Dict[str, str] = {
    "aithercore-3b": "3b",
    "aithercore-8b": "8b",
    "aithercore-14b": "14b",
    "aitherbits-4b-v3": "aitherbits-4b-omni",
    "aitherbits-4b-v3-omni": "aitherbits-4b-omni",
    "aitherbits-4b-v2": "aitherbits-4b",
    "bits": "aitherbits-4b-omni",
    "bits-omni": "aitherbits-4b-omni",
    "bonsai2.5": "bonsai2.5-27b",
    "zeal": "aitherzeal-35b",
    "zeal-v3": "aitherzeal-35b",
    "aitherzeal-35b-v3": "aitherzeal-35b",
    "aitherzeal-35b-v2.1": "aitherzeal-35b",
    "zeal-lb2": "aitherzeal-35b-lb2",
    "zeal-128e": "aitherzeal-35b-128e",
    "zeal-v2": "aitherzeal-35b",
    "zeal-orchestrator": "aitherzeal-35b-orchestrator",
    "zeal-engineer": "aitherzeal-35b-engineer",
    "aitherzeal-35b-v2": "aitherzeal-35b",
    "aitherzeal-35b-engineer-mixed": "aitherzeal-35b-engineer",
}
# Every catalog entry's canonical OpenAI alias also resolves back to its catalog key.
for _k, _entry in CATALOG.items():
    _al = str(_entry.get("alias") or "").strip().lower()
    if _al and _al not in CATALOG:
        PRESET_ALIASES.setdefault(_al, _k)

UNSUPPORTED_MODEL_REASONS: Dict[str, str] = {
    "deepseek-v4-flash-pool": (
        "deepseek-v4-flash-pool was retired on 2026-12-29. Use MODEL=aitherzeal-35b "
        "(AitherZeal-35B-v3) or MODEL=bonsai2.5-27b instead."
    ),
    "deepseek-v4.1-flash-pool": (
        "deepseek-v4.1-flash-pool was retired on 2026-12-29. Use MODEL=aitherzeal-35b "
        "(AitherZeal-35B-v3) or MODEL=bonsai2.5-27b instead."
    ),
    "aithergale-95b": (
        "AitherGale-95B uses the 'nemochonk' 512E hybrid SSM architecture, which is not yet supported "
        "by awzeal-core's libawzeal_bonsai.so (mistral3/qwen35/qwen3) or libawzeal_qwen4_v2.so (qwen4exp)."
    ),
    "aithergale": (
        "AitherGale-95B uses the 'nemochonk' 512E hybrid SSM architecture, which is not yet supported "
        "by awzeal-core's libawzeal_bonsai.so (mistral3/qwen35/qwen3) or libawzeal_qwen4_v2.so (qwen4exp)."
    ),
    "gale-95b": (
        "AitherGale-95B uses the 'nemochonk' 512E hybrid SSM architecture, which is not yet supported "
        "by awzeal-core's libawzeal_bonsai.so (mistral3/qwen35/qwen3) or libawzeal_qwen4_v2.so (qwen4exp)."
    ),
}


def _peek_gguf_arch(path: Path) -> str:
    """Read general.architecture from a GGUF file header (<1 ms) or return ''."""
    scalar_sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    try:
        with path.open("rb") as fh:
            if fh.read(4) != b"GGUF":
                return ""
            ver, _nt, nkv = struct.unpack("<IQQ", fh.read(20))
            if ver < 2 or nkv > 1_000_000:
                return ""

            def _rstr() -> str:
                n = struct.unpack("<Q", fh.read(8))[0]
                return fh.read(n).decode("utf-8", errors="replace")

            def _skip(vt: int) -> None:
                if vt in scalar_sz:
                    fh.seek(scalar_sz[vt], os.SEEK_CUR)
                elif vt == 8:
                    n = struct.unpack("<Q", fh.read(8))[0]
                    fh.seek(n, os.SEEK_CUR)
                elif vt == 9:
                    et, cnt = struct.unpack("<IQ", fh.read(12))
                    if et in scalar_sz:
                        fh.seek(cnt * scalar_sz[et], os.SEEK_CUR)
                    else:
                        for _ in range(cnt):
                            _skip(et)
                else:
                    raise ValueError(vt)

            for _ in range(nkv):
                k = _rstr()
                vt = struct.unpack("<I", fh.read(4))[0]
                if k == "general.architecture" and vt == 8:
                    return _rstr().strip().lower()
                _skip(vt)
    except Exception:
        return ""
    return ""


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


def resolve_preset_key(model_spec: str) -> str:
    raw_key = model_spec.strip().lower()
    if raw_key in UNSUPPORTED_MODEL_REASONS:
        raise NotImplementedError(UNSUPPORTED_MODEL_REASONS[raw_key])
    return PRESET_ALIASES.get(raw_key, raw_key)


def _download_github_release_parts(
    repo: str,
    tag: str,
    filename: str,
    parts: int,
    dest: Path,
) -> None:
    """Download split ``.part00..partNN`` release assets and assemble atomically."""
    tmp = dest.with_suffix(dest.suffix + ".part.tmp")
    base = f"https://github.com/{repo}/releases/download/{tag}"
    headers = {"User-Agent": "awzeal-core-entrypoint/1.0"}
    gh_tok = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    if gh_tok:
        headers["Authorization"] = f"Bearer {gh_tok}"
    try:
        with tmp.open("wb") as out:
            for idx in range(parts):
                part_name = f"{filename}.part{idx:02d}"
                url = f"{base}/{part_name}"
                print(
                    f"[aithercore] Downloading {part_name} ({idx + 1}/{parts}) from {repo}@{tag}",
                    flush=True,
                )
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=300) as resp:
                    shutil.copyfileobj(resp, out, length=1024 * 1024)
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _ensure_model(model_spec: str, models_dir: Path) -> tuple[Path, str, str]:
    key = resolve_preset_key(model_spec)
    if key in CATALOG:
        entry = CATALOG[key]
        models_dir.mkdir(parents=True, exist_ok=True)
        dest = models_dir / entry["filename"]
        if not dest.is_file():
            if entry.get("github_release_repo") and entry.get("github_release_parts"):
                _download_github_release_parts(
                    entry["github_release_repo"],
                    entry["github_release_tag"],
                    entry["filename"],
                    int(entry["github_release_parts"]),
                    dest,
                )
            else:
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
    env_engine = os.environ.get("ENGINE", "").strip().lower()
    if env_engine:
        engine = env_engine
    else:
        arch = _peek_gguf_arch(custom)
        if arch == "qwen4exp":
            engine = "qwen4_v2"
        elif arch == "nemochonk":
            raise NotImplementedError(UNSUPPORTED_MODEL_REASONS["aithergale-95b"])
        else:
            engine = "bonsai"
    return custom, alias, engine


def _has_nvidia_gpu() -> bool:
    if os.environ.get("FORCE_CPU", "").strip() in ("1", "true", "yes"):
        return False
    return Path("/dev/nvidia0").exists() or Path("/dev/dxg").exists()


def _apply_bonsai_sidecars(
    cmd: List[str],
    *,
    use_cuda: bool,
    env: Mapping[str, str],
) -> List[str]:
    """Wire optional bonsai sidecars (LORA, MMPROJ, AUDIO_PROJ) with safe CPU/CUDA warnings."""
    warnings: List[str] = []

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

    return warnings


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
    ctx: int | str,
    slots: int,
    threads: int,
    gpu_permille: int,
    use_cuda: bool,
    env: Mapping[str, str],
) -> Tuple[List[str], str, List[str], str | None]:
    """Build the ``awzeal_serve.py`` command line with safe CPU/CUDA sidecar handling."""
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

    warnings = _apply_bonsai_sidecars(cmd, use_cuda=use_cuda, env=env)

    api_key = (env.get("API_KEY") or env.get("AWZEAL_API_TOKEN") or "").strip()
    require_auth = (env.get("REQUIRE_AUTH") or "").strip().lower() in ("1", "true", "yes")
    api_key_out: str | None = None
    if api_key:
        api_key_out = api_key
    elif not require_auth:
        cmd.append("--no-auth")

    return cmd, backend, warnings, api_key_out


def normalize_ctx_env(raw: str | None) -> str:
    """Normalize CTX env var: 'auto'/'max'/'0'/'' -> 'auto'; positive integer -> canonical int string."""
    s = (raw or "auto").strip().lower()
    if s in ("", "auto", "max", "0"):
        return "auto"
    val = int(s)
    if val < 256:
        raise ValueError(f"CTX must be 'auto' or >= 256, got {raw!r}")
    return str(val)


def build_launch_command(
    *,
    engine: str,
    model_path: Path,
    alias: str,
    prefix: Path,
    host: str = "0.0.0.0",
    port: int = 8000,
    ctx_spec: str = "auto",
    slots: int = 1,
    threads: int = 8,
    gpu_permille: int = 1000,
    kv_quant: str = "tq2",
    arena_mb: int = 0,
    has_gpu: bool = False,
    api_key: str = "",
    require_auth: bool = False,
    extra_args: list[str] | None = None,
    python_exe: str = sys.executable,
    env: Mapping[str, str] | None = None,
    warnings_out: list[str] | None = None,
) -> tuple[list[str], str]:
    """Construct the native server exec argv and backend summary (pure & unit-testable)."""
    bonsai_so = prefix / "out-bonsai" / "libawzeal_bonsai.so"
    cuda_so = prefix / "out-bonsai" / "libawzeal_cuda.so"
    qwen4_so = prefix / "out-bonsai" / "libawzeal_qwen4_v2.so"
    serve_py = prefix / "awzeal_serve.py"
    qwen4_serve_py = prefix / "awzeal_qwen4_v2_serve.py"

    ctx_arg = normalize_ctx_env(ctx_spec)
    kv_arg = (kv_quant or "tq2").strip().lower() or "tq2"

    if engine == "qwen4_v2":
        if not (qwen4_so.is_file() and has_gpu):
            raise RuntimeError(
                f"Model {alias!r} requires the NVIDIA CUDA image (ghcr.io/aitherium/aithercore:latest) "
                "with --gpus all (libawzeal_qwen4_v2.so)."
            )
        if kv_arg not in ("tq2", "tq3", "k16v3", "fp16"):
            kv_arg = "tq2"
        cmd = [
            python_exe,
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
            ctx_arg,
            "--n-slots",
            str(slots),
            "--kv-quant",
            kv_arg,
        ]
        backend = f"CUDA Qwen4-v2 MoE (kv={kv_arg}, ctx={ctx_arg})"
    else:
        bonsai_kv = kv_arg if kv_arg in ("auto", "tq2", "fp16") else "tq2"
        cmd = [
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
            ctx_arg,
            "--kv-quant",
            bonsai_kv,
            "--arena-mb",
            str(max(0, int(arena_mb))),
            "--slots",
            str(slots),
            "--threads",
            str(threads),
        ]
        use_cuda = bool(cuda_so.is_file() and has_gpu)
        if use_cuda:
            cmd.extend(["--cuda-lib", str(cuda_so), "--gpu-permille", str(gpu_permille)])
            backend = f"CUDA (gpu_permille={gpu_permille}, kv={bonsai_kv}, ctx={ctx_arg})"
        else:
            backend = f"CPU ({threads} threads, kv={bonsai_kv}, ctx={ctx_arg})"

        if env is not None:
            sidecar_warnings = _apply_bonsai_sidecars(cmd, use_cuda=use_cuda, env=env)
            if warnings_out is not None:
                warnings_out.extend(sidecar_warnings)

        if not api_key and not require_auth:
            cmd.append("--no-auth")

    if extra_args:
        cmd.extend(extra_args)
    return cmd, backend


def main() -> int:
    prefix = Path(os.environ.get("AWZEAL_PREFIX", "/opt/awzeal"))
    bonsai_so = prefix / "out-bonsai" / "libawzeal_bonsai.so"
    cuda_so = prefix / "out-bonsai" / "libawzeal_cuda.so"
    qwen4_so = prefix / "out-bonsai" / "libawzeal_qwen4_v2.so"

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
            n_ctx = int(v.get("n_ctx_train", 0))
            ctx_tag = f"{n_ctx // 1024}K" if n_ctx else "?"
            print(f"  {k:28s} [{v['engine']:8s}] [ctx<={ctx_tag:>5s}] -> {v['filename']} ({v['desc']})")
        return 0

    model_spec = os.environ.get("MODEL", "8b").strip()
    models_dir = Path(os.environ.get("MODELS_DIR", "/models"))
    host = os.environ.get("HOST", "0.0.0.0").strip()
    port = int(os.environ.get("PORT", "8000"))
    ctx_spec = normalize_ctx_env(os.environ.get("CTX", "auto"))
    kv_quant = (os.environ.get("KV_QUANT") or os.environ.get("AWZEAL_KV_QUANT") or "tq2").strip().lower()
    arena_mb = int((os.environ.get("ARENA_MB") or "0").strip() or "0")
    slots = int(os.environ.get("SLOTS", "1"))
    threads = int(os.environ.get("THREADS", str(min(8, os.cpu_count() or 4))))
    gpu_permille = int(os.environ.get("GPU_PERMILLE", "1000"))
    api_key = (os.environ.get("API_KEY") or os.environ.get("AWZEAL_API_TOKEN") or "").strip()
    require_auth = os.environ.get("REQUIRE_AUTH", "").strip().lower() in ("1", "true", "yes")
    if api_key:
        os.environ["AWZEAL_API_TOKEN"] = api_key

    model_path, alias, engine = _ensure_model(model_spec, models_dir)

    extra_list: list[str] = []
    extra = os.environ.get("EXTRA_ARGS", "").strip()
    if extra:
        extra_list.extend(shlex.split(extra))
    if len(sys.argv) > 1:
        extra_list.extend(sys.argv[1:])

    sidecar_warnings: list[str] = []
    cmd, backend = build_launch_command(
        engine=engine,
        model_path=model_path,
        alias=alias,
        prefix=prefix,
        host=host,
        port=port,
        ctx_spec=ctx_spec,
        slots=slots,
        threads=threads,
        gpu_permille=gpu_permille,
        kv_quant=kv_quant,
        arena_mb=arena_mb,
        has_gpu=_has_nvidia_gpu(),
        api_key=api_key,
        require_auth=require_auth,
        extra_args=extra_list,
        env=os.environ,
        warnings_out=sidecar_warnings,
    )
    for msg in sidecar_warnings:
        print(f"[aithercore] WARNING: {msg}", flush=True)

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
