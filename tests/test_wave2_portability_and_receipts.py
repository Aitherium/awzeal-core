"""Tests for Wave 2 Actions #045, #046, and #049 in awzeal-core."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from bench_receipt import check_regression, dumps_receipt, make_receipt  # noqa: E402
from models_manifest import (  # noqa: E402
    canonical_payload_bytes,
    load_verified_manifest,
    verify_weight_file,
)


def test_dockerfile_declares_zero_pytorch_rocm_and_vulkan_targets() -> None:
    df = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "AS build-rocm" in df and "AS rocm" in df
    assert "AS build-vulkan" in df and "AS vulkan" in df
    assert "rocm/pytorch" not in df


def test_ed25519_models_manifest_fail_closed(tmp_path: Path) -> None:
    priv = Ed25519PrivateKey.generate()
    pub_pem = priv.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo)

    weight = tmp_path / "model.gguf"
    weight.write_bytes(b"GGUF-test-weights")
    import hashlib

    digest = hashlib.sha256(weight.read_bytes()).hexdigest()
    manifest = {
        "schema_version": 1,
        "models": {
            "aitherzeal-35b-v3": {
                "filename": "model.gguf",
                "sha256": digest,
                "size_bytes": weight.stat().st_size,
                "mirrors": ["https://weights.aitherium.com/models"],
            }
        },
    }
    sig = priv.sign(canonical_payload_bytes(manifest))
    manifest["signature"] = base64.b64encode(sig).decode("ascii")

    mpath = tmp_path / "models-manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    loaded = load_verified_manifest(mpath, pub_pem)
    assert loaded["aitherzeal-35b-v3"].sha256 == digest
    assert verify_weight_file(weight, digest)

    # Tampered manifest must fail closed
    manifest["models"]["aitherzeal-35b-v3"]["size_bytes"] = 999999
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    try:
        load_verified_manifest(mpath, pub_pem)
        raise AssertionError("Expected tampered manifest to fail verification")
    except ValueError as exc:
        assert "signature verification FAILED" in str(exc)


def test_inference_bench_receipt_regression_gate() -> None:
    base = make_receipt(
        model_id="aitherzeal-35b-v3",
        backend="cuda",
        gpu_arch="sm_120",
        commit_sha="abc1234",
        prefill_tok_s=1200.0,
        decode_tok_s=140.0,
        vram_mib=9020.0,
    )
    assert '"model_id": "aitherzeal-35b-v3"' in dumps_receipt(base)
    reg = make_receipt(
        model_id="aitherzeal-35b-v3",
        backend="cuda",
        gpu_arch="sm_120",
        commit_sha="def5678",
        prefill_tok_s=1000.0,
        decode_tok_s=110.0,
        vram_mib=11000.0,
    )
    errs = check_regression(base.to_dict(), reg.to_dict(), max_regression_pct=5.0)
    assert len(errs) == 3
