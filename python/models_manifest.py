"""Fail-closed Ed25519-signed models-manifest.json verifier & multi-mirror resolver (#045)."""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MANIFEST_SCHEMA_VERSION = 1
DEFAULT_MIRRORS = (
    "https://weights.aitherium.com/models",
    "https://huggingface.co/Aitherium",
)


@dataclass(frozen=True)
class ModelArtifact:
    model_id: str
    filename: str
    sha256: str
    size_bytes: int
    mirrors: tuple[str, ...]


def canonical_payload_bytes(manifest: dict[str, Any]) -> bytes:
    body = {k: v for k, v in manifest.items() if k != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")


def verify_manifest_signature(manifest: dict[str, Any], public_key_pem: bytes) -> bool:
    """Verify Ed25519 signature over canonical manifest payload; fail-closed on any error."""
    sig_b64 = manifest.get("signature")
    if not isinstance(sig_b64, str) or not sig_b64.strip():
        return False
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        from cryptography.hazmat.primitives.serialization import load_pem_public_key

        pub = load_pem_public_key(public_key_pem)
        if not isinstance(pub, Ed25519PublicKey):
            return False
        sig = base64.b64decode(sig_b64, validate=True)
        pub.verify(sig, canonical_payload_bytes(manifest))
        return True
    except Exception:
        return False


def load_verified_manifest(manifest_path: Path, public_key_pem: bytes) -> dict[str, ModelArtifact]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if raw.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"Unsupported models-manifest schema_version: {raw.get('schema_version')!r}")
    if not verify_manifest_signature(raw, public_key_pem):
        raise ValueError("models-manifest.json Ed25519 signature verification FAILED")
    models: dict[str, ModelArtifact] = {}
    for mid, rec in (raw.get("models") or {}).items():
        sha = str(rec.get("sha256") or "").lower()
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError(f"Invalid sha256 for model {mid!r}")
        mirrors = tuple(rec.get("mirrors") or DEFAULT_MIRRORS)
        models[mid] = ModelArtifact(
            model_id=mid,
            filename=str(rec["filename"]),
            sha256=sha,
            size_bytes=int(rec["size_bytes"]),
            mirrors=mirrors,
        )
    return models


def verify_weight_file(path: Path, expected_sha256: str) -> bool:
    if not path.is_file():
        return False
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest() == expected_sha256.lower()
