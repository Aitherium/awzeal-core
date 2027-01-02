"""Tests for Wave 1 #040 / #043 / #044: Plane-1 portability, fail-closed image inputs, standalone server, and C ABI headers."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import awzeal_plane1_registry as p1  # noqa: E402
import awzeal_plane1_serve as p1_serve  # noqa: E402


def test_selftest_plans_are_not_discovered_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("AWZEAL_ALLOW_SELFTEST", raising=False)
    monkeypatch.delenv("AWZEAL_SPATIAL_PLAN", raising=False)
    selftest_plan = tmp_path / "spatial-selftest-sm89.plan"
    selftest_plan.write_bytes(b"fake-trt-selftest")

    reg = p1.Plane1Registry(out_bonsai_dir=tmp_path, sm_tag="sm89", trt_version="trt10.13")
    assert reg._resolve_plan("spatial") is None

    # Explicit opt-in discovers the SM-matched selftest plan
    reg_opt = p1.Plane1Registry(
        out_bonsai_dir=tmp_path, sm_tag="sm89", trt_version="trt10.13", allow_selftest=True
    )
    assert reg_opt._resolve_plan("spatial") == str(selftest_plan)


def test_versioned_sm_trt_plan_cache_isolates_architectures_and_verifies_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("AWZEAL_KIMODO_PLAN", raising=False)
    cache_root = tmp_path / "plans"
    sm120_dir = p1.plan_cache_key_dir(cache_root, "sm120", "trt10.13")
    sm121_dir = p1.plan_cache_key_dir(cache_root, "sm121", "trt10.13")
    sm120_dir.mkdir(parents=True)
    sm121_dir.mkdir(parents=True)

    # Only sm120 exists -> sm121 must NOT load sm120 plan
    (sm120_dir / "kimodo-real-sm120.plan").write_bytes(b"sm120-engine")
    reg_121 = p1.Plane1Registry(
        out_bonsai_dir=tmp_path, plan_cache_dir=cache_root, sm_tag="sm121", trt_version="trt10.13"
    )
    assert reg_121._resolve_plan("kimodo") is None

    # Add valid sm121 plan with SHA-256 sidecar -> resolves
    p121 = sm121_dir / "kimodo-real-sm121.plan"
    p121.write_bytes(b"sm121-engine-v1")
    digest = hashlib.sha256(b"sm121-engine-v1").hexdigest()
    Path(f"{p121}.sha256").write_text(f"{digest}  {p121.name}\n", encoding="utf-8")
    assert reg_121._resolve_plan("kimodo") == str(p121)

    # Tamper bytes without updating .sha256 -> fails closed (returns None)
    p121.write_bytes(b"sm121-corrupted")
    assert reg_121._resolve_plan("kimodo") is None


def test_omitted_images_fail_closed_with_value_error(tmp_path: Path):
    reg = p1.Plane1Registry(out_bonsai_dir=tmp_path, sm_tag="sm89", trt_version="trt10.13")
    with pytest.raises(ValueError, match="required"):
        reg.handle_spatial_depth({})
    with pytest.raises(ValueError, match="required"):
        reg.handle_documents_parse({})
    with pytest.raises(ValueError, match="required"):
        reg.handle_seg_matte({})
    with pytest.raises(ValueError, match="required"):
        reg.handle_flow_interpolate({})
    # Providing only frame0 without frame1 must also fail closed
    tiny_rgb = [[[0, 0, 0]]]
    with pytest.raises(ValueError, match="frame1"):
        reg.handle_flow_interpolate({"frame0": tiny_rgb})


def test_standalone_plane1_server_auth_400_and_503(tmp_path: Path):
    reg = p1.Plane1Registry(out_bonsai_dir=tmp_path, sm_tag="sm89", trt_version="trt10.13")
    srv = p1_serve.create_server("127.0.0.1", 0, registry=reg, api_key="secret-token")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # /health is unauthenticated and reports sm_tag/trt_version
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
            body = json.loads(r.read().decode("utf-8"))
            assert r.status == 200
            assert body["sm_tag"] == "sm89"

        # /v1/plane1/status requires Bearer auth
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/plane1/status")
        assert exc.value.code == 401

        # Omitted image on /v1/spatial/depth returns HTTP 400
        req400 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/spatial/depth",
            data=b"{}",
            headers={"Authorization": "Bearer secret-token", "Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc400:
            urllib.request.urlopen(req400)
        assert exc400.value.code == 400

        # Missing binary/plan on /v1/motion/generate returns HTTP 503
        req503 = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/motion/generate",
            data=b"{}",
            headers={"Authorization": "Bearer secret-token", "Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc503:
            urllib.request.urlopen(req503)
        assert exc503.value.code == 503
    finally:
        srv.shutdown()
        srv.server_close()


def test_c_headers_and_rust_ffi_abi_versions_match():
    bonsai_h = (ROOT / "src/portable/bonsai.h").read_text(encoding="utf-8")
    q4_h = (ROOT / "src/cuda/awzeal_qwen4_v2.h").read_text(encoding="utf-8")
    ple_h = (ROOT / "src/ple/awzeal_ple_cache.h").read_text(encoding="utf-8")
    ffi_rs = (ROOT / "rust/awzeal-d/crates/zeal-ffi/src/ffi.rs").read_text(encoding="utf-8")

    bz_c = int(re.search(r"#define\s+BZ_ABI_VERSION\s+(\d+)", bonsai_h).group(1))
    q4_c = int(re.search(r"#define\s+Q4_ABI_VERSION\s+(\d+)", q4_h).group(1))
    ple_c = int(re.search(r"#define\s+PLE_CACHE_ABI_VERSION\s+(\d+)", ple_h).group(1))

    bz_rs = int(re.search(r"EXPECTED_BZ_ABI_VERSION:\s*c_int\s*=\s*(\d+)", ffi_rs).group(1))
    q4_rs = int(re.search(r"EXPECTED_Q4_ABI_VERSION:\s*c_int\s*=\s*(\d+)", ffi_rs).group(1))
    ple_rs = int(re.search(r"EXPECTED_PLE_CACHE_ABI_VERSION:\s*c_int\s*=\s*(\d+)", ffi_rs).group(1))

    assert bz_c == bz_rs
    assert q4_c == q4_rs
    assert ple_c == ple_rs
