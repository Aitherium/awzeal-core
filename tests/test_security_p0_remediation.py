"""Regression tests for P0-02 (awzeal-core HTTP security hardening)."""

from __future__ import annotations

import ctypes
import json
import os
import re
import stat
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_DIR = REPO_ROOT / "python"
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

import awzeal_serve as srv_mod  # noqa: E402


class _FakeCudaLib:
    def __init__(self) -> None:
        self.saved_bytes = b"KVSTATE_DEMO_123"
        self.restored_bytes: bytes | None = None

        class _Hook:
            def __init__(self, fn):
                self._fn = fn
                self.argtypes = None
                self.restype = None

            def __call__(self, *args):
                return self._fn(*args)

        self.awzeal_cuda_state_size = _Hook(lambda: len(self.saved_bytes))

        def _dump(buf_ptr, sz):
            ctypes.memmove(buf_ptr, self.saved_bytes, min(sz, len(self.saved_bytes)))
            return 0

        def _load(buf_ptr, sz):
            self.restored_bytes = ctypes.string_at(buf_ptr, sz)
            return 0

        self.awzeal_cuda_dump_state = _Hook(_dump)
        self.awzeal_cuda_load_state = _Hook(_load)


class _FakeEmbedEngine:
    def __init__(self, slab_dir: Path) -> None:
        self.slab_dir = slab_dir
        self.ready = False
        self.calls: list[dict] = []

    def resolve_ontology(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "tenant_id": kwargs["tenant_id"],
            "n_terms": 1,
            "kernel_us": 10,
            "matches": [{"term_id": 0, "name": "ok"}],
            "needs_clarification": False,
        }


class _FakeEditBank:
    def __init__(self) -> None:
        self._items: dict[str, dict] = {}

    def count(self) -> int:
        return len(self._items)

    def delete(self, eid):
        if eid is None:
            n = len(self._items)
            self._items.clear()
            return n
        return 1 if self._items.pop(eid, None) is not None else 0


class _StubEngine:
    def __init__(self, slab_dir: Path, world_dir: Path) -> None:
        self.alias = "stub-model"
        self.extra_aliases: list[str] = []
        self.model_path = "/models/stub.gguf"
        self.mmproj_path = None
        self.mmproj_ready = False
        self.ctx = 4096
        self.threads = 2
        self.arena_used_mb = 16
        self.load_ms = 1.0
        self.vocab_size = 1000
        self.num_slots = 2
        self._lock = threading.Lock()
        self._cuda_lib = _FakeCudaLib()
        self._embed_engine = _FakeEmbedEngine(slab_dir)
        self._world_model = srv_mod.WorldModelEngine(str(world_dir))
        self._edit_bank = _FakeEditBank()
        self._slot_meta = {
            i: {"id": i, "state": "idle", "filename": None, "bytes": 0}
            for i in range(self.num_slots)
        }

    def add_edit(self, **kwargs):
        self._edit_bank._items["e1"] = kwargs
        return {"id": "e1", "total_edits": self._edit_bank.count()}


def _http_call(
    base: str,
    path: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict, dict]:
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(f"{base}{path}", data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            raw = resp.read()
            body = json.loads(raw.decode("utf-8")) if raw else {}
            return resp.status, body, dict(resp.headers.items())
    except urllib.error.HTTPError as e:
        raw = e.read()
        body = json.loads(raw.decode("utf-8")) if raw else {}
        return e.code, body, dict(e.headers.items())


def test_default_bind_hosts_are_loopback():
    for fname in ("awzeal_qwen4_v2_serve.py", "awzeal_embed_serve.py", "awzeal_serve.py"):
        src = (PY_DIR / fname).read_text(encoding="utf-8")
        m = re.search(r'add_argument\(\s*"--host"[^)]*default\s*=\s*"([^"]+)"', src)
        assert m is not None, f"Missing --host default in {fname}"
        assert m.group(1) == "127.0.0.1", f"{fname} defaulted --host to {m.group(1)!r}"


def test_bearer_auth_enforced_when_token_set_and_auto_generated_on_non_loopback(
    tmp_path, monkeypatch
):
    slab_dir = tmp_path / "slabs"
    world_dir = tmp_path / "world"
    state_dir = tmp_path / "state"
    slab_dir.mkdir()
    world_dir.mkdir()
    monkeypatch.setenv("AWZEAL_STATE_DIR", str(state_dir))
    monkeypatch.delenv("AWZEAL_API_TOKEN", raising=False)
    monkeypatch.delenv("AWZEAL_API_TOKEN_FILE", raising=False)

    # 1. Non-loopback binding auto-generates 0600 token file and requires Bearer auth
    eng = _StubEngine(slab_dir, world_dir)
    handler_cls = srv_mod.make_handler(eng, bind_host="0.0.0.0")
    token_file = state_dir / "api.token"
    assert token_file.is_file()
    assert stat.S_IMODE(os.stat(state_dir).st_mode) == 0o700
    assert stat.S_IMODE(os.stat(token_file).st_mode) == 0o600
    generated_tok = token_file.read_text(encoding="utf-8").strip()
    assert len(generated_tok) >= 32

    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        # /health stays reachable without auth
        st, body, _ = _http_call(base, "/health")
        assert st == 200 and body["ok"] is True

        # Protected endpoints fail with 401 without Bearer token or with wrong token
        for method, path, payload in (
            ("GET", "/v1/models", None),
            ("POST", "/v1/edits", {"subject": "x", "prompt": "p", "answer": "a"}),
            ("DELETE", "/v1/edits", None),
            ("POST", "/a2a/rpc", {"jsonrpc": "2.0", "id": 1, "method": "agent/status"}),
        ):
            st, _, _ = _http_call(base, path, method=method, payload=payload)
            assert st == 401, f"Expected 401 unauthenticated for {method} {path}, got {st}"
            st_bad, _, _ = _http_call(
                base, path, method=method, payload=payload,
                headers={"Authorization": "Bearer wrong-token"},
            )
            assert st_bad == 401

        # Valid auto-generated Bearer token succeeds
        auth_hdr = {"Authorization": f"Bearer {generated_tok}"}
        st_ok, _, _ = _http_call(base, "/v1/models", headers=auth_hdr)
        assert st_ok == 200
        st_rpc, _, _ = _http_call(
            base, "/a2a/rpc", method="POST",
            payload={"jsonrpc": "2.0", "id": 1, "method": "agent/status"},
            headers=auth_hdr,
        )
        assert st_rpc == 200
    finally:
        srv.shutdown()
        srv.server_close()

    # 2. Explicit AWZEAL_API_TOKEN enforced even on loopback 127.0.0.1
    monkeypatch.setenv("AWZEAL_API_TOKEN", "explicit-loopback-secret-123456")
    srv2 = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng, bind_host="127.0.0.1"))
    t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
    t2.start()
    base2 = f"http://127.0.0.1:{srv2.server_address[1]}"
    try:
        st_no, _, _ = _http_call(base2, "/v1/models")
        assert st_no == 401
        st_yes, _, _ = _http_call(
            base2, "/v1/models",
            headers={"Authorization": "Bearer explicit-loopback-secret-123456"},
        )
        assert st_yes == 200
    finally:
        srv2.shutdown()
        srv2.server_close()


def test_ontology_resolve_blocks_signature_bypass_pubkey_override_and_path_escape(
    tmp_path, monkeypatch
):
    slab_dir = tmp_path / "slabs"
    world_dir = tmp_path / "world"
    slab_dir.mkdir()
    world_dir.mkdir()
    (slab_dir / "acme.ont.bin").write_bytes(b"slab-placeholder")
    monkeypatch.delenv("AWZEAL_API_TOKEN", raising=False)
    monkeypatch.setenv("AWZEAL_ONTOLOGY_SLAB_DIR", str(slab_dir))

    eng = _StubEngine(slab_dir, world_dir)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        # 1. require_signature: false -> 403
        st, _, _ = _http_call(
            base, "/v1/ontology/resolve", method="POST",
            payload={"tenant_id": "acme", "require_signature": False},
        )
        assert st == 403
        assert eng._embed_engine.calls == []

        # 2. caller-supplied expected_pubkey_hex -> 403
        st, _, _ = _http_call(
            base, "/v1/ontology/resolve", method="POST",
            payload={"tenant_id": "acme", "expected_pubkey_hex": "aa" * 32},
        )
        assert st == 403
        assert eng._embed_engine.calls == []

        # 3. arbitrary filesystem slab_path outside slab_dir -> 403
        for bad_path in ("/etc/passwd", str(tmp_path / "outside.bin"), "../outside.bin"):
            st, _, _ = _http_call(
                base, "/v1/ontology/resolve", method="POST",
                payload={"tenant_id": "acme", "slab_path": bad_path},
            )
            assert st == 403, f"Expected 403 for slab_path={bad_path!r}, got {st}"
        assert eng._embed_engine.calls == []

        # 4. valid slab_path inside slab_dir -> 200 (require_signature=True, pubkey=None)
        st, body, _ = _http_call(
            base, "/v1/ontology/resolve", method="POST",
            payload={"tenant_id": "acme", "slab_path": "acme.ont.bin"},
        )
        assert st == 200 and body["tenant_id"] == "acme"
        assert len(eng._embed_engine.calls) == 1
        call = eng._embed_engine.calls[0]
        assert call["require_signature"] is True
        assert call["expected_pubkey_hex"] is None
        assert Path(call["slab_path"]).resolve().is_relative_to(slab_dir.resolve())
    finally:
        srv.shutdown()
        srv.server_close()


def test_world_load_confines_dir_to_allowlisted_root(tmp_path, monkeypatch):
    slab_dir = tmp_path / "slabs"
    world_root = tmp_path / "world_models"
    sub_dir = world_root / "tenant_a"
    outside_dir = tmp_path / "evil_write_target"
    slab_dir.mkdir()
    sub_dir.mkdir(parents=True)
    outside_dir.mkdir()

    monkeypatch.delenv("AWZEAL_API_TOKEN", raising=False)
    monkeypatch.setenv("AWZEAL_WORLD_MODEL_ROOT", str(world_root))

    eng = _StubEngine(slab_dir, world_root)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        # Escaping paths rejected with 403 and _dir never mutated
        for bad_dir in (str(outside_dir), "/etc", "../evil_write_target"):
            st, _, _ = _http_call(
                base, "/v1/world/load", method="POST",
                payload={"dir": bad_dir},
            )
            assert st == 403, f"Expected 403 for dir={bad_dir!r}, got {st}"
            assert eng._world_model._dir == world_root

        # Confined subdirectory inside world_root succeeds
        st, _, _ = _http_call(
            base, "/v1/world/load", method="POST",
            payload={"dir": str(sub_dir)},
        )
        assert st == 200
        assert eng._world_model._dir == sub_dir.resolve()
    finally:
        srv.shutdown()
        srv.server_close()


def test_slots_use_0700_state_dir_0600_files_and_strict_validation(tmp_path, monkeypatch):
    slab_dir = tmp_path / "slabs"
    world_dir = tmp_path / "world"
    state_dir = tmp_path / "user_state"
    slab_dir.mkdir()
    world_dir.mkdir()

    monkeypatch.delenv("AWZEAL_API_TOKEN", raising=False)
    monkeypatch.delenv("AWZEAL_SLOTS_DIR", raising=False)
    monkeypatch.setenv("AWZEAL_STATE_DIR", str(state_dir))

    eng = _StubEngine(slab_dir, world_dir)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        # Strict slot-ID regex rejects non-digits, signs, traversal
        for bad_id in ("-1", "+0", "0abc", "..", "0/../../etc"):
            st, _, _ = _http_call(base, f"/slots/{bad_id}?action=save", method="POST", payload={})
            assert st == 400, f"Expected 400 for slot_id={bad_id!r}, got {st}"

        # Traversal filenames rejected
        for bad_name in ("../escape.aqkv", "/tmp/pwn.aqkv", ".hidden"):
            st, _, _ = _http_call(
                base, "/slots/0?action=save", method="POST",
                payload={"filename": bad_name},
            )
            assert st == 400, f"Expected 400 for filename={bad_name!r}, got {st}"

        # Valid save writes to 0700 state_dir/slots with 0600 perms (never /tmp/awzeal_slots)
        st, body, _ = _http_call(base, "/slots/0?action=save", method="POST", payload={})
        assert st == 200 and body["status"] == "saved"
        slot_dir = state_dir / "slots"
        slot_file = slot_dir / "slot0.aqkv"
        assert slot_file.is_file()
        assert stat.S_IMODE(os.stat(slot_dir).st_mode) == 0o700
        assert stat.S_IMODE(os.stat(slot_file).st_mode) == 0o600

        # Valid restore succeeds
        st_r, body_r, _ = _http_call(base, "/slots/0?action=restore", method="POST", payload={})
        assert st_r == 200 and body_r["status"] == "restored"
        assert eng._cuda_lib.restored_bytes == eng._cuda_lib.saved_bytes

        # World-readable slot file refused on restore
        os.chmod(slot_file, 0o644)
        st_bad, _, _ = _http_call(base, "/slots/0?action=restore", method="POST", payload={})
        assert st_bad == 403
    finally:
        srv.shutdown()
        srv.server_close()


def test_a2a_rpc_never_emits_wildcard_cors_and_enforces_allowlist(tmp_path, monkeypatch):
    slab_dir = tmp_path / "slabs"
    world_dir = tmp_path / "world"
    slab_dir.mkdir()
    world_dir.mkdir()
    monkeypatch.delenv("AWZEAL_API_TOKEN", raising=False)
    monkeypatch.delenv("AWZEAL_A2A_ALLOWED_ORIGINS", raising=False)

    eng = _StubEngine(slab_dir, world_dir)
    srv = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        srv_mod.make_handler(eng, allowed_origins={"https://portal.aitherium.com"}),
    )
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        # POST /a2a/rpc from evil origin -> rejected by browser CSRF guard (403) without ACAO
        st, _, hdrs = _http_call(
            base, "/a2a/rpc", method="POST",
            payload={"jsonrpc": "2.0", "id": 1, "method": "agent/status"},
            headers={"Origin": "https://evil.example"},
        )
        assert st == 403
        assert hdrs.get("Access-Control-Allow-Origin") is None

        # OPTIONS preflight from untrusted origin -> 403 without ACAO
        st_opt, _, hdrs_opt = _http_call(
            base, "/a2a/rpc", method="OPTIONS",
            headers={"Origin": "https://evil.example"},
        )
        assert st_opt == 403
        assert hdrs_opt.get("Access-Control-Allow-Origin") is None

        # OPTIONS + POST from explicitly allowlisted origin -> exact origin (not '*')
        st_ok, _, hdrs_ok = _http_call(
            base, "/a2a/rpc", method="OPTIONS",
            headers={"Origin": "https://portal.aitherium.com"},
        )
        assert st_ok == 204
        assert hdrs_ok.get("Access-Control-Allow-Origin") == "https://portal.aitherium.com"
    finally:
        srv.shutdown()
        srv.server_close()


def test_is_loopback_host_fails_closed_on_empty_and_requires_token(tmp_path, monkeypatch):
    assert srv_mod._is_loopback_host("") is False
    assert srv_mod._is_loopback_host(None) is False
    assert srv_mod._is_loopback_host("   ") is False
    assert srv_mod._is_loopback_host("0.0.0.0") is False
    assert srv_mod._is_loopback_host("::") is False
    assert srv_mod._is_loopback_host("127.0.0.1") is True
    assert srv_mod._is_loopback_host("::1") is True
    assert srv_mod._is_loopback_host("[::1]") is True
    assert srv_mod._is_loopback_host("localhost") is True

    state_dir = tmp_path / "empty_host_state"
    monkeypatch.setenv("AWZEAL_STATE_DIR", str(state_dir))
    monkeypatch.delenv("AWZEAL_API_TOKEN", raising=False)
    monkeypatch.delenv("AWZEAL_API_TOKEN_FILE", raising=False)

    tok = srv_mod._resolve_api_token(bind_host="")
    assert tok is not None and len(tok) >= 32
    assert (state_dir / "api.token").is_file()
    assert stat.S_IMODE(os.stat(state_dir / "api.token").st_mode) == 0o600


def test_ensure_private_dir_mode_refuses_writable_and_warns_otherwise(
    tmp_path, monkeypatch, capsys
):
    if os.name == "nt":
        return

    insecure_dir = tmp_path / "world_writable"
    insecure_dir.mkdir()
    os.chmod(insecure_dir, 0o777)

    readonly_shared_dir = tmp_path / "root_like_secrets"
    readonly_shared_dir.mkdir()
    os.chmod(readonly_shared_dir, 0o755)

    def _deny_chmod(path, mode):
        raise PermissionError(f"Operation not permitted: {path}")

    monkeypatch.setattr(os, "chmod", _deny_chmod)

    # Non-sticky group/world-writable dir MUST fail closed with PermissionError
    with pytest.raises(PermissionError, match="Refusing insecure directory permissions"):
        srv_mod._ensure_private_dir_mode(insecure_dir)

    # Non-group/world-writable dir emits stderr warning instead of silently passing
    srv_mod._ensure_private_dir_mode(readonly_shared_dir)
    captured = capsys.readouterr()
    assert "[awzeal-serve] WARN: could not chmod 0700" in captured.err


def test_slots_reject_intra_dir_symlink_and_cleanup_temp_on_error(tmp_path, monkeypatch):
    slab_dir = tmp_path / "slabs"
    world_dir = tmp_path / "world"
    state_dir = tmp_path / "slot_state"
    slab_dir.mkdir()
    world_dir.mkdir()

    monkeypatch.delenv("AWZEAL_API_TOKEN", raising=False)
    monkeypatch.delenv("AWZEAL_SLOTS_DIR", raising=False)
    monkeypatch.setenv("AWZEAL_STATE_DIR", str(state_dir))

    eng = _StubEngine(slab_dir, world_dir)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        slot_dir = state_dir / "slots"
        slot_dir.mkdir(parents=True, mode=0o700)
        os.chmod(slot_dir, 0o700)
        target = slot_dir / "target.aqkv"
        target.write_bytes(b"SENSITIVE_TARGET")
        os.chmod(target, 0o600)
        link = slot_dir / "slot0.aqkv"
        os.symlink(target, link)

        # Intra-directory symlink MUST be rejected with 403 on both restore and save
        st_restore, _, _ = _http_call(
            base, "/slots/0?action=restore", method="POST", payload={}
        )
        assert st_restore == 403
        st_save, _, _ = _http_call(
            base, "/slots/0?action=save", method="POST", payload={}
        )
        assert st_save == 403
        assert target.read_bytes() == b"SENSITIVE_TARGET"

        # If os.replace raises during save, temp file MUST be unlinked (no leak)
        link.unlink()

        def _fail_replace(src, dst):
            raise OSError("simulated replace failure")

        monkeypatch.setattr(os, "replace", _fail_replace)
        with pytest.raises((urllib.error.URLError, OSError)):
            _http_call(base, "/slots/0?action=save", method="POST", payload={})
        assert list(slot_dir.glob("*.tmp")) == []
    finally:
        srv.shutdown()
        srv.server_close()


def _open_fds_under(root: Path) -> dict[int, str] | None:
    """Return open /proc/self/fd entries pointing inside root, or None if unsupported."""
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.is_dir():
        return None
    prefix = str(root.resolve())
    found: dict[int, str] = {}
    for name in os.listdir(fd_dir):
        try:
            target = os.readlink(fd_dir / name)
        except OSError:
            continue
        if target == prefix or target.startswith(prefix + os.sep):
            found[int(name)] = target
    return found


def test_slots_restore_rejects_subdir_and_never_leaks_fd_on_error(tmp_path, monkeypatch):
    slab_dir = tmp_path / "slabs"
    world_dir = tmp_path / "world"
    state_dir = tmp_path / "slot_fd_state"
    slab_dir.mkdir()
    world_dir.mkdir()

    monkeypatch.delenv("AWZEAL_API_TOKEN", raising=False)
    monkeypatch.delenv("AWZEAL_SLOTS_DIR", raising=False)
    monkeypatch.setenv("AWZEAL_STATE_DIR", str(state_dir))

    slot_dir = state_dir / "slots"
    slot_dir.mkdir(parents=True, mode=0o700)
    if os.name != "nt":
        os.chmod(state_dir, 0o700)
        os.chmod(slot_dir, 0o700)

    subdir = slot_dir / "subdir_slot"
    subdir.mkdir(mode=0o700)
    good_file = slot_dir / "slot0.aqkv"
    good_file.write_bytes(b"KVSTATE_DEMO_123")
    if os.name != "nt":
        os.chmod(good_file, 0o600)

    proc_fd_dir = Path("/proc/self/fd")
    has_proc_fd = proc_fd_dir.is_dir()
    baseline_fd_count = len(os.listdir(proc_fd_dir)) if has_proc_fd else 0

    eng = _StubEngine(slab_dir, world_dir)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        # 1. Restoring a subdirectory inside slot_dir returns HTTP 403 and leaks 0 open fds
        pre_burst_fds = len(os.listdir(proc_fd_dir)) if has_proc_fd else 0
        for _ in range(5):
            st, body, _ = _http_call(
                base,
                "/slots/0?action=restore",
                method="POST",
                payload={"filename": "subdir_slot"},
            )
            assert st == 403
            assert "non-regular" in str(body.get("error", ""))
        if has_proc_fd:
            assert _open_fds_under(slot_dir) == {}
            assert len(os.listdir(proc_fd_dir)) <= pre_burst_fds

        # 2. If os.fdopen raises, os.close(fd) MUST be called and 0 fds leak
        opened_fds: list[int] = []
        closed_fds: list[int] = []
        real_close = os.close

        def _spy_close(fd: int) -> None:
            closed_fds.append(fd)
            real_close(fd)

        def _fail_fdopen(fd: int, *args, **kwargs):
            opened_fds.append(fd)
            raise OSError("simulated fdopen failure")

        with monkeypatch.context() as mp:
            mp.setattr(os, "close", _spy_close)
            mp.setattr(os, "fdopen", _fail_fdopen)
            with pytest.raises((urllib.error.URLError, OSError)):
                _http_call(
                    base,
                    "/slots/0?action=restore",
                    method="POST",
                    payload={"filename": "slot0.aqkv"},
                )

        assert len(opened_fds) == 1
        assert opened_fds[0] in closed_fds
        if has_proc_fd:
            assert _open_fds_under(slot_dir) == {}
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)

    if has_proc_fd:
        assert _open_fds_under(slot_dir) == {}
        deadline = time.monotonic() + 1.0
        while len(os.listdir(proc_fd_dir)) > baseline_fd_count and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(os.listdir(proc_fd_dir)) <= baseline_fd_count


def test_ontology_resolve_rejects_non_true_require_signature_variants(tmp_path, monkeypatch):
    slab_dir = tmp_path / "slabs"
    world_dir = tmp_path / "world"
    slab_dir.mkdir()
    world_dir.mkdir()
    (slab_dir / "acme.ont.bin").write_bytes(b"slab-placeholder")

    monkeypatch.delenv("AWZEAL_API_TOKEN", raising=False)
    monkeypatch.setenv("AWZEAL_ONTOLOGY_SLAB_DIR", str(slab_dir))

    eng = _StubEngine(slab_dir, world_dir)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        # Non-True values (including truthy strings/ints) MUST fail closed with 403
        for bad_val in ("false", "0", 0, None, False, "", "no", 1, "true"):
            st, _, _ = _http_call(
                base,
                "/v1/ontology/resolve",
                method="POST",
                payload={"tenant_id": "acme", "require_signature": bad_val},
            )
            assert st == 403, f"Expected 403 for require_signature={bad_val!r}, got {st}"
        assert eng._embed_engine.calls == []

        # Explicit boolean True succeeds with HTTP 200
        st_true, body_true, _ = _http_call(
            base,
            "/v1/ontology/resolve",
            method="POST",
            payload={
                "tenant_id": "acme",
                "slab_path": "acme.ont.bin",
                "require_signature": True,
            },
        )
        assert st_true == 200 and body_true["tenant_id"] == "acme"

        # Omitted require_signature key succeeds with HTTP 200
        st_omit, body_omit, _ = _http_call(
            base,
            "/v1/ontology/resolve",
            method="POST",
            payload={"tenant_id": "acme", "slab_path": "acme.ont.bin"},
        )
        assert st_omit == 200 and body_omit["tenant_id"] == "acme"

        assert len(eng._embed_engine.calls) == 2
        for call in eng._embed_engine.calls:
            assert call["require_signature"] is True
            assert call["expected_pubkey_hex"] is None
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=5)
