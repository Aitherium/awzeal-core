"""Unit and integration tests for M4: Hosted Multi-Tenant LoRA Hot-Swap in awzeal_serve.py."""

from __future__ import annotations

import ctypes
import hashlib
import json
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_DIR = REPO_ROOT / "python"
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

import awzeal_serve as srv_mod
from awzeal_lora_gguf import write_lora_gguf


def _write_test_gguf(path: Path, *, rank: int = 4, dim: int = 32, seed: int = 1) -> Path:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((rank, dim)).astype(np.float32) * 0.05
    b = rng.standard_normal((dim, rank)).astype(np.float32) * 0.05
    return write_lora_gguf(
        path,
        [(0, "attn_q", a, b)],
        alpha=float(rank * 2),
        architecture="mistral3",
        dtype="f16",
    )


def _write_test_safetensors_dir(dir_path: Path, *, rank: int = 4, dim: int = 32, seed: int = 11) -> Path:
    dir_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    tensors = {
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": (
            rng.standard_normal((rank, dim)).astype(np.float16)
        ),
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": (
            rng.standard_normal((dim, rank)).astype(np.float16)
        ),
        "base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight": (
            rng.standard_normal((rank, dim)).astype(np.float16)
        ),
        "base_model.model.model.layers.0.mlp.gate_proj.lora_B.weight": (
            rng.standard_normal((dim, rank)).astype(np.float16)
        ),
    }
    offset = 0
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    blobs: list[bytes] = []
    for k, arr in tensors.items():
        raw = np.ascontiguousarray(arr, dtype="<f2").tobytes()
        header[k] = {
            "dtype": "F16",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    st_path = dir_path / "adapter_model.safetensors"
    with open(st_path, "wb") as fp:
        fp.write(struct.pack("<Q", len(hdr_bytes)))
        fp.write(hdr_bytes)
        fp.writelines(blobs)
    (dir_path / "adapter_config.json").write_text(
        json.dumps({"r": rank, "lora_alpha": float(rank * 2), "model_type": "mistral3"}),
        encoding="utf-8",
    )
    return dir_path


class MockCudaLib:
    """Thread-safe mock CUDA library recording LoRA slot register/set_scale/clear/batch calls."""

    def __init__(self, *, vram_per_adapter_bytes: int = 122 * 1024 * 1024, num_slots: int = 4) -> None:
        self._lock = threading.Lock()
        self.vram_per_adapter_bytes = vram_per_adapter_bytes
        self.num_slots = num_slots
        self.calls: list[tuple[Any, ...]] = []
        self.scales: dict[int, float] = {}
        self.registered: dict[int, tuple[float, int]] = {}
        self.tensors: dict[int, list[tuple[int, int]]] = {}
        self.clear_calls: int = 0
        self.base_load_calls: int = 0
        self.molora_enabled: int = 0
        self.step_gate: threading.Event | None = None
        self.step_entered: threading.Event | None = None
        self._pending_batch: list[tuple[int, int]] = []
        self._step_calls: int = 0

    def awzeal_cuda_load_unified(self, *args: Any) -> int:
        self.base_load_calls += 1
        return 0

    def awzeal_cuda_num_slots(self) -> int:
        return self.num_slots

    def awzeal_cuda_lora_register(self, aid: int, alpha: Any, rank: int) -> int:
        al = float(alpha.value if hasattr(alpha, "value") else alpha)
        with self._lock:
            self.calls.append(("register", int(aid), al, int(rank)))
            self.registered[int(aid)] = (al, int(rank))
            self.scales[int(aid)] = 0.0
            self.tensors[int(aid)] = []
        return 0

    def awzeal_cuda_lora_set_tensor_f16(
        self, aid: int, layer: int, target_id: int, *args: Any
    ) -> int:
        with self._lock:
            self.calls.append(("set_tensor_f16", int(aid), int(layer), int(target_id)))
            self.tensors.setdefault(int(aid), []).append((int(layer), int(target_id)))
        return 0

    def awzeal_cuda_lora_set_tensor(
        self, aid: int, layer: int, target_id: int, *args: Any
    ) -> int:
        with self._lock:
            self.calls.append(("set_tensor", int(aid), int(layer), int(target_id)))
            self.tensors.setdefault(int(aid), []).append((int(layer), int(target_id)))
        return 0

    def awzeal_cuda_lora_set_scale(self, aid: int, scale: Any) -> int:
        sc = float(scale.value if hasattr(scale, "value") else scale)
        with self._lock:
            self.calls.append(("set_scale", int(aid), sc))
            self.scales[int(aid)] = sc
        return 0

    def awzeal_cuda_lora_clear(self) -> None:
        with self._lock:
            self.calls.append(("clear",))
            self.clear_calls += 1
            self.scales.clear()
            self.registered.clear()
            self.tensors.clear()

    def awzeal_cuda_lora_vram_bytes(self, aid: int) -> int:
        with self._lock:
            if int(aid) not in self.registered:
                return 0
            return self.vram_per_adapter_bytes

    def awzeal_cuda_molora_enable(self, on: int) -> int:
        with self._lock:
            self.molora_enabled = int(on)
        return 0

    def awzeal_cuda_slot_reset(self, slot: int) -> int:
        with self._lock:
            self.calls.append(("slot_reset", int(slot)))
        return 0

    def awzeal_cuda_slot_prefill(
        self, slot: int, x_ptr: Any, cn: int, pos: int, want: int, first_id_ptr: Any
    ) -> int:
        if want:
            first_id_ptr[0] = 77
        return 0

    def awzeal_cuda_batch_step_sample_launch(
        self, x_ptr: Any, slots_u32: Any, pos_u32: Any, b_cnt: int, samp_ctrl: Any, need_sample: int
    ) -> int:
        self._pending_batch = [(int(slots_u32[i]), int(pos_u32[i])) for i in range(int(b_cnt))]
        if self.step_entered is not None:
            self.step_entered.set()
        if self.step_gate is not None:
            self.step_gate.wait(timeout=5.0)
        return 0

    def awzeal_cuda_batch_step_sample_sync(self, b_cnt: int, out_ids: Any) -> int:
        self._step_calls += 1
        for i in range(int(b_cnt)):
            out_ids[i] = 2  # EOS after 1 token so requests finish cleanly
        return 0


class MockCpuLib:
    """Mock bonsai.c library supporting CPU LoRA calls and deterministic tokenization."""

    def __init__(self, *, vocab_map: dict[int, bytes] | None = None) -> None:
        self._lock = threading.Lock()
        self.calls: list[tuple[Any, ...]] = []
        self.scales: dict[int, float] = {}
        self.clear_calls: int = 0
        self.bz_init_calls: int = 0
        self.vocab_map = vocab_map or {77: b"ok", 2: b""}

    def bz_init(self, *args: Any) -> int:
        self.bz_init_calls += 1
        return 0

    def bz_reset(self) -> int:
        return 0

    def bz_begin(self, prompt: bytes, think: int) -> int:
        return 4

    def bz_next(self, buf: Any, cap: int) -> int:
        return -1

    def bz_end(self) -> int:
        return 0

    def bz_stat(self, idx: int) -> int:
        return 0

    def bz_token_id(self, tok: bytes) -> int:
        if tok in (b"<|im_end|>", b"<|endoftext|>", b"</s>"):
            return 2
        if tok == b"<|im_start|>":
            return 100
        if tok == b"<think>":
            return 101
        if tok == b"</think>":
            return 102
        return -1

    def bz_tokenize(self, raw_bytes: bytes, n_bytes: int, out_arr: Any, cap: int) -> int:
        # Deterministic byte-chunk tokenization
        s = raw_bytes[:n_bytes].decode("utf-8", errors="replace")
        toks = [10 + (ord(c) % 50) for c in s[: max(1, min(cap, len(s)))]]
        for i, tid in enumerate(toks):
            out_arr[i] = tid
        return len(toks)

    def bz_embed_ids(self, ids: Any, n: int, out_x: Any) -> int:
        return 32

    def bz_piece(self, tid: int, buf: Any, cap: int) -> int:
        raw = self.vocab_map.get(int(tid), b"w")
        n = min(len(raw), cap)
        ctypes.memmove(buf, raw, n)
        return n

    def bz_chat_ids(self, prompt: bytes, think: int, out_arr: Any, cap: int) -> int:
        out_arr[0] = 10
        out_arr[1] = 11
        return 2

    def bz_eval(self, ids: Any, n: int, pos: int, want: int) -> int:
        return 1

    def bz_argmax(self, logits: Any) -> int:
        return 77

    def bz_lora_register(self, aid: int, alpha: Any, rank: int) -> int:
        al = float(alpha.value if hasattr(alpha, "value") else alpha)
        with self._lock:
            self.calls.append(("bz_register", int(aid), al, int(rank)))
            self.scales[int(aid)] = 0.0
        return 0

    def bz_lora_set_tensor(self, aid: int, layer: int, target_id: int, *args: Any) -> int:
        with self._lock:
            self.calls.append(("bz_set_tensor", int(aid), int(layer), int(target_id)))
        return 0

    def bz_lora_set_scale(self, aid: int, scale: Any) -> int:
        sc = float(scale.value if hasattr(scale, "value") else scale)
        with self._lock:
            self.calls.append(("bz_set_scale", int(aid), sc))
            self.scales[int(aid)] = sc
        return 0

    def bz_lora_clear_all(self) -> None:
        with self._lock:
            self.calls.append(("bz_clear_all",))
            self.clear_calls += 1
            self.scales.clear()


def _make_mock_engine(
    tmp_path: Path,
    *,
    cuda_lib: MockCudaLib | None = None,
    cpu_lib: MockCpuLib | None = None,
    max_slots: int = 8,
    vram_budget_mb: int = 1024,
    start_batch: bool = False,
) -> srv_mod.AwzealBonsaiEngine:
    eng = object.__new__(srv_mod.AwzealBonsaiEngine)
    eng.lib = cpu_lib if cpu_lib is not None else MockCpuLib()
    eng._cuda_lib = cuda_lib
    eng._lock = threading.RLock()
    eng._stop = False
    eng._slot_cache_lock = threading.Lock()
    eng._slot_cached_ids = {}
    eng._slot_cached_lora = {}
    eng._slot_last_reused = {}
    eng._lora_adapters = []
    eng._lora_keepalive = []
    eng._lora_default_scales = {}
    eng._lora_active_scales = {}
    eng._molora_router = None
    eng._molora_active = False
    eng._hf_tokenizer = None
    eng._tokenizer_json_path = None
    eng._is_mistral3 = False
    eng._special_ids = {}
    eng._control_piece_map = {}
    eng._piece_cache = {}
    eng._eos_ids = {2}
    eng._turn_replay_cache = srv_mod._AssistantTurnReplayCache(max_entries=16)
    eng.interactive_preempt = True
    eng._on_bg_preempt = None
    eng.draft_url = ""
    eng.draft_k = 4
    eng.alias = "aithercore-14b-spine-v2.1"
    eng.extra_aliases = []
    eng.compat_aliases = []
    eng.ctx = 4096
    eng.n_ctx_train = 32768
    eng.kv_quant = "tq2"
    eng.kv_bytes_per_token = 4224
    eng.kv_fp16_bytes_per_token = 32768
    eng.kv_total_bytes = 4096 * 4224
    eng.has_yarn = False
    eng.rope_scaling = "none"
    eng.threads = 2
    eng.arena_used_mb = 64.0
    eng.load_ms = 12.0
    eng.vocab_size = 131072
    eng.model_path = str(tmp_path / "AitherCore-14B-Spine-v2.1-Hadamard-Mixed.gguf")
    eng.mmproj_ready = False
    eng.mmproj_path = None
    eng.num_slots = cuda_lib.num_slots if cuda_lib is not None else 4
    eng._edit_bank = srv_mod.EditBank(None)
    eng._world_model = srv_mod.WorldModelEngine(None)
    eng._embed_engine = None
    eng._whisper_engine = None
    eng._phoneme_engine = None
    eng._kokoro_engine = None
    eng._chatterbox_engine = None
    eng._sana_engine = None
    eng._acestep_engine = None
    eng._plane1_registry = None
    eng._slot_meta = {i: {"id": i, "state": "idle", "filename": None, "bytes": 0} for i in range(eng.num_slots)}
    eng._mux_sessions = {}
    eng._ensure_lora_cache_state()
    eng.configure_lora_cache(max_slots=max_slots, vram_budget_mb=vram_budget_mb, pin_wait_s=0.15)
    eng._batch_ready = False
    if start_batch and cuda_lib is not None:
        eng._start_batch_scheduler()
        eng._batch_ready = True
    return eng


def _http_call(
    base: str,
    path: str,
    *,
    method: str = "GET",
    payload: Any = None,
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
) -> tuple[int, Any, dict[str, str]]:
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(f"{base}{path}", data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            body = json.loads(raw.decode("utf-8")) if raw else {}
            return resp.status, body, dict(resp.headers.items())
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
        except (json.JSONDecodeError, UnicodeDecodeError):
            body = {"raw": raw.decode("utf-8", errors="replace")}
        return exc.code, body, dict(exc.headers.items())


def test_backward_compatibility_loopback_and_single_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWZEAL_API_TOKEN", raising=False)
    monkeypatch.delenv("AWZEAL_TENANT_ACL_FILE", raising=False)
    monkeypatch.delenv("AWZEAL_TENANT_ACLS_JSON", raising=False)
    monkeypatch.delenv("AWZEAL_TENANT_HMAC_SECRET", raising=False)
    monkeypatch.delenv("AWZEAL_TRUST_TENANT_HEADER", raising=False)

    p0 = _write_test_gguf(tmp_path / "alpha.gguf", seed=1)
    cuda = MockCudaLib()
    eng = _make_mock_engine(tmp_path, cuda_lib=cuda)
    eng.attach_lora(f"alpha={p0}")

    calls: list[dict[str, Any]] = []

    def _fake_gen(messages, **kwargs):
        calls.append({"messages": messages, **kwargs})
        yield "hello", 10, 1, 0.01, 0.02

    eng.generate_stream = _fake_gen  # type: ignore[method-assign]
    plane = srv_mod.AwzealControlPlane(eng)

    # 1. Loopback open mode
    srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng, control_plane=plane, bind_host="127.0.0.1"))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        st, body, _ = _http_call(base, "/lora-adapters")
        assert st == 200 and len(body) == 1 and body[0]["alias"] == "alpha"

        st, body, _ = _http_call(
            base,
            "/v1/chat/completions",
            method="POST",
            payload={"model": "alpha", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
        )
        assert st == 200 and body["choices"][0]["message"]["content"] == "hello"
        assert calls[-1]["lora_key"] == ((0, 1.0),)

        st, body, _ = _http_call(
            base,
            "/v1/completions",
            method="POST",
            payload={"model": "alpha", "prompt": "hi", "max_tokens": 8},
        )
        assert st == 200 and body["object"] == "text_completion"
        assert body["choices"][0]["text"] == "hello"
    finally:
        srv.shutdown()
        srv.server_close()


    # 2. Single-token AWZEAL_API_TOKEN mode
    monkeypatch.setenv("AWZEAL_API_TOKEN", "legacy-single-tok-xyz")
    srv2 = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng, control_plane=plane, bind_host="127.0.0.1"))
    th2 = threading.Thread(target=srv2.serve_forever, daemon=True)
    th2.start()
    base2 = f"http://127.0.0.1:{srv2.server_address[1]}"
    try:
        st_unauth, _, _ = _http_call(base2, "/v1/models")
        assert st_unauth == 401
        st_ok, _, _ = _http_call(
            base2,
            "/v1/chat/completions",
            method="POST",
            payload={"model": "aithercore-14b-spine-v2.1", "lora": [{"id": 0, "scale": 0.5}], "messages": [{"role": "user", "content": "hi"}]},
            headers={"Authorization": "Bearer legacy-single-tok-xyz"},
        )
        assert st_ok == 200
        assert calls[-1]["lora_key"] == ((0, 0.5),)
    finally:
        srv2.shutdown()
        srv2.server_close()


def test_multitenant_auth_methods_and_403_acl_enforcement(tmp_path: Path) -> None:
    p_a1 = _write_test_gguf(tmp_path / "tenant-a" / "coder.gguf" if False else tmp_path / "a_coder.gguf", seed=1)
    p_b1 = _write_test_gguf(tmp_path / "b_secret.gguf", seed=2)

    tok_a = "tok-tenant-a-raw-111"
    tok_b_plain = "tok-tenant-b-secret-222"
    tok_b_sha = hashlib.sha256(tok_b_plain.encode("utf-8")).hexdigest()
    tok_adm = "tok-admin-999"
    hmac_secret = "super-secret-hmac-key-m4"
    gw_token = "gateway-internal-tok-777"

    acl_cfg = {
        "tenants": {
            "tenant-a": {
                "tokens": [tok_a],
                "allowed_loras": ["tenant-a/coder"],
                "adapters": {"tenant-a/coder": str(p_a1)},
            },
            "tenant-b": {
                "token_sha256": [tok_b_sha],
                "allowed_loras": ["tenant-b/secret"],
                "adapters": {"tenant-b/secret": str(p_b1)},
            },
        },
        "admin_tokens": [tok_adm],
        "hmac_secret": hmac_secret,
        "trust_tenant_header": True,
        "lora_dir": str(tmp_path),
    }

    cuda = MockCudaLib()
    eng = _make_mock_engine(tmp_path, cuda_lib=cuda)
    gen_calls: list[dict[str, Any]] = []

    def _fake_gen(messages, **kwargs):
        gen_calls.append({"messages": messages, "lora_key": kwargs.get("lora_key")})
        yield "ok", 10, 1, 0.01, 0.02

    eng.generate_stream = _fake_gen  # type: ignore[method-assign]
    plane = srv_mod.AwzealControlPlane(eng)
    handler_cls = srv_mod.make_handler(
        eng,
        control_plane=plane,
        api_token=gw_token,
        bind_host="127.0.0.1",
        tenant_acl=acl_cfg,
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        # 1. Invalid/missing/expired tokens -> 401
        assert _http_call(base, "/v1/models")[0] == 401
        assert _http_call(base, "/v1/models", headers={"Authorization": "Bearer wrong"})[0] == 401
        expired_tok = srv_mod.TenantAclRegistry.build_hmac_token(
            hmac_secret, {"sub": "tenant-a", "allowed_loras": ["tenant-a/coder"], "exp": time.time() - 60}
        )
        assert _http_call(base, "/v1/models", headers={"Authorization": f"Bearer {expired_tok}"})[0] == 401
        tampered_tok = srv_mod.TenantAclRegistry.build_hmac_token(
            hmac_secret, {"sub": "tenant-a", "allowed_loras": ["tenant-a/coder"], "exp": time.time() + 600}
        )[:-4] + "0000"
        assert _http_call(base, "/v1/models", headers={"Authorization": f"Bearer {tampered_tok}"})[0] == 401
        # Trusted header without X-Tenant-Id -> 401
        assert _http_call(base, "/v1/models", headers={"Authorization": f"Bearer {gw_token}"})[0] == 401

        # 2. Valid HMAC token & trusted header succeed
        valid_hmac = srv_mod.TenantAclRegistry.build_hmac_token(
            hmac_secret, {"tenant_id": "tenant-a", "allowed_loras": ["tenant-a/coder"], "exp": time.time() + 600}
        )
        st, body, _ = _http_call(
            base,
            "/v1/chat/completions",
            method="POST",
            payload={"model": "aithercore-14b-spine-v2.1", "lora_id": "tenant-a/coder", "messages": [{"role": "user", "content": "hi"}]},
            headers={"Authorization": f"Bearer {valid_hmac}"},
        )
        assert st == 200 and len(gen_calls) == 1

        st, body, _ = _http_call(
            base,
            "/v1/completions",
            method="POST",
            payload={"model": "tenant-b/secret", "prompt": "hi"},
            headers={"Authorization": f"Bearer {gw_token}", "X-Tenant-Id": "tenant-b"},
        )
        assert st == 200 and body["object"] == "text_completion" and len(gen_calls) == 2

        # 3. Tenant-filtered /lora-adapters and /v1/models (and no host path leakage)
        st, adapters_a, _ = _http_call(base, "/lora-adapters", headers={"Authorization": f"Bearer {tok_a}"})
        assert st == 200
        assert [a["alias"] for a in adapters_a] == ["tenant-a/coder"]
        assert "path" not in adapters_a[0]

        st, models_a, _ = _http_call(base, "/v1/models", headers={"Authorization": f"Bearer {tok_a}"})
        mids_a = {m["id"] for m in models_a["data"]}
        assert "tenant-a/coder" in mids_a and "tenant-b/secret" not in mids_a

        st, adapters_adm, _ = _http_call(base, "/lora-adapters", headers={"Authorization": f"Bearer {tok_adm}"})
        assert st == 200 and {a["alias"] for a in adapters_adm} == {"tenant-a/coder", "tenant-b/secret"}

        # 4. Cross-tenant 403 fail-closed across lora_id, lora, model on both chat & completions
        calls_before = len(gen_calls)
        forbidden_payloads = [
            ("/v1/chat/completions", {"model": "aithercore-14b-spine-v2.1", "lora_id": "tenant-b/secret", "messages": [{"role": "user", "content": "x"}]}),
            ("/v1/chat/completions", {"model": "aithercore-14b-spine-v2.1", "lora": "tenant-b/secret", "messages": [{"role": "user", "content": "x"}]}),
            ("/v1/chat/completions", {"model": "aithercore-14b-spine-v2.1", "lora": [{"id": "tenant-b/secret", "scale": 1.0}], "messages": [{"role": "user", "content": "x"}]}),
            ("/v1/chat/completions", {"model": "tenant-b/secret", "messages": [{"role": "user", "content": "x"}]}),
            ("/v1/completions", {"model": "aithercore-14b-spine-v2.1", "lora_id": "tenant-b/secret", "prompt": "x"}),
            ("/v1/completions", {"model": "tenant-b/secret", "prompt": "x"}),
            # Slot-index probing, MoLoRA auto, and path traversal
            ("/v1/chat/completions", {"model": "aithercore-14b-spine-v2.1", "lora": [{"id": 1, "scale": 1.0}], "messages": [{"role": "user", "content": "x"}]}),
            ("/v1/chat/completions", {"model": "aithercore-14b-spine-v2.1", "lora": "auto", "messages": [{"role": "user", "content": "x"}]}),
            ("/v1/chat/completions", {"model": "aithercore-14b-spine-v2.1", "lora_id": "../b_secret.gguf", "messages": [{"role": "user", "content": "x"}]}),
            ("/v1/chat/completions", {"model": "aithercore-14b-spine-v2.1", "lora": [{"lora_id": "tenant-a/coder", "path": str(p_b1)}], "messages": [{"role": "user", "content": "x"}]}),
        ]
        for ep, pl in forbidden_payloads:
            st_f, body_f, _ = _http_call(base, ep, method="POST", payload=pl, headers={"Authorization": f"Bearer {tok_a}"})
            assert st_f == 403, f"Expected 403 for {ep} {pl}, got {st_f}: {body_f}"
        assert len(gen_calls) == calls_before, "Forbidden 403 requests must never reach generate_stream"

        # 5. Multi-tenant base request must NOT inherit admin-set global _lora_default_scales
        st_adm_post, _, _ = _http_call(
            base,
            "/lora-adapters",
            method="POST",
            payload=[{"id": "tenant-b/secret", "scale": 1.0}],
            headers={"Authorization": f"Bearer {tok_adm}"},
        )
        assert st_adm_post == 200
        # Non-admin tenant-a cannot mutate global defaults
        assert _http_call(
            base,
            "/lora-adapters",
            method="POST",
            payload=[{"id": "tenant-a/coder", "scale": 1.0}],
            headers={"Authorization": f"Bearer {tok_a}"},
        )[0] == 403
        # Tenant-a base model request ignores global default scale on tenant-b/secret
        st_base, _, _ = _http_call(
            base,
            "/v1/chat/completions",
            method="POST",
            payload={"model": "aithercore-14b-spine-v2.1", "messages": [{"role": "user", "content": "base"}]},
            headers={"Authorization": f"Bearer {tok_a}"},
        )
        assert st_base == 200
        assert gen_calls[-1]["lora_key"] == ()

        # 6. Management endpoints ACL check
        assert _http_call(base, "/v1/lora/load", method="POST", payload={"lora_id": "tenant-b/secret"}, headers={"Authorization": f"Bearer {tok_a}"})[0] == 403
        assert _http_call(base, "/lora-adapters/tenant-b%2Fsecret", method="DELETE", headers={"Authorization": f"Bearer {tok_a}"})[0] == 403
    finally:
        srv.shutdown()
        srv.server_close()



def test_lru_vram_cache_hotswap_12_loras_and_vram_budget(tmp_path: Path) -> None:
    # 12 adapters (each 122 MiB in MockCudaLib), 8 hardware slots, 1024 MiB budget -> max 8 fit
    adapters: dict[str, str] = {}
    allowed_all: list[str] = []
    for i in range(12):
        lid = f"tenant-{i % 3}/exp-{i}"
        p = _write_test_gguf(tmp_path / f"exp_{i}.gguf", seed=100 + i)
        adapters[lid] = str(p)
        allowed_all.append(lid)

    cuda = MockCudaLib(vram_per_adapter_bytes=122 * 1024 * 1024)
    eng = _make_mock_engine(tmp_path, cuda_lib=cuda, max_slots=8, vram_budget_mb=1024)
    eng.register_lora_entries(adapters)

    def _fake_gen(messages, **kwargs):
        yield "ok", 8, 1, 0.01, 0.02

    eng.generate_stream = _fake_gen  # type: ignore[method-assign]
    acl_cfg = {
        "tenants": {
            "multi": {"tokens": ["tok-multi"], "allowed_loras": allowed_all},
        }
    }
    srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng, tenant_acl=acl_cfg))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    hdr = {"Authorization": "Bearer tok-multi"}
    try:
        # Fill 0..7
        for i in range(8):
            st, _, _ = _http_call(
                base,
                "/v1/chat/completions",
                method="POST",
                payload={"model": "aithercore-14b-spine-v2.1", "lora_id": allowed_all[i], "messages": [{"role": "user", "content": "hi"}]},
                headers=hdr,
            )
            assert st == 200

        # Touch adapter 0 (aid=0) so it promotes to MRU; LRU is now adapter 1 (aid=1)
        st, _, _ = _http_call(
            base,
            "/v1/completions",
            method="POST",
            payload={"model": allowed_all[0], "prompt": "hi"},
            headers=hdr,
        )
        assert st == 200
        calls_before_evict = len(cuda.calls)

        # Load adapters 8..11 -> must evict LRU (starting with aid=1, NOT aid=0!)
        for i in range(8, 12):
            st, _, _ = _http_call(
                base,
                "/v1/chat/completions",
                method="POST",
                payload={"model": allowed_all[i], "messages": [{"role": "user", "content": "hi"}]},
                headers=hdr,
            )
            assert st == 200

        assert cuda.base_load_calls == 0
        assert cuda.clear_calls == 0, "Single-slot LRU eviction must NEVER call awzeal_cuda_lora_clear()"

        # First evicted slot must be aid=1 (since aid=0 was promoted to MRU)
        evict_calls = cuda.calls[calls_before_evict:]
        reg_events = [c for c in evict_calls if c[0] == "register"]
        assert reg_events[0][1] == 1, f"Expected aid=1 evicted first after MRU hit on aid=0, got {reg_events}"

        # Verify every register(aid, ...) was immediately preceded by set_scale(aid, 0.0)
        for idx, c in enumerate(evict_calls):
            if c[0] == "register":
                aid_ev = c[1]
                assert idx > 0 and evict_calls[idx - 1] == ("set_scale", aid_ev, 0.0)

        st, stats, _ = _http_call(base, "/v1/lora/stats", headers=hdr)
        assert st == 200
        assert stats["used_slots"] == 8
        assert stats["evictions"] == 4
        assert stats["hits"] >= 1
        assert stats["misses"] == 12
        assert stats["pinned_slots"] == 0
        assert stats["used_vram_bytes"] == 8 * 122 * 1024 * 1024
    finally:
        srv.shutdown()
        srv.server_close()


    # VRAM byte budget test 1 (measured CUDA VRAM): max_slots=8, vram_budget_mb=300 (< 3 * 122 MiB)
    cuda2 = MockCudaLib(vram_per_adapter_bytes=122 * 1024 * 1024)
    eng2 = _make_mock_engine(tmp_path, cuda_lib=cuda2, max_slots=8, vram_budget_mb=300)
    eng2.register_lora_entries(adapters)
    eng2.load_or_swap_lora(allowed_all[0])
    eng2.load_or_swap_lora(allowed_all[1])
    _aid2, _entry2, evicted2 = eng2.load_or_swap_lora(allowed_all[2])
    assert len(evicted2) == 1 and evicted2[0]["slot_id"] == 0
    st2 = eng2.lora_cache_stats()
    assert st2["used_slots"] == 2 and st2["used_vram_bytes"] <= 300 * 1024 * 1024
    assert cuda2.clear_calls == 0

    # VRAM byte budget test 2 (pre-upload est_bytes): 512B adapters with 1200B budget -> evicts slot 0 pre-upload
    cpu3 = MockCpuLib()
    eng3 = _make_mock_engine(tmp_path, cuda_lib=None, cpu_lib=cpu3, max_slots=8, vram_budget_mb=1)
    eng3._lora_max_vram_bytes = 1200
    eng3.register_lora_entries(adapters)
    eng3.load_or_swap_lora(allowed_all[0])
    eng3.load_or_swap_lora(allowed_all[1])
    aid3, _entry3, evicted3 = eng3.load_or_swap_lora(allowed_all[2])
    assert len(evicted3) == 1 and evicted3[0]["slot_id"] == 0 and aid3 == 0
    eng3._lora_max_vram_bytes = 400
    with pytest.raises(srv_mod.LoraVramBudgetExceededError):
        eng3.load_or_swap_lora(allowed_all[3])
    assert eng3.lora_cache_stats()["used_slots"] == 2
    assert cpu3.clear_calls == 0

    # --ctx auto VRAM headroom respects lora_vram_budget_mb
    meta = {
        "n_attn": 16,
        "n_head_kv": 8,
        "head_dim": 128,
        "n_ctx_train": 32768,
        "n_rec": 0,
        "conv_k": 4,
        "conv_ch": 0,
        "d_state": 0,
        "dt_rank": 0,
        "model_bytes": int(6.04 * (1024**3)),
    }
    res_no_lora = srv_mod.resolve_bonsai_ctx_and_arena(
        "dummy.gguf",
        ctx_spec="auto",
        slots=2,
        cuda_lib_path="fake.so",
        vram_headroom_gib=0.5,
        lora_vram_budget_mb=0,
        meta_override=meta,
        free_vram_override=8 * (1024**3),
    )
    res_with_lora = srv_mod.resolve_bonsai_ctx_and_arena(
        "dummy.gguf",
        ctx_spec="auto",
        slots=2,
        cuda_lib_path="fake.so",
        vram_headroom_gib=0.5,
        lora_vram_budget_mb=1024,
        meta_override=meta,
        free_vram_override=8 * (1024**3),
    )
    assert res_with_lora["max_fit_ctx"] < res_no_lora["max_fit_ctx"]


def test_safetensors_peft_dir_and_management_lifecycle(tmp_path: Path) -> None:
    st_dir = _write_test_safetensors_dir(tmp_path / "tenant-a" / "cartridge-1", rank=4, dim=32)
    cpu = MockCpuLib()
    eng = _make_mock_engine(tmp_path, cuda_lib=None, cpu_lib=cpu, max_slots=4, vram_budget_mb=256)
    acl_cfg = {
        "tenants": {
            "tenant-a": {
                "tokens": ["tok-a"],
                "allowed_loras": ["tenant-a/cartridge-1"],
                "adapters": {"tenant-a/cartridge-1": str(st_dir)},
            }
        }
    }
    srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng, tenant_acl=acl_cfg))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    hdr = {"Authorization": "Bearer tok-a"}
    try:
        # Explicit mount via /v1/lora/load
        st, body, _ = _http_call(base, "/v1/lora/load", method="POST", payload={"lora_id": "tenant-a/cartridge-1"}, headers=hdr)
        assert st == 200 and body["ok"] is True and body["rank"] == 4
        assert body["slot_id"] == 0
        assert cpu.clear_calls == 0

        # Non-admin raw path override without lora_dir -> 403
        st_raw, _, _ = _http_call(
            base,
            "/lora-adapters/mount",
            method="POST",
            payload={"lora_id": "tenant-a/cartridge-1", "path": "/etc/passwd"},
            headers=hdr,
        )
        assert st_raw == 403

        # Delete unpinned -> 200, scale reset to 0.0, slot freed
        st_del, del_body, _ = _http_call(base, "/lora-adapters/tenant-a%2Fcartridge-1", method="DELETE", headers=hdr)
        assert st_del == 200 and del_body["deleted"] is True and cpu.scales[0] == 0.0
        # Delete again -> 404
        st_del2, _, _ = _http_call(base, "/lora-adapters/tenant-a%2Fcartridge-1", method="DELETE", headers=hdr)
        assert st_del2 == 404
        assert cpu.clear_calls == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_concurrency_pinning_guard_503_saturation_and_409_delete(tmp_path: Path) -> None:
    adapters = {f"t/l{i}": str(_write_test_gguf(tmp_path / f"l{i}.gguf", seed=20 + i)) for i in range(5)}
    cuda = MockCudaLib(vram_per_adapter_bytes=64 * 1024 * 1024, num_slots=6)
    eng = _make_mock_engine(tmp_path, cuda_lib=cuda, max_slots=4, vram_budget_mb=1024)

    entered_lock = threading.Lock()
    entered_count = 0
    all_four_entered = threading.Event()
    release_inflight = threading.Event()

    def _gated_gen(messages, **kwargs):
        nonlocal entered_count
        if kwargs.get("lora_key") and kwargs["lora_key"][0][0] in (0, 1, 2, 3):
            with entered_lock:
                entered_count += 1
                if entered_count >= 4:
                    all_four_entered.set()
            release_inflight.wait(timeout=5.0)
        yield "done", 8, 1, 0.01, 0.02

    eng.generate_stream = _gated_gen  # type: ignore[method-assign]
    acl_cfg = {
        "tenants": {
            "t": {
                "tokens": ["tok-t"],
                "allowed_loras": list(adapters.keys()),
                "adapters": adapters,
            }
        },
    }
    plane = srv_mod.AwzealControlPlane(eng)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng, control_plane=plane, tenant_acl=acl_cfg))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    hdr = {"Authorization": "Bearer tok-t"}
    results: list[tuple[int, Any]] = []
    threads: list[threading.Thread] = []
    try:
        for i in range(4):
            def _worker(idx: int) -> None:
                st, b, _ = _http_call(
                    base,
                    "/v1/chat/completions",
                    method="POST",
                    payload={"model": f"t/l{idx}", "messages": [{"role": "user", "content": "hold"}]},
                    headers=hdr,
                    timeout=10.0,
                )
                results.append((st, b))
            wt = threading.Thread(target=_worker, args=(i,))
            wt.start()
            threads.append(wt)

        assert all_four_entered.wait(timeout=5.0), "4 in-flight requests did not reach generate_stream"

        # 5th request for t/l4 while all 4 slots are pinned -> must NOT evict slots 0..3; must return 503
        st_503, body_503, hdr_503 = _http_call(
            base,
            "/v1/chat/completions",
            method="POST",
            payload={"model": "t/l4", "messages": [{"role": "user", "content": "overflow"}]},
            headers=hdr,
            timeout=5.0,
        )
        assert st_503 == 503, f"Expected 503 when all 4 slots pinned, got {st_503}: {body_503}"
        assert hdr_503.get("Retry-After") == "1"

        # DELETE on a pinned LoRA -> 409 Conflict
        st_409, _, _ = _http_call(base, "/lora-adapters/t%2Fl0", method="DELETE", headers=hdr)
        assert st_409 == 409

        # Verify none of slots 0..3 were evicted
        st_stats, stats, _ = _http_call(base, "/v1/lora/stats", headers=hdr)
        assert st_stats == 200 and stats["pinned_slots"] == 4 and stats["evictions"] == 0
    finally:
        release_inflight.set()
        for wt in threads:
            wt.join(timeout=5.0)
        srv.shutdown()
        srv.server_close()

    assert len(results) == 4 and all(st == 200 for st, _ in results)
    assert eng.lora_cache_stats()["pinned_slots"] == 0


def test_cross_tenant_kv_isolation_and_batch_preemption_no_livelock(tmp_path: Path) -> None:
    p_a = _write_test_gguf(tmp_path / "t_a.gguf", seed=30)
    p_b = _write_test_gguf(tmp_path / "t_b.gguf", seed=31)
    p_c = _write_test_gguf(tmp_path / "t_c.gguf", seed=32)

    cuda = MockCudaLib(vram_per_adapter_bytes=64 * 1024 * 1024, num_slots=2)
    cpu = MockCpuLib()
    eng = _make_mock_engine(tmp_path, cuda_lib=cuda, cpu_lib=cpu, max_slots=1, vram_budget_mb=1024, start_batch=True)
    eng.register_lora_entries({"a/lo": str(p_a), "b/lo": str(p_b), "c/lo": str(p_c)})

    try:
        # 1. Cross-tenant KV prefix cache isolation across reused slot aid=0
        lk_a, pin_a = eng.acquire_and_pin_lora_request("a/lo", None)
        assert lk_a == ((0, 1.0),)
        list(eng.generate_stream(
            [{"role": "user", "content": "hello"}],
            prompt_ids_override=[10, 20, 30],
            slot_id=0,
            max_tokens=2,
            lora_key=lk_a,
            pin_token=pin_a,
        ))
        assert eng.slot_cached_tokens(0) == [10, 20, 30, 77]

        # Swap in b/lo into the exact same hardware slot aid=0 (evicting a/lo)
        lk_b, pin_b = eng.acquire_and_pin_lora_request("b/lo", None)
        assert lk_b == ((0, 1.0),)
        # Send strictly extending prompt [10, 20, 30, 77, 40] -> must NOT reuse Tenant A's KV prefix!
        list(eng.generate_stream(
            [{"role": "user", "content": "hello"}],
            prompt_ids_override=[10, 20, 30, 77, 40],
            slot_id=0,
            max_tokens=2,
            lora_key=lk_b,
            pin_token=pin_b,
        ))
        assert eng.slot_last_reused_tokens(0) == 0, "Cross-tenant KV prefix reuse occurred on reused slot aid=0!"

        # 2. Interactive preemption + distinct LoRA key non-livelock test
        eng.configure_lora_cache(max_slots=2)
        lk_b2, pin_b2 = eng.acquire_and_pin_lora_request("b/lo", None)
        lk_c, pin_c = eng.acquire_and_pin_lora_request("c/lo", None)

        bg_entered = threading.Event()
        bg_allow_step = threading.Event()
        cuda.step_entered = bg_entered
        cuda.step_gate = bg_allow_step

        bg_done = threading.Event()
        inter_done = threading.Event()
        errs: list[Exception] = []

        def _run_bg() -> None:
            try:
                list(eng.generate_stream(
                    [{"role": "user", "content": "bg"}],
                    prompt_ids_override=[11, 12],
                    slot_id=0,
                    max_tokens=2,
                    is_interactive=False,
                    lora_key=lk_b2,
                    pin_token=pin_b2,
                ))
            except RuntimeError as exc:
                errs.append(exc)
            finally:
                bg_done.set()

        def _run_inter() -> None:
            try:
                list(eng.generate_stream(
                    [{"role": "user", "content": "inter"}],
                    prompt_ids_override=[21, 22],
                    slot_id=1,
                    max_tokens=2,
                    is_interactive=True,
                    lora_key=lk_c,
                    pin_token=pin_c,
                ))
            except RuntimeError as exc:
                errs.append(exc)
            finally:
                inter_done.set()

        t_bg = threading.Thread(target=_run_bg)
        t_bg.start()
        assert bg_entered.wait(timeout=3.0)
        # While bg (with lk_b2) is active, enqueue interactive (with distinct lk_c)
        t_inter = threading.Thread(target=_run_inter)
        t_inter.start()
        time.sleep(0.05)
        cuda.step_gate = None
        bg_allow_step.set()

        assert bg_done.wait(timeout=3.0), "Background request livelocked under interactive preemption"
        assert inter_done.wait(timeout=3.0), "Interactive request stalled behind background request"
        t_bg.join(timeout=1.0)
        t_inter.join(timeout=1.0)
        assert not errs
    finally:
        eng._stop = True
        if getattr(eng, "_sched_thread", None) is not None:
            eng._sched_thread.join(timeout=2.0)


def test_batch_mode_16_adapter_concurrent_burst_no_deadlock(tmp_path: Path) -> None:
    """CRITICAL-1: 16 threads across 16 adapters in CUDA batch mode (start_batch=True) must never AB-BA deadlock."""
    adapters: dict[str, str] = {}
    allowed_all: list[str] = []
    for i in range(16):
        lid = f"t-{i % 4}/a-{i}"
        adapters[lid] = str(_write_test_gguf(tmp_path / f"burst_{i}.gguf", seed=200 + i))
        allowed_all.append(lid)

    cuda = MockCudaLib(vram_per_adapter_bytes=122 * 1024 * 1024, num_slots=4)
    cpu = MockCpuLib()
    eng = _make_mock_engine(
        tmp_path,
        cuda_lib=cuda,
        cpu_lib=cpu,
        max_slots=8,
        vram_budget_mb=1024,
        start_batch=True,
    )
    eng.configure_lora_cache(pin_wait_s=2.0)
    eng.register_lora_entries(adapters)

    acl_cfg = {
        "tenants": {
            "burst-tenant": {"tokens": ["tok-burst"], "allowed_loras": allowed_all},
        }
    }
    plane = srv_mod.AwzealControlPlane(eng)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng, control_plane=plane, tenant_acl=acl_cfg))
    srv_th = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    hdr = {"Authorization": "Bearer tok-burst"}

    statuses: list[int] = []
    errors: list[str] = []
    res_lock = threading.Lock()
    threads: list[threading.Thread] = []

    def _worker(tid: int) -> None:
        for step in range(6):
            lid = allowed_all[(tid + step * 3) % len(allowed_all)]
            try:
                st, body, _ = _http_call(
                    base,
                    "/v1/chat/completions",
                    method="POST",
                    payload={
                        "model": "aithercore-14b-spine-v2.1",
                        "lora_id": lid,
                        "messages": [{"role": "user", "content": f"ping {tid}-{step}"}],
                        "max_tokens": 4,
                    },
                    headers=hdr,
                    timeout=10.0,
                )
                with res_lock:
                    statuses.append(st)
                    if st not in (200, 503):
                        errors.append(f"unexpected status {st}: {body}")
            except (OSError, urllib.error.URLError, TimeoutError, ValueError, RuntimeError) as exc:
                with res_lock:
                    errors.append(f"worker {tid} exc: {exc!r}")

    try:
        for i in range(16):
            wt = threading.Thread(target=_worker, args=(i,))
            wt.start()
            threads.append(wt)
        for wt in threads:
            wt.join(timeout=15.0)
            assert not wt.is_alive(), "Deadlock detected in batch-mode 16-adapter burst!"

        assert not errors, f"Worker errors: {errors}"
        assert len(statuses) == 96
        assert all(st == 200 for st in statuses), f"Expected all 200s, got {statuses}"
        assert cuda.clear_calls == 0
        assert set(eng._lora_slots.keys()) == set(eng._lora_lru.values())
        stats = eng.lora_cache_stats()
        assert stats["pinned_slots"] == 0
        assert stats["used_slots"] <= 8
        assert stats["used_vram_bytes"] <= 1024 * 1024 * 1024
    finally:
        srv.shutdown()
        srv.server_close()

        eng._stop = True
        if getattr(eng, "_sched_thread", None) is not None:
            eng._sched_thread.join(timeout=2.0)


def test_cross_tenant_path_hijack_and_registry_poisoning_blocked(tmp_path: Path) -> None:
    """CRITICAL-2: With --lora-dir set, non-admin tenants are confined to lora_dir/<tenant_id> and cannot poison registered paths."""
    lora_dir = tmp_path / "loras"
    (lora_dir / "tenant-a").mkdir(parents=True)
    (lora_dir / "tenant-b").mkdir(parents=True)

    p_a_coder = _write_test_gguf(lora_dir / "tenant-a" / "coder.gguf", seed=301)
    _write_test_gguf(lora_dir / "tenant-a" / "sub.gguf", seed=302)
    _write_test_gguf(lora_dir / "tenant-a" / "other.gguf", seed=303)
    p_b_secret = _write_test_gguf(lora_dir / "tenant-b" / "secret.gguf", seed=304)

    acl_cfg = {
        "lora_dir": str(lora_dir),
        "tenants": {
            "tenant-a": {
                "tokens": ["tok-a"],
                "allowed_loras": ["tenant-a/*"],
                "adapters": {"tenant-a/coder": str(p_a_coder)},
            },
            "tenant-b": {
                "tokens": ["tok-b"],
                "allowed_loras": ["tenant-b/*"],
                "adapters": {"tenant-b/secret": str(p_b_secret)},
            },
        },
        "admin_tokens": ["tok-adm"],
    }

    cuda = MockCudaLib()
    eng = _make_mock_engine(tmp_path, cuda_lib=cuda, max_slots=4, vram_budget_mb=1024)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng, tenant_acl=acl_cfg))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    hdr_a = {"Authorization": "Bearer tok-a"}
    try:
        orig_reg = dict(eng._lora_registry["tenant-a/coder"])

        # 1. Cross-tenant path hijack attempt -> 403 on both /v1/lora/load and /lora-adapters/mount
        for ep in ("/v1/lora/load", "/lora-adapters/mount"):
            st_hijack, _, _ = _http_call(
                base,
                ep,
                method="POST",
                payload={"lora_id": "tenant-a/coder", "path": "tenant-b/secret.gguf"},
                headers=hdr_a,
            )
            assert st_hijack == 403, f"Expected 403 on {ep} cross-tenant path hijack, got {st_hijack}"
            assert eng._lora_registry["tenant-a/coder"]["path"] == orig_reg["path"]

        # 2. Attempting to overwrite already-registered tenant-a/coder path even inside tenant-a/ -> 403
        st_ovr, _, _ = _http_call(
            base,
            "/v1/lora/load",
            method="POST",
            payload={"lora_id": "tenant-a/coder", "path": "tenant-a/other.gguf"},
            headers=hdr_a,
        )
        assert st_ovr == 403
        assert eng._lora_registry["tenant-a/coder"]["path"] == orig_reg["path"]

        # 3. Loading unregistered tenant-a/sub from inside tenant-a/ subdir works (200)
        st_sub, body_sub, _ = _http_call(
            base,
            "/v1/lora/load",
            method="POST",
            payload={"lora_id": "tenant-a/sub", "path": "tenant-a/sub.gguf"},
            headers=hdr_a,
        )
        assert st_sub == 200 and body_sub["lora_id"] == "tenant-a/sub"

        # 4. Once registered, tenant-a/sub cannot be repointed to tenant-a/other.gguf -> 403
        st_sub_ovr, _, _ = _http_call(
            base,
            "/v1/lora/load",
            method="POST",
            payload={"lora_id": "tenant-a/sub", "path": "tenant-a/other.gguf"},
            headers=hdr_a,
        )
        assert st_sub_ovr == 403

        # 5. Direct load_or_swap_lora enforces tenant ownership against _lora_registry
        with pytest.raises(PermissionError):
            eng.load_or_swap_lora("tenant-b/secret", tenant_id="tenant-a")
    finally:
        srv.shutdown()
        srv.server_close()



def test_stem_filename_collision_isolation(tmp_path: Path) -> None:
    """HIGH-1: Tenant allowed 'adapter' must never access or delete tenant-b's cartridge backed by adapter.gguf."""
    lora_dir = tmp_path / "loras"
    b_dir = lora_dir / "tenant-b" / "cartridge"
    b_dir.mkdir(parents=True)
    p_b = _write_test_gguf(b_dir / "adapter.gguf", seed=401)

    acl_cfg = {
        "lora_dir": str(lora_dir),
        "tenants": {
            "tenant-b": {
                "tokens": ["tok-b"],
                "allowed_loras": ["tenant-b/cartridge"],
                "adapters": {"tenant-b/cartridge": str(p_b)},
            },
            "tenant-stem": {
                "tokens": ["tok-stem"],
                "allowed_loras": ["adapter"],
            },
        },
    }

    cuda = MockCudaLib()
    eng = _make_mock_engine(tmp_path, cuda_lib=cuda, max_slots=4, vram_budget_mb=1024)
    gen_calls: list[Any] = []

    def _fake_gen(messages, **kwargs):
        gen_calls.append(kwargs.get("lora_key"))
        yield "ok", 8, 1, 0.01, 0.02

    eng.generate_stream = _fake_gen  # type: ignore[method-assign]
    srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng, tenant_acl=acl_cfg))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    hdr_b = {"Authorization": "Bearer tok-b"}
    hdr_stem = {"Authorization": "Bearer tok-stem"}
    try:
        # Tenant B loads tenant-b/cartridge (file stem == 'adapter')
        st_b, body_b, _ = _http_call(
            base,
            "/v1/lora/load",
            method="POST",
            payload={"lora_id": "tenant-b/cartridge"},
            headers=hdr_b,
        )
        assert st_b == 200 and body_b["slot_id"] == 0

        # tenant-stem attempting inference via lora_id / model / lora=['adapter'] must fail (404/403), never hit slot 0
        for pl in (
            {"model": "aithercore-14b-spine-v2.1", "lora_id": "adapter", "messages": [{"role": "user", "content": "x"}]},
            {"model": "adapter", "messages": [{"role": "user", "content": "x"}]},
            {"model": "aithercore-14b-spine-v2.1", "lora": ["adapter"], "messages": [{"role": "user", "content": "x"}]},
        ):
            st_s, _, _ = _http_call(base, "/v1/chat/completions", method="POST", payload=pl, headers=hdr_stem)
            assert st_s in (403, 404), f"Expected 403/404 for stem collision {pl}, got {st_s}"
        assert len(gen_calls) == 0

        # tenant-stem attempting DELETE /lora-adapters/adapter must NOT delete tenant-b/cartridge
        st_del, _, _ = _http_call(base, "/lora-adapters/adapter", method="DELETE", headers=hdr_stem)
        assert st_del in (403, 404)
        assert eng.lora_cache_stats()["used_slots"] == 1
        assert 0 in eng._lora_slots and eng._lora_slots[0]["lora_id"] == "tenant-b/cartridge"
    finally:
        srv.shutdown()
        srv.server_close()



def test_reload_with_path_reuses_slot_and_returns_409_when_pinned(tmp_path: Path) -> None:
    """HIGH-2: Reloading an already-resident lora_id with a new path never orphans slots and returns 409 if pinned."""
    p1 = _write_test_gguf(tmp_path / "v1.gguf", seed=501)
    p2 = _write_test_gguf(tmp_path / "v2.gguf", seed=502)
    p3 = _write_test_gguf(tmp_path / "v3.gguf", seed=503)

    cuda = MockCudaLib(vram_per_adapter_bytes=64 * 1024 * 1024)
    eng = _make_mock_engine(tmp_path, cuda_lib=cuda, max_slots=4, vram_budget_mb=1024)

    eng.load_or_swap_lora("t0/l0", path=p1)
    eng.load_or_swap_lora("t0/l0", path=p2)
    aid3, _, _ = eng.load_or_swap_lora("t0/l0", path=p3)

    assert len(eng._lora_slots) == 1
    assert len(eng._lora_lru) == 1
    assert set(eng._lora_slots.keys()) == set(eng._lora_lru.values()) == {aid3}
    assert cuda.clear_calls == 0

    # Reloading exact same path hits cache without eviction
    hits_before = eng.lora_cache_stats()["hits"]
    aid_same, _, ev_same = eng.load_or_swap_lora("t0/l0", path=p3)
    assert aid_same == aid3 and ev_same == []
    assert eng.lora_cache_stats()["hits"] == hits_before + 1

    # When slot is pinned, reloading with a different path raises LoraInUseError and HTTP returns 409
    acl_cfg = {"admin_tokens": ["tok-adm"]}
    srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng, tenant_acl=acl_cfg))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    _lk, pin_tok = eng.acquire_and_pin_lora_request("t0/l0")
    try:
        with pytest.raises(srv_mod.LoraInUseError):
            eng.load_or_swap_lora("t0/l0", path=p1)

        st_409, _, _ = _http_call(
            base,
            "/v1/lora/load",
            method="POST",
            payload={"lora_id": "t0/l0", "path": str(p1)},
            headers={"Authorization": "Bearer tok-adm"},
        )
        assert st_409 == 409
        assert set(eng._lora_slots.keys()) == set(eng._lora_lru.values()) == {aid3}
    finally:
        pin_tok.release()
        srv.shutdown()
        srv.server_close()


def test_allow_base_false_scale_zero_and_auxiliary_endpoints_and_nan_hmac(tmp_path: Path) -> None:
    """MEDIUM-1, MEDIUM-2, LOW-1: scale=0.0 bypass blocked, auxiliary global endpoints admin-gated, NaN/inf HMAC rejected."""
    p_a = _write_test_gguf(tmp_path / "a.gguf", seed=601)
    hmac_secret = "hmac-m4-iter2-secret"
    acl_cfg = {
        "tenants": {
            "tenant-nobase": {
                "tokens": ["tok-nb"],
                "allowed_loras": ["tenant-nobase/exp"],
                "allow_base": False,
                "adapters": {"tenant-nobase/exp": str(p_a)},
            },
        },
        "admin_tokens": ["tok-adm"],
        "hmac_secret": hmac_secret,
    }

    cuda = MockCudaLib()
    eng = _make_mock_engine(tmp_path, cuda_lib=cuda, max_slots=4, vram_budget_mb=1024)
    gen_calls: list[Any] = []

    def _fake_gen(messages, **kwargs):
        gen_calls.append(kwargs.get("lora_key"))
        yield "ok", 8, 1, 0.01, 0.02

    eng.generate_stream = _fake_gen  # type: ignore[method-assign]
    srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng, tenant_acl=acl_cfg))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    hdr_nb = {"Authorization": "Bearer tok-nb"}
    hdr_adm = {"Authorization": "Bearer tok-adm"}
    try:
        # 1. MEDIUM-1: allow_base=False rejects scale=0.0 bypasses with 403
        for pl in (
            {
                "model": "aithercore-14b-spine-v2.1",
                "lora": [{"lora_id": "tenant-nobase/exp", "scale": 0.0}],
                "messages": [{"role": "user", "content": "hi"}],
            },
            {
                "model": "tenant-nobase/exp",
                "lora": [{"lora_id": "tenant-nobase/exp", "scale": 0.0}],
                "messages": [{"role": "user", "content": "hi"}],
            },
            {
                "model": "aithercore-14b-spine-v2.1",
                "lora_id": "tenant-nobase/exp",
                "lora": [{"lora_id": "tenant-nobase/exp", "scale": 0.0}],
                "messages": [{"role": "user", "content": "hi"}],
            },
        ):
            st_z, _, _ = _http_call(base, "/v1/chat/completions", method="POST", payload=pl, headers=hdr_nb)
            assert st_z == 403, f"Expected 403 for scale=0.0 allow_base=False bypass {pl}, got {st_z}"
        assert len(gen_calls) == 0

        # 1b. MEDIUM-1b: sub-5e-7 scale rounding bypasses (list & dict req['lora']) blocked on chat & completions
        calls_before_sub = len(gen_calls)
        sub_zero_payloads = [
            ("/v1/chat/completions", {"model": "aithercore-14b-spine-v2.1", "lora": [{"lora_id": "tenant-nobase/exp", "scale": 1e-7}], "messages": [{"role": "user", "content": "hi"}]}),
            ("/v1/chat/completions", {"model": "aithercore-14b-spine-v2.1", "lora": [{"lora_id": "tenant-nobase/exp", "scale": 4e-7}], "messages": [{"role": "user", "content": "hi"}]}),
            ("/v1/chat/completions", {"model": "aithercore-14b-spine-v2.1", "lora": [{"lora_id": "tenant-nobase/exp", "scale": -4e-7}], "messages": [{"role": "user", "content": "hi"}]}),
            ("/v1/chat/completions", {"model": "aithercore-14b-spine-v2.1", "lora": {"lora_id": "tenant-nobase/exp", "scale": 1e-7}, "messages": [{"role": "user", "content": "hi"}]}),
            ("/v1/chat/completions", {"model": "tenant-nobase/exp", "lora": {"lora_id": "tenant-nobase/exp", "scale": -4e-7}, "messages": [{"role": "user", "content": "hi"}]}),
            ("/v1/chat/completions", {"model": "aithercore-14b-spine-v2.1", "lora": [{"lora_id": "tenant-nobase/exp", "scale": 1.0}, {"lora_id": "tenant-nobase/exp", "scale": 1e-7}], "messages": [{"role": "user", "content": "hi"}]}),
            ("/v1/completions", {"model": "aithercore-14b-spine-v2.1", "lora": [{"lora_id": "tenant-nobase/exp", "scale": 1e-7}], "prompt": "hi"}),
            ("/v1/completions", {"model": "aithercore-14b-spine-v2.1", "lora": [{"lora_id": "tenant-nobase/exp", "scale": 4e-7}], "prompt": "hi"}),
            ("/v1/completions", {"model": "aithercore-14b-spine-v2.1", "lora": [{"lora_id": "tenant-nobase/exp", "scale": -4e-7}], "prompt": "hi"}),
            ("/v1/completions", {"model": "aithercore-14b-spine-v2.1", "lora": {"lora_id": "tenant-nobase/exp", "scale": 1e-7}, "prompt": "hi"}),
            ("/v1/completions", {"model": "aithercore-14b-spine-v2.1", "lora": [{"lora_id": "tenant-nobase/exp", "scale": 1.0}, {"lora_id": "tenant-nobase/exp", "scale": 1e-7}], "prompt": "hi"}),
        ]
        for ep, pl in sub_zero_payloads:
            st_sub, _, _ = _http_call(base, ep, method="POST", payload=pl, headers=hdr_nb)
            assert st_sub == 403, f"Expected 403 for sub-5e-7 scale bypass on {ep} {pl}, got {st_sub}"
        assert len(gen_calls) == calls_before_sub, "Sub-5e-7 bypass reached generate_stream!"

        # Engine-level direct duplicate list check: trailing 1e-7 never overwrites 1.0 to 0.0
        lk_dup, pin_dup = eng.acquire_and_pin_lora_request(
            "aithercore-14b-spine-v2.1",
            [{"lora_id": "tenant-nobase/exp", "scale": 1.0}, {"lora_id": "tenant-nobase/exp", "scale": 1e-7}],
            tenant_id="tenant-nobase",
        )
        try:
            assert lk_dup == ((0, 1.0),)
        finally:
            pin_dup.release()

        # Non-zero rounded scale (1e-6) still works when allow_base=False
        st_1e6, _, _ = _http_call(
            base,
            "/v1/chat/completions",
            method="POST",
            payload={
                "model": "aithercore-14b-spine-v2.1",
                "lora": [{"lora_id": "tenant-nobase/exp", "scale": 1e-6}],
                "messages": [{"role": "user", "content": "hi"}],
            },
            headers=hdr_nb,
        )
        assert st_1e6 == 200 and gen_calls[-1] == ((0, 1e-6),)

        # Non-zero scale succeeds
        st_nz, _, _ = _http_call(
            base,
            "/v1/chat/completions",
            method="POST",
            payload={
                "model": "aithercore-14b-spine-v2.1",
                "lora": [{"lora_id": "tenant-nobase/exp", "scale": 0.5}],
                "messages": [{"role": "user", "content": "hi"}],
            },
            headers=hdr_nb,
        )
        assert st_nz == 200 and len(gen_calls) == calls_before_sub + 2

        # 2. MEDIUM-2: Duplex WebSocket routes reject allow_base=False before upgrade with 403
        for ws_ep in ("/v1/audio/duplex", "/v1/omni/duplex", "/v1/nitrous/duplex"):
            st_ws, _, _ = _http_call(base, ws_ep, headers=hdr_nb)
            assert st_ws == 403, f"Expected 403 on {ws_ep} for allow_base=False, got {st_ws}"

        # 3. MEDIUM-2: Non-admin tenants get 403 on global/shared auxiliary endpoints
        aux_checks = [
            ("GET", "/v1/edits", None),
            ("POST", "/v1/edits", {"subject": "x", "prompt": "p", "answer": "a"}),
            ("DELETE", "/v1/edits", None),
            ("DELETE", "/v1/edits/e1", None),
            ("POST", "/slots/0?action=save", {}),
            ("POST", "/slots/0?action=restore", {}),
            ("POST", "/v1/mux/seed", {"slot": 0, "segments": []}),
            ("POST", "/v1/mux/fork_slice", {"src_slot": 0, "branches": []}),
            ("POST", "/v1/mux/join", {"src_slot": 0}),
            ("POST", "/v1/draft_step", {"ids": [1, 2], "reset": True}),
        ]
        for method, ep, pl in aux_checks:
            st_aux, _, _ = _http_call(base, ep, method=method, payload=pl, headers=hdr_nb)
            assert st_aux == 403, f"Expected 403 for non-admin {method} {ep}, got {st_aux}"

        # Admin can still access /v1/edits
        assert _http_call(base, "/v1/edits", headers=hdr_adm)[0] == 200

        # 4. LOW-1: Non-finite exp/nbf or bool exp in signed HMAC tokens return 401
        bad_claims = [
            {"sub": "tenant-nobase", "allowed_loras": ["tenant-nobase/exp"], "exp": float("nan")},
            {"sub": "tenant-nobase", "allowed_loras": ["tenant-nobase/exp"], "exp": float("inf")},
            {"sub": "tenant-nobase", "allowed_loras": ["tenant-nobase/exp"], "nbf": float("nan")},
            {"sub": "tenant-nobase", "allowed_loras": ["tenant-nobase/exp"], "exp": True},
        ]
        for cl in bad_claims:
            bad_tok = srv_mod.TenantAclRegistry.build_hmac_token(hmac_secret, cl)
            st_bad, _, _ = _http_call(base, "/lora-adapters", headers={"Authorization": f"Bearer {bad_tok}"})
            assert st_bad == 401, f"Expected 401 for HMAC claims {cl}, got {st_bad}"
    finally:
        srv.shutdown()
        srv.server_close()


def test_shared_global_adapter_multitenant_access_and_delete_acl(tmp_path: Path) -> None:
    """Top-level shared adapters (tenant_id=None) are usable by all authorized tenants and admin-only for DELETE."""
    p_shared = _write_test_gguf(tmp_path / "shared_exp.gguf", seed=701)
    p_priv_a = _write_test_gguf(tmp_path / "priv_a.gguf", seed=702)
    acl_cfg = {
        "adapters": {
            "shared/exp": str(p_shared),
        },
        "tenants": {
            "tenant-a": {
                "tokens": ["tok-a"],
                "allowed_loras": ["shared/exp", "tenant-a/priv"],
                "adapters": {"tenant-a/priv": str(p_priv_a)},
            },
            "tenant-b": {
                "tokens": ["tok-b"],
                "allowed_loras": ["shared/exp"],
            },
            "tenant-c": {
                "tokens": ["tok-c"],
                "allowed_loras": [],
            },
        },
        "admin_tokens": ["tok-adm"],
    }

    cuda = MockCudaLib()
    eng = _make_mock_engine(tmp_path, cuda_lib=cuda, max_slots=4, vram_budget_mb=1024)
    gen_calls: list[Any] = []

    def _fake_gen(messages, **kwargs):
        gen_calls.append(kwargs.get("lora_key"))
        yield "ok", 8, 1, 0.01, 0.02

    eng.generate_stream = _fake_gen  # type: ignore[method-assign]
    srv = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(eng, tenant_acl=acl_cfg))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    hdr_a = {"Authorization": "Bearer tok-a"}
    hdr_b = {"Authorization": "Bearer tok-b"}
    hdr_c = {"Authorization": "Bearer tok-c"}
    hdr_adm = {"Authorization": "Bearer tok-adm"}
    try:
        # Both tenant-a and tenant-b see shared/exp in /lora-adapters and /v1/models before load
        st_la_a, la_a, _ = _http_call(base, "/lora-adapters", headers=hdr_a)
        st_la_b, la_b, _ = _http_call(base, "/lora-adapters", headers=hdr_b)
        st_la_c, la_c, _ = _http_call(base, "/lora-adapters", headers=hdr_c)
        assert st_la_a == 200 and {x["lora_id"] for x in la_a} == {"shared/exp", "tenant-a/priv"}
        assert st_la_b == 200 and [x["lora_id"] for x in la_b] == ["shared/exp"]
        assert st_la_c == 200 and la_c == []

        # Tenant-a loads shared/exp via inference -> slot must preserve tenant_id=None
        st_a1, _, _ = _http_call(
            base,
            "/v1/chat/completions",
            method="POST",
            payload={"model": "aithercore-14b-spine-v2.1", "lora_id": "shared/exp", "messages": [{"role": "user", "content": "hi"}]},
            headers=hdr_a,
        )
        assert st_a1 == 200
        assert eng._lora_slots[0]["tenant_id"] is None

        # Tenant-b succeeds sequentially on the exact same resident shared/exp slot
        st_b1, _, _ = _http_call(
            base,
            "/v1/completions",
            method="POST",
            payload={"model": "shared/exp", "prompt": "hi"},
            headers=hdr_b,
        )
        assert st_b1 == 200
        assert len(gen_calls) == 2 and gen_calls[0] == ((0, 1.0),) and gen_calls[1] == ((0, 1.0),)

        # Both tenant-a and tenant-b continue to see shared/exp in /lora-adapters, /v1/models, and /v1/lora/stats while loaded
        for hdr in (hdr_a, hdr_b):
            st_ad, ad_rows, _ = _http_call(base, "/lora-adapters", headers=hdr)
            st_md, md_body, _ = _http_call(base, "/v1/models", headers=hdr)
            st_st, st_body, _ = _http_call(base, "/v1/lora/stats", headers=hdr)
            assert st_ad == 200 and any(x["lora_id"] == "shared/exp" and x["loaded"] for x in ad_rows)
            assert st_md == 200 and "shared/exp" in {m["id"] for m in md_body["data"]}
            assert st_st == 200 and any(s["lora_id"] == "shared/exp" for s in st_body["slots"])

        # Tenant-c remains forbidden from shared/exp
        assert _http_call(
            base,
            "/v1/chat/completions",
            method="POST",
            payload={"model": "aithercore-14b-spine-v2.1", "lora_id": "shared/exp", "messages": [{"role": "user", "content": "hi"}]},
            headers=hdr_c,
        )[0] == 403

        # Concurrent requests from tenant-a and tenant-b on shared/exp both succeed
        conc_results: list[int] = []
        conc_lock = threading.Lock()

        def _conc_call(hdr: dict[str, str]) -> None:
            st_c, _, _ = _http_call(
                base,
                "/v1/chat/completions",
                method="POST",
                payload={"model": "shared/exp", "messages": [{"role": "user", "content": "conc"}]},
                headers=hdr,
            )
            with conc_lock:
                conc_results.append(st_c)

        t1 = threading.Thread(target=_conc_call, args=(hdr_a,))
        t2 = threading.Thread(target=_conc_call, args=(hdr_b,))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert conc_results == [200, 200]

        # Non-admin tenants cannot DELETE shared global slot (403); admin DELETE succeeds (200)
        assert _http_call(base, "/lora-adapters/shared%2Fexp", method="DELETE", headers=hdr_a)[0] == 403
        assert _http_call(base, "/lora-adapters/shared%2Fexp", method="DELETE", headers=hdr_b)[0] == 403
        st_adm_del, del_body, _ = _http_call(base, "/lora-adapters/shared%2Fexp", method="DELETE", headers=hdr_adm)
        assert st_adm_del == 200 and del_body["deleted"] is True

        # POST /v1/lora/load by tenant-a preserves tenant_id=None so tenant-b still succeeds
        st_load_a, _, _ = _http_call(base, "/v1/lora/load", method="POST", payload={"lora_id": "shared/exp"}, headers=hdr_a)
        assert st_load_a == 200
        assert eng._lora_slots[0]["tenant_id"] is None
        st_b2, _, _ = _http_call(
            base,
            "/v1/chat/completions",
            method="POST",
            payload={"model": "shared/exp", "messages": [{"role": "user", "content": "after load"}]},
            headers=hdr_b,
        )
        assert st_b2 == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_bare_lora_id_tenant_isolation_and_multitenant_admin_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Medium-1 + Medium-3: scoped bare lora_ids, admin guards on mutating/shared routes, X-Tenant-Id 400."""
    monkeypatch.delenv("AWZEAL_API_TOKEN", raising=False)
    lora_root = tmp_path / "loras"
    (lora_root / "acme").mkdir(parents=True)
    (lora_root / "globex").mkdir(parents=True)
    _write_test_gguf(lora_root / "acme" / "shared-name.gguf", seed=101)
    _write_test_gguf(lora_root / "acme" / "only-acme.gguf", seed=102)
    _write_test_gguf(lora_root / "globex" / "shared-name.gguf", seed=201)

    acl_cfg = {
        "trust_tenant_header": True,
        "lora_dir": str(lora_root),
        "tenants": {
            "acme": {"tokens": ["tok-acme"], "allowed_loras": ["shared-name", "acme/*"], "is_admin": False},
            "globex": {"tokens": ["tok-globex"], "allowed_loras": ["shared-name", "globex/*"], "is_admin": False},
            "admin": {"tokens": ["tok-admin"], "allowed_loras": ["*"], "is_admin": True},
        },
    }
    eng = _make_mock_engine(tmp_path, cuda_lib=MockCudaLib(num_slots=4), max_slots=4, vram_budget_mb=0)
    eng.configure_lora_cache(lora_dir=lora_root)
    plane = srv_mod.AwzealControlPlane(eng)
    seen_models: list[tuple[str | None, Any]] = []

    def _gen(messages, **kwargs):
        seen_models.append((kwargs.get("lora_key"), messages))
        yield "ok", 5, 1, 0.01, 0.01

    eng.generate_stream = _gen  # type: ignore[method-assign]
    srv = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        srv_mod.make_handler(
            eng,
            control_plane=plane,
            api_token="gw-tok-secret",
            bind_host="127.0.0.1",
            tenant_acl=acl_cfg,
        ),
    )
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    hdr_acme = {"Authorization": "Bearer tok-acme"}
    hdr_globex = {"Authorization": "Bearer tok-globex"}
    hdr_admin = {"Authorization": "Bearer tok-admin"}
    try:
        # 1. Both acme and globex load and invoke bare 'shared-name' without cross-tenant 403 collision
        st_a, body_a, _ = _http_call(
            base,
            "/v1/chat/completions",
            method="POST",
            payload={"model": "shared-name", "messages": [{"role": "user", "content": "hi acme"}]},
            headers=hdr_acme,
        )
        assert st_a == 200, body_a

        # Before globex loads anything, globex sees 0 tenant-scoped slots/loads on /v1/lora/stats
        st_gs, g_stats, _ = _http_call(base, "/v1/lora/stats", headers=hdr_globex)
        assert st_gs == 200 and g_stats["used_slots"] == 0 and g_stats["loads"] == 0

        st_g, body_g, _ = _http_call(
            base,
            "/v1/chat/completions",
            method="POST",
            payload={"model": "shared-name", "messages": [{"role": "user", "content": "hi globex"}]},
            headers=hdr_globex,
        )
        assert st_g == 200, body_g

        # Verify distinct slots & tenant ownership preserved
        assert len(eng._lora_slots) == 2
        assert {s["tenant_id"] for s in eng._lora_slots.values()} == {"acme", "globex"}

        # Cross-tenant access to acme/only-acme remains 403
        st_x, _, _ = _http_call(
            base,
            "/v1/chat/completions",
            method="POST",
            payload={"model": "aithercore-14b-spine-v2.1", "lora_id": "only-acme", "messages": [{"role": "user", "content": "steal"}]},
            headers=hdr_globex,
        )
        assert st_x == 403

        # 2. Non-admin tenant gets 403 on admin-only mutating/shared endpoints
        for method, ep, body in (
            ("GET", "/molora-router?reset=1", None),
            ("GET", "/slots", None),
            ("POST", "/v1/world/load", {"weights": {}}),
            ("POST", "/v1/world/observe", {"transitions": []}),
            ("POST", "/v1/images/loras/apply", {"clear": True}),
            ("POST", "/v1/audio/music/loras/apply", {"clear": True}),
        ):
            st_403, _, _ = _http_call(base, ep, method=method, payload=body, headers=hdr_acme)
            assert st_403 == 403, f"Expected 403 on {method} {ep}, got {st_403}"

        assert _http_call(base, "/molora-router", headers=hdr_acme)[0] == 200
        assert _http_call(base, "/molora-router?reset=1", headers=hdr_admin)[0] == 200
        assert _http_call(base, "/slots", headers=hdr_admin)[0] == 200

        # 3. trust_tenant_header sanitizes X-Tenant-Id (rejects traversal/slash/whitespace with 400)
        for bad_tid in ("../etc", "acme/sub", "bad tid", "acme\\evil"):
            st_bad, _, _ = _http_call(
                base,
                "/v1/chat/completions",
                method="POST",
                payload={"model": "aithercore-14b-spine-v2.1", "messages": [{"role": "user", "content": "hi"}]},
                headers={"Authorization": "Bearer gw-tok-secret", "X-Tenant-Id": bad_tid},
            )
            assert st_bad == 400, f"Expected 400 for X-Tenant-Id={bad_tid!r}, got {st_bad}"
    finally:
        srv.shutdown()
        srv.server_close()


def test_iter2_high2_and_high4_mount_with_path_bare_lora_id_and_ontology_world_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Iter2-High-2 + Iter2-High-4: bare lora_id mount/load with path per tenant; ontology/world/loras guards."""
    monkeypatch.delenv("AWZEAL_API_TOKEN", raising=False)
    lora_root = tmp_path / "loras"
    (lora_root / "acme").mkdir(parents=True)
    (lora_root / "globex").mkdir(parents=True)
    _write_test_gguf(lora_root / "acme" / "shared-name.gguf", seed=301)
    _write_test_gguf(lora_root / "acme" / "other.gguf", seed=302)
    _write_test_gguf(lora_root / "globex" / "shared-name.gguf", seed=401)
    _write_test_gguf(lora_root / "globex" / "shared-load.gguf", seed=402)
    _write_test_gguf(lora_root / "acme" / "shared-load.gguf", seed=303)

    acl_cfg = {
        "lora_dir": str(lora_root),
        "tenants": {
            "acme": {"tokens": ["tok-acme"], "allowed_loras": ["shared-name", "shared-load", "acme/*"], "is_admin": False},
            "globex": {"tokens": ["tok-globex"], "allowed_loras": ["shared-name", "shared-load", "globex/*"], "is_admin": False},
            "admin": {"tokens": ["tok-admin"], "allowed_loras": ["*"], "is_admin": True},
        },
    }
    eng = _make_mock_engine(tmp_path, cuda_lib=MockCudaLib(num_slots=4), max_slots=4, vram_budget_mb=0)
    eng.configure_lora_cache(lora_dir=lora_root)

    class _FakeEmbed:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self.slab_dir = str(tmp_path / "slabs")

        def status(self) -> dict[str, Any]:
            return {"ready": False}

        def resolve_ontology(self, **kw: Any) -> dict[str, Any]:
            self.calls.append(dict(kw))
            return {"tenant_id": kw["tenant_id"], "n_terms": 1, "kernel_us": 5, "matches": ["ok"]}

    class _FakeWorld:
        def status(self) -> dict[str, Any]:
            return {"loaded": True, "transitions": 10, "agents": ["internal_agent"]}

        def predict(self, *a: Any, **kw: Any) -> dict[str, Any]:
            return {"predicted": [0.1], "agent_id": kw.get("agent_id", "agent.unknown")}

        def rollout(self, *a: Any, **kw: Any) -> dict[str, Any]:
            return {"branches": []}

    class _FakeMedia:
        def status(self) -> dict[str, Any]:
            return {"loaded": True, "refittable": True}

        def list_loras(self) -> list[str]:
            return ["secret_lora"]

    eng._embed_engine = _FakeEmbed()  # type: ignore[attr-defined]
    eng._world_model = _FakeWorld()  # type: ignore[attr-defined]
    eng._sana_engine = _FakeMedia()  # type: ignore[attr-defined]
    eng._acestep_engine = _FakeMedia()  # type: ignore[attr-defined]
    (tmp_path / "slabs").mkdir(exist_ok=True)
    plane = srv_mod.AwzealControlPlane(eng)

    srv = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        srv_mod.make_handler(eng, control_plane=plane, bind_host="127.0.0.1", tenant_acl=acl_cfg),
    )
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    hdr_acme = {"Authorization": "Bearer tok-acme"}
    hdr_globex = {"Authorization": "Bearer tok-globex"}
    hdr_admin = {"Authorization": "Bearer tok-admin"}
    try:
        # 1. Both acme and globex can POST /lora-adapters/mount with same bare lora_id & own path
        st_m_a, b_m_a, _ = _http_call(
            base,
            "/lora-adapters/mount",
            method="POST",
            payload={"lora_id": "shared-name", "path": "acme/shared-name.gguf"},
            headers=hdr_acme,
        )
        assert st_m_a == 200 and b_m_a["lora_id"] == "shared-name", b_m_a

        st_m_g, b_m_g, _ = _http_call(
            base,
            "/lora-adapters/mount",
            method="POST",
            payload={"lora_id": "shared-name", "path": "globex/shared-name.gguf"},
            headers=hdr_globex,
        )
        assert st_m_g == 200 and b_m_g["lora_id"] == "shared-name", b_m_g
        assert b_m_a["slot_id"] != b_m_g["slot_id"]

        # 2. Both acme and globex can POST /v1/lora/load with same bare lora_id & own path
        st_l_a, _, _ = _http_call(
            base,
            "/v1/lora/load",
            method="POST",
            payload={"lora_id": "shared-load", "path": "acme/shared-load.gguf"},
            headers=hdr_acme,
        )
        st_l_g, _, _ = _http_call(
            base,
            "/v1/lora/load",
            method="POST",
            payload={"lora_id": "shared-load", "path": "globex/shared-load.gguf"},
            headers=hdr_globex,
        )
        assert st_l_a == 200 and st_l_g == 200

        # 3. Cross-tenant path hijack and same-tenant path override remain 403
        assert _http_call(
            base,
            "/lora-adapters/mount",
            method="POST",
            payload={"lora_id": "shared-name", "path": "globex/shared-name.gguf"},
            headers=hdr_acme,
        )[0] == 403
        assert _http_call(
            base,
            "/lora-adapters/mount",
            method="POST",
            payload={"lora_id": "shared-name", "path": "acme/other.gguf"},
            headers=hdr_acme,
        )[0] == 403

        # 4. POST /v1/ontology/resolve enforces tenant binding & slab_path guard
        assert _http_call(
            base,
            "/v1/ontology/resolve",
            method="POST",
            payload={"tenant_id": "globex", "query_text": "secret"},
            headers=hdr_acme,
        )[0] == 403
        assert _http_call(
            base,
            "/v1/ontology/resolve",
            method="POST",
            payload={"tenant_id": "acme", "slab_path": "globex.ont.bin", "query_text": "x"},
            headers=hdr_acme,
        )[0] == 403
        st_ont_ok, b_ont_ok, _ = _http_call(
            base,
            "/v1/ontology/resolve",
            method="POST",
            payload={"query_text": "own"},
            headers=hdr_acme,
        )
        assert st_ont_ok == 200 and b_ont_ok["tenant_id"] == "acme"
        st_ont_adm, b_ont_adm, _ = _http_call(
            base,
            "/v1/ontology/resolve",
            method="POST",
            payload={"tenant_id": "globex", "query_text": "admin-ok"},
            headers=hdr_admin,
        )
        assert st_ont_adm == 200 and b_ont_adm["tenant_id"] == "globex"

        # 5. Shared world/image/music endpoints blocked 403 for non-admin, allowed 200 for admin
        for method, ep, body in (
            ("GET", "/v1/world/status", None),
            ("POST", "/v1/world/predict", {"state": [0.0], "action": "step"}),
            ("POST", "/v1/world/rollout", {"state": [0.0], "branches": []}),
            ("GET", "/v1/images/loras", None),
            ("GET", "/v1/audio/music/loras", None),
        ):
            assert _http_call(base, ep, method=method, payload=body, headers=hdr_acme)[0] == 403, f"Expected 403 for non-admin {method} {ep}"
            assert _http_call(base, ep, method=method, payload=body, headers=hdr_admin)[0] == 200, f"Expected 200 for admin {method} {ep}"
    finally:
        srv.shutdown()
        srv.server_close()


