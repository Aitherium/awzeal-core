"""Unit + C/CUDA engine + HTTP tests for AitherKVCache (TQ2), dynamic auto-ctx, and Aither catalog."""
from __future__ import annotations

import ctypes
import json
import mmap
import os
import sys
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import aithercore_docker_entrypoint as entrypoint  # noqa: E402
import awzeal_qwen4_v2_serve as q4_serve  # noqa: E402
import awzeal_serve as bz_serve  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Exact AitherKVCache byte math & auto-ctx sizing (bonsai CPU + CUDA)
# ---------------------------------------------------------------------------


def test_bonsai_kv_bytes_per_token_exact_formulas() -> None:
    # AitherBits-4B-v3-Omni: 8 attn layers (of 32), 4 KV heads, D=256
    tq2_bpt, fp16_bpt, eff = bz_serve.kv_bytes_per_token_for_geometry(8, 4, 256, "tq2")
    assert eff == "tq2"
    assert fp16_bpt == 4 * 8 * 4 * 256 == 32768
    assert tq2_bpt == 2 * 8 * 4 * (64 + 2) == 4224
    assert round(fp16_bpt / tq2_bpt, 2) == 7.76

    # AitherCore-14B: 40 attn layers, 8 KV heads, D=128
    tq2_14, fp16_14, eff_14 = bz_serve.kv_bytes_per_token_for_geometry(40, 8, 128, "tq2")
    assert eff_14 == "tq2"
    assert fp16_14 == 4 * 40 * 8 * 128 == 163840
    assert tq2_14 == 2 * 40 * 8 * (32 + 2) == 21760
    assert round(fp16_14 / tq2_14, 2) == 7.53

    # Non-power-of-two head_dim safely falls back to fp16
    bpt_fb, fp16_fb, eff_fb = bz_serve.kv_bytes_per_token_for_geometry(8, 4, 96, "tq2")
    assert eff_fb == "fp16"
    assert bpt_fb == fp16_fb


def test_bonsai_auto_ctx_aitherbits_4b_omni_cpu_and_cuda() -> None:
    meta_bits = {
        "arch": "qwen35",
        "model_bytes": 1_502_550_848,  # 1.40 GiB
        "n_layer": 32,
        "n_attn": 8,
        "n_rec": 24,
        "n_head_kv": 4,
        "head_dim": 256,
        "n_ctx_train": 262144,
        "rope_scaling_type": "none",
        "has_yarn": False,
        "conv_k": 4,
        "conv_ch": 8192,
        "d_state": 128,
        "dt_rank": 32,
    }
    # CPU with 4 GiB free RAM: TQ2 fits full 262K native ctx in ~1.03 GiB KV!
    cpu_res = bz_serve.resolve_bonsai_ctx_and_arena(
        "/models/AitherBits-4B-v3-Hadamard-PTQ2_A32.gguf",
        ctx_spec="auto",
        kv_quant="tq2",
        slots=1,
        cuda_lib_path=None,
        arena_mb=0,
        meta_override=meta_bits,
        free_ram_override=4 * 1024**3,
    )
    assert cpu_res["kv_quant"] == "tq2"
    assert cpu_res["ctx"] == 262144
    assert cpu_res["n_ctx_train"] == 262144
    assert cpu_res["kv_total_bytes"] == 262144 * 4224  # 1,107,296,256 B (~1.03 GiB)
    assert cpu_res["arena_mb"] > 1100

    # CUDA 12 GiB GPU (11.4 GiB free), 1 slot (no +1 dummy slot when n_slots=1 -> alloc_slots=1): fits full 262K!
    cuda_res = bz_serve.resolve_bonsai_ctx_and_arena(
        "/models/AitherBits-4B-v3-Hadamard-PTQ2_A32.gguf",
        ctx_spec="auto",
        kv_quant="tq2",
        slots=1,
        cuda_lib_path="/fake/libawzeal_cuda.so",
        arena_mb=0,
        meta_override=meta_bits,
        free_vram_override=int(11.4 * 1024**3),
    )
    assert cuda_res["kv_quant"] == "tq2"
    assert cuda_res["ctx"] == 262144
    assert cuda_res["alloc_slots"] == 1
    assert cuda_res["kv_total_bytes"] == 262144 * 4224


def test_bonsai_auto_ctx_aithercore_14b_and_honest_train_ceiling() -> None:
    meta_14b = {
        "arch": "mistral3",
        "model_bytes": 6_485_000_000,  # ~6.04 GiB
        "n_layer": 40,
        "n_attn": 40,
        "n_rec": 0,
        "n_head_kv": 8,
        "head_dim": 128,
        "n_ctx_train": 262144,
        "rope_scaling_type": "yarn",
        "has_yarn": True,
    }
    # 12 GiB RTX 5070 (11.4 GiB free), 1 slot (+1 dummy): TQ2 unlocks ~99K vs FP16 ~13K!
    tq2_res = bz_serve.resolve_bonsai_ctx_and_arena(
        "/models/AitherCore-14B-Hadamard-Mixed.gguf",
        ctx_spec="auto",
        kv_quant="tq2",
        slots=1,
        cuda_lib_path="/fake/libawzeal_cuda.so",
        meta_override=meta_14b,
        free_vram_override=int(11.4 * 1024**3),
    )
    fp16_res = bz_serve.resolve_bonsai_ctx_and_arena(
        "/models/AitherCore-14B-Hadamard-Mixed.gguf",
        ctx_spec="auto",
        kv_quant="fp16",
        slots=1,
        cuda_lib_path="/fake/libawzeal_cuda.so",
        meta_override=meta_14b,
        free_vram_override=int(11.4 * 1024**3),
    )
    assert tq2_res["ctx"] >= 96000
    assert tq2_res["ctx"] > fp16_res["ctx"] * 7
    assert tq2_res["has_yarn"] is True

    # Truthful ceiling: 32K model without YaRN NEVER inflates beyond n_ctx_train=32768 even with 128 GiB VRAM
    meta_32k = {
        "arch": "qwen3",
        "model_bytes": 950_000_000,
        "n_layer": 36,
        "n_attn": 36,
        "n_rec": 0,
        "n_head_kv": 8,
        "head_dim": 128,
        "n_ctx_train": 32768,
        "rope_scaling_type": "none",
        "has_yarn": False,
    }
    honest = bz_serve.resolve_bonsai_ctx_and_arena(
        "/models/old-32k.gguf",
        ctx_spec="auto",
        kv_quant="tq2",
        slots=1,
        cuda_lib_path="/fake/libawzeal_cuda.so",
        meta_override=meta_32k,
        free_vram_override=128 * 1024**3,
    )
    assert honest["ctx"] == 32768
    assert honest["n_ctx_train"] == 32768
    assert honest["ctx_exceeds_train"] is False


# ---------------------------------------------------------------------------
# 2. Qwen4-v2 (AitherZeal-35B) paged KV math up to 1M & truthful VRAM caps
# ---------------------------------------------------------------------------


def test_qwen4_v2_budget_reaches_1m_and_caps_truthfully() -> None:
    # 12 GiB RTX 5070 (11.5 GiB free) + AitherZeal-35B-128E (5.49 GiB weights, 1 slot, tq2) -> full 1M!
    b_128e = q4_serve.compute_qwen4_kv_budget(
        free_vram_bytes=int(11.5 * 1024**3),
        weights_bytes=int(5.49 * 1024**3),
        state_overhead=242 * 1024**2,
        vram_headroom_gib=0.45,
        max_ctx="auto",
        n_slots=1,
        kv_quant="tq2",
        n_ctx_train=1048576,
    )
    assert b_128e["effective_max_ctx"] == 1048576
    assert b_128e["desired_pages"] == 16384
    assert b_128e["bytes_per_page"] == 205 * 1024
    assert round(16384 * b_128e["bytes_per_page"] / 1024**3, 3) == 3.203

    # 12 GiB RTX 5070 (11.5 GiB free) + AitherZeal-35B-256E (8.81 GiB weights, 1 slot, tq2) -> honest ~650K, NOT fake 1M!
    b_256e_12g = q4_serve.compute_qwen4_kv_budget(
        free_vram_bytes=int(11.5 * 1024**3),
        weights_bytes=int(8.81 * 1024**3),
        state_overhead=242 * 1024**2,
        vram_headroom_gib=0.45,
        max_ctx="auto",
        n_slots=1,
        kv_quant="tq2",
        n_ctx_train=1048576,
    )
    assert 500_000 < b_256e_12g["effective_max_ctx"] < 750_000
    assert b_256e_12g["kv_pool_bytes"] <= b_256e_12g["avail_for_kv"]

    # 32 GiB RTX 5090 (31 GiB free) + AitherZeal-35B-256E (4 slots, tq3) -> full 1M!
    b_5090 = q4_serve.compute_qwen4_kv_budget(
        free_vram_bytes=31 * 1024**3,
        weights_bytes=int(8.81 * 1024**3),
        state_overhead=440 * 1024**2,
        vram_headroom_gib=0.45,
        max_ctx="auto",
        n_slots=4,
        kv_quant="tq3",
        n_ctx_train=1048576,
    )
    assert b_5090["effective_max_ctx"] == 1048576
    assert b_5090["bytes_per_page"] == 320 * 1024

    # Explicit request > 1M is honestly clamped to C engine ceiling 1,048,576
    b_over = q4_serve.compute_qwen4_kv_budget(
        free_vram_bytes=128 * 1024**3,
        weights_bytes=int(8.81 * 1024**3),
        state_overhead=242 * 1024**2,
        max_ctx=2_000_000,
        n_slots=1,
        kv_quant="tq2",
        n_ctx_train=1048576,
    )
    assert b_over["effective_max_ctx"] == 1048576


# ---------------------------------------------------------------------------
# 3. HTTP /v1/models & /health metadata on both servers (no bogus 8192 fallback)
# ---------------------------------------------------------------------------


def test_qwen4_v2_http_models_and_health_expose_true_ctx_and_aitherkvcache() -> None:
    class _StubQ4Engine:
        gguf_path = "/models/AitherZeal-35B-v2-128E-PTQ1_0-MoTE.gguf"
        mmproj_path = None
        mmproj_ready = False
        mmproj_vram_bytes = 0
        exp_type = 143
        gpu_exp_layers = 40
        gpu_bytes = int(5.49 * 1024**3)
        mtp_info = None
        dflash2_info = None
        _ple_buf = b""
        ple_mode = "ssd-lru"
        ple_type = 6
        ple_row_bytes = 88
        ple_path = gguf_path
        ple_is_sidecar = False
        graph_captured = True
        max_ctx = 1048576
        n_ctx_train = 1048576
        n_slots = 1
        kv_quant_str = "tq2"
        kv_bytes_per_page = 205 * 1024
        lora_supported = True
        logprobs_supported = True
        meta = {"prism.hadamard.block_size": 128, "awzeal.quant.policy": "ptq1_0"}

        def kv_stats(self):
            return (0, 16384)

        def list_lora_adapters(self):
            return []

    class _StubQ4Sched:
        engine = _StubQ4Engine()
        model_id = "aitherzeal-35b-128e"
        extra_aliases = ["aitherzeal-35b"]
        started_at = time.time()
        last_single_tps = 72.5
        last_batch_tps = 72.5
        last_batch_size = 1
        requests_served = 0

        def slots_snapshot(self):
            return [{"id": 0, "is_processing": False, "pos": 0, "n_ctx": 1048576, "state": "idle"}]

        def scheduler_status(self):
            return {"policy": "interleaved-chunked-prefill/v1"}

    srv = ThreadingHTTPServer(("127.0.0.1", 0), q4_serve._make_handler(_StubQ4Sched()))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        models = json.loads(urllib.request.urlopen(f"{base}/v1/models", timeout=5).read())
        assert len(models["data"]) == 2
        row = models["data"][0]
        assert row["id"] == "aitherzeal-35b-128e"
        assert row["max_model_len"] == 1048576
        assert row["context_length"] == 1048576
        assert row["capabilities"]["aitherkvcache"] is True
        assert row["meta"]["n_ctx"] == 1048576
        assert row["meta"]["n_ctx_train"] == 1048576
        assert row["meta"]["kv_quant"] == "tq2"
        assert row["meta"]["aitherkvcache"]["enabled"] is True
        assert row["meta"]["aitherkvcache"]["format"] == "tq2"
        assert row["meta"]["aitherkvcache"]["bytes_per_page"] == 205 * 1024
        assert row["meta"]["aitherkvcache"]["bytes_per_token"] == 3280
        assert row["meta"]["aitherkvcache"]["compression_ratio"] == 6.44

        health = json.loads(urllib.request.urlopen(f"{base}/health", timeout=5).read())
        assert health["max_ctx"] == 1048576
        assert health["n_ctx"] == 1048576
        assert health["context_length"] == 1048576
        assert health["max_model_len"] == 1048576
        assert health["kv_quant"] == "tq2"
        assert health["aitherkvcache"]["tokens_capacity"] == 1048576
    finally:
        srv.shutdown()
        srv.server_close()


def test_bonsai_http_models_health_slots_props_expose_true_kv_and_ctx() -> None:
    eng = object.__new__(bz_serve.AwzealBonsaiEngine)
    eng.alias = "aitherbits-4b-v3-omni"
    eng.extra_aliases = []
    eng.compat_aliases = []
    eng.model_path = "/models/AitherBits-4B-v3-Hadamard-PTQ2_A32.gguf"
    eng.mmproj_path = None
    eng.mmproj_ready = False
    eng.ctx = 262144
    eng.n_ctx_train = 262144
    eng.kv_quant = "tq2"
    eng.kv_bytes_per_token = 4224
    eng.kv_fp16_bytes_per_token = 32768
    eng.kv_total_bytes = 262144 * 4224
    eng.has_yarn = False
    eng.rope_scaling = "none"
    eng.threads = 8
    eng.arena_used_mb = 1120.5
    eng.load_ms = 85.0
    eng.vocab_size = 248320
    eng.num_slots = 1
    eng._lock = threading.RLock()
    eng._cuda_lib = None
    eng._embed_engine = None
    eng._whisper_engine = None
    eng._phoneme_engine = None
    eng._kokoro_engine = None
    eng._chatterbox_engine = None
    eng._sana_engine = None
    eng._acestep_engine = None
    eng._edit_bank = bz_serve.EditBank(None)
    eng._world_model = bz_serve.WorldModelEngine(None)
    eng._lora_adapters = []
    eng._molora_router = None
    eng._slot_meta = {0: {"id": 0, "state": "idle", "filename": None, "bytes": 0}}

    plane = bz_serve.AwzealControlPlane(eng)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), bz_serve.make_handler(eng, control_plane=plane, bind_host="127.0.0.1"))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        models = json.loads(urllib.request.urlopen(f"{base}/v1/models", timeout=5).read())
        row = models["data"][0]
        assert row["id"] == "aitherbits-4b-v3-omni"
        assert row["max_model_len"] == 262144
        assert row["context_length"] == 262144
        assert row["meta"]["n_ctx"] == 262144
        assert row["meta"]["n_ctx_train"] == 262144
        assert row["meta"]["kv_quant"] == "tq2"
        assert row["meta"]["kv_bytes_per_token"] == 4224
        assert row["meta"]["aitherkvcache"]["enabled"] is True
        assert row["meta"]["aitherkvcache"]["compression_ratio"] == 7.76

        health = json.loads(urllib.request.urlopen(f"{base}/health", timeout=5).read())
        assert health["n_ctx"] == 262144
        assert health["context_length"] == 262144
        assert health["max_model_len"] == 262144
        assert health["kv_quant"] == "tq2"
        assert health["aitherkvcache"]["format"] == "tq2"

        slots = json.loads(urllib.request.urlopen(f"{base}/slots", timeout=5).read())
        assert slots["slots"][0]["kv_quant"] == "tq2"
        assert slots["slots"][0]["kv_format"] == "turboquant-ternary-1.58b"

        # Flip to fp16 and confirm /slots & /props never lie about turboquant
        eng.kv_quant = "fp16"
        eng.kv_bytes_per_token = 32768
        slots_fp16 = json.loads(urllib.request.urlopen(f"{base}/slots", timeout=5).read())
        assert slots_fp16["slots"][0]["kv_quant"] == "fp16"
        assert slots_fp16["slots"][0]["kv_format"] == "fp16"
        props_fp16 = json.loads(urllib.request.urlopen(f"{base}/props", timeout=5).read())
        assert props_fp16["kv_quant"] == "fp16"
        assert "fp16-kv" in props_fp16["features"]
        assert "turboquant-1.58b-kv" not in props_fp16["features"]
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# 4. Docker entrypoint CATALOG, aliases, CTX=auto, KV_QUANT=tq2, no 4K/8K clamps
# ---------------------------------------------------------------------------


def test_entrypoint_catalog_aliases_and_launch_commands(tmp_path: Path) -> None:
    required_presets = {
        "3b", "3b-ptq2", "8b", "8b-ptq2", "14b", "14b-ptq2",
        "aitherbits-4b-omni", "aitherbits-4b",
        "aitherzeal-35b-lb2", "aitherzeal-35b-128e", "aitherzeal-35b",
        "aitherzeal-35b-orchestrator", "aitherzeal-35b-engineer",
        "bonsai2.5-27b",
    }
    assert required_presets.issubset(set(entrypoint.CATALOG.keys()))
    assert entrypoint.CATALOG["aitherzeal-35b"]["alias"] == "aitherzeal-35b-v3"
    assert entrypoint.resolve_preset_key("zeal") == "aitherzeal-35b"
    assert entrypoint.resolve_preset_key("aitherzeal-35b-v3") == "aitherzeal-35b"
    assert entrypoint.resolve_preset_key("bonsai2.5") == "bonsai2.5-27b"

    # Every canonical alias resolves cleanly to its catalog key
    for k, entry in entrypoint.CATALOG.items():
        assert entrypoint.resolve_preset_key(entry["alias"]) == k
        assert entry["n_ctx_train"] in (262144, 1048576)
        assert entry["default_kv_quant"] == "tq2"

    # Honest error for unsupported AitherGale-95B (nemochonk) and retired pools
    with pytest.raises(NotImplementedError, match="nemochonk"):
        entrypoint.resolve_preset_key("aithergale-95b")
    for retired in ("deepseek-v4-flash-pool", "deepseek-v4.1-flash-pool"):
        with pytest.raises(NotImplementedError, match="retired"):
            entrypoint.resolve_preset_key(retired)

    # Fake prefix with libraries present
    out_dir = tmp_path / "out-bonsai"
    out_dir.mkdir()
    for name in ("libawzeal_bonsai.so", "libawzeal_cuda.so", "libawzeal_qwen4_v2.so"):
        (out_dir / name).write_bytes(b"")

    # Qwen4-v2 defaults to --max-ctx auto --kv-quant tq2 (NO 8192 clamp!)
    cmd_q4, backend_q4 = entrypoint.build_launch_command(
        engine="qwen4_v2",
        model_path=Path("/models/AitherZeal-35B-v2-128E-PTQ1_0-MoTE.gguf"),
        alias="aitherzeal-35b-128e",
        prefix=tmp_path,
        ctx_spec="auto",
        kv_quant="tq2",
        has_gpu=True,
    )
    assert "--max-ctx" in cmd_q4 and cmd_q4[cmd_q4.index("--max-ctx") + 1] == "auto"
    assert "--kv-quant" in cmd_q4 and cmd_q4[cmd_q4.index("--kv-quant") + 1] == "tq2"
    assert "8192" not in cmd_q4
    assert "kv=tq2" in backend_q4

    # Explicit 1M context passes through untouched
    cmd_1m, _ = entrypoint.build_launch_command(
        engine="qwen4_v2",
        model_path=Path("/models/AitherZeal-35B-v2-128E-PTQ1_0-MoTE.gguf"),
        alias="aitherzeal-35b-128e",
        prefix=tmp_path,
        ctx_spec="1048576",
        kv_quant="tq3",
        has_gpu=True,
    )
    assert cmd_1m[cmd_1m.index("--max-ctx") + 1] == "1048576"
    assert cmd_1m[cmd_1m.index("--kv-quant") + 1] == "tq3"

    # Bonsai defaults to --ctx auto --kv-quant tq2 --arena-mb 0 (NO 4096 clamp!)
    cmd_bz, backend_bz = entrypoint.build_launch_command(
        engine="bonsai",
        model_path=Path("/models/AitherBits-4B-v3-Hadamard-PTQ2_A32.gguf"),
        alias="aitherbits-4b-v3-omni",
        prefix=tmp_path,
        ctx_spec="auto",
        kv_quant="tq2",
        has_gpu=False,
    )
    assert cmd_bz[cmd_bz.index("--ctx") + 1] == "auto"
    assert cmd_bz[cmd_bz.index("--kv-quant") + 1] == "tq2"
    assert cmd_bz[cmd_bz.index("--arena-mb") + 1] == "0"
    assert "4096" not in cmd_bz
    assert "kv=tq2" in backend_bz


# ---------------------------------------------------------------------------
# 5. Live native C library test: CPU TQ2 vs FP16 KV memory & logits parity
# ---------------------------------------------------------------------------


def test_native_bonsai_cpu_tq2_compression_and_stats(tmp_path: Path) -> None:
    lib_path = REPO_ROOT / "build" / "libawzeal_bonsai.so"
    if not lib_path.is_file():
        pytest.skip("build/libawzeal_bonsai.so not built")

    from test_mistral3_native_parity import _build_fixture  # noqa: E402

    gguf_path, _lora_path, _deq, _deltas = _build_fixture(tmp_path, linear_type=145, orig_ctx=16)
    gguf_bytes = gguf_path.read_bytes()
    gguf_buf = (ctypes.c_uint8 * len(gguf_bytes)).from_buffer_copy(gguf_bytes)
    lib = ctypes.CDLL(str(lib_path))
    lib.bz_init.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int64]
    lib.bz_init.restype = ctypes.c_int64
    lib.bz_set_gpu_only_kv.argtypes = [ctypes.c_int]
    lib.bz_set_kv_quant.argtypes = [ctypes.c_int]
    lib.bz_get_kv_quant.restype = ctypes.c_int
    lib.bz_stat.argtypes = [ctypes.c_int64]
    lib.bz_stat.restype = ctypes.c_int64
    lib.bz_eval.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    lib.bz_eval.restype = ctypes.c_void_p

    ctx = 16384
    arena_sz = 96 * 1024 * 1024
    arena = mmap.mmap(-1, arena_sz, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    arena_ptr = ctypes.addressof(ctypes.c_char.from_buffer(arena))
    prompt = [1, 11, 22, 33, 44, 55, 66, 77]
    c_ids = (ctypes.c_int32 * len(prompt))(*prompt)

    try:
        # Also verify our pure-Python GGUF header reader matches C bz_stat!
        hdr = bz_serve.read_gguf_kv_meta(str(gguf_path))
        assert hdr["arch"] == "mistral3"
        assert hdr["n_ctx_train"] == 262144
        assert hdr["n_attn"] == 2
        assert hdr["n_head_kv"] == 2
        assert hdr["head_dim"] == 128
        assert hdr["has_yarn"] is True

        # FP16 baseline at ctx=16384
        lib.bz_set_gpu_only_kv(0)
        lib.bz_set_kv_quant(0)
        assert lib.bz_init(ctypes.addressof(gguf_buf), len(gguf_bytes), arena_ptr, arena_sz, ctx) == 0
        assert lib.bz_get_kv_quant() == 0
        assert lib.bz_stat(1) == ctx
        assert lib.bz_stat(7) == 262144  # mistral3.context_length
        assert lib.bz_stat(8) == 2       # n_attn
        assert lib.bz_stat(9) == 2       # n_head_kv
        assert lib.bz_stat(10) == 128    # head_dim
        assert lib.bz_stat(11) == 0      # fp16
        assert lib.bz_stat(12) == 1      # yarn
        arena_fp16 = int(lib.bz_stat(2))
        p_fp16 = lib.bz_eval(c_ids, len(prompt), 0, 1)
        assert p_fp16
        logits_fp16 = np.ctypeslib.as_array(ctypes.cast(p_fp16, ctypes.POINTER(ctypes.c_float)), shape=(256,)).copy()

        # TQ2 compressed KV at same ctx=16384
        lib.bz_set_kv_quant(1)
        assert lib.bz_init(ctypes.addressof(gguf_buf), len(gguf_bytes), arena_ptr, arena_sz, ctx) == 0
        assert lib.bz_get_kv_quant() == 1
        assert lib.bz_stat(11) == 1
        arena_tq2 = int(lib.bz_stat(2))
        p_tq2 = lib.bz_eval(c_ids, len(prompt), 0, 1)
        assert p_tq2
        logits_tq2 = np.ctypeslib.as_array(ctypes.cast(p_tq2, ctypes.POINTER(ctypes.c_float)), shape=(256,)).copy()

        # Exact KV delta check: FP16 KV = 4*2*2*128*16384 = 33,554,432 B; TQ2 KV = 2*2*2*34*16384 = 4,456,448 B
        kv_saved = arena_fp16 - arena_tq2
        expected_saved = (4 * 2 * 2 * 128 - 2 * 2 * 2 * 34) * ctx
        assert abs(kv_saved - expected_saved) < 4096, f"saved={kv_saved} expected={expected_saved}"
        assert np.all(np.isfinite(logits_tq2))
        cos_sim = float(np.dot(logits_fp16, logits_tq2) / (np.linalg.norm(logits_fp16) * np.linalg.norm(logits_tq2)))
        assert cos_sim > 0.55, f"CPU TQ2 vs FP16 logit cos_sim too low: {cos_sim:.4f}"

        # Also prove high-ctx init (ctx=65536) fits easily in the same 96 MiB arena with TQ2!
        assert lib.bz_init(ctypes.addressof(gguf_buf), len(gguf_bytes), arena_ptr, arena_sz, 65536) == 0
        assert lib.bz_stat(1) == 65536
    finally:
        lib.bz_set_kv_quant(0)
        arena.close()


def test_native_cuda_kv_introspection_and_q4k_parity(tmp_path: Path) -> None:
    bonsai_so = REPO_ROOT / "build" / "libawzeal_bonsai.so"
    cuda_so = REPO_ROOT / "build" / "libawzeal_cuda.so"
    if not (bonsai_so.is_file() and cuda_so.is_file() and (Path("/dev/nvidia0").exists() or Path("/dev/dxg").exists())):
        pytest.skip("CUDA libs or GPU unavailable")

    import test_q4k_bonsai_parity as q4k_mod  # noqa: E402

    rng = np.random.default_rng(20261221)
    E, F, H, HK, D, V = 256, 512, 4, 2, 128, 64
    tokens = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"] + [f"t{i}" for i in range(4, V)]
    tok_types = [3, 3, 4, 4] + [1] * (V - 4)

    def _f32(arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        return q4k_mod.TYPE_F32, (a.shape[0],), a.tobytes()

    emb_raw = q4k_mod._pack_q4_k(rng.normal(0.0, 0.25, size=(V, E)).astype(np.float32))
    folded_names = [
        "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.attn_output.weight",
        "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight",
    ]
    tensors = {
        "token_embd.weight": (q4k_mod.TYPE_Q4_K, (E, V), emb_raw),
        "output_norm.weight": _f32(1.0 + rng.normal(0.0, 0.05, size=(E,))),
        "blk.0.attn_norm.weight": _f32(1.0 + rng.normal(0.0, 0.05, size=(E,))),
        "blk.0.ffn_norm.weight": _f32(1.0 + rng.normal(0.0, 0.05, size=(E,))),
        "blk.0.attn_q_norm.weight": _f32(1.0 + rng.normal(0.0, 0.05, size=(D,))),
        "blk.0.attn_k_norm.weight": _f32(1.0 + rng.normal(0.0, 0.05, size=(D,))),
        "blk.0.attn_q.weight": (q4k_mod.TYPE_PTQ2_A32, (E, H * D), q4k_mod._pack_ptq2_a32(rng.normal(0.0, 0.12, size=(H * D, E)).astype(np.float32))),
        "blk.0.attn_k.weight": (q4k_mod.TYPE_PTQ2_A32, (E, HK * D), q4k_mod._pack_ptq2_a32(rng.normal(0.0, 0.12, size=(HK * D, E)).astype(np.float32))),
        "blk.0.attn_v.weight": (q4k_mod.TYPE_PTQ2_A32, (E, HK * D), q4k_mod._pack_ptq2_a32(rng.normal(0.0, 0.12, size=(HK * D, E)).astype(np.float32))),
        "blk.0.attn_output.weight": (q4k_mod.TYPE_PTQ2_A32, (H * D, E), q4k_mod._pack_ptq2_a32(rng.normal(0.0, 0.12, size=(E, H * D)).astype(np.float32))),
        "blk.0.ffn_gate.weight": (q4k_mod.TYPE_PTQ2_A32, (E, F), q4k_mod._pack_ptq2_a32(rng.normal(0.0, 0.12, size=(F, E)).astype(np.float32))),
        "blk.0.ffn_up.weight": (q4k_mod.TYPE_PTQ2_A32, (E, F), q4k_mod._pack_ptq2_a32(rng.normal(0.0, 0.12, size=(F, E)).astype(np.float32))),
        "blk.0.ffn_down.weight": (q4k_mod.TYPE_PTQ2_A32, (F, E), q4k_mod._pack_ptq2_a32(rng.normal(0.0, 0.12, size=(E, F)).astype(np.float32))),
    }
    kvs = [
        ("general.architecture", q4k_mod.GGUF_TYPE_STRING, "qwen3"),
        ("qwen3.block_count", q4k_mod.GGUF_TYPE_UINT32, 1),
        ("qwen3.context_length", q4k_mod.GGUF_TYPE_UINT32, 4096),
        ("qwen3.embedding_length", q4k_mod.GGUF_TYPE_UINT32, E),
        ("qwen3.feed_forward_length", q4k_mod.GGUF_TYPE_UINT32, F),
        ("qwen3.attention.head_count", q4k_mod.GGUF_TYPE_UINT32, H),
        ("qwen3.attention.head_count_kv", q4k_mod.GGUF_TYPE_UINT32, HK),
        ("qwen3.attention.key_length", q4k_mod.GGUF_TYPE_UINT32, D),
        ("qwen3.rope.freq_base", q4k_mod.GGUF_TYPE_FLOAT32, 1000000.0),
        ("qwen3.attention.layer_norm_rms_epsilon", q4k_mod.GGUF_TYPE_FLOAT32, 1e-6),
        ("prism.hadamard.block_size", q4k_mod.GGUF_TYPE_INT32, 128),
        ("prism.hadamard.version", q4k_mod.GGUF_TYPE_INT32, 1),
        ("prism.hadamard.tied_output", q4k_mod.GGUF_TYPE_BOOL, False),
        ("prism.hadamard.weight_names", q4k_mod.GGUF_TYPE_ARRAY, (q4k_mod.GGUF_TYPE_STRING, folded_names)),
        ("prism.hadamard.sign_widths", q4k_mod.GGUF_TYPE_ARRAY, (q4k_mod.GGUF_TYPE_INT32, [E, F])),
        ("prism.hadamard.sign_values", q4k_mod.GGUF_TYPE_ARRAY, (q4k_mod.GGUF_TYPE_INT32, [1] * (E + F))),
        ("tokenizer.ggml.pre", q4k_mod.GGUF_TYPE_STRING, "qwen35"),
        ("tokenizer.ggml.tokens", q4k_mod.GGUF_TYPE_ARRAY, (q4k_mod.GGUF_TYPE_STRING, tokens)),
        ("tokenizer.ggml.token_type", q4k_mod.GGUF_TYPE_ARRAY, (q4k_mod.GGUF_TYPE_INT32, tok_types)),
        ("tokenizer.ggml.merges", q4k_mod.GGUF_TYPE_ARRAY, (q4k_mod.GGUF_TYPE_STRING, [])),
    ]
    gguf_path = tmp_path / "mini_q4k_cuda.gguf"
    q4k_mod._write_gguf(gguf_path, kvs, tensors)
    gguf_bytes = gguf_path.read_bytes()
    gguf_buf = (ctypes.c_uint8 * len(gguf_bytes)).from_buffer_copy(gguf_bytes)

    lib = ctypes.CDLL(str(bonsai_so))
    clib = ctypes.CDLL(str(cuda_so))
    lib.bz_init.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int64]
    lib.bz_init.restype = ctypes.c_int64
    lib.bz_set_gpu_only_kv.argtypes = [ctypes.c_int]
    lib.bz_set_kv_quant.argtypes = [ctypes.c_int]
    lib.bz_eval.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    lib.bz_eval.restype = ctypes.c_void_p
    lib.bz_fill_model_desc.argtypes = [ctypes.c_void_p]
    lib.bz_fill_model_desc.restype = ctypes.c_int
    lib.bz_set_gpu_hooks.argtypes = [ctypes.c_void_p]

    clib.awzeal_cuda_get_vram.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    clib.awzeal_cuda_get_vram.restype = ctypes.c_int
    clib.awzeal_cuda_init.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    clib.awzeal_cuda_init.restype = ctypes.c_int
    clib.awzeal_cuda_attach_model.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    clib.awzeal_cuda_attach_model.restype = ctypes.c_int
    clib.awzeal_cuda_kv_format.restype = ctypes.c_int
    clib.awzeal_cuda_kv_bytes_per_token.restype = ctypes.c_size_t
    clib.awzeal_cuda_kv_total_bytes.restype = ctypes.c_size_t

    fb, tb = ctypes.c_size_t(0), ctypes.c_size_t(0)
    assert clib.awzeal_cuda_get_vram(ctypes.byref(fb), ctypes.byref(tb)) == 0
    assert tb.value > 0

    arena_sz = 32 * 1024 * 1024
    arena = mmap.mmap(-1, arena_sz, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    arena_ptr = ctypes.addressof(ctypes.c_char.from_buffer(arena))
    prompt = [0, 5, 9, 13, 17]
    c_ids = (ctypes.c_int32 * len(prompt))(*prompt)
    old_kv = os.environ.get("AWZEAL_KV_FP16")
    old_slots = os.environ.get("AWZEAL_MAX_SLOTS")
    try:
        # 1. CPU reference on Q4_K tied embeddings + PTQ2_A32 weights
        lib.bz_set_gpu_only_kv(0)
        lib.bz_set_kv_quant(0)
        lib.bz_set_gpu_hooks(None)
        assert lib.bz_init(ctypes.addressof(gguf_buf), len(gguf_bytes), arena_ptr, arena_sz, 256) == 0
        p_cpu = lib.bz_eval(c_ids, len(prompt), 0, 1)
        assert p_cpu
        cpu_logits = np.ctypeslib.as_array(ctypes.cast(p_cpu, ctypes.POINTER(ctypes.c_float)), shape=(V,)).copy()

        # 2. CUDA FP16 parity on Q4_K (validates our new CUDA TYPE_Q4_K kernels!)
        os.environ["AWZEAL_KV_FP16"] = "1"
        os.environ["AWZEAL_MAX_SLOTS"] = "1"
        lib.bz_set_gpu_only_kv(1)
        assert lib.bz_init(ctypes.addressof(gguf_buf), len(gguf_bytes), arena_ptr, arena_sz, 256) == 0
        hooks = ctypes.create_string_buffer(256)
        desc = ctypes.create_string_buffer(65536)
        assert clib.awzeal_cuda_init(ctypes.byref(hooks), 1000) == 0
        assert lib.bz_fill_model_desc(ctypes.byref(desc)) == 0
        assert clib.awzeal_cuda_attach_model(ctypes.byref(desc), ctypes.byref(hooks)) == 0
        assert clib.awzeal_cuda_kv_format() == 0  # fp16
        bpt_fp16 = int(clib.awzeal_cuda_kv_bytes_per_token())
        assert bpt_fp16 == 4 * 1 * HK * D
        assert int(clib.awzeal_cuda_kv_total_bytes()) == 2 * 256 * bpt_fp16  # (1 + 1 dummy) slots
        lib.bz_set_gpu_hooks(ctypes.byref(hooks))
        p_gpu = lib.bz_eval(c_ids, len(prompt), 0, 1)
        assert p_gpu
        gpu_logits = np.ctypeslib.as_array(ctypes.cast(p_gpu, ctypes.POINTER(ctypes.c_float)), shape=(V,)).copy()
        cos_q4k = float(np.dot(cpu_logits, gpu_logits) / (np.linalg.norm(cpu_logits) * np.linalg.norm(gpu_logits)))
        assert cos_q4k > 0.995, f"CUDA Q4_K vs CPU cos_sim too low: {cos_q4k:.5f}"

        # 3. CUDA TQ2 introspection check (KV bytes/token ~7.53x smaller)
        os.environ["AWZEAL_KV_FP16"] = "0"
        assert clib.awzeal_cuda_attach_model(ctypes.byref(desc), ctypes.byref(hooks)) == 0
        assert clib.awzeal_cuda_kv_format() == 1  # tq2
        bpt_tq2 = int(clib.awzeal_cuda_kv_bytes_per_token())
        assert bpt_tq2 == 2 * 1 * HK * ((D // 4) + 2)
        assert int(clib.awzeal_cuda_kv_total_bytes()) == 2 * 256 * bpt_tq2
    finally:
        lib.bz_set_gpu_hooks(None)
        lib.bz_set_gpu_only_kv(0)
        if old_kv is None:
            os.environ.pop("AWZEAL_KV_FP16", None)
        else:
            os.environ["AWZEAL_KV_FP16"] = old_kv
        if old_slots is None:
            os.environ.pop("AWZEAL_MAX_SLOTS", None)
        else:
            os.environ["AWZEAL_MAX_SLOTS"] = old_slots
        arena.close()


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def test_native_bonsai_long_prompt_no_silent_truncation(tmp_path: Path) -> None:
    """Regression for >262KB and >65,536-token prompts in bz_tokenize, bz_chat_ids, and bz_init."""
    bonsai_so = REPO_ROOT / "build" / "libawzeal_bonsai.so"
    if not bonsai_so.is_file():
        pytest.skip("build/libawzeal_bonsai.so not built")

    import test_q4k_bonsai_parity as q4k_mod  # noqa: E402

    b2u = _gpt2_bytes_to_unicode()

    def enc(s: str) -> str:
        return "".join(b2u[b] for b in s.encode("utf-8"))

    # Build a full 256-byte GPT-2 BPE vocab plus merges for "hello", " world", " hello", " a", "中", "。"
    tokens: list[str] = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<s>", "[INST]", "[/INST]"]
    tok_types: list[int] = [3, 3, 4, 4, 3, 3, 3]
    for b in range(256):
        tokens.append(b2u[b])
        tok_types.append(1)

    merges: list[str] = []

    def add_merge(a: str, b: str) -> str:
        ab = a + b
        if ab not in tokens:
            tokens.append(ab)
            tok_types.append(1)
        merges.append(f"{a} {b}")
        return ab

    def add_word(word: str) -> None:
        syms = [b2u[b] for b in word.encode("utf-8")]
        cur = syms[0]
        for nxt in syms[1:]:
            cur = add_merge(cur, nxt)

    for w in ("hello", "world", "user", "assistant", "中", "。"):
        add_word(w)
    # Leading-space variants merge after the base word merges (matching real GPT-2 BPE ranks)
    add_merge(b2u[ord(" ")], enc("hello"))
    add_merge(b2u[ord(" ")], enc("world"))
    add_merge(b2u[ord(" ")], enc("a"))

    V = len(tokens)
    E, F, H, HK, D = 256, 512, 2, 2, 128
    rng = np.random.default_rng(20261222)

    def _f32(arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        return q4k_mod.TYPE_F32, (a.shape[0],), a.tobytes()

    emb_raw = q4k_mod._pack_q4_k(rng.normal(0.0, 0.1, size=(V, E)).astype(np.float32))
    tensors = {
        "token_embd.weight": (q4k_mod.TYPE_Q4_K, (E, V), emb_raw),
        "output_norm.weight": _f32(np.ones((E,), dtype=np.float32)),
        "blk.0.attn_norm.weight": _f32(np.ones((E,), dtype=np.float32)),
        "blk.0.ffn_norm.weight": _f32(np.ones((E,), dtype=np.float32)),
        "blk.0.attn_q_norm.weight": _f32(np.ones((D,), dtype=np.float32)),
        "blk.0.attn_k_norm.weight": _f32(np.ones((D,), dtype=np.float32)),
        "blk.0.attn_q.weight": (q4k_mod.TYPE_PTQ2_A32, (E, H * D), q4k_mod._pack_ptq2_a32(rng.normal(0.0, 0.1, size=(H * D, E)).astype(np.float32))),
        "blk.0.attn_k.weight": (q4k_mod.TYPE_PTQ2_A32, (E, HK * D), q4k_mod._pack_ptq2_a32(rng.normal(0.0, 0.1, size=(HK * D, E)).astype(np.float32))),
        "blk.0.attn_v.weight": (q4k_mod.TYPE_PTQ2_A32, (E, HK * D), q4k_mod._pack_ptq2_a32(rng.normal(0.0, 0.1, size=(HK * D, E)).astype(np.float32))),
        "blk.0.attn_output.weight": (q4k_mod.TYPE_PTQ2_A32, (H * D, E), q4k_mod._pack_ptq2_a32(rng.normal(0.0, 0.1, size=(E, H * D)).astype(np.float32))),
        "blk.0.ffn_gate.weight": (q4k_mod.TYPE_PTQ2_A32, (E, F), q4k_mod._pack_ptq2_a32(rng.normal(0.0, 0.1, size=(F, E)).astype(np.float32))),
        "blk.0.ffn_up.weight": (q4k_mod.TYPE_PTQ2_A32, (E, F), q4k_mod._pack_ptq2_a32(rng.normal(0.0, 0.1, size=(F, E)).astype(np.float32))),
        "blk.0.ffn_down.weight": (q4k_mod.TYPE_PTQ2_A32, (F, E), q4k_mod._pack_ptq2_a32(rng.normal(0.0, 0.1, size=(E, F)).astype(np.float32))),
    }

    def _make_model(arch: str, fname: str) -> bytes:
        kvs = [
            ("general.architecture", q4k_mod.GGUF_TYPE_STRING, arch),
            (f"{arch}.block_count", q4k_mod.GGUF_TYPE_UINT32, 1),
            (f"{arch}.context_length", q4k_mod.GGUF_TYPE_UINT32, 262144),
            (f"{arch}.embedding_length", q4k_mod.GGUF_TYPE_UINT32, E),
            (f"{arch}.feed_forward_length", q4k_mod.GGUF_TYPE_UINT32, F),
            (f"{arch}.attention.head_count", q4k_mod.GGUF_TYPE_UINT32, H),
            (f"{arch}.attention.head_count_kv", q4k_mod.GGUF_TYPE_UINT32, HK),
            (f"{arch}.attention.key_length", q4k_mod.GGUF_TYPE_UINT32, D),
            (f"{arch}.rope.freq_base", q4k_mod.GGUF_TYPE_FLOAT32, 1000000.0),
            (f"{arch}.attention.layer_norm_rms_epsilon", q4k_mod.GGUF_TYPE_FLOAT32, 1e-6),
            ("tokenizer.ggml.pre", q4k_mod.GGUF_TYPE_STRING, "qwen35"),
            ("tokenizer.ggml.bos_token_id", q4k_mod.GGUF_TYPE_UINT32, 4),
            ("tokenizer.ggml.tokens", q4k_mod.GGUF_TYPE_ARRAY, (q4k_mod.GGUF_TYPE_STRING, tokens)),
            ("tokenizer.ggml.token_type", q4k_mod.GGUF_TYPE_ARRAY, (q4k_mod.GGUF_TYPE_INT32, tok_types)),
            ("tokenizer.ggml.merges", q4k_mod.GGUF_TYPE_ARRAY, (q4k_mod.GGUF_TYPE_STRING, merges)),
        ]
        p = tmp_path / fname
        q4k_mod._write_gguf(p, kvs, tensors)
        return p.read_bytes()

    qwen_bytes = _make_model("qwen3", "long_prompt_qwen3.gguf")
    m3_bytes = _make_model("mistral3", "long_prompt_mistral3.gguf")

    lib = ctypes.CDLL(str(bonsai_so))
    lib.bz_init.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int64]
    lib.bz_init.restype = ctypes.c_int64
    lib.bz_set_gpu_only_kv.argtypes = [ctypes.c_int]
    lib.bz_set_kv_quant.argtypes = [ctypes.c_int]
    lib.bz_stat.argtypes = [ctypes.c_int64]
    lib.bz_stat.restype = ctypes.c_int64
    lib.bz_tokenize.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.c_int64]
    lib.bz_tokenize.restype = ctypes.c_int64
    lib.bz_chat_ids.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.c_int64]
    lib.bz_chat_ids.restype = ctypes.c_int64

    arena_sz = 64 * 1024 * 1024
    arena = mmap.mmap(-1, arena_sz, prot=mmap.PROT_READ | mmap.PROT_WRITE)
    aptr = ctypes.addressof(ctypes.c_char.from_buffer(arena))
    try:
        qbuf = (ctypes.c_uint8 * len(qwen_bytes)).from_buffer_copy(qwen_bytes)
        lib.bz_set_gpu_only_kv(1)
        lib.bz_set_kv_quant(1)
        assert lib.bz_init(ctypes.addressof(qbuf), len(qwen_bytes), aptr, arena_sz, 65536) == 0
        used_64k = int(lib.bz_stat(2))
        assert lib.bz_init(ctypes.addressof(qbuf), len(qwen_bytes), aptr, arena_sz, 131072) == 0
        used_128k = int(lib.bz_stat(2))
        assert lib.bz_stat(1) == 131072
        # With gpu_only_kv=1, g_ids scales from 65536*4 to 131072*4 (+262,144 B)
        assert used_128k - used_64k == (131072 - 65536) * 4

        out = (ctypes.c_int32 * 131072)()
        # 1. 420,000-byte prompt (> MAX_PROMPT_BYTES=262,144 and > 65,536 tokens)
        prompt_420k = b"hello world " * 35000
        assert len(prompt_420k) == 420_000
        n_tok = int(lib.bz_tokenize(prompt_420k, len(prompt_420k), out, 131072))
        assert n_tok == 70001
        tok_ids = list(out[:n_tok])
        id_hello = tokens.index(enc("hello"))
        id_sp_hello = tokens.index(enc(" hello"))
        id_sp_world = tokens.index(enc(" world"))
        id_sp = tokens.index(enc(" "))
        expected_tok_ids = [id_hello, id_sp_world] + [id_sp_hello, id_sp_world] * 34999 + [id_sp]
        assert tok_ids == expected_tok_ids

        n_chat = int(lib.bz_chat_ids(prompt_420k, 0, out, 131072))
        assert n_chat > 70001
        chat_ids = list(out[:n_chat])
        # Verify exact prefix + full prompt tokens + closing tags
        assert chat_ids[0] == 0  # <|im_start|>
        assert chat_ids[3 : 3 + 70001] == expected_tok_ids
        assert 1 in chat_ids[3 + 70001 :]  # <|im_end|>

        # 2. >65,536 tokens inside <262KB ("a " * 70000 = 140KB -> 70,001 tokens)
        prompt_gt65k = b"a " * 70000
        assert int(lib.bz_tokenize(prompt_gt65k, len(prompt_gt65k), out, 131072)) == 70001
        assert int(lib.bz_chat_ids(prompt_gt65k, 0, out, 131072)) > 70001

        # 3. Multi-byte UTF-8 without ASCII spaces (300KB > MAX_PROMPT_BYTES)
        u_small = ("中。" * 500).encode("utf-8")
        u_big = ("中。" * 50000).encode("utf-8")
        n_us = int(lib.bz_tokenize(u_small, len(u_small), out, 4096))
        small_ids = list(out[:n_us])
        n_ub = int(lib.bz_tokenize(u_big, len(u_big), out, 131072))
        assert n_ub == n_us * 100 == 100000
        assert list(out[:n_ub]) == small_ids * 100

        # 4. Mistral3 bz_chat_ids also handles 420KB prompt without 262KB truncation
        mbuf = (ctypes.c_uint8 * len(m3_bytes)).from_buffer_copy(m3_bytes)
        assert lib.bz_init(ctypes.addressof(mbuf), len(m3_bytes), aptr, arena_sz, 131072) == 0
        n_m3 = int(lib.bz_chat_ids(prompt_420k, 0, out, 131072))
        assert n_m3 == 70001 + 3  # <s> + [INST] + 70001 + [/INST]
        assert out[0] == 4 and out[1] == 5 and out[n_m3 - 1] == 6
        assert list(out[2 : 2 + 70001]) == expected_tok_ids

        # 5. Python AwzealBonsaiEngine._tokenize_raw uses streaming bz_tokenize with zero
        #    mid-word splits, and awzeal_serve.py has zero remaining min(self.ctx, 65536) clamps.
        stub_eng = object.__new__(bz_serve.AwzealBonsaiEngine)
        stub_eng.lib = lib
        stub_eng._lock = threading.RLock()
        stub_eng._hf_tokenizer = None
        assert stub_eng._tokenize_raw(prompt_420k.decode("utf-8")) == expected_tok_ids
        serve_src = (REPO_ROOT / "python" / "awzeal_serve.py").read_text(encoding="utf-8")
        assert "min(self.ctx, 65536)" not in serve_src
    finally:
        lib.bz_set_gpu_only_kv(0)
        lib.bz_set_kv_quant(0)
        arena.close()


