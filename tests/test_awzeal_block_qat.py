"""Unit tests for awzeal_block_qat (2-bit trit packing, block scheduling, memory budget, CLI)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PY_DIR = Path(__file__).resolve().parent.parent / "python"
if str(PY_DIR) not in sys.path:
    sys.path.insert(0, str(PY_DIR))

import awzeal_block_qat as bq
import awzeal_qwen4_qat_cluster as cluster


def test_pack_unpack_trits_2bit_exact_roundtrip_3d() -> None:
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(42)
    trits = rng.integers(-1, 2, size=(8, 16, 128), dtype=np.int8)
    packed = bq.pack_trits_2bit_np(trits)
    assert packed.dtype == np.uint8
    assert packed.shape == (8, 16, 32)
    assert packed.nbytes * 4 == trits.nbytes
    restored = bq.unpack_trits_2bit_np(packed, trits.shape)
    assert restored.dtype == np.int8
    assert np.array_equal(restored, trits)


def test_plan_layer_blocks_balanced_and_exact_total_steps() -> None:
    # 40 layers, block_size=8 (5 blocks), 360 steps -> 2 cycles of 36 steps/block = 360 total
    wins = bq.plan_layer_blocks(range(40), block_size=8, total_steps=360)
    assert sum(w.steps for w in wins) == 360
    covered = set()
    per_layer_steps: dict[int, int] = {}
    for w in wins:
        assert len(w.layer_ids) == 8
        for lid in w.layer_ids:
            covered.add(lid)
            per_layer_steps[lid] = per_layer_steps.get(lid, 0) + w.steps
    assert covered == set(range(40))
    assert len(set(per_layer_steps.values())) == 1
    assert next(iter(per_layer_steps.values())) == 72

    # GKD 100 steps, block_size=8 -> 2 cycles of 10 steps/block = 100 total, 20 steps per layer
    gkd_wins = bq.plan_layer_blocks(range(40), block_size=8, total_steps=100)
    assert sum(w.steps for w in gkd_wins) == 100
    assert len(gkd_wins) == 10
    assert all(w.steps == 10 for w in gkd_wins)


def test_recommend_block_size_and_memory_budget_gb10_and_5090() -> None:
    # DGX Spark GB10 (100 GiB cgroup cap on 121.7 GiB unified)
    bs_gb10 = bq.recommend_block_size(100.0)
    assert 8 <= bs_gb10 <= 16
    est_gb10 = bq.estimate_block_qat_memory_gib(n_layers=40, block_size=8)
    assert est_gb10["peak_total_gib"] < 65.0
    assert est_gb10["packed_trits_gib"] == 7.5

    # RTX 5090 (32 GiB VRAM)
    bs_5090 = bq.recommend_block_size(32.0, safety_headroom_gib=2.0, activations_gib=3.0)
    assert 1 <= bs_5090 <= 3
    est_5090 = bq.estimate_block_qat_memory_gib(n_layers=40, block_size=1, activations_gib=3.0)
    assert est_5090["peak_total_gib"] < 26.0


def test_safetensors_index_and_key_helpers(tmp_path: Path) -> None:
    idx_doc = {
        "metadata": {"total_size": 70000000000},
        "weight_map": {
            "model.language_model.layers.0.mlp.experts.gate_up_proj": "model-00001-of-00014.safetensors",
            "model.language_model.layers.0.mlp.experts.down_proj": "model-00001-of-00014.safetensors",
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": "model-00001-of-00014.safetensors",
            "model.language_model.embed_tokens.weight": "model-00001-of-00014.safetensors",
            "mtp.layers.0.mlp.experts.down_proj": "model-00014-of-00014.safetensors",
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers": "model-00014-of-00014.safetensors",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "model-00001-of-00014.safetensors",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_10.weight": "model-00002-of-00014.safetensors",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_2.weight": "model-00001-of-00014.safetensors",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight": "model-00001-of-00014.safetensors",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_3.weight": "model-00001-of-00014.safetensors",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_4.weight": "model-00001-of-00014.safetensors",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_5.weight": "model-00001-of-00014.safetensors",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_6.weight": "model-00001-of-00014.safetensors",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_7.weight": "model-00001-of-00014.safetensors",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_8.weight": "model-00001-of-00014.safetensors",
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_9.weight": "model-00001-of-00014.safetensors",
        },
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(idx_doc), encoding="utf-8")
    idx = bq.SafetensorsIndex.from_model_dir(tmp_path)
    assert idx.resolve_key("model.language_model.layers.0.mlp.experts.gate_up_proj") == (
        "model.language_model.layers.0.mlp.experts.gate_up_proj"
    )
    assert idx.resolve_key("model.layers.0.mlp.experts.gate_up_proj") == (
        "model.language_model.layers.0.mlp.experts.gate_up_proj"
    )
    sharded = idx.resolve_sharded_keys("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight")
    assert len(sharded) == 11
    assert sharded[0].endswith(".shard_0.weight")
    assert sharded[2].endswith(".shard_2.weight")
    assert sharded[10].endswith(".shard_10.weight")
    assert bq.is_routed_moe_expert_key("model.language_model.layers.0.mlp.experts.gate_up_proj") is True
    assert bq.is_routed_moe_expert_key("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight") is False
    assert bq.is_routed_moe_expert_key("mtp.layers.0.mlp.experts.down_proj") is False
    assert bq.extract_layer_id("model.language_model.layers.39.mlp.experts.down_proj") == 39
    assert bq.is_cpu_pinned_key("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight") is True
    assert bq.is_cpu_pinned_key("model.language_model.layers.1.self_attn.q_proj.weight") is False
    assert bq.is_ple_buffer_key("model.language_model.layers.1.ple.ple_embedding.layer_multipliers") is True
    assert bq.is_ple_buffer_key("model.language_model.layers.1.self_attn.rotary_emb.inv_freq") is False

    store = bq.NvmeShadowStore(tmp_path / "runs" / "run_a", idx)
    store.write_state({"phase": "qat", "completed_block": 2, "global_step": 108})
    assert store.read_state() == {"phase": "qat", "completed_block": 2, "global_step": 108}

    # Verify sibling run mmap discovery (reuses immutable 38.15 GiB PLE mmap in 0.001s)
    key = "model.layers.1.ple.ple_embedding.ngram_embedding.weight"
    sib_raw = store.mmap_dir / f"{store._safe_stem(key)}.raw"
    sib_raw.write_bytes(b"\x00" * 64)
    want_meta = {"key": key, "shape": [8, 4], "dtype": "torch.bfloat16", "expected_bytes": 64}
    sib_raw.with_suffix(".meta.json").write_text(json.dumps(want_meta), encoding="utf-8")
    store_b = bq.NvmeShadowStore(tmp_path / "runs" / "run_b", idx)
    assert store_b.find_reusable_mmap(key, want_meta, 64) == sib_raw


def test_cluster_cli_accepts_block_qat_and_resume_flags() -> None:
    ns = cluster.build_arg_parser().parse_args([
        "--model", "/workspace/models/Qwen4-35B-A3B",
        "--corpus-jsonl", "/workspace/corpus/active_corpus.jsonl",
        "--block-qat-layers", "8",
        "--block-qat-steps-per-block", "36",
        "--resume",
        "--on-policy-gkd",
        "--gkd-rollout-backend", "awzeal_d",
        "--gkd-multi-turn",
    ])
    assert ns.block_qat_layers == 8
    assert ns.block_qat_steps_per_block == 36
    assert ns.resume is True
    assert ns.gkd_multi_turn is True


def test_teacher_hidden_cache_key_determinism(tmp_path: Path) -> None:
    c1 = bq.TeacherHiddenCache(tmp_path, model_tag="Qwen4-35B-A3B")
    c2 = bq.TeacherHiddenCache(tmp_path, model_tag="Qwen4-35B-A3B")
    c3 = bq.TeacherHiddenCache(tmp_path, model_tag="OtherModel")
    k1 = c1.seq_key([1, 2, 3, 4096, 248046])
    k2 = c2.seq_key([1, 2, 3, 4096, 248046])
    k3 = c3.seq_key([1, 2, 3, 4096, 248046])
    k4 = c1.seq_key([1, 2, 3, 4097, 248046])
    assert k1 == k2
    assert len(k1) == 24
    assert k1 != k3
    assert k1 != k4
    assert c1.has([1, 2, 3]) is False


def test_chunked_kl_ce_from_hidden_backward_exact_equivalence() -> None:
    torch = pytest.importorskip("torch")
    torch.manual_seed(7)
    B, L, D, V = 2, 17, 16, 64
    lm_head = torch.nn.Linear(D, V, bias=False)
    for p in lm_head.parameters():
        p.requires_grad_(False)
    labels = torch.randint(0, V, (B, L))
    t_h = torch.randn(B, L, D)
    s_h_base = torch.randn(B, L, D)

    for kl_mode in ("symmetric", "reverse", "forward"):
        s_h_ref = s_h_base.clone().detach().requires_grad_(True)
        s_h_new = s_h_base.clone().detach().requires_grad_(True)
        mask = torch.tensor([[0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1]] * B, dtype=torch.float32)

        s_logits = lm_head(s_h_ref)
        with torch.no_grad():
            t_logits = lm_head(t_h)
        loss_ref, kl_ref, ce_ref = cluster.chunked_kl_ce_loss(
            s_logits,
            t_logits,
            labels,
            chunk_tokens=5,
            ce_weight=0.05,
            kl_mode=kl_mode,
            loss_mask=mask,
        )
        (loss_ref / 4.0).backward()

        loss_new, kl_new, ce_new, _ = bq.chunked_kl_ce_from_hidden_backward(
            s_h_new,
            t_h,
            lm_head,
            labels,
            chunk_tokens=5,
            ce_weight=0.05,
            kl_mode=kl_mode,
            loss_mask=mask,
            loss_divisor=4.0,
        )
        assert abs(float(loss_ref.detach()) - loss_new) < 1e-5
        assert abs(kl_ref - kl_new) < 1e-5
        assert abs(ce_ref - ce_new) < 1e-5
        assert torch.allclose(s_h_ref.grad, s_h_new.grad, atol=1e-5, rtol=1e-4)


def test_precollected_rollouts_jsonl_roundtrip(tmp_path: Path) -> None:
    import awzeal_gkd_rollout as gkd

    sample = [
        gkd.RolloutResult(
            messages=[
                {"role": "user", "content": "Solve primes"},
                {"role": "assistant", "reasoning_content": "step 1", "content": "2, 3, 5"},
            ],
            tools=[{"type": "function", "function": {"name": "sieve_primes"}}],
            finish_reasons=["stop"],
            source="live_multi_turn",
            task_id="agent_primes_sieve_cn",
            turns=2,
            loop_captured=True,
        )
    ]
    out_p = gkd.save_rollout_results_jsonl(tmp_path / "live.jsonl", sample)
    loaded = gkd.load_rollout_results_jsonl(out_p)
    assert len(loaded) == 1
    assert loaded[0].task_id == "agent_primes_sieve_cn"
    assert loaded[0].loop_captured is True
    assert loaded[0].finish_reasons == ["stop"]
    assert loaded[0].tools == sample[0].tools

    ns = cluster.build_arg_parser().parse_args([
        "--model", "/workspace/models/Qwen4-35B-A3B",
        "--corpus-jsonl", "/workspace/corpus/active_corpus.jsonl",
        "--stop-after-pre-gkd",
        "--gkd-live-rollouts-jsonl", str(out_p),
    ])
    assert ns.stop_after_pre_gkd is True
    assert ns.gkd_live_rollouts_jsonl == str(out_p)


def test_page_cache_drop_and_memory_helpers(tmp_path: Path) -> None:
    sample = tmp_path / "cold_shadow.pt"
    sample.write_bytes(b"\x01" * 4096)
    assert bq.drop_file_page_cache(sample, flush_dirty=True) is True
    assert bq.drop_file_page_cache(sample, flush_dirty=False) is True
    assert bq.drop_file_page_cache(tmp_path / "does_not_exist.pt") is False
    assert bq.process_rss_gib() >= 0.0
    assert bq.cgroup_memory_gib() >= 0.0


def test_safetensors_index_shards_and_page_cache_reclaim(tmp_path: Path) -> None:
    s1 = tmp_path / "model-00001-of-00002.safetensors"
    s2 = tmp_path / "model-00002-of-00002.safetensors"
    s1.write_bytes(b"\x00" * 64)
    s2.write_bytes(b"\x00" * 64)
    idx = bq.SafetensorsIndex(
        tmp_path,
        {
            "model.layers.0.mlp.w1": s1.name,
            "model.layers.0.mlp.w2": s1.name,
            "model.layers.1.mlp.w1": s2.name,
        },
    )
    assert idx.shards == {s1.name: s1, s2.name: s2}
    seen = set()
    for shard_name in set(idx.weight_map.values()):
        sp = Path(idx.model_dir) / shard_name
        assert sp.is_file()
        seen.add(sp)
        assert bq.drop_file_page_cache(sp, flush_dirty=False) is True
    assert seen == {s1, s2}
