"""End-to-end tests for awzeal-core v1.2 per-request LoRA, top-k logprobs, converter & trainer.

Runs under both `pytest` and `python3 -m unittest` (zero third-party test-runner dependency).
"""
from __future__ import annotations

import ctypes
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "tools"))

from awzeal_lora_gguf import (  # noqa: E402
    LORA_TARGET_IDS,
    QWEN4_TARGET_DIMS,
    load_lora_gguf,
    write_lora_gguf,
)
from convert_lora_to_awzeal_gguf import convert_state_dict  # noqa: E402


class TestAwzealLoraLogprobs(unittest.TestCase):
    def test_lora_gguf_roundtrip_all_9_targets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            rng = np.random.default_rng(42)
            rank = 8
            alpha = 16.0
            pairs = []
            canonical_targets = [
                (3, "attn_q"),
                (3, "attn_k"),
                (3, "attn_v"),
                (3, "attn_output"),
                (0, "ssm_qkv_gate"),
                (0, "ssm_out"),
                (0, "ffn_gate_shexp"),
                (0, "ffn_up_shexp"),
                (0, "ffn_down_shexp"),
            ]
            for layer, name in canonical_targets:
                tid = LORA_TARGET_IDS[name]
                in_d, out_d = QWEN4_TARGET_DIMS[tid]
                a = rng.standard_normal((rank, in_d)).astype(np.float32) * 0.02
                b = rng.standard_normal((out_d, rank)).astype(np.float32) * 0.02
                pairs.append((layer, name, a, b))

            gguf_path = tmp_path / "test_qwen4.adapter.gguf"
            write_lora_gguf(gguf_path, pairs, alpha=alpha, architecture="qwen4exp", dtype="f16")
            loaded = load_lora_gguf(gguf_path, validate_qwen4_dims=True)
            self.assertEqual(loaded.architecture, "qwen4exp")
            self.assertAlmostEqual(loaded.alpha, alpha, places=4)
            self.assertEqual(loaded.rank, rank)
            self.assertEqual(len(loaded.pairs), 9)
            for orig, got in zip(sorted(pairs, key=lambda x: (x[0], x[1])), loaded.pairs):
                self.assertEqual((got.layer, got.target_name), (orig[0], orig[1]))
                self.assertTrue(np.allclose(got.lora_a, orig[2], atol=2e-3))
                self.assertTrue(np.allclose(got.lora_b, orig[3], atol=2e-3))

    def test_converter_peft_roundtrip_and_routed_expert_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            rng = np.random.default_rng(7)
            sd = {
                "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight": rng.standard_normal((16, 2048)).astype(np.float32),
                "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight": rng.standard_normal((8192, 16)).astype(np.float32),
                "base_model.model.model.layers.0.linear_attn.in_proj_qkvz.lora_A.weight": rng.standard_normal((16, 2048)).astype(np.float32),
                "base_model.model.model.layers.0.linear_attn.in_proj_qkvz.lora_B.weight": rng.standard_normal((12288, 16)).astype(np.float32),
                "base_model.model.model.layers.0.mlp.shared_expert.down_proj.lora_A.weight": rng.standard_normal((16, 512)).astype(np.float32),
                "base_model.model.model.layers.0.mlp.shared_expert.down_proj.lora_B.weight": rng.standard_normal((2048, 16)).astype(np.float32),
            }
            out = convert_state_dict(
                sd, alpha=32.0, out_path=tmp_path / "converted.adapter.gguf",
                architecture="qwen4exp", dtype="f32", validate_qwen4_dims=True,
            )
            loaded = load_lora_gguf(out, validate_qwen4_dims=True)
            self.assertEqual(len(loaded.pairs), 3)
            self.assertEqual(loaded.alpha, 32.0)
            self.assertEqual(loaded.rank, 16)

            bad_sd = dict(sd)
            bad_sd["base_model.model.model.layers.0.mlp.experts.12.gate_proj.lora_A.weight"] = np.zeros((16, 2048), dtype=np.float32)
            with self.assertRaisesRegex(ValueError, "routed MoE expert"):
                convert_state_dict(bad_sd, alpha=32.0, out_path=tmp_path / "bad.gguf")

    def test_trainer_dry_run_plan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)
            ds = tmp_path / "rows.jsonl"
            ds.write_text(
                json.dumps({"prompt": "Check listening ports", "completion": '{"ids":["smb1"]}'}) + "\n"
                + json.dumps({"messages": [{"role": "user", "content": "Audit firewall"}, {"role": "assistant", "content": '{"ids":[]}'}]}) + "\n",
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "tools" / "train_qwen4_lora.py"),
                    "--base-model", str(tmp_path / "fake-base"),
                    "--dataset", str(ds),
                    "--output-gguf", str(tmp_path / "out.adapter.gguf"),
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            plan = json.loads(proc.stdout)
            self.assertEqual(plan["dataset_rows"], 2)
            self.assertTrue(plan["routed_experts_excluded"])
            self.assertTrue(plan["offline_sovereign"])
            self.assertIn("in_proj_qkvz", plan["target_modules"])

    def test_cuda_lora_and_logprobs_parity(self) -> None:
        lib_path = REPO_ROOT / "build" / "libawzeal_qwen4_v2.so"
        if not lib_path.is_file():
            self.skipTest("build/libawzeal_qwen4_v2.so not built on this host")
        lib = ctypes.CDLL(str(lib_path))

        # 1. Prefill batch size raised to 64 (4x vs v1.1's 16) + Prefix-KV exported
        lib.q4_max_batch_size.restype = ctypes.c_int
        self.assertEqual(lib.q4_max_batch_size(), 64)
        self.assertTrue(hasattr(lib, "q4_pkv_enabled"))

        # 2. LoRA CUDA kernel parity: scale=0 bit-exact 0 diff; scale=1 matches FP64 reference < 1e-4
        lib.q4_lora_apply_standalone.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float,
        ]
        lib.q4_lora_apply_standalone.restype = ctypes.c_int

        rng = np.random.default_rng(20261208)
        for B, in_d, out_d, rank in [(1, 2048, 8192, 32), (16, 2048, 12288, 32), (64, 512, 2048, 16)]:
            alpha = float(rank * 2)
            A = rng.standard_normal((rank, in_d)).astype(np.float32) * 0.05
            B_mat = rng.standard_normal((out_d, rank)).astype(np.float32) * 0.05
            X = rng.standard_normal((B, in_d)).astype(np.float32)
            Y_base = rng.standard_normal((B, out_d)).astype(np.float32)

            Y0 = Y_base.copy()
            rc0 = lib.q4_lora_apply_standalone(
                A.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                B_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                X.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                Y0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                B, in_d, out_d, rank, ctypes.c_float(alpha), ctypes.c_float(0.0),
            )
            self.assertEqual(rc0, 0)
            self.assertEqual(float(np.max(np.abs(Y0 - Y_base))), 0.0)

            Y1 = Y_base.copy()
            rc1 = lib.q4_lora_apply_standalone(
                A.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                B_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                X.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                Y1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                B, in_d, out_d, rank, ctypes.c_float(alpha), ctypes.c_float(1.0),
            )
            self.assertEqual(rc1, 0)
            ref = Y_base.astype(np.float64) + (alpha / rank) * (
                (X.astype(np.float64) @ A.astype(np.float64).T) @ B_mat.astype(np.float64).T
            )
            max_err = float(np.max(np.abs(Y1.astype(np.float64) - ref)))
            self.assertLess(max_err, 1e-4, f"LoRA GPU parity failed for B={B}: max_err={max_err}")

        # 3. Exact top-k logprobs parity (< 1e-5 vs FP64 log_softmax)
        lib.q4_compute_logprobs_topk_f32.argtypes = [
            ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32, ctypes.POINTER(ctypes.c_float),
        ]
        lib.q4_compute_logprobs_topk_f32.restype = ctypes.c_int

        vocab = 248320
        logits = rng.standard_normal(vocab).astype(np.float32) * 3.0
        logits[4242] = 18.5
        logits[1337] = 17.2
        k = 8
        out_ids = (ctypes.c_int32 * k)()
        out_lps = (ctypes.c_float * k)()
        target_lp = ctypes.c_float(0.0)
        rc = lib.q4_compute_logprobs_topk_f32(
            logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            vocab, k, out_ids, out_lps, ctypes.c_int32(1337), ctypes.byref(target_lp),
        )
        self.assertEqual(rc, 0)
        l64 = logits.astype(np.float64)
        lse = float(np.max(l64) + np.log(np.sum(np.exp(l64 - np.max(l64)))))
        ref_lps = l64 - lse
        ref_top = np.argsort(-ref_lps)[:k]
        self.assertEqual(list(out_ids), [int(i) for i in ref_top])
        self.assertLess(abs(float(target_lp.value) - float(ref_lps[1337])), 1e-5)
        for j, tid in enumerate(ref_top):
            self.assertLess(abs(float(out_lps[j]) - float(ref_lps[tid])), 1e-5)


if __name__ == "__main__":
    unittest.main()
