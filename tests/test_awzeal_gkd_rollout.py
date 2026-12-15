"""Unit tests for python/awzeal_gkd_rollout.py and v2.2 GKD CLI contract."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import awzeal_gkd_rollout as gkd


class _CharTokenizer:
    """Minimal deterministic byte tokenizer for testing assistant-only loss masks."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(text.encode("utf-8"))


class _FakeHTTPResp:
    def __init__(self, body: dict[str, Any]) -> None:
        self._raw = json.dumps(body).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_a: object) -> bool:
        return False

    def read(self) -> bytes:
        return self._raw


def test_single_turn_rollout_enforces_raw_weights_loop_steer_false() -> None:
    captured: list[dict[str, Any]] = []

    def fake_urlopen(req, timeout=300):
        captured.append(
            {
                "url": req.full_url,
                "headers": {k.lower(): v for k, v in req.header_items()},
                "payload": json.loads(req.data.decode("utf-8")),
            }
        )
        return _FakeHTTPResp(
            {
                "choices": [
                    {
                        "message": {
                            "reasoning_content": "Checking constraints step by step.",
                            "content": "Here is the final song.",
                            "tool_calls": [],
                        },
                        "finish_reason": "stop",
                    }
                ]
            }
        )

    client = gkd.AwzealDRolloutClient(
        "http://127.0.0.1:8126",
        "aitherzeal-35b-v2.1",
        urlopen=fake_urlopen,
    )
    msgs = client.rollout_single_turn("Write a PB&J song without commas.", max_tokens=2048)
    assert len(msgs) == 2
    assert msgs[1]["role"] == "assistant"
    assert len(captured) == 1
    assert captured[0]["payload"]["loop_steer"] is False
    assert captured[0]["payload"]["max_tokens"] == 2048
    assert captured[0]["headers"]["x-awzeal-loop-steer"] == "0"


def test_multi_turn_rollout_captures_issue3_sieve_loop_with_student_context() -> None:
    turn_idx = {"n": 0}
    seen_histories: list[int] = []
    stuck_rc = (
        "Still only 62 primes up to 299. The 100th prime is 299, so I need to "
        "sieve up to 299 again to verify all primes."
    )
    stuck_tc = [
        {"id": "c_dup", "function": {"name": "sieve_primes", "arguments": '{"limit": 299}'}}
    ]

    def fake_urlopen(req, timeout=300):
        payload = json.loads(req.data.decode("utf-8"))
        assert payload["loop_steer"] is False
        seen_histories.append(len(payload["messages"]))
        turn_idx["n"] += 1
        if turn_idx["n"] == 1:
            msg = {
                "reasoning_content": "Let me start by sieving primes up to 150.",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "sieve_primes", "arguments": '{"limit": 150}'}}
                ],
            }
        else:
            msg = {"reasoning_content": stuck_rc, "content": "", "tool_calls": stuck_tc}
        return _FakeHTTPResp({"choices": [{"message": msg, "finish_reason": "tool_calls"}]})

    client = gkd.AwzealDRolloutClient(
        "http://127.0.0.1:8126",
        "aitherzeal-35b-v2.1",
        urlopen=fake_urlopen,
    )
    res = client.rollout_multi_turn_agent(gkd.MULTI_TURN_AGENT_TASKS[0], max_turns=6)
    assert res["loop_captured"] is True
    assert res["turns"] == 3
    # Turn 1 saw [user], Turn 2 saw [user, asst1, tool1], Turn 3 saw [user, asst1, tool1, asst2, tool2]
    assert seen_histories == [1, 3, 5]
    # Looped turn 3 stays in messages so reverse-KL trains off it
    assert res["messages"][-1]["role"] == "assistant"
    assert res["messages"][-1]["reasoning_content"] == stuck_rc


def test_tokenize_messages_masks_only_assistant_tokens_and_keeps_long_tail() -> None:
    tok = _CharTokenizer()
    msgs = [
        {"role": "user", "content": "USER_PROMPT_TOKEN"},
        {
            "role": "assistant",
            "reasoning_content": "REASONING_BODY",
            "content": "ANSWER_BODY",
            "tool_calls": [{"function": {"name": "sieve_primes", "arguments": '{"limit": 600}'}}],
        },
        {"role": "tool", "content": '{"prime_count": 109, "hundredth_prime": 541}'},
        {"role": "assistant", "content": "FINAL_541"},
    ]
    ids, mask = gkd.tokenize_messages_with_assistant_mask(tok, msgs, max_seq_len=4096)
    assert len(ids) == len(mask)
    decoded_masked = bytes(b for b, m in zip(ids, mask) if m == 1).decode("utf-8")
    decoded_unmasked = bytes(b for b, m in zip(ids, mask) if m == 0).decode("utf-8")
    assert "REASONING_BODY" in decoded_masked
    assert "ANSWER_BODY" in decoded_masked
    assert "sieve_primes" in decoded_masked
    assert "FINAL_541" in decoded_masked
    assert "USER_PROMPT_TOKEN" not in decoded_masked
    assert "hundredth_prime" not in decoded_masked
    assert "USER_PROMPT_TOKEN" in decoded_unmasked
    assert "hundredth_prime" in decoded_unmasked

    # Truncation preserves the tail (>1536-tok loop basin / late turns)
    t_ids, t_mask = gkd.tokenize_messages_with_assistant_mask(tok, msgs, max_seq_len=32)
    assert len(t_ids) == 32 and len(t_mask) == 32
    assert "FINAL_541" in bytes(t_ids).decode("utf-8", errors="ignore")


def test_load_loop_steer_harvest_parses_rust_harvest_records(tmp_path: Path) -> None:
    p = tmp_path / "harvest.jsonl"
    rows = [
        {
            "ts_ms": 1700000000000,
            "model": "aitherzeal-35b-v2.1",
            "in_think": True,
            "reason": "exact_short_cycle",
            "tail_preview": "Let me write it. I'll write it. Let me write it. I'll write it.",
        },
        {
            "prompt": "Find the 100th prime.",
            "reasoning_content": "Check up to 600.",
            "completion": "541",
        },
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ]
        },
    ]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = gkd.load_loop_steer_harvest(p)
    assert len(loaded) == 3
    assert loaded[0]["source"] == "harvest_span:exact_short_cycle"
    assert "Let me write it" in loaded[0]["messages"][1]["reasoning_content"]
    assert loaded[1]["messages"][1]["content"] == "541"
    assert loaded[2]["messages"][1]["content"] == "hello"


def test_gkd_cli_args_parse_v22_recipe_argv_cleanly() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus-jsonl", required=True)
    ap.add_argument("--work-dir", default="/workspace/qwen4_qat")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr-weights", type=float, default=6e-5)
    ap.add_argument("--lr-scales", type=float, default=5e-4)
    ap.add_argument("--ce-weight", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--max-minutes", type=float, default=240.0)
    ap.add_argument("--quant-policy", default="qwen4-mote-ptq1")
    ap.add_argument("--hadamard-block", type=int, default=512)
    ap.add_argument("--chunked-h2d-mb", type=int, default=16)
    ap.add_argument("--out-gguf-name", default="")
    ap.add_argument("--dry-inspect", action="store_true")
    gkd.add_gkd_cli_args(ap)

    # Exact argv shape emitted by AitherOS awzeal_qat_recipe.build_cluster_command() for v2.2
    v22_argv = [
        "--model", "Qwen/Qwen4-35B-A3B",
        "--corpus-jsonl", "/workspace/active_corpus.jsonl",
        "--work-dir", "/workspace/v22",
        "--steps", "360",
        "--micro-batch", "2",
        "--grad-accum", "4",
        "--seq-len", "2048",
        "--lr-weights", "0.00015",
        "--lr-scales", "0.0008",
        "--eval-every", "20",
        "--save-every", "90",
        "--max-minutes", "240.0",
        "--quant-policy", "qwen4-mote-ptq1",
        "--ce-weight", "0.05",
        "--hadamard-block", "512",
        "--chunked-h2d-mb", "16",
        "--scale-mode", "trained",
        "--router-dropout", "0.08",
        "--gradient-checkpointing",
        "--isolate-teacher-before-qat",
        "--on-policy-gkd",
        "--gkd-steps", "100",
        "--gkd-rollout-max-tokens", "2048",
        "--gkd-kl-mode", "reverse",
        "--gkd-prompt-suite", "thinking_and_agent_turn_loops",
        "--gkd-rollout-backend", "awzeal_d",
        "--gkd-multi-turn",
        "--gkd-max-turns", "6",
        "--gkd-harvest-log", "/workspace/awzeal_loop_steer_harvest.jsonl",
        "--out-gguf-name", "AitherZeal-35B-v2.2-PTQ1_0-MoTE.gguf",
        "--dry-inspect",
    ]
    ns = ap.parse_args(v22_argv)
    assert ns.scale_mode == "trained"
    assert ns.router_dropout == 0.08
    assert ns.on_policy_gkd is True
    assert ns.gkd_rollout_backend == "awzeal_d"
    assert ns.gkd_rollout_max_tokens == 2048
    assert ns.gkd_multi_turn is True
    assert ns.gkd_max_turns == 6
    assert ns.gkd_harvest_log.endswith(".jsonl")
