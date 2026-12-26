"""Pure-Python unit tests for awzeal_gkd_rollout.py and awzeal_qwen4_qat_cluster.py (F1-F9)."""
from __future__ import annotations

import argparse
import ast
import hashlib
import http.server
import io
import json
import struct
import subprocess
import sys
import threading
import urllib.error
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import awzeal_gkd_rollout as gkd
import awzeal_qwen4_engine as engine
import awzeal_qwen4_qat_cluster as cluster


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


class _FakeModule:
    """Pure-Python duck-typed nn.Module stand-in for testing meta device_map & router dropout."""

    def __init__(self, children: dict[str, _FakeModule] | None = None) -> None:
        self._children: dict[str, _FakeModule] = dict(children or {})
        self.training: bool = True
        self.hooks: list[Any] = []

    def named_children(self):
        return list(self._children.items())

    def named_modules(self, prefix: str = ""):
        yield prefix, self
        for name, child in self._children.items():
            sub = f"{prefix}.{name}" if prefix else name
            yield from child.named_modules(sub)

    def get_submodule(self, target: str) -> _FakeModule:
        if not target:
            return self
        cur = self
        for part in target.split("."):
            cur = cur._children[part]
        return cur

    def named_parameters(self, recurse: bool = True):
        return []

    def named_buffers(self, recurse: bool = True):
        return []

    def register_forward_hook(self, fn: Any) -> Any:
        self.hooks.append(fn)
        return fn


class Qwen4ExpTextTopKRouter(_FakeModule):
    """Fake *TopKRouter module matching Qwen4ExpTextTopKRouter class name suffix."""


class _FakeLinear(_FakeModule):
    """Fake non-router Linear module."""


def _gguf_kv_u32(key: str, val: int) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, val)


def _gguf_kv_str(key: str, val: str) -> bytes:
    kb, vb = key.encode("utf-8"), val.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<IQ", 8, len(vb)) + vb


def _write_synthetic_gguf_v3(
    path: Path,
    *,
    kvs: list[bytes],
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
    align: int = 32,
) -> Path:
    with open(path, "wb") as fh:
        fh.write(b"GGUF")
        fh.write(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
        fh.writelines(kvs)
        off = 0
        offsets: list[int] = []
        for name, dims, ggml_type, payload in tensors:
            nb = name.encode("utf-8")
            fh.write(struct.pack("<Q", len(nb)) + nb)
            fh.write(struct.pack("<I", len(dims)))
            fh.write(struct.pack(f"<{len(dims)}Q", *dims))
            fh.write(struct.pack("<IQ", ggml_type, off))
            offsets.append(off)
            off = ((off + len(payload) + align - 1) // align) * align
        cur = fh.tell()
        pad = ((cur + align - 1) // align) * align - cur
        if pad:
            fh.write(b"\x00" * pad)
        data_start = fh.tell()
        for (_name, _dims, _tt, payload), t_off in zip(tensors, offsets):
            target = data_start + t_off
            if fh.tell() < target:
                fh.write(b"\x00" * (target - fh.tell()))
            fh.write(payload)
    return path


# =========================== F2: Thinking Activation & Raw-Weight Client ===========================


def test_single_turn_rollout_enforces_raw_weights_loop_steer_false() -> None:
    captured: list[dict[str, Any]] = []

    def fake_urlopen(req: Any, timeout: int = 300) -> _FakeHTTPResp:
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
    assert captured[0]["payload"]["chat_template_kwargs"] == {
        "enable_thinking": True,
        "reasoning_effort": "high",
    }
    assert captured[0]["headers"]["x-awzeal-loop-steer"] == "0"


def test_build_chat_template_kwargs_and_client_enable_thinking() -> None:
    assert gkd.build_chat_template_kwargs("high") == {
        "enable_thinking": True,
        "reasoning_effort": "high",
    }
    assert gkd.build_chat_template_kwargs("medium") == {
        "enable_thinking": True,
        "reasoning_effort": "medium",
    }
    assert gkd.build_chat_template_kwargs("low") == {
        "enable_thinking": True,
        "reasoning_effort": "low",
    }
    for disabled in ("none", "NONE", "off", "disabled", "0", "false", "FALSE"):
        assert gkd.build_chat_template_kwargs(disabled) == {"enable_thinking": False}
    assert gkd.build_chat_template_kwargs("") is None
    assert gkd.build_chat_template_kwargs("   ") is None
    assert gkd.build_chat_template_kwargs(None) is None
    assert gkd.build_chat_template_kwargs("high", enable_thinking=False) == {
        "enable_thinking": False
    }
    assert gkd.build_chat_template_kwargs("none", enable_thinking=True) == {
        "enable_thinking": True
    }
    assert gkd.build_chat_template_kwargs("high", enable_thinking=True) == {
        "enable_thinking": True,
        "reasoning_effort": "high",
    }

    payloads: list[dict[str, Any]] = []
    headers_seen: list[dict[str, str]] = []

    def fake_urlopen(req: Any, timeout: int = 300) -> _FakeHTTPResp:
        payloads.append(json.loads(req.data.decode("utf-8")))
        headers_seen.append({k.lower(): v for k, v in req.header_items()})
        return _FakeHTTPResp(
            {"choices": [{"message": {"content": "ok", "reasoning_content": ""}, "finish_reason": "stop"}]}
        )

    client = gkd.AwzealDRolloutClient("http://127.0.0.1:8126", "aitherzeal-35b", urlopen=fake_urlopen)
    client.chat_completion([{"role": "user", "content": "hi"}], reasoning_effort="none")
    client.chat_completion([{"role": "user", "content": "hi"}], reasoning_effort="")
    client.chat_completion(
        [{"role": "user", "content": "hi"}],
        reasoning_effort="high",
        enable_thinking=False,
    )
    assert payloads[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in payloads[1]
    assert payloads[2]["chat_template_kwargs"] == {"enable_thinking": False}
    for pl, hdr in zip(payloads, headers_seen):
        assert pl["loop_steer"] is False
        assert hdr["x-awzeal-loop-steer"] == "0"


# =========================== F4: Multi-Turn ChatML, Tools, Masking & Truncation ===========================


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

    def fake_urlopen(req: Any, timeout: int = 300) -> _FakeHTTPResp:
        payload = json.loads(req.data.decode("utf-8"))
        assert payload["loop_steer"] is False
        assert payload["chat_template_kwargs"] == {
            "enable_thinking": True,
            "reasoning_effort": "high",
        }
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
    assert seen_histories == [1, 3, 5]
    assert res["messages"][-1]["role"] == "assistant"
    assert res["messages"][-1]["reasoning_content"] == stuck_rc
    assert len(res["tools"]) == 1
    assert res["finish_reasons"] == ["tool_calls", "tool_calls", "tool_calls"]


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
    decoded_full = bytes(ids).decode("utf-8")
    decoded_masked = bytes(b for b, m in zip(ids, mask) if m == 1).decode("utf-8")
    decoded_unmasked = bytes(b for b, m in zip(ids, mask) if m == 0).decode("utf-8")
    assert "<|im_start|>user\n<tool_response>\n" in decoded_full
    assert "<|im_start|>tool\n" not in decoded_full
    assert "REASONING_BODY" in decoded_masked
    assert "ANSWER_BODY" in decoded_masked
    assert "sieve_primes" in decoded_masked
    assert "FINAL_541" in decoded_masked
    assert "USER_PROMPT_TOKEN" not in decoded_masked
    assert "hundredth_prime" not in decoded_masked
    assert "USER_PROMPT_TOKEN" in decoded_unmasked
    assert "hundredth_prime" in decoded_unmasked

    t_ids, t_mask = gkd.tokenize_messages_with_assistant_mask(tok, msgs, max_seq_len=32)
    assert len(t_ids) == 32 and len(t_mask) == 32
    assert "FINAL_541" in bytes(t_ids).decode("utf-8", errors="ignore")
    assert sum(t_mask[1:]) > 0


def test_tokenize_chatml_tools_tool_response_and_reasoning_parity() -> None:
    tok = _CharTokenizer()
    tools = [
        {
            "function": {
                "description": "List primes",
                "name": "sieve_primes",
                "parameters": {
                    "properties": {"limit": {"type": "integer"}},
                    "required": ["limit"],
                    "type": "object",
                },
            },
            "type": "function",
        }
    ]
    msgs = [
        {"role": "user", "content": "Find primes up to 10."},
        {
            "role": "assistant",
            "reasoning_content": "Call sieve_primes(10).",
            "content": "",
            "tool_calls": [
                {"function": {"name": "sieve_primes", "arguments": '{"limit": 10}'}}
            ],
        },
        {"role": "tool", "content": '{"primes": [2, 3, 5, 7]}'},
        {"role": "assistant", "reasoning_content": "Done.", "content": "2, 3, 5, 7"},
    ]
    ids, mask = gkd.tokenize_messages_with_assistant_mask(
        tok, msgs, tools=tools, finish_reasons=["tool_calls", "stop"], max_seq_len=8192
    )
    rendered = bytes(ids).decode("utf-8")

    # Byte-for-byte parity with awzeal_qwen4_engine.format_qwen4_messages (strip generation prompt)
    engine_prompt = engine.format_qwen4_messages(msgs, enable_thinking=True, tools=tools)
    assert engine_prompt.endswith("<|im_start|>assistant\n<think>\n")
    expected = engine_prompt[: -len("<|im_start|>assistant\n<think>\n")]
    assert rendered == expected

    # Verify trailing '\n' after '<|im_end|>' is masked 0 while '<|im_end|>' itself is masked 1
    assert rendered.endswith("<|im_end|>\n")
    assert mask[-1] == 0
    im_end_len = len(b"<|im_end|>")
    assert all(m == 1 for m in mask[-1 - im_end_len : -1])

    # Pre-existing system message appends # Tools instead of inserting a second system block
    msgs_with_sys = [{"role": "system", "content": "Be concise."}, *msgs]
    ids_sys, mask_sys = gkd.tokenize_messages_with_assistant_mask(
        tok, msgs_with_sys, tools=tools, max_seq_len=8192
    )
    rendered_sys = bytes(ids_sys).decode("utf-8")
    assert rendered_sys.startswith("<|im_start|>system\nBe concise.\n\n# Tools\n")
    assert rendered_sys.count("<|im_start|>system\n") == 1
    assert all(m == 0 for m in mask_sys[: rendered_sys.index("<|im_start|>assistant\n")])

    # Double-wrap guard vs prose mentioning <think>
    assert (
        gkd.format_assistant_turn_text("Dup", "  <THINK>\nOrig\n</THINK>\nAns")
        == "  <THINK>\nOrig\n</THINK>\nAns"
    )
    assert (
        gkd.format_assistant_turn_text("Meta", "Model uses <think> tags.")
        == "<think>\nMeta\n</think>\nModel uses <think> tags."
    )


def test_tokenize_finish_reason_length_no_synthetic_closure_mask() -> None:
    tok = _CharTokenizer()
    # (a) Final assistant turn truncated mid-<think>
    msgs_think_cut = [
        {"role": "user", "content": "Solve this."},
        {"role": "assistant", "reasoning_content": "Wait let me recheck again", "content": ""},
    ]
    ids, mask = gkd.tokenize_messages_with_assistant_mask(
        tok, msgs_think_cut, finish_reasons=["length"], max_seq_len=4096
    )
    rendered = bytes(ids).decode("utf-8")
    masked_text = bytes(b for b, m in zip(ids, mask) if m == 1).decode("utf-8")
    assert "</think>" not in rendered
    assert not rendered.endswith("<|im_end|>")
    assert not rendered.endswith("<|im_end|>\n")
    assert masked_text == "<think>\nWait let me recheck again"

    # (b) Final assistant turn truncated mid-content AFTER </think>
    msgs_content_cut = [
        {"role": "user", "content": "Write poem."},
        {"role": "assistant", "reasoning_content": "Plan done.", "content": "Line 1 Line 2"},
    ]
    ids_c, mask_c = gkd.tokenize_messages_with_assistant_mask(
        tok, msgs_content_cut, finish_reasons=["length"], max_seq_len=4096
    )
    rendered_c = bytes(ids_c).decode("utf-8")
    masked_c = bytes(b for b, m in zip(ids_c, mask_c) if m == 1).decode("utf-8")
    assert "</think>" in masked_c
    assert "<|im_end|>" not in rendered_c.split("<|im_start|>assistant\n", 1)[1]

    # (c) Mid-transcript truncated turn -> synthetic framing closure masked 0
    msgs_mid_cut = [
        {"role": "user", "content": "Start."},
        {"role": "assistant", "reasoning_content": "Cut off thought", "content": ""},
        {"role": "user", "content": "Continue."},
        {"role": "assistant", "content": "Finished."},
    ]
    ids_m, mask_m = gkd.tokenize_messages_with_assistant_mask(
        tok, msgs_mid_cut, finish_reasons=["length", "stop"], max_seq_len=4096
    )
    masked_m = bytes(b for b, m in zip(ids_m, mask_m) if m == 1).decode("utf-8")
    assert "</think>" not in masked_m
    assert "Cut off thought" in masked_m
    assert "Finished.<|im_end|>" in masked_m


def test_tokenize_prefix_preserving_truncation_edge_cases() -> None:
    tok = _CharTokenizer()
    tools = [gkd._SIEVE_TOOL]
    long_thought = "LOOP_STEP " * 300 + "END_TAIL_MARKER"
    msgs = [
        {"role": "user", "content": "CRITICAL_USER_QUESTION_42"},
        {"role": "assistant", "reasoning_content": long_thought, "content": "FINAL_ANS"},
    ]
    # (a) normal regime (prefix_end ~860 <= 75% of max_seq_len=1400 < total ~3900):
    # preserves 100% of [system + # Tools + user prompt] + rightmost assistant tail
    ids, mask = gkd.tokenize_messages_with_assistant_mask(
        tok, msgs, tools=tools, max_seq_len=1400
    )
    assert len(ids) == 1400 and len(mask) == 1400
    decoded = bytes(ids).decode("utf-8")
    assert "# Tools" in decoded
    assert "CRITICAL_USER_QUESTION_42" in decoded
    assert "END_TAIL_MARKER" in decoded
    assert "FINAL_ANS" in decoded
    unmasked = bytes(b for b, m in zip(ids, mask) if m == 0).decode("utf-8")
    masked = bytes(b for b, m in zip(ids, mask) if m == 1).decode("utf-8")
    assert "CRITICAL_USER_QUESTION_42" in unmasked
    assert "FINAL_ANS" in masked

    # (b) oversized-prefix regime (75% * cap < prefix_end < cap, max_seq_len=1024):
    # keeps 75% prefix head (768 bytes) + 25% rightmost assistant tail (256 bytes)
    ids_ov, mask_ov = gkd.tokenize_messages_with_assistant_mask(
        tok, msgs, tools=tools, max_seq_len=1024
    )
    assert len(ids_ov) == 1024 and len(mask_ov) == 1024
    decoded_ov = bytes(ids_ov).decode("utf-8")
    assert "# Tools" in decoded_ov
    assert "END_TAIL_MARKER" in decoded_ov
    assert "FINAL_ANS" in decoded_ov
    assert sum(mask_ov[1:]) > 0

    # (c) prompt-alone overflow (prefix >= max_seq_len): keeps prefix head + rightmost assistant tail
    ids_small, mask_small = gkd.tokenize_messages_with_assistant_mask(
        tok, msgs, tools=tools, max_seq_len=64
    )
    assert len(ids_small) == 64 and len(mask_small) == 64
    assert "FINAL_ANS" in bytes(ids_small).decode("utf-8", errors="ignore")
    assert sum(mask_small[1:]) > 0

    # (d) prompt-only (no assistant turns) truncates cleanly to prefix
    p_ids, p_mask = gkd.tokenize_messages_with_assistant_mask(
        tok, [{"role": "user", "content": "A" * 200}], max_seq_len=50
    )
    assert len(p_ids) == 50 and sum(p_mask) == 0

    # (e) max_seq_len == 0
    assert gkd.tokenize_messages_with_assistant_mask(tok, msgs, max_seq_len=0) == ([], [])


# =========================== F8: Harvest Deduplication & Bounded Mixing ===========================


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
    # Tier priority: Tier 2 (messages) > Tier 1 (pair) > Tier 0 (tail_preview)
    assert loaded[0]["source"] == "harvest_messages"
    assert loaded[0]["messages"][1]["content"] == "hello"
    assert loaded[1]["source"] == "harvest_pair"
    assert loaded[1]["messages"][1]["content"] == "541"
    assert loaded[2]["source"] == "harvest_span:exact_short_cycle"
    assert "Let me write it" in loaded[2]["messages"][1]["reasoning_content"]
    assert loaded[2]["finish_reasons"] == ["length"]


def test_load_loop_steer_harvest_newest_dedup_and_tier_priority(tmp_path: Path) -> None:
    p = tmp_path / "harvest_large.jsonl"
    rows: list[dict[str, Any]] = []
    # 10 older tail_preview rows (ts 100..109) + duplicate req_id + duplicate normalized text
    for i in range(10):
        rows.append(
            {
                "ts_ms": 100 + i,
                "req_id": f"req_{i}",
                "in_think": True,
                "reason": "cycle",
                "tail_preview": f"Older repeated span number {i} that exceeds thirty-two characters cleanly.",
            }
        )
    # Newer steer for req_9 -> replaces older req_9
    rows.append(
        {
            "ts_ms": 500,
            "req_id": "req_9",
            "in_think": True,
            "reason": "cycle",
            "tail_preview": "Newest steer preview for req_9 that replaces the earlier steer cleanly.",
        }
    )
    # Duplicate normalized text (extra spaces / case) with newer timestamp -> collapses to newest
    rows.append(
        {
            "ts_ms": 600,
            "req_id": "req_dup_text",
            "in_think": True,
            "reason": "cycle",
            "tail_preview": "  NEWEST STEER PREVIEW FOR REQ_9   THAT REPLACES THE EARLIER STEER CLEANLY. ",
        }
    )
    # Tier 1 pair and Tier 2 full trajectory at the very end of the file
    rows.append(
        {
            "ts_ms": 200,
            "req_id": "req_pair",
            "prompt": "Compute 17*23",
            "reasoning_content": "17*20 + 17*3 = 391",
            "completion": "391",
        }
    )
    rows.append(
        {
            "ts_ms": 150,
            "req_id": "req_full",
            "messages": [
                {"role": "user", "content": "Find primes"},
                {"role": "assistant", "reasoning_content": "Check sieve", "content": "541"},
            ],
            "finish_reasons": ["stop"],
        }
    )
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    loaded, stats = gkd.load_loop_steer_harvest_with_stats(p, max_records=4)
    assert stats["raw_rows"] == len(rows)
    assert stats["dedup_dropped"] == 2
    assert len(loaded) == 4
    # Top 4 must be: Tier 2 (req_full), Tier 1 (req_pair), then 2 newest Tier 0 spans (ts=600, ts=108)
    assert loaded[0]["req_id"] == "req_full"
    assert loaded[0]["tier"] == 2
    assert loaded[1]["req_id"] == "req_pair"
    assert loaded[1]["tier"] == 1
    assert loaded[2]["req_id"] == "req_dup_text"
    assert loaded[2]["ts_ms"] == 600
    assert loaded[2]["finish_reasons"] == ["length"]
    assert loaded[3]["req_id"] == "req_8"
    assert loaded[3]["ts_ms"] == 108


def test_mix_gkd_trajectories_bounded_share_and_edge_cases() -> None:
    live = [f"live_{i}" for i in range(12)]
    harvest = [f"harvest_{i}" for i in range(128)]

    # (a) harvest >> live: strictly capped at 25% harvest / 75% live, deterministic, interleaved
    mixed1, st1 = gkd.mix_gkd_trajectories(live, harvest, total_steps=100, max_harvest_share=0.25, seed=7)
    mixed2, _ = gkd.mix_gkd_trajectories(live, harvest, total_steps=100, max_harvest_share=0.25, seed=7)
    assert mixed1 == mixed2
    assert len(mixed1) == 100
    assert st1["live_slots"] == 75
    assert st1["harvest_slots"] == 25
    assert st1["harvest_share"] == 0.25
    assert sum(1 for x in mixed1 if x.startswith("live_")) == 75
    assert sum(1 for x in mixed1 if x.startswith("harvest_")) == 25
    # Prefix balance (first 20 steps contain both live & harvest)
    assert any(x.startswith("live_") for x in mixed1[:20])
    assert any(x.startswith("harvest_") for x in mixed1[:20])
    # Caller passing >0.30 is still clamped to <= 0.30
    _, st_clamp = gkd.mix_gkd_trajectories(live, harvest, total_steps=100, max_harvest_share=0.90)
    assert st_clamp["harvest_slots"] == 30 and st_clamp["live_slots"] == 70

    # (b) live >> harvest: no oversampling tiny harvest pool beyond live repeat factor
    live_big = [f"live_{i}" for i in range(50)]
    harvest_tiny = ["harvest_0", "harvest_1"]
    mixed_b, st_b = gkd.mix_gkd_trajectories(live_big, harvest_tiny, total_steps=100, max_harvest_share=0.25)
    assert len(mixed_b) == 100
    assert st_b["harvest_slots"] <= 4
    assert st_b["live_slots"] >= 96

    # (c) 0 harvest -> 100% live
    mixed_c, st_c = gkd.mix_gkd_trajectories(live, [], total_steps=20)
    assert len(mixed_c) == 20 and st_c["live_slots"] == 20 and st_c["harvest_slots"] == 0

    # (d) 0 live -> graceful fallback to harvest
    mixed_d, st_d = gkd.mix_gkd_trajectories([], harvest[:5], total_steps=10)
    assert len(mixed_d) == 10 and st_d["live_empty_fallback"] is True and st_d["harvest_slots"] == 10

    # (e) both empty -> []
    mixed_e, st_e = gkd.mix_gkd_trajectories([], [], total_steps=10)
    assert mixed_e == [] and st_e["total"] == 0


# =========================== F7: Retries, Fault Isolation, LR, Reserve & Replay ===========================


def test_client_chat_completion_retries_transient_and_fails_fast_4xx() -> None:
    # (a) Transient URLError -> HTTP 503 -> 200 succeeds on attempt 3 with exponential backoff
    calls = {"n": 0}
    sleeps: list[float] = []

    def flaky_urlopen(req: Any, timeout: int = 300) -> _FakeHTTPResp:
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.URLError("connection reset")
        if calls["n"] == 2:
            raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {}, io.BytesIO(b"busy"))
        return _FakeHTTPResp(
            {"choices": [{"message": {"content": "recovered", "reasoning_content": ""}, "finish_reason": "stop"}]}
        )

    client = gkd.AwzealDRolloutClient(
        "http://127.0.0.1:8126",
        "aitherzeal-35b",
        max_retries=3,
        backoff_base_s=0.5,
        urlopen=flaky_urlopen,
        sleep=sleeps.append,
    )
    out = client.chat_completion([{"role": "user", "content": "hi"}])
    assert out["content"] == "recovered"
    assert calls["n"] == 3
    assert sleeps == [0.5, 1.0]

    # (b) Retry exhaustion on HTTP 429 raises after 3 attempts
    calls_429 = {"n": 0}
    sleeps_429: list[float] = []

    def always_429(req: Any, timeout: int = 300) -> _FakeHTTPResp:
        calls_429["n"] += 1
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, io.BytesIO(b"rate"))

    client_429 = gkd.AwzealDRolloutClient(
        "http://127.0.0.1:8126",
        "aitherzeal-35b",
        max_retries=3,
        backoff_base_s=0.25,
        urlopen=always_429,
        sleep=sleeps_429.append,
    )
    with pytest.raises(urllib.error.HTTPError):
        client_429.chat_completion([{"role": "user", "content": "hi"}])
    assert calls_429["n"] == 3
    assert sleeps_429 == [0.25, 0.5]

    # (c) Client errors (400/401/404) fail fast with 0 retries and 0 sleeps
    for status in (400, 401, 404):
        c_err = {"n": 0}
        s_err: list[float] = []

        def err_open(
            req: Any,
            timeout: int = 300,
            _code: int = status,
            _cnt: dict[str, int] = c_err,
        ) -> _FakeHTTPResp:
            _cnt["n"] += 1
            raise urllib.error.HTTPError(req.full_url, _code, "Client Error", {}, io.BytesIO(b"bad"))

        cli = gkd.AwzealDRolloutClient(
            "http://127.0.0.1:8126",
            "aitherzeal-35b",
            max_retries=3,
            backoff_base_s=1.0,
            urlopen=err_open,
            sleep=s_err.append,
        )
        with pytest.raises(urllib.error.HTTPError):
            cli.chat_completion([{"role": "user", "content": "hi"}])
        assert c_err["n"] == 1
        assert s_err == []


def test_collectors_isolate_per_prompt_and_per_task_failures() -> None:
    def selective_urlopen(req: Any, timeout: int = 300) -> _FakeHTTPResp:
        payload = json.loads(req.data.decode("utf-8"))
        user_txt = payload["messages"][0]["content"]
        if "FAIL_ME" in user_txt:
            raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, io.BytesIO(b"bad"))
        return _FakeHTTPResp(
            {
                "choices": [
                    {
                        "message": {"reasoning_content": "thought", "content": "done", "tool_calls": []},
                        "finish_reason": "stop",
                    }
                ]
            }
        )

    client = gkd.AwzealDRolloutClient(
        "http://127.0.0.1:8126",
        "aitherzeal-35b",
        max_retries=1,
        urlopen=selective_urlopen,
        sleep=lambda _s: None,
    )
    single_res, single_stats = gkd.collect_single_turn_rollouts(
        client,
        [
            {"id": "p_ok", "prompt": "OK prompt"},
            {"id": "p_bad", "prompt": "FAIL_ME prompt"},
        ],
    )
    assert len(single_res) == 1
    assert single_res[0].task_id == "p_ok"
    assert single_res[0].finish_reasons == ["stop"]
    assert single_stats["single_turn_rollouts"] == 1
    assert single_stats["single_turn_errors"] == 1

    multi_res, multi_stats = gkd.collect_multi_turn_rollouts(
        client,
        [
            {"id": "t_bad", "prompt": "FAIL_ME task", "tools": [gkd._SIEVE_TOOL]},
            {"id": "t_ok", "prompt": "OK task", "tools": [gkd._SIEVE_TOOL]},
        ],
    )
    assert len(multi_res) == 1
    assert multi_res[0].task_id == "t_ok"
    assert len(multi_res[0].tools) == 1
    assert multi_res[0].finish_reasons == ["stop"]
    assert multi_stats["multi_turn_rollouts"] == 1
    assert multi_stats["multi_turn_errors"] == 1


def test_gkd_lr_reserve_minutes_and_microbatch_replay_plan() -> None:
    lr_w, lr_s = cluster.compute_gkd_lrs(1.5e-4, 8e-4, 0.35)
    assert lr_w == pytest.approx(5.25e-5)
    assert lr_s == pytest.approx(2.8e-4)
    assert cluster.gkd_step_lr_mult(1, 100) == pytest.approx(1.0)
    assert cluster.gkd_step_lr_mult(100, 100, min_mult=0.25) == pytest.approx(0.25)

    assert (
        cluster.compute_qat_stop_minutes(
            240.0, on_policy_gkd=True, gkd_steps=100, gkd_reserve_minutes=45.0
        )
        == 195.0
    )
    assert (
        cluster.compute_qat_stop_minutes(
            240.0, on_policy_gkd=False, gkd_steps=100, gkd_reserve_minutes=45.0
        )
        == 240.0
    )

    plan = cluster.build_gkd_microbatch_plan(
        n_live=12,
        n_harvest=128,
        n_corpus=500,
        gkd_steps=100,
        grad_accum=4,
        corpus_replay_ratio=0.25,
        harvest_max_ratio=0.25,
        seed=42,
    )
    assert len(plan) == 100
    assert all(len(step) == 4 for step in plan)
    flat = [item for step in plan for item in step]
    n_corpus = sum(1 for k, _ in flat if k == "corpus")
    n_live = sum(1 for k, _ in flat if k == "live")
    n_harvest = sum(1 for k, _ in flat if k == "harvest")
    assert n_corpus == 100  # 25% general corpus replay anchor
    assert n_live >= 210    # >= 70% of GKD micro-steps (225/300 = 75%)
    assert n_harvest <= 90  # <= 30% of GKD micro-steps (75/300 = 25%)


# =========================== F1: Managed Sidecar Lifecycle ===========================


def test_sidecar_url_cmd_env_health_and_managed_lifecycle_finally_teardown(tmp_path: Path) -> None:
    assert cluster.parse_awzeal_url("http://localhost:8126") == (
        "127.0.0.1",
        8126,
        "http://localhost:8126",
    )
    assert cluster.parse_awzeal_url("127.0.0.1:8199") == (
        "127.0.0.1",
        8199,
        "http://127.0.0.1:8199",
    )

    bin_p = tmp_path / "awzeal-d"
    gguf_p = tmp_path / "pre_gkd_student.gguf"
    lib_p = tmp_path / "libawzeal_qwen4_v2.so"
    bin_p.write_bytes(b"bin")
    gguf_p.write_bytes(b"gguf")
    lib_p.write_bytes(b"so")

    cmd = cluster.build_awzeal_sidecar_command(
        bin_p,
        gguf_p,
        host="127.0.0.1",
        port=8126,
        model_id="aitherzeal-35b",
        lib_path=lib_p,
    )
    assert "--gguf" in cmd and str(gguf_p) in cmd
    assert "--host" in cmd and "127.0.0.1" in cmd
    assert "--port" in cmd and "8126" in cmd
    assert "--model-id" in cmd and "aitherzeal-35b" in cmd
    assert "--lib" in cmd and str(lib_p) in cmd
    assert "--ple-mode" in cmd and "mmap" in cmd
    assert "--kv-quant" in cmd and "tq2" in cmd
    assert "--disable-nvml" in cmd

    env = cluster.build_awzeal_sidecar_env(
        3,
        lib_path=lib_p,
        base_env={
            "CUDA_VISIBLE_DEVICES": "4,5,6,7",
            "AWZEAL_LOOP_STEER": "1",
            "AWZEAL_MMPROJ": "/old/mmproj.gguf",
            "LD_LIBRARY_PATH": "/existing/lib",
        },
    )
    assert env["CUDA_VISIBLE_DEVICES"] == "7"
    assert env["AWZEAL_LOOP_STEER"] == "0"
    assert env["AWZEAL_LOOP_STEER_LOG"] == ""
    assert env["AWZEAL_MMPROJ"] == ""
    assert env["AWZEAL_QWEN4_LIB"] == str(lib_p.resolve())
    assert env["LD_LIBRARY_PATH"].startswith(str(lib_p.resolve().parent))
    assert "/existing/lib" in env["LD_LIBRARY_PATH"]

    # Health check matching and mismatch rejection
    ok_h, data_h, _ = cluster.check_awzeal_health(
        "http://127.0.0.1:8126",
        expected_gguf="pre_gkd_student.gguf",
        urlopen=lambda _r, timeout=5.0: _FakeHTTPResp({"status": "ok", "gguf": "pre_gkd_student.gguf"}),
    )
    assert ok_h is True and data_h["gguf"] == "pre_gkd_student.gguf"

    bad_h, _, bad_msg = cluster.check_awzeal_health(
        "http://127.0.0.1:8126",
        expected_gguf="pre_gkd_student.gguf",
        urlopen=lambda _r, timeout=5.0: _FakeHTTPResp({"status": "ok", "gguf": "stale_v2.gguf"}),
    )
    assert bad_h is False and "gguf mismatch" in bad_msg

    # Managed context manager: normal path, exception inside body, timeout->kill, premature exit
    class _FakeProc:
        def __init__(self, *, exit_rc: int | None = None, hang_terminate: bool = False) -> None:
            self.rc = exit_rc
            self.hang_terminate = hang_terminate
            self.terminated = False
            self.killed = False

        def poll(self) -> int | None:
            return self.rc

        def terminate(self) -> None:
            self.terminated = True
            if not self.hang_terminate:
                self.rc = 0

        def wait(self, timeout: float = 15.0) -> int:
            if self.hang_terminate and not self.killed:
                raise subprocess.TimeoutExpired(cmd="awzeal-d", timeout=timeout)
            self.rc = 0 if self.rc is None else self.rc
            return self.rc

        def kill(self) -> None:
            self.killed = True
            self.rc = -9

    # 1. Normal lifecycle + exception inside body still terminates in __exit__
    proc_exc = _FakeProc()
    polls = {"n": 0}

    def health_after_two(_req: Any, timeout: float = 5.0) -> _FakeHTTPResp:
        polls["n"] += 1
        if polls["n"] == 1:
            raise urllib.error.URLError("starting")
        return _FakeHTTPResp({"status": "ok", "gguf": "pre_gkd_student.gguf"})

    mgr = cluster.AwzealDSidecarManager(
        bin_path=bin_p,
        gguf_path=gguf_p,
        base_url="http://127.0.0.1:8126",
        model_id="aitherzeal-35b",
        gpu_idx=3,
        lib_path=lib_p,
        poll_interval_s=0.0,
        popen_fn=lambda *_a, **_kw: proc_exc,
        urlopen=health_after_two,
        sleep_fn=lambda _s: None,
    )
    with pytest.raises(RuntimeError, match="rollout boom"), mgr as active:
        assert active.health["gguf"] == "pre_gkd_student.gguf"
        raise RuntimeError("rollout boom")
    assert proc_exc.terminated is True

    # 2. Hanging SIGTERM falls back to SIGKILL
    proc_hang = _FakeProc(hang_terminate=True)
    mgr_hang = cluster.AwzealDSidecarManager(
        bin_path=bin_p,
        gguf_path=gguf_p,
        base_url="http://127.0.0.1:8126",
        model_id="aitherzeal-35b",
        poll_interval_s=0.0,
        popen_fn=lambda *_a, **_kw: proc_hang,
        urlopen=lambda _r, timeout=5.0: _FakeHTTPResp({"status": "ok", "gguf": "pre_gkd_student.gguf"}),
        sleep_fn=lambda _s: None,
    )
    with mgr_hang:
        pass
    assert proc_hang.terminated is True and proc_hang.killed is True

    # 3. Premature process exit fails immediately without hanging
    proc_dead = _FakeProc(exit_rc=1)
    mgr_dead = cluster.AwzealDSidecarManager(
        bin_path=bin_p,
        gguf_path=gguf_p,
        base_url="http://127.0.0.1:8126",
        model_id="aitherzeal-35b",
        startup_timeout_s=60.0,
        poll_interval_s=0.0,
        popen_fn=lambda *_a, **_kw: proc_dead,
        urlopen=lambda _r, timeout=5.0: _FakeHTTPResp({"status": "ok", "gguf": "pre_gkd_student.gguf"}),
        sleep_fn=lambda _s: None,
    )
    with pytest.raises(RuntimeError, match="exited prematurely with rc=1"):
        mgr_dead.start()


# =========================== F3: WORLD_SIZE Guard & Multimodal meta device_map ===========================


def test_world_size_guard_fails_fast_under_torchrun() -> None:
    cluster.assert_single_process_env({})
    cluster.assert_single_process_env({"WORLD_SIZE": "1"})
    with pytest.raises(RuntimeError, match="WORLD_SIZE=4"):
        cluster.assert_single_process_env({"WORLD_SIZE": "4"})
    with pytest.raises(RuntimeError, match="Invalid WORLD_SIZE"):
        cluster.assert_single_process_env({"WORLD_SIZE": "bad"})


def test_layer_shard_counts_and_multimodal_meta_device_map_cpu_ple() -> None:
    assert cluster.compute_layer_shard_counts(40, 4) == [11, 11, 10, 8]
    assert cluster.compute_layer_shard_counts(40, 1) == [40]
    for g in (1, 2, 3, 4, 8):
        counts = cluster.compute_layer_shard_counts(40, g)
        assert len(counts) == g and sum(counts) == 40
    assert cluster.compute_layer_shard_counts(2, 4) == [1, 1, 0, 0]

    # Multimodal Qwen4MoeForConditionalGeneration tree with ple_embedding INSIDE layers.1
    layers_dict: dict[str, _FakeModule] = {}
    for i in range(40):
        children = {"self_attn": _FakeModule(), "mlp": _FakeModule()}
        if i == 1:
            children["ple_embedding"] = _FakeModule({"ngram_embedding": _FakeModule()})
        layers_dict[str(i)] = _FakeModule(children)
    meta_mm = _FakeModule(
        {
            "model": _FakeModule(
                {
                    "visual": _FakeModule({"layers": _FakeModule({"0": _FakeModule()})}),
                    "language_model": _FakeModule(
                        {
                            "embed_tokens": _FakeModule(),
                            "rotary_emb": _FakeModule(),
                            "layers": _FakeModule(layers_dict),
                            "norm": _FakeModule(),
                        }
                    ),
                }
            ),
            "lm_head": _FakeModule(),
            "mtp": _FakeModule(),
        }
    )
    dm = cluster.build_device_map_from_meta(meta_mm, 4, pin_cpu_modules=True)

    assert dm["model.visual"] == "cpu"
    assert dm["mtp"] == "cpu"
    assert dm["model.language_model.layers.1.ple_embedding"] == "cpu"
    assert "model.language_model.layers.1" not in dm  # zero overlapping parent/child keys!
    assert dm["model.language_model.layers.1.self_attn"] == 0
    assert dm["model.language_model.layers.1.mlp"] == 0
    assert dm["model.language_model.embed_tokens"] == 0
    assert dm["model.language_model.norm"] == 3
    assert dm["lm_head"] == 3

    # Verify zero overlapping parent/child keys across entire device_map
    keys = list(dm.keys())
    for k in keys:
        for other in keys:
            if k != other:
                assert not other.startswith(f"{k}."), f"Overlapping device_map keys: {k!r} vs {other!r}"

    # Verify exact [11, 11, 10, 8] layer placement across GPUs 0..3
    gpu_layer_counts = [0, 0, 0, 0]
    for lid in range(40):
        if lid == 1:
            gpu = dm["model.language_model.layers.1.self_attn"]
        else:
            gpu = dm[f"model.language_model.layers.{lid}"]
        assert isinstance(gpu, int)
        gpu_layer_counts[gpu] += 1
    assert gpu_layer_counts == [11, 11, 10, 8]

    # Plain CausalLM layout with sibling model.ple_embedding
    meta_plain = _FakeModule(
        {
            "model": _FakeModule(
                {
                    "embed_tokens": _FakeModule(),
                    "ple_embedding": _FakeModule(),
                    "layers": _FakeModule({str(i): _FakeModule() for i in range(40)}),
                    "norm": _FakeModule(),
                }
            ),
            "lm_head": _FakeModule(),
        }
    )
    dm_plain = cluster.build_device_map_from_meta(meta_plain, 4, pin_cpu_modules=True)
    assert dm_plain["model.ple_embedding"] == "cpu"
    assert dm_plain["model.layers.0"] == 0
    assert dm_plain["model.layers.39"] == 3
    assert dm_plain["lm_head"] == 3


# =========================== F5: Student-Only TopKRouter Dropout Hook ===========================


def test_attach_router_dropout_student_only_and_fail_fast() -> None:
    fake_dense = _FakeModule({"model": _FakeModule({"mlp": _FakeModule({"gate": _FakeLinear()})})})
    with pytest.raises(RuntimeError, match="0 \\*TopKRouter modules"):
        cluster.attach_router_dropout(fake_dense, 0.08)

    r0 = Qwen4ExpTextTopKRouter()
    r1 = Qwen4ExpTextTopKRouter()
    fake_moe = _FakeModule({"l0": _FakeModule({"gate": r0}), "l1": _FakeModule({"gate": r1})})
    assert cluster.attach_router_dropout(fake_moe, 0.08) == 2
    assert len(r0.hooks) == 1 and len(r1.hooks) == 1
    assert cluster.ROUTER_DROPOUT["p"] == pytest.approx(0.08)
    assert cluster.ROUTER_DROPOUT["active"] is False

    class _FakeHook:
        def __init__(self) -> None:
            self.quant_enabled = False

    fake_hooks = [_FakeHook()]
    cluster.set_quant_mode(fake_hooks, False)
    assert fake_hooks[0].quant_enabled is False and cluster.ROUTER_DROPOUT["active"] is False
    cluster.set_quant_mode(fake_hooks, True)
    assert fake_hooks[0].quant_enabled is True and cluster.ROUTER_DROPOUT["active"] is True
    cluster.set_quant_mode(fake_hooks, True, router_dropout=False)
    assert fake_hooks[0].quant_enabled is True and cluster.ROUTER_DROPOUT["active"] is False

    # Hook is a strict no-op when inactive or in eval mode
    sentinel = ("logits", "scores", "idx")
    assert cluster._router_dropout_hook(r0, (), sentinel) is sentinel
    cluster.ROUTER_DROPOUT["active"] = True
    r0.training = False
    assert cluster._router_dropout_hook(r0, (), sentinel) is sentinel
    cluster.ROUTER_DROPOUT["active"] = False
    cluster.ROUTER_DROPOUT["p"] = 0.0


# =========================== F6: GGUF v3 KV Deduplication & Header Validator ===========================


def test_patch_base_gguf_deduplicates_kvs_and_verify_gguf_header(tmp_path: Path) -> None:
    # Verify GGML_BLOCK sync with gguf.rs (types 16..29, 142, 143, 150)
    for tt in (*range(16, 30), 142, 143, 150):
        assert tt in cluster.GGML_BLOCK, f"Missing GGML type {tt} in GGML_BLOCK"
    assert cluster.GGML_BLOCK[23] == (256, 136)
    assert cluster.GGML_BLOCK[143] == (128, 28)
    assert cluster.GGML_BLOCK[150] == (1, 1)

    base_gguf = _write_synthetic_gguf_v3(
        tmp_path / "base.gguf",
        kvs=[
            _gguf_kv_u32("general.alignment", 32),
            _gguf_kv_str("general.architecture", "qwen4exp"),
            _gguf_kv_u32("prism.hadamard.block_size", 256),
            _gguf_kv_u32("awzeal.ptq1.group_size", 64),
            _gguf_kv_str("awzeal.quant.policy", "old-v2"),
        ],
        tensors=[
            ("blk.0.attn_q.weight", (32,), 8, b"\x11" * 34),        # Q8_0 (32 -> 34 B)
            ("blk.0.iq4_xs.weight", (256,), 23, b"\x22" * 136),     # IQ4_XS (256 -> 136 B)
            ("blk.0.lb2.weight", (16,), 150, b"\x33" * 16),         # TYPE_LB2_BIN (16 -> 16 B)
            ("blk.0.ffn_gate_exps.weight", (128, 1), 8, b"\x44" * (4 * 34)),
        ],
    )

    # Create manifest + packed PTQ1_0 blob replacing blk.0.ffn_gate_exps.weight
    ptq1_payload = bytes(range(28))
    blob_path = tmp_path / "qwen4_ptq1_experts.bin"
    blob_path.write_bytes(ptq1_payload)
    manifest_path = tmp_path / "qwen4_ptq1_experts.json"
    manifest_path.write_text(
        json.dumps(
            {
                "hadamard_block": 512,
                "group_size": 128,
                "ggml_type": 143,
                "quant_policy": "qwen4-mote-ptq1-kl-qat",
                "tensors": {
                    "blk.0.ffn_gate_exps.weight": {
                        "dims": [128, 1],
                        "ggml_type": 143,
                        "offset": 0,
                        "nbytes": len(ptq1_payload),
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    out_gguf = tmp_path / "patched.gguf"
    cluster.patch_base_gguf_with_ptq1(base_gguf, manifest_path, out_gguf)

    info = cluster.verify_gguf_header(
        out_gguf,
        expected_ptq1_tensors=1,
        expected_hadamard_block=512,
        expected_group_size=128,
        expected_quant_policy="qwen4-mote-ptq1-kl-qat",
        expected_tensor_names=["blk.0.ffn_gate_exps.weight"],
    )
    assert info["ok"] is True
    assert info["duplicate_kv_keys"] == []
    assert info["n_kv"] == 5  # alignment + architecture + 3 deduplicated/replaced PTQ1 KVs
    assert ptq1_payload in out_gguf.read_bytes()

    # Negative test: GGUF with duplicate prism.hadamard.block_size MUST fail verify_gguf_header
    dup_gguf = _write_synthetic_gguf_v3(
        tmp_path / "dup.gguf",
        kvs=[
            _gguf_kv_u32("prism.hadamard.block_size", 256),
            _gguf_kv_u32("prism.hadamard.block_size", 512),
        ],
        tensors=[("blk.0.lb2.weight", (16,), 150, b"\x00" * 16)],
    )
    with pytest.raises(ValueError, match="Duplicate GGUF v3 KV keys.*prism.hadamard.block_size"):
        cluster.verify_gguf_header(dup_gguf)


# =========================== F9: CLI Contract, Dead-Flag Audit, PyTorch Parser & Summary ===========================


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
    assert ns.cpu_frozen_teacher is False
    assert ns.gkd_awzeal_gpu == 3
    assert ns.gkd_reserve_minutes == 45.0
    assert ns.gkd_seq_cap == 4096
    assert ns.gkd_grad_accum == 4
    assert ns.gkd_replay_ratio == 0.25
    assert ns.gkd_harvest_max_share == 0.25


def test_cluster_module_imports_without_torch_cli_no_collisions_and_no_dead_flags() -> None:
    ap = cluster.build_arg_parser()
    ns = ap.parse_args(
        [
            "--model-dir", "/models/Qwen4-35B-A3B",
            "--corpus-jsonl", "/data/corpus.jsonl",
            "--cpu-frozen-teacher",
            "--frozen-teacher",
            "--group-size", "128",
            "--ggml-type", "143",
            "--kl-mode", "symmetric_fwd_rev",
            "--gkd-awzeal-bin", "/usr/local/bin/awzeal-d",
            "--gkd-awzeal-lib", "/opt/awzeal/libawzeal_qwen4_v2.so",
            "--gkd-awzeal-gpu", "3",
            "--gkd-reserve-minutes", "45",
            "--gkd-seq-cap", "4096",
        ]
    )
    assert ns.model == "/models/Qwen4-35B-A3B"
    assert ns.cpu_frozen_teacher is True
    assert ns.gkd_awzeal_bin == "/usr/local/bin/awzeal-d"
    assert ns.gkd_awzeal_lib == "/opt/awzeal/libawzeal_qwen4_v2.so"
    assert ns.gkd_awzeal_gpu == 3
    assert ns.gkd_reserve_minutes == 45.0
    assert ns.gkd_seq_cap == 4096

    # AST audit: confirm all previously-dead and new CLI flags are read on `args` in cluster script
    src_path = REPO_ROOT / "python" / "awzeal_qwen4_qat_cluster.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    read_attrs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "args":
            read_attrs.add(node.attr)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "args"
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ):
            read_attrs.add(node.args[1].value)

    for expected_attr in (
        "isolate_teacher_before_qat",
        "save_every",
        "teacher_lora_release",
        "gradient_checkpointing",
        "cpu_frozen_teacher",
        "gkd_awzeal_bin",
        "gkd_awzeal_lib",
        "gkd_awzeal_gpu",
        "gkd_reserve_minutes",
        "gkd_seq_cap",
        "gkd_grad_accum",
        "gkd_replay_ratio",
        "gkd_harvest_max_share",
    ):
        assert expected_attr in read_attrs, f"CLI flag args.{expected_attr} is never read in cluster script"


def test_pytorch_think_completion_parser_and_summary_schema(tmp_path: Path) -> None:
    parsed_stop = cluster.parse_pytorch_think_completion(
        "step1</think>\nanswer<|im_end|>\n",
        hit_max_tokens=False,
    )
    assert parsed_stop["finish_reason"] == "stop"
    assert parsed_stop["reasoning_content"] == "step1"
    assert parsed_stop["content"] == "answer"
    assert "<|im_end|>" not in parsed_stop["content"]

    parsed_cut = cluster.parse_pytorch_think_completion(
        "stuck looping...",
        hit_max_tokens=True,
    )
    assert parsed_cut["finish_reason"] == "length"
    assert parsed_cut["reasoning_content"] == "stuck looping..."
    assert parsed_cut["content"] == ""

    sample_file = tmp_path / "sample.gguf"
    sample_file.write_bytes(b"aitherzeal-v2.2-test-payload")
    digest = cluster.sha256_file(sample_file)
    assert digest == hashlib.sha256(b"aitherzeal-v2.2-test-payload").hexdigest()

    summary = cluster.build_qat_final_summary(
        model="/models/Qwen4-35B-A3B",
        corpus_jsonl="/data/corpus.jsonl",
        elapsed_min=182.4,
        scale_mode="trained",
        router_dropout=0.08,
        cpu_frozen_teacher=True,
        teacher_lora_release="v2.2-lora",
        teacher_isolation={"enabled": True, "ok": True, "math_432_ok": True},
        gkd_summary={"enabled": True, "steps_completed": 100},
        step0_eval={"val_kl_fwd": 0.42, "ppl_ratio": 1.35},
        final_eval={"val_kl_fwd": 0.08, "ppl_ratio": 1.04},
        step0_smoke={"math_logic": "432"},
        final_smoke={"math_logic": "432"},
        pre_gkd_manifest="/work/export_pre_gkd/qwen4_ptq1_experts.json",
        experts_manifest="/work/export_final/qwen4_ptq1_experts.json",
        experts_bin_bytes=123456,
        out_gguf=str(sample_file),
        out_gguf_bytes=sample_file.stat().st_size,
        out_gguf_sha256=digest,
        gguf_verification={"ok": True, "duplicate_kv_keys": [], "ptq1_tensor_count": 120},
    )
    assert summary["step0_eval"]["val_kl_fwd"] == 0.42
    assert summary["final_eval"]["val_kl_fwd"] == 0.08
    assert summary["final_eval"]["ppl_ratio"] == 1.04
    assert summary["teacher_isolation"]["ok"] is True
    assert summary["gkd_summary"]["steps_completed"] == 100
    assert summary["on_policy_gkd"] == summary["gkd_summary"]
    assert summary["out_gguf"] == str(sample_file)
    assert summary["out_gguf_bytes"] == sample_file.stat().st_size
    assert summary["out_gguf_sha256"] == digest
    assert summary["gguf_verification"]["ptq1_tensor_count"] == 120


# =========================== Iteration 2 Regression Tests ===========================


def test_url_normalization_ipv6_schemeless_and_health_error_handling(tmp_path: Path) -> None:
    # IPv6 literal formatting & clean round-trip (C1-BUG-2)
    bind_h, port, base_url = cluster.parse_awzeal_url("http://[::1]:8126")
    assert (bind_h, port, base_url) == ("::1", 8126, "http://[::1]:8126")
    assert cluster.parse_awzeal_url(base_url) == ("::1", 8126, "http://[::1]:8126")
    assert cluster.parse_awzeal_url("[::1]:8199") == ("::1", 8199, "http://[::1]:8199")
    assert cluster.parse_awzeal_url("http://127.0.0.1:8126/v1") == (
        "127.0.0.1",
        8126,
        "http://127.0.0.1:8126",
    )

    # Live loopback server: scheme-less 127.0.0.1:<port> succeeds in BOTH check_awzeal_health & AwzealDRolloutClient (C1-BUG-1)
    class _HealthAndChatHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                body = json.dumps({"status": "ok", "gguf": "pre_gkd_student.gguf"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(length)
            body = json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "reasoning_content": "live loopback thought",
                                "content": "ok",
                                "tool_calls": [],
                            },
                            "finish_reason": "stop",
                        }
                    ]
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _fmt: str, *_args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HealthAndChatHandler)
    srv_port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        schemeless = f"127.0.0.1:{srv_port}"
        ok, data, detail = cluster.check_awzeal_health(
            schemeless,
            expected_gguf="pre_gkd_student.gguf",
            timeout=5.0,
        )
        assert ok is True, detail
        assert data["gguf"] == "pre_gkd_student.gguf"

        client = gkd.AwzealDRolloutClient(schemeless, "aitherzeal-35b", timeout=5)
        assert client.base_url == f"http://127.0.0.1:{srv_port}"
        c_ok, c_data, c_detail = client.check_health_detail(expected_gguf="pre_gkd_student.gguf")
        assert c_ok is True, c_detail
        assert c_data["status"] == "ok"
        resp = client.chat_completion([{"role": "user", "content": "ping"}])
        assert resp["content"] == "ok"

        client_v1 = gkd.AwzealDRolloutClient(f"{schemeless}/v1", "aitherzeal-35b", timeout=5)
        assert client_v1.base_url == f"http://127.0.0.1:{srv_port}"
        assert client_v1.check_health_detail()[0] is True
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)

    # Malformed URLs must return (False, {}, ...) cleanly without raising uncaught ValueError (C1-BUG-1)
    for bad_url in ("", "   ", "ftp://127.0.0.1:8126", "http://127.0.0.1:99999", "http://bad host:8126"):
        ok_b, data_b, msg_b = cluster.check_awzeal_health(bad_url, timeout=1.0)
        assert ok_b is False and data_b == {} and "ValueError" in msg_b

    ok_nc, data_nc, msg_nc = cluster.check_awzeal_health(
        "no_colon_bad_url",
        timeout=1.0,
        urlopen=lambda _r, timeout=1.0: (_ for _ in ()).throw(urllib.error.URLError("unresolved")),
    )
    assert ok_nc is False and data_nc == {} and "URLError" in msg_nc

    empty_client = gkd.AwzealDRolloutClient("", "aitherzeal-35b")
    assert empty_client.check_health_detail()[0] is False
    assert empty_client.check_health()[0] is False

    # Sidecar hardening: AWZEAL_PLE_FILE scrubbed + KeyboardInterrupt during start() still triggers stop()
    env = cluster.build_awzeal_sidecar_env(
        0,
        base_env={
            "AWZEAL_PLE_FILE": "/stale/ple.bin",
            "AWZEAL_MMPROJ": "/stale/mmproj.gguf",
            "AWZEAL_LOOP_STEER": "1",
        },
    )
    assert env["AWZEAL_PLE_FILE"] == ""
    assert env["AWZEAL_MMPROJ"] == ""
    assert env["AWZEAL_LOOP_STEER"] == "0"

    bin_p = tmp_path / "awzeal-d-ki"
    gguf_p = tmp_path / "student-ki.gguf"
    bin_p.write_bytes(b"bin")
    gguf_p.write_bytes(b"gguf")

    class _InterruptProc:
        def __init__(self) -> None:
            self.terminated = False
            self.rc: int | None = None

        def poll(self) -> int | None:
            return self.rc

        def terminate(self) -> None:
            self.terminated = True
            self.rc = 0

        def wait(self, timeout: float = 15.0) -> int:
            self.rc = 0
            return 0

    ki_proc = _InterruptProc()

    def _raise_ki(_req: Any, timeout: float = 5.0) -> Any:
        raise KeyboardInterrupt("user interrupt during health poll")

    mgr_ki = cluster.AwzealDSidecarManager(
        bin_path=bin_p,
        gguf_path=gguf_p,
        base_url="127.0.0.1:8126",
        model_id="aitherzeal-35b",
        poll_interval_s=0.0,
        popen_fn=lambda *_a, **_kw: ki_proc,
        urlopen=_raise_ki,
        sleep_fn=lambda _s: None,
    )
    with pytest.raises(KeyboardInterrupt):
        mgr_ki.start()
    assert ki_proc.terminated is True


def test_gkd_microbatch_replay_floor_clamp_and_subminute_qat_stop_budget() -> None:
    # C1-BUG-3: odd total_micro with corpus_replay_ratio=0.95 must strictly respect <= 0.50 clamp
    expected_corpus = {3: 1, 7: 3, 11: 5}
    for tm, exp_nc in expected_corpus.items():
        plan = cluster.build_gkd_microbatch_plan(
            n_live=10,
            n_harvest=50,
            n_corpus=50,
            gkd_steps=tm,
            grad_accum=1,
            corpus_replay_ratio=0.95,
        )
        flat = [item for step in plan for item in step]
        nc = sum(1 for k, _ in flat if k == "corpus")
        assert len(flat) == tm
        assert nc == exp_nc
        assert nc / len(flat) <= 0.50

    # C1-BUG-4: compute_qat_stop_minutes must never exceed max_minutes when max_minutes < 1.0
    stop_half = cluster.compute_qat_stop_minutes(
        0.5, on_policy_gkd=True, gkd_steps=10, gkd_reserve_minutes=45.0
    )
    assert stop_half == pytest.approx(0.25)
    assert stop_half <= 0.5
    assert (
        cluster.compute_qat_stop_minutes(
            1.0, on_policy_gkd=True, gkd_steps=10, gkd_reserve_minutes=45.0
        )
        == pytest.approx(0.5)
    )
    assert (
        cluster.compute_qat_stop_minutes(
            0.0, on_policy_gkd=True, gkd_steps=10, gkd_reserve_minutes=45.0
        )
        == 0.0
    )


def test_pytorch_think_completion_handles_endoftext_eos_symmetrically() -> None:
    # C1-NOTE-5: <|endoftext|> mid-stream truncates post-EOS garbage and sets finish_reason="stop"
    mid = cluster.parse_pytorch_think_completion(
        "thought</think>clean answer<|endoftext|>HALLUCINATED_AFTER_EOT",
        hit_max_tokens=True,
    )
    assert mid["reasoning_content"] == "thought"
    assert mid["content"] == "clean answer"
    assert mid["finish_reason"] == "stop"

    # Last-token <|endoftext|> EOS with hit_max_tokens=True still labels finish_reason="stop"
    last_tok = cluster.parse_pytorch_think_completion(
        "thought</think>final answer<|endoftext|>",
        hit_max_tokens=True,
    )
    assert last_tok["content"] == "final answer"
    assert last_tok["finish_reason"] == "stop"

    # Earliest EOS wins when both markers appear
    both = cluster.parse_pytorch_think_completion(
        "thought</think>first<|endoftext|>leak<|im_end|>more",
        hit_max_tokens=False,
    )
    assert both["content"] == "first"
    assert both["finish_reason"] == "stop"


def test_truncation_max_seq_len_two_and_trailing_tool_prefix_preservation() -> None:
    tok = _CharTokenizer()

    # C2-BUG-1: max_seq_len == 2 on completed transcript must keep sum(mask[1:]) > 0
    simple_msgs = [
        {"role": "user", "content": "Write a haiku."},
        {"role": "assistant", "content": "Silent silver light"},
    ]
    ids2, mask2 = gkd.tokenize_messages_with_assistant_mask(
        tok, simple_msgs, finish_reasons=["stop"], max_seq_len=2
    )
    assert len(ids2) == 2 and len(mask2) == 2
    assert sum(mask2[1:]) > 0

    # C2-BUG-2a & 2b: trailing role=="tool" turn must neither wipe out assistant mask nor destroy prefix
    trailing_tool_msgs = [
        {"role": "user", "content": "CRITICAL_USER_PREFIX " + ("P" * 50)},
        {
            "role": "assistant",
            "reasoning_content": "Assistant thought " + ("T" * 60),
            "content": "",
            "tool_calls": [{"function": {"name": "sieve_primes", "arguments": '{"limit": 500}'}}],
        },
        {"role": "tool", "content": '{"data": "' + ("X" * 140) + '"}'},
    ]
    ids_256, mask_256 = gkd.tokenize_messages_with_assistant_mask(
        tok, trailing_tool_msgs, finish_reasons=["tool_calls"], max_seq_len=256
    )
    decoded_256 = bytes(ids_256).decode("utf-8")
    assert len(ids_256) <= 256 and len(ids_256) == len(mask_256)
    assert decoded_256.startswith("<|im_start|>user\nCRITICAL_USER_PREFIX ")
    assert sum(mask_256[1:]) > 0

    for cap in (2, 3, 5, 16, 32, 64, 128):
        c_ids, c_mask = gkd.tokenize_messages_with_assistant_mask(
            tok, trailing_tool_msgs, finish_reasons=["tool_calls"], max_seq_len=cap
        )
        assert len(c_ids) == cap and len(c_mask) == cap
        assert sum(c_mask[1:]) > 0, f"zero assistant loss mask at max_seq_len={cap}"


def test_multi_turn_rollout_max_turns_stops_on_final_assistant_without_orphan_tool() -> None:
    # C2-BUG-2: max_turns=2 with non-looping tool calls must end on assistant, not orphaned tool
    turn = {"n": 0}
    tool_calls_executed: list[tuple[str, Any]] = []

    def fake_open(_req: Any, timeout: int = 300) -> _FakeHTTPResp:
        turn["n"] += 1
        return _FakeHTTPResp(
            {
                "choices": [
                    {
                        "message": {
                            "reasoning_content": f"Step {turn['n']} checking limit {turn['n'] * 100}.",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": f"c{turn['n']}",
                                    "type": "function",
                                    "function": {
                                        "name": "sieve_primes",
                                        "arguments": json.dumps({"limit": turn["n"] * 100}),
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        )

    def tracking_exec(name: str, args: Any) -> dict[str, Any]:
        tool_calls_executed.append((name, args))
        return gkd.execute_gkd_tool(name, args)

    cli = gkd.AwzealDRolloutClient("http://127.0.0.1:1", "m", urlopen=fake_open, sleep=lambda _: None)
    res = cli.rollout_multi_turn_agent(
        gkd.MULTI_TURN_AGENT_TASKS[0], max_turns=2, tool_executor=tracking_exec
    )
    assert res["turns"] == 2
    assert res["loop_captured"] is False
    assert res["messages"][-1]["role"] == "assistant"
    assert [m["role"] for m in res["messages"]] == ["user", "assistant", "tool", "assistant"]
    assert len(tool_calls_executed) == 1

    # Tokenizing that rollout at max_seq_len=128 preserves supervised assistant tokens
    tok = _CharTokenizer()
    ids_128, mask_128 = gkd.tokenize_messages_with_assistant_mask(
        tok, res["messages"], tools=res["tools"], finish_reasons=res["finish_reasons"], max_seq_len=128
    )
    assert len(ids_128) == 128 and sum(mask_128[1:]) > 0


def test_non_final_length_turn_with_malformed_empty_tool_calls_closes_think_unmasked() -> None:
    tok = _CharTokenizer()
    msgs = [
        {"role": "user", "content": "Start."},
        {
            "role": "assistant",
            "reasoning_content": "Cut off mid-thought before any valid tool call",
            "content": "",
            "tool_calls": [{"function": {"name": "", "arguments": "{}"}}],
        },
        {"role": "user", "content": "Continue."},
        {"role": "assistant", "content": "Done."},
    ]
    ids, mask = gkd.tokenize_messages_with_assistant_mask(
        tok, msgs, finish_reasons=["length", "stop"], max_seq_len=4096
    )
    rendered = bytes(ids).decode("utf-8")
    masked = bytes(b for b, m in zip(ids, mask) if m == 1).decode("utf-8")
    assert "\n</think><|im_end|>\n<|im_start|>user\nContinue." in rendered
    assert "</think>" not in masked
    assert "Cut off mid-thought before any valid tool call" in masked
    assert "Done.<|im_end|>" in masked


def test_resolve_low_vram_offload_policy_auto_enables_on_48gb_clusters() -> None:
    # 4x 48 GiB (A6000 / L40S) or 2x 80 GiB (2x H100, 160 GiB total): auto-enables CPU teacher + PagedAdamW8bit
    assert cluster.resolve_low_vram_offload_policy(4, [48.0, 48.0, 48.0, 48.0]) == (True, True)
    assert cluster.resolve_low_vram_offload_policy(2, [79.6, 79.6]) == (True, True)
    # Respects explicit --no-frozen-teacher while keeping PagedAdamW8bit
    assert cluster.resolve_low_vram_offload_policy(
        4, [48.0, 48.0, 48.0, 48.0], no_frozen_teacher=True
    ) == (False, True)
    # 4x 80 GiB (H100 / A100-80GB): stays GPU-resident by default
    assert cluster.resolve_low_vram_offload_policy(4, [79.6, 79.6, 79.6, 79.6]) == (False, False)
    # Explicit overrides honored on 80 GiB nodes
    assert cluster.resolve_low_vram_offload_policy(
        4, [79.6, 79.6, 79.6, 79.6], explicit_cpu_teacher=True, explicit_paged_adamw=True
    ) == (True, True)
    # Single-GPU nodes (e.g. 1x 32GB or 1x 121GB GB10) do not trigger multi-GPU auto-offload
    assert cluster.resolve_low_vram_offload_policy(1, [48.0]) == (False, False)
    # Balanced sharding for 4x40GB clusters keeps max layers/GPU at 10
    assert cluster.compute_layer_shard_counts(40, 4, balanced=True) == [10, 10, 10, 10]
    assert cluster.compute_layer_shard_counts(40, 4, balanced=False) == [11, 11, 10, 8]


def test_v22_recipe_cli_accepts_target_arch_and_managed_gkd_flags() -> None:
    ns = cluster.build_arg_parser().parse_args([
        "--model", "/workspace/models/Qwen4-35B-A3B",
        "--corpus-jsonl", "/workspace/corpus/active_corpus.jsonl",
        "--work-dir", "/workspace/qat_run",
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
        "--target-arch", "qwen4_moe",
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
        "--gkd-harvest-log", "/workspace/corpus/awzeal_loop_steer_harvest.jsonl",
        "--gkd-awzeal-bin", "/workspace/awzeal-core/rust/awzeal-d/target/release/awzeal-d",
        "--gkd-awzeal-lib", "/workspace/awzeal-core/build/libawzeal_qwen4_v2.so",
        "--gkd-awzeal-gpu", "3",
        "--gkd-reserve-minutes", "45.0",
        "--gkd-seq-cap", "4096",
        "--local-base-gguf", "/workspace/models/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf",
        "--out-gguf-name", "AitherZeal-35B-v2.2-PTQ1_0-MoTE.gguf",
        "--cpu-frozen-teacher",
    ])
    assert ns.target_arch == "qwen4_moe"
    assert ns.gkd_rollout_backend == "awzeal_d"
    assert ns.gkd_multi_turn is True
    assert ns.cpu_frozen_teacher is True


def test_cli_main_uses_check_health_detail_and_saves_rollouts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_jsonl = tmp_path / "gkd_live_rollouts.jsonl"
    stats_json = tmp_path / "gkd_rollouts_stats.json"

    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._raw = json.dumps(payload).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *args: object) -> bool:
            return False

        def read(self) -> bytes:
            return self._raw

    def _fake_urlopen(req: Any, timeout: float = 15.0) -> _FakeResp:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url.endswith("/health"):
            return _FakeResp({"status": "ok", "gguf": "/models/pre_gkd_student.gguf"})
        return _FakeResp({
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "Checking constraints.",
                        "content": "Final answer.",
                    },
                }
            ]
        })

    monkeypatch.setattr(gkd.urllib.request, "urlopen", _fake_urlopen)
    rc = gkd._cli_main([
        "--awzeal-url", "http://127.0.0.1:18124",
        "--model", "aitherzeal-35b-pre-gkd",
        "--prompt-suite", "thinking_loops",
        "--max-tokens", "256",
        "--out-jsonl", str(out_jsonl),
        "--stats-json", str(stats_json),
    ])
    assert rc == 0
    assert out_jsonl.is_file()
    assert stats_json.is_file()
    loaded = gkd.load_rollout_results_jsonl(out_jsonl)
    assert len(loaded) >= 1

    def _bad_urlopen(req: Any, timeout: float = 15.0) -> _FakeResp:
        return _FakeResp({"status": "loading"})

    monkeypatch.setattr(gkd.urllib.request, "urlopen", _bad_urlopen)
    with pytest.raises(RuntimeError, match="health check failed"):
        gkd._cli_main([
            "--awzeal-url", "http://127.0.0.1:18124",
            "--out-jsonl", str(tmp_path / "bad.jsonl"),
        ])



