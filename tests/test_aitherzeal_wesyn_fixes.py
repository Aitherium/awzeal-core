"""Regression tests for AitherZeal 35B Wesyn tool-calling, latency, and 32 GB RAM fixes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import awzeal_ple_cache as ple_cache  # noqa: E402
import awzeal_qwen4_engine as q4_eng  # noqa: E402
import awzeal_qwen4_v2_serve as q4_serve  # noqa: E402


def test_windows_32gb_pc_uses_mmap_not_14gb_ram_preload():
    """On a 32 GB Windows PC, auto PLE mode MUST choose mmap (not 14.1 GiB private bytearray)."""
    prof_32 = ple_cache.resolve_ple_profile(
        "auto",
        host_ram_gib=32.0,
        gpu_vram_gib=16.0,
        ple_nbytes=14_080_000_000,
        platform="win32",
    )
    assert prof_32.ple_mode == "mmap"
    assert prof_32.n_slots == 2

    # 16 GB Windows PC also avoids 14.1 GiB private bytearray
    prof_16 = ple_cache.resolve_ple_profile(
        "auto",
        host_ram_gib=16.0,
        gpu_vram_gib=12.0,
        ple_nbytes=14_080_000_000,
        platform="win32",
    )
    assert prof_16.ple_mode == "mmap"

    # 64 GB Windows workstation still gets full RAM preload
    prof_64 = ple_cache.resolve_ple_profile(
        "auto",
        host_ram_gib=64.0,
        gpu_vram_gib=32.0,
        ple_nbytes=14_080_000_000,
        platform="win32",
    )
    assert prof_64.ple_mode == "ram"

    # 32 GB Linux PC uses bounded ssd-lru cache
    prof_lin_32 = ple_cache.resolve_ple_profile(
        "auto",
        host_ram_gib=32.0,
        gpu_vram_gib=16.0,
        ple_nbytes=14_080_000_000,
        platform="linux",
    )
    assert prof_lin_32.ple_mode == "ssd-lru"


def test_invoke_xml_tool_call_parsing():
    """AitherZeal sometimes emits <invoke name='...'><parameter name='...'> — parse cleanly."""
    raw = (
        'I will save that.\n\n'
        '<invoke name="save_note">\n'
        '<parameter name="title">Shopping List</parameter>\n'
        '<parameter name="body">oat milk and coffee beans</parameter>\n'
        '</invoke>'
    )
    cleaned, reasoning, calls = q4_serve._extract_reasoning_and_tool_calls(raw, True)
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "save_note"
    args = json.loads(calls[0]["function"]["arguments"])
    assert args["title"] == "Shopping List"
    assert args["body"] == "oat milk and coffee beans"
    assert "<invoke" not in cleaned


def test_brief_thinking_prompt_hint_and_reasoning_budget_fields():
    """Brief-thinking tool prompts add concise <think> instruction and _GenRequest tracks budget."""
    tools = [{"type": "function", "function": {"name": "remind_me", "parameters": {}}}]
    prompt = q4_eng.format_qwen4_messages(
        [{"role": "user", "content": "Remind me at 9am"}],
        enable_thinking=True,
        tools=tools,
        brief_thinking=True,
    )
    assert "Keep your <think> reasoning brief" in prompt
    assert prompt.endswith("<|im_start|>assistant\n<think>\n")

    req = q4_serve._GenRequest(
        req_id="r1",
        priority=0,
        seq_no=1,
        prompt_ids=[1, 2],
        max_new_tokens=256,
        temperature=0.2,
        top_p=0.95,
        stop_strs=[],
        reasoning_budget=160,
        in_think=True,
    )
    assert req.reasoning_budget == 160
    assert req.in_think is True
    assert req.think_tokens == 0
