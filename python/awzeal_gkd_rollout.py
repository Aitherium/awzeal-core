"""
awzeal_gkd_rollout.py — Fast awzeal-d Single-Turn & Multi-Turn On-Policy GKD Rollouts.
======================================================================================

Generates long-horizon (>= 2048-token) single-turn thinking rollouts and multi-turn
deterministic-tool agent rollouts (student's own earlier turns in context) for
on-policy reverse-KL GKD (Aitherium/aitherkvcache#2 & #3).

Key design invariants:
  1. Always stamps `loop_steer: false` + `X-Awzeal-Loop-Steer: 0` when querying
     `awzeal-d` so student rollouts enter the TRUE raw-weight loop basins instead of
     being masked by the runtime steerer.
  2. Fails closed if `awzeal-d` `/health` is unreachable under `rollout_backend=awzeal_d`,
     preventing silent fallback to 375 s/step eager PyTorch generation.
  3. Tokenizes ChatML transcripts with exact assistant-only `loss_mask` (`1` on
     assistant reasoning/tool-call/content tokens, `0` on user and tool output tokens)
     so reverse-KL strictly penalizes student exposure-bias loops.
  4. Ingests `AWZEAL_LOOP_STEER_LOG` harvest JSONL records (written by
     `crates/zeal-server/src/loop_steer.rs::append_harvest_record`) alongside live
     student rollouts.
"""
from __future__ import annotations

import difflib
import hashlib
import http.client
import json
import logging
import math
import os
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")

_THINKING_DISABLED_VALUES: frozenset[str] = frozenset(
    {"", "none", "off", "disabled", "false", "0"}
)
_RETRYABLE_HTTP_STATUS: frozenset[int] = frozenset({429, 500, 502, 503, 504})

# Single-turn constrained thinking prompts covering the same structural triggers
# that induce >1536-token repetition basins in 1.75-bit ternary MoE weights.
THINKING_LOOP_PROMPTS: list[dict[str, str]] = [
    {
        "id": "gkd_no_comma_song",
        "prompt": (
            "Write a song about how to make a peanut butter and jelly sandwich. "
            "Do not use commas in your response."
        ),
    },
    {
        "id": "gkd_french_json_banword",
        "prompt": (
            "Explain in French why it is important to eat healthy foods to heal "
            'the body, without using the word "nourriture". Make sure your entire '
            "response is wrapped in JSON format."
        ),
    },
    {
        "id": "gkd_30_sentences_no_comma",
        "prompt": (
            'What do you think about this statement: "Wizards are more powerful '
            'than sorcerers because they study magic instead of being born with it."? '
            "Your response should contain at least 30 sentences and should not "
            "contain any commas."
        ),
    },
    {
        "id": "gkd_c_book_humor",
        "prompt": (
            "Rewrite the following text so that it is funny to software engineers "
            'using notations from the book "The C Programming Language": '
            "The quick brown fox jumps over the lazy dog while the server waits "
            "for a mutex lock that nobody ever releases."
        ),
    },
    {
        "id": "gkd_20_exchanges_no_x",
        "prompt": (
            "Pretend that you are a fortune teller who has just been arrested and "
            "is being interrogated by the police. Write the interrogation dialogue "
            "with at least 20 exchanges and do not use the letter 'x'."
        ),
    },
    {
        "id": "gkd_no_letter_e_manual",
        "prompt": (
            "Write a 12-step troubleshooting guide for a noisy laptop cooling fan "
            "without using the letter 'e' anywhere in your final answer."
        ),
    },
    {
        "id": "gkd_exact_word_haiku_chain",
        "prompt": (
            "Write 10 numbered haikus about distributed consensus algorithms. "
            "Do not use commas or semicolons anywhere in your response."
        ),
    },
    {
        "id": "gkd_json_checklist_ban",
        "prompt": (
            "Produce a JSON object listing 8 database migration safety checks "
            'without using the words "backup" or "rollback" anywhere.'
        ),
    },
]

_SIEVE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "sieve_primes",
        "description": (
            "Deterministic Sieve of Eratosthenes returning prime_count, largest_prime, "
            "tail_5, and hundredth_prime up to integer `limit` (2..20000)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "description": "Upper bound integer."}
            },
            "required": ["limit"],
        },
    },
}

_PROBE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "probe_metric",
        "description": (
            "Deterministically test integer `x` in [1, 1000] and return PASS/FAIL "
            "against a hidden threshold."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "Candidate integer in [1, 1000]."}
            },
            "required": ["x"],
        },
    },
}

_LEDGER_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "eval_poly",
        "description": (
            "Deterministically evaluate f(n) = n*n - 37*n + 340 for integer `n` "
            "so you can locate the integer minimizer."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "n": {"type": "integer", "description": "Candidate integer n."}
            },
            "required": ["n"],
        },
    },
}

MULTI_TURN_AGENT_TASKS: list[dict[str, Any]] = [
    {
        "id": "gkd_agent_primes_cn",
        "prompt": (
            "列出100以你的素数。"
            "Use the sieve_primes tool to verify the primes before answering."
        ),
        "tools": [_SIEVE_TOOL],
    },
    {
        "id": "gkd_agent_100th_prime",
        "prompt": (
            "Find the exact 100th prime number using the sieve_primes tool. "
            "Start with a guess for `limit` and adjust it based on `prime_count` "
            "until `prime_count` >= 100, then report the 100th prime."
        ),
        "tools": [_SIEVE_TOOL],
    },
    {
        "id": "gkd_agent_threshold_search",
        "prompt": (
            "Use the probe_metric tool to find the smallest integer x in [1, 1000] "
            "where probe_metric(x) returns status='PASS'. Adjust x based on each "
            "result and report the exact threshold."
        ),
        "tools": [_PROBE_TOOL],
    },
    {
        "id": "gkd_agent_poly_minimize",
        "prompt": (
            "Use eval_poly(n) to find the integer n in [0, 50] that minimizes f(n). "
            "Probe different n values using the tool results and report the minimizer."
        ),
        "tools": [_LEDGER_TOOL],
    },
]


def select_gkd_prompts(suite: str) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Return (single_turn_prompts, multi_turn_tasks) for a recipe prompt_suite name."""
    name = (suite or "thinking_and_agent_turn_loops").strip().lower()
    if name in ("thinking_loop_regression", "thinking_only", "single_turn"):
        return list(THINKING_LOOP_PROMPTS), []
    if name in ("agent_turn_loops", "cross_turn", "multi_turn_only"):
        return [], list(MULTI_TURN_AGENT_TASKS)
    return list(THINKING_LOOP_PROMPTS), list(MULTI_TURN_AGENT_TASKS)


def _sieve_primes(limit: int) -> dict[str, Any]:
    n = max(0, min(int(limit), 20000))
    if n < 2:
        return {
            "limit": n,
            "prime_count": 0,
            "largest_prime": None,
            "tail_5": [],
            "hundredth_prime": None,
        }
    is_prime = bytearray(b"\x01") * (n + 1)
    is_prime[0] = 0
    is_prime[1] = 0
    p = 2
    while p * p <= n:
        if is_prime[p]:
            is_prime[p * p : n + 1 : p] = bytearray(len(range(p * p, n + 1, p)))
        p += 1
    primes = [idx for idx, flag in enumerate(is_prime) if flag]
    return {
        "limit": n,
        "prime_count": len(primes),
        "largest_prime": primes[-1] if primes else None,
        "tail_5": primes[-5:],
        "hundredth_prime": primes[99] if len(primes) >= 100 else None,
    }


def execute_gkd_tool(name: str, arguments: Any) -> dict[str, Any]:
    """Execute one deterministic in-process tool during multi-turn GKD rollouts."""
    args: dict[str, Any] = {}
    if isinstance(arguments, Mapping):
        args = dict(arguments)
    elif isinstance(arguments, str) and arguments.strip():
        try:
            parsed = json.loads(arguments)
            if isinstance(parsed, Mapping):
                args = dict(parsed)
        except json.JSONDecodeError:
            return {"error": f"invalid_json_arguments: {arguments[:120]}"}

    if name == "sieve_primes":
        if "limit" not in args:
            return {"error": "missing limit"}
        try:
            return _sieve_primes(int(args["limit"]))
        except (TypeError, ValueError):
            return {"error": f"invalid limit: {args.get('limit')!r}"}

    if name == "probe_metric":
        if "x" not in args:
            return {"error": "missing x"}
        try:
            val = int(args["x"])
        except (TypeError, ValueError):
            return {"error": f"invalid x: {args.get('x')!r}"}
        passed = val >= 613
        return {
            "x": val,
            "status": "PASS" if passed else "FAIL",
            "hint": "pass_or_above" if passed else "too_low",
        }

    if name == "eval_poly":
        if "n" not in args:
            return {"error": "missing n"}
        try:
            n = int(args["n"])
        except (TypeError, ValueError):
            return {"error": f"invalid n: {args.get('n')!r}"}
        return {"n": n, "value": n * n - 37 * n + 340}

    return {"error": f"unknown_tool: {name}"}


def _norm_sim(a: str, b: str, max_chars: int = 4000) -> float:
    na = " ".join((a or "").split())[:max_chars]
    nb = " ".join((b or "").split())[:max_chars]
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def _canon_tc(tc: Mapping[str, Any]) -> str:
    fn = tc.get("function")
    if isinstance(fn, Mapping):
        name = str(fn.get("name") or "").strip()
        raw_args = fn.get("arguments", "")
    else:
        name = str(tc.get("name") or "").strip()
        raw_args = tc.get("arguments", "")
    if not name:
        return ""
    if isinstance(raw_args, Mapping):
        a_str = json.dumps(raw_args, sort_keys=True, separators=(",", ":"))
    elif isinstance(raw_args, str):
        try:
            a_str = json.dumps(json.loads(raw_args), sort_keys=True, separators=(",", ":"))
        except json.JSONDecodeError:
            a_str = " ".join(raw_args.split())
    else:
        a_str = str(raw_args)
    return f"{name}:{a_str}"


def turns_have_cross_turn_loop(
    assistant_turns: Sequence[Mapping[str, Any]],
    *,
    lookback: int = 3,
    threshold: float = 0.90,
) -> bool:
    """Quick cross-turn loop detector so multi-turn rollouts can stop right after capturing a loop."""
    if len(assistant_turns) < 2:
        return False
    cur = assistant_turns[-1]
    rc_cur = " ".join(str(cur.get("reasoning_content") or "").split())
    tcs_cur = [_canon_tc(tc) for tc in (cur.get("tool_calls") or []) if isinstance(tc, Mapping)]
    tcs_cur = [c for c in tcs_cur if c]
    start = max(0, len(assistant_turns) - 1 - max(1, lookback))
    for prev in assistant_turns[start:-1]:
        rc_prev = " ".join(str(prev.get("reasoning_content") or "").split())
        if len(rc_cur) >= 40 and len(rc_prev) >= 40 and _norm_sim(rc_cur, rc_prev) >= threshold:
            return True
        tcs_prev = [
            _canon_tc(tc) for tc in (prev.get("tool_calls") or []) if isinstance(tc, Mapping)
        ]
        for ca in tcs_cur:
            if ca and ca in tcs_prev:
                return True
    return False


def _extract_content_text(content: Any) -> str:
    """Extract plain text from OpenAI string or multimodal list content."""
    if content is None:
        return ""
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping):
                parts.append(str(item.get("text") or ""))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content)


def format_tools_system_block(tools: Sequence[Mapping[str, Any]] | None) -> str:
    """Render the Qwen4 `# Tools` system block matching `tokenizer.rs::format_qwen4_messages`."""
    if not tools:
        return ""
    tool_lines = "\n".join(
        json.dumps(dict(t) if isinstance(t, Mapping) else t, ensure_ascii=False, sort_keys=True)
        for t in tools
    )
    return (
        "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        f"<tools>\n{tool_lines}\n</tools>\n\n"
        "For each function call, return a json object with function name and arguments within "
        "<tool_call></tool_call> XML tags:\n"
        '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
    )


def format_assistant_turn_text(
    reasoning_content: str,
    content: str,
    tool_calls: Sequence[Mapping[str, Any]] | None = None,
    *,
    truncated: bool = False,
) -> str:
    """Render one assistant turn into ChatML body matching Qwen4/AitherZeal format.

    Matches `zeal-ffi/src/tokenizer.rs::format_qwen4_messages` byte-for-byte on normal turns.
    When `truncated=True` and the turn was cut off mid-`<think>` (non-empty `reasoning_content`
    with empty `content` and no `tool_calls`), omits the synthetic `</think>` closing tag.
    """
    tc_blocks: list[str] = []
    for tc in tool_calls or []:
        if not isinstance(tc, Mapping):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
        t_name = str(fn.get("name") or "").strip()
        if not t_name:
            continue
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, Mapping):
            args_obj: Any = dict(raw_args)
        elif isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args)
            except json.JSONDecodeError:
                args_obj = raw_args
        else:
            args_obj = raw_args
        name_json = json.dumps(t_name, ensure_ascii=False)
        args_json = json.dumps(args_obj, ensure_ascii=False, sort_keys=True)
        tc_blocks.append(
            f'<tool_call>\n{{"name": {name_json}, "arguments": {args_json}}}\n</tool_call>'
        )

    body = _extract_content_text(content)
    if tc_blocks:
        joined = "\n".join(tc_blocks)
        body = f"{body}\n{joined}".strip() if body.strip() else joined

    rc = (reasoning_content or "").strip()
    if rc and not body.lstrip().lower().startswith("<think>"):
        if not body.strip():
            if truncated:
                return f"<think>\n{rc}"
            return f"<think>\n{rc}\n</think>"
        trimmed_body = body.lstrip("\r\n")
        return f"<think>\n{rc}\n</think>\n{trimmed_body}"
    return body


def _truncate_prefix_preserving(
    ids: list[int],
    mask: list[int],
    *,
    prefix_end: int,
    max_seq_len: int,
) -> tuple[list[int], list[int]]:
    """Truncate `(ids, mask)` to `max_seq_len` while preserving `[system + # Tools + user]` prefix."""
    if max_seq_len <= 0:
        return [], []
    if len(ids) <= max_seq_len:
        return ids, mask

    # Trim trailing unsupervised tokens (e.g. final '\n' after '<|im_end|>' or trailing tool/user turn)
    # when truncation is required: in causal LM loss, tokens strictly after the rightmost mask==1 token
    # carry zero loss and cannot be attended to by any supervised token.
    last_asst = -1
    for idx in range(len(mask) - 1, -1, -1):
        if mask[idx]:
            last_asst = idx
            break
    if last_asst >= 0:
        work_ids = ids[: last_asst + 1]
        work_mask = mask[: last_asst + 1]
    else:
        work_ids = ids
        work_mask = mask

    if len(work_ids) <= max_seq_len:
        return work_ids, work_mask

    p_end = max(0, min(int(prefix_end), last_asst if last_asst >= 0 else len(work_ids)))
    rem_len = len(work_ids) - p_end
    if rem_len <= 0:
        return work_ids[:max_seq_len], work_mask[:max_seq_len]
    if p_end < max_seq_len:
        min_tail = min(rem_len, max(1, (max_seq_len + 3) // 4))
        keep_prefix = min(p_end, max_seq_len - min_tail)
    else:
        keep_prefix = max_seq_len // 4
    tail_budget = max_seq_len - keep_prefix
    out_ids = work_ids[:keep_prefix] + (work_ids[-tail_budget:] if tail_budget > 0 else [])
    out_mask = work_mask[:keep_prefix] + (work_mask[-tail_budget:] if tail_budget > 0 else [])
    if sum(out_mask[1:]) == 0 and sum(work_mask[-max_seq_len:][1:]) > 0:
        return work_ids[-max_seq_len:], work_mask[-max_seq_len:]
    return out_ids, out_mask


def tokenize_messages_with_assistant_mask(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    finish_reasons: Sequence[str] | None = None,
    max_seq_len: int = 4096,
) -> tuple[list[int], list[int]]:
    """Tokenize a multi-turn transcript and return `(input_ids, loss_mask)` of equal length.

    Matches `zeal-ffi/src/tokenizer.rs::format_qwen4_messages` byte-for-byte:
      - Injects `# Tools` / `<tools>...</tools>` into the first system message (or prepends
        a default system turn if none exists).
      - Formats `role == "tool"` as `<|im_start|>user\\n<tool_response>\\n...\\n</tool_response><|im_end|>\\n`.
      - Sets `loss_mask == 1` ONLY on genuinely generated assistant body tokens and `<|im_end|>`
        for completed turns (`0` on trailing `\\n` and `0` on synthetic closures when
        `finish_reason == "length"`).
      - Applies prefix-preserving truncation so `[system + # Tools + leading user prompt]`
        stays intact alongside the rightmost assistant tail.
    """
    ids: list[int] = []
    mask: list[int] = []

    def _append(text: str, mask_val: int) -> None:
        if not text:
            return
        toks = list(tokenizer.encode(text, add_special_tokens=False))
        ids.extend(toks)
        mask.extend([mask_val] * len(toks))

    sys_tool_block = format_tools_system_block(tools)
    has_system = any(
        (str(m.get("role") or "user").strip() or "user") == "system" for m in messages
    )
    injected_tools = False
    if sys_tool_block and not has_system:
        _append(
            f"<|im_start|>system\nYou are a helpful assistant.{sys_tool_block}<|im_end|>\n",
            0,
        )
        injected_tools = True

    prefix_end: int | None = None
    asst_idx = 0
    total_msgs = len(messages)

    for msg_idx, msg in enumerate(messages):
        is_last_msg = msg_idx == total_msgs - 1
        role = str(msg.get("role") or "user").strip() or "user"

        if role == "tool":
            tool_text = _extract_content_text(msg.get("content"))
            _append(
                f"<|im_start|>user\n<tool_response>\n{tool_text}\n</tool_response><|im_end|>\n",
                0,
            )
            continue

        if role != "assistant":
            content = _extract_content_text(msg.get("content"))
            if role == "system" and sys_tool_block and not injected_tools:
                content = f"{content}{sys_tool_block}"
                injected_tools = True
            _append(f"<|im_start|>{role}\n{content}<|im_end|>\n", 0)
            continue

        if prefix_end is None:
            prefix_end = len(ids)

        if finish_reasons is not None and asst_idx < len(finish_reasons):
            fr = str(finish_reasons[asst_idx] or "").strip().lower()
        else:
            fr = str(msg.get("finish_reason") or "").strip().lower()
        asst_idx += 1
        is_truncated = fr == "length"

        _append("<|im_start|>assistant\n", 0)

        rc = str(msg.get("reasoning_content") or "")
        ct = _extract_content_text(msg.get("content"))
        raw_tcs = msg.get("tool_calls")
        tcs: Sequence[Mapping[str, Any]] | None = (
            raw_tcs
            if isinstance(raw_tcs, Sequence) and not isinstance(raw_tcs, (str, bytes))
            else None
        )
        body = format_assistant_turn_text(rc, ct, tcs, truncated=is_truncated)
        _append(body, 1)

        if not is_truncated:
            _append("<|im_end|>", 1)
            _append("\n", 0)
        elif not is_last_msg:
            if body.startswith("<think>\n") and "</think>" not in body:
                _append("\n</think><|im_end|>\n", 0)
            else:
                _append("<|im_end|>\n", 0)

    if prefix_end is None:
        prefix_end = len(ids)
    return _truncate_prefix_preserving(ids, mask, prefix_end=prefix_end, max_seq_len=max_seq_len)


def _norm_ws_lower(text: Any) -> str:
    return " ".join(str(text or "").split()).lower()


def _sha256_hex(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _harvest_messages_content_key(messages: Sequence[Mapping[str, Any]]) -> str:
    canon = []
    for m in messages:
        if not isinstance(m, Mapping):
            continue
        tcs_raw = m.get("tool_calls") or []
        tcs = [
            _canon_tc(tc)
            for tc in tcs_raw
            if isinstance(tc, Mapping)
        ]
        canon.append(
            [
                _norm_ws_lower(m.get("role") or "user"),
                _norm_ws_lower(m.get("reasoning_content")),
                _norm_ws_lower(_extract_content_text(m.get("content"))),
                [c for c in tcs if c],
            ]
        )
    return _sha256_hex(json.dumps(["messages", canon], ensure_ascii=False, separators=(",", ":")))


def load_loop_steer_harvest_with_stats(
    path: Path,
    *,
    max_records: int = 128,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Stream full `AWZEAL_LOOP_STEER_LOG` JSONL, deduplicate newest-wins, and prioritize tiers.

    Priority tiers:
      - Tier 2 (`harvest_messages`): full multi-turn `messages` trajectories
      - Tier 1 (`harvest_pair`): `prompt` + `completion`/`reasoning_content` pairs
      - Tier 0 (`harvest_span:*`): compact `tail_preview` spans (marked `finish_reasons=["length"]`)

    Deduplicates by both `req_id` (when present) and normalized content/preview key, always keeping
    the highest-tier newest record `(tier, ts_ms, seq_idx)`.
    """
    stats = {"raw_rows": 0, "valid_rows": 0, "dedup_dropped": 0}
    limit = max(0, int(max_records))
    if limit == 0 or not path or not path.exists():
        return [], stats

    cap = max(limit * 16, 4096)
    by_req: OrderedDict[str, dict[str, Any]] = OrderedDict()
    by_content: OrderedDict[str, dict[str, Any]] = OrderedDict()

    with open(path, encoding="utf-8", errors="replace") as fh:
        for seq_idx, line in enumerate(fh):
            s = line.strip()
            if not s:
                continue
            stats["raw_rows"] += 1
            try:
                row = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue

            raw_ts = row.get("ts_ms")
            try:
                ts_ms = int(raw_ts) if raw_ts is not None else 0
            except (TypeError, ValueError):
                ts_ms = 0
            req_id = str(row.get("req_id") or "").strip()

            rec: dict[str, Any] | None = None
            tier = -1
            content_key = ""

            if isinstance(row.get("messages"), list) and row["messages"]:
                tier = 2
                msgs = [dict(m) for m in row["messages"] if isinstance(m, Mapping)]
                if not msgs:
                    continue
                content_key = _harvest_messages_content_key(msgs)
                raw_tools = row.get("tools")
                tools_list = (
                    [dict(t) for t in raw_tools if isinstance(t, Mapping)]
                    if isinstance(raw_tools, list)
                    else []
                )
                raw_frs = row.get("finish_reasons")
                frs_list = (
                    [str(x or "") for x in raw_frs]
                    if isinstance(raw_frs, list)
                    else []
                )
                rec = {
                    "source": "harvest_messages",
                    "messages": msgs,
                    "tools": tools_list,
                    "finish_reasons": frs_list,
                    "tier": tier,
                    "ts_ms": ts_ms,
                    "req_id": req_id,
                }
            elif row.get("prompt") and (row.get("completion") or row.get("reasoning_content")):
                tier = 1
                prompt_s = str(row["prompt"])
                rc_s = str(row.get("reasoning_content") or "")
                comp_s = str(row.get("completion") or "")
                content_key = _sha256_hex(
                    json.dumps(
                        ["pair", _norm_ws_lower(prompt_s), _norm_ws_lower(rc_s), _norm_ws_lower(comp_s)],
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
                raw_frs = row.get("finish_reasons")
                frs_list = (
                    [str(x or "") for x in raw_frs]
                    if isinstance(raw_frs, list)
                    else ([str(row["finish_reason"])] if row.get("finish_reason") else [])
                )
                rec = {
                    "source": "harvest_pair",
                    "messages": [
                        {"role": "user", "content": prompt_s},
                        {
                            "role": "assistant",
                            "reasoning_content": rc_s,
                            "content": comp_s,
                        },
                    ],
                    "tools": [],
                    "finish_reasons": frs_list,
                    "tier": tier,
                    "ts_ms": ts_ms,
                    "req_id": req_id,
                }
            elif row.get("tail_preview"):
                preview = str(row["tail_preview"]).strip()
                if len(preview) >= 32:
                    tier = 0
                    in_think = bool(row.get("in_think", False))
                    reason = str(row.get("reason") or "loop")
                    content_key = _sha256_hex(
                        json.dumps(
                            ["span", in_think, _norm_ws_lower(preview)],
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                    )
                    rec = {
                        "source": f"harvest_span:{reason}",
                        "messages": [
                            {
                                "role": "user",
                                "content": (
                                    "Continue cleanly without repeating phrases and finish "
                                    "with a concise final answer."
                                ),
                            },
                            {
                                "role": "assistant",
                                "reasoning_content": preview if in_think else "",
                                "content": "" if in_think else preview,
                            },
                        ],
                        "tools": [],
                        "finish_reasons": ["length"],
                        "tier": tier,
                        "ts_ms": ts_ms,
                        "req_id": req_id,
                    }

            if rec is None:
                continue

            stats["valid_rows"] += 1
            rank = (tier, ts_ms, seq_idx)
            rec["_rank"] = rank
            rec["_ck"] = content_key

            if req_id and req_id in by_req:
                existing_req = by_req[req_id]
                if existing_req["_rank"] >= rank:
                    stats["dedup_dropped"] += 1
                    continue
                old_ck = existing_req["_ck"]
                if by_content.get(old_ck) is existing_req:
                    del by_content[old_ck]
                del by_req[req_id]
                stats["dedup_dropped"] += 1

            if content_key in by_content:
                existing_ck = by_content[content_key]
                if existing_ck["_rank"] >= rank:
                    stats["dedup_dropped"] += 1
                    continue
                old_req = existing_ck.get("req_id") or ""
                if old_req and by_req.get(old_req) is existing_ck:
                    del by_req[old_req]
                del by_content[content_key]
                stats["dedup_dropped"] += 1

            by_content[content_key] = rec
            if req_id:
                by_req[req_id] = rec

            if len(by_content) > cap:
                evict_key = min(by_content, key=lambda k: by_content[k]["_rank"])
                evicted = by_content.pop(evict_key)
                ev_req = evicted.get("req_id") or ""
                if ev_req and by_req.get(ev_req) is evicted:
                    del by_req[ev_req]

    surviving = sorted(by_content.values(), key=lambda r: r["_rank"], reverse=True)
    selected: list[dict[str, Any]] = []
    for item in surviving[:limit]:
        cleaned = {k: v for k, v in item.items() if not k.startswith("_")}
        selected.append(cleaned)
    return selected, stats


def load_loop_steer_harvest(path: Path, *, max_records: int = 128) -> list[dict[str, Any]]:
    """Load deduplicated, tier-prioritized, newest-first harvest records from `AWZEAL_LOOP_STEER_LOG`."""
    records, _ = load_loop_steer_harvest_with_stats(path, max_records=max_records)
    return records


def mix_gkd_trajectories(
    live_items: Sequence[T],
    harvest_items: Sequence[T],
    *,
    total_steps: int,
    max_harvest_share: float = 0.25,
    seed: int = 42,
) -> tuple[list[T], dict[str, Any]]:
    """Deterministically interleave live and harvested GKD items with a bounded harvest cap.

    Clamps `max_harvest_share` to `<= 0.30` so live on-policy rollouts drive >= 70% of GKD
    steps whenever live items exist, and avoids oversampling tiny harvest pools more heavily
    than live rollouts. Uses Bresenham interleaving so early wall-clock stops still see a
    balanced mix.
    """
    n_steps = max(0, int(total_steps))
    share = max(0.0, min(0.30, float(max_harvest_share)))

    if n_steps == 0 or (not live_items and not harvest_items):
        return [], {
            "total": 0,
            "live_slots": 0,
            "harvest_slots": 0,
            "harvest_share": 0.0,
            "live_empty_fallback": False,
        }

    rng = random.Random(seed)

    def _cycle_shuffled(pool: list[T], count: int) -> list[T]:
        out: list[T] = []
        while len(out) < count:
            epoch = list(pool)
            rng.shuffle(epoch)
            out.extend(epoch)
        return out[:count]

    if not harvest_items:
        seq = _cycle_shuffled(list(live_items), n_steps)
        return seq, {
            "total": n_steps,
            "live_slots": n_steps,
            "harvest_slots": 0,
            "harvest_share": 0.0,
            "live_empty_fallback": False,
        }

    if not live_items:
        pool = list(harvest_items[: max(1, n_steps)])
        seq = _cycle_shuffled(pool, n_steps)
        return seq, {
            "total": n_steps,
            "live_slots": 0,
            "harvest_slots": n_steps,
            "harvest_share": 1.0,
            "live_empty_fallback": True,
        }

    raw_target = math.floor(n_steps * share)
    est_live_slots = max(1, n_steps - raw_target)
    live_repeats = max(1, (est_live_slots + len(live_items) - 1) // len(live_items))
    no_oversample_cap = len(harvest_items) * live_repeats
    harvest_slots = min(raw_target, no_oversample_cap)
    live_slots = n_steps - harvest_slots

    live_seq = _cycle_shuffled(list(live_items), live_slots)
    harvest_pool = list(harvest_items[: max(1, harvest_slots)])
    harvest_seq = _cycle_shuffled(harvest_pool, harvest_slots)

    mixed: list[T] = []
    li = 0
    hi = 0
    acc = 0
    for _ in range(n_steps):
        acc += harvest_slots
        if acc >= n_steps and hi < harvest_slots:
            mixed.append(harvest_seq[hi])
            hi += 1
            acc -= n_steps
        elif li < live_slots:
            mixed.append(live_seq[li])
            li += 1
        else:
            mixed.append(harvest_seq[hi])
            hi += 1

    return mixed, {
        "total": n_steps,
        "live_slots": live_slots,
        "harvest_slots": harvest_slots,
        "harvest_share": round(harvest_slots / float(n_steps), 4),
        "live_empty_fallback": False,
    }


def build_chat_template_kwargs(
    reasoning_effort: str | None,
    *,
    enable_thinking: bool | None = None,
) -> dict[str, Any] | None:
    """Build `chat_template_kwargs` ensuring `enable_thinking` is explicitly aligned with `reasoning_effort`."""
    eff = (reasoning_effort or "").strip()
    eff_enabled = bool(eff) and eff.lower() not in _THINKING_DISABLED_VALUES
    if enable_thinking is False:
        return {"enable_thinking": False}
    if enable_thinking is True:
        if eff_enabled:
            return {"enable_thinking": True, "reasoning_effort": eff}
        return {"enable_thinking": True}
    if not eff:
        return None
    if not eff_enabled:
        return {"enable_thinking": False}
    return {"enable_thinking": True, "reasoning_effort": eff}


@dataclass
class RolloutResult:
    """Structured rollout or harvested trajectory preserving tools and per-turn finish_reasons."""

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] = field(default_factory=list)
    finish_reasons: list[str] = field(default_factory=list)
    source: str = "live_single"
    task_id: str = ""
    turns: int = 1
    loop_captured: bool = False


def _normalize_client_base_url(base_url: str) -> str:
    """Normalize client base URL, prepending `http://` when scheme is omitted and stripping `/v1`."""
    raw = str(base_url or "").strip().rstrip("/")
    if not raw:
        return ""
    if "://" not in raw:
        raw = f"http://{raw}"
    parsed = urllib.parse.urlparse(raw)
    if parsed.path.rstrip("/") == "/v1":
        raw = raw[: raw.rfind("/v1")].rstrip("/")
    return raw


class AwzealDRolloutClient:
    """Fast (>100 tok/s) OpenAI-compatible HTTP client for on-policy GKD rollouts via `awzeal-d`."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        timeout: int = 300,
        max_retries: int = 3,
        backoff_base_s: float = 1.0,
        urlopen: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.base_url = _normalize_client_base_url(base_url)
        self.model = model
        self.timeout = timeout
        self.max_retries = max(1, int(max_retries))
        self.backoff_base_s = max(0.0, float(backoff_base_s))
        self._urlopen = urlopen or urllib.request.urlopen
        self._sleep = sleep or time.sleep

    def check_health_detail(
        self,
        *,
        expected_gguf: str | None = None,
        timeout: float | None = None,
    ) -> tuple[bool, dict[str, Any], str]:
        """Query `GET /health` and verify JSON `status == 'ok'` and optional `gguf` basename match."""
        if not self.base_url:
            return False, {}, "ValueError: empty awzeal-d base_url"
        eff_timeout = min(self.timeout, 15) if timeout is None else float(timeout)
        try:
            req = urllib.request.Request(f"{self.base_url}/health", method="GET")
            with self._urlopen(req, timeout=eff_timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
        except (OSError, urllib.error.URLError, http.client.HTTPException, ValueError) as exc:
            return False, {}, f"{type(exc).__name__}: {exc}"
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            return False, {}, f"Invalid /health JSON: {exc}; body={raw[:160]!r}"
        if not isinstance(data, dict):
            return False, {}, f"Unexpected /health JSON type: {type(data).__name__}"
        if data.get("status") != "ok":
            return False, data, f"status={data.get('status')!r} != 'ok'"
        if expected_gguf:
            got_name = Path(str(data.get("gguf") or "")).name
            exp_name = Path(expected_gguf).name
            if got_name != exp_name:
                return (
                    False,
                    data,
                    f"gguf mismatch: serving {data.get('gguf')!r}, expected {exp_name!r}",
                )
        return True, data, "ok"

    def check_health(self) -> tuple[bool, str]:
        if not self.base_url:
            return False, "ValueError: empty awzeal-d base_url"
        try:
            req = urllib.request.Request(f"{self.base_url}/health", method="GET")
            with self._urlopen(req, timeout=min(self.timeout, 15)) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            return True, raw[:200]
        except (OSError, urllib.error.URLError, http.client.HTTPException, ValueError) as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        reasoning_effort: str | None = "high",
        enable_thinking: bool | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "loop_steer": False,
        }
        if top_k > 0:
            payload["top_k"] = int(top_k)
        if tools:
            payload["tools"] = tools
        ctk = build_chat_template_kwargs(reasoning_effort, enable_thinking=enable_thinking)
        if ctk is not None:
            payload["chat_template_kwargs"] = ctk

        req_data = json.dumps(payload).encode("utf-8")
        req_headers = {
            "Content-Type": "application/json",
            "X-Awzeal-Loop-Steer": "0",
        }

        body: dict[str, Any] | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=req_data,
                headers=req_headers,
            )
            try:
                with self._urlopen(req, timeout=self.timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8", errors="replace"))
                break
            except urllib.error.HTTPError as exc:
                if exc.code not in _RETRYABLE_HTTP_STATUS:
                    raise
                if attempt + 1 >= self.max_retries:
                    raise
                delay = self.backoff_base_s * (2**attempt)
                logger.warning(
                    "awzeal-d chat_completion attempt %d/%d failed (HTTPError %d); retrying in %.2fs",
                    attempt + 1,
                    self.max_retries,
                    exc.code,
                    delay,
                )
                if delay > 0:
                    self._sleep(delay)
            except (
                urllib.error.URLError,
                TimeoutError,
                OSError,
                http.client.HTTPException,
            ) as exc:
                if attempt + 1 >= self.max_retries:
                    raise
                delay = self.backoff_base_s * (2**attempt)
                logger.warning(
                    "awzeal-d chat_completion attempt %d/%d failed (%s: %s); retrying in %.2fs",
                    attempt + 1,
                    self.max_retries,
                    type(exc).__name__,
                    exc,
                    delay,
                )
                if delay > 0:
                    self._sleep(delay)

        assert body is not None
        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError("awzeal-d returned 200 with no choices")
        msg = choices[0].get("message") or {}
        return {
            "reasoning_content": msg.get("reasoning_content") or "",
            "content": msg.get("content") or "",
            "tool_calls": msg.get("tool_calls") or [],
            "finish_reason": choices[0].get("finish_reason") or "",
            "usage": body.get("usage") or {},
        }

    def rollout_single_turn_result(
        self,
        prompt: str,
        *,
        task_id: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        reasoning_effort: str | None = "high",
        enable_thinking: bool | None = None,
    ) -> RolloutResult:
        msgs: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        resp = self.chat_completion(
            msgs,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
        )
        msgs.append(
            {
                "role": "assistant",
                "reasoning_content": resp["reasoning_content"],
                "content": resp["content"],
                "tool_calls": resp["tool_calls"],
            }
        )
        return RolloutResult(
            messages=msgs,
            tools=[],
            finish_reasons=[str(resp.get("finish_reason") or "")],
            source="live_single",
            task_id=task_id,
            turns=1,
            loop_captured=False,
        )

    def rollout_single_turn(
        self,
        prompt: str,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        reasoning_effort: str | None = "high",
        enable_thinking: bool | None = None,
    ) -> list[dict[str, Any]]:
        res = self.rollout_single_turn_result(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
        )
        return res.messages

    def rollout_multi_turn_agent(
        self,
        task: Mapping[str, Any],
        *,
        max_turns: int = 6,
        max_tokens_per_turn: int = 768,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        reasoning_effort: str | None = "high",
        enable_thinking: bool | None = None,
        tool_executor: Callable[[str, Any], dict[str, Any]] = execute_gkd_tool,
    ) -> dict[str, Any]:
        """Run up to `max_turns` against deterministic tools keeping student history in context."""
        messages: list[dict[str, Any]] = [{"role": "user", "content": str(task["prompt"])}]
        tools: list[dict[str, Any]] = list(task.get("tools") or [])
        assistant_turns: list[dict[str, Any]] = []
        finish_reasons: list[str] = []
        loop_captured = False

        max_turns_eff = max(1, int(max_turns))
        for turn_num in range(1, max_turns_eff + 1):
            resp = self.chat_completion(
                messages,
                tools=tools,
                max_tokens=max_tokens_per_turn,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                reasoning_effort=reasoning_effort,
                enable_thinking=enable_thinking,
            )
            asst_msg: dict[str, Any] = {
                "role": "assistant",
                "content": resp["content"],
            }
            if resp["reasoning_content"]:
                asst_msg["reasoning_content"] = resp["reasoning_content"]
            if resp["tool_calls"]:
                asst_msg["tool_calls"] = resp["tool_calls"]
            messages.append(asst_msg)
            assistant_turns.append(asst_msg)
            finish_reasons.append(str(resp.get("finish_reason") or ""))

            if turns_have_cross_turn_loop(assistant_turns):
                # Keep the looped turn in `messages` so reverse-KL trains off it, then stop.
                loop_captured = True
                break

            if turn_num >= max_turns_eff:
                break

            tcs = resp["tool_calls"]
            if not tcs:
                break

            for idx, tc in enumerate(tcs):
                if not isinstance(tc, Mapping):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                t_name = str(fn.get("name") or "")
                t_args = fn.get("arguments", "{}")
                t_out = tool_executor(t_name, t_args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(tc.get("id") or f"call_{turn_num}_{idx}"),
                        "name": t_name,
                        "content": json.dumps(t_out, ensure_ascii=False),
                    }
                )

        return {
            "task_id": str(task.get("id") or ""),
            "turns": len(assistant_turns),
            "loop_captured": loop_captured,
            "messages": messages,
            "tools": tools,
            "finish_reasons": finish_reasons,
        }


def collect_single_turn_rollouts(
    client: AwzealDRolloutClient,
    prompts: Sequence[Mapping[str, Any]],
    *,
    max_tokens: int = 2048,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    reasoning_effort: str | None = "high",
    enable_thinking: bool | None = None,
) -> tuple[list[RolloutResult], dict[str, Any]]:
    """Collect single-turn rollouts with per-prompt fault isolation."""
    results: list[RolloutResult] = []
    errors: list[dict[str, str]] = []
    for idx, item in enumerate(prompts):
        prompt_id = str(item.get("id") or f"single_{idx}")
        try:
            res = client.rollout_single_turn_result(
                str(item["prompt"]),
                task_id=prompt_id,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                reasoning_effort=reasoning_effort,
                enable_thinking=enable_thinking,
            )
            results.append(res)
        except (
            OSError,
            urllib.error.URLError,
            http.client.HTTPException,
            RuntimeError,
            ValueError,
            KeyError,
        ) as exc:
            logger.warning(
                "Single-turn GKD rollout failed for %s (%s: %s); skipping prompt.",
                prompt_id,
                type(exc).__name__,
                exc,
            )
            errors.append(
                {
                    "phase": "single_turn",
                    "id": prompt_id,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return results, {
        "single_turn_rollouts": len(results),
        "single_turn_errors": len(errors),
        "errors": errors,
    }


def collect_multi_turn_rollouts(
    client: AwzealDRolloutClient,
    tasks: Sequence[Mapping[str, Any]],
    *,
    max_turns: int = 6,
    max_tokens_per_turn: int = 768,
    temperature: float = 0.6,
    top_p: float = 0.95,
    top_k: int = 20,
    reasoning_effort: str | None = "high",
    enable_thinking: bool | None = None,
    tool_executor: Callable[[str, Any], dict[str, Any]] = execute_gkd_tool,
) -> tuple[list[RolloutResult], dict[str, Any]]:
    """Collect multi-turn deterministic-tool agent rollouts with per-task fault isolation."""
    results: list[RolloutResult] = []
    errors: list[dict[str, str]] = []
    loops_captured = 0
    for idx, task in enumerate(tasks):
        task_id = str(task.get("id") or f"multi_{idx}")
        try:
            raw = client.rollout_multi_turn_agent(
                task,
                max_turns=max_turns,
                max_tokens_per_turn=max_tokens_per_turn,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                reasoning_effort=reasoning_effort,
                enable_thinking=enable_thinking,
                tool_executor=tool_executor,
            )
            results.append(
                RolloutResult(
                    messages=raw["messages"],
                    tools=list(raw.get("tools") or []),
                    finish_reasons=list(raw.get("finish_reasons") or []),
                    source="live_multi",
                    task_id=str(raw.get("task_id") or task_id),
                    turns=int(raw.get("turns") or 1),
                    loop_captured=bool(raw.get("loop_captured", False)),
                )
            )
            if raw.get("loop_captured"):
                loops_captured += 1
        except (
            OSError,
            urllib.error.URLError,
            http.client.HTTPException,
            RuntimeError,
            ValueError,
            KeyError,
        ) as exc:
            logger.warning(
                "Multi-turn GKD rollout failed for %s (%s: %s); skipping task.",
                task_id,
                type(exc).__name__,
                exc,
            )
            errors.append(
                {
                    "phase": "multi_turn",
                    "id": task_id,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return results, {
        "multi_turn_rollouts": len(results),
        "multi_turn_errors": len(errors),
        "multi_turn_loops_captured": loops_captured,
        "errors": errors,
    }


def collect_awzeal_d_rollout_results(
    client: AwzealDRolloutClient,
    *,
    prompt_suite: str = "thinking_and_agent_turn_loops",
    rollout_max_tokens: int = 2048,
    multi_turn_enabled: bool = True,
    max_turns: int = 6,
    harvest_log_path: Path | None = None,
    harvest_max_records: int = 128,
    reasoning_effort: str | None = "high",
    enable_thinking: bool | None = None,
) -> tuple[list[RolloutResult], list[RolloutResult], dict[str, Any]]:
    """Collect structured `(live_results, harvest_results, stats)` preserving tools & finish_reasons."""
    single_prompts, agent_tasks = select_gkd_prompts(prompt_suite)
    live_results: list[RolloutResult] = []
    harvest_results: list[RolloutResult] = []
    all_errors: list[dict[str, str]] = []

    single_res, single_stats = collect_single_turn_rollouts(
        client,
        single_prompts,
        max_tokens=rollout_max_tokens,
        reasoning_effort=reasoning_effort,
        enable_thinking=enable_thinking,
    )
    live_results.extend(single_res)
    all_errors.extend(single_stats["errors"])

    multi_rollouts = 0
    multi_errors = 0
    multi_loops = 0
    if multi_turn_enabled and agent_tasks:
        per_turn_cap = max(384, min(1024, rollout_max_tokens // 2))
        multi_res, multi_stats = collect_multi_turn_rollouts(
            client,
            agent_tasks,
            max_turns=max_turns,
            max_tokens_per_turn=per_turn_cap,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
        )
        live_results.extend(multi_res)
        all_errors.extend(multi_stats["errors"])
        multi_rollouts = multi_stats["multi_turn_rollouts"]
        multi_errors = multi_stats["multi_turn_errors"]
        multi_loops = multi_stats["multi_turn_loops_captured"]

    harvest_raw_rows = 0
    harvest_dedup_dropped = 0
    if harvest_log_path is not None:
        harvested, h_stats = load_loop_steer_harvest_with_stats(
            harvest_log_path,
            max_records=harvest_max_records,
        )
        harvest_raw_rows = h_stats["raw_rows"]
        harvest_dedup_dropped = h_stats["dedup_dropped"]
        for rec in harvested:
            harvest_results.append(
                RolloutResult(
                    messages=rec["messages"],
                    tools=list(rec.get("tools") or []),
                    finish_reasons=list(rec.get("finish_reasons") or []),
                    source=str(rec.get("source") or "harvest"),
                    task_id=str(rec.get("req_id") or ""),
                    turns=sum(1 for m in rec["messages"] if m.get("role") == "assistant") or 1,
                    loop_captured=True,
                )
            )

    stats: dict[str, Any] = {
        "single_turn_rollouts": single_stats["single_turn_rollouts"],
        "single_turn_errors": single_stats["single_turn_errors"],
        "multi_turn_rollouts": multi_rollouts,
        "multi_turn_errors": multi_errors,
        "multi_turn_loops_captured": multi_loops,
        "harvest_records": len(harvest_results),
        "harvest_raw_rows": harvest_raw_rows,
        "harvest_dedup_dropped": harvest_dedup_dropped,
        "errors": all_errors,
    }
    return live_results, harvest_results, stats


def collect_awzeal_d_rollout_transcripts(
    client: AwzealDRolloutClient,
    *,
    prompt_suite: str = "thinking_and_agent_turn_loops",
    rollout_max_tokens: int = 2048,
    multi_turn_enabled: bool = True,
    max_turns: int = 6,
    harvest_log_path: Path | None = None,
    harvest_max_records: int = 128,
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Backwards-compatible wrapper returning flat message transcripts and telemetry stats."""
    live_res, harvest_res, stats = collect_awzeal_d_rollout_results(
        client,
        prompt_suite=prompt_suite,
        rollout_max_tokens=rollout_max_tokens,
        multi_turn_enabled=multi_turn_enabled,
        max_turns=max_turns,
        harvest_log_path=harvest_log_path,
        harvest_max_records=harvest_max_records,
    )
    transcripts = [r.messages for r in live_res] + [r.messages for r in harvest_res]
    return transcripts, stats


def add_gkd_cli_args(ap: Any) -> Any:
    """Register v2.1/v2.2 QAT + fast awzeal-d multi-turn on-policy GKD CLI arguments."""
    ap.add_argument(
        "--scale-mode",
        default="refit",
        choices=("trained", "refit"),
        help="Export learned PTQ1_0 scales directly ('trained') or closed-form MSE refit ('refit')",
    )
    ap.add_argument(
        "--router-dropout",
        type=float,
        default=0.0,
        help="Training-only student dropout on MoE TopKRouter outputs (e.g. 0.08)",
    )
    ap.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Explicitly enable gradient checkpointing (also enabled by default on multi-GPU)",
    )
    ap.add_argument(
        "--cpu-frozen-teacher",
        action="store_true",
        help="Pin frozen teacher expert weights on CPU RAM and stream per layer during no_grad teacher forward",
    )
    ap.add_argument(
        "--teacher-lora-release",
        default="",
        help="Optional teacher LoRA release tag recorded in run metadata",
    )
    ap.add_argument(
        "--isolate-teacher-before-qat",
        action="store_true",
        help="Run a pre-QAT BF16 teacher smoke/isolation check before student QAT begins",
    )
    ap.add_argument(
        "--on-policy-gkd",
        action="store_true",
        help="Run post-QAT on-policy student-rollout reverse-KL GKD phase (aitherkvcache#2/#3)",
    )
    ap.add_argument("--gkd-steps", type=int, default=100, help="Number of on-policy GKD steps")
    ap.add_argument(
        "--gkd-rollout-max-tokens",
        type=int,
        default=2048,
        help="Max tokens per student rollout (>= 2048 to reach >1536-tok loop basins)",
    )
    ap.add_argument(
        "--gkd-kl-mode",
        default="reverse",
        choices=("reverse", "symmetric"),
        help="Distillation KL objective during on-policy GKD phase",
    )
    ap.add_argument(
        "--gkd-prompt-suite",
        default="thinking_and_agent_turn_loops",
        help="Prompt suite: thinking_loop_regression | agent_turn_loops | thinking_and_agent_turn_loops",
    )
    ap.add_argument(
        "--gkd-rollout-backend",
        default="awzeal_d",
        choices=("pytorch", "awzeal_d"),
        help="Student rollout generator: fast native awzeal-d (>100 tok/s) or eager PyTorch",
    )
    ap.add_argument(
        "--gkd-awzeal-url",
        default=os.environ.get("AWZEAL_GKD_URL", "http://127.0.0.1:8126"),
        help="OpenAI-compatible awzeal-d base URL for --gkd-rollout-backend awzeal_d",
    )
    ap.add_argument(
        "--gkd-awzeal-model",
        default=os.environ.get("AWZEAL_GKD_MODEL", "aitherzeal-35b"),
        help="Model ID served by awzeal-d for on-policy student rollouts",
    )
    ap.add_argument(
        "--gkd-awzeal-bin",
        default=os.environ.get("AWZEAL_GKD_BIN", ""),
        help="Path to awzeal-d binary for managed post-QAT sidecar spawn/health-verify/teardown",
    )
    ap.add_argument(
        "--gkd-awzeal-lib",
        default=os.environ.get("AWZEAL_GKD_LIB", ""),
        help="Optional path to libawzeal_qwen4_v2.so (sets --lib, AWZEAL_QWEN4_LIB & LD_LIBRARY_PATH)",
    )
    ap.add_argument(
        "--gkd-awzeal-gpu",
        type=int,
        default=3,
        help="GPU index for managed awzeal-d sidecar (CUDA_VISIBLE_DEVICES)",
    )
    ap.add_argument(
        "--gkd-reserve-minutes",
        type=float,
        default=45.0,
        help="Wall-clock minutes reserved inside --max-minutes for pre-GKD export + GKD + final export",
    )
    ap.add_argument(
        "--gkd-seq-cap",
        type=int,
        default=4096,
        help="Maximum sequence length for prefix-preserving GKD tokenization",
    )
    ap.add_argument(
        "--gkd-grad-accum",
        type=int,
        default=4,
        help="Micro-steps per GKD optimizer step (default 4)",
    )
    ap.add_argument(
        "--gkd-replay-ratio",
        type=float,
        default=0.25,
        help="Fraction (0.0..0.5) of GKD micro-steps allocated to general corpus replay anchor",
    )
    ap.add_argument(
        "--gkd-harvest-max-share",
        type=float,
        default=0.25,
        help="Maximum fraction (<=0.30) of GKD trajectory steps sourced from harvest logs",
    )
    ap.add_argument(
        "--gkd-multi-turn",
        action="store_true",
        help="Include multi-turn deterministic-tool agent rollouts (student's prior turns in context)",
    )
    ap.add_argument(
        "--gkd-max-turns",
        type=int,
        default=6,
        help="Maximum assistant turns per multi-turn GKD agent rollout",
    )
    ap.add_argument(
        "--gkd-harvest-log",
        default="",
        help="Optional AWZEAL_LOOP_STEER_LOG JSONL file to fold into on-policy GKD trajectories",
    )
    ap.add_argument(
        "--gkd-lr-scale",
        type=float,
        default=0.35,
        help="Learning-rate multiplier relative to base QAT LR during GKD phase",
    )
    ap.add_argument(
        "--gkd-live-rollouts-jsonl",
        default="",
        help="Optional pre-collected awzeal-d live RolloutResult JSONL (enables offline --network=none GKD)",
    )
    ap.add_argument(
        "--stop-after-pre-gkd",
        action="store_true",
        help="Export post-QAT pre_gkd_student.gguf and exit cleanly so host awzeal-d can collect GKD rollouts",
    )
    return ap


def save_rollout_results_jsonl(path: Path | str, results: Sequence[RolloutResult]) -> Path:
    """Persist collected `RolloutResult` trajectories atomically as JSONL."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in results:
            rec = {
                "messages": list(r.messages),
                "tools": list(r.tools),
                "finish_reasons": list(r.finish_reasons),
                "source": str(r.source),
                "task_id": str(r.task_id),
                "turns": int(r.turns),
                "loop_captured": bool(r.loop_captured),
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    os.replace(str(tmp), str(dst))
    return dst


def load_rollout_results_jsonl(path: Path | str) -> list[RolloutResult]:
    """Load pre-collected `RolloutResult` trajectories from JSONL."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Pre-collected GKD rollouts JSONL not found: {src}")
    out: list[RolloutResult] = []
    with open(src, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            if not isinstance(rec, Mapping):
                continue
            msgs = rec.get("messages")
            if not isinstance(msgs, list) or not msgs:
                continue
            out.append(
                RolloutResult(
                    messages=list(msgs),
                    tools=list(rec.get("tools") or []),
                    finish_reasons=[str(x) for x in (rec.get("finish_reasons") or [])],
                    source=str(rec.get("source") or "precollected"),
                    task_id=str(rec.get("task_id") or ""),
                    turns=int(rec.get("turns") or 1),
                    loop_captured=bool(rec.get("loop_captured", False)),
                )
            )
    return out


def _cli_main(argv: Sequence[str] | None = None) -> int:
    """Standalone pure-stdlib host CLI to collect raw-weight awzeal-d GKD rollouts."""
    import argparse

    ap = argparse.ArgumentParser(description="Collect raw-weight awzeal-d GKD rollouts to JSONL")
    ap.add_argument("--awzeal-url", required=True, help="Base URL of live awzeal-d (AWZEAL_LOOP_STEER=0)")
    ap.add_argument("--model", default="aitherzeal-35b", help="Served model ID")
    ap.add_argument("--prompt-suite", default="thinking_and_agent_turn_loops")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--multi-turn", action="store_true")
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--stats-json", default="")
    ns = ap.parse_args(argv)

    client = AwzealDRolloutClient(ns.awzeal_url, ns.model, timeout=int(ns.timeout))
    ok, health, detail = client.check_health_detail()
    if not ok:
        raise RuntimeError(
            f"[GKD-COLLECT] awzeal-d health check failed at {ns.awzeal_url}: {detail}"
        )
    print(f"[GKD-COLLECT] awzeal-d healthy: gguf={health.get('gguf')!r}", flush=True)
    live, _harvest, stats = collect_awzeal_d_rollout_results(
        client,
        prompt_suite=str(ns.prompt_suite),
        rollout_max_tokens=int(ns.max_tokens),
        multi_turn_enabled=bool(ns.multi_turn),
        max_turns=int(ns.max_turns),
        harvest_log_path=None,
    )
    if not live:
        raise RuntimeError("[GKD-COLLECT] Collected 0 live rollouts from awzeal-d")
    out_p = save_rollout_results_jsonl(ns.out_jsonl, live)
    stats_doc = {"out_jsonl": str(out_p), "live_count": len(live), **stats}
    if ns.stats_json:
        sp = Path(ns.stats_json)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(stats_doc, indent=2) + "\n", encoding="utf-8")
    print(f"[GKD-COLLECT] Saved {len(live)} rollouts -> {out_p}: {json.dumps(stats)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())


