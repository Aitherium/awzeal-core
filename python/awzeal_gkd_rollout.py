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
import json
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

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


def format_assistant_turn_text(
    reasoning_content: str,
    content: str,
    tool_calls: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    """Render one assistant turn into ChatML body matching Qwen4/AitherZeal format."""
    parts: list[str] = []
    rc = (reasoning_content or "").strip()
    ct = (content or "").strip()
    if rc:
        parts.append(f"<think>\n{rc}\n</think>")
    if ct:
        parts.append(ct)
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
        call_json = json.dumps({"name": t_name, "arguments": args_obj}, ensure_ascii=False)
        parts.append(f"<tool_call>\n{call_json}\n</tool_call>")
    return "\n".join(parts)


def tokenize_messages_with_assistant_mask(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    max_seq_len: int = 2048,
) -> tuple[list[int], list[int]]:
    """Tokenize a multi-turn transcript and return (input_ids, loss_mask) of equal length.

    `loss_mask[i] == 1` ONLY for assistant turn body tokens (reasoning, tool calls, answers);
    `loss_mask[i] == 0` for user prompts, tool outputs, and ChatML role headers.
    """
    ids: list[int] = []
    mask: list[int] = []

    for msg in messages:
        role = str(msg.get("role") or "user").strip()
        header = f"<|im_start|>{role}\n"
        h_ids = list(tokenizer.encode(header, add_special_tokens=False))
        ids.extend(h_ids)
        mask.extend([0] * len(h_ids))

        if role == "assistant":
            body = format_assistant_turn_text(
                str(msg.get("reasoning_content") or ""),
                str(msg.get("content") or ""),
                msg.get("tool_calls") if isinstance(msg.get("tool_calls"), Sequence) else None,
            )
            b_ids = list(tokenizer.encode(body, add_special_tokens=False))
            ids.extend(b_ids)
            mask.extend([1] * len(b_ids))
        else:
            body = str(msg.get("content") or "")
            b_ids = list(tokenizer.encode(body, add_special_tokens=False))
            ids.extend(b_ids)
            mask.extend([0] * len(b_ids))

        trailer = "<|im_end|>\n"
        t_ids = list(tokenizer.encode(trailer, add_special_tokens=False))
        ids.extend(t_ids)
        mask.extend([1 if role == "assistant" else 0] * len(t_ids))

    if len(ids) > max_seq_len:
        # Keep the tail so long-horizon >1536-token loop basins and late agent turns remain in window!
        ids = ids[-max_seq_len:]
        mask = mask[-max_seq_len:]
    return ids, mask


def load_loop_steer_harvest(path: Path, *, max_records: int = 128) -> list[dict[str, Any]]:
    """Load harvested trajectories / steered spans from `AWZEAL_LOOP_STEER_LOG` JSONL.

    Supports both:
      - Full message/prompt+completion rows (`messages`, or `prompt` + `completion`/`text`)
      - Compact `loop_steer.rs::append_harvest_record` spans (`tail_preview`, `in_think`, `reason`)
    """
    if not path or not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict):
                continue
            if isinstance(row.get("messages"), list) and row["messages"]:
                out.append({"source": "harvest_messages", "messages": row["messages"]})
            elif row.get("prompt") and (row.get("completion") or row.get("reasoning_content")):
                out.append(
                    {
                        "source": "harvest_pair",
                        "messages": [
                            {"role": "user", "content": str(row["prompt"])},
                            {
                                "role": "assistant",
                                "reasoning_content": str(row.get("reasoning_content") or ""),
                                "content": str(row.get("completion") or ""),
                            },
                        ],
                    }
                )
            elif row.get("tail_preview"):
                preview = str(row["tail_preview"]).strip()
                if len(preview) >= 32:
                    in_think = bool(row.get("in_think", False))
                    reason = str(row.get("reason") or "loop")
                    out.append(
                        {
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
                        }
                    )
            if len(out) >= max_records:
                break
    return out


class AwzealDRolloutClient:
    """Fast (>100 tok/s) OpenAI-compatible HTTP client for on-policy GKD rollouts via `awzeal-d`."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        timeout: int = 300,
        urlopen: Callable[..., Any] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._urlopen = urlopen or urllib.request.urlopen

    def check_health(self) -> tuple[bool, str]:
        req = urllib.request.Request(f"{self.base_url}/health", method="GET")
        try:
            with self._urlopen(req, timeout=min(self.timeout, 15)) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            return True, raw[:200]
        except (OSError, urllib.error.URLError, ValueError) as exc:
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
        reasoning_effort: str = "high",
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
        if reasoning_effort:
            payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}

        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "X-Awzeal-Loop-Steer": "0",
            },
        )
        with self._urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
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

    def rollout_single_turn(
        self,
        prompt: str,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        reasoning_effort: str = "high",
    ) -> list[dict[str, Any]]:
        msgs: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        resp = self.chat_completion(
            msgs,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            reasoning_effort=reasoning_effort,
        )
        msgs.append(
            {
                "role": "assistant",
                "reasoning_content": resp["reasoning_content"],
                "content": resp["content"],
                "tool_calls": resp["tool_calls"],
            }
        )
        return msgs

    def rollout_multi_turn_agent(
        self,
        task: Mapping[str, Any],
        *,
        max_turns: int = 6,
        max_tokens_per_turn: int = 768,
        temperature: float = 0.6,
        top_p: float = 0.95,
        top_k: int = 20,
        reasoning_effort: str = "high",
        tool_executor: Callable[[str, Any], dict[str, Any]] = execute_gkd_tool,
    ) -> dict[str, Any]:
        """Run up to `max_turns` against deterministic tools keeping student history in context."""
        messages: list[dict[str, Any]] = [{"role": "user", "content": str(task["prompt"])}]
        tools: list[dict[str, Any]] = list(task.get("tools") or [])
        assistant_turns: list[dict[str, Any]] = []
        loop_captured = False

        for turn_num in range(1, max(1, int(max_turns)) + 1):
            resp = self.chat_completion(
                messages,
                tools=tools,
                max_tokens=max_tokens_per_turn,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                reasoning_effort=reasoning_effort,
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

            if turns_have_cross_turn_loop(assistant_turns):
                # Keep the looped turn in `messages` so reverse-KL trains off it, then stop.
                loop_captured = True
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
        }


def collect_awzeal_d_rollout_transcripts(
    client: AwzealDRolloutClient,
    *,
    prompt_suite: str = "thinking_and_agent_turn_loops",
    rollout_max_tokens: int = 2048,
    multi_turn_enabled: bool = True,
    max_turns: int = 6,
    harvest_log_path: Path | None = None,
) -> tuple[list[list[dict[str, Any]]], dict[str, Any]]:
    """Collect single-turn long-horizon, multi-turn agent, and harvested trajectories."""
    single_prompts, agent_tasks = select_gkd_prompts(prompt_suite)
    transcripts: list[list[dict[str, Any]]] = []
    stats = {
        "single_turn_rollouts": 0,
        "multi_turn_rollouts": 0,
        "multi_turn_loops_captured": 0,
        "harvest_records": 0,
    }

    for item in single_prompts:
        msgs = client.rollout_single_turn(
            item["prompt"],
            max_tokens=rollout_max_tokens,
        )
        transcripts.append(msgs)
        stats["single_turn_rollouts"] += 1

    if multi_turn_enabled:
        per_turn_cap = max(384, min(1024, rollout_max_tokens // 2))
        for task in agent_tasks:
            res = client.rollout_multi_turn_agent(
                task,
                max_turns=max_turns,
                max_tokens_per_turn=per_turn_cap,
            )
            transcripts.append(res["messages"])
            stats["multi_turn_rollouts"] += 1
            if res["loop_captured"]:
                stats["multi_turn_loops_captured"] += 1

    if harvest_log_path is not None:
        harvested = load_loop_steer_harvest(harvest_log_path)
        for rec in harvested:
            transcripts.append(rec["messages"])
            stats["harvest_records"] += 1

    return transcripts, stats


def add_gkd_cli_args(ap: Any) -> Any:
    """Register v2.1/v2.2 QAT + fast awzeal-d multi-turn on-policy GKD CLI arguments."""
    import os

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
        help="Training-only dropout on MoE router gate logits (e.g. 0.08)",
    )
    ap.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Explicitly enable gradient checkpointing (also enabled by default on multi-GPU)",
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
    return ap

