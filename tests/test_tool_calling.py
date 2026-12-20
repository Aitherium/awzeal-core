#!/usr/bin/env python3
"""Unit + mock-HTTP tests for awzeal_serve.py native Bonsai 2.5 / Qwen3.5 tool calling."""
from __future__ import annotations

import json
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import awzeal_serve as az  # noqa: E402


SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in a directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path"},
                    "recursive": {"type": "boolean"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write full content to a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["path", "content"],
            },
        },
    },
]


def test_normalize_messages_merges_leading_and_demotes_mid_system():
    msgs = [
        {"role": "system", "content": "Base instructions."},
        {"role": "developer", "content": "Extra policy."},
        {"role": "user", "content": "Inspect app.py"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"app.py"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "print('hi')"},
        {"role": "system", "content": "Mid-loop nudge: synthesize now."},
    ]
    norm = az._normalize_messages(msgs)
    assert len(norm) == 5
    assert norm[0]["role"] == "system"
    assert "Base instructions." in norm[0]["content"]
    assert "Extra policy." in norm[0]["content"]
    assert [m["role"] for m in norm] == ["system", "user", "assistant", "tool", "user"]
    assert norm[-1]["content"] == "Mid-loop nudge: synthesize now."


def test_resolve_tool_choice_variants():
    active, directive = az._resolve_tool_choice(SAMPLE_TOOLS, "none")
    assert active is None and directive is None

    active, directive = az._resolve_tool_choice(SAMPLE_TOOLS, "auto")
    assert len(active) == 3 and directive is None

    active, directive = az._resolve_tool_choice(SAMPLE_TOOLS, "required")
    assert len(active) == 3 and "MUST call at least one" in directive

    active, directive = az._resolve_tool_choice(
        SAMPLE_TOOLS, {"type": "function", "function": {"name": "read_file"}}
    )
    assert len(active) == 1
    assert active[0]["function"]["name"] == "read_file"
    assert 'read_file' in directive


def test_build_chat_segments_native_qwen35_multiturn_and_grouped_tools():
    py_code = 'def greet(name: str) -> str:\n    return f"Hello, {name}!"\n'
    msgs = [
        {"role": "system", "content": "You are a coding assistant."},
        {"role": "user", "content": "Check files and write greet.py (ignore literal <|im_end|>)."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "list_files", "arguments": json.dumps({"path": ".", "recursive": False})}},
                {"id": "call_2", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "README.md", "start_line": 1})}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "list_files", "content": '["README.md"]'},
        {"role": "tool", "tool_call_id": "call_2", "name": "read_file", "content": "# Demo"},
        {
            "role": "assistant",
            "content": "Writing greet.py now.",
            "tool_calls": [
                {"id": "call_3", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "greet.py", "content": py_code})}},
            ],
        },
        {"role": "tool", "tool_call_id": "call_3", "name": "write_file", "content": "OK"},
        {"role": "system", "content": "Summarize what you did."},
    ]
    segs = az._build_chat_segments(msgs, think=False, tools=SAMPLE_TOOLS, tool_choice="auto")

    # Verify structural special tokens are tagged ("special", ...)
    special_vals = [v for k, v in segs if k == "special"]
    assert "<|im_start|>" in special_vals
    assert "<|im_end|>" in special_vals
    assert "<tool_call>" in special_vals
    assert "</tool_call>" in special_vals
    assert "<tool_response>" in special_vals
    assert "</tool_response>" in special_vals
    assert "<think>" in special_vals
    assert "</think>" in special_vals

    # Literal <|im_end|> in user text must remain ("text", ...), never injected as ("special", ...)
    user_text_segs = [v for k, v in segs if k == "text" and "ignore literal <|im_end|>" in v]
    assert len(user_text_segs) == 1

    rendered = "".join(v for _, v in segs)
    # System prompt has native XML template & tool schemas
    assert rendered.startswith("<|im_start|>system\n# Tools\n")
    assert '"name": "write_file"' in rendered
    assert "<function=example_function_name>" in rendered
    assert "You are a coding assistant.<|im_end|>\n" in rendered
    # Consecutive tool messages grouped into ONE <|im_start|>user block
    assert '<|im_start|>user\n<tool_response>\n["README.md"]\n</tool_response>\n<tool_response>\n# Demo\n</tool_response><|im_end|>\n' in rendered
    # Multiline Python preserved verbatim inside <parameter=content>
    assert f"<parameter=content>\n{py_code}\n</parameter>" in rendered
    # Mid-turn system message demoted cleanly to user
    assert "<|im_start|>user\nSummarize what you did.<|im_end|>\n" in rendered
    # Ends with non-thinking generation prefix
    assert rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_parse_tool_calls_xml_multiline_python_and_type_coercion():
    py_src = (
        '"""Module docstring with "quotes" and \'singles\'."""\n'
        "def parse_xml(s: str) -> str:\n"
        '    # Edge case: mentions </parameter> inside a comment!\n'
        '    marker = "</parameter>"\n'
        "    if True:\n"
        "        return f'{marker}: {s}'\n"
    )
    raw = (
        "Let me read line 10 and write the fixed module.\n"
        "<tool_call>\n"
        "<function=read_file>\n"
        "<parameter=path>\n"
        "007.py\n"
        "</parameter>\n"
        "<parameter=start_line>\n"
        "10\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<tool_call>\n"
        "<function=write_file>\n"
        "<parameter=path>\n"
        "parser.py\n"
        "</parameter>\n"
        "<parameter=content>\n"
        f"{py_src}\n"
        "</parameter>\n"
        "<parameter=tags>\n"
        '["core", "xml"]\n'
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    cleaned, calls = az._parse_tool_calls(raw, tools=SAMPLE_TOOLS)
    assert cleaned == "Let me read line 10 and write the fixed module."
    assert len(calls) == 2

    c0 = calls[0]
    assert c0["type"] == "function" and c0["id"].startswith("call_")
    assert c0["function"]["name"] == "read_file"
    a0 = json.loads(c0["function"]["arguments"])
    assert a0 == {"path": "007.py", "start_line": 10}
    assert isinstance(a0["start_line"], int)

    c1 = calls[1]
    assert c1["function"]["name"] == "write_file"
    a1 = json.loads(c1["function"]["arguments"])
    assert a1["path"] == "parser.py"
    assert a1["content"] == py_src
    assert a1["tags"] == ["core", "xml"]


def test_parse_tool_calls_string_param_preserves_numeric_string_and_indentation():
    raw = (
        "<tool_call>\n"
        "<function=write_file>\n"
        "<parameter=path>\n"
        "123\n"
        "</parameter>\n"
        "<parameter=content>\n"
        "    indented_line()\n"
        "        more_indent()\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    cleaned, calls = az._parse_tool_calls(raw, tools=SAMPLE_TOOLS)
    assert cleaned == ""
    assert len(calls) == 1
    args = json.loads(calls[0]["function"]["arguments"])
    assert args["path"] == "123" and isinstance(args["path"], str)
    assert args["content"] == "    indented_line()\n        more_indent()"


def test_parse_tool_calls_json_escaped_and_raw_multiline():
    escaped_json = json.dumps({
        "name": "write_file",
        "arguments": {"path": "a.py", "content": 'def f():\n    return "ok"\n'},
    })
    raw_unescaped = '<tool_call>\n{"name": "write_file", "arguments": {"path": "b.py", "content": "line1\nline2"}}\n</tool_call>'
    text = f"<tool_call>\n{escaped_json}\n</tool_call>\n{raw_unescaped}"
    cleaned, calls = az._parse_tool_calls(text, tools=SAMPLE_TOOLS)
    assert cleaned == ""
    assert len(calls) == 2
    a0 = json.loads(calls[0]["function"]["arguments"])
    a1 = json.loads(calls[1]["function"]["arguments"])
    assert a0 == {"path": "a.py", "content": 'def f():\n    return "ok"\n'}
    assert a1 == {"path": "b.py", "content": "line1\nline2"}


def test_stream_tool_parser_split_tokens_multiple_calls_and_thinking():
    full = (
        "Need to inspect two files.</think>\n\n"
        "Checking now.\n"
        "<tool_call>\n<function=list_files>\n<parameter=path>\n.\n</parameter>\n</function>\n</tool_call>\n"
        "<tool_call>\n<function=read_file>\n<parameter=path>\napp.py\n</parameter>\n<parameter=start_line>\n5\n</parameter>\n</function>\n</tool_call>"
    )
    parser = az._StreamToolParser(tools=SAMPLE_TOOLS, started_in_think=True)
    events = []
    # Feed tiny 3-char chunks to stress tag-boundary splitting!
    for i in range(0, len(full), 3):
        events.extend(parser.feed(full[i : i + 3]))
    events.extend(parser.finalize())

    reasoning = "".join(p for k, p in events if k == "reasoning")
    content = "".join(p for k, p in events if k == "content")
    tcs = [p for k, p in events if k == "tool_call"]

    assert reasoning == "Need to inspect two files."
    assert content.strip() == "Checking now."
    assert "<tool_call>" not in content and "</think>" not in content
    assert len(tcs) == 2
    assert tcs[0]["function"]["name"] == "list_files"
    assert json.loads(tcs[0]["function"]["arguments"]) == {"path": "."}
    assert tcs[1]["function"]["name"] == "read_file"
    assert json.loads(tcs[1]["function"]["arguments"]) == {"path": "app.py", "start_line": 5}


class _FakeEngine:
    alias = "aither-zeal-27b-5090"
    ctx = 32768
    threads = 4
    arena_used_mb = 29.3
    load_ms = 10.0
    model_path = "/models/Ternary-Bonsai-2.5-27B-PQ2_0.gguf"
    mmproj_path = None
    mmproj_ready = False
    num_slots = 4
    extra_aliases: list[str] = []
    vocab_size = 248320
    _cuda_lib = None

    def __init__(self, reply_text: str):
        self.reply_text = reply_text
        self.last_call: dict = {}
        self._edit_bank = az.EditBank(None)
        self._world_model = az.WorldModelEngine(None)
        self._slot_meta = {i: {"id": i, "state": "idle", "filename": None, "bytes": 0} for i in range(4)}

    def generate_stream(self, messages, max_tokens=128, think=False, tools=None, tool_choice=None, **kwargs):
        self.last_call = {
            "messages": messages,
            "max_tokens": max_tokens,
            "think": think,
            "tools": tools,
            "tool_choice": tool_choice,
        }
        toks = [self.reply_text[i : i + 5] for i in range(0, len(self.reply_text), 5)]
        for idx, ch in enumerate(toks, 1):
            yield ch, 42, idx, 0.01, 0.05


def _run_http_req(engine: _FakeEngine, payload: dict) -> tuple[int, str]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), az.make_handler(engine))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read().decode("utf-8")
    finally:
        srv.shutdown()
        srv.server_close()


def test_http_non_stream_and_stream_tool_calls_roundtrip():
    py_file = 'def add(a: int, b: int) -> int:\n    """Add two ints."""\n    return a + b\n'
    xml_reply = (
        "<tool_call>\n"
        "<function=write_file>\n"
        "<parameter=path>\nmath_ops.py\n</parameter>\n"
        "<parameter=content>\n"
        f"{py_file}\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    eng = _FakeEngine(xml_reply)

    # 1. Non-streaming
    status, body = _run_http_req(eng, {
        "model": eng.alias,
        "messages": [{"role": "user", "content": "Write math_ops.py"}],
        "tools": SAMPLE_TOOLS,
        "tool_choice": "required",
        "max_tokens": 256,
        "stream": False,
    })
    assert status == 200
    data = json.loads(body)
    choice = data["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    tcs = choice["message"]["tool_calls"]
    assert len(tcs) == 1
    assert tcs[0]["type"] == "function"
    assert tcs[0]["function"]["name"] == "write_file"
    assert json.loads(tcs[0]["function"]["arguments"]) == {"path": "math_ops.py", "content": py_file}

    # 2. Streaming with include_usage=True
    status, sse_body = _run_http_req(eng, {
        "model": eng.alias,
        "messages": [{"role": "user", "content": "Write math_ops.py"}],
        "tools": SAMPLE_TOOLS,
        "tool_choice": "auto",
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": 256,
    })
    assert status == 200
    events = []
    saw_done = False
    for line in sse_body.splitlines():
        if line == "data: [DONE]":
            saw_done = True
        elif line.startswith("data: "):
            events.append(json.loads(line[6:]))
    assert saw_done
    assert events[0]["choices"][0]["delta"] == {"role": "assistant"}
    tc_deltas = []
    for ev in events:
        d = ev["choices"][0]["delta"]
        assert "<tool_call>" not in (d.get("content") or "")
        if "tool_calls" in d:
            tc_deltas.extend(d["tool_calls"])
    assert len(tc_deltas) == 1
    assert tc_deltas[0]["index"] == 0
    assert tc_deltas[0]["type"] == "function"
    assert tc_deltas[0]["function"]["name"] == "write_file"
    assert json.loads(tc_deltas[0]["function"]["arguments"]) == {"path": "math_ops.py", "content": py_file}
    assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert events[-1]["usage"]["prompt_tokens"] == 42

    # 3. tool_choice="none" skips tool parsing completely
    eng_plain = _FakeEngine("Sure, here is a plain text answer.")
    status, body = _run_http_req(eng_plain, {
        "model": eng_plain.alias,
        "messages": [{"role": "user", "content": "Explain add()"}],
        "tools": SAMPLE_TOOLS,
        "tool_choice": "none",
        "stream": False,
    })
    assert status == 200
    data = json.loads(body)
    assert data["choices"][0]["finish_reason"] == "stop"
    assert "tool_calls" not in data["choices"][0]["message"]
    assert data["choices"][0]["message"]["content"] == "Sure, here is a plain text answer."


def test_long_12_turn_coding_loop_and_bare_or_truncated_tool_calls():
    msgs = [
        {"role": "system", "content": "You are an autonomous coder."},
        {"role": "user", "content": "Fix all bugs across 5 modules."},
    ]
    for step in range(1, 7):
        call_id = f"call_step_{step}"
        msgs.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "write_file",
                        "arguments": json.dumps({
                            "path": f"mod_{step}.py",
                            "content": f'def fn_{step}(x: int) -> str:\n    return f"val={{x}}"\n',
                        }),
                    },
                }
            ],
        })
        msgs.append({
            "role": "tool",
            "tool_call_id": call_id,
            "name": "write_file",
            "content": f"Wrote mod_{step}.py",
        })
        if step == 3:
            msgs.append({"role": "system", "content": "Mid-loop check: keep going."})

    segs = az._build_chat_segments(msgs, think=False, tools=SAMPLE_TOOLS)
    rendered = "".join(v for _, v in segs)
    # Exactly ONE system turn at index 0
    assert rendered.count("<|im_start|>system\n") == 1
    assert rendered.count("<tool_response>") == 6
    assert "<|im_start|>user\nMid-loop check: keep going.<|im_end|>\n" in rendered

    # Bare <function=...> without <tool_call> wrapper
    bare = "<function=list_files>\n<parameter=path>\nsrc\n</parameter>\n</function>"
    cleaned, calls = az._parse_tool_calls(bare, tools=SAMPLE_TOOLS)
    assert cleaned == ""
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "list_files"
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "src"}

    # Truncated closing </tool_call> at EOF
    trunc = "<tool_call>\n<function=read_file>\n<parameter=path>\nmain.py\n</parameter>\n</function>"
    cleaned, calls = az._parse_tool_calls(trunc, tools=SAMPLE_TOOLS)
    assert cleaned == ""
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "read_file"
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "main.py"}


def test_http_chat_template_kwargs_thinking_and_max_completion_tokens():
    eng = _FakeEngine("Thinking step.</think>\n\nFinal answer.")
    status, body = _run_http_req(eng, {
        "model": eng.alias,
        "messages": [{"role": "user", "content": "Hi"}],
        "chat_template_kwargs": {"enable_thinking": True},
        "max_completion_tokens": 512,
        "stream": False,
    })
    assert status == 200
    assert eng.last_call["think"] is True
    assert eng.last_call["max_tokens"] == 512
    data = json.loads(body)
    msg = data["choices"][0]["message"]
    assert msg["reasoning_content"] == "Thinking step."
    assert msg["content"] == "Final answer."


def test_build_mistral3_chat_segments_tools_multiturn_and_tool_choice():
    msgs = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Read app.py"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "app.py"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "print(1)"},
        {"role": "user", "content": "Now list files"},
    ]
    segs = az._build_mistral3_chat_segments(msgs, tools=SAMPLE_TOOLS, tool_choice="required")
    specials = [v for k, v in segs if k == "special"]
    assert specials[0] == "<s>"
    assert "[SYSTEM_PROMPT]" in specials and "[/SYSTEM_PROMPT]" in specials
    assert "[AVAILABLE_TOOLS]" in specials and "[/AVAILABLE_TOOLS]" in specials
    assert "[INST]" in specials and "[/INST]" in specials
    assert "[TOOL_CALLS]" in specials and "[ARGS]" in specials
    assert "[TOOL_RESULTS]" in specials and "[/TOOL_RESULTS]" in specials
    rendered = "".join(v for _, v in segs)
    assert "Be concise." in rendered
    assert "MUST call at least one" in rendered
    assert '"name": "read_file"' in rendered
    assert '[TOOL_CALLS]read_file[ARGS]{"path": "app.py"}</s>[TOOL_RESULTS]print(1)[/TOOL_RESULTS]' in rendered

    # tool_choice="none" strips [AVAILABLE_TOOLS]
    segs_none = az._build_mistral3_chat_segments(
        [{"role": "user", "content": "Hi"}], tools=SAMPLE_TOOLS, tool_choice="none"
    )
    assert "[AVAILABLE_TOOLS]" not in [v for k, v in segs_none if k == "special"]

    # Specific function tool_choice narrows available tools without Qwen XML leakage
    segs_one = az._build_mistral3_chat_segments(
        [{"role": "user", "content": "Check"}],
        tools=SAMPLE_TOOLS,
        tool_choice={"type": "function", "function": {"name": "list_files"}},
    )
    r_one = "".join(v for _, v in segs_one)
    assert '"name": "list_files"' in r_one
    assert '"name": "write_file"' not in r_one
    assert "<function=" not in r_one


def test_parse_mistral_tool_calls_native_args_call_id_and_json():
    # 1. Native Mistral 3 Tekken [TOOL_CALLS]name[ARGS]{...}
    raw_native = 'Checking weather.[TOOL_CALLS]get_weather[ARGS]{"location": "Tokyo", "unit": "celsius"}'
    cleaned, calls = az._parse_tool_calls(raw_native)
    assert cleaned == "Checking weather."
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"location": "Tokyo", "unit": "celsius"}

    # 2. Multiple calls with [CALL_ID]
    raw_multi = (
        '[TOOL_CALLS]list_files[CALL_ID]cid_001[ARGS]{"path": "."}'
        '[TOOL_CALLS]read_file[ARGS]{"path": "README.md"}'
    )
    cleaned, calls = az._parse_tool_calls(raw_multi, tools=SAMPLE_TOOLS)
    assert cleaned == ""
    assert len(calls) == 2
    assert calls[0]["id"] == "cid_001"
    assert calls[0]["function"]["name"] == "list_files"
    assert calls[1]["function"]["name"] == "read_file"
    assert json.loads(calls[1]["function"]["arguments"]) == {"path": "README.md"}

    # 3. Mistral JSON array / nested function payload + method/params alias keys
    raw_json = '[TOOL_CALLS][{"name": "list_files", "arguments": {"path": "src"}}]'
    cleaned, calls = az._parse_tool_calls(raw_json, tools=SAMPLE_TOOLS)
    assert cleaned == ""
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "list_files"
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "src"}

    raw_method = '<tool_call>\n{"method": "get_weather", "arguments": {"location": "Tokyo", "unit": "celsius"}}\n</tool_call>'
    cleaned, calls = az._parse_tool_calls(raw_method)
    assert cleaned == ""
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"location": "Tokyo", "unit": "celsius"}

    # 4. Schema-matched bare args inside explicit [TOOL_CALLS] (single matching tool only; fail-closed otherwise)
    weather_tool = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather lookup",
            "parameters": {"type": "object", "properties": {"location": {"type": "string"}, "unit": {"type": "string"}}},
        },
    }]
    cleaned, calls = az._parse_tool_calls('[TOOL_CALLS]{"location": "Tokyo"}', tools=weather_tool)
    assert cleaned == ""
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"location": "Tokyo"}
    # Ambiguous or unknown keys fail closed
    _, calls_bad = az._parse_tool_calls('[TOOL_CALLS]{"unknown_key": 1}', tools=weather_tool)
    assert calls_bad == []


def test_stream_tool_parser_mistral_split_chunks():
    full = (
        'Let me check.'
        '[TOOL_CALLS]list_files[ARGS]{"path": "."}'
        '[TOOL_CALLS]read_file[ARGS]{"path": "app.py"}'
    )
    parser = az._StreamToolParser(tools=SAMPLE_TOOLS, started_in_think=False)
    events = []
    for i in range(0, len(full), 3):
        events.extend(parser.feed(full[i : i + 3]))
    events.extend(parser.finalize())

    content = "".join(p for k, p in events if k == "content")
    tcs = [p for k, p in events if k == "tool_call"]
    assert content.strip() == "Let me check."
    assert "[TOOL_CALLS]" not in content and "[ARGS]" not in content
    assert len(tcs) == 2
    assert tcs[0]["function"]["name"] == "list_files"
    assert json.loads(tcs[0]["function"]["arguments"]) == {"path": "."}
    assert tcs[1]["function"]["name"] == "read_file"
    assert json.loads(tcs[1]["function"]["arguments"]) == {"path": "app.py"}


def test_http_mistral3_tool_calls_non_stream_and_stream():
    eng = _FakeEngine('[TOOL_CALLS]read_file[ARGS]{"path": "main.py"}')
    eng._is_mistral3 = True

    status, body = _run_http_req(eng, {
        "model": eng.alias,
        "messages": [{"role": "user", "content": "Read main.py"}],
        "tools": SAMPLE_TOOLS,
        "tool_choice": "auto",
        "enable_thinking": True,  # Mistral 3 must not swallow output as <think>
        "stream": False,
    })
    assert status == 200
    data = json.loads(body)
    choice = data["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    assert choice["message"]["tool_calls"][0]["function"]["name"] == "read_file"
    assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]) == {"path": "main.py"}

    status, sse_body = _run_http_req(eng, {
        "model": eng.alias,
        "messages": [{"role": "user", "content": "Read main.py"}],
        "tools": SAMPLE_TOOLS,
        "tool_choice": "auto",
        "stream": True,
    })
    assert status == 200
    events = [json.loads(l[6:]) for l in sse_body.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]
    tc_deltas = [tc for ev in events for tc in ev["choices"][0]["delta"].get("tool_calls", [])]
    assert len(tc_deltas) == 1
    assert tc_deltas[0]["function"]["name"] == "read_file"
    assert json.loads(tc_deltas[0]["function"]["arguments"]) == {"path": "main.py"}
    assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"


