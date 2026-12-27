"""Unit and live E2E tests for python/awzeal_superintelligence_serve.py."""
from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import awzeal_superintelligence_serve as si_serve  # noqa: E402

MODEL_DIR = Path("/srv/aither-models/superintelligence-1")
LIB_SO = REPO_ROOT / "build" / "libawzeal_superintelligence.so"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_helpers_and_prompt_formatting():
    assert 1 <= si_serve.default_cpu_threads() <= 64
    assert si_serve.default_model_alias("/models/Superintelligence-1-Q8_0.gguf") == "Superintelligence-1-Q8_0"

    prompt = si_serve.format_phi3_prompt(
        [{"role": "user", "content": "What is 2+2?"}], reasoning_effort="low"
    )
    assert "<|system|>Reasoning effort: low<|end|>" in prompt
    assert "<|user|>What is 2+2?<|end|><|assistant|>" in prompt

    r, c = si_serve.split_think_content("<think>step 1</think>42")
    assert r == "step 1" and c == "42"
    r2, c2 = si_serve.split_think_content("</think>42")
    assert r2 == "" and c2 == "42"


@pytest.mark.skipif(
    not (LIB_SO.is_file() and (MODEL_DIR / "Superintelligence-1-Q8_0.gguf").is_file()),
    reason="Requires built libawzeal_superintelligence.so and Superintelligence-1 GGUFs",
)
@pytest.mark.parametrize(
    "filename",
    [
        "Superintelligence-1-Q8_0.gguf",
        "Superintelligence-1-Q4_K_M.gguf",
        "Superintelligence-1-F16.gguf",
    ],
)
def test_live_http_server_e2e_and_streaming(filename: str):
    gguf = MODEL_DIR / filename
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            str(REPO_ROOT / "python" / "awzeal_superintelligence_serve.py"),
            "--model",
            str(gguf),
            "--lib",
            str(LIB_SO),
            "--port",
            str(port),
            "--threads",
            "0",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        ready = False
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.1)
        assert ready, "awzeal_superintelligence_serve.py failed to become healthy"

        # /v1/models reflects GGUF stem alias
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
            models = json.loads(r.read().decode("utf-8"))
        assert models["data"][0]["id"] == gguf.stem

        # Blocking chat completion (non-thinking factual + math)
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({
                "messages": [{"role": "user", "content": "What is the capital of France?"}],
                "temperature": 0.0,
                "max_tokens": 32,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            doc = json.loads(r.read().decode("utf-8"))
        msg = doc["choices"][0]["message"]["content"]
        tim = doc["timings"]
        print(
            f"LIVE {filename}: {gguf.stat().st_size:,}B reply={msg!r} "
            f"ttft={tim['ttft_ms']}ms tps={tim['predicted_per_second']} tok/s"
        )
        assert "Paris" in msg, f"Expected Paris in {msg!r}"
        assert not msg.startswith("<"), f"Unexpected stray tag in {msg!r}"

        # SSE streaming check on Q8_0
        if filename == "Superintelligence-1-Q8_0.gguf":
            sreq = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({
                    "messages": [{"role": "user", "content": "Say hello."}],
                    "temperature": 0.0,
                    "max_tokens": 16,
                    "stream": True,
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(sreq, timeout=30) as r:
                raw_sse = r.read().decode("utf-8")
            assert "data: [DONE]" in raw_sse
            assert "chat.completion.chunk" in raw_sse
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
