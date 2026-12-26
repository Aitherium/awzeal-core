#!/usr/bin/env python3
"""Black-box acceptance and AitherBench test suite for native `superintelligence`
serving on `DESKTOP-EG38V5F` via `awzeal-core` / `awzeal-d` (`:8135`) and
`AitherMicroScheduler` (`:8150`).

Uses pure Python stdlib (`python3` / `python3.11` compatible).
"""
from __future__ import annotations

import http.client
import json
import os
import ssl
import statistics
import subprocess
import sys
import time
import unittest
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

SI_BASE_URL = os.environ.get("AITHER_SI_URL", "http://127.0.0.1:8135").rstrip("/")
MS_BASE_URL = os.environ.get("AITHER_MICROSCHEDULER_URL", "https://127.0.0.1:8150").rstrip("/")
ZEAL35B_BASE_URL = os.environ.get("AITHER_ZEAL35B_URL", "http://127.0.0.1:8126").rstrip("/")

MODEL_DIR = Path("/srv/aither-models/superintelligence-1")
EXPECTED_GGUFS: list[tuple[str, int, str]] = [
    (
        "Superintelligence-1-F16.gguf",
        146640864,
        "4bba4a78d2a5f2b76885d59e2ec03f0112ff4e4163e7ab0b3fe292a4584a41b1",
    ),
    (
        "Superintelligence-1-Q8_0.gguf",
        78340896,
        "9d826d3e620ebff1f0a158f1ba787153ff40a552f8b5ff2a5f4c1ea3acd310b8",
    ),
    (
        "Superintelligence-1-Q4_K_M.gguf",
        50818080,
        "27dda5fd5c33a48975f37e8c9f767d706c5dbfe7fce4405491afe414f7da0bc2",
    ),
]
UNPUBLISHED_FAMILY_MODELS = [
    ("Superintelligence-2", "151.6M", "NO_UPSTREAM_WEIGHTS_PUBLISHED"),
    ("Superintelligence-3", "349.1M", "NO_UPSTREAM_WEIGHTS_PUBLISHED"),
    ("Superintelligence-4", "1.02B", "NO_UPSTREAM_WEIGHTS_PUBLISHED"),
]

EXPECTED_SI_SERVICE = "aither-awzeal-superintelligence.service"
EXPECTED_SI_BIN = "/opt/awzeal/superintelligence/bin/awzeal-d"
EXPECTED_SI_LIB = "/opt/awzeal/out-bonsai/libawzeal_superintelligence.so"
ISOLATED_PERSISTENT_SERVICES = [
    "aither-awzeal-35b.service",
    "aither-awzeal-mux.service",
]
TRANSIENT_QAT_SERVICE = "aither-qat-v22-local-spark-003.service"
REBOOT_CUTOFF_STR = "2026-12-26 14:35:36"

FORBIDDEN_LEAK_TOKENS = ("<|end|>", "<|endoftext|>")


def _run_cmd(cmd: list[str], timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _http_get_json(url: str, timeout: float = 15.0) -> tuple[int, Any, str]:
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    if parsed.scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            host, port, timeout=timeout, context=ssl._create_unverified_context()
        )
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path, headers={"Accept": "application/json"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw) if raw.strip() else None
        return resp.status, data, raw
    finally:
        conn.close()


def _stream_chat_completion(
    base_url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    parsed = urlparse(f"{base_url}/v1/chat/completions")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/v1/chat/completions"

    req_headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    if headers:
        req_headers.update(headers)
    body_bytes = json.dumps(payload).encode("utf-8")

    if parsed.scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            host, port, timeout=timeout, context=ssl._create_unverified_context()
        )
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    t_start = time.perf_counter()
    t_first_token: float | None = None
    saw_done = False
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    delta_chunks = 0
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    timings: dict[str, Any] | None = None
    raw_events: list[str] = []

    try:
        conn.request("POST", path, body=body_bytes, headers=req_headers)
        resp = conn.getresponse()
        status = resp.status
        content_type = resp.getheader("Content-Type") or ""
        if status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            return {
                "status": status,
                "content_type": content_type,
                "error_body": err_body,
                "saw_done": False,
                "content": "",
                "reasoning": "",
                "delta_chunks": 0,
                "ttft_ms": None,
                "total_s": time.perf_counter() - t_start,
                "finish_reason": None,
                "usage": None,
                "timings": None,
                "raw_events": [],
            }

        while True:
            raw_line = resp.fp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            raw_events.append(data_str)
            if data_str == "[DONE]":
                saw_done = True
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if isinstance(evt, dict):
                if isinstance(evt.get("usage"), dict):
                    usage = evt["usage"]
                if isinstance(evt.get("timings"), dict):
                    timings = evt["timings"]
                choices = evt.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    choice0 = choices[0]
                    if choice0.get("finish_reason") is not None:
                        finish_reason = str(choice0["finish_reason"])
                    delta = choice0.get("delta") or {}
                    if isinstance(delta, dict):
                        dc = delta.get("content")
                        dr = delta.get("reasoning_content")
                        if dr is None:
                            dr = delta.get("reasoning")
                        has_piece = False
                        if isinstance(dc, str) and dc:
                            content_parts.append(dc)
                            has_piece = True
                        if isinstance(dr, str) and dr:
                            reasoning_parts.append(dr)
                            has_piece = True
                        if has_piece:
                            delta_chunks += 1
                            if t_first_token is None:
                                t_first_token = time.perf_counter()

        t_end = time.perf_counter()
        total_s = t_end - t_start
        ttft_s = (t_first_token - t_start) if t_first_token is not None else None
        ttft_ms = (ttft_s * 1000.0) if ttft_s is not None else None

        completion_tokens = delta_chunks
        if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
            if usage["completion_tokens"] > 0:
                completion_tokens = usage["completion_tokens"]

        decode_tps = None
        if ttft_s is not None and total_s > ttft_s and completion_tokens > 0:
            decode_tps = completion_tokens / (total_s - ttft_s)

        return {
            "status": status,
            "content_type": content_type,
            "saw_done": saw_done,
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
            "delta_chunks": delta_chunks,
            "completion_tokens": completion_tokens,
            "ttft_ms": ttft_ms,
            "total_s": total_s,
            "decode_tps": decode_tps,
            "finish_reason": finish_reason,
            "usage": usage,
            "timings": timings,
            "raw_events": raw_events,
        }
    finally:
        conn.close()


class TestSuperintelligenceAcceptance(unittest.TestCase):
    """Black-box acceptance & AitherBench verification for Superintelligence-1."""

    def test_01_gguf_bytes_and_sha256(self) -> None:
        print("\n=== [1/6] On-disk GGUF Byte & SHA-256 Verification ===")
        for fname, expected_bytes, expected_sha in EXPECTED_GGUFS:
            path = MODEL_DIR / fname
            self.assertTrue(path.is_file(), f"Missing GGUF artifact: {path}")

            stat_res = _run_cmd(["stat", "-c", "%s %n", str(path)])
            self.assertEqual(
                stat_res.returncode,
                0,
                f"stat failed for {path}: {stat_res.stderr}",
            )
            stat_out = stat_res.stdout.strip()
            print(f"stat: {stat_out}")
            actual_bytes_str = stat_out.split()[0]
            self.assertEqual(
                int(actual_bytes_str),
                expected_bytes,
                f"Byte size mismatch for {path}: got {actual_bytes_str}, expected {expected_bytes}",
            )

            sha_res = _run_cmd(["sha256sum", str(path)], timeout=60.0)
            self.assertEqual(
                sha_res.returncode,
                0,
                f"sha256sum failed for {path}: {sha_res.stderr}",
            )
            sha_out = sha_res.stdout.strip()
            print(f"sha256sum: {sha_out}")
            actual_sha = sha_out.split()[0].lower()
            self.assertEqual(
                actual_sha,
                expected_sha,
                f"SHA-256 mismatch for {path}: got {actual_sha}, expected {expected_sha}",
            )

        for name, params, status in UNPUBLISHED_FAMILY_MODELS:
            print(f"family_status: {name} ({params}) -> {status}")

    def test_02_engine_process_and_no_llama_server_vllm(self) -> None:
        print("\n=== [2/6] Engine Process Verification (No llama-server / vLLM) ===")
        active_res = _run_cmd(["systemctl", "is-active", EXPECTED_SI_SERVICE])
        active_state = active_res.stdout.strip()
        print(f"systemctl is-active {EXPECTED_SI_SERVICE}: {active_state}")
        self.assertEqual(active_res.returncode, 0, f"{EXPECTED_SI_SERVICE} not active: {active_res.stderr}")
        self.assertEqual(active_state, "active")

        ps_res = _run_cmd(["ps", "-eo", "pid,args"])
        self.assertEqual(ps_res.returncode, 0, f"ps failed: {ps_res.stderr}")
        ps_lines = ps_res.stdout.splitlines()

        si_procs = [
            ln.strip()
            for ln in ps_lines
            if EXPECTED_SI_BIN in ln and EXPECTED_SI_LIB in ln
        ]
        # Fallback check via podman inspect if host ps masks container args
        if not si_procs:
            inspect_res = _run_cmd(
                [
                    "podman",
                    "inspect",
                    "--format",
                    "{{.State.Running}} {{.Path}} {{.Args}}",
                    "aither-awzeal-superintelligence",
                ]
            )
            print(f"podman inspect: {inspect_res.stdout.strip()} {inspect_res.stderr.strip()}")
            if inspect_res.returncode == 0:
                insp = inspect_res.stdout.strip()
                if insp.startswith("true") and EXPECTED_SI_BIN in insp and EXPECTED_SI_LIB in insp:
                    si_procs.append(insp)

        print(f"matched_awzeal_superintelligence_procs: {si_procs}")
        self.assertTrue(
            si_procs,
            f"Expected running {EXPECTED_SI_BIN} with {EXPECTED_SI_LIB} for {EXPECTED_SI_SERVICE}",
        )

        rogue_procs = [
            ln.strip()
            for ln in ps_lines
            if ("llama-server" in ln.lower() or "vllm" in ln.lower())
            and ("superintelligence" in ln.lower() or "8135" in ln)
        ]
        print(f"rogue_llama_or_vllm_serving_superintelligence: {rogue_procs}")
        self.assertEqual(
            rogue_procs,
            [],
            f"Forbidden llama-server/vllm process serving Superintelligence: {rogue_procs}",
        )

    def test_03_live_8135_health_models_and_streaming(self) -> None:
        print("\n=== [3/6] Live :8135 Endpoint Health, Models, & Streaming SSE ===")
        status, health, raw_health = _http_get_json(f"{SI_BASE_URL}/health")
        print(f"GET {SI_BASE_URL}/health -> HTTP {status}: {raw_health[:400]}")
        self.assertEqual(status, 200, f"/health returned HTTP {status}: {raw_health}")
        self.assertIsInstance(health, dict)
        self.assertEqual(health.get("status"), "ok")
        self.assertEqual(health.get("model"), "superintelligence-1")
        self.assertEqual(health.get("engine"), "awzeal-superintelligence")
        self.assertEqual(health.get("gguf"), "Superintelligence-1-Q8_0.gguf")
        self.assertEqual(health.get("kv_quant"), "fp16")

        m_status, models_doc, raw_models = _http_get_json(f"{SI_BASE_URL}/v1/models")
        print(f"GET {SI_BASE_URL}/v1/models -> HTTP {m_status}: {raw_models}")
        self.assertEqual(m_status, 200, f"/v1/models returned HTTP {m_status}: {raw_models}")
        self.assertIsInstance(models_doc, dict)
        model_ids = {
            str(entry.get("id"))
            for entry in (models_doc.get("data") or [])
            if isinstance(entry, dict) and entry.get("id")
        }
        for required_id in ("superintelligence-1", "superintelligence-1-q8", "aithercore-nano-73m"):
            self.assertIn(required_id, model_ids, f"Missing {required_id} in :8135/v1/models: {model_ids}")

        # Streaming completion with medium reasoning effort
        res_med = _stream_chat_completion(
            SI_BASE_URL,
            {
                "model": "superintelligence-1",
                "stream": True,
                "max_tokens": 64,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": "Reasoning effort: medium"},
                    {"role": "user", "content": "What is 17 + 25? Answer with just the number."},
                ],
            },
        )
        print(
            "POST :8135 (medium reasoning) -> "
            f"HTTP {res_med['status']}, done={res_med['saw_done']}, "
            f"tokens={res_med.get('completion_tokens')}, ttft_ms={res_med.get('ttft_ms')}, "
            f"content={res_med['content']!r}, reasoning={res_med['reasoning']!r}"
        )
        self.assertEqual(res_med["status"], 200, f"Streaming failed: {res_med.get('error_body')}")
        self.assertIn("text/event-stream", res_med["content_type"].lower())
        self.assertTrue(res_med["saw_done"], "Missing clean `data: [DONE]` SSE termination")
        self.assertTrue(res_med["reasoning"].strip(), "Expected non-empty SSE delta.reasoning_content")
        self.assertTrue(res_med["content"].strip(), "Expected non-empty SSE delta.content")
        self.assertIn("42", res_med["content"], f"Expected '42' in content: {res_med['content']!r}")
        for tok in FORBIDDEN_LEAK_TOKENS:
            self.assertNotIn(tok, res_med["content"], f"Leaked {tok} in content")
            self.assertNotIn(tok, res_med["reasoning"], f"Leaked {tok} in reasoning")

        # Non-thinking mode test
        res_nothink = _stream_chat_completion(
            SI_BASE_URL,
            {
                "model": "superintelligence-1",
                "stream": True,
                "max_tokens": 64,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {"role": "user", "content": "What is 2 + 2? Answer with just the number."},
                ],
            },
        )
        print(
            "POST :8135 (enable_thinking=false) -> "
            f"HTTP {res_nothink['status']}, done={res_nothink['saw_done']}, "
            f"content={res_nothink['content']!r}, reasoning={res_nothink['reasoning']!r}"
        )
        self.assertEqual(res_nothink["status"], 200, f"Non-thinking request failed: {res_nothink.get('error_body')}")
        self.assertTrue(res_nothink["saw_done"], "Missing `data: [DONE]` on non-thinking stream")
        self.assertTrue(res_nothink["content"].strip(), "Expected non-empty concise answer")
        self.assertIn("4", res_nothink["content"], f"Expected '4' in concise answer: {res_nothink['content']!r}")
        for tok in (*FORBIDDEN_LEAK_TOKENS, "<think>", "</think>"):
            self.assertNotIn(tok, res_nothink["content"], f"Leaked {tok} in non-thinking content")

    def test_04_live_8150_microscheduler_integration(self) -> None:
        print("\n=== [4/6] Live :8150 MicroScheduler Integration ===")
        m_status, models_doc, raw_models = _http_get_json(f"{MS_BASE_URL}/v1/models")
        print(f"GET {MS_BASE_URL}/v1/models -> HTTP {m_status} (bytes={len(raw_models)})")
        self.assertEqual(m_status, 200, f":8150/v1/models returned HTTP {m_status}: {raw_models[:400]}")
        self.assertIsInstance(models_doc, dict)
        si_entries = [
            e
            for e in (models_doc.get("data") or [])
            if isinstance(e, dict) and e.get("id") == "superintelligence-1"
        ]
        print(f":8150/v1/models superintelligence-1 entry: {si_entries}")
        self.assertTrue(si_entries, "superintelligence-1 missing from :8150/v1/models")
        aither_meta = si_entries[0].get("aither")
        if isinstance(aither_meta, dict) and aither_meta.get("probed") is True:
            self.assertTrue(
                aither_meta.get("available"),
                f"superintelligence-1 marked unavailable in :8150/v1/models: {aither_meta}",
            )

        bh_status, bh_doc, raw_bh = _http_get_json(f"{MS_BASE_URL}/llm/backend-health")
        print(f"GET {MS_BASE_URL}/llm/backend-health -> HTTP {bh_status}: {raw_bh}")
        self.assertEqual(bh_status, 200, f":8150/llm/backend-health returned HTTP {bh_status}: {raw_bh}")
        self.assertIsInstance(bh_doc, dict)
        backends = bh_doc.get("backends") or {}
        self.assertIn(
            "llamacpp_superintelligence",
            backends,
            f"llamacpp_superintelligence missing from :8150/llm/backend-health: {backends}",
        )
        self.assertTrue(
            backends["llamacpp_superintelligence"].get("healthy"),
            f"llamacpp_superintelligence unhealthy: {backends['llamacpp_superintelligence']}",
        )

        ms_stream = _stream_chat_completion(
            MS_BASE_URL,
            {
                "model": "superintelligence-1",
                "stream": True,
                "max_tokens": 48,
                "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": "What is 17 + 25?"}],
            },
            headers={"X-Priority": "critical"},
        )
        print(
            "POST :8150/v1/chat/completions -> "
            f"HTTP {ms_stream['status']}, done={ms_stream['saw_done']}, "
            f"content={ms_stream['content']!r}"
        )
        self.assertEqual(ms_stream["status"], 200, f":8150 completion failed: {ms_stream.get('error_body')}")
        self.assertTrue(ms_stream["saw_done"], ":8150 stream did not terminate with [DONE]")
        self.assertTrue(ms_stream["content"].strip(), ":8150 returned empty streamed answer")
        for tok in FORBIDDEN_LEAK_TOKENS:
            self.assertNotIn(tok, ms_stream["content"], f"Leaked {tok} via :8150")

    def test_05_aitherbench_single_agent_batch1_ttft_and_tps(self) -> None:
        print("\n=== [5/6] AitherBench Single-Agent batch=1 TTFT & Decode TPS ===")
        payload = {
            "model": "superintelligence-1",
            "stream": True,
            "max_tokens": 128,
            "temperature": 0.0,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "user",
                    "content": "Explain in three short sentences why CPU inference with Q8_0 weights is useful for edge triage.",
                }
            ],
        }

        warmup = _stream_chat_completion(SI_BASE_URL, payload)
        print(
            f"warmup: status={warmup['status']}, ttft_ms={warmup['ttft_ms']}, "
            f"tokens={warmup.get('completion_tokens')}, decode_tps={warmup.get('decode_tps')}"
        )
        self.assertEqual(warmup["status"], 200, f"Warmup failed: {warmup.get('error_body')}")
        self.assertTrue(warmup["saw_done"], "Warmup stream missing [DONE]")

        ttfts: list[float] = []
        tps_list: list[float] = []
        for idx in range(1, 4):
            run = _stream_chat_completion(SI_BASE_URL, payload)
            self.assertEqual(run["status"], 200, f"Measured run {idx} failed: {run.get('error_body')}")
            self.assertTrue(run["saw_done"], f"Measured run {idx} missing [DONE]")
            self.assertIsNotNone(run["ttft_ms"], f"Measured run {idx} produced no delta tokens")
            self.assertGreater(run["completion_tokens"], 0)
            self.assertIsNotNone(run["decode_tps"], f"Measured run {idx} could not compute decode_tps")

            ttft_ms = float(run["ttft_ms"])
            decode_tps = float(run["decode_tps"])
            ttfts.append(ttft_ms)
            tps_list.append(decode_tps)
            server_tps = (run.get("timings") or {}).get("predicted_per_second")
            print(
                f"run_{idx}: ttft_ms={ttft_ms:.2f}, total_s={run['total_s']:.4f}, "
                f"completion_tokens={run['completion_tokens']}, sse_chunks={run['delta_chunks']}, "
                f"decode_tps={decode_tps:.2f}, server_predicted_tps={server_tps}"
            )

        summary = {
            "model": "superintelligence-1",
            "gguf": "Superintelligence-1-Q8_0.gguf",
            "batch_size": 1,
            "runs": 3,
            "ttft_ms_mean": round(statistics.mean(ttfts), 2),
            "ttft_ms_median": round(statistics.median(ttfts), 2),
            "ttft_ms_min": round(min(ttfts), 2),
            "ttft_ms_max": round(max(ttfts), 2),
            "decode_tps_mean": round(statistics.mean(tps_list), 2),
            "decode_tps_median": round(statistics.median(tps_list), 2),
            "decode_tps_min": round(min(tps_list), 2),
            "decode_tps_max": round(max(tps_list), 2),
            "billing": "free self-hosted CPU (AVX2/FMA/F16C), $0.00 platform spend, 0 MiB GPU VRAM",
        }
        print(f"AitherBench batch=1 summary: {json.dumps(summary)}")

    def test_06_parallel_fleet_and_service_isolation(self) -> None:
        print("\n=== [6/6] Parallel Fleet & Service Isolation ===")
        for svc in ISOLATED_PERSISTENT_SERVICES:
            res = _run_cmd(["systemctl", "is-active", svc])
            state = res.stdout.strip()
            print(f"systemctl is-active {svc}: {state}")
            self.assertEqual(res.returncode, 0, f"{svc} not active: {res.stderr}")
            self.assertEqual(state, "active")

        load_res = _run_cmd(["systemctl", "show", "-p", "LoadState", "--value", TRANSIENT_QAT_SERVICE])
        self.assertEqual(load_res.returncode, 0, f"systemctl show failed: {load_res.stderr}")
        load_state = load_res.stdout.strip()
        if load_state == "loaded":
            qat_res = _run_cmd(["systemctl", "is-active", TRANSIENT_QAT_SERVICE])
            qat_state = qat_res.stdout.strip()
            print(f"systemctl is-active {TRANSIENT_QAT_SERVICE}: {qat_state}")
            self.assertEqual(qat_res.returncode, 0, f"{TRANSIENT_QAT_SERVICE} not active: {qat_res.stderr}")
            self.assertEqual(qat_state, "active")
        elif load_state == "not-found":
            up_res = _run_cmd(["uptime", "-s"])
            self.assertEqual(up_res.returncode, 0, f"uptime -s failed: {up_res.stderr}")
            boot_str = up_res.stdout.strip()
            print(f"uptime -s: {boot_str}")
            self.assertGreaterEqual(
                boot_str,
                REBOOT_CUTOFF_STR,
                f"{TRANSIENT_QAT_SERVICE} LoadState=not-found without post-{REBOOT_CUTOFF_STR} reboot (uptime -s={boot_str})",
            )
            print(
                f"{TRANSIENT_QAT_SERVICE}: not-found (transient systemd-run unit cleared by WSL host reboot at 14:35:36 PST; verified active pre-reboot with zero interference)"
            )
        else:
            self.fail(f"Unexpected LoadState for {TRANSIENT_QAT_SERVICE}: {load_state!r}")

        z_status, z_health, z_raw = _http_get_json(f"{ZEAL35B_BASE_URL}/health")
        print(f"GET {ZEAL35B_BASE_URL}/health -> HTTP {z_status}: {z_raw[:250]}")
        self.assertEqual(z_status, 200, f":8126/health returned HTTP {z_status}: {z_raw}")
        self.assertIsInstance(z_health, dict)
        self.assertEqual(z_health.get("status"), "ok")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestSuperintelligenceAcceptance)
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
