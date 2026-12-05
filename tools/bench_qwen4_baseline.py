#!/usr/bin/env python3
"""bench_qwen4_baseline.py — Reproducible Qwen4-35B-A3B baseline harness (H100 / 5090 / B200).

Runs on any CUDA host with llama.cpp built + Qwen4 GGUFs downloaded:
  1. Real-weight awzeal_quant ternary + CUDA STE pilot (with held-out val_err) on Qwen4 BF16 3D MoE experts
  2. llama-bench sweep (pp512/2048/8192, tg128, depth 0/8192/32768) for Q4_K_M and Q8_0
  3. Live llama-server HTTP benchmark: batch=1 TPS + TTFT, batch=8 aggregate TPS, with/without --spec-type draft-mtp
  4. Saves deterministic temp=0 parity fixtures for awzeal CUDA kernel verification
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = Path.home() / "qwen4_bench"
BIN = BASE / "llama.cpp" / "build" / "bin"
MOD = BASE / "models"
RES = BASE / "results"
BF16 = BASE / "bf16_sample"

PARITY_PROMPTS = [
    ("code_merge", "Write a concise Python function `merge_intervals(intervals)` that merges overlapping intervals. Output code only."),
    ("math_logic", "What is 17 * 23 + 41? Reply with the single integer only."),
    ("sys_cuda", "In 2 sentences, explain why fused CUDA graphs reduce token decode latency for small-expert MoE models."),
]


def run_cmd(cmd: list[str], out_file: Path | None = None, err_file: Path | None = None) -> int:
    print(f"[RUN] {' '.join(cmd)}", flush=True)
    stdout = open(out_file, "w") if out_file else None
    stderr = open(err_file, "w") if err_file else None
    try:
        p = subprocess.run(cmd, stdout=stdout, stderr=stderr, check=False)
        return p.returncode
    finally:
        if stdout:
            stdout.close()
        if stderr:
            stderr.close()


def wait_server(port: int, timeout_s: int = 180) -> bool:
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode())
                    if data.get("status") == "ok":
                        return True
        except Exception:
            pass
        time.sleep(1.5)
    return False


def chat_call(port: int, prompt: str, max_tokens: int = 256, thinking: bool = False) -> dict:
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    timings = data.get("timings", {})
    usage = data.get("usage", {})
    msg = data["choices"][0]["message"]
    return {
        "wall_s": round(dt, 3),
        "content": msg.get("content", ""),
        "reasoning": msg.get("reasoning_content", ""),
        "prompt_tokens": usage.get("prompt_tokens", timings.get("prompt_n", 0)),
        "completion_tokens": usage.get("completion_tokens", timings.get("predicted_n", 0)),
        "prompt_ms": round(timings.get("prompt_ms", 0.0), 2),
        "predicted_ms": round(timings.get("predicted_ms", 0.0), 2),
        "predicted_per_second": round(timings.get("predicted_per_second", 0.0), 2),
        "prompt_per_second": round(timings.get("prompt_per_second", 0.0), 2),
        "draft_n": timings.get("draft_n", 0),
        "draft_n_accepted": timings.get("draft_n_accepted", 0),
    }


def bench_server_config(label: str, model_path: Path, mtp_path: Path | None, port: int = 18088, capture_parity: bool = False) -> dict:
    cmd = [
        str(BIN / "llama-server"),
        "-m", str(model_path),
        "-ngl", "99",
        "-fa", "on",
        "-c", "65536",
        "-np", "8",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--reasoning", "off",
    ]
    if mtp_path is not None:
        cmd += ["-md", str(mtp_path), "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]

    log_path = RES / f"server_{label}.log"
    print(f"\n=== SERVER BENCH: {label} ===", flush=True)
    log_fp = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log_fp, stderr=subprocess.STDOUT)
    try:
        if not wait_server(port, timeout_s=240):
            raise RuntimeError(f"llama-server failed to start for {label}; see {log_path}")

        # Warmup
        _ = chat_call(port, "Say hi.", max_tokens=16, thinking=False)

        # 1. Batch=1 streaming/non-streaming sustained decode (3 runs x 256 tokens)
        long_prompt = (
            "Write a detailed, well-structured technical explanation of how Mixture-of-Experts routing, "
            "Gated DeltaNet linear attention, and sparse block attention interact during autoregressive decoding "
            "on H100 and Blackwell GPUs. Include concrete memory-bandwidth formulas and kernel fusion strategies."
        )
        b1_runs = [chat_call(port, long_prompt, max_tokens=256, thinking=False) for _ in range(3)]
        b1_tps = sorted(r["predicted_per_second"] for r in b1_runs)
        b1_ttft = sorted(r["prompt_ms"] for r in b1_runs)
        draft_tot = sum(r["draft_n"] for r in b1_runs)
        draft_acc = sum(r["draft_n_accepted"] for r in b1_runs)

        # 2. Batch=8 concurrent throughput (8 parallel requests x 256 tokens)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=8) as ex:
            b8_runs = list(ex.map(lambda i: chat_call(port, f"[Request {i}] " + long_prompt, max_tokens=256, thinking=False), range(8)))
        b8_wall = time.perf_counter() - t0
        b8_total_tok = sum(r["completion_tokens"] for r in b8_runs)
        b8_agg_tps = round(b8_total_tok / max(b8_wall, 1e-6), 2)
        b8_per_req_tps = round(sum(r["predicted_per_second"] for r in b8_runs) / len(b8_runs), 2)

        # 3. Optional deterministic parity fixtures
        fixtures = {}
        if capture_parity:
            for name, p in PARITY_PROMPTS:
                fixtures[name] = chat_call(port, p, max_tokens=192, thinking=False)

        res = {
            "label": label,
            "model": model_path.name,
            "mtp": mtp_path.name if mtp_path else None,
            "batch1_decode_tps_median": b1_tps[1],
            "batch1_decode_tps_runs": b1_tps,
            "batch1_ttft_ms_median": b1_ttft[1],
            "batch1_draft_n": draft_tot,
            "batch1_draft_accepted": draft_acc,
            "batch1_draft_accept_rate": round(draft_acc / draft_tot, 4) if draft_tot > 0 else 0.0,
            "batch8_wall_s": round(b8_wall, 3),
            "batch8_total_tokens": b8_total_tok,
            "batch8_aggregate_tps": b8_agg_tps,
            "batch8_mean_per_agent_tps": b8_per_req_tps,
            "fixtures": fixtures,
        }
        print(
            f"[RESULT] {label:16s} | batch=1: {res['batch1_decode_tps_median']:6.2f} tok/s "
            f"(TTFT {res['batch1_ttft_ms_median']:5.1f} ms, MTP acc={res['batch1_draft_accept_rate']:.2%}) "
            f"| batch=8 agg: {res['batch8_aggregate_tps']:7.2f} tok/s ({res['batch8_mean_per_agent_tps']:6.2f}/agent)",
            flush=True,
        )
        return res
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_fp.close()


def main() -> int:
    RES.mkdir(parents=True, exist_ok=True)
    summary: dict = {"gpu": subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True
    ).strip()}

    # 1. Real Qwen4 3D-MoE expert ternary + STE pilot (held-out val_err!)
    print("=== STAGE 1: REAL QWEN4 3D-MOE EXPERT TERNARY + CUDA STE PILOT ===", flush=True)
    pilot_out = RES / "qwen4_experts_ternary_pilot.json"
    run_cmd([
        sys.executable, "/tmp/awzeal_quant.py", "sensitivity", str(BF16),
        "--policy", "qwen4-mote",
        "--filter", r"experts\.gate_up_proj",
        "--limit", "2",
        "--samples", "256",
        "--ste-steps", "250",
        "--out", str(pilot_out),
    ])
    if pilot_out.exists():
        summary["ternary_moe_pilot"] = json.loads(pilot_out.read_text())

    # 2. llama-bench on Q4_K_M and Q8_0 (pp + tg + depth scaling)
    print("\n=== STAGE 2: LLAMA-BENCH SWEEP (Q4_K_M + Q8_0) ===", flush=True)
    summary["llama_bench"] = {}
    for tag, fname in [("Q4_K_M", "Qwen4-35B-A3B-Q4_K_M.gguf"), ("Q8_0", "Qwen4-35B-A3B-Q8_0.gguf")]:
        jpath = RES / f"bench_{tag}.json"
        epath = RES / f"bench_{tag}.stderr"
        rc = run_cmd([
            str(BIN / "llama-bench"),
            "-m", str(MOD / fname),
            "-fa", "1", "-ngl", "99", "-r", "3",
            "-p", "512,2048,8192",
            "-n", "128",
            "-d", "0,8192,32768",
            "-o", "json",
        ], out_file=jpath, err_file=epath)
        if rc == 0 and jpath.exists():
            rows = json.loads(jpath.read_text())
            compact = []
            for r in rows:
                row = {
                    "n_prompt": r["n_prompt"],
                    "n_gen": r["n_gen"],
                    "n_depth": r["n_depth"],
                    "avg_ts": round(r["avg_ts"], 2),
                    "stddev_ts": round(r["stddev_ts"], 2),
                }
                compact.append(row)
                print(f"  {tag:6s} | p={row['n_prompt']:5d} n={row['n_gen']:4d} d={row['n_depth']:6d} | {row['avg_ts']:8.2f} +/- {row['stddev_ts']:.2f} tok/s", flush=True)
            summary["llama_bench"][tag] = compact
        else:
            print(f"  ERROR llama-bench {tag} rc={rc}; tail stderr:", flush=True)
            print(epath.read_text()[-600:], flush=True)

    # 3. Live llama-server HTTP matrix (no-MTP vs MTP, batch=1 + batch=8)
    print("\n=== STAGE 3: LIVE LLAMA-SERVER MTP + CONCURRENCY MATRIX ===", flush=True)
    summary["server_matrix"] = []
    configs = [
        ("q4km_nomtp", MOD / "Qwen4-35B-A3B-Q4_K_M.gguf", None, False),
        ("q4km_mtp",   MOD / "Qwen4-35B-A3B-Q4_K_M.gguf", MOD / "mtp-Qwen4-35B-A3B-Q4_K_M.gguf", True),
        ("q80_nomtp",  MOD / "Qwen4-35B-A3B-Q8_0.gguf",   None, False),
        ("q80_mtp",    MOD / "Qwen4-35B-A3B-Q8_0.gguf",   MOD / "mtp-Qwen4-35B-A3B-Q8_0.gguf", True),
    ]
    for label, mp, mtp, cap in configs:
        summary["server_matrix"].append(bench_server_config(label, mp, mtp, capture_parity=cap))

    out_summary = RES / "h100_qwen4_baseline_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2))
    print(f"\nALL_STAGES_DONE -> {out_summary}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
