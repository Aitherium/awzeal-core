#!/usr/bin/env python3
"""capture_stillness_reference.py — PyTorch ground truth for the native Anima Stillness parity suite.

Runs the *merged* AitherOS reference implementation (``aithercore_recurrent_bridge.py`` from
``origin/develop``, imported verbatim — nothing re-implemented here) with the trained GB10
checkpoint on the real Qwen2.5-1.5B-Instruct spine, hooks the RecurrentResidualBridge and
LatentWorldModelEnergyHead, and writes a GGUF fixture with:

* bridge cases  — real (h_prelude, h^(k-1), loop_idx) inputs + production BF16 output + an FP32
                  reference of the same module (eps pinned to the production finfo(bf16).eps)
* wm rows       — every pooled post-core state fed to the halting head for K-runs 1..3 plus the
                  reference z / JEPA energy / correctness logit / sigmoid p
* decisions     — reference adaptive outcomes (chosen K, abstain) for max-K 1..3, with the
                  max-K = trained-K row cross-checked against ``generate_adaptive`` itself
* lora cases    — Loop-LoRA deltas (scale alpha/r/K) for the first + last core layer
* wm stress     — synthetic pooled vectors over 4 magnitudes

Usage (Spark GB10 host, CPU — no GPU VRAM used):
    HF_HUB_OFFLINE=1 ~/.venv-train/bin/python tests/stillness/capture_stillness_reference.py \\
        --ref-module aithercore_recurrent_bridge.py \\
        --ckpt /var/home/wzns/experiments/level2_recurrent_bridge/recurrent_bridge_wm.pt \\
        --sidecar recurrent_bridge_wm.anima-stillness.gguf \\
        --output stillness_parity_fixture.gguf
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from awzeal_stillness_gguf import (  # noqa: E402
    GGML_TYPE_F32,
    GGML_TYPE_I32,
    GGUF_FLOAT64,
    GGUF_STRING,
    GGUF_UINT32,
    LORA_PROJS,
    GgufTensorData,
    sha256_file,
    write_gguf,
)


def _load_ref(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("aithercore_recurrent_bridge_ref", str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def ref_decide(pk: Sequence[float], ek: Sequence[float], max_k: int, cfg: Any) -> Tuple[int, bool]:
    """Exact replica of generate_adaptive's halting/abstain control flow on per-K (p, E)."""
    chosen_k, p_corr, energy = 1, 0.0, 1.0
    for k in range(1, max_k + 1):
        p_corr, energy = pk[k - 1], ek[k - 1]
        chosen_k = k
        if p_corr >= cfg.halt_prob_threshold and energy <= cfg.jepa_energy_threshold:
            break
    abstain = p_corr < cfg.abstain_prob_threshold or energy > cfg.jepa_energy_threshold * 1.6
    return chosen_k, bool(abstain)


def f32(t: Any) -> np.ndarray:
    return t.detach().float().cpu().contiguous().numpy().astype(np.float32)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ref-module", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--sidecar", type=Path, default=None)
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "f32"])
    ap.add_argument("--n-prompts", type=int, default=40)
    ap.add_argument("--bridge-prompts", type=int, default=8)
    ap.add_argument("--bridge-tokens", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args(argv)

    import torch
    import torch.nn.functional as F

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    ref = _load_ref(args.ref_module)
    ck = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)
    cfg = ref.RecurrentBridgeConfig(**ck["config"])
    cfg.core_start, cfg.core_end = int(ck["core_start"]), int(ck["core_end"])
    model_id = args.model_id or cfg.model_id
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32

    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id)
    base = ref._load_causal_lm_fast(model_id, device=args.device, dtype=dtype)
    wrapper = ref.RecurrentDepthSpineWrapper(base, cfg)
    wrapper.bridge.load_state_dict(ck["bridge"], strict=True)
    wrapper.wm_head.load_state_dict(ck["wm_head"], strict=True)
    assert len(wrapper.core_loras) == len(ck["core_loras"])
    with torch.no_grad():
        for lora, sd in zip(wrapper.core_loras, ck["core_loras"]):
            lora.lora_a.copy_(sd["a"])
            lora.lora_b.copy_(sd["b"])
    wrapper.eval()
    print(f"[capture] loaded {model_id} on {args.device} ({dtype}) in {time.perf_counter() - t0:.1f}s; "
          f"core=[{wrapper.core_start},{wrapper.core_end}) loras={len(wrapper.core_loras)}", flush=True)

    bridge_eps = float(torch.finfo(wrapper.bridge.norm_prev.weight.dtype).eps)
    bridge32 = copy.deepcopy(wrapper.bridge).float()
    bridge32.norm_prev.eps = bridge_eps
    bridge32.norm_out.eps = bridge_eps

    # ---- hooks (record the exact tensors the reference modules see / return)
    bridge_calls: List[Dict[str, Any]] = []
    wm_calls: List[Dict[str, Any]] = []
    orig_bridge_fwd = wrapper.bridge.forward
    orig_wm_fwd = wrapper.wm_head.forward

    def bridge_rec(h_prelude: Any, h_prev: Any, loop_idx: int) -> Any:
        out = orig_bridge_fwd(h_prelude, h_prev, loop_idx)
        bridge_calls.append({"hp": h_prelude.detach().clone(), "hv": h_prev.detach().clone(),
                             "k": int(loop_idx), "out": out.detach().clone()})
        return out

    def wm_rec(pooled: Any, loop_frac: float, target_z: Any = None) -> Any:
        z, e, lc = orig_wm_fwd(pooled, loop_frac, target_z)
        wm_calls.append({"pooled": pooled.detach().clone(), "frac": float(loop_frac),
                         "z": z.detach().clone(), "e": e.detach().clone(), "lc": lc.detach().clone()})
        return z, e, lc

    wrapper.bridge.forward = bridge_rec  # type: ignore[method-assign]
    wrapper.wm_head.forward = wm_rec  # type: ignore[method-assign]

    _, eval_set = ref.build_disjoint_reasoning_benchmark(seed=cfg.seed)
    by_fam: Dict[str, List[Dict[str, Any]]] = {}
    for it in eval_set:
        by_fam.setdefault(it["family"], []).append(it)
    subset: List[Dict[str, Any]] = []
    for fam in sorted(by_fam):
        subset.extend(by_fam[fam][:10])
    subset = subset[: args.n_prompts]
    K = int(cfg.max_loops)

    H = wrapper.hidden_size
    N = args.bridge_tokens
    b_hp, b_hv, b_out16, b_out32, b_k, b_prompt = [], [], [], [], [], []
    w_pooled, w_k, w_run, w_prompt, w_z, w_e, w_lc, w_p = [], [], [], [], [], [], [], []
    dec_p = np.zeros((len(subset), K), np.float32)
    dec_e = np.zeros((len(subset), K), np.float32)
    ref_chosen = np.zeros((len(subset), K), np.int32)
    ref_abstain = np.zeros((len(subset), K), np.int32)
    gen_chosen = np.zeros(len(subset), np.int32)
    gen_abstain = np.zeros(len(subset), np.int32)
    seq_lens = np.zeros(len(subset), np.int32)
    cross_check_fail = 0

    with torch.no_grad():
        for pi, item in enumerate(subset):
            ids = tok(item["prompt"] + " ", add_special_tokens=True, return_tensors="pt")["input_ids"].to(args.device)
            seq_lens[pi] = ids.shape[1]
            for run_k in range(1, K + 1):
                bridge_calls.clear()
                wm_calls.clear()
                wrapper.forward_loops(ids, num_loops=run_k, use_bridge_and_lora=True)
                assert len(wm_calls) == run_k and len(bridge_calls) == run_k - 1
                for li, c in enumerate(wm_calls, start=1):
                    assert abs(c["frac"] - li / K) < 1e-12
                    w_pooled.append(f32(c["pooled"][0]))
                    w_k.append(li)
                    w_run.append(run_k)
                    w_prompt.append(pi)
                    w_z.append(f32(c["z"][0]))
                    w_e.append(float(c["e"][0].item()))
                    w_lc.append(float(c["lc"][0].item()))
                    w_p.append(float(torch.sigmoid(c["lc"][0]).item()))
                dec_p[pi, run_k - 1] = float(torch.sigmoid(wm_calls[-1]["lc"][0]).item())
                dec_e[pi, run_k - 1] = float(wm_calls[-1]["e"][0].item())
                if pi < args.bridge_prompts:
                    for c in bridge_calls:
                        hp = c["hp"][0, -N:]
                        hv = c["hv"][0, -N:]
                        b_hp.append(f32(hp))
                        b_hv.append(f32(hv))
                        b_out16.append(f32(c["out"][0, -N:]))
                        b_out32.append(f32(bridge32(hp.float(), hv.float(), loop_idx=c["k"])))
                        b_k.append(c["k"])
                        b_prompt.append(pi)
            for mk in range(1, K + 1):
                ck_, ab_ = ref_decide(dec_p[pi].tolist(), dec_e[pi].tolist(), mk, cfg)
                ref_chosen[pi, mk - 1] = ck_
                ref_abstain[pi, mk - 1] = int(ab_)
            gen = wrapper.generate_adaptive(ids, max_new_tokens=1, eos_token_id=tok.eos_token_id,
                                            fixed_loops=None, use_bridge_and_lora=True)
            gen_chosen[pi] = int(gen["chosen_k"])
            gen_abstain[pi] = int(bool(gen["abstain"]))
            if gen_chosen[pi] != ref_chosen[pi, K - 1] or gen_abstain[pi] != ref_abstain[pi, K - 1]:
                cross_check_fail += 1
            print(f"[capture] prompt {pi:02d} fam={item['family']:<10} T={ids.shape[1]:3d} "
                  f"p={['%.4f' % v for v in dec_p[pi]]} E={['%.4f' % v for v in dec_e[pi]]} "
                  f"gen(k={gen_chosen[pi]}, abstain={gen_abstain[pi]})", flush=True)

        # ---- halting-threshold sweep, decided by the *real* generate_adaptive (not a replica):
        # fixed taus plus data-driven midpoints between consecutive p_k that make some prompt halt
        # at k >= 2, so HALT@1 / HALT@2 / HALT@3 / ANSWER / ABSTAIN outcomes are all exercised.
        taus: List[float] = [0.40, 0.45, 0.50, 0.55]
        mids: Dict[float, int] = {}
        for pi in range(len(subset)):
            for k in range(1, K):
                lo_, hi_ = float(dec_p[pi, :k].max()), float(dec_p[pi, k])
                if hi_ - lo_ > 2e-4:
                    mids.setdefault(round((lo_ + hi_) / 2.0, 6), pi)
        mid_keys = sorted(mids)[:: max(1, len(mids) // 4)][:4]
        taus.extend(mid_keys)
        # sweep prompt subset (CPU budget): first 3 of each family + every midpoint-source prompt
        fam_seen: Dict[str, int] = {}
        sweep_prompts: List[int] = []
        for pi, item in enumerate(subset):
            if fam_seen.get(item["family"], 0) < 3 or pi in {mids[m] for m in mid_keys}:
                sweep_prompts.append(pi)
            fam_seen[item["family"]] = fam_seen.get(item["family"], 0) + 1
        default_tau = float(cfg.halt_prob_threshold)
        sweep_chosen = np.zeros((len(taus), len(sweep_prompts)), np.int32)
        sweep_abstain = np.zeros((len(taus), len(sweep_prompts)), np.int32)
        sweep_replica_fail = 0
        for ti, tau in enumerate(taus):
            wrapper.cfg.halt_prob_threshold = tau
            for si, pi in enumerate(sweep_prompts):
                item = subset[pi]
                ids = tok(item["prompt"] + " ", add_special_tokens=True, return_tensors="pt")["input_ids"].to(args.device)
                gen = wrapper.generate_adaptive(ids, max_new_tokens=1, eos_token_id=tok.eos_token_id,
                                                fixed_loops=None, use_bridge_and_lora=True)
                sweep_chosen[ti, si] = int(gen["chosen_k"])
                sweep_abstain[ti, si] = int(bool(gen["abstain"]))
                rc_, ra_ = ref_decide(dec_p[pi].tolist(), dec_e[pi].tolist(), K, wrapper.cfg)
                sweep_replica_fail += int(rc_ != sweep_chosen[ti, si] or int(ra_) != sweep_abstain[ti, si])
            hist = {int(k): int((sweep_chosen[ti] == k).sum()) for k in range(1, K + 1)}
            print(f"[capture] sweep tau={tau:.6f} chosen_k={hist} abstain={int(sweep_abstain[ti].sum())}", flush=True)
        wrapper.cfg.halt_prob_threshold = default_tau
        cross_check_fail += sweep_replica_fail

        # ---- Loop-LoRA deltas (CoreLoopLoRALinear math, scale = alpha/r / max(1, K))
        g = torch.Generator().manual_seed(1234)
        l_layer, l_proj, l_loops, l_x, l_d16, l_d32 = [], [], [], [], [], []
        n_proj = len(LORA_PROJS)
        for li in (0, (wrapper.core_end - wrapper.core_start) - 1):
            for pj in range(n_proj):
                lora = wrapper.core_loras[li * n_proj + pj]
                for loops in (1, K):
                    x = (torch.randn(4, lora.lora_a.shape[1], generator=g) * 0.5).to(lora.lora_a.dtype)
                    scale = lora.base_scale / max(1.0, float(loops))
                    d16 = F.linear(F.linear(x, lora.lora_a), lora.lora_b) * scale
                    d32 = F.linear(F.linear(x.float(), lora.lora_a.float()), lora.lora_b.float()) * scale
                    l_layer.append(wrapper.core_start + li)
                    l_proj.append(pj)
                    l_loops.append(loops)
                    l_x.append(f32(x))
                    l_d16.append(f32(d16))
                    l_d32.append(f32(d32))

        # ---- synthetic WM stress (orders of magnitude around real hidden-state scale)
        s_pooled, s_k, s_z, s_e, s_lc = [], [], [], [], []
        for scale in (0.1, 1.0, 10.0, 100.0):
            for k in range(1, K + 1):
                x = torch.randn(1, H, generator=g) * scale
                z, e, lc = orig_wm_fwd(x, float(k) / float(K))
                s_pooled.append(f32(x[0]))
                s_k.append(k)
                s_z.append(f32(z[0]))
                s_e.append(float(e[0].item()))
                s_lc.append(float(lc[0].item()))

    def T(name: str, arr: np.ndarray, gtype: int = GGML_TYPE_F32) -> GgufTensorData:
        arr = np.ascontiguousarray(arr, dtype=np.float32 if gtype == GGML_TYPE_F32 else np.int32)
        return GgufTensorData(name, gtype, tuple(arr.shape), arr)

    tensors = [
        T("bridge.h_prelude", np.stack(b_hp)), T("bridge.h_prev", np.stack(b_hv)),
        T("bridge.out_bf16", np.stack(b_out16)), T("bridge.out_f32ref", np.stack(b_out32)),
        T("bridge.loop_idx", np.array(b_k), GGML_TYPE_I32), T("bridge.prompt", np.array(b_prompt), GGML_TYPE_I32),
        T("wm.pooled", np.stack(w_pooled)), T("wm.loop_k", np.array(w_k), GGML_TYPE_I32),
        T("wm.run_k", np.array(w_run), GGML_TYPE_I32), T("wm.prompt", np.array(w_prompt), GGML_TYPE_I32),
        T("wm.z", np.stack(w_z)), T("wm.energy", np.array(w_e)), T("wm.logit", np.array(w_lc)),
        T("wm.p", np.array(w_p)),
        T("dec.p", dec_p), T("dec.energy", dec_e),
        T("dec.ref_chosen_k", ref_chosen, GGML_TYPE_I32), T("dec.ref_abstain", ref_abstain, GGML_TYPE_I32),
        T("dec.gen_chosen_k", gen_chosen, GGML_TYPE_I32), T("dec.gen_abstain", gen_abstain, GGML_TYPE_I32),
        T("dec.seq_len", seq_lens, GGML_TYPE_I32),
        T("sweep.prompt", np.array(sweep_prompts), GGML_TYPE_I32),
        T("sweep.chosen_k", sweep_chosen, GGML_TYPE_I32), T("sweep.abstain", sweep_abstain, GGML_TYPE_I32),
        T("lora.layer", np.array(l_layer), GGML_TYPE_I32), T("lora.proj", np.array(l_proj), GGML_TYPE_I32),
        T("lora.loops", np.array(l_loops), GGML_TYPE_I32),
        T("stress.pooled", np.stack(s_pooled)), T("stress.loop_k", np.array(s_k), GGML_TYPE_I32),
        T("stress.z", np.stack(s_z)), T("stress.energy", np.array(s_e)), T("stress.logit", np.array(s_lc)),
    ]
    for i, (x, d16, d32) in enumerate(zip(l_x, l_d16, l_d32)):
        tensors += [T(f"lora.{i}.x", x), T(f"lora.{i}.delta_bf16", d16), T(f"lora.{i}.delta_f32ref", d32)]

    ref_sha = hashlib.sha256(args.ref_module.read_bytes()).hexdigest()
    meta = [
        ("general.architecture", GGUF_STRING, "anima-stillness-parity-fixture"),
        ("fixture.model_id", GGUF_STRING, model_id),
        ("fixture.device", GGUF_STRING, args.device),
        ("fixture.dtype", GGUF_STRING, args.dtype),
        ("fixture.torch_version", GGUF_STRING, torch.__version__),
        ("fixture.ref_module_sha256", GGUF_STRING, ref_sha),
        ("fixture.ckpt_sha256", GGUF_STRING, sha256_file(args.ckpt)),
        ("fixture.sidecar_sha256", GGUF_STRING, sha256_file(args.sidecar) if args.sidecar else ""),
        ("fixture.trained_max_loops", GGUF_UINT32, K),
        ("fixture.n_prompts", GGUF_UINT32, len(subset)),
        ("fixture.n_lora_cases", GGUF_UINT32, len(l_x)),
        ("fixture.generate_adaptive_cross_check_failures", GGUF_UINT32, cross_check_fail),
        ("fixture.halt_prob_threshold", GGUF_FLOAT64, float(cfg.halt_prob_threshold)),
        ("fixture.abstain_prob_threshold", GGUF_FLOAT64, float(cfg.abstain_prob_threshold)),
        ("fixture.jepa_energy_threshold", GGUF_FLOAT64, float(cfg.jepa_energy_threshold)),
        ("fixture.n_sweep", GGUF_UINT32, len(taus)),
    ]
    meta += [(f"fixture.sweep_tau.{i}", GGUF_FLOAT64, float(t)) for i, t in enumerate(taus)]
    sha = write_gguf(args.output, meta, tensors)
    summary = {
        "output": str(args.output), "sha256": sha, "bytes": args.output.stat().st_size,
        "bridge_cases": len(b_k), "wm_rows": len(w_k), "prompts": len(subset), "lora_cases": len(l_x),
        "stress_rows": len(s_k), "ref_module_sha256": ref_sha,
        "generate_adaptive_cross_check_failures": cross_check_fail,
        "ref_chosen_k_hist_maxK": {int(k): int((ref_chosen[:, K - 1] == k).sum()) for k in range(1, K + 1)},
        "ref_abstain_rate_maxK": float(ref_abstain[:, K - 1].mean()),
        "sweep_taus": taus,
        "sweep_chosen_k_hist": [{int(k): int((sweep_chosen[ti] == k).sum()) for k in range(1, K + 1)}
                                for ti in range(len(taus))],
        "sweep_abstain": [int(sweep_abstain[ti].sum()) for ti in range(len(taus))],
        "bridge_bf16_vs_f32ref_max_abs": float(np.max(np.abs(np.stack(b_out16) - np.stack(b_out32)))),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 1 if cross_check_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
