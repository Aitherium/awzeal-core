#!/usr/bin/env python3
"""
awzeal_qwen4_v2_spec_serve.py — AitherZeal-35B server with speculative decoding (prompt-lookup drafts +
K-row lossless verification via libawzeal_qwen4_v2_spec.so). Zero edits to awzeal_qwen4_v2_serve.py: this
module subclasses its scheduler and reuses its HTTP layer / CLI.

  python3 awzeal_qwen4_v2_spec_serve.py <same args as awzeal_qwen4_v2_serve.py> \
      --lib /opt/awzeal/out-bonsai/libawzeal_qwen4_v2_spec.so

Env: AWZEAL_SPEC=1 (default; 0 = plain server), AWZEAL_SPEC_K=4 (verify width 2..8),
     AWZEAL_SPEC_MIN_NGRAM=2, AWZEAL_SPEC_MAX_NGRAM=4, AWZEAL_SPEC_MAX_BATCH=1 (speculate only while at most this
     many requests are decoding; batched decode already amortizes weight reads).
Speculation happens only when the drafter has a match; otherwise the normal B=1 CUDA-graph step runs, so the
worst case is the plain decode speed. Greedy output is token-identical to the plain server; sampled output has
the identical distribution (Leviathan rejection sampling against awzeal's own top-p target).
Requires an engine source with the q4_prefill_chunk sub-chunk sync fix (awzeal_qwen4_v2.cu >= f2293a31).
"""
from __future__ import annotations

import ctypes
import os
import sys
import time
from typing import List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import awzeal_qwen4_v2_serve as base  # noqa: E402
from awzeal_spec_verify import (  # noqa: E402
    _DC_DRAFTER_KINDS,
    _DFLASH2_DRAFTER_KINDS,
    DCutController,
    DepthStats,
    DFlash2Drafter,
    DraftDepthController,
    MtpDrafter,
    NgramDrafter,
    SamDrafter,
    bind_df2_api,
    bind_mtp_api,
    bind_spec_api,
    encode_idiom_bank,
)

_MASK64 = (1 << 64) - 1


def _req_has_active_lora(r) -> bool:
    """Return True if request `r` has any active (non-zero) per-request LoRA adapter."""
    scales = getattr(r, "lora_scales", None)
    if scales:
        if isinstance(scales, dict):
            if any(abs(float(v)) > 1e-8 for v in scales.values()):
                return True
        else:
            return True
    return bool(getattr(r, "lora_key", 0))


class SpecScheduler(base._ContinuousBatchScheduler):
    spec_enabled = os.environ.get("AWZEAL_SPEC", "1") != "0"
    spec_drafter = os.environ.get("AWZEAL_SPEC_DRAFTER", "sam").strip().lower()
    _default_k = "16" if spec_drafter == "dflash2_copy" else ("8" if spec_drafter in _DFLASH2_DRAFTER_KINDS else "7")
    spec_k = max(2, min(16, int(os.environ.get("AWZEAL_SPEC_K", _default_k))))
    spec_min_ngram = int(os.environ.get("AWZEAL_SPEC_MIN_NGRAM", "2"))
    spec_max_ngram = int(os.environ.get("AWZEAL_SPEC_MAX_NGRAM", "4"))
    spec_max_batch = int(os.environ.get("AWZEAL_SPEC_MAX_BATCH", "1"))
    spec_idioms = os.environ.get("AWZEAL_SPEC_IDIOMS", "1") != "0"
    spec_depth_ctrl_env = os.environ.get("AWZEAL_SPEC_DEPTH_CONTROLLER", "").strip()
    _spec_ready = False

    def _spec_init(self) -> None:
        if self._spec_ready:
            return
        self._spec_ready = True
        self.spec_stats = {"spec_steps": 0, "drafted": 0, "accepted": 0, "emitted": 0, "plain_steps": 0,
                           "lora_skipped": 0,
                           "idiom_steps": 0, "mtp_steps": 0, "dflash2_steps": 0, "copy_steps": 0,
                           "free_k1_labels": 0, "free_k1_hits": 0,
                           "draft_gpu_s": 0.0, "spec_gpu_s": 0.0}
        self._spec_emit = (ctypes.c_int32 * 16)()
        self._c_spec_toks = (ctypes.c_int32 * 16)()
        self._c_spec_ple = (ctypes.c_int32 * (16 * self.engine.ple_n_heads))()
        self._host_logits_b = None
        self._idiom_bank = None
        self._dcut_shared = DCutController(r_min=2)
        if not os.environ.get("AWZEAL_SPEC_DRAFTER", "").strip():
            lib0 = self.engine.lib
            bind_mtp_api(lib0)
            bind_df2_api(lib0)
            if hasattr(lib0, "q4_mtp_is_ready") and int(lib0.q4_mtp_is_ready(self.engine.handle)) == 1:
                self.spec_drafter = "mtp"
            elif hasattr(lib0, "q4_df2_is_ready") and int(lib0.q4_df2_is_ready(self.engine.handle)) == 1:
                self.spec_drafter = "dflash2"
        self.use_depth_controller = (
            False
            if self.spec_drafter in _DFLASH2_DRAFTER_KINDS
            else (
                (self.spec_drafter in _DC_DRAFTER_KINDS)
                if not self.spec_depth_ctrl_env
                else (self.spec_depth_ctrl_env != "0")
            )
        )
        self._depth_stats = DepthStats(max(1, self.spec_k - 1)) if self.use_depth_controller else None
        if not self.spec_enabled:
            return
        lib = self.engine.lib
        if not hasattr(lib, "q4_spec_step"):
            print("[awzeal-spec] library has no q4_spec_* symbols -> speculation disabled", flush=True)
            self.spec_enabled = False
            return
        bind_spec_api(lib)
        rc = lib.q4_spec_init(self.engine.handle, self.spec_k)
        if rc != 0:
            print(f"[awzeal-spec] q4_spec_init rc={rc} -> speculation disabled", flush=True)
            self.spec_enabled = False
        else:
            if self.spec_drafter in _DFLASH2_DRAFTER_KINDS:
                bind_df2_api(lib)
                if not (hasattr(lib, "q4_df2_is_ready") and int(lib.q4_df2_is_ready(self.engine.handle)) == 1):
                    print(f"[awzeal-spec] drafter={self.spec_drafter} requested without loaded DFlash2 -> falling back to sam", flush=True)
                    self.spec_drafter = "sam"
            elif self.spec_drafter in ("mtp", "mtp_fixed", "mtp_sam", "mtp_dc", "mtp_v2", "mtp_sam_dc", "mtp_v2_sam"):
                bind_mtp_api(lib)
                if not (hasattr(lib, "q4_mtp_is_ready") and int(lib.q4_mtp_is_ready(self.engine.handle)) == 1):
                    print(f"[awzeal-spec] drafter={self.spec_drafter} requested without loaded .mtp.gguf -> falling back to sam", flush=True)
                    self.spec_drafter = "sam_dc" if self.use_depth_controller else "sam"
            if self.spec_idioms and self.spec_drafter in ("sam", "sam_dc", "mtp_sam", "mtp_sam_dc", "mtp_v2_sam") and hasattr(lib, "q4_sam_create"):
                self._idiom_bank = encode_idiom_bank(self.engine.tok)
            print(f"[awzeal-spec] enabled K={self.spec_k} drafter={self.spec_drafter} depth_controller={self.use_depth_controller}", flush=True)

    def _make_req_drafter(self, hint_len: int, slot: int = 0):
        if self.spec_drafter in _DFLASH2_DRAFTER_KINDS:
            return DFlash2Drafter(
                lib=self.engine.lib,
                handle=self.engine.handle,
                slot=slot,
                use_dcut=(self.spec_drafter in ("dflash2_dcut", "dflash2_copy")),
                use_climb7=(self.spec_drafter == "dflash2_copy"),
                dcut_shared=self._dcut_shared,
            )
        if self.spec_drafter in ("mtp", "mtp_fixed", "mtp_sam", "mtp_dc", "mtp_v2", "mtp_sam_dc", "mtp_v2_sam"):
            sam_assist = None
            sam_min_len = 8 if self.spec_drafter == "mtp_v2_sam" else 4
            if self.spec_drafter in ("mtp_sam", "mtp_sam_dc", "mtp_v2_sam"):
                sam_assist = SamDrafter(
                    lib=self.engine.lib,
                    min_ctx_len=2,
                    adaptive=True,
                    idiom_bank=(None if self.spec_drafter == "mtp_v2_sam" else self._idiom_bank),
                    max_ctx_hint=max(512, hint_len + 512),
                )
            c_adaptive = (self.spec_drafter not in ("mtp_fixed", "mtp_dc", "mtp_v2", "mtp_sam_dc", "mtp_v2_sam")) and not self.use_depth_controller
            return MtpDrafter(
                lib=self.engine.lib,
                handle=self.engine.handle,
                slot=slot,
                adaptive=c_adaptive,
                sam_assist=sam_assist,
                sam_min_len=sam_min_len,
            )
        if self.spec_drafter == "ngram":
            return NgramDrafter(self.spec_max_ngram, self.spec_min_ngram)
        return SamDrafter(
            lib=self.engine.lib,
            min_ctx_len=self.spec_min_ngram,
            adaptive=(self.spec_drafter != "sam_ungated") and not self.use_depth_controller,
            idiom_bank=(self._idiom_bank if self.spec_idioms and self.spec_drafter in ("sam", "sam_dc") else None),
            max_ctx_hint=max(512, hint_len + 512),
        )

    def _run_prefill_chunk(self, req, chunk: int, rng_counter: int):
        prev_len = len(req.hist)
        dt, rng_counter = super()._run_prefill_chunk(req, chunk, rng_counter)
        if self.spec_enabled and not _req_has_active_lora(req) and len(req.hist) > prev_len:
            ng = getattr(req, "_spec_ng", None)
            if ng is None:
                ng = self._make_req_drafter(len(req.prompt_ids) + req.max_new_tokens, slot=req.slot)
                ng.reset(req.hist)
                req._spec_ng = ng
            else:
                seen = getattr(ng, "n_seen", len(getattr(ng, "toks", ())))
                if seen < len(req.hist):
                    ng.append(req.hist[seen:])
        return dt, rng_counter

    def _finish_req(self, req, reason=None) -> None:
        ng = getattr(req, "_spec_ng", None)
        if ng is not None and hasattr(ng, "close"):
            ng.close()
            req._spec_ng = None
        if reason is None:
            super()._finish_req(req)
        else:
            super()._finish_req(req, reason)

    def scheduler_status(self):
        st = super().scheduler_status()
        if self._spec_ready:
            s = dict(self.spec_stats)
            s["alpha"] = round(s["accepted"] / max(1, s["drafted"]), 4)
            s["tokens_per_spec_step"] = round(s["emitted"] / max(1, s["spec_steps"]), 3)
            s["draft_gpu_s"] = round(s["draft_gpu_s"], 4)
            s["spec_gpu_s"] = round(s["spec_gpu_s"], 4)
            if self._depth_stats is not None:
                s["depth_controller"] = self._depth_stats.snapshot()
            st["speculative"] = {
                "enabled": self.spec_enabled,
                "k": self.spec_k,
                "drafter": self.spec_drafter,
                "use_depth_controller": getattr(self, "use_depth_controller", False),
                **s,
            }
        return st

    # ---------------------------------------------------------------- one speculative step for a single request
    def _spec_try_step(self, r, rng_counter: int):
        """Returns (handled, gpu_s, rng_counter, finished)."""
        # Fail-safe guard: never run speculative verification while any LoRA adapter is active on `r`.
        # `run_forward_spec()` in `src/cuda/awzeal_spec.cuh` currently only applies shared-expert LoRA
        # hooks (via `q4_launch_moe_routed_and_shared`) and omits Attn/SSM `q4_lora_apply_hook()` calls
        # plus LoRA-aware CUDA graph separation, which would produce half-unadapted verify logits.
        # TODO(awzeal-cuda): add `q4_lora_apply_hook()` + LoRA CUDA graph bypass in `src/cuda/awzeal_spec.cuh`
        # (and compile-verify with `nvcc`) before re-enabling speculative decoding under active LoRA:
        #   - `run_forward_spec()` L581: Q4_LORA_SSM_QKV_GATE after `L->attn_qkv_gate`
        #   - `run_forward_spec()` L595: Q4_LORA_SSM_OUT      after `L->ssm_out`
        #   - `run_forward_spec()` L598: Q4_LORA_ATTN_Q       after `L->attn_q`
        #   - `run_forward_spec()` L599: Q4_LORA_ATTN_K       after `L->attn_k`
        #   - `run_forward_spec()` L600: Q4_LORA_ATTN_V       after `L->attn_v`
        #   - `run_forward_spec()` L646: Q4_LORA_ATTN_OUTPUT  after `L->attn_output`
        #   - `spec_launch_forward()` L708-763: bypass or split cached CUDA graphs when `q4_lora_is_active(e)`
        #   - `q4_spec_self_draft_step()` L1034, L1044, L1046-1048, L1088: same 6 Attn/SSM hooks
        if _req_has_active_lora(r):
            if getattr(self, "_spec_ready", False) and hasattr(self, "spec_stats"):
                self.spec_stats["lora_skipped"] = self.spec_stats.get("lora_skipped", 0) + 1
            return False, 0.0, rng_counter, False
        ng = getattr(r, "_spec_ng", None)
        if ng is None:
            ng = self._make_req_drafter(len(r.hist) + r.max_new_tokens, slot=r.slot)
            ng.reset(r.hist)
            r._spec_ng = ng
        else:
            seen = getattr(ng, "n_seen", len(getattr(ng, "toks", ())))
            if seen < len(r.hist):
                ng.append(r.hist[seen:])
        ctrl = getattr(r, "_spec_ctrl", None)
        eff_temp = r.effective_gpu_temperature() if hasattr(r, "effective_gpu_temperature") else r.temperature
        if ctrl is None and getattr(self, "use_depth_controller", False) and self._depth_stats is not None and eff_temp <= 1e-5:
            ctrl = DraftDepthController(self._depth_stats, self.spec_k - 1, context=len(r.hist), exit_margin=1.02)
            r._spec_ctrl = ctrl
        room = r.max_new_tokens - len(r.gen_ids)
        if room <= 1:
            return False, 0.0, rng_counter, False
        copy_cycle = False
        full_draft: List[int] = []
        draft: List[int] = []
        draft_dt = 0.0
        k_verify = 0
        if ctrl is not None:
            if isinstance(ng, MtpDrafter) and ng._sam is not None:
                td0 = time.perf_counter()
                sd = ng.try_sam_propose(min(self.spec_k - 1, room - 1))
                if sd:
                    draft_dt = time.perf_counter() - td0
                    self.spec_stats["draft_gpu_s"] += draft_dt
                    sam_cap = (self.spec_k - 1) if ng._sam.last_n >= 12 else min(3, self.spec_k - 1)
                    draft = sd[:min(sam_cap, room - 1)]
                    full_draft = draft
                    k_verify = len(draft)
                    copy_cycle = True
            if not copy_cycle:
                k_verify, k_draft = ctrl.draft_plan(min(self.spec_k - 1, room - 1), cheap_extra_row=not isinstance(ng, MtpDrafter))
                if k_verify <= 0:
                    r._spec_plain_probe = True
                    return False, 0.0, rng_counter, False
                td0 = time.perf_counter()
                raw_d = ng.propose(k_draft, allow_sam=False) if isinstance(ng, MtpDrafter) else ng.propose(k_draft)
                draft_dt = time.perf_counter() - td0
                self.spec_stats["draft_gpu_s"] += draft_dt
                full_draft = list(raw_d[:k_draft])
                draft = full_draft[:k_verify]
        else:
            td0 = time.perf_counter()
            draft = ng.propose(min(self.spec_k - 1, room - 1))
            draft_dt = time.perf_counter() - td0
            self.spec_stats["draft_gpu_s"] += draft_dt
            full_draft = draft
            k_verify = len(draft)
        if not draft:
            r._spec_plain_probe = False
            return False, draft_dt, rng_counter, False
        eng, lib = self.engine, self.engine.lib
        toks = [r.next_tok] + [int(x) for x in draft]
        kw = len(toks)
        pos = len(r.hist) - 1
        ple_win = getattr(eng, "ple_ngram", 8)
        ple = eng.ple_rows_for_slice(r.hist[-ple_win:-1], toks)
        rng_counter = (rng_counter + 0x9E3779B97F4A7C15) & _MASK64
        c_toks = self._c_spec_toks
        for i in range(kw):
            c_toks[i] = toks[i]
        c_ple = self._c_spec_ple
        n_ple = len(ple)
        c_ple[:n_ple] = ple
        if hasattr(eng, "prepare_ple_carray"):
            eng.prepare_ple_carray(c_ple, n_ple)
        t0 = time.perf_counter()
        n = lib.q4_spec_step(eng.handle, r.slot, c_toks, pos, kw, eng.ple_ptr,
                             c_ple, eff_temp, r.top_p, rng_counter, self._spec_emit)
        dt = time.perf_counter() - t0
        if n <= 0:
            print(f"[awzeal-spec] q4_spec_step rc={n} -> plain decode for this step", flush=True)
            return False, dt, rng_counter, False
        ss = self.spec_stats
        ss["spec_steps"] += 1
        ss["drafted"] += kw - 1
        ss["accepted"] += n - 1
        ss["emitted"] += n
        ss["spec_gpu_s"] += dt
        src = getattr(ng, "last_source", 0)
        if src == 2:
            ss["idiom_steps"] += 1
        elif src == 3:
            ss["mtp_steps"] += 1
        elif src == 4:
            ss["dflash2_steps"] += 1
        elif src == 5:
            ss["dflash2_steps"] += 1
            ss["copy_steps"] += 1
        if hasattr(ng, "observe_timing"):
            ng.observe_timing(kw, dt * 1000.0)
        if hasattr(ng, "observe"):
            ng.observe(kw - 1, n - 1)
        if ctrl is not None:
            prev_lbl = ctrl.free_k1_labels
            prev_hit = ctrl.free_k1_hits
            if copy_cycle:
                ctrl.advance_context(n)
                ctrl.observe(kw - 1, n - 1, (draft_dt + dt) * 1000.0, time_sample=False)
            else:
                dt_d_steady = (
                    draft_dt * ((kw - 1) / float(len(full_draft)))
                    if (isinstance(ng, MtpDrafter) and len(full_draft) > (kw - 1) > 0)
                    else draft_dt
                )
                ctrl.note_block(full_draft, kw - 1, n - 1, int(self._spec_emit[n - 1]))
                ctrl.observe(kw - 1, n - 1, (dt_d_steady + dt) * 1000.0, time_sample=True)
            ss["free_k1_labels"] += ctrl.free_k1_labels - prev_lbl
            ss["free_k1_hits"] += ctrl.free_k1_hits - prev_hit
        self.stats["decode_steps"] += 1
        self.stats["decode_gpu_s"] += dt
        self.last_single_tps = round(n / max(dt, 1e-6), 2)
        self.last_batch_tps = self.last_single_tps
        self.last_batch_size = 1
        self._slot_info[r.slot]["pos"] = pos + n
        burst = [int(self._spec_emit[i]) for i in range(n)]
        if hasattr(self, "_emit_tokens_batch"):
            finished, n_kept = self._emit_tokens_batch(r, burst)
            r.decode_steps += n_kept + (1 if finished and n_kept < n else 0)
            if not finished and n_kept > 0:
                r.hist.extend(burst[:n_kept])
                r.next_tok = burst[n_kept - 1]
        else:
            finished = False
            for tok_id in burst:
                r.decode_steps += 1
                tok_id, budget_cut = self._apply_think_budget(r, tok_id)
                if self._emit_token(r, tok_id):
                    finished = True
                    break
                r.next_tok = tok_id
                r.hist.append(tok_id)
                if budget_cut:
                    break
        return True, dt, rng_counter, finished

    def _apply_think_budget(self, r, tok_id: int) -> tuple[int, bool]:
        """Enforce reasoning_budget with +96 grace tokens for open tool calls."""
        if r.in_think and self._think_end_id is not None:
            if tok_id == self._think_end_id:
                r.in_think = False
            else:
                r.think_tokens += 1
                if r.reasoning_budget > 0 and r.think_tokens >= r.reasoning_budget:
                    if base._has_unclosed_tool_call(r.emitted) and r.think_tokens < (r.reasoning_budget + 96):
                        pass
                    else:
                        r.in_think = False
                        return self._think_end_id, True
        return tok_id, False

    def _sample_host_row(self, logits_ptr, row_idx: int, greedy_id: int, r) -> int:
        return base._sample_from_logits(
            logits_ptr,
            row_idx,
            greedy_id,
            r.temperature,
            r.top_p,
            top_k=getattr(r, "top_k", 0),
            min_p=getattr(r, "min_p", 0.0),
            presence_penalty=getattr(r, "presence_penalty", 0.0),
            frequency_penalty=getattr(r, "frequency_penalty", 0.0),
            repetition_penalty=getattr(r, "repetition_penalty", 1.0),
            recent_ids=r.gen_ids,
            rng=getattr(r, "rng", None),
        )

    # ---------------------------------------------------------------- main loop (base loop + spec branch)
    def _run_loop(self) -> None:
        self._spec_init()
        eng = self.engine
        lib = eng.lib
        max_b = 16
        c_slots = (ctypes.c_int32 * max_b)()
        c_toks = (ctypes.c_int32 * max_b)()
        c_pos = (ctypes.c_int32 * max_b)()
        c_out = (ctypes.c_int32 * max_b)()
        c_temps = (ctypes.c_float * max_b)()
        c_top_ps = (ctypes.c_float * max_b)()
        c_seeds = (ctypes.c_uint64 * max_b)()
        c_ple_b = (ctypes.c_int32 * (max_b * eng.ple_n_heads))()
        rng_counter = int(time.time_ns()) & _MASK64

        while not self._stop_ev.is_set():
            self._admit_pending()
            self._prune_cancelled()
            if not self._prefilling and not self._decoding:
                self._bg_credit = 0.0
                with self._cv:
                    if not self._pending:
                        self._cv.wait(timeout=0.05)
                continue

            tick_gpu_s = 0.0
            pf = self._pick_prefill()
            if pf is not None:
                if base._is_interactive(pf) or not self._decoding:
                    dt, rng_counter = self._run_prefill_chunk(pf, self.prefill_chunk, rng_counter)
                    tick_gpu_s += dt
                    if not self._decoding:
                        self._bg_credit = 0.0
                elif self._bg_credit >= 0.0:
                    dt, rng_counter = self._run_prefill_chunk(pf, self.prefill_chunk_busy, rng_counter)
                    tick_gpu_s += dt
                    self._bg_credit -= dt

            if self._decoding:
                if len(self._decoding) > max_b:
                    self._decoding.sort(key=lambda r: (r.priority, r.seq_no))
                batch = self._decoding[:max_b]
                batch_len = len(batch)
                handled = False
                if self.spec_enabled and batch_len <= self.spec_max_batch and batch_len == 1:
                    r = batch[0]
                    if not (hasattr(r, "needs_host_sampling") and r.needs_host_sampling()):
                        handled, dt, rng_counter, finished = self._spec_try_step(r, rng_counter)
                        tick_gpu_s += dt
                        if handled:
                            if finished:
                                self._decoding.remove(r)
                                self._finish_req(r)
                            if any(not base._is_interactive(x) for x in self._prefilling):
                                share = (self.bg_prefill_share_interactive if base._is_interactive(r)
                                         else self.bg_prefill_share)
                                self._bg_credit = min(1.0, self._bg_credit + dt * share / (1.0 - share))
                if not handled:
                    if self._spec_ready:
                        self.spec_stats["plain_steps"] += 1
                    use_host_sample = any(hasattr(r, "needs_host_sampling") and r.needs_host_sampling() for r in batch)
                    for bi, r in enumerate(batch):
                        c_slots[bi] = r.slot
                        c_toks[bi] = r.next_tok
                        c_pos[bi] = len(r.hist) - 1
                        c_temps[bi] = r.effective_gpu_temperature() if hasattr(r, "effective_gpu_temperature") else r.temperature
                        c_top_ps[bi] = r.top_p
                        rng_counter = (rng_counter + 0x9E3779B97F4A7C15) & _MASK64
                        c_seeds[bi] = rng_counter
                        prows = eng.ple_rows_for_step(r.hist[-getattr(eng, "ple_ngram", 8):])
                        base_p = bi * eng.ple_n_heads
                        for j, rv in enumerate(prows):
                            c_ple_b[base_p + j] = rv
                    if hasattr(eng, "prepare_ple_carray"):
                        eng.prepare_ple_carray(c_ple_b, batch_len * eng.ple_n_heads)
                    t_step0 = time.perf_counter()
                    if use_host_sample:
                        if self._host_logits_b is None:
                            self._host_logits_b = (ctypes.c_float * (max_b * base._VOCAB))()
                        rc = lib.q4_batch_decode(eng.handle, batch_len, c_slots, c_toks, c_pos, eng.ple_ptr, c_ple_b,
                                                 c_out, self._host_logits_b)
                    else:
                        rc = lib.q4_batch_decode_sampled(eng.handle, batch_len, c_slots, c_toks, c_pos, eng.ple_ptr, c_ple_b,
                                                         c_temps, c_top_ps, c_seeds, c_out)
                    step_s = max(1e-6, time.perf_counter() - t_step0)
                    tick_gpu_s += step_s
                    self.stats["decode_steps"] += 1
                    self.stats["decode_gpu_s"] += step_s
                    if rc != 0:
                        for r in list(batch):
                            self._decoding.remove(r)
                            r.out_q.put(("error", f"Batch decode failed (rc={rc})"))
                            self._finish_req(r, "error")
                        continue
                    if batch_len == 1:
                        self.last_single_tps = round(1.0 / step_s, 2)
                    self.last_batch_tps = round(batch_len / step_s, 2)
                    self.last_batch_size = batch_len
                    if any(not base._is_interactive(r) for r in self._prefilling):
                        share = (self.bg_prefill_share_interactive
                                 if any(base._is_interactive(r) for r in self._decoding) else self.bg_prefill_share)
                        self._bg_credit = min(1.0, self._bg_credit + step_s * share / (1.0 - share))
                    still_alive: List = []
                    for bi, r in enumerate(batch):
                        r.decode_steps += 1
                        self._slot_info[r.slot]["pos"] = len(r.hist)
                        greedy_id = int(c_out[bi])
                        eff_t = r.effective_gpu_temperature() if hasattr(r, "effective_gpu_temperature") else r.temperature
                        if use_host_sample and ((hasattr(r, "needs_host_sampling") and r.needs_host_sampling()) or eff_t > 1e-5):
                            tok_id = self._sample_host_row(self._host_logits_b, bi, greedy_id, r)
                        else:
                            tok_id = greedy_id
                        ctrl = getattr(r, "_spec_ctrl", None)
                        if ctrl is not None and batch_len == 1:
                            ctrl.note_block([], 0, 0, tok_id)
                            ctrl.observe(0, 0, step_s * 1000.0, time_sample=bool(getattr(r, "_spec_plain_probe", False)))
                            r._spec_plain_probe = False
                        tok_id, _ = self._apply_think_budget(r, tok_id)
                        if self._emit_token(r, tok_id):
                            self._finish_req(r)
                        else:
                            r.next_tok = tok_id
                            r.hist.append(tok_id)
                            still_alive.append(r)
                    self._decoding = still_alive + self._decoding[max_b:]
            if tick_gpu_s > self.stats["max_tick_gpu_s"]:
                self.stats["max_tick_gpu_s"] = tick_gpu_s


def main() -> int:
    base._ContinuousBatchScheduler = SpecScheduler
    return base.main()


if __name__ == "__main__":
    sys.exit(main())
