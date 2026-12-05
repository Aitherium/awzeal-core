"""Hard-oracle test suite for all 8 awzeal-nitrous pillars (C99/AVX2 DSP + orchestration)."""

from __future__ import annotations

import io
import math
import time
import wave

import numpy as np
import pytest

from awzeal_nitrous import (
    AmbientArbiter,
    BrierTurnCalibrator,
    EpisodicVisionMemory,
    IncrementalRantTracker,
    NitrousDSP,
    NitrousSessionStore,
    SpeculativeProbePlanner,
    TruthGroundingGate,
    VoiceprintLock,
    compute_fused_eot_probability,
    detect_text_repetition,
    float32_to_pcm16,
    nitrous_global_status,
)


def _make_wav(arr: np.ndarray, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(float32_to_pcm16(arr))
    return buf.getvalue()


def test_p1_c_native_aec_cancels_room_echo_and_stays_sub_millisecond():
    dsp = NitrousDSP(sample_rate=16000, aec_taps=512)
    try:
        assert dsp.backend == "c_native", f"expected c_native, got {dsp.backend}"
        rng = np.random.default_rng(7)
        sr_far = 24000
        far_24k = (0.35 * rng.standard_normal(int(sr_far * 1.5))).astype(np.float32)
        pushed = dsp.feed_far_end_wav(_make_wav(far_24k, sr_far))
        assert pushed >= 23000

        # Build matching linearly-interpolated 16kHz delayed room impulse response
        xp = np.arange(len(far_24k), dtype=np.float64)
        xq = np.arange(int(16000 * 1.5), dtype=np.float64) * (sr_far / 16000.0)
        far_16k = np.interp(xq, xp, far_24k).astype(np.float32)
        delay = 192  # 12 ms room acoustic path
        echo = np.zeros_like(far_16k)
        echo[delay:] = 0.55 * far_16k[:-delay] + 0.14 * np.roll(far_16k, 7)[:-delay]

        erles = []
        t0 = time.monotonic()
        frames = 0
        for i in range(0, len(echo) - 512, 512):
            pcm = float32_to_pcm16(echo[i : i + 512])
            _, aec, _ = dsp.process_mic_pcm16(pcm, enable_aec=True, enable_prosody=True)
            frames += 1
            if i >= 16000:
                erles.append(aec["erle_db"])
        ms_per_frame = (time.monotonic() - t0) * 1000.0 / max(1, frames)
        avg_erle = float(np.mean(erles))
        assert avg_erle > 20.0, f"ERLE too low: {avg_erle:.1f} dB"
        assert ms_per_frame < 1.2, f"DSP too slow: {ms_per_frame:.3f} ms/frame"
    finally:
        dsp.close()


def test_p2_incremental_rant_tracker_locks_prefixes_and_bounds_tail():
    tr = IncrementalRantTracker(sample_rate=16000, max_tail_s=6.0, overlap_s=1.0)
    # 7 seconds of PCM16
    pcm_7s = b"\x00\x00" * (7 * 16000)
    tail1, off1 = tr.slice_tail_pcm16(pcm_7s)
    assert off1 == 0 and len(tail1) == len(pcm_7s)

    tr.update_tail_transcript("first check the dgx spark node and then look at node two", 4 * 16000)
    full, locked = tr.update_tail_transcript(
        "first check the dgx spark node and then look at node two plus verify thermal headroom",
        7 * 16000,
    )
    assert locked != ""
    assert "first check the dgx spark node" in full
    assert tr.confirmed_sample_offset == 6 * 16000  # 7s - 1s overlap
    tail2, off2 = tr.slice_tail_pcm16(pcm_7s)
    assert off2 == 6 * 16000 * 2
    assert len(tail2) == 1 * 16000 * 2  # bounded O(1) tail!
    cand = tr.kv_warm_candidate()
    assert len(cand) >= 24
    tr.mark_kv_warmed(cand, reused_tokens=42)
    assert tr.kv_warm_candidate() == ""
    assert tr.kv_reused_tokens_total == 42


def test_p3_prosody_slope_and_voiceprint_lock():
    dsp = NitrousDSP(sample_rate=16000)
    try:
        t = np.arange(512, dtype=np.float32) / 16000.0
        fall_p = {}
        for f in np.linspace(165.0, 105.0, 12):
            sig = (0.25 * np.sin(2 * math.pi * f * t) + 0.12 * np.sin(4 * math.pi * f * t)).astype(np.float32)
            _, _, fall_p = dsp.process_mic_pcm16(float32_to_pcm16(sig), enable_aec=False, enable_prosody=True)
        dsp.reset()
        rise_p = {}
        for f in np.linspace(110.0, 185.0, 12):
            sig = (0.25 * np.sin(2 * math.pi * f * t) + 0.12 * np.sin(4 * math.pi * f * t)).astype(np.float32)
            _, _, rise_p = dsp.process_mic_pcm16(float32_to_pcm16(sig), enable_aec=False, enable_prosody=True)

        assert fall_p["f0_slope_hz_per_s"] < -40.0
        assert rise_p["f0_slope_hz_per_s"] > 40.0
        assert fall_p["eot_prosody_score"] > rise_p["eot_prosody_score"] + 0.25

        # Voiceprint lock: same speaker vs intruder speaker
        tt = np.arange(16000, dtype=np.float32) / 16000.0
        owner1 = (0.25 * np.sin(2 * math.pi * 135 * tt) + 0.20 * np.sin(2 * math.pi * 680 * tt) + 0.12 * np.sin(2 * math.pi * 1450 * tt)).astype(np.float32)
        owner2 = (0.18 * np.sin(2 * math.pi * 138 * tt + 0.4) + 0.15 * np.sin(2 * math.pi * 690 * tt) + 0.09 * np.sin(2 * math.pi * 1460 * tt)).astype(np.float32)
        other = (0.25 * np.sin(2 * math.pi * 265 * tt) + 0.22 * np.sin(2 * math.pi * 2400 * tt) + 0.18 * np.sin(2 * math.pi * 3900 * tt)).astype(np.float32)

        vp = VoiceprintLock(mode="strict", threshold=0.78)
        r0 = vp.verify_or_enroll(dsp.extract_voiceprint(float32_to_pcm16(owner1)), duration_s=1.0)
        assert r0["accepted"] and r0["enrolled"]
        r1 = vp.verify_or_enroll(dsp.extract_voiceprint(float32_to_pcm16(owner2)), duration_s=1.0)
        assert r1["accepted"] and r1["similarity"] > 0.90
        r2 = vp.verify_or_enroll(dsp.extract_voiceprint(float32_to_pcm16(other)), duration_s=1.0)
        assert not r2["accepted"] and r2["similarity"] < 0.78
    finally:
        dsp.close()


def test_p4_speculative_probe_planner_tiers_and_dedupe():
    pl = SpeculativeProbePlanner()
    p1 = pl.plan("hey check the git status and fleet spark nodes, then fix the relay")
    assert "git_status" in p1["new_probes"] and "fleet_health" in p1["new_probes"]
    assert p1["tier"] == 1 and not p1["requires_approval"]

    # Second tick on same rant does NOT duplicate already-fired Tier-0 probes
    p2 = pl.plan("hey check the git status and fleet spark nodes, then deploy to prod")
    assert "git_status" not in p2["new_probes"]
    assert p2["tier"] == 2 and p2["requires_approval"] and "deploy" in p2["irreversible_verbs"]


def test_p5_episodic_vision_memory_and_privacy_shutter():
    evm = EpisodicVisionMemory(max_entries=8, ttl_s=300.0)
    f1 = b"\xff\xd8" + bytes([i % 251 for i in range(4096)])
    f2 = b"\xff\xd8" + bytes([(i * 7 + 90) % 251 for i in range(4096)])
    e1 = evm.record_frame_event("screen", f1, summary="VS Code showing TypeError on line 42", min_interval_s=0.0)
    assert e1 is not None
    # Close webcam shutter -> incoming webcam frame MUST be dropped
    st = evm.set_shutter(webcam=False)
    assert st == {"screen": True, "webcam": False}
    assert evm.record_frame_event("webcam", f2, summary="should be dropped", min_interval_s=0.0) is None
    ctx = evm.format_context_block()
    assert "TypeError on line 42" in ctx and "should be dropped" not in ctx


def test_p6_waveform_qa_repetition_and_truth_grounding():
    dsp = NitrousDSP(sample_rate=16000)
    try:
        tt = np.arange(16000, dtype=np.float32) / 16000.0
        clean = (0.25 * np.sin(2 * math.pi * 220 * tt)).astype(np.float32)
        clean[-1200:] *= np.linspace(1.0, 0.0, 1200, dtype=np.float32)
        assert dsp.verify_wav_qa(_make_wav(clean, 16000), "All nodes are healthy.")["ok"] is True

        # Abrupt mid-word TRT truncation
        trunc = (0.35 * np.sin(2 * math.pi * 220 * tt)).astype(np.float32)
        res_t = dsp.verify_wav_qa(_make_wav(trunc, 16000), "All nodes are healthy.")
        assert res_t["ok"] is False and "truncated" in res_t["reasons"]

        # Stuttered repetition guard
        assert detect_text_repetition("checking the spark node checking the spark node right now") != ""
        assert detect_text_repetition("Spark and 5090 are both green.") == ""

        # Truth grounding gate blocks unverified "it's live" while Plane 2 is pending/failed
        gate = TruthGroundingGate()
        gate.update_action("deploy_1", status="pending")
        out_txt, info = gate.gate_spoken_text("Done — it's deployed and all done.")
        assert info["triggered"] is True and "still running" in out_txt
        gate.update_action("deploy_1", status="done", ok=True)
        out_ok, info_ok = gate.gate_spoken_text("Done — it's deployed.")
        assert info_ok["triggered"] is False and out_ok == "Done — it's deployed."
    finally:
        dsp.close()


def test_p7_resumable_session_continuity_store():
    store = NitrousSessionStore(max_sessions=8, ttl_s=60.0)
    tok = store.register("nitrous-abc123")
    store.save("nitrous-abc123", tok, {"history": [{"role": "user", "content": "rant part 1"}], "ambient": "public"})
    assert store.resume("nitrous-abc123", "wrong-token") is None
    restored = store.resume("nitrous-abc123", tok)
    assert restored is not None and restored["ambient"] == "public"
    assert restored["history"][0]["content"] == "rant part 1"


def test_p8_ambient_arbiter_and_brier_turn_calibration():
    amb = AmbientArbiter("public")
    bc = amb.route_backchannel(actionable=True)
    assert bc["speak_audio"] is False and bc["emit_haptic"] is True and bc["haptic_pattern"] == "acting"
    amb.set_mode("open")
    assert amb.route_backchannel(actionable=False)["speak_audio"] is True

    cal = BrierTurnCalibrator(premature_window_s=2.0)
    cal.on_commit(0.80)
    # User immediately barges in -> premature commit -> hangover widens (+120 ms)
    assert cal.on_user_speech_start() is True
    assert cal.hangover_delta_ms == 120
    assert cal.premature_commits == 1
    assert cal.brier_score() == pytest.approx(0.64, abs=1e-3)

    # Fused EOT score favors falling prosody + COMMIT over rising prosody + HOLD
    p_hi = compute_fused_eot_probability(text_decision="COMMIT", prosody_eot=0.85, pause_ms=900, hangover_ms=900, actionable=True)
    p_lo = compute_fused_eot_probability(text_decision="HOLD", prosody_eot=0.20, pause_ms=300, hangover_ms=900, actionable=False)
    assert p_hi > p_lo + 0.45

    st = nitrous_global_status()
    assert st["ok"] is True and st["dsp_backend"] == "c_native" and len(st["pillars"]) == 8
