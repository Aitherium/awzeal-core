#!/usr/bin/env python3
"""convert_stillness_to_gguf.py — recurrent_bridge_wm.pt -> *.anima-stillness.gguf (+ round-trip proof).

Converts a Level 2 Recurrent-Depth Bridge checkpoint produced by AitherOS
``lib/training/aithercore_recurrent_bridge.py`` (keys: config, core_start, core_end, bridge,
wm_head, core_loras) into the native awzeal Anima Stillness sidecar. Every tensor keeps its
source dtype (BF16 bridge / LoRA, F32 world-model head) so the sidecar is bit-identical to the
checkpoint; after writing, the file is re-parsed and every tensor is byte-compared against the
checkpoint (fail-closed on any mismatch).

Usage:
    python3 tools/convert_stillness_to_gguf.py \\
        --input  /var/home/wzns/experiments/level2_recurrent_bridge/recurrent_bridge_wm.pt \\
        --output recurrent_bridge_wm.anima-stillness.gguf \\
        --expect-sha256 bb1d82068d92bd0242a0ee4c9b7a2d1b966960ef2f67843d92488a7cda74b77a

    # numpy-only synthetic zero-init sidecar (no torch) for native unit tests
    python3 tools/convert_stillness_to_gguf.py --synthetic-zero-init --output /tmp/zero.anima-stillness.gguf
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
from awzeal_stillness_gguf import (  # noqa: E402
    BRIDGE_TENSORS,
    GGML_TYPE_BF16,
    GGML_TYPE_F32,
    LORA_PROJS,
    STILLNESS_ARCH,
    STILLNESS_SUFFIX,
    WM_TENSORS,
    GgufTensorData,
    lora_tensor_name,
    make_synthetic_zero_init,
    read_gguf,
    sha256_file,
    stillness_metadata,
    write_gguf,
)


def _torch_to_raw(t: Any) -> tuple[int, np.ndarray]:
    import torch

    t = t.detach().cpu().contiguous()
    if t.dtype == torch.bfloat16:
        return GGML_TYPE_BF16, t.view(torch.int16).numpy().view(np.uint16).copy()
    if t.dtype == torch.float32:
        return GGML_TYPE_F32, t.numpy().copy()
    raise ValueError(f"unsupported checkpoint dtype {t.dtype}")


def convert(
    input_path: Path,
    output_path: Path,
    expect_sha256: Optional[str],
    num_layers: Optional[int],
) -> Dict[str, Any]:
    import torch

    src_sha = sha256_file(input_path)
    src_bytes = input_path.stat().st_size
    if expect_sha256 and src_sha != expect_sha256.lower():
        raise SystemExit(f"FAIL: source sha256 {src_sha} != expected {expect_sha256}")

    ck = torch.load(str(input_path), map_location="cpu", weights_only=False)
    for key in ("config", "core_start", "core_end", "bridge", "wm_head", "core_loras"):
        if key not in ck:
            raise SystemExit(f"FAIL: checkpoint missing key {key!r}")
    cfg = ck["config"]
    core_start, core_end = int(ck["core_start"]), int(ck["core_end"])
    bridge_sd, wm_sd, loras = ck["bridge"], ck["wm_head"], ck["core_loras"]

    if num_layers is None:
        receipt = input_path.parent / "level2_receipt.json"
        if receipt.is_file():
            num_layers = int(json.loads(receipt.read_text()).get("num_layers", 0))
        else:
            num_layers = 0

    hidden = int(bridge_sd["norm_prev.weight"].shape[0])
    bottleneck = int(bridge_sd["down.weight"].shape[0])
    latent = int(wm_sd["encoder.1.weight"].shape[0])
    halt_hidden = int(wm_sd["halt_head.0.weight"].shape[0])
    max_loops = int(cfg["max_loops"])
    if tuple(bridge_sd["step_embed.weight"].shape) != (max_loops + 1, hidden):
        raise SystemExit("FAIL: step_embed shape inconsistent with max_loops/hidden")
    if tuple(wm_sd["halt_head.0.weight"].shape) != (halt_hidden, latent + 2):
        raise SystemExit("FAIL: halt head input != latent_dim + 2")
    n_core = core_end - core_start
    if len(loras) != n_core * len(LORA_PROJS):
        raise SystemExit(f"FAIL: {len(loras)} LoRAs != {n_core} core layers x {len(LORA_PROJS)} projs")

    # RMSNorm(eps=None) resolves to torch.finfo(input.dtype).eps at runtime: the bridge sees the
    # spine's hidden dtype (bridge params dtype), the WM head always runs on .float() inputs.
    bridge_dtype = bridge_sd["norm_prev.weight"].dtype
    bridge_eps = float(torch.finfo(bridge_dtype).eps)
    wm_eps = float(torch.finfo(torch.float32).eps)

    tensors: List[GgufTensorData] = []
    source_raw: Dict[str, np.ndarray] = {}

    def _add(name: str, t: Any) -> None:
        gtype, raw = _torch_to_raw(t)
        shape = tuple(int(s) for s in t.shape)
        data = raw.reshape(shape) if shape else raw.reshape(1)
        tensors.append(GgufTensorData(name, gtype, shape, data))
        source_raw[name] = data.reshape(-1)

    for src_key, name in BRIDGE_TENSORS:
        _add(name, bridge_sd[src_key])
    for src_key, name in WM_TENSORS:
        _add(name, wm_sd[src_key])
    rank = int(loras[0]["a"].shape[0])
    for i, lo in enumerate(loras):
        layer = core_start + i // len(LORA_PROJS)
        proj = LORA_PROJS[i % len(LORA_PROJS)]
        a, b = lo["a"], lo["b"]
        if a.shape[0] != rank or b.shape[1] != rank:
            raise SystemExit(f"FAIL: LoRA {i} rank mismatch")
        _add(lora_tensor_name(layer, proj, "a"), a)
        _add(lora_tensor_name(layer, proj, "b"), b)

    meta = stillness_metadata(
        name=f"anima-stillness:{cfg['model_id']}",
        base_model_id=str(cfg["model_id"]),
        hidden_size=hidden,
        bottleneck=bottleneck,
        latent_dim=latent,
        halt_hidden=halt_hidden,
        trained_max_loops=max_loops,
        core_start=core_start,
        core_end=core_end,
        num_layers=int(num_layers),
        lora_rank=rank,
        lora_alpha=float(cfg["lora_alpha"]),
        lora_count=len(loras),
        halt_prob_threshold=float(cfg["halt_prob_threshold"]),
        abstain_prob_threshold=float(cfg["abstain_prob_threshold"]),
        jepa_energy_threshold=float(cfg["jepa_energy_threshold"]),
        abstain_energy_mult=1.6,
        bridge_rms_eps=bridge_eps,
        wm_rms_eps=wm_eps,
        bridge_dtype={torch.bfloat16: "bf16", torch.float32: "f32"}[bridge_dtype],
        source_sha256=src_sha,
        source_bytes=src_bytes,
        source_format="aithercore_recurrent_bridge.pt",
    )
    out_sha = write_gguf(output_path, meta, tensors)

    # ---- round-trip proof: re-parse and byte-compare every tensor against the checkpoint
    g = read_gguf(output_path)
    mismatches = []
    if g.metadata.get("general.architecture") != STILLNESS_ARCH:
        mismatches.append("general.architecture")
    if g.metadata.get("anima_stillness.source.sha256") != src_sha:
        mismatches.append("source.sha256")
    if len(g.tensor_order) != len(tensors):
        mismatches.append(f"tensor_count {len(g.tensor_order)} != {len(tensors)}")
    for t in tensors:
        got = g.tensors.get(t.name)
        if got is None or got.ggml_type != t.ggml_type:
            mismatches.append(f"{t.name}: missing/type")
            continue
        if not np.array_equal(np.asarray(got.data).reshape(-1).view(np.uint8),
                              source_raw[t.name].view(np.uint8)):
            mismatches.append(f"{t.name}: bytes differ")
    disk_sha = sha256_file(output_path)
    if disk_sha != out_sha:
        mismatches.append("on-disk sha256 differs from streamed sha256")
    receipt = {
        "source": str(input_path),
        "source_bytes": src_bytes,
        "source_sha256": src_sha,
        "output": str(output_path),
        "output_bytes": output_path.stat().st_size,
        "output_sha256": disk_sha,
        "tensors": len(tensors),
        "tensor_bytes": int(sum(t.nbytes() for t in tensors)),
        "lora_count": len(loras),
        "hidden_size": hidden,
        "core_range": [core_start, core_end],
        "bridge_dtype": g.metadata["anima_stillness.bridge_dtype"],
        "bridge_rms_eps": bridge_eps,
        "wm_rms_eps": wm_eps,
        "round_trip_bit_exact": not mismatches,
        "mismatches": mismatches,
    }
    if mismatches:
        print(json.dumps(receipt, indent=2))
        raise SystemExit("FAIL: round-trip mismatch")
    return receipt


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--expect-sha256", default=None)
    p.add_argument("--num-layers", type=int, default=None)
    p.add_argument("--synthetic-zero-init", action="store_true")
    p.add_argument("--synthetic-trained-like", action="store_true")
    p.add_argument("--receipt", type=Path, default=None, help="write JSON receipt here")
    args = p.parse_args(argv)

    if not str(args.output).endswith(STILLNESS_SUFFIX):
        print(f"WARN: output should end with {STILLNESS_SUFFIX}", file=sys.stderr)
    if args.synthetic_zero_init or args.synthetic_trained_like:
        sha = make_synthetic_zero_init(args.output, trained_like=args.synthetic_trained_like)
        receipt: Dict[str, Any] = {"output": str(args.output), "output_sha256": sha, "synthetic": True}
    else:
        if args.input is None:
            p.error("--input is required unless --synthetic-* is given")
        receipt = convert(args.input, args.output, args.expect_sha256, args.num_layers)
    text = json.dumps(receipt, indent=2)
    print(text)
    if args.receipt:
        args.receipt.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
