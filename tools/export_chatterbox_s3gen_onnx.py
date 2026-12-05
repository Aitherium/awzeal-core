#!/usr/bin/env python3
"""export_chatterbox_s3gen_onnx.py — Ultra-low-RAM (<900 MB peak) offline ONNX
exporter for ResembleAI/chatterbox-turbo S3Gen MeanFlow + HiFT-GAN vocoder.

Supports `--only {enc,est,f0,hift}` so each submodel loads ONLY its own weights
on CPU (staying comfortably inside the 2 GiB /machine.slice cgroup limit):
  - enc:  ~55 MB weights -> s3gen_enc.onnx
  - est:  ~380 MB weights -> s3gen_est.onnx (1 Euler step, zero weight dup)
  - f0:   ~5 MB weights -> s3gen_f0.onnx
  - hift: ~79 MB weights -> s3gen_hift.onnx + s3gen_msource.json
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize
from safetensors import safe_open


def _remove_all_weight_norm(module: nn.Module) -> int:
    count = 0
    for m in module.modules():
        if parametrize.is_parametrized(m, "weight"):
            parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)
            count += 1
        elif hasattr(m, "weight_g") and hasattr(m, "weight_v"):
            torch.nn.utils.remove_weight_norm(m)
            count += 1
    return count


def _patch_fp16_safe_mask_to_bias() -> None:
    import chatterbox.models.s3gen.decoder as dec_mod

    def _safe_mask_to_bias(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return torch.where(
            mask,
            torch.zeros((), dtype=dtype, device=mask.device),
            torch.full((), -1.0e4, dtype=dtype, device=mask.device),
        )

    dec_mod.mask_to_bias = _safe_mask_to_bias


class StaticRelPosEnc(nn.Module):
    def __init__(self, orig: nn.Module, max_len: int = 1600) -> None:
        super().__init__()
        self.d_model = int(orig.d_model)
        self.xscale = float(orig.xscale)
        pe_pos = torch.zeros(max_len, self.d_model, dtype=torch.float32)
        pe_neg = torch.zeros(max_len, self.d_model, dtype=torch.float32)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2, dtype=torch.float32) * -(math.log(10000.0) / self.d_model)
        )
        pe_pos[:, 0::2] = torch.sin(position * div_term)
        pe_pos[:, 1::2] = torch.cos(position * div_term)
        pe_neg[:, 0::2] = torch.sin(-position * div_term)
        pe_neg[:, 1::2] = torch.cos(-position * div_term)
        pe = torch.cat([torch.flip(pe_pos, [0]).unsqueeze(0), pe_neg[1:].unsqueeze(0)], dim=1)
        self.register_buffer("pe", pe)
        self.center = max_len - 1

    def forward(self, x: torch.Tensor, offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        t = x.size(1)
        pos_emb = self.pe[:, self.center - t + 1 : self.center + t]
        return x * self.xscale, pos_emb


class S3GenEncExport(nn.Module):
    def __init__(self, input_embedding: nn.Module, spk_layer: nn.Module, encoder: nn.Module, encoder_proj: nn.Module) -> None:
        super().__init__()
        self.input_embedding = input_embedding
        self.spk_embed_affine_layer = spk_layer
        self.encoder = encoder
        self.encoder_proj = encoder_proj
        self.encoder.embed.pos_enc = StaticRelPosEnc(self.encoder.embed.pos_enc, max_len=1600)
        self.encoder.up_embed.pos_enc = StaticRelPosEnc(self.encoder.up_embed.pos_enc, max_len=2048)

    def forward(
        self,
        speech_tokens: torch.Tensor,
        prompt_token: torch.Tensor,
        prompt_feat: torch.Tensor,
        embedding: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = F.normalize(embedding, dim=1)
        spks = self.spk_embed_affine_layer(emb)
        tokens = torch.cat([prompt_token, speech_tokens], dim=1)
        xs = self.input_embedding(tokens)

        enc = self.encoder
        mask1 = torch.ones((1, 1, xs.size(1)), dtype=torch.bool, device=xs.device)
        xs, pos_emb1, mask1 = enc.embed(xs, mask1)
        xs = enc.pre_lookahead_layer(xs)
        for layer in enc.encoders:
            xs, mask1, _, _ = layer(xs, mask1, pos_emb1, mask1)

        xs = xs.transpose(1, 2).contiguous()
        xs = F.interpolate(xs, scale_factor=2.0, mode="nearest")
        xs = F.pad(xs, (4, 0), value=0.0)
        xs = enc.up_layer.conv(xs)
        xs = xs.transpose(1, 2).contiguous()

        mask2 = torch.ones((1, 1, xs.size(1)), dtype=torch.bool, device=xs.device)
        xs, pos_emb2, mask2 = enc.up_embed(xs, mask2)
        for layer in enc.up_encoders:
            xs, mask2, _, _ = layer(xs, mask2, pos_emb2, mask2)
        xs = enc.after_norm(xs)

        h = self.encoder_proj(xs)
        mu = h.transpose(1, 2).contiguous()
        mel_len1 = prompt_feat.shape[1]
        mel_len2 = h.shape[1] - mel_len1
        zeros_tail = torch.zeros(1, 80, mel_len2, dtype=h.dtype, device=h.device)
        conds = torch.cat([prompt_feat.transpose(1, 2), zeros_tail], dim=2)
        return mu, spks, conds


class S3GenEstExport(nn.Module):
    def __init__(self, estimator: nn.Module) -> None:
        super().__init__()
        self.estimator = estimator

    def forward(
        self,
        x: torch.Tensor,
        mu: torch.Tensor,
        spks: torch.Tensor,
        conds: torch.Tensor,
        t: torch.Tensor,
        r: torch.Tensor,
    ) -> torch.Tensor:
        mask = torch.ones(1, 1, x.shape[2], dtype=x.dtype, device=x.device)
        return self.estimator(x, mask=mask, mu=mu, t=t, spks=spks, cond=conds, r=r)


class HiFTDecodeExport(nn.Module):
    def __init__(self, mel2wav: nn.Module) -> None:
        super().__init__()
        self.mel2wav = mel2wav
        n_fft = int(mel2wav.istft_params["n_fft"])
        hop = int(mel2wav.istft_params["hop_len"])
        self.n_fft = n_fft
        self.hop = hop
        n_freq = n_fft // 2 + 1
        win = mel2wav.stft_window.detach().cpu().float().numpy()
        n = np.arange(n_fft, dtype=np.float64)[None, :]
        k = np.arange(n_freq, dtype=np.float64)[:, None]
        angles = 2.0 * math.pi * k * n / float(n_fft)
        cos_w = (np.cos(angles) * win[None, :]).astype(np.float32)
        sin_w = (-np.sin(angles) * win[None, :]).astype(np.float32)
        basis = np.concatenate([cos_w, sin_w], axis=0)[:, None, :]
        self.register_buffer("stft_basis", torch.from_numpy(basis))

    def forward(self, mel: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        pad = self.n_fft // 2
        s_stft = F.conv1d(F.pad(source, (pad, pad), mode="reflect"), self.stft_basis, stride=self.hop)
        m = self.mel2wav
        x = m.conv_pre(mel)
        for i in range(m.num_upsamples):
            x = F.leaky_relu(x, m.lrelu_slope)
            x = m.ups[i](x)
            if i == m.num_upsamples - 1:
                x = m.reflection_pad(x)
            si = m.source_downs[i](s_stft)
            si = m.source_resblocks[i](si)
            x = x + si
            xs = m.resblocks[i * m.num_kernels](x)
            for j in range(1, m.num_kernels):
                xs = xs + m.resblocks[i * m.num_kernels + j](x)
            x = xs / float(m.num_kernels)
        x = F.leaky_relu(x)
        return m.conv_post(x)


def _load_prefix(weights_path: str, prefix: str) -> dict[str, torch.Tensor]:
    sd = {}
    with safe_open(weights_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith(prefix):
                sd[k[len(prefix):]] = f.get_tensor(k)
    return sd


def export_enc(weights: str, out_dir: Path) -> None:
    from chatterbox.models.s3gen.transformer.upsample_encoder import UpsampleConformerEncoder
    t0 = time.monotonic()
    input_emb = nn.Embedding(6561, 512)
    spk_layer = nn.Linear(192, 80)
    encoder = UpsampleConformerEncoder(
        output_size=512, attention_heads=8, linear_units=2048, num_blocks=6,
        dropout_rate=0.1, positional_dropout_rate=0.1, attention_dropout_rate=0.1,
        normalize_before=True, input_layer="linear", pos_enc_layer_type="rel_pos_espnet",
        selfattention_layer_type="rel_selfattn", input_size=512,
        use_cnn_module=False, macaron_style=False,
    )
    encoder_proj = nn.Linear(512, 80)
    input_emb.load_state_dict(_load_prefix(weights, "flow.input_embedding."), strict=True)
    spk_layer.load_state_dict(_load_prefix(weights, "flow.spk_embed_affine_layer."), strict=True)
    encoder.load_state_dict(_load_prefix(weights, "flow.encoder."), strict=True)
    encoder_proj.load_state_dict(_load_prefix(weights, "flow.encoder_proj."), strict=True)
    mod = S3GenEncExport(input_emb, spk_layer, encoder, encoder_proj).eval()
    gc.collect()

    st = torch.randint(0, 6561, (1, 16), dtype=torch.long)
    pt = torch.randint(0, 6561, (1, 250), dtype=torch.long)
    pf = torch.randn(1, 500, 80, dtype=torch.float32)
    em = torch.randn(1, 192, dtype=torch.float32)
    out_p = out_dir / "s3gen_enc.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            mod, (st, pt, pf, em), str(out_p),
            opset_version=17, do_constant_folding=False,
            input_names=["speech_tokens", "prompt_token", "prompt_feat", "embedding"],
            output_names=["mu", "spks", "conds"],
            dynamic_axes={"speech_tokens": {1: "n_tok"}, "mu": {2: "t_tot"}, "conds": {2: "t_tot"}},
            dynamo=False,
        )
    print(f"[export] enc OK: {out_p.stat().st_size/1048576:.1f} MB in {time.monotonic()-t0:.1f}s", flush=True)


def export_est(weights: str, out_dir: Path) -> None:
    _patch_fp16_safe_mask_to_bias()
    from chatterbox.models.s3gen.decoder import ConditionalDecoder
    t0 = time.monotonic()
    est = ConditionalDecoder(
        in_channels=320, out_channels=80, causal=True, channels=[256], dropout=0.0,
        attention_head_dim=64, n_blocks=4, num_mid_blocks=12, num_heads=8,
        act_fn="gelu", meanflow=True,
    )
    est.load_state_dict(_load_prefix(weights, "flow.decoder.estimator."), strict=True)
    mod = S3GenEstExport(est).eval()
    gc.collect()

    t_tot = 64  # small trace len for fast low-RAM ONNX tracing; dim 2 is dynamic!
    x = torch.randn(1, 80, t_tot, dtype=torch.float32)
    mu = torch.randn(1, 80, t_tot, dtype=torch.float32)
    spks = torch.randn(1, 80, dtype=torch.float32)
    conds = torch.randn(1, 80, t_tot, dtype=torch.float32)
    t_in = torch.tensor([0.0], dtype=torch.float32)
    r_in = torch.tensor([0.5], dtype=torch.float32)
    out_p = out_dir / "s3gen_est.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            mod, (x, mu, spks, conds, t_in, r_in), str(out_p),
            opset_version=17, do_constant_folding=False,
            input_names=["x", "mu", "spks", "conds", "t", "r"],
            output_names=["dxdt"],
            dynamic_axes={"x": {2: "t_tot"}, "mu": {2: "t_tot"}, "conds": {2: "t_tot"}, "dxdt": {2: "t_tot"}},
            dynamo=False,
        )
    print(f"[export] est OK: {out_p.stat().st_size/1048576:.1f} MB in {time.monotonic()-t0:.1f}s", flush=True)


def export_f0(weights: str, out_dir: Path) -> None:
    from chatterbox.models.s3gen.f0_predictor import ConvRNNF0Predictor
    t0 = time.monotonic()
    f0 = ConvRNNF0Predictor()
    f0.load_state_dict(_load_prefix(weights, "mel2wav.f0_predictor."), strict=True)
    f0.eval()
    _remove_all_weight_norm(f0)
    gc.collect()

    mel = torch.randn(1, 80, 32, dtype=torch.float32)
    out_p = out_dir / "s3gen_f0.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            f0, (mel,), str(out_p),
            opset_version=17, do_constant_folding=False,
            input_names=["mel"], output_names=["f0"],
            dynamic_axes={"mel": {2: "t_mel"}, "f0": {1: "t_mel"}},
            dynamo=False,
        )
    print(f"[export] f0 OK: {out_p.stat().st_size/1048576:.1f} MB in {time.monotonic()-t0:.1f}s", flush=True)


def export_hift(weights: str, out_dir: Path) -> None:
    from chatterbox.models.s3gen.const import S3GEN_SR
    from chatterbox.models.s3gen.f0_predictor import ConvRNNF0Predictor
    from chatterbox.models.s3gen.hifigan import HiFTGenerator
    t0 = time.monotonic()
    mel2wav = HiFTGenerator(
        sampling_rate=S3GEN_SR,
        upsample_rates=[8, 5, 3],
        upsample_kernel_sizes=[16, 11, 7],
        source_resblock_kernel_sizes=[7, 7, 11],
        source_resblock_dilation_sizes=[[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        f0_predictor=ConvRNNF0Predictor(),
    )
    mel2wav.load_state_dict(_load_prefix(weights, "mel2wav."), strict=True)
    mel2wav.eval()
    n_folded = _remove_all_weight_norm(mel2wav)
    ms_w = mel2wav.m_source.l_linear.weight.detach().cpu().float().reshape(-1).tolist()
    ms_b = mel2wav.m_source.l_linear.bias.detach().cpu().float().reshape(-1).tolist()
    (out_dir / "s3gen_msource.json").write_text(
        json.dumps({"l_linear_weight": ms_w, "l_linear_bias": ms_b[0]}, indent=2),
        encoding="utf-8",
    )
    mod = HiFTDecodeExport(mel2wav).eval()
    gc.collect()

    mel = torch.randn(1, 80, 16, dtype=torch.float32)
    src = torch.randn(1, 1, 16 * 480, dtype=torch.float32)
    out_p = out_dir / "s3gen_hift.onnx"
    with torch.inference_mode():
        torch.onnx.export(
            mod, (mel, src), str(out_p),
            opset_version=17, do_constant_folding=False,
            input_names=["mel", "source"], output_names=["spec"],
            dynamic_axes={"mel": {2: "t_mel"}, "source": {2: "t_wav"}, "spec": {2: "t_stft"}},
            dynamo=False,
        )
    print(f"[export] hift OK (folded {n_folded}): {out_p.stat().st_size/1048576:.1f} MB in {time.monotonic()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--only", required=True, choices=["enc", "est", "f0", "hift"])
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fn = {"enc": export_enc, "est": export_est, "f0": export_f0, "hift": export_hift}[args.only]
    fn(args.weights, out_dir)


if __name__ == "__main__":
    main()
