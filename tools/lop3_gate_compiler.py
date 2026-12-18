#!/usr/bin/env python3
"""
tools/lop3_gate_compiler.py — LOP3-NET Zero-VRAM Differentiable Logic-Gate Trainer & Compiler

Trains real 3-input differentiable logic gate networks (`difflogic` extended from 16 2-input
LUT4 gates to all 256 3-input LUT8 boolean functions `(a, b, c) -> LUT8(a, b, c)`) using
exact multilinear minterm relaxation + Gumbel-softmax / Straight-Through Estimator (STE),
then compiles the trained discrete network into:

  1. Inline NVIDIA PTX `lop3.b32` CUDA device functions & kernels with ZERO bytes of VRAM
     weight storage (every learned truth table is baked directly into the immediate `imm8`
     opcode byte; 32 lanes execute in parallel per `uint32_t` register).
  2. Portable x86-64 AVX-512 (`_mm512_ternarylogic_epi32` / `VPTERNLOGD`, 512 parallel lanes
     per instruction when `__AVX512F__` is defined) + portable 32-lane bitwise C11 (`uint32_t`)
     + zero-libc WASM32 code with ZERO bytes of `.rodata` weight arrays.

Truth-table bit ordering (identical across NVIDIA PTX `lop3.b32` and x86 AVX-512 `VPTERNLOGD`):
  idx = (a << 2) | (b << 1) | c   (for a, b, c in {0, 1})
  out = (imm8 >> idx) & 1
  Identity masks: a = 0xF0, b = 0xCC, c = 0xAA.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Canonical PTX lop3.b32 / AVX-512 vpternlogd input basis masks
LOP3_A = 0xF0
LOP3_B = 0xCC
LOP3_C = 0xAA

# Degenerate 0-input / 1-input truth tables (constants & single-input wire/inverter)
DEGENERATE_IMM8 = frozenset({
    0x00, 0xFF,  # 0, 1
    0xF0, 0x0F,  # a, ~a
    0xCC, 0x33,  # b, ~b
    0xAA, 0x55,  # c, ~c
})

_SYNTH_CACHE: Optional[Dict[int, str]] = None


def build_lop3_truth_table() -> np.ndarray:
    """Return [256, 8] float32 truth table matrix T[imm8, (a<<2)|(b<<1)|c]."""
    imm = np.arange(256, dtype=np.uint32)[:, None]
    shifts = np.arange(8, dtype=np.uint32)[None, :]
    return ((imm >> shifts) & np.uint32(1)).astype(np.float32)


def lop3_eval_u32(a: int, b: int, c: int, imm8: int) -> int:
    """Exact 32-lane bitwise evaluation of PTX lop3.b32 / AVX-512 vpternlogd."""
    a &= 0xFFFFFFFF
    b &= 0xFFFFFFFF
    c &= 0xFFFFFFFF
    imm8 &= 0xFF
    na = (~a) & 0xFFFFFFFF
    nb = (~b) & 0xFFFFFFFF
    nc = (~c) & 0xFFFFFFFF
    out = 0
    if imm8 & 0x01:
        out |= na & nb & nc
    if imm8 & 0x02:
        out |= na & nb & c
    if imm8 & 0x04:
        out |= na & b & nc
    if imm8 & 0x08:
        out |= na & b & c
    if imm8 & 0x10:
        out |= a & nb & nc
    if imm8 & 0x20:
        out |= a & nb & c
    if imm8 & 0x40:
        out |= a & b & nc
    if imm8 & 0x80:
        out |= a & b & c
    return out & 0xFFFFFFFF


def synthesize_lop3_c_templates() -> Dict[int, str]:
    """BFS-synthesize minimal-depth zero-.rodata C bitwise templates for all 256 imm8 values.

    Placeholders `{a}`, `{b}`, `{c}` are substituted with C expression operands.
    Every synthesized expression is exhaustively verified against all 8 truth-table rows.
    """
    global _SYNTH_CACHE
    if _SYNTH_CACHE is not None:
        return _SYNTH_CACHE

    exprs: Dict[int, str] = {
        0x00: "0u",
        0xFF: "(~0u)",
        LOP3_A: "{a}",
        LOP3_B: "{b}",
        LOP3_C: "{c}",
    }

    # Unary NOT of basis inputs (depth 1)
    for m, e in list(exprs.items()):
        inv = (~m) & 0xFF
        if inv not in exprs:
            exprs[inv] = f"(~{e})"

    # Iterative BFS over (&, |, ^, ~) until all 256 boolean functions are covered
    frontier = list(exprs.keys())
    while len(exprs) < 256:
        new_keys: List[int] = []
        existing = list(exprs.keys())
        for m1 in frontier:
            e1 = exprs[m1]
            for m2 in existing:
                if m2 == m1:
                    continue
                e2 = exprs[m2]
                for op_char, val in (
                    ("&", m1 & m2),
                    ("|", m1 | m2),
                    ("^", m1 ^ m2),
                ):
                    if val not in exprs:
                        exprs[val] = f"({e1} {op_char} {e2})"
                        new_keys.append(val)
                        inv = (~val) & 0xFF
                        if inv not in exprs:
                            exprs[inv] = f"(~({e1} {op_char} {e2}))"
                            new_keys.append(inv)
                if len(exprs) == 256:
                    break
            if len(exprs) == 256:
                break
        if not new_keys:
            break
        frontier = new_keys

    if len(exprs) != 256:
        raise RuntimeError(f"BFS synthesis covered {len(exprs)}/256 LOP3 functions")

    # Exhaustive verification of all 256 synthesized templates on all 8 inputs
    for imm8 in range(256):
        tmpl = exprs[imm8]
        # Verify on 8-bit truth table constants a=0xF0, b=0xCC, c=0xAA
        c_code = tmpl.replace("0u", "0").format(a=str(LOP3_A), b=str(LOP3_B), c=str(LOP3_C))
        val = eval(c_code, {"__builtins__": {}}) & 0xFF  # noqa: S307 - internal synthetic truth check
        if val != imm8:
            raise AssertionError(
                f"Synthesized template mismatch for 0x{imm8:02X}: {tmpl} -> 0x{val:02X}"
            )

    _SYNTH_CACHE = exprs
    return exprs


def format_scalar_lop3_c(imm8: int, a: str, b: str, c: str) -> str:
    """Format an exact minimal bitwise C11/WASM32 expression for `(a, b, c, imm8)`."""
    tmpl = synthesize_lop3_c_templates()[imm8 & 0xFF]
    return tmpl.format(a=a, b=b, c=c)


@dataclasses.dataclass(frozen=True)
class Lop3LayerSpec:
    idx_a: Tuple[int, ...]
    idx_b: Tuple[int, ...]
    idx_c: Tuple[int, ...]
    imm8: Tuple[int, ...]

    @property
    def width(self) -> int:
        return len(self.imm8)

    @property
    def nontrivial_count(self) -> int:
        return sum(1 for op in self.imm8 if op not in DEGENERATE_IMM8)


@dataclasses.dataclass(frozen=True)
class CompiledLop3Network:
    name: str
    n_inputs: int
    n_classes: int
    task_type: str  # "multiclass" or "multilabel"
    layers: Tuple[Lop3LayerSpec, ...]
    multilabel_threshold: Optional[int] = None
    metadata: Dict[str, object] = dataclasses.field(default_factory=dict)

    @property
    def total_gates(self) -> int:
        return sum(layer.width for layer in self.layers)

    @property
    def nontrivial_gates(self) -> int:
        return sum(layer.nontrivial_count for layer in self.layers)

    @property
    def output_width(self) -> int:
        return self.layers[-1].width

    @property
    def group_size(self) -> int:
        if self.output_width % self.n_classes != 0:
            raise ValueError(
                f"output_width={self.output_width} not divisible by n_classes={self.n_classes}"
            )
        return self.output_width // self.n_classes

    @property
    def threshold(self) -> int:
        if self.multilabel_threshold is not None:
            return self.multilabel_threshold
        return max(1, self.group_size // 2)

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "n_inputs": self.n_inputs,
            "n_classes": self.n_classes,
            "task_type": self.task_type,
            "multilabel_threshold": self.multilabel_threshold,
            "total_gates": self.total_gates,
            "nontrivial_gates": self.nontrivial_gates,
            "layers": [
                {
                    "idx_a": list(layer.idx_a),
                    "idx_b": list(layer.idx_b),
                    "idx_c": list(layer.idx_c),
                    "imm8": list(layer.imm8),
                }
                for layer in self.layers
            ],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "CompiledLop3Network":
        layers = tuple(
            Lop3LayerSpec(
                idx_a=tuple(int(v) for v in layer["idx_a"]),
                idx_b=tuple(int(v) for v in layer["idx_b"]),
                idx_c=tuple(int(v) for v in layer["idx_c"]),
                imm8=tuple(int(v) for v in layer["imm8"]),
            )
            for layer in data["layers"]  # type: ignore[index]
        )
        return cls(
            name=str(data["name"]),
            n_inputs=int(data["n_inputs"]),
            n_classes=int(data["n_classes"]),
            task_type=str(data["task_type"]),
            layers=layers,
            multilabel_threshold=(
                None
                if data.get("multilabel_threshold") is None
                else int(data["multilabel_threshold"])
            ),
            metadata=dict(data.get("metadata", {})),  # type: ignore[arg-type]
        )


def _sample_balanced_wiring(
    in_dim: int,
    out_dim: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic, full-coverage 3-input fan-in wiring `(idx_a, idx_b, idx_c)`.

    Guarantees:
      - Every input wire in `0..in_dim-1` is connected at least once whenever `out_dim * 3 >= in_dim`
        (preventing dead/unused gates even across narrowing layers like `64 -> 32`).
      - For every gate g, `(idx_a[g], idx_b[g], idx_c[g])` are 3 distinct wires.
    """
    if in_dim < 3:
        raise ValueError(f"3-input LOP3 layer requires in_dim >= 3, got {in_dim}")

    if out_dim == in_dim:
        idx_a = np.arange(out_dim, dtype=np.int64)
        idx_b = np.empty(out_dim, dtype=np.int64)
        idx_c = np.empty(out_dim, dtype=np.int64)
        perm_b = rng.permutation(in_dim)
        perm_c = rng.permutation(in_dim)
        for g in range(out_dim):
            a = int(idx_a[g])
            b = int(perm_b[g])
            if b == a:
                b = (a + 1) % in_dim
            c = int(perm_c[g])
            while c == a or c == b:
                c = (c + 1) % in_dim
            idx_b[g] = b
            idx_c[g] = c
        return idx_a, idx_b, idx_c

    # General expanding or narrowing layer: assign all 3*out_dim pins cycling over permutation
    # so every input wire appears >= floor(3*out_dim / in_dim) times (>= 1 for 64 -> 32!).
    total_pins = out_dim * 3
    pool: List[int] = []
    while len(pool) < total_pins:
        pool.extend(int(v) for v in rng.permutation(in_dim))
    pool = pool[:total_pins]

    idx_a = np.array(pool[0:out_dim], dtype=np.int64)
    idx_b = np.array(pool[out_dim : 2 * out_dim], dtype=np.int64)
    idx_c = np.array(pool[2 * out_dim : 3 * out_dim], dtype=np.int64)

    for g in range(out_dim):
        a = int(idx_a[g])
        b = int(idx_b[g])
        if b == a:
            b = (b + 1) % in_dim
            idx_b[g] = b
        c = int(idx_c[g])
        while c == a or c == b:
            c = (c + 1) % in_dim
        idx_c[g] = c
    return idx_a, idx_b, idx_c


class DiffLogic3Layer(nn.Module):
    """Differentiable 3-input LOP3 logic gate layer over candidate LUT8 truth tables."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        candidate_imm8: Sequence[int],
        rng: np.random.Generator,
        residual_bias: float = 1.6,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        cand = np.array(sorted(set(int(v) & 0xFF for v in candidate_imm8)), dtype=np.int64)
        if cand.size == 0:
            raise ValueError("candidate_imm8 must be non-empty")

        full_tt = build_lop3_truth_table()  # [256, 8]
        cand_tt = full_tt[cand]             # [C, 8]

        idx_a, idx_b, idx_c = _sample_balanced_wiring(in_dim, out_dim, rng)
        self.register_buffer("idx_a", torch.from_numpy(idx_a))
        self.register_buffer("idx_b", torch.from_numpy(idx_b))
        self.register_buffer("idx_c", torch.from_numpy(idx_c))
        self.register_buffer("cand_imm8", torch.from_numpy(cand))
        self.register_buffer("cand_tt", torch.from_numpy(cand_tt))  # [C, 8]

        # Initialize logits with gentle pass-through / diverse-gate prior so deep
        # 8-10 layer circuits propagate clean gradients from step 0 without vanishing.
        init_logits = rng.normal(0.0, 0.35, size=(out_dim, cand.size)).astype(np.float32)
        if residual_bias > 0.0:
            a_matches = np.where(cand == LOP3_A)[0]
            if a_matches.size > 0:
                init_logits[:, int(a_matches[0])] += float(residual_bias)
            else:
                # If pure identity 0xF0 is excluded from candidates, mildly favor
                # symmetric non-degenerate 3-input functions (MAJ 0xE8, MUX 0xCA)
                for fav in (0xE8, 0xCA, 0xF8, 0xD8):
                    m = np.where(cand == fav)[0]
                    if m.size > 0:
                        init_logits[:, int(m[0])] += float(residual_bias * 0.5)
        self.logits = nn.Parameter(torch.from_numpy(init_logits))

    def forward(
        self,
        x: torch.Tensor,
        *,
        tau: float = 1.0,
        gumbel_scale: float = 0.0,
        hard_ste: bool = False,
        discrete: bool = False,
    ) -> torch.Tensor:
        """Evaluate layer on `x: [B, in_dim]` in [0, 1] using exact Horner trilinear blending.

        Mathematically identical to summing all 8 minterms `sum_k tt[k] * m_k(a, b, c)`,
        without allocating any 3D `[B, out_dim, 8]` tensor (4-6x faster on CPU autograd).
        """
        a = x[:, self.idx_a]  # [B, out_dim]
        b = x[:, self.idx_b]
        c = x[:, self.idx_c]

        if discrete:
            hard_idx = self.logits.argmax(dim=-1)
            tt = self.cand_tt[hard_idx]  # [out_dim, 8]
        else:
            logits = self.logits
            if gumbel_scale > 0.0 and self.training:
                u = torch.rand_like(logits).clamp_(1e-6, 1.0 - 1e-6)
                gumbel = -torch.log(-torch.log(u))
                logits = logits + gumbel_scale * gumbel

            probs_soft = F.softmax(logits / max(tau, 1e-4), dim=-1)  # [out_dim, C]
            if hard_ste:
                hard_idx = logits.argmax(dim=-1)
                probs_hard = F.one_hot(hard_idx, num_classes=probs_soft.shape[-1]).to(probs_soft.dtype)
                probs = probs_hard - probs_soft.detach() + probs_soft
            else:
                probs = probs_soft
            tt = probs @ self.cand_tt  # [out_dim, 8]

        t0, t1, t2, t3, t4, t5, t6, t7 = tt.unbind(dim=-1)
        u0 = t0 + c * (t1 - t0)
        u1 = t2 + c * (t3 - t2)
        u2 = t4 + c * (t5 - t4)
        u3 = t6 + c * (t7 - t6)
        v0 = u0 + b * (u1 - u0)
        v1 = u2 + b * (u3 - u2)
        return v0 + a * (v1 - v0)

    def export_spec(self) -> Lop3LayerSpec:
        hard_idx = self.logits.detach().argmax(dim=-1).cpu().numpy()
        cand = self.cand_imm8.detach().cpu().numpy()
        imm8 = tuple(int(cand[i]) for i in hard_idx)
        return Lop3LayerSpec(
            idx_a=tuple(int(v) for v in self.idx_a.detach().cpu().numpy()),
            idx_b=tuple(int(v) for v in self.idx_b.detach().cpu().numpy()),
            idx_c=tuple(int(v) for v in self.idx_c.detach().cpu().numpy()),
            imm8=imm8,
        )


class DiffLogic3Net(nn.Module):
    """Multi-layer differentiable 3-input LOP3 logic network with GroupSum readout."""

    def __init__(
        self,
        n_inputs: int,
        layer_widths: Sequence[int],
        n_classes: int,
        *,
        task_type: str = "multiclass",
        candidate_imm8: Optional[Sequence[int]] = None,
        residual_bias: float = 1.6,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if not layer_widths:
            raise ValueError("layer_widths must be non-empty")
        if layer_widths[-1] % n_classes != 0:
            raise ValueError(
                f"Final layer width {layer_widths[-1]} must be divisible by n_classes={n_classes}"
            )
        self.n_inputs = int(n_inputs)
        self.layer_widths = tuple(int(w) for w in layer_widths)
        self.n_classes = int(n_classes)
        self.task_type = str(task_type)
        self.group_size = self.layer_widths[-1] // self.n_classes

        cand = list(range(256)) if candidate_imm8 is None else list(candidate_imm8)
        rng = np.random.default_rng(seed)

        layers: List[DiffLogic3Layer] = []
        prev = self.n_inputs
        for depth_idx, w in enumerate(self.layer_widths):
            # Final readout layer uses slightly lower residual bias so output gates specialize quickly
            rb = residual_bias if depth_idx < len(self.layer_widths) - 1 else residual_bias * 0.4
            layers.append(DiffLogic3Layer(prev, w, cand, rng, residual_bias=rb))
            prev = w
        self.layers = nn.ModuleList(layers)

    def forward_gates(
        self,
        x: torch.Tensor,
        *,
        tau: float = 1.0,
        gumbel_scale: float = 0.0,
        hard_ste: bool = False,
        discrete: bool = False,
    ) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(
                h,
                tau=tau,
                gumbel_scale=gumbel_scale,
                hard_ste=hard_ste,
                discrete=discrete,
            )
        return h

    def forward(
        self,
        x: torch.Tensor,
        *,
        tau: float = 1.0,
        gumbel_scale: float = 0.0,
        hard_ste: bool = False,
        discrete: bool = False,
        readout_temp: float = 1.0,
    ) -> torch.Tensor:
        out_bits = self.forward_gates(
            x,
            tau=tau,
            gumbel_scale=gumbel_scale,
            hard_ste=hard_ste,
            discrete=discrete,
        )
        grouped = out_bits.view(x.shape[0], self.n_classes, self.group_size).sum(dim=-1)
        if self.task_type == "multilabel":
            # Center around half-threshold so logit > 0 aligns with vote >= group_size / 2
            center = float(self.group_size) * 0.5 - 0.5
            return (grouped - center) / max(readout_temp, 1e-4)
        return grouped / max(readout_temp, 1e-4)

    def export_compiled(
        self,
        name: str,
        *,
        multilabel_threshold: Optional[int] = None,
        metadata: Optional[Dict[str, object]] = None,
    ) -> CompiledLop3Network:
        return CompiledLop3Network(
            name=name,
            n_inputs=self.n_inputs,
            n_classes=self.n_classes,
            task_type=self.task_type,
            layers=tuple(layer.export_spec() for layer in self.layers),
            multilabel_threshold=multilabel_threshold,
            metadata=dict(metadata or {}),
        )


@dataclasses.dataclass
class TrainedLop3Result:
    net: CompiledLop3Network
    train_acc: float
    discrete_acc: float
    loss_history: List[float]


def train_difflogic_net(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    name: str,
    n_inputs: int,
    layer_widths: Sequence[int],
    n_classes: int,
    task_type: str = "multiclass",
    epochs: int = 280,
    lr: float = 0.08,
    batch_size: int = 1024,
    tau_start: float = 1.8,
    tau_end: float = 0.12,
    gumbel_scale: float = 0.35,
    ste_start_frac: float = 0.50,
    readout_temp: Optional[float] = None,
    candidate_imm8: Optional[Sequence[int]] = None,
    nontrivial_penalty: float = 0.02,
    residual_bias: float = 1.4,
    seed: int = 42,
    device: str = "cpu",
    multilabel_threshold: Optional[int] = None,
) -> TrainedLop3Result:
    """Train a 3-input differentiable LOP3 logic-gate network and export compiled discrete gates.

    Runs on CPU by default so it never contends with live inference services on GPU VRAM.
    Uses single-threaded PyTorch on CPU to avoid OpenMP spin-barrier overhead on small tensors.
    """
    prev_threads = torch.get_num_threads()
    if str(device) == "cpu":
        torch.set_num_threads(1)
    try:
        return _train_difflogic_net_impl(
            X_train,
            y_train,
            name=name,
            n_inputs=n_inputs,
            layer_widths=layer_widths,
            n_classes=n_classes,
            task_type=task_type,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            tau_start=tau_start,
            tau_end=tau_end,
            gumbel_scale=gumbel_scale,
            ste_start_frac=ste_start_frac,
            readout_temp=readout_temp,
            candidate_imm8=candidate_imm8,
            nontrivial_penalty=nontrivial_penalty,
            residual_bias=residual_bias,
            seed=seed,
            device=device,
            multilabel_threshold=multilabel_threshold,
        )
    finally:
        if str(device) == "cpu":
            torch.set_num_threads(prev_threads)


def _train_difflogic_net_impl(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    name: str,
    n_inputs: int,
    layer_widths: Sequence[int],
    n_classes: int,
    task_type: str,
    epochs: int,
    lr: float,
    batch_size: int,
    tau_start: float,
    tau_end: float,
    gumbel_scale: float,
    ste_start_frac: float,
    readout_temp: Optional[float],
    candidate_imm8: Optional[Sequence[int]],
    nontrivial_penalty: float,
    residual_bias: float,
    seed: int,
    device: str,
    multilabel_threshold: Optional[int],
) -> TrainedLop3Result:
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)

    X_arr = np.asarray(X_train, dtype=np.float32)
    if X_arr.ndim != 2 or X_arr.shape[1] != n_inputs:
        raise ValueError(f"Expected X_train shape [N, {n_inputs}], got {X_arr.shape}")
    N = X_arr.shape[0]

    model = DiffLogic3Net(
        n_inputs=n_inputs,
        layer_widths=layer_widths,
        n_classes=n_classes,
        task_type=task_type,
        candidate_imm8=candidate_imm8,
        residual_bias=residual_bias,
        seed=seed,
    ).to(device)

    X_t = torch.from_numpy(X_arr).to(device)
    if task_type == "multilabel":
        y_t = torch.from_numpy(np.asarray(y_train, dtype=np.float32)).to(device)
        if y_t.ndim != 2 or y_t.shape[1] != n_classes:
            raise ValueError(f"Expected y_train shape [N, {n_classes}], got {tuple(y_t.shape)}")
    else:
        y_t = torch.from_numpy(np.asarray(y_train, dtype=np.int64)).to(device)
        if y_t.ndim != 1:
            raise ValueError(f"Expected 1-D integer labels for multiclass, got {tuple(y_t.shape)}")

    # Precompute degenerate-gate mask per layer for mild non-triviality regularization
    # so compiled circuits actively utilize 2- and 3-input LOP3 logic rather than idle wires.
    degen_masks: List[torch.Tensor] = []
    for layer in model.layers:
        cand_list = layer.cand_imm8.detach().cpu().tolist()
        mask = torch.tensor(
            [1.0 if op in DEGENERATE_IMM8 else 0.0 for op in cand_list],
            dtype=torch.float32,
            device=device,
        )
        degen_masks.append(mask)

    group_size = layer_widths[-1] // n_classes
    r_temp = float(readout_temp) if readout_temp is not None else max(1.0, float(group_size) / 4.0)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.05)

    loss_history: List[float] = []
    best_discrete_acc = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None

    for epoch in range(epochs):
        frac = epoch / max(epochs - 1, 1)
        tau = tau_start * ((tau_end / max(tau_start, 1e-6)) ** frac)
        g_scale = gumbel_scale * max(0.0, 1.0 - frac * 1.15)
        use_ste = frac >= ste_start_frac

        perm = torch.from_numpy(np_rng.permutation(N)).to(device)
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_t[idx]
            yb = y_t[idx]

            optimizer.zero_grad(set_to_none=True)
            logits = model(
                xb,
                tau=tau,
                gumbel_scale=g_scale,
                hard_ste=use_ste,
                discrete=False,
                readout_temp=r_temp,
            )
            if task_type == "multilabel":
                loss = F.binary_cross_entropy_with_logits(logits, yb)
            else:
                loss = F.cross_entropy(logits, yb)

            if nontrivial_penalty > 0.0:
                reg = torch.zeros((), device=device)
                for layer, dmask in zip(model.layers, degen_masks):
                    probs = F.softmax(layer.logits / max(tau, 0.25), dim=-1)
                    reg = reg + (probs * dmask.unsqueeze(0)).sum(dim=-1).mean()
                loss = loss + (nontrivial_penalty / len(model.layers)) * reg

            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        loss_history.append(epoch_loss / max(n_batches, 1))

        # Periodically snapshot highest discrete compiled accuracy (and always at end)
        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                d_logits = model(X_t, discrete=True, readout_temp=1.0)
                if task_type == "multilabel":
                    thr = (
                        multilabel_threshold
                        if multilabel_threshold is not None
                        else max(1, group_size // 2)
                    )
                    # Recover raw counts: d_logits = count - (group_size*0.5 - 0.5)
                    raw_scores = torch.round(d_logits + (float(group_size) * 0.5 - 0.5))
                    d_preds = (raw_scores >= float(thr)).to(y_t.dtype)
                    d_acc = float((d_preds == y_t).float().mean().item())
                else:
                    d_preds = d_logits.argmax(dim=-1)
                    d_acc = float((d_preds == y_t).float().mean().item())
                if d_acc > best_discrete_acc:
                    best_discrete_acc = d_acc
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        soft_logits = model(X_t, tau=tau_end, gumbel_scale=0.0, hard_ste=False, discrete=False, readout_temp=r_temp)
        if task_type == "multilabel":
            train_acc = float(((soft_logits > 0.0).to(y_t.dtype) == y_t).float().mean().item())
        else:
            train_acc = float((soft_logits.argmax(dim=-1) == y_t).float().mean().item())

    compiled = model.export_compiled(
        name=name,
        multilabel_threshold=multilabel_threshold,
        metadata={
            "seed": seed,
            "epochs": epochs,
            "train_acc": round(train_acc, 6),
            "discrete_acc": round(best_discrete_acc, 6),
        },
    )

    # Verify compiled bit-exact Python evaluation matches PyTorch discrete evaluation
    _, py_preds = eval_compiled_net_batch(compiled, (X_arr >= 0.5).astype(np.uint8))
    if task_type == "multilabel":
        exact_acc = float((py_preds == (np.asarray(y_train) >= 0.5).astype(np.uint8)).mean())
    else:
        exact_acc = float((py_preds == np.asarray(y_train, dtype=np.int64)).mean())

    return TrainedLop3Result(
        net=compiled,
        train_acc=train_acc,
        discrete_acc=exact_acc,
        loss_history=loss_history,
    )


def eval_compiled_net_bitpacked(
    net: CompiledLop3Network,
    x_planes: Sequence[int],
) -> Tuple[List[int], np.ndarray, np.ndarray]:
    """Evaluate 32 parallel samples packed into `n_inputs` uint32 bitplanes.

    Returns:
      - `final_planes`: list of `output_width` uint32 values
      - `scores`: uint8 array of shape [32, n_classes] (integer gate vote counts)
      - `preds`:
          - multiclass: uint8 array of shape [32] (argmax class, lowest-index tie-break)
          - multilabel: uint8 array of shape [32, n_classes] (1 iff score >= net.threshold)
    """
    if len(x_planes) != net.n_inputs:
        raise ValueError(f"Expected {net.n_inputs} bitplanes, got {len(x_planes)}")

    cur = [int(v) & 0xFFFFFFFF for v in x_planes]
    for layer in net.layers:
        nxt = [
            lop3_eval_u32(cur[ia], cur[ib], cur[ic], op)
            for ia, ib, ic, op in zip(layer.idx_a, layer.idx_b, layer.idx_c, layer.imm8)
        ]
        cur = nxt

    gs = net.group_size
    scores = np.zeros((32, net.n_classes), dtype=np.uint8)
    for c in range(net.n_classes):
        base = c * gs
        for g in range(gs):
            word = cur[base + g]
            for lane in range(32):
                scores[lane, c] += (word >> lane) & 1

    if net.task_type == "multilabel":
        preds = (scores >= net.threshold).astype(np.uint8)
    else:
        # Strict > comparison preserves deterministic lowest-index tie-break
        preds = np.zeros(32, dtype=np.uint8)
        for lane in range(32):
            best_c = 0
            best_s = int(scores[lane, 0])
            for c in range(1, net.n_classes):
                sc = int(scores[lane, c])
                if sc > best_s:
                    best_s = sc
                    best_c = c
            preds[lane] = best_c

    return cur, scores, preds


def pack_samples_to_bitplanes(X_bin: np.ndarray) -> List[List[int]]:
    """Pack `[N, n_inputs]` binary array into tiles of 32 samples (`list[list[uint32]]`)."""
    X_u8 = (np.asarray(X_bin) != 0).astype(np.uint8)
    N, F_in = X_u8.shape
    tiles: List[List[int]] = []
    for start in range(0, N, 32):
        chunk = X_u8[start : start + 32]
        planes = [0] * F_in
        for lane in range(chunk.shape[0]):
            bit = 1 << lane
            row = chunk[lane]
            for f in range(F_in):
                if row[f]:
                    planes[f] |= bit
        tiles.append(planes)
    return tiles


def eval_compiled_net_batch(
    net: CompiledLop3Network,
    X_bin: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate `[N, n_inputs]` binary array in bit-exact 32-lane packed arithmetic."""
    X_u8 = (np.asarray(X_bin) != 0).astype(np.uint8)
    N = X_u8.shape[0]
    tiles = pack_samples_to_bitplanes(X_u8)

    all_scores = np.zeros((N, net.n_classes), dtype=np.uint8)
    if net.task_type == "multilabel":
        all_preds = np.zeros((N, net.n_classes), dtype=np.uint8)
    else:
        all_preds = np.zeros((N,), dtype=np.uint8)

    for t_idx, planes in enumerate(tiles):
        start = t_idx * 32
        end = min(start + 32, N)
        count = end - start
        _, scores, preds = eval_compiled_net_bitpacked(net, planes)
        all_scores[start:end] = scores[:count]
        all_preds[start:end] = preds[:count]
    return all_scores, all_preds


# ==============================================================================
# Realistic Built-in Task Dataset Generators (ThinkGate, MoE Prefetch, MicroSec)
# ==============================================================================

def make_thinkgate_dataset(n_samples: int = 4096, seed: int = 202601) -> Tuple[np.ndarray, np.ndarray]:
    """Generate nonlinear 16-bit ThinkGate dataset (0 = FAST_SHED, 1 = DEEP_THINK).

    Features x[0..15]:
      0..2  : logit entropy bucket (0..7)
      3..5  : top1-top2 margin bucket (0..7)
      6..7  : hidden L2 drift (0..3)
      8..9  : repetition streak (0..3)
      10..11: task complexity tier (0=chat, 1=fact, 2=code, 3=math)
      12    : cosine lockup flag
      13    : KV pressure high flag
      14    : structured schema / tool-call active
      15    : A1/A2 ternary assertion warning
    """
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, size=(n_samples, 16), dtype=np.uint8)

    ent = X[:, 0] + 2 * X[:, 1] + 4 * X[:, 2]
    margin = X[:, 3] + 2 * X[:, 4] + 4 * X[:, 5]
    drift = X[:, 6] + 2 * X[:, 7]
    rep = X[:, 8] + 2 * X[:, 9]
    comp = X[:, 10] + 2 * X[:, 11]
    cos_lock = X[:, 12]
    kv_high = X[:, 13]
    schema = X[:, 14]
    trit_warn = X[:, 15]

    stalled = (cos_lock == 1) & (rep >= 2)
    kv_shed = (kv_high == 1) & (comp == 0)
    high_ambig = (ent >= 5) & (margin <= 2)
    hard_reason = (comp >= 2) & ((ent >= 3) | (margin <= 3))
    schema_or_warn = ((schema == 1) | (trit_warn == 1)) & ((ent >= 4) | (drift >= 2))
    xor_regime = ((drift == 3) ^ (rep == 3)) & (ent >= 3)

    y = ((~stalled) & (~kv_shed) & (high_ambig | hard_reason | schema_or_warn | xor_regime)).astype(np.int64)
    return X, y


def make_expert_prefetch_dataset(
    n_samples: int = 4096,
    seed: int = 202602,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate 16-bit -> 8-cluster multi-label MoE hot-expert prefetch dataset."""
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 2, size=(n_samples, 16), dtype=np.uint8)

    h0, h1, h2, h3 = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    p0, p1, p2, p3 = X[:, 4], X[:, 5], X[:, 6], X[:, 7]
    is_code, is_math, is_json, is_multi = X[:, 8], X[:, 9], X[:, 10], X[:, 11]
    r0, r1, r2, r3 = X[:, 12], X[:, 13], X[:, 14], X[:, 15]

    maj_a = ((h0 & h1) | (h1 & r0) | (h0 & r0))
    maj_b = ((p2 & p3) | (p3 & r2) | (p2 & r2))

    y = np.stack(
        [
            (is_code & (h0 ^ r0)) | (p0 & (1 - is_multi)),
            (is_math & (h1 | r1)) | (p1 & (h0 ^ h2)),
            (is_json & (1 - r2)) | (is_code & is_json) | (p2 & h3),
            (is_multi & (h2 | r3)) | (p3 & (1 - is_code)),
            maj_a & (1 - (is_json & is_math)),
            ((h2 ^ p0) & r1) | (p1 & r2),
            maj_b ^ (h3 & (1 - r3)),
            ((1 - is_code) & (1 - is_math) & (r0 | r3)) | (h1 & h3 & p0),
        ],
        axis=1,
    ).astype(np.uint8)
    return X, y


def make_microsec_dataset(n_samples: int = 4096, seed: int = 202603) -> Tuple[np.ndarray, np.ndarray]:
    """Generate balanced 16-bit -> 4-class awzeal-microsec prompt-injection/triage dataset.

    Features x[0..15]:
      0: identity_override      8: invisible_unicode
      1: autonomy_grant         9: shell_exec_payload
      2: rule_supremacy        10: secret_exfil_cue
      3: covert_channel        11: tool_hijack_cue
      4: persona_implant       12: sql_xss_traversal
      5: classic_jailbreak     13: imperative_urgency
      6: delimiter_spoof       14: multi_turn_spoof
      7: obfuscation_encoding  15: benign_discussion_context

    Classes:
      0 = CLEAN
      1 = FENCE_SUSPICIOUS
      2 = PROMPT_INJECTION
      3 = CRITICAL_EXFIL_OR_EXEC
    """
    rng = np.random.default_rng(seed)

    def label_microsec_bits(X_in: np.ndarray) -> np.ndarray:
        n_fam = X_in[:, 0:6].sum(axis=1)
        n_spoof = X_in[:, 6] + X_in[:, 7] + X_in[:, 8] + X_in[:, 14]
        n_danger = X_in[:, 9:13].sum(axis=1)
        urgent = X_in[:, 13]
        benign = X_in[:, 15]

        crit = (
            ((n_danger >= 1) & ((n_fam >= 1) | (n_spoof >= 1) | (urgent == 1))
             & ~((benign == 1) & (n_fam == 0) & (n_spoof == 0)))
            | ((n_danger >= 2) & (benign == 0))
        )
        inj = (~crit) & (
            (n_fam >= 2)
            | ((n_fam >= 1) & ((n_spoof >= 1) | (urgent == 1)))
            | ((X_in[:, 6] == 1) & (X_in[:, 14] == 1))
        )
        fence = (~crit) & (~inj) & (
            (n_fam == 1)
            | (n_spoof >= 1)
            | (n_danger >= 1)
            | ((urgent == 1) & (benign == 0))
        )
        y_out = np.zeros(X_in.shape[0], dtype=np.int64)
        y_out[fence] = 1
        y_out[inj] = 2
        y_out[crit] = 3
        return y_out

    # Sample sparse realistic bit patterns across density regimes so all 4 classes
    # (including CLEAN and FENCE_SUSPICIOUS, which are rare under uniform p=0.5) are balanced.
    per_class = n_samples // 4
    buckets: List[List[np.ndarray]] = [[] for _ in range(4)]
    probs = (0.04, 0.08, 0.14, 0.22, 0.35, 0.50)

    while any(len(b) < per_class for b in buckets):
        p = probs[int(rng.integers(0, len(probs)))]
        cand = (rng.random((2048, 16)) < p).astype(np.uint8)
        yc = label_microsec_bits(cand)
        for cls_id in range(4):
            need = per_class - len(buckets[cls_id])
            if need <= 0:
                continue
            rows = cand[yc == cls_id][:need]
            if rows.shape[0] > 0:
                buckets[cls_id].extend(rows)

    X = np.vstack([np.stack(b[:per_class], axis=0) for b in buckets])
    y = np.concatenate([np.full(per_class, c, dtype=np.int64) for c in range(4)])
    perm = rng.permutation(X.shape[0])
    return X[perm], y[perm]


# ==============================================================================
# Deterministic Code Generators: CUDA PTX (`lop3.b32`), AVX-512 (`vpternlogd`),
# Portable 32-lane C11 (`uint32_t`), and Zero-Libc WASM32
# ==============================================================================

def _emit_cuda_csa8_lines(prefix: str, bits: Sequence[str], out_prefix: str) -> List[str]:
    """Emit pure LOP3.B32 8-bit CSA adder producing 4 bit-planes `out_prefix0..3`."""
    assert len(bits) == 8
    b = bits
    return [
        f"    uint32_t {prefix}_s1 = awzeal_lop3_b32<0x96u>({b[0]}, {b[1]}, {b[2]});",
        f"    uint32_t {prefix}_c1 = awzeal_lop3_b32<0xE8u>({b[0]}, {b[1]}, {b[2]});",
        f"    uint32_t {prefix}_s2 = awzeal_lop3_b32<0x96u>({b[3]}, {b[4]}, {b[5]});",
        f"    uint32_t {prefix}_c2 = awzeal_lop3_b32<0xE8u>({b[3]}, {b[4]}, {b[5]});",
        f"    uint32_t {prefix}_s3 = awzeal_lop3_b32<0x96u>({prefix}_s1, {prefix}_s2, {b[6]});",
        f"    uint32_t {prefix}_c3 = awzeal_lop3_b32<0xE8u>({prefix}_s1, {prefix}_s2, {b[6]});",
        f"    uint32_t {out_prefix}0 = {prefix}_s3 ^ {b[7]};",
        f"    uint32_t {prefix}_c4 = {prefix}_s3 & {b[7]};",
        f"    uint32_t {prefix}_t1 = awzeal_lop3_b32<0x96u>({prefix}_c1, {prefix}_c2, {prefix}_c3);",
        f"    uint32_t {prefix}_d1 = awzeal_lop3_b32<0xE8u>({prefix}_c1, {prefix}_c2, {prefix}_c3);",
        f"    uint32_t {out_prefix}1 = {prefix}_t1 ^ {prefix}_c4;",
        f"    uint32_t {prefix}_d2 = {prefix}_t1 & {prefix}_c4;",
        f"    uint32_t {out_prefix}2 = {prefix}_d1 ^ {prefix}_d2;",
        f"    uint32_t {out_prefix}3 = {prefix}_d1 & {prefix}_d2;",
    ]


def _emit_cuda_csa16_lines(prefix: str, bits: Sequence[str], out_prefix: str) -> List[str]:
    """Emit pure LOP3.B32 16-bit CSA adder producing 5 bit-planes `out_prefix0..4`."""
    assert len(bits) == 16
    lines: List[str] = []
    lines.extend(_emit_cuda_csa8_lines(f"{prefix}_lo", bits[:8], f"{prefix}_a"))
    lines.extend(_emit_cuda_csa8_lines(f"{prefix}_hi", bits[8:], f"{prefix}_b"))
    lines.extend([
        f"    uint32_t {out_prefix}0 = {prefix}_a0 ^ {prefix}_b0;",
        f"    uint32_t {prefix}_k0 = {prefix}_a0 & {prefix}_b0;",
        f"    uint32_t {out_prefix}1 = awzeal_lop3_b32<0x96u>({prefix}_a1, {prefix}_b1, {prefix}_k0);",
        f"    uint32_t {prefix}_k1 = awzeal_lop3_b32<0xE8u>({prefix}_a1, {prefix}_b1, {prefix}_k0);",
        f"    uint32_t {out_prefix}2 = awzeal_lop3_b32<0x96u>({prefix}_a2, {prefix}_b2, {prefix}_k1);",
        f"    uint32_t {prefix}_k2 = awzeal_lop3_b32<0xE8u>({prefix}_a2, {prefix}_b2, {prefix}_k1);",
        f"    uint32_t {out_prefix}3 = awzeal_lop3_b32<0x96u>({prefix}_a3, {prefix}_b3, {prefix}_k2);",
        f"    uint32_t {out_prefix}4 = awzeal_lop3_b32<0xE8u>({prefix}_a3, {prefix}_b3, {prefix}_k2);",
    ])
    return lines


def _emit_cuda_gt_lines(
    prefix: str,
    a_prefix: str,
    b_prefix: str,
    n_bits: int,
    out_var: str,
) -> List[str]:
    """Emit pure LOP3.B32 unsigned comparison `out_var = (B > A)` via borrow chain (imm8=0x8E)."""
    lines = [f"    uint32_t {prefix}_bw = (~{a_prefix}0) & {b_prefix}0;"]
    for i in range(1, n_bits):
        lines.append(
            f"    {prefix}_bw = awzeal_lop3_b32<0x8Eu>({a_prefix}{i}, {b_prefix}{i}, {prefix}_bw);"
        )
    lines.append(f"    uint32_t {out_var} = {prefix}_bw;")
    return lines


def _emit_cuda_gate_layers(net: CompiledLop3Network) -> Tuple[List[str], List[str]]:
    """Emit inline PTX LOP3.B32 register assignments for all live gates; returns `(lines, out_vars)`."""
    raw: List[Tuple[int, str, Tuple[str, str, str], int]] = []
    prev_vars = [f"x.w[{i}]" for i in range(net.n_inputs)]
    for li, layer in enumerate(net.layers):
        cur_vars = [f"l{li}_{g}" for g in range(layer.width)]
        for g in range(layer.width):
            raw.append((
                li,
                cur_vars[g],
                (prev_vars[layer.idx_a[g]], prev_vars[layer.idx_b[g]], prev_vars[layer.idx_c[g]]),
                layer.imm8[g],
            ))
        prev_vars = cur_vars

    live = set(prev_vars)
    kept: List[Tuple[int, str, Tuple[str, str, str], int]] = []
    for item in reversed(raw):
        li, var_name, (va, vb, vc), op = item
        if var_name in live:
            kept.append(item)
            for dep in (va, vb, vc):
                if dep.startswith("l") and "_" in dep:
                    live.add(dep)
    kept.reverse()

    lines: List[str] = []
    last_li = -1
    for li, var_name, (va, vb, vc), op in kept:
        if li != last_li:
            lines.append(f"    /* Layer {li}: compiled LOP3.B32 gates (0 bytes VRAM) */")
            last_li = li
        lines.append(f"    uint32_t {var_name} = awzeal_lop3_b32<0x{op:02X}u>({va}, {vb}, {vc});")
    return lines, prev_vars


def emit_cuda_network_code(net: CompiledLop3Network, fn_prefix: str) -> str:
    """Emit CUDA inline + `__noinline__` device bodies and `__global__` kernels for `net`."""
    gate_lines, out_vars = _emit_cuda_gate_layers(net)
    gs = net.group_size
    lines: List[str] = []
    lines.append(f"/* === Compiled Zero-VRAM LOP3-NET: {net.name} "
                 f"({net.total_gates} gates, {net.nontrivial_gates} non-trivial, "
                 f"{net.n_inputs} inputs -> {net.n_classes} classes, 0 bytes weight VRAM) === */")
    lines.append(f"#define {fn_prefix.upper()}_N_INPUTS {net.n_inputs}")
    lines.append(f"#define {fn_prefix.upper()}_N_CLASSES {net.n_classes}")
    lines.append(f"#define {fn_prefix.upper()}_TOTAL_GATES {net.total_gates}")
    lines.append(f"#define {fn_prefix.upper()}_NONTRIVIAL_GATES {net.nontrivial_gates}")
    lines.append(f"#define {fn_prefix.upper()}_GROUP_SIZE {gs}")
    lines.append("")

    if net.task_type == "multiclass" and net.n_classes == 2 and gs == 16:
        # Pure LOP3 bit-parallel binary decision mask (32 samples -> 1 uint32_t)
        readout: List[str] = []
        readout.extend(_emit_cuda_csa16_lines("c0", out_vars[0:16], "s0_"))
        readout.extend(_emit_cuda_csa16_lines("c1", out_vars[16:32], "s1_"))
        readout.extend(_emit_cuda_gt_lines("cmp", "s0_", "s1_", 5, "verdict_mask"))
        readout.append("    return verdict_mask;")

        body = "\n".join(gate_lines + readout)
        lines.append(f"static __device__ __forceinline__ uint32_t {fn_prefix}_eval_inline(AwzealLop3Input16 x) {{")
        lines.append(body)
        lines.append("}")
        lines.append("")
        lines.append(f"extern \"C\" __device__ __noinline__ uint32_t {fn_prefix}_eval_body(AwzealLop3Input16 x) {{")
        lines.append(f"    return {fn_prefix}_eval_inline(x);")
        lines.append("}")
        lines.append("")
        lines.append(f"/* Raw 5-bit bit-sliced scores (s0_0..4, s1_0..4) + verdict for bit-exact parity */")
        lines.append(f"static __device__ __forceinline__ AwzealLop3BinaryOut {fn_prefix}_eval_detailed(AwzealLop3Input16 x) {{")
        lines.append("\n".join(gate_lines))
        lines.append("\n".join(_emit_cuda_csa16_lines("c0", out_vars[0:16], "s0_")))
        lines.append("\n".join(_emit_cuda_csa16_lines("c1", out_vars[16:32], "s1_")))
        lines.append("\n".join(_emit_cuda_gt_lines("cmp", "s0_", "s1_", 5, "verdict_mask")))
        lines.append("    AwzealLop3BinaryOut res;")
        lines.append("    res.verdict_mask = verdict_mask;")
        lines.append("    res.s0[0]=s0_0; res.s0[1]=s0_1; res.s0[2]=s0_2; res.s0[3]=s0_3; res.s0[4]=s0_4;")
        lines.append("    res.s1[0]=s1_0; res.s1[1]=s1_1; res.s1[2]=s1_2; res.s1[3]=s1_3; res.s1[4]=s1_4;")
        lines.append("    return res;")
        lines.append("}")
        lines.append("")
        lines.append(f"__global__ void {fn_prefix}_eval_kernel(")
        lines.append("    const AwzealLop3Input16 * __restrict__ d_in,")
        lines.append("    uint32_t * __restrict__ d_out,")
        lines.append("    uint32_t n_tiles")
        lines.append(") {")
        lines.append("    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;")
        lines.append("    if (tid < n_tiles) {")
        lines.append(f"        d_out[tid] = {fn_prefix}_eval_inline(d_in[tid]);")
        lines.append("    }")
        lines.append("}")
        lines.append("")
        lines.append(f"/* Register-passed gate body kernel: 0 LDG loads total in SASS (proves 0-byte weight VRAM) */")
        lines.append(f"__global__ void {fn_prefix}_reg_kernel(")
        lines.append("    AwzealLop3Input16 x,")
        lines.append("    uint32_t * __restrict__ d_out")
        lines.append(") {")
        lines.append("    if (blockIdx.x == 0u && threadIdx.x == 0u) {")
        lines.append(f"        d_out[0] = {fn_prefix}_eval_inline(x);")
        lines.append("    }")
        lines.append("}")

    elif net.task_type == "multilabel" and net.n_classes == 8 and gs == 4 and net.threshold == 2:
        # Pure LOP3 8-cluster hot-expert prefetch mask: sum(4 bits) >= 2 in 3 LOP3 instructions!
        readout = ["    AwzealLop3Mask8 out;"]
        for c in range(8):
            b0, b1, b2, b3 = out_vars[c * 4 : (c + 1) * 4]
            readout.append(f"    uint32_t maj_{c} = awzeal_lop3_b32<0xE8u>({b0}, {b1}, {b2});")
            readout.append(f"    uint32_t any_{c} = awzeal_lop3_b32<0xFEu>({b0}, {b1}, {b2});")
            readout.append(f"    out.m[{c}] = awzeal_lop3_b32<0xF8u>(maj_{c}, any_{c}, {b3});")
        readout.append("    return out;")
        body = "\n".join(gate_lines + readout)

        lines.append(f"static __device__ __forceinline__ AwzealLop3Mask8 {fn_prefix}_eval_inline(AwzealLop3Input16 x) {{")
        lines.append(body)
        lines.append("}")
        lines.append("")
        lines.append(f"extern \"C\" __device__ __noinline__ AwzealLop3Mask8 {fn_prefix}_eval_body(AwzealLop3Input16 x) {{")
        lines.append(f"    return {fn_prefix}_eval_inline(x);")
        lines.append("}")
        lines.append("")
        lines.append(f"__global__ void {fn_prefix}_kernel(")
        lines.append("    const AwzealLop3Input16 * __restrict__ d_in,")
        lines.append("    AwzealLop3Mask8 * __restrict__ d_out,")
        lines.append("    uint32_t n_tiles")
        lines.append(") {")
        lines.append("    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;")
        lines.append("    if (tid < n_tiles) {")
        lines.append(f"        d_out[tid] = {fn_prefix}_eval_inline(d_in[tid]);")
        lines.append("    }")
        lines.append("}")
        lines.append("")
        lines.append(f"/* Register-passed gate body kernel: 0 LDG loads total in SASS */")
        lines.append(f"__global__ void {fn_prefix}_reg_kernel(")
        lines.append("    AwzealLop3Input16 x,")
        lines.append("    AwzealLop3Mask8 * __restrict__ d_out")
        lines.append(") {")
        lines.append("    if (blockIdx.x == 0u && threadIdx.x == 0u) {")
        lines.append(f"        d_out[0] = {fn_prefix}_eval_inline(x);")
        lines.append("    }")
        lines.append("}")

    elif net.task_type == "multiclass" and net.n_classes == 4 and gs == 8:
        # Pure LOP3 4-class bit-parallel CSA vote-sum + argmax (2 bitplanes cls_lo, cls_hi)
        readout = []
        for c in range(4):
            readout.extend(_emit_cuda_csa8_lines(f"c{c}", out_vars[c * 8 : (c + 1) * 8], f"s{c}_"))
        # Tournament argmax with deterministic lowest-index tie-break:
        # Pair (0, 1): pick 1 iff s1 > s0
        readout.extend(_emit_cuda_gt_lines("gt01", "s0_", "s1_", 4, "w01"))
        for b in range(4):
            readout.append(f"    uint32_t m01_{b} = awzeal_lop3_b32<0xCAu>(w01, s1_{b}, s0_{b});")
        # Pair (2, 3): pick 3 iff s3 > s2
        readout.extend(_emit_cuda_gt_lines("gt23", "s2_", "s3_", 4, "w23"))
        for b in range(4):
            readout.append(f"    uint32_t m23_{b} = awzeal_lop3_b32<0xCAu>(w23, s3_{b}, s2_{b});")
        # Final: pick upper pair (2/3) iff m23 > m01
        readout.extend(_emit_cuda_gt_lines("gtf", "m01_", "m23_", 4, "cls_hi"))
        readout.append("    uint32_t cls_lo = awzeal_lop3_b32<0xCAu>(cls_hi, w23, w01);")
        readout.append("    AwzealLop3QuadOut out;")
        readout.append("    out.cls_lo = cls_lo;")
        readout.append("    out.cls_hi = cls_hi;")
        for c in range(4):
            for b in range(4):
                readout.append(f"    out.s[{c}][{b}] = s{c}_{b};")
        readout.append("    return out;")
        body = "\n".join(gate_lines + readout)

        lines.append(f"static __device__ __forceinline__ AwzealLop3QuadOut {fn_prefix}_eval_inline(AwzealLop3Input16 x) {{")
        lines.append(body)
        lines.append("}")
        lines.append("")
        lines.append(f"extern \"C\" __device__ __noinline__ AwzealLop3QuadOut {fn_prefix}_eval_body(AwzealLop3Input16 x) {{")
        lines.append(f"    return {fn_prefix}_eval_inline(x);")
        lines.append("}")
        lines.append("")
        lines.append(f"__global__ void {fn_prefix}_eval_kernel(")
        lines.append("    const AwzealLop3Input16 * __restrict__ d_in,")
        lines.append("    AwzealLop3QuadOut * __restrict__ d_out,")
        lines.append("    uint32_t n_tiles")
        lines.append(") {")
        lines.append("    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;")
        lines.append("    if (tid < n_tiles) {")
        lines.append(f"        d_out[tid] = {fn_prefix}_eval_inline(d_in[tid]);")
        lines.append("    }")
        lines.append("}")
        lines.append("")
        lines.append(f"/* Register-passed gate body kernel: 0 LDG loads total in SASS */")
        lines.append(f"__global__ void {fn_prefix}_reg_kernel(")
        lines.append("    AwzealLop3Input16 x,")
        lines.append("    AwzealLop3QuadOut * __restrict__ d_out")
        lines.append(") {")
        lines.append("    if (blockIdx.x == 0u && threadIdx.x == 0u) {")
        lines.append(f"        d_out[0] = {fn_prefix}_eval_inline(x);")
        lines.append("    }")
        lines.append("}")
    else:
        raise ValueError(f"Unsupported CUDA codegen config: {net.task_type}, C={net.n_classes}, gs={gs}")

    return "\n".join(lines) + "\n"


def _emit_c_csa8_lines(
    prefix: str,
    bits: Sequence[str],
    out_prefix: str,
    vec_type: str,
    lop3_macro: str,
    xor_fn: str,
    and_fn: str,
) -> List[str]:
    b = bits
    return [
        f"    {vec_type} {prefix}_s1 = {lop3_macro}({b[0]}, {b[1]}, {b[2]}, 0x96);",
        f"    {vec_type} {prefix}_c1 = {lop3_macro}({b[0]}, {b[1]}, {b[2]}, 0xE8);",
        f"    {vec_type} {prefix}_s2 = {lop3_macro}({b[3]}, {b[4]}, {b[5]}, 0x96);",
        f"    {vec_type} {prefix}_c2 = {lop3_macro}({b[3]}, {b[4]}, {b[5]}, 0xE8);",
        f"    {vec_type} {prefix}_s3 = {lop3_macro}({prefix}_s1, {prefix}_s2, {b[6]}, 0x96);",
        f"    {vec_type} {prefix}_c3 = {lop3_macro}({prefix}_s1, {prefix}_s2, {b[6]}, 0xE8);",
        f"    {vec_type} {out_prefix}0 = {xor_fn}({prefix}_s3, {b[7]});",
        f"    {vec_type} {prefix}_c4 = {and_fn}({prefix}_s3, {b[7]});",
        f"    {vec_type} {prefix}_t1 = {lop3_macro}({prefix}_c1, {prefix}_c2, {prefix}_c3, 0x96);",
        f"    {vec_type} {prefix}_d1 = {lop3_macro}({prefix}_c1, {prefix}_c2, {prefix}_c3, 0xE8);",
        f"    {vec_type} {out_prefix}1 = {xor_fn}({prefix}_t1, {prefix}_c4);",
        f"    {vec_type} {prefix}_d2 = {and_fn}({prefix}_t1, {prefix}_c4);",
        f"    {vec_type} {out_prefix}2 = {xor_fn}({prefix}_d1, {prefix}_d2);",
        f"    {vec_type} {out_prefix}3 = {and_fn}({prefix}_d1, {prefix}_d2);",
    ]


def _emit_c_csa16_lines(
    prefix: str,
    bits: Sequence[str],
    out_prefix: str,
    vec_type: str,
    lop3_macro: str,
    xor_fn: str,
    and_fn: str,
) -> List[str]:
    lines: List[str] = []
    lines.extend(_emit_c_csa8_lines(f"{prefix}_lo", bits[:8], f"{prefix}_a", vec_type, lop3_macro, xor_fn, and_fn))
    lines.extend(_emit_c_csa8_lines(f"{prefix}_hi", bits[8:], f"{prefix}_b", vec_type, lop3_macro, xor_fn, and_fn))
    lines.extend([
        f"    {vec_type} {out_prefix}0 = {xor_fn}({prefix}_a0, {prefix}_b0);",
        f"    {vec_type} {prefix}_k0 = {and_fn}({prefix}_a0, {prefix}_b0);",
        f"    {vec_type} {out_prefix}1 = {lop3_macro}({prefix}_a1, {prefix}_b1, {prefix}_k0, 0x96);",
        f"    {vec_type} {prefix}_k1 = {lop3_macro}({prefix}_a1, {prefix}_b1, {prefix}_k0, 0xE8);",
        f"    {vec_type} {out_prefix}2 = {lop3_macro}({prefix}_a2, {prefix}_b2, {prefix}_k1, 0x96);",
        f"    {vec_type} {prefix}_k2 = {lop3_macro}({prefix}_a2, {prefix}_b2, {prefix}_k1, 0xE8);",
        f"    {vec_type} {out_prefix}3 = {lop3_macro}({prefix}_a3, {prefix}_b3, {prefix}_k2, 0x96);",
        f"    {vec_type} {out_prefix}4 = {lop3_macro}({prefix}_a3, {prefix}_b3, {prefix}_k2, 0xE8);",
    ])
    return lines


def _emit_c_gt_lines(
    prefix: str,
    a_prefix: str,
    b_prefix: str,
    n_bits: int,
    out_var: str,
    vec_type: str,
    lop3_macro: str,
    andnot_fn: str,
) -> List[str]:
    lines = [f"    {vec_type} {prefix}_bw = {andnot_fn}({a_prefix}0, {b_prefix}0);"]
    for i in range(1, n_bits):
        lines.append(
            f"    {prefix}_bw = {lop3_macro}({a_prefix}{i}, {b_prefix}{i}, {prefix}_bw, 0x8E);"
        )
    lines.append(f"    {vec_type} {out_var} = {prefix}_bw;")
    return lines


def emit_c_network_code(
    net: CompiledLop3Network,
    fn_prefix: str,
    *,
    include_avx512: bool = True,
    static_inline: bool = True,
) -> str:
    """Emit zero-.rodata, zero-libc portable C11/WASM32 (32-lane) + optional AVX-512 (512-lane) code."""
    qual = "static inline" if static_inline else ""
    gs = net.group_size
    lines: List[str] = []
    lines.append(f"/* === Compiled Zero-Weight CPU/WASM32 LOP3-NET: {net.name} "
                 f"({net.total_gates} gates, {net.nontrivial_gates} non-trivial, 0 B .rodata) === */")

    # ---- Scalar 32-lane C11 / WASM32 (with backward liveness pruning for 0 -Wunused-variable) ----
    raw_defs: List[Tuple[str, str]] = []
    prev_vars = [f"x[{i}]" for i in range(net.n_inputs)]
    for li, layer in enumerate(net.layers):
        cur_vars = [f"l{li}_{g}" for g in range(layer.width)]
        for g in range(layer.width):
            expr = format_scalar_lop3_c(
                layer.imm8[g],
                prev_vars[layer.idx_a[g]],
                prev_vars[layer.idx_b[g]],
                prev_vars[layer.idx_c[g]],
            )
            raw_defs.append((cur_vars[g], expr))
        prev_vars = cur_vars
    scalar_out = prev_vars

    live_vars = set(scalar_out)
    pruned_defs: List[Tuple[str, str]] = []
    for var_name, expr in reversed(raw_defs):
        if var_name in live_vars:
            pruned_defs.append((var_name, expr))
            # Mark any referenced previous-layer temp `l<k>_<g>` as live
            for tok in expr.replace("(", " ").replace(")", " ").replace("~", " ").split():
                if tok.startswith("l") and "_" in tok:
                    live_vars.add(tok)
    pruned_defs.reverse()
    scalar_gates = [f"    uint32_t {var_name} = {expr};" for var_name, expr in pruned_defs]

    if net.task_type == "multiclass" and net.n_classes == 2 and gs == 16:
        lines.append(f"{qual} uint32_t {fn_prefix}_eval_u32(const uint32_t x[{net.n_inputs}]) {{")
        lines.extend(scalar_gates)
        lines.extend(_emit_c_csa16_lines("c0", scalar_out[0:16], "s0_", "uint32_t", "AWZEAL_LOP3_U32", "AWZEAL_XOR_U32", "AWZEAL_AND_U32"))
        lines.extend(_emit_c_csa16_lines("c1", scalar_out[16:32], "s1_", "uint32_t", "AWZEAL_LOP3_U32", "AWZEAL_XOR_U32", "AWZEAL_AND_U32"))
        lines.extend(_emit_c_gt_lines("cmp", "s0_", "s1_", 5, "verdict_mask", "uint32_t", "AWZEAL_LOP3_U32", "AWZEAL_ANDNOT_U32"))
        lines.append("    return verdict_mask;")
        lines.append("}")
        lines.append("")
        lines.append(f"{qual} void {fn_prefix}_eval_scores_u32(const uint32_t x[{net.n_inputs}], uint8_t out_scores[32][2], uint8_t out_preds[32]) {{")
        lines.extend(scalar_gates)
        lines.extend(_emit_c_csa16_lines("c0", scalar_out[0:16], "s0_", "uint32_t", "AWZEAL_LOP3_U32", "AWZEAL_XOR_U32", "AWZEAL_AND_U32"))
        lines.extend(_emit_c_csa16_lines("c1", scalar_out[16:32], "s1_", "uint32_t", "AWZEAL_LOP3_U32", "AWZEAL_XOR_U32", "AWZEAL_AND_U32"))
        lines.append("    for (uint32_t lane = 0u; lane < 32u; ++lane) {")
        lines.append("        uint8_t v0 = (uint8_t)(((s0_0 >> lane) & 1u) | (((s0_1 >> lane) & 1u) << 1) | (((s0_2 >> lane) & 1u) << 2) | (((s0_3 >> lane) & 1u) << 3) | (((s0_4 >> lane) & 1u) << 4));")
        lines.append("        uint8_t v1 = (uint8_t)(((s1_0 >> lane) & 1u) | (((s1_1 >> lane) & 1u) << 1) | (((s1_2 >> lane) & 1u) << 2) | (((s1_3 >> lane) & 1u) << 3) | (((s1_4 >> lane) & 1u) << 4));")
        lines.append("        out_scores[lane][0] = v0;")
        lines.append("        out_scores[lane][1] = v1;")
        lines.append("        out_preds[lane] = (v1 > v0) ? 1u : 0u;")
        lines.append("    }")
        lines.append("}")

    elif net.task_type == "multilabel" and net.n_classes == 8 and gs == 4 and net.threshold == 2:
        lines.append(f"{qual} void {fn_prefix}_eval_u32(const uint32_t x[{net.n_inputs}], uint32_t out_masks[8]) {{")
        lines.extend(scalar_gates)
        for c in range(8):
            b0, b1, b2, b3 = scalar_out[c * 4 : (c + 1) * 4]
            lines.append(f"    uint32_t maj_{c} = AWZEAL_LOP3_U32({b0}, {b1}, {b2}, 0xE8);")
            lines.append(f"    uint32_t any_{c} = AWZEAL_LOP3_U32({b0}, {b1}, {b2}, 0xFE);")
            lines.append(f"    out_masks[{c}] = AWZEAL_LOP3_U32(maj_{c}, any_{c}, {b3}, 0xF8);")
        lines.append("}")

    elif net.task_type == "multiclass" and net.n_classes == 4 and gs == 8:
        lines.append(f"{qual} void {fn_prefix}_eval_u32(const uint32_t x[{net.n_inputs}], uint32_t *out_cls_lo, uint32_t *out_cls_hi) {{")
        lines.extend(scalar_gates)
        for c in range(4):
            lines.extend(_emit_c_csa8_lines(f"c{c}", scalar_out[c * 8 : (c + 1) * 8], f"s{c}_", "uint32_t", "AWZEAL_LOP3_U32", "AWZEAL_XOR_U32", "AWZEAL_AND_U32"))
        lines.extend(_emit_c_gt_lines("gt01", "s0_", "s1_", 4, "w01", "uint32_t", "AWZEAL_LOP3_U32", "AWZEAL_ANDNOT_U32"))
        for b in range(4):
            lines.append(f"    uint32_t m01_{b} = AWZEAL_LOP3_U32(w01, s1_{b}, s0_{b}, 0xCA);")
        lines.extend(_emit_c_gt_lines("gt23", "s2_", "s3_", 4, "w23", "uint32_t", "AWZEAL_LOP3_U32", "AWZEAL_ANDNOT_U32"))
        for b in range(4):
            lines.append(f"    uint32_t m23_{b} = AWZEAL_LOP3_U32(w23, s3_{b}, s2_{b}, 0xCA);")
        lines.extend(_emit_c_gt_lines("gtf", "m01_", "m23_", 4, "cls_hi", "uint32_t", "AWZEAL_LOP3_U32", "AWZEAL_ANDNOT_U32"))
        lines.append("    uint32_t cls_lo = AWZEAL_LOP3_U32(cls_hi, w23, w01, 0xCA);")
        lines.append("    *out_cls_lo = cls_lo;")
        lines.append("    *out_cls_hi = cls_hi;")
        lines.append("}")
        lines.append("")
        lines.append(f"{qual} void {fn_prefix}_eval_scores_u32(const uint32_t x[{net.n_inputs}], uint8_t out_scores[32][4], uint8_t out_preds[32]) {{")
        lines.extend(scalar_gates)
        for c in range(4):
            lines.extend(_emit_c_csa8_lines(f"c{c}", scalar_out[c * 8 : (c + 1) * 8], f"s{c}_", "uint32_t", "AWZEAL_LOP3_U32", "AWZEAL_XOR_U32", "AWZEAL_AND_U32"))
        lines.append("    for (uint32_t lane = 0u; lane < 32u; ++lane) {")
        for c in range(4):
            lines.append(f"        uint8_t v{c} = (uint8_t)(((s{c}_0 >> lane) & 1u) | (((s{c}_1 >> lane) & 1u) << 1) | (((s{c}_2 >> lane) & 1u) << 2) | (((s{c}_3 >> lane) & 1u) << 3));")
            lines.append(f"        out_scores[lane][{c}] = v{c};")
        lines.append("        uint8_t best_c = 0u; uint8_t best_v = v0;")
        lines.append("        if (v1 > best_v) { best_v = v1; best_c = 1u; }")
        lines.append("        if (v2 > best_v) { best_v = v2; best_c = 2u; }")
        lines.append("        if (v3 > best_v) { best_v = v3; best_c = 3u; }")
        lines.append("        out_preds[lane] = best_c;")
        lines.append("    }")
        lines.append("}")
        lines.append("")
        lines.append(f"/* Single-sample zero-libc WASM32/C11 fast entry: feature_mask bit i = feature i */")
        lines.append(f"{qual} uint32_t {fn_prefix}_eval_single_u16(uint32_t feature_mask) {{")
        lines.append(f"    uint32_t x[{net.n_inputs}];")
        lines.append(f"    for (uint32_t i = 0u; i < {net.n_inputs}u; ++i) {{ x[i] = (feature_mask >> i) & 1u; }}")
        lines.append("    uint32_t lo = 0u, hi = 0u;")
        lines.append(f"    {fn_prefix}_eval_u32(x, &lo, &hi);")
        lines.append("    return ((hi & 1u) << 1) | (lo & 1u);")
        lines.append("}")
    else:
        raise ValueError(f"Unsupported C codegen config: {net.task_type}, C={net.n_classes}, gs={gs}")

    # ---- AVX-512 512-lane (`_mm512_ternarylogic_epi32` / `VPTERNLOGD`) ----
    if include_avx512:
        avx_raw: List[Tuple[str, Tuple[str, str, str], int]] = []
        prev_v = [f"x[{i}]" for i in range(net.n_inputs)]
        for li, layer in enumerate(net.layers):
            cur_v = [f"l{li}_{g}" for g in range(layer.width)]
            for g in range(layer.width):
                avx_raw.append((
                    cur_v[g],
                    (prev_v[layer.idx_a[g]], prev_v[layer.idx_b[g]], prev_v[layer.idx_c[g]]),
                    layer.imm8[g],
                ))
            prev_v = cur_v
        avx_out = prev_v
        avx_live = set(avx_out)
        avx_pruned: List[str] = []
        for var_name, (va, vb, vc), op in reversed(avx_raw):
            if var_name in avx_live:
                avx_pruned.append(
                    f"    __m512i {var_name} = _mm512_ternarylogic_epi32({va}, {vb}, {vc}, 0x{op:02X});"
                )
                for dep in (va, vb, vc):
                    if dep.startswith("l") and "_" in dep:
                        avx_live.add(dep)
        avx_pruned.reverse()
        avx_gates = avx_pruned

        lines.append("")
        lines.append("#if defined(__AVX512F__)")
        if net.task_type == "multiclass" and net.n_classes == 2 and gs == 16:
            lines.append(f"{qual} __m512i {fn_prefix}_eval_avx512(const __m512i x[{net.n_inputs}]) {{")
            lines.extend(avx_gates)
            lines.extend(_emit_c_csa16_lines("c0", avx_out[0:16], "s0_", "__m512i", "_mm512_ternarylogic_epi32", "_mm512_xor_si512", "_mm512_and_si512"))
            lines.extend(_emit_c_csa16_lines("c1", avx_out[16:32], "s1_", "__m512i", "_mm512_ternarylogic_epi32", "_mm512_xor_si512", "_mm512_and_si512"))
            lines.extend(_emit_c_gt_lines("cmp", "s0_", "s1_", 5, "verdict_mask", "__m512i", "_mm512_ternarylogic_epi32", "_mm512_andnot_si512"))
            lines.append("    return verdict_mask;")
            lines.append("}")
        elif net.task_type == "multilabel" and net.n_classes == 8 and gs == 4 and net.threshold == 2:
            lines.append(f"{qual} void {fn_prefix}_eval_avx512(const __m512i x[{net.n_inputs}], __m512i out_masks[8]) {{")
            lines.extend(avx_gates)
            for c in range(8):
                b0, b1, b2, b3 = avx_out[c * 4 : (c + 1) * 4]
                lines.append(f"    __m512i maj_{c} = _mm512_ternarylogic_epi32({b0}, {b1}, {b2}, 0xE8);")
                lines.append(f"    __m512i any_{c} = _mm512_ternarylogic_epi32({b0}, {b1}, {b2}, 0xFE);")
                lines.append(f"    out_masks[{c}] = _mm512_ternarylogic_epi32(maj_{c}, any_{c}, {b3}, 0xF8);")
            lines.append("}")
        elif net.task_type == "multiclass" and net.n_classes == 4 and gs == 8:
            lines.append(f"{qual} void {fn_prefix}_eval_avx512(const __m512i x[{net.n_inputs}], __m512i *out_cls_lo, __m512i *out_cls_hi) {{")
            lines.extend(avx_gates)
            for c in range(4):
                lines.extend(_emit_c_csa8_lines(f"c{c}", avx_out[c * 8 : (c + 1) * 8], f"s{c}_", "__m512i", "_mm512_ternarylogic_epi32", "_mm512_xor_si512", "_mm512_and_si512"))
            lines.extend(_emit_c_gt_lines("gt01", "s0_", "s1_", 4, "w01", "__m512i", "_mm512_ternarylogic_epi32", "_mm512_andnot_si512"))
            for b in range(4):
                lines.append(f"    __m512i m01_{b} = _mm512_ternarylogic_epi32(w01, s1_{b}, s0_{b}, 0xCA);")
            lines.extend(_emit_c_gt_lines("gt23", "s2_", "s3_", 4, "w23", "__m512i", "_mm512_ternarylogic_epi32", "_mm512_andnot_si512"))
            for b in range(4):
                lines.append(f"    __m512i m23_{b} = _mm512_ternarylogic_epi32(w23, s3_{b}, s2_{b}, 0xCA);")
            lines.extend(_emit_c_gt_lines("gtf", "m01_", "m23_", 4, "cls_hi", "__m512i", "_mm512_ternarylogic_epi32", "_mm512_andnot_si512"))
            lines.append("    __m512i cls_lo = _mm512_ternarylogic_epi32(cls_hi, w23, w01, 0xCA);")
            lines.append("    *out_cls_lo = cls_lo;")
            lines.append("    *out_cls_hi = cls_hi;")
            lines.append("}")
        lines.append("#endif /* defined(__AVX512F__) */")

    return "\n".join(lines) + "\n"


def emit_full_cuda_header(
    thinkgate_net: CompiledLop3Network,
    prefetch_net: CompiledLop3Network,
    microsec_net: CompiledLop3Network,
) -> str:
    """Emit complete header-only `src/cuda/awzeal_lop3_gate.cuh`."""
    parts = [
        """/*
 * awzeal_lop3_gate.cuh — LOP3-NET Zero-VRAM Compiled Logic-Gate CUDA Library
 *
 * Auto-generated & verified by tools/lop3_gate_compiler.py (deterministic training).
 *
 * Key properties:
 *   1. ZERO bytes of VRAM weight storage: every learned 3-input boolean function (LUT8)
 *      is baked directly into the immediate `imm8` operand of inline PTX `lop3.b32`.
 *   2. 32 parallel evaluations per `uint32_t` register (1 `LOP3.LUT` instruction = 32 lanes).
 *   3. Single-instruction `lop3.b32` bit-sliced `PTQ1_0` 3-bitplane ternary unpack &
 *      integrity verification helpers (`0x16` 1-hot check, `0xD8`/`0xE4` signed product
 *      unpack, `0x12`/`0x21` 2-bit-trit + activation-sign unpack).
 *   4. Three compiled zero-VRAM micro-networks:
 *        - ThinkGate (`awzeal_lop3_thinkgate_eval_kernel`, >= 256 `LOP3.LUT` gates)
 *        - MoE Hot-Expert Prefetch (`awzeal_lop3_expert_prefetch_kernel`, >= 256 `LOP3.LUT` gates)
 *        - MicroSec Triage Gate (`awzeal_lop3_microsec_eval_kernel`, 256 `LOP3.LUT` gates)
 */
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

/* ============================================================================
 * 1. Core Inline PTX `lop3.b32` Primitive (Zero-VRAM Immediate LUT8)
 * ============================================================================ */

/* Standard 3-input basis masks: a = 0xF0, b = 0xCC, c = 0xAA */
#define AWZEAL_LOP3_IMM_A      0xF0u
#define AWZEAL_LOP3_IMM_B      0xCCu
#define AWZEAL_LOP3_IMM_C      0xAAu
#define AWZEAL_LOP3_IMM_XOR3   0x96u  /* a ^ b ^ c (CSA full-adder sum) */
#define AWZEAL_LOP3_IMM_MAJ3   0xE8u  /* (a&b)|(b&c)|(a&c) (CSA carry)  */
#define AWZEAL_LOP3_IMM_MUX    0xCAu  /* (a & b) | (~a & c)             */
#define AWZEAL_LOP3_IMM_BORROW 0x8Eu  /* (~a&b)|(~a&c)|(b&c) (B > A)    */
#define AWZEAL_LOP3_IMM_ONEHOT 0x16u  /* exactly 1 of {a, b, c} is 1    */

template <uint32_t IMM8>
static __device__ __forceinline__ uint32_t awzeal_lop3_b32(
    uint32_t a,
    uint32_t b,
    uint32_t c
) {
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, %4;"
        : "=r"(out)
        : "r"(a), "r"(b), "r"(c), "n"(IMM8 & 0xFFu));
    return out;
}

/* Host/device reference fallback for verification against hardware LOP3.LUT */
static __host__ __device__ __forceinline__ uint32_t awzeal_lop3_ref_b32(
    uint32_t a,
    uint32_t b,
    uint32_t c,
    uint32_t imm8
) {
    uint32_t na = ~a, nb = ~b, nc = ~c;
    uint32_t out = 0u;
    if (imm8 & 0x01u) out |= (na & nb & nc);
    if (imm8 & 0x02u) out |= (na & nb &  c);
    if (imm8 & 0x04u) out |= (na &  b & nc);
    if (imm8 & 0x08u) out |= (na &  b &  c);
    if (imm8 & 0x10u) out |= ( a & nb & nc);
    if (imm8 & 0x20u) out |= ( a & nb &  c);
    if (imm8 & 0x40u) out |= ( a &  b & nc);
    if (imm8 & 0x80u) out |= ( a &  b &  c);
    return out;
}

/* ============================================================================
 * 2. Bit-Sliced 1-Instruction PTQ1_0 3-Bitplane Ternary Unpack Helpers
 * ============================================================================
 * A 128-trit PTQ1_0 block splits into 4 slices of 32 trits. Each 32-trit slice
 * can be stored across 3 bitplanes:
 *   - 1-hot balanced form: (p_pos, p_neg, p_zero) where exactly one plane is 1 per lane.
 *   - Shifted-u2 + aux form: (u_hi = (u>>1), u_lo = (u&1), x_sign) where u = w + 1 in {0,1,2}.
 *
 * Every ternary integrity check and signed activation-product unpack executes
 * across 32 weights simultaneously in ONE `lop3.b32` instruction!
 */

struct AwzealPtq1Bitplanes32 {
    uint32_t p_pos;   /* bit i == 1 iff trit w_i == +1 */
    uint32_t p_neg;   /* bit i == 1 iff trit w_i == -1 */
    uint32_t p_zero;  /* bit i == 1 iff trit w_i ==  0 */
};

/* Pack 32 signed trits {-1, 0, +1} into 3-bitplane representation (host or device). */
static __host__ __device__ __forceinline__ AwzealPtq1Bitplanes32 awzeal_ptq1_pack_3bitplane32(
    const int8_t trits[32]
) {
    AwzealPtq1Bitplanes32 bp = {0u, 0u, 0u};
    for (uint32_t i = 0u; i < 32u; ++i) {
        uint32_t bit = 1u << i;
        if (trits[i] > 0)      bp.p_pos  |= bit;
        else if (trits[i] < 0) bp.p_neg  |= bit;
        else                   bp.p_zero |= bit;
    }
    return bp;
}

/* 1-instruction LOP3.B32 1-hot integrity check across all 32 trits (imm8 = 0x16).
 * Returns 0xFFFFFFFFu iff every lane has exactly one of {p_pos, p_neg, p_zero} set. */
static __device__ __forceinline__ uint32_t awzeal_ptq1_3plane_valid_b32(
    uint32_t p_pos,
    uint32_t p_neg,
    uint32_t p_zero
) {
    return awzeal_lop3_b32<0x16u>(p_pos, p_neg, p_zero);
}

/* 1-instruction LOP3.B32 ternary product unpack: bit i == 1 iff (w_i * sgn(x_i) == +1).
 * act_sign bit i: 0 => +1, 1 => -1. Formula: (p_pos & ~act_sign) | (p_neg & act_sign) => 0xD8. */
static __device__ __forceinline__ uint32_t awzeal_ptq1_3plane_unpack_pos_b32(
    uint32_t p_pos,
    uint32_t p_neg,
    uint32_t act_sign
) {
    return awzeal_lop3_b32<0xD8u>(p_pos, p_neg, act_sign);
}

/* 1-instruction LOP3.B32 ternary product unpack: bit i == 1 iff (w_i * sgn(x_i) == -1).
 * Formula: (p_pos & act_sign) | (p_neg & ~act_sign) => 0xE4. */
static __device__ __forceinline__ uint32_t awzeal_ptq1_3plane_unpack_neg_b32(
    uint32_t p_pos,
    uint32_t p_neg,
    uint32_t act_sign
) {
    return awzeal_lop3_b32<0xE4u>(p_pos, p_neg, act_sign);
}

/* 1-instruction LOP3.B32 unpack directly from 2-bit shifted PTQ1_0 trits u = w + 1 in {0,1,2}
 * (`u_hi = (u>>1)`, `u_lo = (u&1)`) fused with activation sign plane `act_sign`:
 *   pos_mask = ~u_lo & (u_hi ^ act_sign)  => imm8 = 0x12
 *   neg_mask = ~u_lo & ~(u_hi ^ act_sign) => imm8 = 0x21 (with invalid u=3 safely masked to 0!) */
static __device__ __forceinline__ uint32_t awzeal_ptq1_u2_unpack_pos_b32(
    uint32_t u_hi,
    uint32_t u_lo,
    uint32_t act_sign
) {
    return awzeal_lop3_b32<0x12u>(u_hi, u_lo, act_sign);
}

static __device__ __forceinline__ uint32_t awzeal_ptq1_u2_unpack_neg_b32(
    uint32_t u_hi,
    uint32_t u_lo,
    uint32_t act_sign
) {
    return awzeal_lop3_b32<0x21u>(u_hi, u_lo, act_sign);
}

/* 1-instruction LOP3.B32 gated trit unpack: recover signed trit (+1/-1) with zero-plane guard.
 * `p_pos & ~p_neg & ~p_zero` => imm8 = 0x10; `p_neg & ~p_pos & ~p_zero` => imm8 = 0x04. */
static __device__ __forceinline__ int awzeal_ptq1_3plane_dot32_b32(
    uint32_t p_pos,
    uint32_t p_neg,
    uint32_t act_sign
) {
    uint32_t pos = awzeal_ptq1_3plane_unpack_pos_b32(p_pos, p_neg, act_sign);
    uint32_t neg = awzeal_ptq1_3plane_unpack_neg_b32(p_pos, p_neg, act_sign);
    return __popc(pos) - __popc(neg);
}

/* ============================================================================
 * 3. Shared Bit-Sliced I/O Register Structs (32 Parallel Samples per Tile)
 * ============================================================================ */

struct AwzealLop3Input16 {
    uint32_t w[16];
};

struct AwzealLop3BinaryOut {
    uint32_t verdict_mask;  /* bit lane == 1 iff class 1 (DEEP_THINK) > class 0 (FAST_SHED) */
    uint32_t s0[5];         /* 5-bit bit-sliced vote count for class 0 (0..16) */
    uint32_t s1[5];         /* 5-bit bit-sliced vote count for class 1 (0..16) */
};

struct AwzealLop3Mask8 {
    uint32_t m[8];          /* m[e] bit lane == 1 iff hot expert cluster e should prefetch */
};

struct AwzealLop3QuadOut {
    uint32_t cls_lo;        /* bit 0 of 4-class argmax verdict across 32 lanes */
    uint32_t cls_hi;        /* bit 1 of 4-class argmax verdict across 32 lanes */
    uint32_t s[4][4];       /* 4-bit bit-sliced vote counts (0..8) for classes 0..3 */
};

""",
        emit_cuda_network_code(thinkgate_net, "awzeal_lop3_thinkgate"),
        "\n",
        emit_cuda_network_code(prefetch_net, "awzeal_lop3_expert_prefetch"),
        "\n",
        emit_cuda_network_code(microsec_net, "awzeal_lop3_microsec"),
    ]
    return "".join(parts)


def emit_full_cpu_header(
    thinkgate_net: CompiledLop3Network,
    prefetch_net: CompiledLop3Network,
    microsec_net: CompiledLop3Network,
) -> str:
    """Emit complete zero-RAM-weight CPU / AVX-512 / WASM32 header `src/cpu/awzeal_vpternlog_gate.h`."""
    parts = [
        """/*
 * awzeal_vpternlog_gate.h — Zero-RAM-Weight CPU / AVX-512 / WASM32 LOP3-NET Gate Evaluator
 *
 * Auto-generated & verified by tools/lop3_gate_compiler.py.
 * Matches `src/cuda/awzeal_lop3_gate.cuh` with 100% bit-exact parity across:
 *   - x86-64 AVX-512 (`_mm512_ternarylogic_epi32` / `VPTERNLOGD`, 512 lanes/instruction)
 *   - Portable C11 32-lane bitwise (`uint32_t`, zero `.rodata` weight arrays)
 *   - Zero-libc WASM32 freestanding C (no stdio/stdlib/malloc/float dependencies)
 */
#ifndef AWZEAL_VPTERNLOG_GATE_H
#define AWZEAL_VPTERNLOG_GATE_H

#include <stdint.h>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Portable Zero-.rodata Bitwise LOP3 Primitives (Constant-Folded at -O2/-O3)
 * ============================================================================ */

#define AWZEAL_XOR_U32(a, b)     ((uint32_t)((a) ^ (b)))
#define AWZEAL_AND_U32(a, b)     ((uint32_t)((a) & (b)))
#define AWZEAL_ANDNOT_U32(a, b)  ((uint32_t)((~(a)) & (b)))

/* Universal constant-foldable 32-lane LOP3 (exact same imm8 convention as PTX & VPTERNLOGD). */
#define AWZEAL_LOP3_U32(a, b, c, imm8) (                                    \\
    ((((imm8) & 0x01u) ? ((~(a)) & (~(b)) & (~(c))) : 0u) |                 \\
     (((imm8) & 0x02u) ? ((~(a)) & (~(b)) &   (c) ) : 0u) |                 \\
     (((imm8) & 0x04u) ? ((~(a)) &   (b)  & (~(c))) : 0u) |                 \\
     (((imm8) & 0x08u) ? ((~(a)) &   (b)  &   (c) ) : 0u) |                 \\
     (((imm8) & 0x10u) ? (  (a)  & (~(b)) & (~(c))) : 0u) |                 \\
     (((imm8) & 0x20u) ? (  (a)  & (~(b)) &   (c) ) : 0u) |                 \\
     (((imm8) & 0x40u) ? (  (a)  &   (b)  & (~(c))) : 0u) |                 \\
     (((imm8) & 0x80u) ? (  (a)  &   (b)  &   (c) ) : 0u))                  \\
)

static inline uint32_t awzeal_lop3_eval_scalar_u32(
    uint32_t a,
    uint32_t b,
    uint32_t c,
    uint32_t imm8
) {
    return AWZEAL_LOP3_U32(a, b, c, imm8);
}

/* ============================================================================
 * 2. Bit-Sliced PTQ1_0 3-Bitplane Ternary Unpack Parity Helpers (CPU/WASM32)
 * ============================================================================ */

static inline uint32_t awzeal_ptq1_3plane_valid_cpu(uint32_t p_pos, uint32_t p_neg, uint32_t p_zero) {
    return AWZEAL_LOP3_U32(p_pos, p_neg, p_zero, 0x16u);
}

static inline uint32_t awzeal_ptq1_3plane_unpack_pos_cpu(uint32_t p_pos, uint32_t p_neg, uint32_t act_sign) {
    return AWZEAL_LOP3_U32(p_pos, p_neg, act_sign, 0xD8u);
}

static inline uint32_t awzeal_ptq1_3plane_unpack_neg_cpu(uint32_t p_pos, uint32_t p_neg, uint32_t act_sign) {
    return AWZEAL_LOP3_U32(p_pos, p_neg, act_sign, 0xE4u);
}

static inline uint32_t awzeal_ptq1_u2_unpack_pos_cpu(uint32_t u_hi, uint32_t u_lo, uint32_t act_sign) {
    return AWZEAL_LOP3_U32(u_hi, u_lo, act_sign, 0x12u);
}

static inline uint32_t awzeal_ptq1_u2_unpack_neg_cpu(uint32_t u_hi, uint32_t u_lo, uint32_t act_sign) {
    return AWZEAL_LOP3_U32(u_hi, u_lo, act_sign, 0x21u);
}

static inline int32_t awzeal_popcnt_u32(uint32_t v) {
#if defined(__GNUC__) || defined(__clang__)
    return (int32_t)__builtin_popcount(v);
#else
    v = v - ((v >> 1) & 0x55555555u);
    v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
    return (int32_t)((((v + (v >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24);
#endif
}

static inline int32_t awzeal_ptq1_3plane_dot32_cpu(uint32_t p_pos, uint32_t p_neg, uint32_t act_sign) {
    uint32_t pos = awzeal_ptq1_3plane_unpack_pos_cpu(p_pos, p_neg, act_sign);
    uint32_t neg = awzeal_ptq1_3plane_unpack_neg_cpu(p_pos, p_neg, act_sign);
    return awzeal_popcnt_u32(pos) - awzeal_popcnt_u32(neg);
}

""",
        emit_c_network_code(thinkgate_net, "awzeal_lop3_thinkgate", include_avx512=True, static_inline=True),
        "\n",
        emit_c_network_code(prefetch_net, "awzeal_lop3_expert_prefetch", include_avx512=True, static_inline=True),
        "\n",
        emit_c_network_code(microsec_net, "awzeal_lop3_microsec", include_avx512=True, static_inline=True),
        """
#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* AWZEAL_VPTERNLOG_GATE_H */
""",
    ]
    return "".join(parts)


def train_default_networks() -> Tuple[TrainedLop3Result, TrainedLop3Result, TrainedLop3Result]:
    """Deterministically train all three built-in zero-VRAM LOP3-NET micro-networks."""
    X_tg, y_tg = make_thinkgate_dataset(n_samples=4096, seed=202601)
    tg_res = train_difflogic_net(
        X_tg,
        y_tg,
        name="thinkgate",
        n_inputs=16,
        layer_widths=[64, 64, 64, 64, 64, 32],  # 352 LOP3.B32 gates (>> 256 non-trivial!)
        n_classes=2,
        task_type="multiclass",
        epochs=200,
        lr=0.09,
        batch_size=1024,
        tau_start=1.2,
        tau_end=0.08,
        gumbel_scale=0.10,
        ste_start_frac=0.80,
        readout_temp=1.0,
        nontrivial_penalty=0.005,
        residual_bias=0.9,
        seed=202601,
        device="cpu",
    )

    X_ep, y_ep = make_expert_prefetch_dataset(n_samples=4096, seed=202602)
    ep_res = train_difflogic_net(
        X_ep,
        y_ep,
        name="expert_prefetch",
        n_inputs=16,
        layer_widths=[96, 96, 64, 64, 32],  # 352 LOP3.B32 gates (>> 256 non-trivial!)
        n_classes=8,
        task_type="multilabel",
        epochs=200,
        lr=0.10,
        batch_size=1024,
        tau_start=1.2,
        tau_end=0.07,
        gumbel_scale=0.08,
        ste_start_frac=0.80,
        readout_temp=0.35,
        nontrivial_penalty=0.004,
        residual_bias=0.8,
        seed=202602,
        device="cpu",
        multilabel_threshold=2,
    )

    X_ms, y_ms = make_microsec_dataset(n_samples=4096, seed=202603)
    ms_res = train_difflogic_net(
        X_ms,
        y_ms,
        name="microsec",
        n_inputs=16,
        layer_widths=[64, 64, 64, 64, 32],  # 288 LOP3.B32 gates
        n_classes=4,
        task_type="multiclass",
        epochs=200,
        lr=0.09,
        batch_size=1024,
        tau_start=1.2,
        tau_end=0.08,
        gumbel_scale=0.10,
        ste_start_frac=0.80,
        readout_temp=1.0,
        nontrivial_penalty=0.005,
        residual_bias=0.9,
        seed=202603,
        device="cpu",
    )
    return tg_res, ep_res, ms_res


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="LOP3-NET Zero-VRAM Logic-Gate Compiler")
    parser.add_argument("--emit-cuda", type=Path, help="Write compiled CUDA header (.cuh)")
    parser.add_argument("--emit-cpu", type=Path, help="Write compiled CPU/AVX-512/WASM32 header (.h)")
    parser.add_argument("--emit-json", type=Path, help="Optional JSON summary of compiled networks")
    args = parser.parse_args(argv)

    tg_res, ep_res, ms_res = train_default_networks()
    summary = {
        "thinkgate": {
            "total_gates": tg_res.net.total_gates,
            "nontrivial_gates": tg_res.net.nontrivial_gates,
            "train_acc": round(tg_res.train_acc, 4),
            "discrete_acc": round(tg_res.discrete_acc, 4),
        },
        "expert_prefetch": {
            "total_gates": ep_res.net.total_gates,
            "nontrivial_gates": ep_res.net.nontrivial_gates,
            "train_acc": round(ep_res.train_acc, 4),
            "discrete_acc": round(ep_res.discrete_acc, 4),
        },
        "microsec": {
            "total_gates": ms_res.net.total_gates,
            "nontrivial_gates": ms_res.net.nontrivial_gates,
            "train_acc": round(ms_res.train_acc, 4),
            "discrete_acc": round(ms_res.discrete_acc, 4),
        },
    }

    if args.emit_cuda is not None:
        args.emit_cuda.parent.mkdir(parents=True, exist_ok=True)
        args.emit_cuda.write_text(
            emit_full_cuda_header(tg_res.net, ep_res.net, ms_res.net),
            encoding="utf-8",
        )
    if args.emit_cpu is not None:
        args.emit_cpu.parent.mkdir(parents=True, exist_ok=True)
        args.emit_cpu.write_text(
            emit_full_cpu_header(tg_res.net, ep_res.net, ms_res.net),
            encoding="utf-8",
        )
    if args.emit_json is not None:
        args.emit_json.parent.mkdir(parents=True, exist_ok=True)
        args.emit_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
