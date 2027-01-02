"""Schema-validated inference benchmark receipt generator & regression gate (#049)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from typing import Any

BENCH_RECEIPT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class InferenceBenchReceipt:
    schema_version: int
    model_id: str
    backend: str
    gpu_arch: str
    commit_sha: str
    prefill_tok_s: float
    decode_tok_s: float
    vram_mib: float
    timestamp_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_receipt(
    *,
    model_id: str,
    backend: str,
    gpu_arch: str,
    commit_sha: str,
    prefill_tok_s: float,
    decode_tok_s: float,
    vram_mib: float,
    timestamp_utc: str | None = None,
) -> InferenceBenchReceipt:
    return InferenceBenchReceipt(
        schema_version=BENCH_RECEIPT_SCHEMA_VERSION,
        model_id=model_id,
        backend=backend,
        gpu_arch=gpu_arch,
        commit_sha=commit_sha,
        prefill_tok_s=float(prefill_tok_s),
        decode_tok_s=float(decode_tok_s),
        vram_mib=float(vram_mib),
        timestamp_utc=timestamp_utc or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )


def check_regression(
    baseline: dict[str, Any],
    current: dict[str, Any],
    *,
    max_regression_pct: float = 5.0,
) -> list[str]:
    errs: list[str] = []
    for metric in ("prefill_tok_s", "decode_tok_s"):
        b = float(baseline.get(metric, 0.0))
        c = float(current.get(metric, 0.0))
        if b > 0 and ((b - c) / b) * 100.0 > max_regression_pct:
            errs.append(f"{metric} regressed: baseline={b:.2f} current={c:.2f}")
    b_vram = float(baseline.get("vram_mib", 0.0))
    c_vram = float(current.get("vram_mib", 0.0))
    if b_vram > 0 and ((c_vram - b_vram) / b_vram) * 100.0 > max_regression_pct:
        errs.append(f"vram_mib regressed: baseline={b_vram:.1f} current={c_vram:.1f}")
    return errs


def dumps_receipt(receipt: InferenceBenchReceipt) -> str:
    return json.dumps(receipt.to_dict(), indent=2, sort_keys=True) + "\n"
