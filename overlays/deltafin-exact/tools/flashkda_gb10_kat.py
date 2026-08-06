#!/usr/bin/env python3
"""GB10 FlashKDA correctness and latency funnel against Deltafin KDA.

This is deliberately a micro-KAT.  It never loads Kimi weights.  FlashKDA is
only exact-eligible when both output and recurrent state match the current
Deltafin recurrence; small numerical error is reported but never reclassified
as exact.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
FLASH_KDA_ROOT = ROOT.parent / "FlashKDA"


def _protected_processes() -> list[dict[str, object]]:
    blocked: list[dict[str, object]] = []
    own_pid = os.getpid()
    needles = (
        *tuple(filter(None, os.environ.get("DELTAFIN_PROTECTED_PROCESS_MARKERS", "").split(","))),
        "kimi_run.py",
    )
    proc = Path("/proc")
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == own_pid:
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                "utf-8", errors="replace"
            )
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if any(needle in command for needle in needles):
            blocked.append({"pid": int(entry.name), "command": command.strip()})
    return blocked


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("empty percentile input")
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def _timed_ms(callable_, warmup: int, iterations: int) -> dict[str, float]:
    for _ in range(warmup):
        callable_()
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        callable_()
        stop.record()
        stop.synchronize()
        samples.append(float(start.elapsed_time(stop)))
    return {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "p95_ms": _percentile(samples, 0.95),
        "iterations": len(samples),
    }


def _tensor_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, object]:
    actual32 = actual.float()
    expected32 = expected.float()
    delta = (actual32 - expected32).abs()
    denom = expected32.square().mean().sqrt().item()
    rmse = delta.square().mean().sqrt().item()
    cosine = F.cosine_similarity(
        actual32.flatten().unsqueeze(0),
        expected32.flatten().unsqueeze(0),
        dim=1,
    ).item()
    return {
        "bitwise_equal": bool(torch.equal(actual, expected)),
        "max_abs": delta.max().item(),
        "mean_abs": delta.mean().item(),
        "nrmse": rmse / (denom + 1e-12),
        "cosine": cosine,
    }


def _git_head(path: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=path, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _make_inputs(tokens: int, *, heads: int, dim: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(20260805 + tokens)
    shape = (1, tokens, heads, dim)
    return {
        "q": torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16),
        "k": torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16),
        "v": torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16),
        "g": torch.randn(shape, generator=generator, device="cuda", dtype=torch.bfloat16),
        "beta": torch.randn(
            (1, tokens, heads), generator=generator, device="cuda", dtype=torch.bfloat16
        ),
        "A_log": torch.randn(
            (heads,), generator=generator, device="cuda", dtype=torch.float32
        ).mul_(0.1),
        "dt_bias": torch.randn(
            (heads, dim), generator=generator, device="cuda", dtype=torch.float32
        ).mul_(0.1),
        "initial_state": torch.randn(
            (1, heads, dim, dim), generator=generator, device="cuda", dtype=torch.float32
        ).mul_(0.01),
    }


def _run_case(tokens: int, *, heads: int, dim: int, warmup: int, iterations: int) -> dict[str, object]:
    import flash_kda

    sys.path.insert(0, str(ROOT / "tools"))
    from fla.ops.kda import chunk_kda as deltafin_chunk_kda

    values = _make_inputs(tokens, heads=heads, dim=dim)
    scale = 1.0 / math.sqrt(dim)
    lower_bound = -5.0

    # Deltafin owns recurrent state as [B,H,K,V].  FlashKDA's public state ABI
    # is [B,H,V,K], so transpose at the boundary even though K == V == 128.
    deltafin_output, deltafin_state = deltafin_chunk_kda(
        q=values["q"],
        k=values["k"],
        v=values["v"],
        g=values["g"],
        beta=values["beta"],
        A_log=values["A_log"],
        dt_bias=values["dt_bias"],
        scale=scale,
        initial_state=values["initial_state"],
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        safe_gate=True,
        lower_bound=lower_bound,
        transpose_state_layout=False,
    )

    flash_output = torch.empty_like(values["v"])
    flash_state_v_first = torch.empty_like(values["initial_state"])

    def run_flash() -> None:
        flash_kda.fwd(
            values["q"],
            values["k"],
            values["v"],
            values["g"],
            values["beta"],
            scale,
            flash_output,
            values["A_log"],
            values["dt_bias"],
            lower_bound,
            initial_state=values["initial_state"].transpose(-1, -2).contiguous(),
            final_state=flash_state_v_first,
        )

    def run_deltafin() -> None:
        deltafin_chunk_kda(
            q=values["q"],
            k=values["k"],
            v=values["v"],
            g=values["g"],
            beta=values["beta"],
            A_log=values["A_log"],
            dt_bias=values["dt_bias"],
            scale=scale,
            initial_state=values["initial_state"],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=True,
            lower_bound=lower_bound,
            transpose_state_layout=False,
        )

    run_flash()
    torch.cuda.synchronize()
    flash_state = flash_state_v_first.transpose(-1, -2).contiguous()
    output_metrics = _tensor_metrics(flash_output, deltafin_output)
    state_metrics = _tensor_metrics(flash_state, deltafin_state)

    flash_timing = _timed_ms(run_flash, warmup=warmup, iterations=iterations)
    deltafin_timing = _timed_ms(run_deltafin, warmup=warmup, iterations=iterations)
    speedup = deltafin_timing["median_ms"] / flash_timing["median_ms"]

    return {
        "tokens": tokens,
        "heads": heads,
        "dim": dim,
        "output": output_metrics,
        "final_state": state_metrics,
        "flash_kda": flash_timing,
        "deltafin_pytorch": deltafin_timing,
        "speedup": speedup,
        "exact_eligible": output_metrics["bitwise_equal"] and state_metrics["bitwise_equal"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", default="1,32,128,512")
    parser.add_argument("--heads", type=int, default=96)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    protected = _protected_processes()
    if protected:
        print(json.dumps({"status": "blocked", "protected_processes": protected}, ensure_ascii=False))
        return 75
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    if args.dim != 128:
        raise ValueError("official FlashKDA v1 requires D=128")

    token_counts = [int(value) for value in args.tokens.split(",") if value.strip()]
    started = time.time()
    cases = [
        _run_case(
            tokens,
            heads=args.heads,
            dim=args.dim,
            warmup=args.warmup,
            iterations=args.iterations,
        )
        for tokens in token_counts
    ]
    exact_all = all(case["exact_eligible"] for case in cases)
    long_cases = [case for case in cases if case["tokens"] >= 128]
    micro_speed_gate = bool(long_cases) and min(case["speedup"] for case in long_cases) >= 2.0
    payload = {
        "schema": "deltafin.flashkda-gb10-kat.v1",
        "status": "pass" if exact_all and micro_speed_gate else "not_promoted",
        "device": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "flash_kda_commit": _git_head(FLASH_KDA_ROOT),
        "deltafin_commit": _git_head(ROOT),
        "contract": {
            "dtype": "bf16 inputs/output; fp32 initial/final state ABI",
            "current_deltafin_accumulation": "fp32",
            "lower_bound": -5.0,
            "use_qk_l2norm_in_kernel": True,
            "use_gate_in_kernel": True,
            "use_beta_sigmoid_in_kernel": True,
            "exact_requires_output_and_final_state_bitwise_equal": True,
            "micro_speed_gate_t_ge_128": 2.0,
        },
        "cases": cases,
        "gates": {
            "exact_all": exact_all,
            "micro_speed_gate": micro_speed_gate,
            "full_model_allowed": exact_all and micro_speed_gate,
        },
        "elapsed_s": time.time() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
