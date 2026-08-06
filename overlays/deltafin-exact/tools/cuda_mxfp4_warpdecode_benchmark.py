#!/usr/bin/env python3
"""Bitwise-gated GB10 MXFP4 row-warp microbenchmark."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

import torch


CASES = (
    ("w1", 3072, 3584),
    ("w2", 3584, 3072),
    ("w3", 3072, 3584),
)
VARIANTS = (
    ("baseline", "k3_cuda_mxfp4_gemv"),
    ("warp4", "k3_cuda_mxfp4_gemv_warp4"),
    ("warp8", "k3_cuda_mxfp4_gemv_warp8"),
)


def _protected_processes() -> list[dict[str, object]]:
    own_pid = os.getpid()
    needles = (
        *tuple(filter(None, os.environ.get("DELTAFIN_PROTECTED_PROCESS_MARKERS", "").split(","))),
        "kimi_run.py",
    )
    found: list[dict[str, object]] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) == own_pid:
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(
                errors="replace"
            )
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if any(needle in command for needle in needles):
            found.append({"pid": int(entry.name), "command": command.strip()})
    return found


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


class Native:
    def __init__(self, path: Path) -> None:
        self.path = path.resolve(strict=True)
        self.lib = ctypes.CDLL(str(self.path), mode=ctypes.RTLD_LOCAL)
        for _, symbol in VARIANTS:
            function = getattr(self.lib, symbol)
            function.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_void_p,
            ]
            function.restype = ctypes.c_int
        self.lib.k3_cuda_last_error.argtypes = []
        self.lib.k3_cuda_last_error.restype = ctypes.c_char_p

    def call(self, symbol: str, packed, scales, x, output, rows: int, cols: int) -> None:
        stream = torch.cuda.current_stream()
        status = int(
            getattr(self.lib, symbol)(
                ctypes.c_void_p(int(packed.data_ptr())),
                ctypes.c_void_p(int(scales.data_ptr())),
                ctypes.c_void_p(int(x.data_ptr())),
                ctypes.c_void_p(int(output.data_ptr())),
                rows,
                cols,
                x.shape[0],
                ctypes.c_void_p(int(stream.cuda_stream)),
            )
        )
        if status:
            detail = self.lib.k3_cuda_last_error()
            raise RuntimeError(
                f"{symbol} returned {status}: "
                f"{detail.decode(errors='replace') if detail else 'unknown'}"
            )


def _summary(samples: list[float]) -> dict[str, float | int]:
    median = statistics.median(samples)
    return {
        "samples": len(samples),
        "median_us": median,
        "min_us": min(samples),
        "max_us": max(samples),
        "mad_us": statistics.median(abs(value - median) for value in samples),
    }


def _run_case(native: Native, name: str, rows: int, cols: int, batch: int, args) -> dict[str, object]:
    generator = torch.Generator(device="cuda")
    generator.manual_seed(args.seed + rows * 3 + cols * 5 + batch * 17)
    packed = torch.randint(
        0, 256, (rows, cols // 2), generator=generator, dtype=torch.uint8, device="cuda"
    )
    scales = torch.randint(
        120, 135, (rows, cols // 32), generator=generator, dtype=torch.uint8, device="cuda"
    )
    x = torch.randn((batch, cols), generator=generator, dtype=torch.float32, device="cuda")
    outputs = {
        variant: torch.empty((batch, rows), dtype=torch.float32, device="cuda")
        for variant, _ in VARIANTS
    }

    for variant, symbol in VARIANTS:
        native.call(symbol, packed, scales, x, outputs[variant], rows, cols)
    torch.cuda.synchronize()
    reference_bits = outputs["baseline"].view(torch.int32)
    comparisons: dict[str, object] = {}
    for variant, _ in VARIANTS[1:]:
        different = outputs[variant].view(torch.int32) != reference_bits
        comparisons[variant] = {
            "bitwise_equal": not bool(different.any().item()),
            "mismatch_count": int(different.sum().item()),
            "elements": outputs[variant].numel(),
            "max_abs": float((outputs[variant] - outputs["baseline"]).abs().max().item()),
        }
    if not all(item["bitwise_equal"] for item in comparisons.values()):
        return {
            "case": name,
            "rows": rows,
            "cols": cols,
            "batch": batch,
            "comparisons": comparisons,
            "timing": None,
            "valid": False,
        }

    for _ in range(args.warmup):
        for variant, symbol in VARIANTS:
            native.call(symbol, packed, scales, x, outputs[variant], rows, cols)
    torch.cuda.synchronize()

    samples: dict[str, list[float]] = {variant: [] for variant, _ in VARIANTS}
    start_event = torch.cuda.Event(enable_timing=True)
    stop_event = torch.cuda.Event(enable_timing=True)
    for iteration in range(args.iterations):
        rotated = list(VARIANTS[iteration % len(VARIANTS):]) + list(
            VARIANTS[: iteration % len(VARIANTS)]
        )
        for variant, symbol in rotated:
            start_event.record()
            for _ in range(args.inner_loops):
                native.call(symbol, packed, scales, x, outputs[variant], rows, cols)
            stop_event.record()
            stop_event.synchronize()
            samples[variant].append(
                float(start_event.elapsed_time(stop_event)) * 1000.0 / args.inner_loops
            )

    timing = {variant: _summary(values) for variant, values in samples.items()}
    baseline_us = float(timing["baseline"]["median_us"])
    speedup = {
        variant: baseline_us / float(timing[variant]["median_us"])
        for variant, _ in VARIANTS[1:]
    }
    return {
        "case": name,
        "rows": rows,
        "cols": cols,
        "batch": batch,
        "comparisons": comparisons,
        "timing": timing,
        "speedup": speedup,
        "valid": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, default=Path(__file__).with_name("libcudamoe.so"))
    parser.add_argument("--batches", default="1,2,4")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=25)
    parser.add_argument("--inner-loops", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260805)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    protected = _protected_processes()
    if protected:
        print(json.dumps({"status": "blocked", "protected_processes": protected}, ensure_ascii=False))
        return 75
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    batches = [int(value) for value in args.batches.split(",")]
    native = Native(args.library)
    started = time.time()
    cases = [
        _run_case(native, name, rows, cols, batch, args)
        for name, rows, cols in CASES
        for batch in batches
    ]
    all_exact = all(case["valid"] for case in cases)
    geometric_speedup: dict[str, float | None] = {}
    for variant, _ in VARIANTS[1:]:
        values = [float(case["speedup"][variant]) for case in cases if case["valid"]]
        geometric_speedup[variant] = (
            math.exp(statistics.fmean(math.log(value) for value in values)) if values else None
        )
    best_variant = max(
        geometric_speedup,
        key=lambda variant: geometric_speedup[variant] or 0.0,
    )
    best_speedup = geometric_speedup[best_variant] or 0.0
    payload = {
        "schema": "deltafin.cuda-mxfp4-warpdecode-benchmark.v1",
        "status": "pass" if all_exact and best_speedup >= 1.5 else "not_promoted",
        "device": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "library": {
            "path": str(native.path),
            "sha256": _sha256(native.path),
            "size_bytes": native.path.stat().st_size,
        },
        "contract": {
            "fp32_fma": True,
            "bitwise_equal_required": True,
            "batches": batches,
            "promotion_speedup": 1.5,
        },
        "cases": cases,
        "gates": {
            "all_cases_bitwise_equal": all_exact,
            "geometric_speedup": geometric_speedup,
            "best_variant": best_variant,
            "best_speedup": best_speedup,
            "runtime_poc_allowed": all_exact and best_speedup >= 1.5,
        },
        "elapsed_s": time.time() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
