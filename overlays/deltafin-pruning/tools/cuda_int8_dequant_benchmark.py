#!/usr/bin/env python3
"""Bitwise and allocation benchmark for one real K3 INT8 spine tensor."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import sys
import time

import numpy as np
import torch

TOOLS = pathlib.Path(__file__).resolve().parent
ROOT = TOOLS.parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import cuda_moe  # noqa: E402


DEFAULT_TENSOR = "language_model.model.layers.0.mlp.up_proj.weight"


def elapsed_ms(callable_):
    torch.cuda.synchronize()
    started = time.perf_counter_ns()
    callable_()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - started) / 1e6


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=pathlib.Path, default=ROOT)
    parser.add_argument("--tensor", default=DEFAULT_TENSOR)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--output", type=pathlib.Path)
    args = parser.parse_args()
    if args.warmup < 0 or args.reps < 1:
        parser.error("--warmup must be non-negative and --reps positive")

    inventory = json.loads(
        (args.root / "k3-meta/tensor_inventory_offsets.json").read_text()
    )
    shape = tuple(inventory[args.tensor]["shape"])
    if len(shape) != 2:
        raise ValueError(f"expected a matrix, got {shape!r}")
    rows, cols = shape
    tensor_dir = args.root / "k3-resident-int8/tensors"
    q_path = tensor_dir / f"{args.tensor}.i8"
    scale_path = tensor_dir / f"{args.tensor}.sc"
    q_np = np.fromfile(q_path, dtype=np.int8)
    scale_np = np.fromfile(scale_path, dtype=np.float16)
    if q_np.size != rows * cols or scale_np.size != rows:
        raise ValueError(
            f"payload mismatch: q={q_np.size}, scales={scale_np.size}, "
            f"shape={shape!r}"
        )

    device = torch.device("cuda", 0)
    if not cuda_moe.available(device):
        raise RuntimeError(cuda_moe.describe(device))
    q = torch.from_numpy(q_np).view(shape).to(device)
    scales = torch.from_numpy(scale_np).to(device)
    native = torch.empty(shape, dtype=torch.float32, device=device)
    baseline = torch.empty_like(native)

    def run_native():
        if not cuda_moe.dequant_int8_into(native, q, scales):
            raise RuntimeError("native CUDA int8 dequant rejected real layout")

    def run_torch():
        temporary = q.to(torch.float32) * scales.to(torch.float32).view(rows, 1)
        baseline.copy_(temporary)

    for _ in range(args.warmup):
        run_native()
        run_torch()
    torch.cuda.synchronize()
    bitwise_exact = torch.equal(native, baseline)

    timings = {"native_ms": [], "torch_ms": []}
    allocation_deltas = {"native_bytes": [], "torch_bytes": []}
    orders = (("native", run_native), ("torch", run_torch))
    for repetition in range(args.reps):
        ordered = orders if repetition % 2 == 0 else tuple(reversed(orders))
        for name, callable_ in ordered:
            torch.cuda.reset_peak_memory_stats(device)
            before = torch.cuda.memory_allocated(device)
            timings[f"{name}_ms"].append(elapsed_ms(callable_))
            peak = torch.cuda.max_memory_allocated(device)
            allocation_deltas[f"{name}_bytes"].append(max(0, peak - before))

    result = {
        "schema": "deltafin.cuda-int8-dequant-benchmark.v1",
        "tensor": args.tensor,
        "shape": list(shape),
        "quantized_file_bytes": q_path.stat().st_size,
        "scale_file_bytes": scale_path.stat().st_size,
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "native_library": os.path.realpath(cuda_moe._LIBRARY_PATH),
        "native_available": True,
        "bitwise_exact": bool(bitwise_exact),
        "warmup": args.warmup,
        "reps": args.reps,
        "native_ms": timings["native_ms"],
        "torch_ms": timings["torch_ms"],
        "native_median_ms": statistics.median(timings["native_ms"]),
        "torch_median_ms": statistics.median(timings["torch_ms"]),
        "speedup": (
            statistics.median(timings["torch_ms"])
            / statistics.median(timings["native_ms"])
        ),
        "native_peak_extra_bytes": allocation_deltas["native_bytes"],
        "torch_peak_extra_bytes": allocation_deltas["torch_bytes"],
        "native_peak_extra_median_bytes": statistics.median(
            allocation_deltas["native_bytes"]
        ),
        "torch_peak_extra_median_bytes": statistics.median(
            allocation_deltas["torch_bytes"]
        ),
    }
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    if not bitwise_exact:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
