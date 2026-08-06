#!/usr/bin/env python3
"""Real-weight packed INT8 KDA projection CUDA microbenchmark.

Each role is loaded and released independently so the probe never keeps the
whole KDA bundle plus all dense references resident.  It compares the native
packed-row kernel with both an already-dequantized FP32 linear and the current
dequant-plus-linear work.  End-to-end token/text parity remains the promotion
gate; differing reduction order is reported here, never hidden.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F


TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import cuda_moe  # noqa: E402


DEFAULT_ROLES = ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj",
                 "b_proj", "o_proj")
PREFIX = "language_model.model.layers.1.self_attn"


def elapsed_ms(callable_):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = callable_()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end)), result


def summary(values):
    return {
        "samples": len(values),
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "max_ms": max(values),
        "mad_ms": statistics.median(
            abs(value - statistics.median(values)) for value in values
        ),
    }


def _load_role(root: Path, inventory, role: str, device):
    tensor = f"{PREFIX}.{role}.weight"
    shape = tuple(int(value) for value in inventory[tensor]["shape"])
    rows, cols = shape
    tensor_dir = root / "k3-resident-int8/tensors"
    q_path = tensor_dir / f"{tensor}.i8"
    scale_path = tensor_dir / f"{tensor}.sc"
    q_np = np.fromfile(q_path, dtype=np.int8)
    scale_np = np.fromfile(scale_path, dtype=np.float16)
    if q_np.size != rows * cols or scale_np.size != rows:
        raise RuntimeError(
            f"packed payload mismatch for {tensor}: "
            f"q={q_np.size}, scale={scale_np.size}, shape={shape}"
        )
    qweight = torch.from_numpy(q_np).view(shape).to(device)
    scale = torch.from_numpy(scale_np).to(device=device, dtype=torch.float32)
    return tensor, q_path, scale_path, qweight, scale


def benchmark_role(root, inventory, role, tokens, warmup, reps, device, seed):
    tensor, q_path, scale_path, qweight, scale = _load_role(
        root, inventory, role, device
    )
    rows, cols = qweight.shape
    generator = torch.Generator(device=device).manual_seed(seed + tokens)
    hidden = torch.randn(
        tokens, cols, dtype=torch.float32, device=device, generator=generator
    )

    native = cuda_moe.int8_gemv(hidden, qweight, scale)
    repeat = cuda_moe.int8_gemv(hidden, qweight, scale)
    native_repeat_exact = bool(torch.equal(native, repeat))
    dense = qweight.float().mul_(scale[:, None])
    reference = F.linear(hidden, dense)
    delta = native - reference
    verification = {
        "native_repeat_exact": native_repeat_exact,
        "all_finite": bool(torch.isfinite(native).all()),
        "reference_all_finite": bool(torch.isfinite(reference).all()),
        "bitwise_dense_exact": bool(torch.equal(native, reference)),
        "max_abs": float(delta.abs().max()),
        "mean_abs": float(delta.abs().mean()),
        "reference_max_abs": float(reference.abs().max()),
    }
    if not (
        verification["native_repeat_exact"]
        and verification["all_finite"]
        and verification["reference_all_finite"]
    ):
        raise RuntimeError(f"native verification failed for {tensor} T={tokens}")

    def run_native():
        return cuda_moe.int8_gemv(hidden, qweight, scale)

    def run_dense():
        return F.linear(hidden, dense)

    def run_dequant_dense():
        materialized = qweight.float() * scale[:, None]
        return F.linear(hidden, materialized)

    for _ in range(warmup):
        run_native()
        run_dense()
        run_dequant_dense()
    torch.cuda.synchronize(device)

    timings = {"native": [], "dense": [], "dequant_dense": []}
    calls = (
        ("native", run_native),
        ("dense", run_dense),
        ("dequant_dense", run_dequant_dense),
    )
    for repetition in range(reps):
        ordered = calls if repetition % 2 == 0 else tuple(reversed(calls))
        for name, callable_ in ordered:
            value, output = elapsed_ms(callable_)
            timings[name].append(value)
            del output

    native_stats = summary(timings["native"])
    dense_stats = summary(timings["dense"])
    dequant_dense_stats = summary(timings["dequant_dense"])
    result = {
        "tensor": tensor,
        "role": role,
        "shape": [rows, cols],
        "tokens": tokens,
        "qweight_file_bytes": q_path.stat().st_size,
        "scale_file_bytes": scale_path.stat().st_size,
        "packed_runtime_bytes": (
            qweight.numel() * qweight.element_size()
            + scale.numel() * scale.element_size()
        ),
        "dense_runtime_bytes": dense.numel() * dense.element_size(),
        "verification": verification,
        "timing": {
            "native": native_stats,
            "dense": dense_stats,
            "dequant_dense": dequant_dense_stats,
            "native_vs_dense_speedup": (
                dense_stats["median_ms"] / native_stats["median_ms"]
            ),
            "native_vs_dequant_dense_speedup": (
                dequant_dense_stats["median_ms"]
                / native_stats["median_ms"]
            ),
        },
    }
    del reference, dense, repeat, native, hidden, scale, qweight
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--roles", nargs="+", default=list(DEFAULT_ROLES))
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.warmup < 0 or args.reps < 1:
        parser.error("warmup must be non-negative and reps positive")
    if any(tokens not in (1, 2) for tokens in args.tokens):
        parser.error("this exact KDA probe accepts only T=1 or T=2")
    unknown = sorted(set(args.roles) - set(DEFAULT_ROLES))
    if unknown:
        parser.error("unknown roles: " + ", ".join(unknown))

    root = args.root.expanduser().resolve(strict=True)
    inventory = json.loads(
        (root / "k3-meta/tensor_inventory_offsets.json").read_text()
    )
    device = torch.device("cuda", 0)
    if not cuda_moe.available(device) or not cuda_moe.int8_gemv_available(device):
        raise RuntimeError(cuda_moe.describe(device))
    before = cuda_moe.stats(device)
    started = time.time()
    results = []
    for role in args.roles:
        for tokens in args.tokens:
            results.append(
                benchmark_role(
                    root, inventory, role, tokens, args.warmup, args.reps,
                    device, args.seed,
                )
            )
    after = cuda_moe.stats(device)
    payload = {
        "schema": "deltafin.cuda-int8-kda-benchmark.v1",
        "created_unix": started,
        "elapsed_s": time.time() - started,
        "root": str(root),
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "native_library": os.path.realpath(cuda_moe._LIBRARY_PATH),
        "native_warps": after.get("int8_gemv_warps"),
        "native_variant": after.get("int8_gemv_variant"),
        "native_call_delta": (
            after.get("int8_gemv_calls", 0) - before.get("int8_gemv_calls", 0)
        ),
        "native_token_delta": (
            after.get("int8_gemv_tokens", 0)
            - before.get("int8_gemv_tokens", 0)
        ),
        "warmup": args.warmup,
        "reps": args.reps,
        "results": results,
    }
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    print(encoded, end="")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)


if __name__ == "__main__":
    main()
