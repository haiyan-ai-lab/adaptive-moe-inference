#!/usr/bin/env python3
"""Reproducible CUDA-event A/B benchmark for Deltafin MXFP4 GEMV libraries.

The benchmark loads two ``libcudamoe.so`` implementations into one process and
passes both libraries the same CUDA input tensors.  For every K3 expert matrix
shape and requested batch size it first requires bit-for-bit identical output,
then warms both implementations and measures interleaved samples with CUDA
events.  Kernel timings therefore exclude Python wall-clock and synchronization
overhead.

Example:

    python tools/cuda_moe_ab_benchmark.py \
      --library-a /tmp/baseline/libcudamoe.so \
      --library-b tools/libcudamoe.so \
      --batches 1,2,4 --warmup 5 --iterations 25 --inner-loops 3
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
import statistics
from typing import Iterable, Sequence


SCHEMA = "deltafin.cuda_moe_gemv_ab.v1"
ABI_VERSION = 1
POINTER_LAYOUT_VERSION = 1
HIDDEN = 3584
INTERMEDIATE = 3072
EXPERT_SPAN = 17_547_264
MIB = 1 << 20


@dataclass(frozen=True)
class GemvCase:
    name: str
    rows: int
    cols: int


K3_GEMV_CASES = (
    GemvCase("w1", INTERMEDIATE, HIDDEN),
    GemvCase("w2", HIDDEN, INTERMEDIATE),
    GemvCase("w3", INTERMEDIATE, HIDDEN),
)


class BenchmarkError(RuntimeError):
    """The native contract, correctness gate, or benchmark run failed."""


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def nonnegative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def parse_batches(value: str) -> tuple[int, ...]:
    pieces = value.split(",")
    if not pieces or any(not piece.strip() for piece in pieces):
        raise argparse.ArgumentTypeError(
            "batches must be comma-separated positive integers"
        )
    batches = tuple(positive_int(piece.strip()) for piece in pieces)
    if len(set(batches)) != len(batches):
        raise argparse.ArgumentTypeError("batch sizes must be unique")
    return batches


def projected_tensor_bytes(case: GemvCase, batch: int) -> int:
    """Bytes of packed/scales/x and two output tensors for one case."""
    if batch <= 0:
        raise ValueError("batch must be positive")
    if case.cols % 32:
        raise ValueError("MXFP4 columns must be divisible by 32")
    packed = case.rows * (case.cols // 2)
    scales = case.rows * (case.cols // 32)
    x = batch * case.cols * 4
    outputs = 2 * batch * case.rows * 4
    return packed + scales + x + outputs


def enforce_memory_budget(
    cases: Sequence[GemvCase], batches: Sequence[int], limit_bytes: int
) -> int:
    if limit_bytes <= 0:
        raise ValueError("memory limit must be positive")
    peak = max(projected_tensor_bytes(case, batch)
               for case in cases for batch in batches)
    if peak > limit_bytes:
        raise ValueError(
            f"projected tensor allocation {peak / MIB:.1f} MiB exceeds "
            f"limit {limit_bytes / MIB:.1f} MiB"
        )
    return peak


def summarize_us(samples: Iterable[float]) -> dict[str, float | int]:
    values = [float(value) for value in samples]
    if not values or any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("timing samples must be finite and non-negative")
    median = statistics.median(values)
    return {
        "samples": len(values),
        "median_us": median,
        "min_us": min(values),
        "max_us": max(values),
        "mean_us": statistics.fmean(values),
        "mad_us": statistics.median(abs(value - median) for value in values),
    }


def compare_summaries(
    stats_a: dict[str, float | int], stats_b: dict[str, float | int]
) -> dict[str, float | str]:
    time_a = float(stats_a["median_us"])
    time_b = float(stats_b["median_us"])
    if time_a <= 0 or time_b <= 0:
        raise ValueError("median timings must be positive")
    speedup = time_a / time_b
    winner = "b" if speedup > 1 else "a" if speedup < 1 else "tie"
    return {
        "b_speedup_vs_a": speedup,
        "b_change_percent_vs_a": (speedup - 1.0) * 100.0,
        "winner": winner,
    }


def geometric_mean(values: Iterable[float]) -> float:
    items = [float(value) for value in values]
    if not items or any(not math.isfinite(value) or value <= 0 for value in items):
        raise ValueError("geometric mean requires finite positive values")
    return math.exp(statistics.fmean(math.log(value) for value in items))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


class NativeCudaMoe:
    """Narrow ctypes binding for Deltafin's public CUDA GEMV ABI."""

    def __init__(self, path: Path, device_index: int) -> None:
        self.path = path.expanduser().resolve(strict=True)
        self.device_index = int(device_index)
        self.library = ctypes.CDLL(str(self.path), mode=ctypes.RTLD_LOCAL)
        self._bind()
        self.contract = self._handshake()
        available = int(self.library.k3_cuda_moe_available(self.device_index))
        if available != 1:
            raise BenchmarkError(
                f"{self.path} rejected cuda:{self.device_index}: "
                f"{self.last_error()}"
            )

    def _bind(self) -> None:
        required = (
            "k3_cuda_moe_abi_version",
            "k3_cuda_moe_shapes",
            "k3_cuda_moe_available",
            "k3_cuda_mxfp4_gemv",
            "k3_cuda_last_error",
        )
        missing = [name for name in required if not hasattr(self.library, name)]
        if missing:
            raise BenchmarkError(
                f"{self.path} is missing native symbols: {', '.join(missing)}"
            )
        self.library.k3_cuda_moe_abi_version.argtypes = []
        self.library.k3_cuda_moe_abi_version.restype = ctypes.c_uint32
        self.library.k3_cuda_moe_shapes.argtypes = [
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        self.library.k3_cuda_moe_shapes.restype = None
        self.library.k3_cuda_moe_available.argtypes = [ctypes.c_int]
        self.library.k3_cuda_moe_available.restype = ctypes.c_int
        self.library.k3_cuda_mxfp4_gemv.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.library.k3_cuda_mxfp4_gemv.restype = ctypes.c_int
        self.library.k3_cuda_last_error.argtypes = []
        self.library.k3_cuda_last_error.restype = ctypes.c_char_p

    def _handshake(self) -> dict[str, int]:
        hidden = ctypes.c_int()
        intermediate = ctypes.c_int()
        expert_span = ctypes.c_int64()
        pointer_layout = ctypes.c_uint32()
        abi = int(self.library.k3_cuda_moe_abi_version())
        self.library.k3_cuda_moe_shapes(
            ctypes.byref(hidden),
            ctypes.byref(intermediate),
            ctypes.byref(expert_span),
            ctypes.byref(pointer_layout),
        )
        actual = {
            "abi_version": abi,
            "hidden": hidden.value,
            "intermediate": intermediate.value,
            "expert_span": expert_span.value,
            "pointer_layout": pointer_layout.value,
        }
        expected = {
            "abi_version": ABI_VERSION,
            "hidden": HIDDEN,
            "intermediate": INTERMEDIATE,
            "expert_span": EXPERT_SPAN,
            "pointer_layout": POINTER_LAYOUT_VERSION,
        }
        if actual != expected:
            raise BenchmarkError(
                f"{self.path} ABI/shape mismatch: expected {expected}, got {actual}"
            )
        return actual

    def last_error(self) -> str:
        value = self.library.k3_cuda_last_error()
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value)

    def gemv(self, packed, scales, x, output, case: GemvCase, batch: int,
             stream_pointer: int) -> None:
        status = int(
            self.library.k3_cuda_mxfp4_gemv(
                ctypes.c_void_p(int(packed.data_ptr())),
                ctypes.c_void_p(int(scales.data_ptr())),
                ctypes.c_void_p(int(x.data_ptr())),
                ctypes.c_void_p(int(output.data_ptr())),
                case.rows,
                case.cols,
                batch,
                ctypes.c_void_p(int(stream_pointer)),
            )
        )
        if status != 0:
            raise BenchmarkError(
                f"{self.path} {case.name} batch={batch} launch returned "
                f"{status}: {self.last_error()}"
            )

    def metadata(self) -> dict[str, object]:
        stat = self.path.stat()
        return {
            "path": str(self.path),
            "size_bytes": stat.st_size,
            "sha256": file_sha256(self.path),
            "contract": dict(self.contract),
        }


def _bitwise_comparison(torch, output_a, output_b) -> dict[str, object]:
    bits_a = output_a.contiguous().view(torch.int32)
    bits_b = output_b.contiguous().view(torch.int32)
    different = bits_a != bits_b
    mismatch_count = int(different.sum().item())
    max_abs = (
        float((output_a - output_b).abs().max().item())
        if output_a.numel()
        else 0.0
    )
    return {
        "equal": mismatch_count == 0,
        "mismatch_count": mismatch_count,
        "elements": output_a.numel(),
        "max_abs": max_abs,
    }


def _require_equal(comparison: dict[str, object], case: GemvCase,
                   batch: int, phase: str) -> None:
    if comparison["equal"] is not True:
        raise BenchmarkError(
            f"bitwise output mismatch before timing gate: {case.name} "
            f"batch={batch} phase={phase} mismatches="
            f"{comparison['mismatch_count']} max_abs={comparison['max_abs']}"
        )


def _time_library(torch, native: NativeCudaMoe, tensors: tuple,
                  case: GemvCase, batch: int, stream, events: tuple,
                  inner_loops: int) -> float:
    packed, scales, x, output = tensors
    start, end = events
    start.record(stream)
    for _ in range(inner_loops):
        native.gemv(
            packed, scales, x, output, case, batch, stream.cuda_stream
        )
    end.record(stream)
    end.synchronize()
    return float(start.elapsed_time(end)) * 1000.0 / inner_loops


def _run_case(torch, native_a: NativeCudaMoe, native_b: NativeCudaMoe,
              case: GemvCase, batch: int, args) -> dict[str, object]:
    device = torch.device("cuda", args.device)
    generator = torch.Generator(device=device)
    case_index = next(index for index, item in enumerate(K3_GEMV_CASES)
                      if item.name == case.name)
    generator.manual_seed(args.seed + case_index * 1009 + batch * 9176)
    torch.cuda.reset_peak_memory_stats(device)
    allocated_before = int(torch.cuda.memory_allocated(device))
    reserved_before = int(torch.cuda.memory_reserved(device))

    packed = torch.randint(
        0, 256, (case.rows, case.cols // 2), dtype=torch.uint8,
        device=device, generator=generator,
    )
    # 255 is the MXFP4 NaN sentinel. A compact normal exponent window keeps
    # equality diagnostics finite while still exercising every packed nibble.
    scales = torch.randint(
        120, 135, (case.rows, case.cols // 32), dtype=torch.uint8,
        device=device, generator=generator,
    )
    x = torch.randn(
        (batch, case.cols), dtype=torch.float32, device=device,
        generator=generator,
    )
    output = torch.empty(
        (batch, case.rows), dtype=torch.float32, device=device
    )
    reference = torch.empty_like(output)
    stream = torch.cuda.current_stream(device)

    # Correctness is deliberately first. No warmup or timed sample can run if
    # the candidate changes one output bit for the same tensor addresses. Both
    # libraries receive the identical output pointer too; the baseline result
    # is copied aside on the same stream before the candidate overwrites it.
    native_a.gemv(
        packed, scales, x, output, case, batch, stream.cuda_stream
    )
    reference.copy_(output)
    native_b.gemv(
        packed, scales, x, output, case, batch, stream.cuda_stream
    )
    stream.synchronize()
    precheck = _bitwise_comparison(torch, reference, output)
    _require_equal(precheck, case, batch, "precheck")

    for warmup in range(args.warmup):
        order = (native_a, native_b)
        if warmup % 2:
            order = tuple(reversed(order))
        for native in order:
            for _ in range(args.inner_loops):
                native.gemv(
                    packed, scales, x, output, case, batch,
                    stream.cuda_stream,
                )
    stream.synchronize()

    event_a = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    event_b = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    samples_a: list[float] = []
    samples_b: list[float] = []
    shared_tensors = (packed, scales, x, output)
    for iteration in range(args.iterations):
        order = (
            ("a", native_a, shared_tensors, event_a),
            ("b", native_b, shared_tensors, event_b),
        )
        if iteration % 2:
            order = tuple(reversed(order))
        for label, native, tensors, events in order:
            sample = _time_library(
                torch, native, tensors, case, batch, stream, events,
                args.inner_loops,
            )
            (samples_a if label == "a" else samples_b).append(sample)

    # A second exact check catches intermittent writes or lifetime mistakes
    # without contaminating the timing samples.
    native_a.gemv(
        packed, scales, x, output, case, batch, stream.cuda_stream
    )
    reference.copy_(output)
    native_b.gemv(
        packed, scales, x, output, case, batch, stream.cuda_stream
    )
    stream.synchronize()
    postcheck = _bitwise_comparison(torch, reference, output)
    _require_equal(postcheck, case, batch, "postcheck")

    stats_a = summarize_us(samples_a)
    stats_b = summarize_us(samples_b)
    return {
        "case": asdict(case),
        "batch": batch,
        "projected_tensor_bytes": projected_tensor_bytes(case, batch),
        "bitwise_precheck": precheck,
        "bitwise_postcheck": postcheck,
        "a": {"samples_us": samples_a, "stats": stats_a},
        "b": {"samples_us": samples_b, "stats": stats_b},
        "comparison": compare_summaries(stats_a, stats_b),
        "cuda_memory": {
            "allocated_before_bytes": allocated_before,
            "reserved_before_bytes": reserved_before,
            "peak_allocated_bytes": int(
                torch.cuda.max_memory_allocated(device)
            ),
            "peak_reserved_bytes": int(
                torch.cuda.max_memory_reserved(device)
            ),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library-a", type=Path, required=True)
    parser.add_argument("--library-b", type=Path, required=True)
    parser.add_argument("--label-a", default="baseline")
    parser.add_argument("--label-b", default="candidate")
    parser.add_argument("--device", type=nonnegative_int, default=0)
    parser.add_argument("--batches", type=parse_batches, default=(1, 2, 4))
    parser.add_argument("--warmup", type=positive_int, default=5)
    parser.add_argument("--iterations", type=positive_int, default=25)
    parser.add_argument("--inner-loops", type=positive_int, default=3)
    parser.add_argument("--seed", type=nonnegative_int, default=20260801)
    parser.add_argument(
        "--memory-limit-mib", type=positive_int, default=1024,
        help="reject projected live tensors above this limit (default: 1024)",
    )
    parser.add_argument(
        "--output", type=Path,
        help="optional new JSON file; existing files are never overwritten",
    )
    return parser


def validate_arguments(args) -> int:
    if not args.label_a or not args.label_b:
        raise ValueError("library labels must be non-empty")
    return enforce_memory_budget(
        K3_GEMV_CASES, args.batches, args.memory_limit_mib * MIB
    )


def run(args) -> dict[str, object]:
    projected_peak = validate_arguments(args)
    # Keep CPU-only argument/statistics tests importable on hosts without
    # PyTorch. The runtime dependency is loaded only after validation.
    import torch

    if not torch.cuda.is_available():
        raise BenchmarkError("PyTorch reports no available CUDA device")
    if args.device >= torch.cuda.device_count():
        raise BenchmarkError(
            f"cuda:{args.device} is unavailable; visible devices="
            f"{torch.cuda.device_count()}"
        )
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    native_a = NativeCudaMoe(args.library_a, args.device)
    native_b = NativeCudaMoe(args.library_b, args.device)

    cases = [
        _run_case(torch, native_a, native_b, case, batch, args)
        for batch in args.batches
        for case in K3_GEMV_CASES
    ]
    speedups = [
        float(case["comparison"]["b_speedup_vs_a"])
        for case in cases
    ]
    properties = torch.cuda.get_device_properties(device)
    return {
        "schema": SCHEMA,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "pid": os.getpid(),
        "arguments": {
            "label_a": args.label_a,
            "label_b": args.label_b,
            "device": args.device,
            "batches": list(args.batches),
            "warmup": args.warmup,
            "iterations": args.iterations,
            "inner_loops": args.inner_loops,
            "seed": args.seed,
            "memory_limit_bytes": args.memory_limit_mib * MIB,
            "projected_peak_tensor_bytes": projected_peak,
        },
        "device": {
            "index": args.device,
            "name": torch.cuda.get_device_name(device),
            "capability": list(torch.cuda.get_device_capability(device)),
            "total_memory_bytes": int(properties.total_memory),
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
        },
        "libraries": {
            "a": {"label": args.label_a, **native_a.metadata()},
            "b": {"label": args.label_b, **native_b.metadata()},
        },
        "cases": cases,
        "summary": {
            "case_count": len(cases),
            "all_outputs_bitwise_equal": all(
                case["bitwise_precheck"]["equal"] is True
                and case["bitwise_postcheck"]["equal"] is True
                for case in cases
            ),
            "geomean_b_speedup_vs_a": geometric_mean(speedups),
            "b_faster_cases": sum(value > 1.0 for value in speedups),
            "a_faster_cases": sum(value < 1.0 for value in speedups),
            "tied_cases": sum(value == 1.0 for value in speedups),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = run(args)
    except (BenchmarkError, OSError, ValueError) as exc:
        parser.error(str(exc))
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        output = args.output.expanduser()
        with output.open("x", encoding="utf-8") as destination:
            destination.write(encoded)
            destination.flush()
            os.fsync(destination.fileno())
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
