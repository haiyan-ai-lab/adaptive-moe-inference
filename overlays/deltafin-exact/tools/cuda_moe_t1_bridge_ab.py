#!/usr/bin/env python3
"""A/B benchmark Deltafin's generic and T=1 CUDA Python bridge paths.

One process creates sixteen deterministic sparse experts, uploads them into a
single-layer CUDA expert cache, and then interleaves ``T1_FAST=False`` and
``T1_FAST=True`` calls with the same T=1 top-16 inputs.  Every timed CUDA event
brackets the complete Python ``cuda_moe.moe_infer`` call.  If host dispatch
cannot stay ahead of the device, that stream-idle hole is therefore inside the
event interval rather than hidden by a native-kernel-only timer.

Correctness is a hard prerequisite: generic and fast output bits are compared
before warmup and again after measurement.  The benchmark also verifies path
counters, cache residency, and fresh output storage.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import statistics
import sys
import time
from typing import Iterable, Sequence


SCHEMA = "deltafin.cuda_moe_t1_bridge_ab.v1"
TOOLS = Path(__file__).resolve().parent
HIDDEN = 3584
INTERMEDIATE = 3072
EXPERT_SPAN = 17_547_264
EXPERT_COUNT = 16
MIB = 1 << 20
COUNTER_FIELDS = (
    "hits",
    "misses",
    "uploads",
    "calls",
    "routes",
    "t1_fast_calls",
    "generic_calls",
    "evictions",
    "admission_rejections",
)


class BenchmarkError(RuntimeError):
    """A capability, exactness, cache, counter, or memory gate failed."""


def integer_at_least(value: str, minimum: int, label: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{label} must be an integer") from exc
    if parsed < minimum:
        raise argparse.ArgumentTypeError(
            f"{label} must be at least {minimum}"
        )
    return parsed


def nonnegative_int(value: str) -> int:
    return integer_at_least(value, 0, "value")


def positive_int(value: str) -> int:
    return integer_at_least(value, 1, "value")


def warmup_count(value: str) -> int:
    return integer_at_least(value, 20, "warmup")


def projected_memory_bytes(expert_count: int = EXPERT_COUNT) -> dict[str, int]:
    if expert_count <= 0:
        raise ValueError("expert count must be positive")
    host_raw = expert_count * EXPERT_SPAN
    device_cache = expert_count * EXPERT_SPAN
    pinned_stage = EXPERT_SPAN
    routing_inputs = HIDDEN * 4 + expert_count * (8 + 4)
    expert_outputs = expert_count * HIDDEN * 4
    two_final_outputs = 2 * HIDDEN * 4
    # Conservative upper bound: all generic route temporaries stay alive until
    # the stream reaches their recorded work.
    generic_temporaries = expert_count * (
        (2 * INTERMEDIATE + HIDDEN) * 4 + 2 * 8
    )
    components = {
        "host_raw_experts": host_raw,
        "device_expert_cache": device_cache,
        "pinned_upload_stage": pinned_stage,
        "routing_inputs": routing_inputs,
        "expert_outputs": expert_outputs,
        "two_final_outputs": two_final_outputs,
        "generic_route_temporaries": generic_temporaries,
    }
    components["projected_combined_peak"] = sum(components.values())
    return components


def enforce_memory_budget(limit_bytes: int) -> dict[str, int]:
    if limit_bytes <= 0:
        raise ValueError("memory limit must be positive")
    projection = projected_memory_bytes()
    if projection["projected_combined_peak"] >= limit_bytes:
        raise ValueError(
            f"projected benchmark allocation "
            f"{projection['projected_combined_peak'] / MIB:.1f} MiB is not "
            f"below limit {limit_bytes / MIB:.1f} MiB"
        )
    return projection


def summarize_us(samples: Iterable[float]) -> dict[str, float | int]:
    values = [float(value) for value in samples]
    if not values or any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("samples must be finite and non-negative")
    median = statistics.median(values)
    return {
        "samples": len(values),
        "median_us": median,
        "min_us": min(values),
        "max_us": max(values),
        "mean_us": statistics.fmean(values),
        "mad_us": statistics.median(abs(value - median) for value in values),
    }


def speedup(generic: dict[str, float | int],
            fast: dict[str, float | int]) -> dict[str, float | str]:
    generic_us = float(generic["median_us"])
    fast_us = float(fast["median_us"])
    if generic_us <= 0 or fast_us <= 0:
        raise ValueError("median timings must be positive")
    ratio = generic_us / fast_us
    return {
        "fast_speedup_vs_generic": ratio,
        "fast_change_percent_vs_generic": (ratio - 1.0) * 100.0,
        "winner": "fast" if ratio > 1 else "generic" if ratio < 1 else "tie",
    }


def counter_delta(before: dict[str, object],
                  after: dict[str, object]) -> dict[str, int]:
    result = {}
    for field in COUNTER_FIELDS:
        left = before.get(field)
        right = after.get(field)
        if type(left) is not int or type(right) is not int:
            raise ValueError(f"counter {field} must be present as an integer")
        result[field] = right - left
    return result


def validate_path_counters(delta: dict[str, int], expected_per_mode: int) -> None:
    expected_calls = 2 * expected_per_mode
    expected_routes = expected_calls * EXPERT_COUNT
    expected = {
        "calls": expected_calls,
        "routes": expected_routes,
        "hits": expected_routes,
        "t1_fast_calls": expected_per_mode,
        "generic_calls": expected_per_mode,
        "uploads": 0,
        "misses": 0,
        "evictions": 0,
        "admission_rejections": 0,
    }
    errors = [
        f"{field}={delta.get(field)!r}, expected {value}"
        for field, value in expected.items()
        if delta.get(field) != value
    ]
    if errors:
        raise ValueError("unexpected bridge counters: " + "; ".join(errors))


def sparse_codes(seed: int, expert_id: int) -> tuple[int, int, int]:
    if seed < 0 or not 0 <= expert_id < EXPERT_COUNT:
        raise ValueError("seed/expert ID is outside the fixture domain")
    # Codes 1..7 are finite positive E2M1 values. Each matrix and expert uses a
    # deterministic, nonzero sparse coefficient without introducing NaNs.
    gate = 1 + (seed + expert_id * 3) % 7
    up = 1 + (seed * 3 + expert_id * 5) % 7
    down = 1 + (seed * 5 + expert_id * 2) % 7
    return gate, up, down


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def selected_state(cuda_moe, device) -> dict[str, object]:
    full = cuda_moe.stats(device)
    keys = (
        "enabled",
        "reason",
        "budget_ready",
        "capacity",
        "entries",
        "layer_counts",
        *COUNTER_FIELDS,
    )
    return {key: full.get(key) for key in keys}


@contextlib.contextmanager
def selected_t1_mode(cuda_moe, enabled: bool):
    previous = cuda_moe.T1_FAST
    cuda_moe.T1_FAST = bool(enabled)
    try:
        yield
    finally:
        cuda_moe.T1_FAST = previous


def deterministic_raw_expert(np, seed: int, expert_id: int):
    gate, up, down = sparse_codes(seed, expert_id)

    def matrix(packed_shape, scale_shape, code):
        packed = np.zeros(packed_shape, dtype=np.uint8)
        scale = np.zeros(scale_shape, dtype=np.uint8)
        packed[0, 0] = np.uint8(code)
        scale[0, 0] = np.uint8(127)
        return packed, scale

    return {
        "w1": matrix((3072, 1792), (3072, 112), gate),
        "w2": matrix((3584, 1536), (3584, 96), down),
        "w3": matrix((3072, 1792), (3072, 112), up),
    }


def _bitwise(torch, left, right) -> dict[str, object]:
    left_bits = left.contiguous().view(torch.int32)
    right_bits = right.contiguous().view(torch.int32)
    mismatches = int((left_bits != right_bits).sum().item())
    return {
        "equal": mismatches == 0,
        "mismatch_count": mismatches,
        "elements": left.numel(),
        "max_abs": float((left - right).abs().max().item()),
    }


def _require_bitwise(result: dict[str, object], phase: str) -> None:
    if result["equal"] is not True:
        raise BenchmarkError(
            f"generic/fast output mismatch during {phase}: "
            f"mismatches={result['mismatch_count']} "
            f"max_abs={result['max_abs']}"
        )


def _invoke(cuda_moe, enabled: bool, x, ids, weights, *, layer: int,
            model_key: str):
    with selected_t1_mode(cuda_moe, enabled):
        return cuda_moe.moe_infer(
            x,
            ids,
            weights,
            {},
            layer_index=layer,
            model_key=model_key,
        )


def _timed_call(torch, cuda_moe, enabled: bool, x, ids, weights, *,
                layer: int, model_key: str, stream, events: tuple):
    start, end = events
    host_start = time.perf_counter_ns()
    start.record(stream)
    output = _invoke(
        cuda_moe, enabled, x, ids, weights,
        layer=layer, model_key=model_key,
    )
    end.record(stream)
    host_dispatch_us = (time.perf_counter_ns() - host_start) / 1000.0
    end.synchronize()
    event_us = float(start.elapsed_time(end)) * 1000.0
    if output.data_ptr() == x.data_ptr():
        raise BenchmarkError("bridge output aliases its input")
    return output, event_us, host_dispatch_us


def _configure_cache(cuda_moe, device_index: int):
    state = cuda_moe._state_for(device_index)
    with state.lock:
        if not state.enabled:
            raise BenchmarkError(state.reason or "CUDA MoE backend disabled")
        state.layer_strata = 1
        state.cache = cuda_moe._LayerStratifiedCache(
            EXPERT_COUNT, layer_strata=1
        )
        state.stage = cuda_moe._PinnedStage()
        state.capacity = EXPERT_COUNT
        state.budget_ready = True
        state.uploads = 0
        state.calls = 0
        state.routes = 0
        state.t1_fast_calls = 0
        state.generic_calls = 0
    return state


def run(args) -> dict[str, object]:
    projection = enforce_memory_budget(args.memory_limit_mib * MIB)
    library = args.library.expanduser().resolve(strict=True)
    os.environ["K3_CUDA_MOE_LIB"] = str(library)

    # Runtime-only imports keep helper tests CUDA- and PyTorch-independent.
    import numpy as np
    import torch

    sys.path.insert(0, str(TOOLS))
    import cuda_moe

    if cuda_moe.EXPERT_SPAN != EXPERT_SPAN:
        raise BenchmarkError("benchmark and cuda_moe expert spans differ")
    if not torch.cuda.is_available():
        raise BenchmarkError("PyTorch reports no available CUDA device")
    if args.device >= torch.cuda.device_count():
        raise BenchmarkError(
            f"cuda:{args.device} unavailable; visible="
            f"{torch.cuda.device_count()}"
        )
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    if not cuda_moe.available(device):
        raise BenchmarkError(cuda_moe.describe(device))
    _configure_cache(cuda_moe, args.device)
    torch.cuda.reset_peak_memory_stats(device)
    allocated_before = int(torch.cuda.memory_allocated(device))
    reserved_before = int(torch.cuda.memory_reserved(device))
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    x = torch.randn(
        (1, HIDDEN), dtype=torch.float32, device=device, generator=generator
    )
    ids = torch.arange(
        EXPERT_COUNT, dtype=torch.long, device=device
    ).reshape(1, EXPERT_COUNT)
    weights = torch.arange(
        1, EXPERT_COUNT + 1, dtype=torch.float32, device=device
    ).reshape(1, EXPERT_COUNT)
    weights /= weights.sum()
    raw = {
        expert: deterministic_raw_expert(np, args.seed, expert)
        for expert in range(EXPERT_COUNT)
    }
    raw_bytes = sum(
        array.nbytes
        for expert in raw.values()
        for pair in expert.values()
        for array in pair
    )
    if raw_bytes != EXPERT_COUNT * EXPERT_SPAN:
        raise BenchmarkError(
            f"raw fixture size {raw_bytes} != "
            f"{EXPERT_COUNT * EXPERT_SPAN}"
        )

    model_key = f"t1-bridge-ab-seed-{args.seed}"
    stream = torch.cuda.current_stream(device)
    # One generic call uploads all sixteen experts. Measurement starts only
    # after every route is a same-layer cache hit.
    with selected_t1_mode(cuda_moe, False):
        fill_output = cuda_moe.moe_infer(
            x,
            ids,
            weights,
            raw,
            layer_index=args.layer,
            model_key=model_key,
        )
    stream.synchronize()
    if fill_output.data_ptr() == x.data_ptr():
        raise BenchmarkError("cache-fill output aliases input")
    missing = cuda_moe.missing_experts(
        args.layer,
        list(range(EXPERT_COUNT)),
        device,
        model_key=model_key,
    )
    state_after_fill = selected_state(cuda_moe, device)
    if missing or state_after_fill["entries"] != EXPERT_COUNT:
        raise BenchmarkError(
            f"same-layer cache did not fill: missing={missing}, "
            f"state={state_after_fill}"
        )
    if state_after_fill["uploads"] != EXPERT_COUNT:
        raise BenchmarkError(
            f"cache fill uploaded {state_after_fill['uploads']} experts, "
            f"expected {EXPERT_COUNT}"
        )
    del raw, fill_output
    gc.collect()

    counters_before = selected_state(cuda_moe, device)
    generic = _invoke(
        cuda_moe, False, x, ids, weights,
        layer=args.layer, model_key=model_key,
    )
    fast = _invoke(
        cuda_moe, True, x, ids, weights,
        layer=args.layer, model_key=model_key,
    )
    stream.synchronize()
    precheck = _bitwise(torch, generic, fast)
    _require_bitwise(precheck, "precheck")
    precheck_non_alias = {
        "generic_vs_fast": generic.data_ptr() != fast.data_ptr(),
        "generic_vs_input": generic.data_ptr() != x.data_ptr(),
        "fast_vs_input": fast.data_ptr() != x.data_ptr(),
    }
    if not all(precheck_non_alias.values()):
        raise BenchmarkError(f"output alias detected: {precheck_non_alias}")

    for warmup in range(args.warmup):
        order = (False, True) if warmup % 2 == 0 else (True, False)
        for enabled in order:
            output = _invoke(
                cuda_moe, enabled, x, ids, weights,
                layer=args.layer, model_key=model_key,
            )
            if output.data_ptr() == x.data_ptr():
                raise BenchmarkError("warmup output aliases input")
        stream.synchronize()

    generic_events = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    fast_events = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    generic_event_us: list[float] = []
    fast_event_us: list[float] = []
    generic_host_us: list[float] = []
    fast_host_us: list[float] = []
    non_alias_timed_calls = 0
    for iteration in range(args.iterations):
        order = (
            ("generic", False, generic_events),
            ("fast", True, fast_events),
        )
        if iteration % 2:
            order = tuple(reversed(order))
        for label, enabled, events in order:
            output, event_us, host_us = _timed_call(
                torch,
                cuda_moe,
                enabled,
                x,
                ids,
                weights,
                layer=args.layer,
                model_key=model_key,
                stream=stream,
                events=events,
            )
            non_alias_timed_calls += int(output.data_ptr() != x.data_ptr())
            if label == "generic":
                generic_event_us.append(event_us)
                generic_host_us.append(host_us)
            else:
                fast_event_us.append(event_us)
                fast_host_us.append(host_us)

    generic_post = _invoke(
        cuda_moe, False, x, ids, weights,
        layer=args.layer, model_key=model_key,
    )
    fast_post = _invoke(
        cuda_moe, True, x, ids, weights,
        layer=args.layer, model_key=model_key,
    )
    stream.synchronize()
    postcheck = _bitwise(torch, generic_post, fast_post)
    _require_bitwise(postcheck, "postcheck")
    postcheck_non_alias = {
        "generic_vs_fast": generic_post.data_ptr() != fast_post.data_ptr(),
        "generic_vs_input": generic_post.data_ptr() != x.data_ptr(),
        "fast_vs_input": fast_post.data_ptr() != x.data_ptr(),
    }
    if not all(postcheck_non_alias.values()):
        raise BenchmarkError(
            f"postcheck output alias detected: {postcheck_non_alias}"
        )

    counters_after = selected_state(cuda_moe, device)
    delta = counter_delta(counters_before, counters_after)
    expected_per_mode = args.warmup + args.iterations + 2
    try:
        validate_path_counters(delta, expected_per_mode)
    except ValueError as exc:
        raise BenchmarkError(str(exc)) from exc
    expected_timed_calls = 2 * args.iterations
    if non_alias_timed_calls != expected_timed_calls:
        raise BenchmarkError(
            f"only {non_alias_timed_calls}/{expected_timed_calls} timed "
            "outputs were non-aliasing"
        )

    generic_stats = summarize_us(generic_event_us)
    fast_stats = summarize_us(fast_event_us)
    properties = torch.cuda.get_device_properties(device)
    cuda_moe_path = Path(cuda_moe.__file__).resolve()
    script_path = Path(__file__).resolve()
    fixture_spec = json.dumps(
        {
            "seed": args.seed,
            "expert_ids": list(range(EXPERT_COUNT)),
            "codes": [sparse_codes(args.seed, expert)
                      for expert in range(EXPERT_COUNT)],
            "weights": list(range(1, EXPERT_COUNT + 1)),
        },
        sort_keys=True,
    ).encode()
    return {
        "schema": SCHEMA,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "timing_scope": (
            "CUDA events bracket the complete Python cuda_moe.moe_infer "
            "dispatch; device-visible host dispatch gaps are included"
        ),
        "arguments": {
            "device": args.device,
            "layer": args.layer,
            "warmup_per_mode": args.warmup,
            "iterations_per_mode": args.iterations,
            "seed": args.seed,
            "top_k": EXPERT_COUNT,
            "memory_limit_bytes": args.memory_limit_mib * MIB,
        },
        "source": {
            "script": str(script_path),
            "script_sha256": file_sha256(script_path),
            "cuda_moe": str(cuda_moe_path),
            "cuda_moe_sha256": file_sha256(cuda_moe_path),
            "native_library": str(library),
            "native_library_sha256": file_sha256(library),
            "fixture_sha256": hashlib.sha256(fixture_spec).hexdigest(),
        },
        "device": {
            "index": args.device,
            "name": torch.cuda.get_device_name(device),
            "capability": list(torch.cuda.get_device_capability(device)),
            "total_memory_bytes": int(properties.total_memory),
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
        },
        "memory": {
            "projection": projection,
            "raw_fixture_bytes": raw_bytes,
            "cuda_allocated_before_bytes": allocated_before,
            "cuda_reserved_before_bytes": reserved_before,
            "cuda_peak_allocated_bytes": int(
                torch.cuda.max_memory_allocated(device)
            ),
            "cuda_peak_reserved_bytes": int(
                torch.cuda.max_memory_reserved(device)
            ),
            "cuda_allocated_after_bytes": int(
                torch.cuda.memory_allocated(device)
            ),
            "cuda_reserved_after_bytes": int(
                torch.cuda.memory_reserved(device)
            ),
            "process_maxrss_before_kib": rss_before,
            "process_maxrss_after_kib": resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss,
        },
        "cache": {
            "state_after_fill": state_after_fill,
            "missing_after_fill": missing,
        },
        "correctness": {
            "bitwise_precheck": precheck,
            "bitwise_postcheck": postcheck,
            "precheck_non_alias": precheck_non_alias,
            "postcheck_non_alias": postcheck_non_alias,
            "timed_non_alias_calls": non_alias_timed_calls,
            "expected_timed_calls": expected_timed_calls,
        },
        "state_counters": {
            "before_measurement": counters_before,
            "after_measurement": counters_after,
            "delta": delta,
            "expected_per_mode": expected_per_mode,
        },
        "generic": {
            "cuda_event_samples_us": generic_event_us,
            "cuda_event_stats": generic_stats,
            "host_dispatch_samples_us": generic_host_us,
            "host_dispatch_stats": summarize_us(generic_host_us),
        },
        "fast": {
            "cuda_event_samples_us": fast_event_us,
            "cuda_event_stats": fast_stats,
            "host_dispatch_samples_us": fast_host_us,
            "host_dispatch_stats": summarize_us(fast_host_us),
        },
        "comparison": {
            **speedup(generic_stats, fast_stats),
            "host_dispatch": speedup(
                summarize_us(generic_host_us), summarize_us(fast_host_us)
            ),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library",
        type=Path,
        default=TOOLS / "libcudamoe.so",
        help="native library consumed by tools/cuda_moe.py",
    )
    parser.add_argument("--device", type=nonnegative_int, default=0)
    parser.add_argument("--layer", type=nonnegative_int, default=17)
    parser.add_argument(
        "--warmup",
        type=warmup_count,
        default=20,
        help="warmup calls per mode; minimum 20 (default: 20)",
    )
    parser.add_argument("--iterations", type=positive_int, default=100)
    parser.add_argument("--seed", type=nonnegative_int, default=20260801)
    parser.add_argument("--memory-limit-mib", type=positive_int, default=1024)
    parser.add_argument(
        "--output",
        type=Path,
        help="optional new JSON file; existing files are never overwritten",
    )
    return parser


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
