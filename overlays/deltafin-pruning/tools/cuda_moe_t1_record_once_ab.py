#!/usr/bin/env python3
"""A/B benchmark T=1 CUDA record_stream deduplication.

The benchmark fixes ``T1_FAST=True`` and ``T1_SCRATCH=False``. It preloads
sixteen deterministic experts, then changes only ``T1_RECORD_ONCE`` in balanced
ABBA blocks. CUDA event, host dispatch, and complete host wall timing remain
separate. Every timed output must match the record-once-off reference bitwise.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
from typing import Sequence


TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import cuda_moe_t1_scratch_ab as support  # noqa: E402


SCHEMA = "deltafin.cuda_moe_t1_record_once_ab.v1"
HIDDEN = support.HIDDEN
EXPERT_SPAN = support.EXPERT_SPAN
EXPERT_COUNT = support.EXPERT_COUNT
MIB = support.MIB
ABBA = (
    "record_once_off",
    "record_once_on",
    "record_once_on",
    "record_once_off",
)
COUNTER_FIELDS = (
    "hits",
    "misses",
    "uploads",
    "calls",
    "routes",
    "t1_fast_calls",
    "t1_scratch_calls",
    "t1_record_once_calls",
    "generic_calls",
    "evictions",
    "admission_rejections",
)
BenchmarkError = support.BenchmarkError


def abba_schedule(blocks: int) -> tuple[str, ...]:
    if blocks <= 0:
        raise ValueError("ABBA block count must be positive")
    return ABBA * blocks


def calls_per_mode(warmup_block_count: int, timed_rounds: int) -> int:
    if warmup_block_count <= 0 or timed_rounds <= 0:
        raise ValueError("warmup blocks and timed rounds must be positive")
    return 2 + 2 * warmup_block_count + 2 * timed_rounds


def record_once_comparison(
    record_once_off: dict[str, float | int],
    record_once_on: dict[str, float | int],
) -> dict[str, float | str]:
    off_us = float(record_once_off["median_us"])
    on_us = float(record_once_on["median_us"])
    if off_us <= 0 or on_us <= 0:
        raise ValueError("median timings must be positive")
    ratio = off_us / on_us
    return {
        "record_once_on_speedup_vs_off": ratio,
        "record_once_on_change_percent_vs_off": (ratio - 1.0) * 100.0,
        "winner": (
            "record_once_on" if ratio > 1
            else "record_once_off" if ratio < 1
            else "tie"
        ),
    }


def counter_delta(
    before: dict[str, object], after: dict[str, object]
) -> dict[str, int]:
    result = {}
    for field in COUNTER_FIELDS:
        left = before.get(field)
        right = after.get(field)
        if type(left) is not int or type(right) is not int:
            raise ValueError(f"counter {field} must be present as an integer")
        result[field] = right - left
    return result


def validate_path_counters(delta: dict[str, int], expected_per_mode: int) -> None:
    if expected_per_mode <= 0:
        raise ValueError("expected calls per mode must be positive")
    expected_calls = 2 * expected_per_mode
    expected_routes = expected_calls * EXPERT_COUNT
    expected = {
        "calls": expected_calls,
        "routes": expected_routes,
        "hits": expected_routes,
        "t1_fast_calls": expected_calls,
        "t1_scratch_calls": 0,
        "t1_record_once_calls": expected_per_mode,
        "generic_calls": 0,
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
        raise ValueError(
            "unexpected record-once A/B counters: " + "; ".join(errors)
        )


def selected_state(cuda_moe, device) -> dict[str, object]:
    full = cuda_moe.stats(device)
    keys = (
        "enabled",
        "reason",
        "budget_ready",
        "capacity",
        "entries",
        "layer_counts",
        "t1_fast_enabled",
        "t1_scratch_enabled",
        "t1_record_once_enabled",
        *COUNTER_FIELDS,
    )
    return {key: full.get(key) for key in keys}


@contextlib.contextmanager
def fixed_t1_configuration(cuda_moe):
    previous = (
        cuda_moe.T1_FAST,
        cuda_moe.T1_SCRATCH,
        cuda_moe.T1_RECORD_ONCE,
    )
    cuda_moe.T1_FAST = True
    cuda_moe.T1_SCRATCH = False
    cuda_moe.T1_RECORD_ONCE = False
    try:
        yield
    finally:
        (
            cuda_moe.T1_FAST,
            cuda_moe.T1_SCRATCH,
            cuda_moe.T1_RECORD_ONCE,
        ) = previous


@contextlib.contextmanager
def selected_record_once_mode(cuda_moe, enabled: bool):
    if cuda_moe.T1_FAST is not True or cuda_moe.T1_SCRATCH is not False:
        raise BenchmarkError("fixed T1_FAST/T1_SCRATCH configuration drifted")
    previous = cuda_moe.T1_RECORD_ONCE
    cuda_moe.T1_RECORD_ONCE = bool(enabled)
    try:
        yield
    finally:
        cuda_moe.T1_RECORD_ONCE = previous


def _mode_enabled(label: str) -> bool:
    if label not in {"record_once_off", "record_once_on"}:
        raise ValueError(f"unknown record-once mode {label!r}")
    return label == "record_once_on"


def _invoke(cuda_moe, label: str, x, routing_record, *, layer: int,
            model_key: str, raw_experts=None):
    with selected_record_once_mode(cuda_moe, _mode_enabled(label)):
        return cuda_moe.moe_infer(
            x,
            None,
            None,
            {} if raw_experts is None else raw_experts,
            routing_record=routing_record,
            layer_index=layer,
            model_key=model_key,
        )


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
            f"record-once off/on mismatch during {phase}: "
            f"mismatches={result['mismatch_count']} "
            f"max_abs={result['max_abs']}"
        )


def _require_finite(torch, output, phase: str) -> None:
    if not bool(torch.isfinite(output).all().item()):
        raise BenchmarkError(f"non-finite output during {phase}")


def _timed_call(torch, cuda_moe, label: str, x, routing_record, *,
                layer: int, model_key: str, stream, events: tuple):
    start, end = events
    host_start = time.perf_counter_ns()
    start.record(stream)
    output = _invoke(
        cuda_moe,
        label,
        x,
        routing_record,
        layer=layer,
        model_key=model_key,
    )
    end.record(stream)
    host_dispatch_us = (time.perf_counter_ns() - host_start) / 1000.0
    end.synchronize()
    host_wall_us = (time.perf_counter_ns() - host_start) / 1000.0
    cuda_event_us = float(start.elapsed_time(end)) * 1000.0
    if output.data_ptr() == x.data_ptr():
        raise BenchmarkError("timed output aliases input")
    return output, {
        "cuda_event_us": cuda_event_us,
        "host_dispatch_us": host_dispatch_us,
        "host_wall_us": host_wall_us,
    }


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
        state.t1_scratch_calls = 0
        state.t1_record_once_calls = 0
        state.generic_calls = 0
    return state


def _aggregate(samples: list[dict[str, object]], label: str) -> dict[str, object]:
    selected = [sample for sample in samples if sample["mode"] == label]
    return {
        "cuda_event_samples_us": [sample["cuda_event_us"] for sample in selected],
        "cuda_event_stats": support.summarize_us(
            sample["cuda_event_us"] for sample in selected
        ),
        "host_dispatch_samples_us": [
            sample["host_dispatch_us"] for sample in selected
        ],
        "host_dispatch_stats": support.summarize_us(
            sample["host_dispatch_us"] for sample in selected
        ),
        "host_wall_samples_us": [sample["host_wall_us"] for sample in selected],
        "host_wall_stats": support.summarize_us(
            sample["host_wall_us"] for sample in selected
        ),
    }


def run(args) -> dict[str, object]:
    projection = support.enforce_memory_budget(args.memory_limit_mib * MIB)
    library = args.library.expanduser().resolve(strict=True)
    os.environ["K3_CUDA_MOE_LIB"] = str(library)
    os.environ["K3_CUDA_T1_FAST"] = "1"
    os.environ["K3_CUDA_T1_SCRATCH"] = "0"
    os.environ["K3_CUDA_T1_RECORD_ONCE"] = "0"

    import numpy as np
    import torch

    import cuda_moe

    if cuda_moe.EXPERT_SPAN != EXPERT_SPAN:
        raise BenchmarkError("benchmark and cuda_moe expert spans differ")
    if not torch.cuda.is_available():
        raise BenchmarkError("PyTorch reports no available CUDA device")
    if args.device >= torch.cuda.device_count():
        raise BenchmarkError(
            f"cuda:{args.device} unavailable; visible={torch.cuda.device_count()}"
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
    unnormalized = list(range(1, EXPERT_COUNT + 1))
    weight_sum = float(sum(unnormalized))
    routing_record = {
        "ids": [list(range(EXPERT_COUNT))],
        "weights": [[value / weight_sum for value in unnormalized]],
    }
    raw = {
        expert: support.deterministic_raw_expert(np, args.seed, expert)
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
            f"raw fixture size {raw_bytes} != {EXPERT_COUNT * EXPERT_SPAN}"
        )

    model_key = f"t1-record-once-ab-seed-{args.seed}"
    stream = torch.cuda.current_stream(device)
    samples: list[dict[str, object]] = []
    timed_exact_checks = 0
    timed_non_alias_calls = 0

    with fixed_t1_configuration(cuda_moe):
        fill_output = _invoke(
            cuda_moe,
            "record_once_off",
            x,
            routing_record,
            layer=args.layer,
            model_key=model_key,
            raw_experts=raw,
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
        off_pre = _invoke(
            cuda_moe, "record_once_off", x, routing_record,
            layer=args.layer, model_key=model_key,
        )
        on_pre = _invoke(
            cuda_moe, "record_once_on", x, routing_record,
            layer=args.layer, model_key=model_key,
        )
        stream.synchronize()
        _require_finite(torch, off_pre, "precheck record-once-off")
        _require_finite(torch, on_pre, "precheck record-once-on")
        precheck = _bitwise(torch, off_pre, on_pre)
        _require_bitwise(precheck, "precheck")
        precheck_non_alias = {
            "record_once_off_vs_on": off_pre.data_ptr() != on_pre.data_ptr(),
            "record_once_off_vs_input": off_pre.data_ptr() != x.data_ptr(),
            "record_once_on_vs_input": on_pre.data_ptr() != x.data_ptr(),
        }
        if not all(precheck_non_alias.values()):
            raise BenchmarkError(f"output alias detected: {precheck_non_alias}")
        reference = off_pre.detach().clone()
        stream.synchronize()

        warmup_schedule = abba_schedule(args.warmup_blocks)
        for offset in range(0, len(warmup_schedule), len(ABBA)):
            for label in warmup_schedule[offset:offset + len(ABBA)]:
                output = _invoke(
                    cuda_moe, label, x, routing_record,
                    layer=args.layer, model_key=model_key,
                )
                if output.data_ptr() == x.data_ptr():
                    raise BenchmarkError("warmup output aliases input")
            stream.synchronize()

        events = {
            label: (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            for label in ("record_once_off", "record_once_on")
        }
        sequence = 0
        for round_index in range(args.rounds):
            for position, label in enumerate(ABBA):
                output, timing = _timed_call(
                    torch,
                    cuda_moe,
                    label,
                    x,
                    routing_record,
                    layer=args.layer,
                    model_key=model_key,
                    stream=stream,
                    events=events[label],
                )
                exact = _bitwise(torch, output, reference)
                _require_bitwise(
                    exact, f"timed round {round_index} position {position}"
                )
                timed_exact_checks += 1
                timed_non_alias_calls += int(output.data_ptr() != x.data_ptr())
                samples.append({
                    "sequence": sequence,
                    "round": round_index,
                    "position": position,
                    "mode": label,
                    **timing,
                })
                sequence += 1

        off_post = _invoke(
            cuda_moe, "record_once_off", x, routing_record,
            layer=args.layer, model_key=model_key,
        )
        on_post = _invoke(
            cuda_moe, "record_once_on", x, routing_record,
            layer=args.layer, model_key=model_key,
        )
        stream.synchronize()
        _require_finite(torch, off_post, "postcheck record-once-off")
        _require_finite(torch, on_post, "postcheck record-once-on")
        postcheck = _bitwise(torch, off_post, on_post)
        _require_bitwise(postcheck, "postcheck")
        _require_bitwise(
            _bitwise(torch, off_post, reference), "postcheck reference"
        )
        postcheck_non_alias = {
            "record_once_off_vs_on": off_post.data_ptr() != on_post.data_ptr(),
            "record_once_off_vs_input": off_post.data_ptr() != x.data_ptr(),
            "record_once_on_vs_input": on_post.data_ptr() != x.data_ptr(),
        }
        if not all(postcheck_non_alias.values()):
            raise BenchmarkError(
                f"postcheck output alias detected: {postcheck_non_alias}"
            )

        counters_after = selected_state(cuda_moe, device)
        delta = counter_delta(counters_before, counters_after)
        expected_per_mode = calls_per_mode(args.warmup_blocks, args.rounds)
        try:
            validate_path_counters(delta, expected_per_mode)
        except ValueError as exc:
            raise BenchmarkError(str(exc)) from exc
        expected_timed_calls = len(ABBA) * args.rounds
        if timed_non_alias_calls != expected_timed_calls:
            raise BenchmarkError(
                f"only {timed_non_alias_calls}/{expected_timed_calls} timed "
                "outputs were non-aliasing"
            )
        if timed_exact_checks != expected_timed_calls:
            raise BenchmarkError(
                f"only {timed_exact_checks}/{expected_timed_calls} timed "
                "outputs passed exactness"
            )

    record_once_off = _aggregate(samples, "record_once_off")
    record_once_on = _aggregate(samples, "record_once_on")
    properties = torch.cuda.get_device_properties(device)
    cuda_moe_path = Path(cuda_moe.__file__).resolve()
    support_path = Path(support.__file__).resolve()
    script_path = Path(__file__).resolve()
    fixture_spec = json.dumps(
        {
            "seed": args.seed,
            "routing_record": routing_record,
            "codes": [
                support.sparse_codes(args.seed, expert)
                for expert in range(EXPERT_COUNT)
            ],
        },
        sort_keys=True,
    ).encode()
    return {
        "schema": SCHEMA,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "timing_scope": {
            "cuda_event": (
                "events bracket complete Python cuda_moe.moe_infer dispatch; "
                "device-visible host dispatch gaps are included"
            ),
            "host_dispatch": "host enqueue duration through end-event record",
            "host_wall": "host duration through end-event synchronization",
            "correctness": "timed-output exactness runs after all three timers",
            "routing": "prebuilt CPU routing_record; no GPU-to-CPU route copy",
        },
        "arguments": {
            "device": args.device,
            "layer": args.layer,
            "warmup_blocks": args.warmup_blocks,
            "warmup_calls_per_mode": 2 * args.warmup_blocks,
            "timed_rounds": args.rounds,
            "timed_calls_per_mode": 2 * args.rounds,
            "seed": args.seed,
            "top_k": EXPERT_COUNT,
            "memory_limit_bytes": args.memory_limit_mib * MIB,
            "K3_CUDA_T1_FAST": "1",
            "K3_CUDA_T1_SCRATCH": "0",
        },
        "source": {
            "script": str(script_path),
            "script_sha256": support.file_sha256(script_path),
            "benchmark_support": str(support_path),
            "benchmark_support_sha256": support.file_sha256(support_path),
            "cuda_moe": str(cuda_moe_path),
            "cuda_moe_sha256": support.file_sha256(cuda_moe_path),
            "native_library": str(library),
            "native_library_sha256": support.file_sha256(library),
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
            "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            "cuda_allocated_after_bytes": int(torch.cuda.memory_allocated(device)),
            "cuda_reserved_after_bytes": int(torch.cuda.memory_reserved(device)),
            "process_maxrss_before_kib": rss_before,
            "process_maxrss_after_kib": resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss,
        },
        "cache": {
            "state_after_fill": state_after_fill,
            "missing_after_fill": missing,
        },
        "schedule": {
            "pattern": list(ABBA),
            "warmup_blocks": args.warmup_blocks,
            "timed_rounds": args.rounds,
            "timed_samples": len(samples),
        },
        "correctness": {
            "bitwise_precheck": precheck,
            "bitwise_postcheck": postcheck,
            "precheck_non_alias": precheck_non_alias,
            "postcheck_non_alias": postcheck_non_alias,
            "timed_exact_checks": timed_exact_checks,
            "timed_non_alias_calls": timed_non_alias_calls,
            "expected_timed_calls": expected_timed_calls,
        },
        "state_counters": {
            "before_measurement": counters_before,
            "after_measurement": counters_after,
            "delta": delta,
            "expected_per_mode": expected_per_mode,
        },
        "samples": samples,
        "record_once_off": record_once_off,
        "record_once_on": record_once_on,
        "comparison": {
            "cuda_event": record_once_comparison(
                record_once_off["cuda_event_stats"],
                record_once_on["cuda_event_stats"],
            ),
            "host_dispatch": record_once_comparison(
                record_once_off["host_dispatch_stats"],
                record_once_on["host_dispatch_stats"],
            ),
            "host_wall": record_once_comparison(
                record_once_off["host_wall_stats"],
                record_once_on["host_wall_stats"],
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
    parser.add_argument("--device", type=support.nonnegative_int, default=0)
    parser.add_argument("--layer", type=support.nonnegative_int, default=17)
    parser.add_argument(
        "--warmup-blocks",
        type=support.warmup_blocks,
        default=10,
        help="ABBA warmup blocks; 2 calls/mode/block, minimum 10",
    )
    parser.add_argument(
        "--rounds",
        type=support.positive_int,
        default=25,
        help="timed ABBA rounds; 2 samples/mode/round",
    )
    parser.add_argument("--seed", type=support.nonnegative_int, default=20260801)
    parser.add_argument("--memory-limit-mib", type=support.positive_int, default=1024)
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
