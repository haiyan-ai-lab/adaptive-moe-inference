#!/usr/bin/env python3
"""Reproducible A/B benchmark for T=1 CUDA scratch-arena reuse.

One process uploads sixteen deterministic sparse experts once, fixes the
single-position direct route on, and changes only ``T1_SCRATCH`` between the
two measured modes.  Warmup and timed calls use balanced ABBA blocks.  CUDA
event time, host dispatch time, and complete host wall time are reported
separately.

Bitwise equality, fresh output storage, cache residency, and path telemetry
are hard gates.  This is a bridge microbenchmark; it never loads Kimi K3.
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


SCHEMA = "deltafin.cuda_moe_t1_scratch_ab.v1"
TOOLS = Path(__file__).resolve().parent
HIDDEN = 3584
INTERMEDIATE = 3072
EXPERT_SPAN = 17_547_264
EXPERT_COUNT = 16
MIB = 1 << 20
ABBA = ("scratch_off", "scratch_on", "scratch_on", "scratch_off")
COUNTER_FIELDS = (
    "hits",
    "misses",
    "uploads",
    "calls",
    "routes",
    "t1_fast_calls",
    "t1_scratch_calls",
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


def warmup_blocks(value: str) -> int:
    return integer_at_least(value, 10, "warmup blocks")


def abba_schedule(blocks: int) -> tuple[str, ...]:
    if blocks <= 0:
        raise ValueError("ABBA block count must be positive")
    return ABBA * blocks


def calls_per_mode(warmup_block_count: int, timed_rounds: int) -> int:
    if warmup_block_count <= 0 or timed_rounds <= 0:
        raise ValueError("warmup blocks and timed rounds must be positive")
    # One precheck, two calls per ABBA block, and one postcheck.
    return 2 + 2 * warmup_block_count + 2 * timed_rounds


def projected_memory_bytes(expert_count: int = EXPERT_COUNT) -> dict[str, int]:
    if expert_count <= 0:
        raise ValueError("expert count must be positive")
    host_raw = expert_count * EXPERT_SPAN
    device_cache = expert_count * EXPERT_SPAN
    pinned_stage = EXPERT_SPAN
    routing_inputs = HIDDEN * 4 + expert_count * (8 + 4)
    expert_outputs = expert_count * HIDDEN * 4
    final_outputs = 3 * HIDDEN * 4
    scratch_arena = 2 * INTERMEDIATE * 4
    # Conservative: allocator may retain every ordinary per-expert gate/up
    # pair until stream work reaches its record_stream handoff.
    ordinary_temporaries = expert_count * 2 * INTERMEDIATE * 4
    components = {
        "host_raw_experts": host_raw,
        "device_expert_cache": device_cache,
        "pinned_upload_stage": pinned_stage,
        "routing_inputs": routing_inputs,
        "expert_outputs": expert_outputs,
        "three_final_outputs": final_outputs,
        "scratch_arena": scratch_arena,
        "ordinary_gate_up_temporaries": ordinary_temporaries,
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
    if not values or any(
        not math.isfinite(value) or value < 0 for value in values
    ):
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


def scratch_comparison(
    scratch_off: dict[str, float | int],
    scratch_on: dict[str, float | int],
) -> dict[str, float | str]:
    off_us = float(scratch_off["median_us"])
    on_us = float(scratch_on["median_us"])
    if off_us <= 0 or on_us <= 0:
        raise ValueError("median timings must be positive")
    ratio = off_us / on_us
    return {
        "scratch_on_speedup_vs_off": ratio,
        "scratch_on_change_percent_vs_off": (ratio - 1.0) * 100.0,
        "winner": (
            "scratch_on" if ratio > 1
            else "scratch_off" if ratio < 1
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
        "t1_scratch_calls": expected_per_mode,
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
        raise ValueError("unexpected scratch A/B counters: " + "; ".join(errors))


def sparse_codes(seed: int, expert_id: int) -> tuple[int, int, int]:
    if seed < 0 or not 0 <= expert_id < EXPERT_COUNT:
        raise ValueError("seed/expert ID is outside the fixture domain")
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
        "t1_fast_enabled",
        "t1_scratch_enabled",
        *COUNTER_FIELDS,
    )
    return {key: full.get(key) for key in keys}


@contextlib.contextmanager
def fixed_t1_fast(cuda_moe):
    previous_fast = cuda_moe.T1_FAST
    previous_scratch = cuda_moe.T1_SCRATCH
    cuda_moe.T1_FAST = True
    cuda_moe.T1_SCRATCH = False
    try:
        yield
    finally:
        cuda_moe.T1_FAST = previous_fast
        cuda_moe.T1_SCRATCH = previous_scratch


@contextlib.contextmanager
def selected_scratch_mode(cuda_moe, enabled: bool):
    if cuda_moe.T1_FAST is not True:
        raise BenchmarkError("T1_FAST changed during scratch A/B")
    previous = cuda_moe.T1_SCRATCH
    cuda_moe.T1_SCRATCH = bool(enabled)
    try:
        yield
    finally:
        cuda_moe.T1_SCRATCH = previous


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
            f"scratch off/on output mismatch during {phase}: "
            f"mismatches={result['mismatch_count']} "
            f"max_abs={result['max_abs']}"
        )


def _mode_enabled(label: str) -> bool:
    if label not in {"scratch_off", "scratch_on"}:
        raise ValueError(f"unknown scratch mode {label!r}")
    return label == "scratch_on"


def _invoke(cuda_moe, label: str, x, ids, weights, *, layer: int,
            model_key: str):
    with selected_scratch_mode(cuda_moe, _mode_enabled(label)):
        return cuda_moe.moe_infer(
            x,
            ids,
            weights,
            {},
            layer_index=layer,
            model_key=model_key,
        )


def _timed_call(torch, cuda_moe, label: str, x, ids, weights, *,
                layer: int, model_key: str, stream, events: tuple):
    start, end = events
    host_start = time.perf_counter_ns()
    start.record(stream)
    output = _invoke(
        cuda_moe, label, x, ids, weights,
        layer=layer, model_key=model_key,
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
        state.generic_calls = 0
    return state


def _require_finite(torch, output, phase: str) -> None:
    if not bool(torch.isfinite(output).all().item()):
        raise BenchmarkError(f"non-finite output during {phase}")


def _aggregate(samples: list[dict[str, object]], label: str) -> dict[str, object]:
    selected = [sample for sample in samples if sample["mode"] == label]
    return {
        "cuda_event_samples_us": [sample["cuda_event_us"] for sample in selected],
        "cuda_event_stats": summarize_us(
            sample["cuda_event_us"] for sample in selected
        ),
        "host_dispatch_samples_us": [
            sample["host_dispatch_us"] for sample in selected
        ],
        "host_dispatch_stats": summarize_us(
            sample["host_dispatch_us"] for sample in selected
        ),
        "host_wall_samples_us": [sample["host_wall_us"] for sample in selected],
        "host_wall_stats": summarize_us(
            sample["host_wall_us"] for sample in selected
        ),
    }


def run(args) -> dict[str, object]:
    projection = enforce_memory_budget(args.memory_limit_mib * MIB)
    library = args.library.expanduser().resolve(strict=True)
    os.environ["K3_CUDA_MOE_LIB"] = str(library)
    os.environ["K3_CUDA_T1_FAST"] = "1"
    os.environ["K3_CUDA_T1_SCRATCH"] = "0"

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
            f"raw fixture size {raw_bytes} != {EXPERT_COUNT * EXPERT_SPAN}"
        )

    model_key = f"t1-scratch-ab-seed-{args.seed}"
    stream = torch.cuda.current_stream(device)
    samples: list[dict[str, object]] = []
    timed_exact_checks = 0
    timed_non_alias_calls = 0

    with fixed_t1_fast(cuda_moe):
        # Cache fill is outside telemetry deltas and always uses scratch-off.
        # First call must carry raw tensors; keep direct mode and scratch-off.
        with selected_scratch_mode(cuda_moe, False):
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
        off_pre = _invoke(
            cuda_moe, "scratch_off", x, ids, weights,
            layer=args.layer, model_key=model_key,
        )
        on_pre = _invoke(
            cuda_moe, "scratch_on", x, ids, weights,
            layer=args.layer, model_key=model_key,
        )
        stream.synchronize()
        _require_finite(torch, off_pre, "precheck scratch-off")
        _require_finite(torch, on_pre, "precheck scratch-on")
        precheck = _bitwise(torch, off_pre, on_pre)
        _require_bitwise(precheck, "precheck")
        precheck_non_alias = {
            "scratch_off_vs_on": off_pre.data_ptr() != on_pre.data_ptr(),
            "scratch_off_vs_input": off_pre.data_ptr() != x.data_ptr(),
            "scratch_on_vs_input": on_pre.data_ptr() != x.data_ptr(),
        }
        if not all(precheck_non_alias.values()):
            raise BenchmarkError(f"output alias detected: {precheck_non_alias}")
        reference = off_pre.detach().clone()
        stream.synchronize()

        warmup_schedule = abba_schedule(args.warmup_blocks)
        for offset in range(0, len(warmup_schedule), len(ABBA)):
            for label in warmup_schedule[offset:offset + len(ABBA)]:
                output = _invoke(
                    cuda_moe, label, x, ids, weights,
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
            for label in ("scratch_off", "scratch_on")
        }
        sequence = 0
        for round_index in range(args.rounds):
            for position, label in enumerate(ABBA):
                output, timing = _timed_call(
                    torch,
                    cuda_moe,
                    label,
                    x,
                    ids,
                    weights,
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
            cuda_moe, "scratch_off", x, ids, weights,
            layer=args.layer, model_key=model_key,
        )
        on_post = _invoke(
            cuda_moe, "scratch_on", x, ids, weights,
            layer=args.layer, model_key=model_key,
        )
        stream.synchronize()
        _require_finite(torch, off_post, "postcheck scratch-off")
        _require_finite(torch, on_post, "postcheck scratch-on")
        postcheck = _bitwise(torch, off_post, on_post)
        _require_bitwise(postcheck, "postcheck")
        _require_bitwise(_bitwise(torch, off_post, reference), "postcheck reference")
        postcheck_non_alias = {
            "scratch_off_vs_on": off_post.data_ptr() != on_post.data_ptr(),
            "scratch_off_vs_input": off_post.data_ptr() != x.data_ptr(),
            "scratch_on_vs_input": on_post.data_ptr() != x.data_ptr(),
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

    scratch_off = _aggregate(samples, "scratch_off")
    scratch_on = _aggregate(samples, "scratch_on")
    properties = torch.cuda.get_device_properties(device)
    cuda_moe_path = Path(cuda_moe.__file__).resolve()
    script_path = Path(__file__).resolve()
    fixture_spec = json.dumps(
        {
            "seed": args.seed,
            "expert_ids": list(range(EXPERT_COUNT)),
            "codes": [
                sparse_codes(args.seed, expert)
                for expert in range(EXPERT_COUNT)
            ],
            "weights": list(range(1, EXPERT_COUNT + 1)),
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
        "scratch_off": scratch_off,
        "scratch_on": scratch_on,
        "comparison": {
            "cuda_event": scratch_comparison(
                scratch_off["cuda_event_stats"],
                scratch_on["cuda_event_stats"],
            ),
            "host_dispatch": scratch_comparison(
                scratch_off["host_dispatch_stats"],
                scratch_on["host_dispatch_stats"],
            ),
            "host_wall": scratch_comparison(
                scratch_off["host_wall_stats"],
                scratch_on["host_wall_stats"],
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
        "--warmup-blocks",
        type=warmup_blocks,
        default=10,
        help="ABBA warmup blocks; 2 calls/mode/block, minimum 10",
    )
    parser.add_argument(
        "--rounds",
        type=positive_int,
        default=25,
        help="timed ABBA rounds; 2 samples/mode/round",
    )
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
