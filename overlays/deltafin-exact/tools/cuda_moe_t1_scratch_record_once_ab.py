#!/usr/bin/env python3
"""A/B scratch reuse with T=1 record-once fixed on.

Sixteen deterministic cached experts, one token, CPU routing_record, balanced
ABBA. ``T1_FAST`` and ``T1_RECORD_ONCE`` remain true; only ``T1_SCRATCH``
changes. Every timed output is checked bitwise outside all timing scopes.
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


SCHEMA = "deltafin.cuda_moe_t1_scratch_record_once_ab.v1"
HIDDEN = support.HIDDEN
EXPERT_SPAN = support.EXPERT_SPAN
EXPERT_COUNT = support.EXPERT_COUNT
MIB = support.MIB
ABBA = ("scratch_off", "scratch_on", "scratch_on", "scratch_off")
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


def counter_delta(before, after) -> dict[str, int]:
    result = {}
    for field in COUNTER_FIELDS:
        left, right = before.get(field), after.get(field)
        if type(left) is not int or type(right) is not int:
            raise ValueError(f"counter {field} must be present as an integer")
        result[field] = right - left
    return result


def validate_path_counters(delta: dict[str, int], expected_per_mode: int) -> None:
    total = 2 * expected_per_mode
    expected = {
        "calls": total,
        "routes": total * EXPERT_COUNT,
        "hits": total * EXPERT_COUNT,
        "t1_fast_calls": total,
        "t1_scratch_calls": expected_per_mode,
        "t1_record_once_calls": total,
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
            "unexpected fixed-record-once scratch counters: "
            + "; ".join(errors)
        )


def comparison(off, on) -> dict[str, float | str]:
    off_us, on_us = float(off["median_us"]), float(on["median_us"])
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
def fixed_configuration(cuda_moe):
    previous = (
        cuda_moe.T1_FAST,
        cuda_moe.T1_SCRATCH,
        cuda_moe.T1_RECORD_ONCE,
    )
    cuda_moe.T1_FAST = True
    cuda_moe.T1_SCRATCH = False
    cuda_moe.T1_RECORD_ONCE = True
    try:
        yield
    finally:
        (
            cuda_moe.T1_FAST,
            cuda_moe.T1_SCRATCH,
            cuda_moe.T1_RECORD_ONCE,
        ) = previous


@contextlib.contextmanager
def selected_scratch_mode(cuda_moe, enabled: bool):
    if cuda_moe.T1_FAST is not True or cuda_moe.T1_RECORD_ONCE is not True:
        raise BenchmarkError("fixed T1_FAST/T1_RECORD_ONCE configuration drifted")
    previous = cuda_moe.T1_SCRATCH
    cuda_moe.T1_SCRATCH = bool(enabled)
    try:
        yield
    finally:
        cuda_moe.T1_SCRATCH = previous


def _mode_enabled(label: str) -> bool:
    if label not in {"scratch_off", "scratch_on"}:
        raise ValueError(f"unknown scratch mode {label!r}")
    return label == "scratch_on"


def _invoke(cuda_moe, label, x, routing_record, *, layer, model_key,
            raw_experts=None):
    with selected_scratch_mode(cuda_moe, _mode_enabled(label)):
        return cuda_moe.moe_infer(
            x,
            None,
            None,
            {} if raw_experts is None else raw_experts,
            routing_record=routing_record,
            layer_index=layer,
            model_key=model_key,
        )


def _bitwise(torch, left, right):
    mismatches = int(
        (left.contiguous().view(torch.int32)
         != right.contiguous().view(torch.int32)).sum().item()
    )
    return {
        "equal": mismatches == 0,
        "mismatch_count": mismatches,
        "elements": left.numel(),
        "max_abs": float((left - right).abs().max().item()),
    }


def _require_exact(result, phase):
    if result["equal"] is not True:
        raise BenchmarkError(
            f"scratch output mismatch during {phase}: "
            f"mismatches={result['mismatch_count']} max_abs={result['max_abs']}"
        )


def _timed_call(torch, cuda_moe, label, x, routing_record, *, layer,
                model_key, stream, events):
    start, end = events
    host_start = time.perf_counter_ns()
    start.record(stream)
    output = _invoke(
        cuda_moe, label, x, routing_record,
        layer=layer, model_key=model_key,
    )
    end.record(stream)
    dispatch_us = (time.perf_counter_ns() - host_start) / 1000.0
    end.synchronize()
    wall_us = (time.perf_counter_ns() - host_start) / 1000.0
    event_us = float(start.elapsed_time(end)) * 1000.0
    return output, {
        "cuda_event_us": event_us,
        "host_dispatch_us": dispatch_us,
        "host_wall_us": wall_us,
    }


def _configure_cache(cuda_moe, device_index):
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


def _aggregate(samples, label):
    selected = [sample for sample in samples if sample["mode"] == label]
    result = {}
    for field in ("cuda_event_us", "host_dispatch_us", "host_wall_us"):
        values = [sample[field] for sample in selected]
        result[field.replace("_us", "_samples_us")] = values
        result[field.replace("_us", "_stats")] = support.summarize_us(values)
    return result


def run(args):
    projection = support.enforce_memory_budget(args.memory_limit_mib * MIB)
    library = args.library.expanduser().resolve(strict=True)
    os.environ["K3_CUDA_MOE_LIB"] = str(library)
    os.environ["K3_CUDA_T1_FAST"] = "1"
    os.environ["K3_CUDA_T1_SCRATCH"] = "0"
    os.environ["K3_CUDA_T1_RECORD_ONCE"] = "1"

    import numpy as np
    import torch
    import cuda_moe

    if not torch.cuda.is_available():
        raise BenchmarkError("PyTorch reports no available CUDA device")
    if args.device >= torch.cuda.device_count():
        raise BenchmarkError(f"cuda:{args.device} unavailable")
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
    weight_sum = float(sum(range(1, EXPERT_COUNT + 1)))
    routing_record = {
        "ids": [list(range(EXPERT_COUNT))],
        "weights": [[
            value / weight_sum for value in range(1, EXPERT_COUNT + 1)
        ]],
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
    model_key = f"t1-scratch-record-once-ab-seed-{args.seed}"
    stream = torch.cuda.current_stream(device)
    samples = []

    with fixed_configuration(cuda_moe):
        fill = _invoke(
            cuda_moe, "scratch_off", x, routing_record,
            layer=args.layer, model_key=model_key, raw_experts=raw,
        )
        stream.synchronize()
        missing = cuda_moe.missing_experts(
            args.layer, list(range(EXPERT_COUNT)), device, model_key=model_key
        )
        state_after_fill = selected_state(cuda_moe, device)
        if missing or state_after_fill["entries"] != EXPERT_COUNT:
            raise BenchmarkError(
                f"cache fill failed: missing={missing}, state={state_after_fill}"
            )
        del raw, fill
        gc.collect()

        counters_before = selected_state(cuda_moe, device)
        off_pre = _invoke(
            cuda_moe, "scratch_off", x, routing_record,
            layer=args.layer, model_key=model_key,
        )
        on_pre = _invoke(
            cuda_moe, "scratch_on", x, routing_record,
            layer=args.layer, model_key=model_key,
        )
        stream.synchronize()
        if not bool(torch.isfinite(off_pre).all().item()):
            raise BenchmarkError("non-finite precheck output")
        precheck = _bitwise(torch, off_pre, on_pre)
        _require_exact(precheck, "precheck")
        pre_alias = {
            "off_vs_on": off_pre.data_ptr() != on_pre.data_ptr(),
            "off_vs_input": off_pre.data_ptr() != x.data_ptr(),
            "on_vs_input": on_pre.data_ptr() != x.data_ptr(),
        }
        if not all(pre_alias.values()):
            raise BenchmarkError(f"precheck alias: {pre_alias}")
        reference = off_pre.detach().clone()
        stream.synchronize()

        schedule = abba_schedule(args.warmup_blocks)
        for offset in range(0, len(schedule), len(ABBA)):
            for label in schedule[offset:offset + len(ABBA)]:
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
            for label in ("scratch_off", "scratch_on")
        }
        exact_checks = 0
        non_alias_calls = 0
        sequence = 0
        for round_index in range(args.rounds):
            for position, label in enumerate(ABBA):
                output, timing = _timed_call(
                    torch, cuda_moe, label, x, routing_record,
                    layer=args.layer, model_key=model_key, stream=stream,
                    events=events[label],
                )
                _require_exact(
                    _bitwise(torch, output, reference),
                    f"timed round {round_index} position {position}",
                )
                exact_checks += 1
                non_alias_calls += int(output.data_ptr() != x.data_ptr())
                samples.append({
                    "sequence": sequence,
                    "round": round_index,
                    "position": position,
                    "mode": label,
                    **timing,
                })
                sequence += 1

        off_post = _invoke(
            cuda_moe, "scratch_off", x, routing_record,
            layer=args.layer, model_key=model_key,
        )
        on_post = _invoke(
            cuda_moe, "scratch_on", x, routing_record,
            layer=args.layer, model_key=model_key,
        )
        stream.synchronize()
        postcheck = _bitwise(torch, off_post, on_post)
        _require_exact(postcheck, "postcheck")
        _require_exact(_bitwise(torch, off_post, reference), "reference")
        post_alias = {
            "off_vs_on": off_post.data_ptr() != on_post.data_ptr(),
            "off_vs_input": off_post.data_ptr() != x.data_ptr(),
            "on_vs_input": on_post.data_ptr() != x.data_ptr(),
        }
        if not all(post_alias.values()):
            raise BenchmarkError(f"postcheck alias: {post_alias}")

        counters_after = selected_state(cuda_moe, device)
        delta = counter_delta(counters_before, counters_after)
        expected_per_mode = calls_per_mode(args.warmup_blocks, args.rounds)
        validate_path_counters(delta, expected_per_mode)
        expected_timed = len(ABBA) * args.rounds
        if exact_checks != expected_timed or non_alias_calls != expected_timed:
            raise BenchmarkError("timed exact/non-alias count mismatch")

    off = _aggregate(samples, "scratch_off")
    on = _aggregate(samples, "scratch_on")
    script_path = Path(__file__).resolve()
    cuda_moe_path = Path(cuda_moe.__file__).resolve()
    fixture = json.dumps(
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
    properties = torch.cuda.get_device_properties(device)
    return {
        "schema": SCHEMA,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "arguments": {
            "device": args.device,
            "layer": args.layer,
            "warmup_blocks": args.warmup_blocks,
            "warmup_calls_per_mode": 2 * args.warmup_blocks,
            "timed_rounds": args.rounds,
            "timed_calls_per_mode": 2 * args.rounds,
            "seed": args.seed,
            "K3_CUDA_T1_FAST": "1",
            "K3_CUDA_T1_RECORD_ONCE": "1",
        },
        "timing_scope": {
            "cuda_event": "complete moe_infer dispatch",
            "host_dispatch": "through end-event record",
            "host_wall": "through end-event synchronize",
            "routing": "prebuilt CPU routing_record",
            "correctness": "outside all timing scopes",
        },
        "source": {
            "script": str(script_path),
            "script_sha256": support.file_sha256(script_path),
            "cuda_moe": str(cuda_moe_path),
            "cuda_moe_sha256": support.file_sha256(cuda_moe_path),
            "native_library": str(library),
            "native_library_sha256": support.file_sha256(library),
            "fixture_sha256": hashlib.sha256(fixture).hexdigest(),
        },
        "device": {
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
        },
        "correctness": {
            "bitwise_precheck": precheck,
            "bitwise_postcheck": postcheck,
            "precheck_non_alias": pre_alias,
            "postcheck_non_alias": post_alias,
            "timed_exact_checks": exact_checks,
            "timed_non_alias_calls": non_alias_calls,
            "expected_timed_calls": expected_timed,
        },
        "state_counters": {
            "before": counters_before,
            "after": counters_after,
            "delta": delta,
            "expected_per_mode": expected_per_mode,
        },
        "samples": samples,
        "scratch_off": off,
        "scratch_on": on,
        "comparison": {
            "cuda_event": comparison(
                off["cuda_event_stats"], on["cuda_event_stats"]
            ),
            "host_dispatch": comparison(
                off["host_dispatch_stats"], on["host_dispatch_stats"]
            ),
            "host_wall": comparison(
                off["host_wall_stats"], on["host_wall_stats"]
            ),
        },
    }


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library", type=Path, default=TOOLS / "libcudamoe.so"
    )
    parser.add_argument("--device", type=support.nonnegative_int, default=0)
    parser.add_argument("--layer", type=support.nonnegative_int, default=17)
    parser.add_argument(
        "--warmup-blocks", type=support.warmup_blocks, default=10
    )
    parser.add_argument("--rounds", type=support.positive_int, default=25)
    parser.add_argument("--seed", type=support.nonnegative_int, default=20260801)
    parser.add_argument(
        "--memory-limit-mib", type=support.positive_int, default=1024
    )
    parser.add_argument("--output", type=Path)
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
        with args.output.expanduser().open("x", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
