#!/usr/bin/env python3
"""Validate and summarize controlled spine preload physical-read A/B evidence.

This report deliberately treats ``/proc/<pid>/io`` read_bytes as a physical
read approximation and rchar as logical syscall traffic. Per-run cgroup
``io.stat`` is observed when present but never used for acceptance because the
user-service leaf does not have the I/O controller delegated on this host.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
from typing import Any


SCHEMA = "deltafin.spine-preload-read-ab.v1"
GUARD_SCHEMA = "deltafin.guarded-model-preexec.v2"
NAMES = ("read-ab-depth1", "read-ab-depth2")
DEPTHS = {"read-ab-depth1": 1, "read-ab-depth2": 2}
REPETITIONS = 3
PHASE_KEYS = ("compute", "expert_fetch", "moe_kernel", "preload_wait", "resident_io")
MEMORY_MAX_BYTES = 96 * 1024**3
MINIMUM_MEM_AVAILABLE_BYTES = 64 * 1024**3
EXPECTED_TOKEN_IDS = [
    17374, 13, 646, 606, 142957, 37092, 387, 7081, 306,
    17374, 13, 646, 14715, 91527, 16575, 387, 1280,
]
EXPECTED_TEXT = (
    " Paris. The Eiffel Tower is located in Paris. The Louvre Museum is also"
)
REQUIRED_ENV = {
    "K3_DEV": "cuda",
    "K3_SPINE": "int8",
    "K3_DTYPE": "fp32",
    "K3_APPROX": "0",
    "K3_MOE_TOP_K": "16",
    "K3_REQUIRE_EXACT_FULL_MOE": "1",
    "K3_REQUIRE_RUNTIME_IO": "1",
    "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH": "1",
    "K3_SPEC": "1",
    "K3_SPEC_DEPTH": "1",
    "K3_REQUIRE_SPEC_PASSES": "1",
    "K3_REQUIRE_SPEC_DRAFTED": "1",
    "K3_REQUIRE_SPEC_ACCEPTED": "1",
    "K3_REQUIRE_SPEC_FULL_ACCEPTS": "1",
    "K3_CUDA_INT8_DEQUANT": "on",
    "K3_MOE": "cuda",
    "K3_CUDA_EXPERT_CACHE": "368",
    "K3_INT8_LM_HEAD": "1",
    "K3_NATIVE_INT8": "on",
    "K3_PREAD_NOCACHE": "0",
    "K3_PREAD_WORKERS": "8",
    "K3_PREAD_MAX_FREE": "40",
    "K3_PREAD_DEPTH": "2",
    "K3_PREAD_RING": "0",
    "K3_SPINE_STREAM_NOCACHE": "1",
    "K3_SPINE_RESIDENT_GB": "0",
}


def _at(value: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _positive(value: Any) -> bool:
    return _number(value) and value > 0


def _load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: top-level JSON must be object")
    return value


def _atomic_text(path: Path, text: str) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass


def _stats(values: list[float]) -> dict[str, Any] | None:
    if not values:
        return None
    ordered = sorted(values)
    median = statistics.median(ordered)
    deviations = [abs(value - median) for value in ordered]
    return {
        "count": len(ordered),
        "median": median,
        "mad": statistics.median(deviations),
        "min": ordered[0],
        "max": ordered[-1],
        "values": ordered,
    }


def _validate_campaign(campaign: dict[str, Any], errors: list[str]) -> None:
    arguments = campaign.get("arguments")
    if not isinstance(arguments, dict):
        errors.append("campaign arguments missing")
        return
    expected = {
        "names": list(NAMES),
        "repetitions": REPETITIONS,
        "order": "rotate",
        "max_new_tokens": 17,
        "warmup_steps": 2,
        "expected_completion_token_ids": EXPECTED_TOKEN_IDS,
        "expected_completion_text": EXPECTED_TEXT,
        "keep_going": True,
    }
    for field, wanted in expected.items():
        if arguments.get(field) != wanted:
            errors.append(
                f"campaign {field}: expected {wanted!r}, got {arguments.get(field)!r}"
            )
    runner = arguments.get("runner")
    if not isinstance(runner, str) or Path(runner).name != "run_guarded_model.py":
        errors.append(f"campaign runner is not run_guarded_model.py: {runner!r}")
    environments = arguments.get("parsed_environment_deltas")
    if not isinstance(environments, list) or len(environments) != 2:
        errors.append("campaign must contain exactly two environment cells")
        return
    for index, (name, depth) in enumerate(DEPTHS.items()):
        environment = environments[index]
        if not isinstance(environment, dict):
            errors.append(f"campaign {name} environment is not object")
            continue
        for key, wanted in REQUIRED_ENV.items():
            if environment.get(key) != wanted:
                errors.append(
                    f"campaign {name} {key}: expected {wanted!r}, "
                    f"got {environment.get(key)!r}"
                )
        if environment.get("K3_SPINE_PRELOAD_DEPTH") != str(depth):
            errors.append(f"campaign {name} preload depth mismatch")
    if all(isinstance(item, dict) for item in environments):
        left = dict(environments[0])
        right = dict(environments[1])
        left.pop("K3_SPINE_PRELOAD_DEPTH", None)
        right.pop("K3_SPINE_PRELOAD_DEPTH", None)
        if left != right:
            errors.append("matrix changes keys other than K3_SPINE_PRELOAD_DEPTH")


def _guard_errors(guard: dict[str, Any], label: str) -> list[str]:
    errors = []
    expected = {
        "schema": GUARD_SCHEMA,
        "memory_max_bytes": MEMORY_MAX_BYTES,
        "memory_swap_max_bytes": 0,
        "minimum_mem_available_bytes": MINIMUM_MEM_AVAILABLE_BYTES,
    }
    for field, wanted in expected.items():
        if guard.get(field) != wanted:
            errors.append(f"{label} guard {field}: expected {wanted!r}")
    if not _number(guard.get("mem_available_bytes")) or (
        guard.get("mem_available_bytes", 0) < MINIMUM_MEM_AVAILABLE_BYTES
    ):
        errors.append(f"{label} guard MemAvailable below 64 GiB")
    checks = guard.get("checks")
    for field in (
        "protected_workload_clear",
        "concurrent_kimi_clear",
        "unrelated_same_uid_nvidia_uvm_clients_clear",
        "two_process_scans_clear",
        "lock_held",
    ):
        if not isinstance(checks, dict) or checks.get(field) is not True:
            errors.append(f"{label} guard check failed: {field}")

    scans = guard.get("process_scans")
    if not isinstance(scans, list) or len(scans) != 2:
        errors.append(f"{label} guard must contain exactly two process scans")
        return errors
    timestamps = []
    for index, scan in enumerate(scans, start=1):
        prefix = f"{label} guard process scan {index}"
        if not isinstance(scan, dict):
            errors.append(f"{prefix} must be an object")
            continue
        if scan.get("clear") is not True:
            errors.append(f"{prefix} clear is not true")
        for field in (
            "protected_workload_pids",
            "concurrent_kimi_pids",
            "blocked_uvm_clients",
        ):
            if scan.get(field) != []:
                errors.append(f"{prefix} {field} is not empty")
        visibility = scan.get("uvm_visibility")
        if not isinstance(visibility, dict):
            errors.append(f"{prefix} uvm_visibility is missing")
        else:
            if visibility.get("scope") != "fuser_visible_pids":
                errors.append(f"{prefix} scope is not fuser_visible_pids")
            if type(visibility.get("cross_uid_complete")) is not bool:
                errors.append(f"{prefix} cross_uid_complete is not boolean")
        captured = scan.get("captured_at_utc")
        try:
            timestamp = datetime.fromisoformat(captured)
            if timestamp.tzinfo is None:
                raise ValueError("timezone required")
        except (TypeError, ValueError):
            errors.append(f"{prefix} captured_at_utc is invalid")
        else:
            timestamps.append(timestamp)
    if len(timestamps) == 2 and timestamps[1] < timestamps[0]:
        errors.append(f"{label} guard process scans are not chronological")
    return errors


def _extract_run(result_path: Path, errors: list[str]) -> dict[str, Any]:
    raw = _load_object(result_path)
    number = raw.get("run_number")
    name = raw.get("config_name")
    repetition = raw.get("repetition")
    label = f"run {number if type(number) is int else result_path.parent.name}"
    depth = DEPTHS.get(name)
    if depth is None:
        errors.append(f"{label}: unexpected config {name!r}")
    if repetition not in range(1, REPETITIONS + 1):
        errors.append(f"{label}: invalid repetition {repetition!r}")
    environment = raw.get("environment_delta")
    if not isinstance(environment, dict):
        errors.append(f"{label}: environment_delta missing")
        environment = {}
    else:
        for key, wanted in REQUIRED_ENV.items():
            if environment.get(key) != wanted:
                errors.append(f"{label}: {key} is not {wanted!r}")
        if depth is not None and environment.get("K3_SPINE_PRELOAD_DEPTH") != str(depth):
            errors.append(f"{label}: preload depth environment mismatch")
    if raw.get("valid") is not True:
        errors.append(f"{label}: benchmark invalid: {raw.get('errors')!r}")
    if raw.get("output_match") is not True:
        errors.append(f"{label}: token-ID/text oracle mismatch")

    guard_path = result_path.parent / "guard.json"
    try:
        guard = _load_object(guard_path)
    except Exception as exc:
        errors.append(f"{label}: guard evidence unavailable: {exc}")
        guard = {}
    errors.extend(_guard_errors(guard, label))

    parsed = raw.get("parsed") if isinstance(raw.get("parsed"), dict) else {}
    runner_config = parsed.get("runner_config")
    expected_runner = {
        "device": "cuda", "moe_backend": "cuda", "approx": False,
        "base_moe_top_k": 16, "moe_top_k": 16,
        "num_routed_experts": 896, "num_shared_experts": 2,
        "spine_stream_nocache": True,
    }
    for field, wanted in expected_runner.items():
        if not isinstance(runner_config, dict) or runner_config.get(field) != wanted:
            errors.append(f"{label}: runner {field} is not {wanted!r}")
    if depth is not None and _at(runner_config, "spine_preload_depth") != depth:
        errors.append(f"{label}: runner preload depth mismatch")

    runtime = parsed.get("runner_runtime")
    moe = _at(runtime, "cuda_moe")
    if not isinstance(moe, dict) or moe.get("active") is not True:
        errors.append(f"{label}: CUDA MoE inactive")
    for field, wanted in (("capacity", 368),):
        if not isinstance(moe, dict) or moe.get(field) != wanted:
            errors.append(f"{label}: CUDA MoE {field} is not {wanted}")
    for field in ("calls", "routes"):
        if not isinstance(moe, dict) or not _positive(moe.get(field)):
            errors.append(f"{label}: CUDA MoE {field} is not positive")
    for field in ("fallback_calls", "failures"):
        value = moe.get(field) if isinstance(moe, dict) else None
        if value not in (None, 0):
            errors.append(f"{label}: CUDA MoE {field} is nonzero")

    spec = _at(runtime, "spec")
    stats = spec.get("stats", spec) if isinstance(spec, dict) else {}
    for field in ("passes", "drafted", "accepted", "full_accepts"):
        if not isinstance(stats, dict) or not _positive(stats.get(field)):
            errors.append(f"{label}: exact T2 spec {field} is not positive")

    start = parsed.get("runtime_io_start")
    end = parsed.get("runtime_io_run_end")
    run_delta = parsed.get("runtime_io_run_delta")
    proc_start = _at(start, "process_io", "values")
    proc_end = _at(end, "process_io", "values")
    for endpoint, values in (("start", proc_start), ("end", proc_end)):
        for field in ("read_bytes", "rchar"):
            if not isinstance(values, dict) or not _number(values.get(field)):
                errors.append(f"{label}: /proc io {endpoint} {field} unavailable")
    proc_delta = _at(run_delta, "process_io", "counters")
    lifetime = {}
    for field in ("read_bytes", "rchar"):
        counter = proc_delta.get(field) if isinstance(proc_delta, dict) else None
        value = counter.get("delta") if isinstance(counter, dict) else None
        if (
            not isinstance(counter, dict)
            or counter.get("available") is not True
            or counter.get("reset_detected") is not False
            or not _number(value)
        ):
            errors.append(f"{label}: /proc io lifetime {field} delta unavailable")
        lifetime[field] = value if _number(value) else None

    steady_read = parsed.get("steady_physical_read_bytes_approx")
    steady_rchar = parsed.get("steady_logical_rchar")
    steady_tps = parsed.get("steady_tps")
    for field, value in (
        ("steady read_bytes", steady_read),
        ("steady rchar", steady_rchar),
        ("steady TPS", steady_tps),
    ):
        if not _positive(value):
            errors.append(f"{label}: {field} unavailable")

    raw_phases = parsed.get("phase_seconds")
    phase_seconds = {}
    for field in PHASE_KEYS:
        value = raw_phases.get(field) if isinstance(raw_phases, dict) else None
        if not _positive(value):
            errors.append(f"{label}: phase_seconds.{field} unavailable")
        phase_seconds[field] = value if _positive(value) else None

    process_swap = parsed.get("process_vm_swap_peak_observed_bytes")
    if process_swap != 0:
        errors.append(f"{label}: process VmSwap peak is not zero")
    cgroup_swap = _at(
        run_delta, "cgroup_v2_memory", "gauges", "swap_current_bytes"
    )
    if not isinstance(cgroup_swap, dict) or (
        cgroup_swap.get("before") != 0 or cgroup_swap.get("after") != 0
    ):
        errors.append(f"{label}: cgroup memory.swap.current is not zero")
    swap_free = _at(run_delta, "system_memory", "swap_free_bytes")
    swap_change = swap_free.get("change") if isinstance(swap_free, dict) else None
    if not _number(swap_change):
        # _number rejects negative values, which is exactly the fail-closed gate.
        errors.append(f"{label}: global SwapFree decreased or unavailable")

    cgroup_io = _at(start, "cgroup_v2_io")
    page_stat = _at(run_delta, "cgroup_v2_memory", "stat")
    return {
        "run_number": number,
        "config_name": name,
        "depth": depth,
        "repetition": repetition,
        "valid": raw.get("valid") is True,
        "output_match": raw.get("output_match") is True,
        "steady_tps": steady_tps,
        "steady_read_bytes": steady_read,
        "steady_read_bytes_per_token": parsed.get(
            "steady_physical_read_bytes_approx_per_token"
        ),
        "steady_rchar": steady_rchar,
        "steady_rchar_per_token": parsed.get("steady_logical_rchar_per_token"),
        "phase_seconds": phase_seconds,
        "lifetime_proc_io": lifetime,
        "process_vm_swap_peak_bytes": process_swap,
        "cgroup_swap_current_start_bytes": (
            cgroup_swap.get("before") if isinstance(cgroup_swap, dict) else None
        ),
        "cgroup_swap_current_end_bytes": (
            cgroup_swap.get("after") if isinstance(cgroup_swap, dict) else None
        ),
        "global_swap_free_change_bytes": swap_change,
        "page_cache_signals": {
            "cgroup_file_bytes_start": _at(page_stat, "file", "before"),
            "cgroup_file_bytes_end": _at(page_stat, "file", "after"),
            "workingset_refault_file_delta": _at(
                page_stat, "workingset_refault_file", "delta"
            ),
        },
        "cgroup_io_stat_observation": {
            "available": _at(cgroup_io, "available"),
            "source": _at(cgroup_io, "io_stat_source"),
            "error": _at(cgroup_io, "error"),
            "used_for_acceptance": False,
        },
        "guard_path": str(guard_path),
        "result_path": str(result_path),
    }


def _ratio(numerator: Any, denominator: Any) -> float | None:
    if not _number(numerator) or not _positive(denominator):
        return None
    return numerator / denominator


def _build_report(campaign_dir: Path) -> dict[str, Any]:
    errors: list[str] = []
    try:
        campaign = _load_object(campaign_dir / "campaign.json")
    except Exception as exc:
        campaign = {}
        errors.append(f"campaign.json unavailable: {exc}")
    _validate_campaign(campaign, errors)

    result_paths = sorted(campaign_dir.glob("run-*/result.json"))
    if len(result_paths) != 2 * REPETITIONS:
        errors.append(f"expected 6 result.json files, found {len(result_paths)}")
    runs = []
    for path in result_paths:
        try:
            runs.append(_extract_run(path, errors))
        except Exception as exc:
            errors.append(f"{path}: cannot extract run: {type(exc).__name__}: {exc}")

    cells: dict[tuple[str, int], dict[str, Any]] = {}
    for run in runs:
        key = (run.get("config_name"), run.get("repetition"))
        if key in cells:
            errors.append(f"duplicate config/repetition cell: {key!r}")
        cells[key] = run
    for name in NAMES:
        for repetition in range(1, REPETITIONS + 1):
            if (name, repetition) not in cells:
                errors.append(f"missing cell: {name} repetition {repetition}")

    configs = {}
    for name in NAMES:
        members = [run for run in runs if run.get("config_name") == name]
        configs[name] = {
            "attempted_runs": len(members),
            "valid_runs": sum(run.get("valid") is True for run in members),
            "steady_tps": _stats(
                [run["steady_tps"] for run in members if _positive(run.get("steady_tps"))]
            ),
            "steady_read_bytes": _stats(
                [
                    run["steady_read_bytes"]
                    for run in members if _positive(run.get("steady_read_bytes"))
                ]
            ),
            "steady_read_bytes_per_token": _stats(
                [
                    run["steady_read_bytes_per_token"]
                    for run in members
                    if _positive(run.get("steady_read_bytes_per_token"))
                ]
            ),
            "steady_rchar": _stats(
                [run["steady_rchar"] for run in members if _positive(run.get("steady_rchar"))]
            ),
            "phase_seconds": {
                field: _stats([
                    _at(run, "phase_seconds", field)
                    for run in members
                    if _positive(_at(run, "phase_seconds", field))
                ])
                for field in PHASE_KEYS
            },
        }

    pairs = []
    for repetition in range(1, REPETITIONS + 1):
        depth1 = cells.get((NAMES[0], repetition), {})
        depth2 = cells.get((NAMES[1], repetition), {})
        pairs.append({
            "repetition": repetition,
            "depth2_over_depth1_tps": _ratio(
                depth2.get("steady_tps"), depth1.get("steady_tps")
            ),
            "depth2_over_depth1_read_bytes": _ratio(
                depth2.get("steady_read_bytes"), depth1.get("steady_read_bytes")
            ),
            "depth2_over_depth1_rchar": _ratio(
                depth2.get("steady_rchar"), depth1.get("steady_rchar")
            ),
        })
    tps_ratios = [pair["depth2_over_depth1_tps"] for pair in pairs]
    read_ratios = [pair["depth2_over_depth1_read_bytes"] for pair in pairs]
    all_tps = all(_positive(value) and value > 1.0 for value in tps_ratios)
    all_read = all(_positive(value) and value < 1.0 for value in read_ratios)
    tps_stats1 = configs[NAMES[0]]["steady_tps"]
    tps_stats2 = configs[NAMES[1]]["steady_tps"]
    ranges_nonoverlap = bool(tps_stats1 and tps_stats2) and (
        tps_stats2["min"] > tps_stats1["max"]
    )
    median_tps_ratio = _ratio(
        _at(tps_stats2, "median"), _at(tps_stats1, "median")
    )
    median_read_ratio = _ratio(
        _at(configs[NAMES[1]]["steady_read_bytes"], "median"),
        _at(configs[NAMES[0]]["steady_read_bytes"], "median"),
    )
    phase_ratios = {
        field: _ratio(
            _at(configs[NAMES[1]], "phase_seconds", field, "median"),
            _at(configs[NAMES[0]], "phase_seconds", field, "median"),
        )
        for field in PHASE_KEYS
    }
    preload_ratio = phase_ratios["preload_wait"]
    accelerated_fraction = None
    baseline_max_speedup = None
    candidate_headroom = None
    if (
        _positive(median_tps_ratio)
        and median_tps_ratio > 1.0
        and _positive(preload_ratio)
        and preload_ratio < 1.0
    ):
        accelerated_fraction = (
            (1.0 - 1.0 / median_tps_ratio) / (1.0 - preload_ratio)
        )
        if 0.0 < accelerated_fraction < 1.0:
            baseline_max_speedup = 1.0 / (1.0 - accelerated_fraction)
            candidate_headroom = baseline_max_speedup / median_tps_ratio
    exact_resource_gate = not errors
    promotion_checks = {
        "six_exact_valid_runs": exact_resource_gate,
        "three_paired_tps_improvements": all_tps,
        "median_tps_gain_at_least_5_percent": (
            _positive(median_tps_ratio) and median_tps_ratio >= 1.05
        ),
        "tps_ranges_nonoverlap": ranges_nonoverlap,
        "three_paired_read_reductions": all_read,
        "median_physical_read_reduction": (
            _positive(median_read_ratio) and median_read_ratio < 1.0
        ),
    }
    promotion = all(promotion_checks.values())
    amplification_triggers = []
    if _positive(median_tps_ratio) and median_tps_ratio >= 1.05:
        amplification_triggers.append("end_to_end_tps_gain_at_least_5_percent")
    if _positive(median_read_ratio) and median_read_ratio <= 0.95:
        amplification_triggers.append(
            "physical_read_bytes_per_token_reduction_at_least_5_percent"
        )
    for field, ratio in phase_ratios.items():
        if _positive(ratio) and ratio <= 0.90:
            amplification_triggers.append(
                f"component_{field}_reduction_at_least_10_percent"
            )
    phase_analysis = {
        "medians_seconds": {
            name: {
                field: _at(configs[name], "phase_seconds", field, "median")
                for field in PHASE_KEYS
            }
            for name in NAMES
        },
        "depth2_over_depth1": phase_ratios,
        "single_stage_amdahl": {
            "attributed_stage": "preload_wait",
            "observed_speedup": median_tps_ratio,
            "accelerated_fraction_estimate": accelerated_fraction,
            "baseline_theoretical_max_speedup": baseline_max_speedup,
            "candidate_remaining_speedup_headroom": candidate_headroom,
            "caveat": (
                "Single-stage attribution estimate; phase timers can overlap and "
                "must not be summed as wall time."
            ),
        },
    }
    return {
        "schema": SCHEMA,
        "campaign_dir": str(campaign_dir.resolve()),
        "campaign_status": "valid" if exact_resource_gate else "invalid",
        "methodology": {
            "physical_read_counter": "/proc/<pid>/io read_bytes",
            "physical_read_semantics": (
                "kernel-accounted storage-layer bytes; physical-read approximation, "
                "not exact device traffic"
            ),
            "logical_read_counter": "/proc/<pid>/io rchar",
            "logical_read_semantics": "read-like syscall bytes including cache hits",
            "cgroup_io_stat": {
                "used": False,
                "reason": (
                    "per-run user-service io controller is not delegated; leaf "
                    "io.stat is unavailable and parent-slice counters are too broad"
                ),
            },
            "page_cache": {
                "cache_drop_performed": False,
                "initial_state": "warm_or_uncontrolled",
                "expert_policy": "linux_page_cache_allowed",
                "expert_environment": "K3_PREAD_NOCACHE=0",
                "spine_policy": "stream_nocache",
                "spine_environment": "K3_SPINE_STREAM_NOCACHE=1",
                "claim_boundary": (
                    "rotated paired warm-state comparison; no cold-cache claim"
                ),
            },
        },
        "runs": runs,
        "configs": configs,
        "pairs": pairs,
        "comparison": {
            "median_depth2_over_depth1_tps": median_tps_ratio,
            "median_depth2_over_depth1_read_bytes": median_read_ratio,
            "three_paired_tps_improvements": all_tps,
            "three_paired_read_reductions": all_read,
            "tps_ranges_nonoverlap": ranges_nonoverlap,
        },
        "promotion_gate": {
            "passed": promotion,
            "checks": promotion_checks,
            "decision": (
                "eligible_for_independent_confirmation"
                if promotion else "do_not_solidify"
            ),
        },
        "amplification": {
            "triggered": bool(amplification_triggers),
            "triggers": amplification_triggers,
            "phase_analysis": phase_analysis,
        },
        "errors": errors,
    }


def _fmt(value: Any, digits: int = 6) -> str:
    return f"{value:.{digits}f}" if _number(value) else "unavailable"


def _markdown(report: dict[str, Any]) -> str:
    invalid = report["campaign_status"] != "valid"
    comparison = report["comparison"]
    promotion = report["promotion_gate"]
    amplification = report["amplification"]
    phase_analysis = amplification["phase_analysis"]
    phase_medians = phase_analysis["medians_seconds"]
    phase_ratios = phase_analysis["depth2_over_depth1"]
    amdahl = phase_analysis["single_stage_amdahl"]
    lines = [
        "# ROUND_SUMMARY — Spine preload controlled physical-read A/B",
        "",
        f"Status: **{'INVALID' if invalid else 'valid'}**. "
        f"Promotion: **{'pass' if promotion['passed'] else 'do not solidify'}**.",
        "",
        "## Method",
        "",
        "Only `K3_SPINE_PRELOAD_DEPTH` changes: depth1 versus depth2, rotate ×3, "
        "17 output tokens, 2 warmup decode steps, exact token/text oracle.",
        "",
        "Physical approximation: `/proc/<pid>/io read_bytes`. Logical traffic: "
        "`/proc/<pid>/io rchar`; rchar is never presented as disk traffic.",
        "",
        "Warm/uncontrolled Linux page-cache state: no cache flush. Experts retain "
        "page cache (`K3_PREAD_NOCACHE=0`); streamed spine uses nocache policy. "
        "Result supports paired warm-state comparison only, not cold-cache claims.",
        "",
        "Per-run cgroup `io.stat` is not used: I/O controller is not delegated to "
        "user-service leaf; parent-slice counters include unrelated processes.",
        "",
        "## Result",
        "",
        "| config | valid | median TPS | median read_bytes/token | median rchar |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in NAMES:
        config = report["configs"][name]
        lines.append(
            f"| {name} | {config['valid_runs']}/{config['attempted_runs']} | "
            f"{_fmt(_at(config, 'steady_tps', 'median'))} | "
            f"{_fmt(_at(config, 'steady_read_bytes_per_token', 'median'), 1)} | "
            f"{_fmt(_at(config, 'steady_rchar', 'median'), 1)} |"
        )
    lines.extend([
        "",
        f"Median TPS ratio depth2/depth1: "
        f"**{_fmt(comparison.get('median_depth2_over_depth1_tps'))}×**. "
        f"Median physical-read ratio: "
        f"**{_fmt(comparison.get('median_depth2_over_depth1_read_bytes'))}×**.",
        "",
        "Exact/resource gate includes guarded MemoryMax=96G, MemorySwapMax=0, "
        "MemAvailable≥64GiB at every child, process/cgroup swap zero, global "
        "SwapFree non-decrease, CUDA active c368, all 896+2 experts Top-16, and "
        "positive exact T2 acceptance.",
        "",
        "## AMPLIFICATION",
        "",
        f"High-gain trigger: **{'active' if amplification['triggered'] else 'inactive'}**. "
        f"Triggers: {', '.join(amplification['triggers']) or 'none'}.",
        "",
        (
            "Physical-read gate passed. This round supports both speed and physical-read claims."
            if comparison["three_paired_read_reductions"]
            else "Physical-read gate failed; this round does not establish a physical-read reduction. "
            "Analyze the speed mechanism and amplify it independently without relabeling rchar or "
            "read noise as storage savings."
        ),
        "",
        "Coverage/Amdahl: median `preload_wait` changed from "
        f"{_fmt(_at(phase_medians, NAMES[0], 'preload_wait'), 3)}s to "
        f"{_fmt(_at(phase_medians, NAMES[1], 'preload_wait'), 3)}s "
        f"({_fmt(phase_ratios.get('preload_wait'))}×). Observed end-to-end "
        f"speedup {_fmt(amdahl.get('observed_speedup'))}× implies an estimated "
        f"{_fmt(amdahl.get('accelerated_fraction_estimate'))} baseline fraction "
        "attributable to this accelerated stage and an ideal single-stage ceiling "
        f"of {_fmt(amdahl.get('baseline_theoretical_max_speedup'))}×. "
        "Phase timers overlap; this is an attribution estimate, not additive timing.",
        "",
        "Offset audit (depth2/depth1 median phase ratios): "
        f"`compute` {_fmt(phase_ratios.get('compute'))}×, "
        f"`expert_fetch` {_fmt(phase_ratios.get('expert_fetch'))}×, "
        f"`moe_kernel` {_fmt(phase_ratios.get('moe_kernel'))}×, "
        f"`resident_io` {_fmt(phase_ratios.get('resident_io'))}×. "
        "Any growing phase is a measured counterforce and must be isolated before combination.",
        "",
        "Scope/reinvestment: preload depth changes overlap only; it frees elapsed-time "
        "budget, not model bytes or cache capacity. Extend only to adjacent spine reader "
        "workers/buffers and cross-request reuse. Do not claim expert-cache or disk-byte savings.",
        "",
        "Next single-variable PoCs for any active high-gain trigger:",
        "",
        "1. Keep depth2; decouple reader workers 1/2/4/8. Stop if TPS gain <5% "
        "or read_bytes/token rises.",
        "2. Keep winning worker count; add two-slot reusable spine buffers with "
        "allocation/fence telemetry. Stop on exact mismatch, swap, or fallback.",
        "3. Independently repeat paired read A/B in a long-lived service. Do not "
        "mix service-cache reuse into fresh-child attribution.",
        "",
        "Amdahl scope: preload depth can only remove preload wait; any larger "
        "resident/expert I/O, compute, or allocation growth offsets this ceiling. "
        "Use phase telemetry from campaign analyzer before combining candidates.",
    ])
    if report["errors"]:
        lines.extend(["", "## Errors", ""])
        lines.extend(f"- {error}" for error in report["errors"])
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign_dir", type=Path)
    parser.add_argument("--json-output", type=Path, required=True)
    parser.add_argument("--markdown-output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    campaign_dir = args.campaign_dir.resolve()
    report = _build_report(campaign_dir)
    _atomic_text(
        args.json_output,
        json.dumps(report, indent=2, sort_keys=True) + "\n",
    )
    _atomic_text(args.markdown_output, _markdown(report))
    if report["campaign_status"] != "valid":
        for error in report["errors"]:
            print(error, file=os.sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
