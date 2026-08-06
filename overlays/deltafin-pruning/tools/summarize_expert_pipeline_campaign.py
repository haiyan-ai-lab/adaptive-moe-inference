#!/usr/bin/env python3
"""Build paired analysis and ROUND_SUMMARY for exact expert-read pipeline runs.

This campaign measures eager grouped expert reads and the opt-in pread worker
ring.  It deliberately does not claim full read/H2D/kernel overlap: one CUDA
staging slot and synchronous H2D remain fixed, and no timestamped GPU timeline
is collected by the benchmark harness.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
from typing import Any


SCHEMA = "deltafin.expert-pipeline-analysis.v1"
VERIFICATION_SCHEMA = "deltafin.expert-pipeline-verification.v3"
MATRIX = {
    "pipeline-a-g0-r0": (0, False),
    "pipeline-b-g4-r0": (4, False),
    "pipeline-c-g8-r0": (8, False),
    "pipeline-d-g0-r1": (0, True),
    "pipeline-e-g4-r1": (4, True),
    "pipeline-f-g8-r1": (8, True),
}
COMPARISON_SPECS = {
    "ring-g0": ("pipeline-a-g0-r0", "pipeline-d-g0-r1", "pread_ring"),
    "ring-g4": ("pipeline-b-g4-r0", "pipeline-e-g4-r1", "pread_ring"),
    "ring-g8": ("pipeline-c-g8-r0", "pipeline-f-g8-r1", "pread_ring"),
    "group4-r0": ("pipeline-a-g0-r0", "pipeline-b-g4-r0", "group_bundle"),
    "group8-r0": ("pipeline-a-g0-r0", "pipeline-c-g8-r0", "group_bundle"),
    "group4-r1": ("pipeline-d-g0-r1", "pipeline-e-g4-r1", "group_bundle"),
    "group8-r1": ("pipeline-d-g0-r1", "pipeline-f-g8-r1", "group_bundle"),
}
REPETITIONS = 3
PHASES = ("compute", "expert_fetch", "moe_kernel", "preload_wait", "resident_io")
CACHE_FIELDS = (
    "capacity",
    "expert_cache_capacity_bytes",
    "hits",
    "misses",
    "uploads",
    "evictions",
    "max_memory_allocated",
    "max_memory_reserved",
)
GROUPED_FIELDS = (
    "t1_fast_calls",
    "grouped_calls",
    "grouped_hits",
    "grouped_misses",
    "grouped_groups",
    "grouped_experts",
)
RING_FIELDS = (
    "pread_ring_batches",
    "pread_ring_jobs",
    "pread_ring_canceled",
    "pread_ring_failures",
)


def _at(value: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _finite(value: Any, *, positive: bool = False) -> float | int | None:
    if type(value) not in (int, float) or not math.isfinite(value):
        return None
    if positive and value <= 0:
        return None
    if not positive and value < 0:
        return None
    return value


def _ratio(numerator: Any, denominator: Any) -> float | None:
    numerator = _finite(numerator)
    denominator = _finite(denominator, positive=True)
    if numerator is None or denominator is None:
        return None
    return numerator / denominator


def _distribution(values: list[float | int]) -> dict[str, Any]:
    ordered = sorted(value for value in values if _finite(value) is not None)
    if not ordered:
        return {"count": 0, "median": None, "mad": None, "min": None, "max": None, "values": []}
    median = statistics.median(ordered)
    return {
        "count": len(ordered),
        "median": median,
        "mad": statistics.median(abs(value - median) for value in ordered),
        "min": ordered[0],
        "max": ordered[-1],
        "values": ordered,
    }


def _load_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: top-level JSON must be object")
    return value


def _atomic_write(path: Path, text: str) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass


def _extract_run(path: Path, errors: list[str]) -> dict[str, Any]:
    document = _load_object(path)
    name = document.get("config_name")
    repetition = document.get("repetition")
    label = path.parent.name
    matrix = MATRIX.get(name)
    if matrix is None:
        errors.append(f"{label}: unexpected config {name!r}")
        group_size, ring = None, None
    else:
        group_size, ring = matrix
    if type(repetition) is not int or repetition not in range(1, REPETITIONS + 1):
        errors.append(f"{label}: invalid repetition {repetition!r}")
    if document.get("valid") is not True or document.get("output_match") is not True:
        errors.append(f"{label}: result is not valid exact output")

    environment = document.get("environment_delta")
    if not isinstance(environment, dict):
        errors.append(f"{label}: environment_delta missing")
        environment = {}
    expected_environment = {
        "K3_SPINE_PRELOAD_DEPTH": "2",
        "K3_CUDA_GROUP_SIZE": str(group_size) if group_size is not None else None,
        "K3_PREAD_RING": "1" if ring else "0",
        "K3_APPROX": "0",
        "K3_MOE_TOP_K": "16",
        "K3_CUDA_STAGE_SLOTS": "1",
        "K3_CUDA_UPLOAD_STREAM": "0",
    }
    for key, expected in expected_environment.items():
        if environment.get(key) != expected:
            errors.append(f"{label}: {key} expected {expected!r}, got {environment.get(key)!r}")
    requested_capacity_raw = environment.get("K3_CUDA_EXPERT_CACHE")
    try:
        requested_capacity = int(requested_capacity_raw)
    except (TypeError, ValueError):
        requested_capacity = None
    if requested_capacity is None or requested_capacity < 0:
        errors.append(
            f"{label}: K3_CUDA_EXPERT_CACHE must be a nonnegative integer, "
            f"got {requested_capacity_raw!r}"
        )

    parsed = document.get("parsed")
    if not isinstance(parsed, dict):
        errors.append(f"{label}: parsed evidence missing")
        parsed = {}
    runtime = _at(parsed, "runner_runtime", "cuda_moe")
    if not isinstance(runtime, dict):
        errors.append(f"{label}: final CUDA telemetry missing")
        runtime = {}
    if runtime.get("active") is not True or runtime.get("selected_backend") != "cuda":
        errors.append(f"{label}: CUDA backend inactive or fallback")
    if (
        runtime.get("capacity") != requested_capacity
        or runtime.get("requested_capacity") != requested_capacity
    ):
        errors.append(
            f"{label}: CUDA cache capacity expected c{requested_capacity}, got "
            f"capacity={runtime.get('capacity')!r}/requested={runtime.get('requested_capacity')!r}"
        )
    if runtime.get("group_size_requested") != group_size:
        errors.append(f"{label}: grouped size telemetry mismatch")
    if runtime.get("grouped_active") is not (bool(group_size)):
        errors.append(f"{label}: grouped activation telemetry mismatch")
    fetch = runtime.get("fetch_v2")
    if not isinstance(fetch, dict):
        errors.append(f"{label}: fetch_v2 telemetry missing")
        fetch = {}

    metrics = {
        "steady_tps": _finite(parsed.get("steady_tps"), positive=True),
        "physical_read_bytes_per_token": _finite(
            parsed.get("steady_physical_read_bytes_approx_per_token"), positive=True
        ),
        "logical_rchar_per_token": _finite(
            parsed.get("steady_logical_rchar_per_token"), positive=True
        ),
        "ttft_s": _finite(parsed.get("prefill_s"), positive=True),
        "total_inference_s": _finite(parsed.get("inference_s"), positive=True),
    }
    for field, value in metrics.items():
        if value is None:
            errors.append(f"{label}: required metric {field} missing")

    phase_raw = parsed.get("phase_seconds")
    phases = {}
    for phase in PHASES:
        value = _finite(
            phase_raw.get(phase) if isinstance(phase_raw, dict) else None,
            positive=True,
        )
        if value is None:
            errors.append(f"{label}: phase_seconds.{phase} missing")
        phases[phase] = value

    cache = {field: _finite(runtime.get(field)) for field in CACHE_FIELDS}
    hits = cache.get("hits")
    misses = cache.get("misses")
    cache["hit_rate"] = (
        hits / (hits + misses)
        if _finite(hits) is not None and _finite(misses) is not None and hits + misses > 0
        else None
    )
    grouped = {field: _finite(runtime.get(field)) for field in GROUPED_FIELDS}
    grouped["group_size"] = group_size
    grouped["active"] = bool(group_size)
    grouped["t1_coverage"] = _ratio(
        grouped.get("grouped_calls"), grouped.get("t1_fast_calls")
    )
    ring_metrics = {field: _finite(fetch.get(field)) for field in RING_FIELDS}
    ring_metrics["enabled"] = bool(ring)

    return {
        "run_id": label,
        "path": str(path),
        "config_name": name,
        "repetition": repetition,
        "group_size": group_size,
        "pread_ring": ring,
        "cuda_expert_cache_capacity": requested_capacity,
        "metrics": metrics,
        "phase_seconds": phases,
        "cache": cache,
        "grouped": grouped,
        "ring": ring_metrics,
    }


def _aggregate_runs(members: list[dict[str, Any]]) -> dict[str, Any]:
    metric_names = (
        "steady_tps",
        "physical_read_bytes_per_token",
        "logical_rchar_per_token",
        "ttft_s",
        "total_inference_s",
    )
    cache_fields = CACHE_FIELDS + ("hit_rate",)
    grouped_fields = GROUPED_FIELDS + ("t1_coverage",)
    return {
        "run_count": len(members),
        **{
            name: _distribution([
                run["metrics"][name]
                for run in members
                if _finite(run["metrics"].get(name)) is not None
            ])
            for name in metric_names
        },
        "phase_seconds": {
            phase: _distribution([
                run["phase_seconds"][phase]
                for run in members
                if _finite(run["phase_seconds"].get(phase)) is not None
            ])
            for phase in PHASES
        },
        "cache": {
            field: _distribution([
                run["cache"][field]
                for run in members
                if _finite(run["cache"].get(field)) is not None
            ])
            for field in cache_fields
        },
        "grouped": {
            "requested_group_size": members[0]["group_size"] if members else None,
            **{
                field: _distribution([
                    run["grouped"][field]
                    for run in members
                    if _finite(run["grouped"].get(field)) is not None
                ])
                for field in grouped_fields
            },
        },
        "ring": {
            "enabled": members[0]["pread_ring"] if members else None,
            **{
                field: _distribution([
                    run["ring"][field]
                    for run in members
                    if _finite(run["ring"].get(field)) is not None
                ])
                for field in RING_FIELDS
            },
        },
    }


def _paired_comparison(
    comparison_id: str,
    baseline_name: str,
    candidate_name: str,
    factor: str,
    cells: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Any]:
    pairs = []
    for repetition in range(1, REPETITIONS + 1):
        baseline = cells.get((baseline_name, repetition))
        candidate = cells.get((candidate_name, repetition))
        if baseline is None or candidate is None:
            continue
        pairs.append({
            "repetition": repetition,
            "baseline_run_id": baseline["run_id"],
            "candidate_run_id": candidate["run_id"],
            "tps_ratio": _ratio(
                candidate["metrics"]["steady_tps"], baseline["metrics"]["steady_tps"]
            ),
            "physical_read_ratio": _ratio(
                candidate["metrics"]["physical_read_bytes_per_token"],
                baseline["metrics"]["physical_read_bytes_per_token"],
            ),
            "logical_rchar_ratio": _ratio(
                candidate["metrics"]["logical_rchar_per_token"],
                baseline["metrics"]["logical_rchar_per_token"],
            ),
            "phase_ratios": {
                phase: _ratio(candidate["phase_seconds"][phase], baseline["phase_seconds"][phase])
                for phase in PHASES
            },
            "cache_deltas": {
                field: (
                    candidate["cache"][field] - baseline["cache"][field]
                    if _finite(candidate["cache"].get(field)) is not None
                    and _finite(baseline["cache"].get(field)) is not None
                    else None
                )
                for field in CACHE_FIELDS + ("hit_rate",)
            },
        })

    tps = _distribution([pair["tps_ratio"] for pair in pairs if pair["tps_ratio"] is not None])
    reads = _distribution([
        pair["physical_read_ratio"] for pair in pairs if pair["physical_read_ratio"] is not None
    ])
    logical = _distribution([
        pair["logical_rchar_ratio"] for pair in pairs if pair["logical_rchar_ratio"] is not None
    ])
    phase_ratios = {
        phase: _distribution([
            pair["phase_ratios"][phase]
            for pair in pairs
            if pair["phase_ratios"].get(phase) is not None
        ])
        for phase in PHASES
    }
    triggers = []
    if _finite(tps["median"]) is not None and tps["median"] >= 1.05:
        triggers.append("end_to_end_tps_gain_at_least_5_percent")
    if _finite(reads["median"]) is not None and reads["median"] <= 0.95:
        triggers.append("physical_read_bytes_per_token_reduction_at_least_5_percent")
    for phase in PHASES:
        median = phase_ratios[phase]["median"]
        if _finite(median) is not None and median <= 0.90:
            triggers.append(f"component_{phase}_reduction_at_least_10_percent")

    improved_phase = None
    improved_ratio = None
    for phase in PHASES:
        median = phase_ratios[phase]["median"]
        if _finite(median) is not None and median < 1.0 and (
            improved_ratio is None or median < improved_ratio
        ):
            improved_phase = phase
            improved_ratio = median
    observed_speedup = tps["median"]
    attributed_fraction = None
    theoretical_ceiling = None
    if (
        _finite(observed_speedup) is not None
        and observed_speedup > 1.0
        and improved_ratio is not None
        and 0.0 <= improved_ratio < 1.0
    ):
        attributed_fraction = (1.0 - 1.0 / observed_speedup) / (1.0 - improved_ratio)
        if not 0.0 < attributed_fraction < 1.0:
            attributed_fraction = None
        else:
            theoretical_ceiling = 1.0 / (1.0 - attributed_fraction)

    baseline_tps = [
        cells[(baseline_name, repetition)]["metrics"]["steady_tps"]
        for repetition in range(1, REPETITIONS + 1)
        if (baseline_name, repetition) in cells
    ]
    candidate_tps = [
        cells[(candidate_name, repetition)]["metrics"]["steady_tps"]
        for repetition in range(1, REPETITIONS + 1)
        if (candidate_name, repetition) in cells
    ]
    candidate_t1_coverage = _distribution([
        cells[(candidate_name, repetition)]["grouped"]["t1_coverage"]
        for repetition in range(1, REPETITIONS + 1)
        if (candidate_name, repetition) in cells
        and _finite(cells[(candidate_name, repetition)]["grouped"].get("t1_coverage"))
        is not None
    ])
    candidate_ring_jobs = _distribution([
        cells[(candidate_name, repetition)]["ring"]["pread_ring_jobs"]
        for repetition in range(1, REPETITIONS + 1)
        if (candidate_name, repetition) in cells
        and _finite(cells[(candidate_name, repetition)]["ring"].get("pread_ring_jobs"))
        is not None
    ])
    counterforces = [
        {"phase": phase, "median_ratio": phase_ratios[phase]["median"]}
        for phase in PHASES
        if _finite(phase_ratios[phase]["median"]) is not None
        and phase_ratios[phase]["median"] > 1.0
    ]
    counterforces.sort(key=lambda item: item["median_ratio"], reverse=True)
    return {
        "id": comparison_id,
        "factor": factor,
        "baseline": baseline_name,
        "candidate": candidate_name,
        "pair_count": len(pairs),
        "pairs": pairs,
        "tps_ratio": tps,
        "physical_read_ratio": reads,
        "logical_rchar_ratio": logical,
        "phase_ratios": phase_ratios,
        "three_paired_tps_improvements": len(pairs) == 3 and all(
            pair["tps_ratio"] is not None and pair["tps_ratio"] > 1.0 for pair in pairs
        ),
        "tps_ranges_nonoverlap": bool(baseline_tps and candidate_tps) and (
            min(candidate_tps) > max(baseline_tps)
        ),
        "high_gain": bool(triggers),
        "triggers": triggers,
        "coverage": {
            "scope": (
                "all local expert preads using the selected worker implementation"
                if factor == "pread_ring"
                else "decode-only eligible T=1 Top-16 routed MoE calls"
            ),
            "candidate_grouped_t1_coverage": candidate_t1_coverage,
            "candidate_ring_jobs": candidate_ring_jobs,
        },
        "counterforces": counterforces,
        "amdahl": {
            "attributed_stage": improved_phase,
            "stage_ratio": improved_ratio,
            "observed_speedup": observed_speedup,
            "accelerated_fraction_estimate": attributed_fraction,
            "single_stage_theoretical_ceiling": theoretical_ceiling,
            "caveat": "Phase timers overlap; attribution is an estimate, not additive wall time.",
        },
    }


def build_report(campaign_dir: Path, verification_path: Path) -> dict[str, Any]:
    errors: list[str] = []
    try:
        verification = _load_object(verification_path)
    except Exception as exc:
        verification = {}
        errors.append(f"verification unavailable: {type(exc).__name__}: {exc}")
    if verification.get("schema") != VERIFICATION_SCHEMA:
        errors.append(
            f"verification schema expected {VERIFICATION_SCHEMA!r}, got {verification.get('schema')!r}"
        )
    if verification.get("valid") is not True:
        errors.append("expert pipeline verifier did not accept campaign")
    if verification.get("validated_runs") != len(MATRIX) * REPETITIONS:
        errors.append("verification did not validate all 18 runs")

    result_paths = sorted(campaign_dir.glob("run-*/result.json"))
    if len(result_paths) != len(MATRIX) * REPETITIONS:
        errors.append(f"expected 18 result files, found {len(result_paths)}")
    runs = []
    for path in result_paths:
        try:
            runs.append(_extract_run(path, errors))
        except Exception as exc:
            errors.append(f"{path}: extraction failed: {type(exc).__name__}: {exc}")
    cells: dict[tuple[str, int], dict[str, Any]] = {}
    for run in runs:
        key = (run.get("config_name"), run.get("repetition"))
        if key in cells:
            errors.append(f"duplicate config/repetition cell: {key!r}")
        cells[key] = run
    for name in MATRIX:
        for repetition in range(1, REPETITIONS + 1):
            if (name, repetition) not in cells:
                errors.append(f"missing cell: {name} repetition {repetition}")

    cache_capacities = {
        run.get("cuda_expert_cache_capacity")
        for run in runs
        if type(run.get("cuda_expert_cache_capacity")) is int
    }
    if len(cache_capacities) != 1:
        errors.append(
            "campaign must use one CUDA expert-cache capacity, got "
            f"{sorted(cache_capacities)!r}"
        )
    cuda_expert_cache_capacity = next(iter(cache_capacities), None)

    configs = {
        name: _aggregate_runs([run for run in runs if run.get("config_name") == name])
        for name in MATRIX
    }
    comparisons = {
        comparison_id: _paired_comparison(
            comparison_id, baseline, candidate, factor, cells
        )
        for comparison_id, (baseline, candidate, factor) in COMPARISON_SPECS.items()
    }
    high_gain = [
        comparison_id
        for comparison_id, comparison in comparisons.items()
        if comparison["high_gain"]
    ]
    next_pocs = []
    if high_gain:
        next_pocs = [
            {
                "name": "timestamped-overlap-proof",
                "change": (
                    "Keep the strongest group/ring cell fixed; add Nsight Systems or "
                    "explicit read/H2D/kernel timestamps only."
                ),
                "expected": "Attribute the gain and prove or refute actual overlap.",
                "stop": "Stop if timestamps show no overlap or tracing changes TPS by >=5%.",
            },
            {
                "name": "two-stage-upload-stream",
                "change": (
                    "Keep winning group/ring fixed; change only stage slots 1->2, then "
                    "separately upload stream 0->1 with CUDA event telemetry."
                ),
                "expected": "Remove synchronous H2D serialization without changing exact output.",
                "stop": "Stop on fallback, swap, output change, or repeated TPS gain <5%.",
            },
            {
                "name": "long-service-reuse",
                "change": "Repeat winner versus control in one long-lived exact service.",
                "expected": "Separate cross-request cache reuse from fresh-child scheduling gain.",
                "stop": "Stop if second/steady requests do not repeat >=5% gain or read reduction.",
            },
        ]

    return {
        "schema": SCHEMA,
        "campaign_dir": str(campaign_dir.resolve()),
        "verification_path": str(verification_path.resolve()),
        "valid": not errors,
        "matrix": {
            "shape": "3x2",
            "group_sizes": [0, 4, 8],
            "pread_ring": [0, 1],
            "repetitions": REPETITIONS,
            "spine_preload_depth": 2,
            "fixed_stage_slots": 1,
            "fixed_upload_stream": 0,
            "cuda_expert_cache_capacity": cuda_expert_cache_capacity,
        },
        "methodology": {
            "physical_read_counter": "/proc/<pid>/io read_bytes",
            "physical_read_semantics": "physical-read approximation, not exact device traffic",
            "logical_read_counter": "/proc/<pid>/io rchar",
            "logical_read_semantics": "logical read-like syscall bytes; never physical disk bytes",
        },
        "overlap_timeline": {
            "proven": False,
            "reason": (
                "full read-H2D-compute overlap is not proven: this round changes eager "
                "grouped reads and the pread worker ring while fixing one staging slot "
                "and synchronous H2D; cumulative counters contain no GPU timeline"
            ),
        },
        "runs": runs,
        "configs": configs,
        "comparisons": comparisons,
        "amplification": {
            "triggered": bool(high_gain),
            "high_gain_comparisons": high_gain,
            "trigger_rule": (
                "TPS ratio >=1.05, physical-read ratio <=0.95, or component ratio <=0.90"
            ),
            "next_single_variable_pocs": next_pocs,
        },
        "errors": errors,
    }


def _fmt(value: Any, digits: int = 6) -> str:
    return f"{value:.{digits}f}" if _finite(value) is not None else "unavailable"


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# ROUND_SUMMARY — Exact expert read-pipeline 3×2 fair matrix",
        "",
        f"Status: **{'valid' if report['valid'] else 'INVALID'}**.",
        "",
        "## Contract",
        "",
        "Group size `0/4/8` × `K3_PREAD_RING=0/1`, rotate ×3, fixed spine "
        f"preload depth2, exact token/text oracle, CUDA c{_at(report, 'matrix', 'cuda_expert_cache_capacity')}, all 896 routed and "
        "2 shared experts, Top-16, FP32 activation/accumulation.",
        "",
        "`read_bytes` is a physical-read approximation. `rchar` is logical I/O only.",
        "",
        "**full read-H2D-compute overlap is not proven.** One staging slot and "
        "synchronous H2D remain fixed; cumulative counters provide no GPU timeline.",
        "",
        "## Config results",
        "",
        "| config | TPS | read_bytes/token | rchar/token | hit rate | grouped calls | ring jobs |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in MATRIX:
        config = report["configs"][name]
        lines.append(
            f"| {name} | {_fmt(_at(config, 'steady_tps', 'median'))} | "
            f"{_fmt(_at(config, 'physical_read_bytes_per_token', 'median'), 1)} | "
            f"{_fmt(_at(config, 'logical_rchar_per_token', 'median'), 1)} | "
            f"{_fmt(_at(config, 'cache', 'hit_rate', 'median'))} | "
            f"{_fmt(_at(config, 'grouped', 'grouped_calls', 'median'), 1)} | "
            f"{_fmt(_at(config, 'ring', 'pread_ring_jobs', 'median'), 1)} |"
        )

    lines.extend([
        "",
        "## Paired comparisons",
        "",
        "| comparison | factor | candidate/baseline TPS | physical read | rchar | high gain |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for comparison_id in COMPARISON_SPECS:
        comparison = report["comparisons"][comparison_id]
        lines.append(
            f"| {comparison_id} | {comparison['factor']} | "
            f"{_fmt(_at(comparison, 'tps_ratio', 'median'))}× | "
            f"{_fmt(_at(comparison, 'physical_read_ratio', 'median'))}× | "
            f"{_fmt(_at(comparison, 'logical_rchar_ratio', 'median'))}× | "
            f"{'yes' if comparison['high_gain'] else 'no'} |"
        )

    lines.extend([
        "",
        "## Phase medians",
        "",
        "| config | compute | expert_fetch | moe_kernel | preload_wait | resident_io |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name in MATRIX:
        config = report["configs"][name]
        values = " | ".join(
            _fmt(_at(config, "phase_seconds", phase, "median"), 3)
            for phase in PHASES
        )
        lines.append(f"| {name} | {values} |")

    amplification = report["amplification"]
    lines.extend([
        "",
        "## AMPLIFICATION",
        "",
        f"Trigger: **{'active' if amplification['triggered'] else 'inactive'}**. "
        f"High-gain comparisons: {', '.join(amplification['high_gain_comparisons']) or 'none'}.",
        "",
    ])
    for comparison_id in amplification["high_gain_comparisons"]:
        comparison = report["comparisons"][comparison_id]
        amdahl = comparison["amdahl"]
        coverage = comparison["coverage"]
        counterforces = comparison["counterforces"]
        counterforce_text = ", ".join(
            f"{item['phase']}={_fmt(item['median_ratio'])}x"
            for item in counterforces
        ) or "none measured"
        lines.append(
            f"- `{comparison_id}`: observed {_fmt(amdahl['observed_speedup'])}×; "
            f"fastest attributed stage `{amdahl['attributed_stage']}` ratio "
            f"{_fmt(amdahl['stage_ratio'])}×; estimated affected baseline fraction "
            f"{_fmt(amdahl['accelerated_fraction_estimate'])}; single-stage ceiling "
            f"{_fmt(amdahl['single_stage_theoretical_ceiling'])}×. Coverage: "
            f"{coverage['scope']}; grouped T1 coverage median "
            f"{_fmt(_at(coverage, 'candidate_grouped_t1_coverage', 'median'))}. "
            f"Counterforces: {counterforce_text}. "
            "Phase timers overlap."
        )
    if amplification["next_single_variable_pocs"]:
        lines.extend(["", "Next single-variable PoCs:", ""])
        for index, poc in enumerate(amplification["next_single_variable_pocs"], start=1):
            lines.append(
                f"{index}. **{poc['name']}** — {poc['change']} Expected: {poc['expected']} "
                f"Stop: {poc['stop']}"
            )
    else:
        lines.append("No >=5%/component trigger. Record result; do not expand this path.")

    lines.extend([
        "",
        "Resource reinvestment: this read-scheduling matrix does not release model "
        "memory. Do not enlarge expert/spine cache from this result; separately prove "
        "memory savings before any cache reallocation.",
    ])

    if report["errors"]:
        lines.extend(["", "## Errors", ""])
        lines.extend(f"- {error}" for error in report["errors"])
    lines.append("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign_dir", type=Path)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = build_report(args.campaign_dir.resolve(), args.verification.resolve())
    _atomic_write(args.output, json.dumps(report, indent=2, sort_keys=True) + "\n")
    _atomic_write(args.summary, render_markdown(report))
    if not report["valid"]:
        for error in report["errors"]:
            print(error, file=os.sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
