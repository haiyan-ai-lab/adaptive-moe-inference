#!/usr/bin/env python3
"""Offline aggregation for Deltafin ``bench.py`` campaign results.

Reads only ``run-*/result.json`` files. Invalid runs remain visible but never
contribute to performance statistics or paired comparisons. ``read_bytes`` is
reported as a physical-read approximation; ``rchar`` remains a separate
logical-read counter.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
from datetime import datetime, timezone
from typing import Any, Iterable


SCHEMA = "deltafin.bench_campaign_summary.v1"
CSV_PHASE_NAMES = (
    "compute",
    "expert_fetch",
    "moe_kernel",
    "preload_wait",
    "resident_io",
)
CSV_FIELDNAMES = (
    "baseline",
    "candidate",
    "repetition",
    "baseline_run_id",
    "candidate_run_id",
    "tps_ratio",
    "physical_read_ratio",
    "compute_ratio",
    "expert_fetch_ratio",
    "moe_kernel_ratio",
    "preload_wait_ratio",
    "resident_io_ratio",
    "cuda_allocated_delta_bytes",
    "cuda_reserved_delta_bytes",
)
EXACT_CONFIG_SUMMARY_FIELDS = (
    "schema",
    "model_repository",
    "model_revision",
    "model_config_sha256",
    "model_inventory_sha256",
    "device_type",
    "dtype",
    "spine",
    "approx",
    "moe_backend",
    "moe_top_k",
    "num_routed_experts",
    "num_shared_experts",
)
METRIC_PATHS = {
    "steady_tps": ("parsed", "steady_tps"),
    "steady_s_per_token": ("parsed", "steady_s_per_token"),
    # The runner samples the first output token at the end of prefill, so its
    # measured prefill duration is also time-to-first-token for this campaign.
    "ttft_s": ("parsed", "prefill_s"),
    "prefill_s": ("parsed", "prefill_s"),
    "total_inference_s": ("parsed", "inference_s"),
    "physical_read_bytes_approx_per_token": (
        "parsed",
        "steady_physical_read_bytes_approx_per_token",
    ),
    "logical_rchar_per_token": (
        "parsed",
        "steady_logical_rchar_per_token",
    ),
    "vm_swap_bytes": ("parsed", "process_vm_swap_bytes"),
    "vm_swap_peak_observed_bytes": (
        "parsed",
        "process_vm_swap_peak_observed_bytes",
    ),
    "system_swap_free_bytes": ("parsed", "system_swap_free_bytes"),
    "system_swap_free_change_bytes": (
        "parsed",
        "runtime_io_run_delta",
        "system_memory",
        "swap_free_bytes",
        "change",
    ),
    "system_mem_available_bytes": ("parsed", "system_mem_available_bytes"),
    "system_mem_available_min_observed_bytes": (
        "parsed",
        "system_mem_available_min_observed_bytes",
    ),
    "system_swap_free_min_observed_bytes": (
        "parsed",
        "system_swap_free_min_observed_bytes",
    ),
    "cuda_capacity": ("parsed", "cuda_moe_decode_end", "capacity"),
    "cuda_expert_cache_capacity_bytes": (
        "parsed",
        "cuda_moe_decode_end",
        "expert_cache_capacity_bytes",
    ),
    "cuda_calls": ("parsed", "cuda_moe_decode_end", "calls"),
    "cuda_routes": ("parsed", "cuda_moe_decode_end", "routes"),
    "cuda_hits": ("parsed", "cuda_moe_decode_end", "hits"),
    "cuda_misses": ("parsed", "cuda_moe_decode_end", "misses"),
    "cuda_uploads": ("parsed", "cuda_moe_decode_end", "uploads"),
    "cuda_evictions": ("parsed", "cuda_moe_decode_end", "evictions"),
    "cuda_max_memory_allocated_bytes": (
        "parsed",
        "cuda_moe_decode_end",
        "max_memory_allocated",
    ),
    "cuda_max_memory_reserved_bytes": (
        "parsed",
        "cuda_moe_decode_end",
        "max_memory_reserved",
    ),
    "cuda_direct_fallbacks": (
        "parsed",
        "cuda_moe_decode_end",
        "direct_fallbacks",
    ),
}


def _nested(document: Any, path: tuple[str, ...]) -> Any:
    value = document
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value


def _finite_number(value: Any) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return value


def distribution(values: Iterable[float | int]) -> dict[str, Any]:
    """Return deterministic descriptive statistics for finite numbers."""
    clean = [float(value) for value in values if _finite_number(value) is not None]
    if not clean:
        return {
            "count": 0,
            "median": None,
            "mad": None,
            "min": None,
            "max": None,
            "cv": None,
        }
    median = statistics.median(clean)
    mad = statistics.median(abs(value - median) for value in clean)
    mean = statistics.fmean(clean)
    if mean == 0.0:
        cv = 0.0 if all(value == 0.0 for value in clean) else None
    else:
        cv = statistics.pstdev(clean) / abs(mean)
    return {
        "count": len(clean),
        "median": median,
        "mad": mad,
        "min": min(clean),
        "max": max(clean),
        "cv": cv,
    }


def _fallback_reason(document: dict[str, Any]) -> str | None:
    cuda = _nested(document, ("parsed", "cuda_moe_decode_end"))
    if not isinstance(cuda, dict):
        return "missing cuda_moe_decode_end telemetry"
    if cuda.get("active") is not True:
        return str(cuda.get("reason") or "CUDA MoE inactive")
    if cuda.get("selected_backend") != "cuda":
        return str(
            cuda.get("reason")
            or f"selected backend is {cuda.get('selected_backend')!r}"
        )
    return None


def _direct_pread_requested(document: dict[str, Any]) -> bool | None:
    environment = document.get("environment_delta")
    if isinstance(environment, dict) and "K3_CUDA_DIRECT_PREAD" in environment:
        return str(environment["K3_CUDA_DIRECT_PREAD"]) == "1"
    config_spec = document.get("config_spec")
    if isinstance(config_spec, str):
        for assignment in config_spec.split():
            if assignment.startswith("K3_CUDA_DIRECT_PREAD="):
                return assignment.split("=", 1)[1] == "1"
    return None


def _phase_seconds(document: dict[str, Any]) -> dict[str, float | int]:
    raw = _nested(document, ("parsed", "phase_seconds"))
    if not isinstance(raw, dict):
        return {}
    phases: dict[str, float | int] = {}
    for name, raw_value in sorted(raw.items()):
        value = _finite_number(raw_value)
        if value is not None:
            phases[str(name)] = value
    return phases


def _raw_counter(value: Any) -> int | None:
    if type(value) is not int or value < 0:
        return None
    return value


def _string_map(value: Any) -> dict[str, str] | None:
    if not isinstance(value, dict):
        return None
    if not all(
        isinstance(key, str) and isinstance(item, str)
        for key, item in value.items()
    ):
        return None
    return dict(sorted(value.items()))


def _amplification_evidence(document: dict[str, Any]) -> dict[str, Any]:
    runtime_stats = _nested(
        document, ("parsed", "runner_runtime", "spec", "stats")
    )
    runtime_stats = runtime_stats if isinstance(runtime_stats, dict) else {}
    exact_config = _nested(
        document, ("parsed", "runner_config", "spec_exactness_config")
    )
    exact_config_summary = None
    if isinstance(exact_config, dict):
        exact_config_summary = {
            name: exact_config[name]
            for name in EXACT_CONFIG_SUMMARY_FIELDS
            if name in exact_config
        } or None
    effective_environment = _string_map(
        document.get("effective_performance_environment")
    )
    expected_ids = document.get("expected_completion_token_ids")
    if not (
        isinstance(expected_ids, list)
        and all(type(token_id) is int for token_id in expected_ids)
    ):
        expected_ids = None
    expected_text = document.get("expected_completion_text")
    if not isinstance(expected_text, str):
        expected_text = None
    output_match = document.get("output_match")
    if not isinstance(output_match, bool):
        output_match = None
    config_spec = document.get("config_spec")
    if not isinstance(config_spec, str):
        config_spec = None
    return {
        "spec_accepted": _raw_counter(runtime_stats.get("accepted")),
        "spec_passes": _raw_counter(runtime_stats.get("passes")),
        "output_match": output_match,
        "expected_completion_token_ids": expected_ids,
        "expected_completion_text": expected_text,
        "config_spec": config_spec,
        "effective_performance_environment": effective_environment,
        "resource_gates": (
            {
                key: value
                for key, value in effective_environment.items()
                if key.startswith("K3_REQUIRE_")
            }
            if effective_environment is not None
            else None
        ),
        "exact_config": exact_config_summary,
    }


def _invalid_record(path: Path, reason: str) -> dict[str, Any]:
    return {
        "run_id": path.parent.name,
        "path": str(path),
        "run_number": None,
        "repetition": None,
        "config_name": "<unreadable>",
        "valid": False,
        "invalid_reasons": [reason],
        "metrics": {name: None for name in METRIC_PATHS},
        "phase_seconds": {},
        "amplification_evidence": {
            "spec_accepted": None,
            "spec_passes": None,
            "output_match": None,
            "expected_completion_token_ids": None,
            "expected_completion_text": None,
            "config_spec": None,
            "effective_performance_environment": None,
            "resource_gates": None,
            "exact_config": None,
        },
        "cuda": {
            "active": None,
            "requested_backend": None,
            "selected_backend": None,
            "backend_fallback": None,
            "backend_fallback_reason": "missing CUDA telemetry",
            "direct_fallbacks": None,
            "direct_last_fallback_reason": None,
            "direct_pread_requested": None,
            "strict_direct_fallback": None,
        },
    }


def load_run(path: Path, campaign_dir: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            document = json.load(stream)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        record = _invalid_record(path, f"cannot read result.json: {error}")
        try:
            record["path"] = str(path.relative_to(campaign_dir))
        except ValueError:
            pass
        return record

    config_name = document.get("config_name")
    if not isinstance(config_name, str) or not config_name:
        config_name = "<missing-config>"
    declared_valid = document.get("valid") is True
    raw_errors = document.get("errors")
    errors = [str(item) for item in raw_errors] if isinstance(raw_errors, list) else []
    if not declared_valid and not errors:
        errors = ["result marked invalid without an error reason"]

    metrics = {
        name: _finite_number(_nested(document, metric_path))
        for name, metric_path in METRIC_PATHS.items()
    }
    cuda = _nested(document, ("parsed", "cuda_moe_decode_end"))
    cuda = cuda if isinstance(cuda, dict) else {}
    backend_fallback_reason = _fallback_reason(document)
    direct_pread_requested = _direct_pread_requested(document)
    direct_fallbacks = metrics["cuda_direct_fallbacks"]
    record = {
        "run_id": path.parent.name,
        "path": str(path.relative_to(campaign_dir)),
        "run_number": _finite_number(document.get("run_number")),
        "repetition": _finite_number(document.get("repetition")),
        "config_name": config_name,
        "valid": declared_valid,
        "invalid_reasons": errors,
        "metrics": metrics,
        "phase_seconds": _phase_seconds(document),
        "amplification_evidence": _amplification_evidence(document),
        "cuda": {
            "active": (
                cuda.get("active")
                if isinstance(cuda.get("active"), bool)
                else None
            ),
            "requested_backend": cuda.get("requested_backend"),
            "selected_backend": cuda.get("selected_backend"),
            "backend_fallback": backend_fallback_reason is not None,
            "backend_fallback_reason": backend_fallback_reason,
            # Disabled-path telemetry can count calls as direct_fallbacks. It is
            # descriptive only and is never treated as a strict fallback.
            "direct_fallbacks": direct_fallbacks,
            "direct_last_fallback_reason": cuda.get("direct_last_fallback_reason"),
            "direct_pread_requested": direct_pread_requested,
            "strict_direct_fallback": (
                direct_fallbacks > 0
                if direct_pread_requested is True and direct_fallbacks is not None
                else False if direct_pread_requested is False else None
            ),
        },
    }
    return record


def _sort_key(run: dict[str, Any]) -> tuple[Any, ...]:
    number = run.get("run_number")
    return (number is None, number if number is not None else math.inf, run["run_id"])


def _config_summary(config_runs: list[dict[str, Any]]) -> dict[str, Any]:
    valid_runs = [run for run in config_runs if run["valid"]]
    invalid_runs = [run for run in config_runs if not run["valid"]]
    metrics = {
        name: distribution(
            run["metrics"][name]
            for run in valid_runs
            if run["metrics"][name] is not None
        )
        for name in METRIC_PATHS
    }
    backend_fallback_values = [
        1 if run["cuda"]["backend_fallback"] else 0
        for run in valid_runs
        if run["cuda"]["backend_fallback"] is not None
    ]
    metrics["cuda_backend_fallback"] = distribution(backend_fallback_values)
    strict_direct_fallback_values = [
        1 if run["cuda"]["strict_direct_fallback"] else 0
        for run in valid_runs
        if run["cuda"]["strict_direct_fallback"] is not None
        and run["cuda"]["direct_pread_requested"] is True
    ]
    metrics["cuda_strict_direct_fallback"] = distribution(
        strict_direct_fallback_values
    )
    phase_names = sorted(
        {name for run in valid_runs for name in run["phase_seconds"]}
    )
    return {
        "run_count": len(config_runs),
        "valid_count": len(valid_runs),
        "invalid_count": len(invalid_runs),
        "invalid_runs": [
            {
                "run_id": run["run_id"],
                "repetition": run["repetition"],
                "reasons": run["invalid_reasons"],
            }
            for run in invalid_runs
        ],
        "metrics": metrics,
        "phase_seconds": {
            name: distribution(
                run["phase_seconds"][name]
                for run in valid_runs
                if name in run["phase_seconds"]
            )
            for name in phase_names
        },
    }


def _paired_comparisons(
    runs: list[dict[str, Any]], baseline_name: str
) -> dict[str, Any]:
    baseline_by_rep: dict[Any, list[dict[str, Any]]] = {}
    candidate_names = sorted(
        {run["config_name"] for run in runs if run["config_name"] != baseline_name}
    )
    for run in runs:
        if run["config_name"] == baseline_name:
            baseline_by_rep.setdefault(run["repetition"], []).append(run)

    comparisons: dict[str, Any] = {}
    for candidate_name in candidate_names:
        candidate_by_rep: dict[Any, list[dict[str, Any]]] = {}
        for run in runs:
            if run["config_name"] == candidate_name:
                candidate_by_rep.setdefault(run["repetition"], []).append(run)
        repetitions = sorted(
            set(baseline_by_rep) | set(candidate_by_rep),
            key=lambda value: (value is None, value if value is not None else math.inf),
        )
        pairs = []
        excluded = []
        for repetition in repetitions:
            baseline_runs = baseline_by_rep.get(repetition, [])
            candidate_runs = candidate_by_rep.get(repetition, [])
            if len(baseline_runs) != 1 or len(candidate_runs) != 1:
                excluded.append(
                    {
                        "repetition": repetition,
                        "reason": (
                            "requires exactly one baseline and one candidate run; "
                            f"found baseline={len(baseline_runs)}, "
                            f"candidate={len(candidate_runs)}"
                        ),
                    }
                )
                continue
            baseline = baseline_runs[0]
            candidate = candidate_runs[0]
            if not baseline["valid"] or not candidate["valid"]:
                excluded.append(
                    {
                        "repetition": repetition,
                        "reason": "invalid run",
                        "baseline_valid": baseline["valid"],
                        "candidate_valid": candidate["valid"],
                        "baseline_reasons": baseline["invalid_reasons"],
                        "candidate_reasons": candidate["invalid_reasons"],
                    }
                )
                continue
            tps_base = baseline["metrics"]["steady_tps"]
            tps_candidate = candidate["metrics"]["steady_tps"]
            read_base = baseline["metrics"]["physical_read_bytes_approx_per_token"]
            read_candidate = candidate["metrics"][
                "physical_read_bytes_approx_per_token"
            ]
            missing = []
            if tps_base in (None, 0) or tps_candidate is None:
                missing.append("steady_tps")
            if read_base in (None, 0) or read_candidate is None:
                missing.append("physical_read_bytes_approx_per_token")
            if missing:
                excluded.append(
                    {
                        "repetition": repetition,
                        "reason": "missing or zero paired metric",
                        "metrics": missing,
                    }
                )
                continue
            phase_ratios = {
                name: candidate["phase_seconds"][name]
                / baseline["phase_seconds"][name]
                for name in sorted(
                    set(baseline["phase_seconds"])
                    & set(candidate["phase_seconds"])
                )
                if baseline["phase_seconds"][name] > 0
                and candidate["phase_seconds"][name] >= 0
            }
            allocated_base = baseline["metrics"][
                "cuda_max_memory_allocated_bytes"
            ]
            allocated_candidate = candidate["metrics"][
                "cuda_max_memory_allocated_bytes"
            ]
            reserved_base = baseline["metrics"][
                "cuda_max_memory_reserved_bytes"
            ]
            reserved_candidate = candidate["metrics"][
                "cuda_max_memory_reserved_bytes"
            ]
            pairs.append(
                {
                    "repetition": repetition,
                    "baseline_run_id": baseline["run_id"],
                    "candidate_run_id": candidate["run_id"],
                    "tps_ratio": tps_candidate / tps_base,
                    "physical_read_ratio": read_candidate / read_base,
                    "phase_ratios": phase_ratios,
                    "cuda_max_memory_allocated_delta_bytes": (
                        allocated_candidate - allocated_base
                        if allocated_base is not None
                        and allocated_candidate is not None
                        else None
                    ),
                    "cuda_max_memory_reserved_delta_bytes": (
                        reserved_candidate - reserved_base
                        if reserved_base is not None
                        and reserved_candidate is not None
                        else None
                    ),
                }
            )
        phase_names = sorted(
            {name for pair in pairs for name in pair["phase_ratios"]}
        )
        comparisons[candidate_name] = {
            "baseline": baseline_name,
            "pair_count": len(pairs),
            "pairs": pairs,
            "excluded": excluded,
            "tps_ratio": distribution(pair["tps_ratio"] for pair in pairs),
            "physical_read_ratio": distribution(
                pair["physical_read_ratio"] for pair in pairs
            ),
            "phase_ratios": {
                name: distribution(
                    pair["phase_ratios"][name]
                    for pair in pairs
                    if name in pair["phase_ratios"]
                )
                for name in phase_names
            },
            "cuda_max_memory_allocated_delta_bytes": distribution(
                pair["cuda_max_memory_allocated_delta_bytes"]
                for pair in pairs
                if pair["cuda_max_memory_allocated_delta_bytes"] is not None
            ),
            "cuda_max_memory_reserved_delta_bytes": distribution(
                pair["cuda_max_memory_reserved_delta_bytes"]
                for pair in pairs
                if pair["cuda_max_memory_reserved_delta_bytes"] is not None
            ),
        }
    return comparisons


def _counter_total(
    valid_candidate_runs: list[dict[str, Any]], evidence_key: str, label: str
) -> tuple[int | None, str | None]:
    if not valid_candidate_runs:
        return None, "no valid candidate raw runs"
    missing = [
        run["run_id"]
        for run in valid_candidate_runs
        if run["amplification_evidence"][evidence_key] is None
    ]
    if missing:
        return (
            None,
            f"{label} missing from valid candidate raw runs: "
            f"{', '.join(missing)}",
        )
    return (
        sum(
            run["amplification_evidence"][evidence_key]
            for run in valid_candidate_runs
        ),
        None,
    )


def _metric_amplification_input(
    configs: dict[str, Any],
    comparison: dict[str, Any],
    baseline_name: str,
    candidate_name: str,
    metric_name: str,
    source: str,
) -> dict[str, Any]:
    baseline_stats = (
        configs.get(baseline_name, {}).get("metrics", {}).get(metric_name)
    )
    candidate_stats = (
        configs.get(candidate_name, {}).get("metrics", {}).get(metric_name)
    )
    paired_stats = comparison[
        "tps_ratio" if metric_name == "steady_tps" else "physical_read_ratio"
    ]
    missing = []
    if not baseline_stats or baseline_stats["count"] == 0:
        baseline_stats = None
        missing.append("baseline raw metric")
    if not candidate_stats or candidate_stats["count"] == 0:
        candidate_stats = None
        missing.append("candidate raw metric")
    if paired_stats["count"] == 0:
        paired_stats = None
        missing.append("valid paired metric")
    return {
        "source": source,
        "baseline": baseline_stats,
        "candidate": candidate_stats,
        "paired_ratio": paired_stats,
        "reason": f"missing {', '.join(missing)}" if missing else None,
    }


def _paired_records(
    runs_by_id: dict[str, dict[str, Any]], comparison: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[str]]:
    records = []
    missing = []
    for pair in comparison["pairs"]:
        for key in ("baseline_run_id", "candidate_run_id"):
            run_id = pair[key]
            run = runs_by_id.get(run_id)
            if run is None:
                missing.append(run_id)
            else:
                records.append(run)
    return records, missing


def _paired_evidence_summary(
    paired_runs: list[dict[str, Any]],
    missing_paired_run_ids: list[str],
    evidence_key: str,
    label: str,
) -> dict[str, Any]:
    if missing_paired_run_ids:
        return {
            "value": None,
            "reason": (
                f"paired run records missing for {label}: "
                f"{', '.join(missing_paired_run_ids)}"
            ),
        }
    if not paired_runs:
        return {"value": None, "reason": f"no valid pairs for {label}"}
    missing = [
        run["run_id"]
        for run in paired_runs
        if run["amplification_evidence"][evidence_key] is None
    ]
    if missing:
        return {
            "value": None,
            "reason": f"{label} missing from paired runs: {', '.join(missing)}",
        }
    return {
        "value": [
            {
                "run_id": run["run_id"],
                "config_name": run["config_name"],
                evidence_key: run["amplification_evidence"][evidence_key],
            }
            for run in paired_runs
        ],
        "reason": None,
    }


def _oracle_summary(
    paired_runs: list[dict[str, Any]], missing_paired_run_ids: list[str]
) -> dict[str, Any]:
    if missing_paired_run_ids:
        return {
            "value": None,
            "reason": (
                "paired run records missing for oracle summary: "
                + ", ".join(missing_paired_run_ids)
            ),
        }
    if not paired_runs:
        return {"value": None, "reason": "no valid pairs for oracle summary"}
    missing = [
        run["run_id"]
        for run in paired_runs
        if run["amplification_evidence"]["expected_completion_token_ids"]
        is None
        and run["amplification_evidence"]["expected_completion_text"] is None
    ]
    if missing:
        return {
            "value": None,
            "reason": (
                "exact oracle missing from paired runs: " + ", ".join(missing)
            ),
        }
    return {
        "value": [
            {
                "run_id": run["run_id"],
                "config_name": run["config_name"],
                "expected_completion_token_ids": run[
                    "amplification_evidence"
                ]["expected_completion_token_ids"],
                "expected_completion_text": run["amplification_evidence"][
                    "expected_completion_text"
                ],
            }
            for run in paired_runs
        ],
        "reason": None,
    }


def _amplification_inputs(
    runs: list[dict[str, Any]],
    configs: dict[str, Any],
    comparisons: dict[str, Any],
    baseline_name: str,
) -> dict[str, Any]:
    runs_by_id = {run["run_id"]: run for run in runs}
    inputs = {}
    for candidate_name, comparison in comparisons.items():
        candidate_runs = [
            run for run in runs if run["config_name"] == candidate_name
        ]
        baseline_runs = [
            run for run in runs if run["config_name"] == baseline_name
        ]
        valid_candidate_runs = [run for run in candidate_runs if run["valid"]]
        accepted_total, accepted_reason = _counter_total(
            valid_candidate_runs, "spec_accepted", "spec accepted"
        )
        passes_total, passes_reason = _counter_total(
            valid_candidate_runs, "spec_passes", "spec passes"
        )
        paired_runs, missing_paired_run_ids = _paired_records(
            runs_by_id, comparison
        )

        output_match_missing = [
            run["run_id"]
            for run in paired_runs
            if run["amplification_evidence"]["output_match"] is None
        ]
        if missing_paired_run_ids:
            exact_oracle_all_match = None
            exact_oracle_reason = (
                "paired run records missing: "
                + ", ".join(missing_paired_run_ids)
            )
        elif not paired_runs:
            exact_oracle_all_match = None
            exact_oracle_reason = "no valid pairs for exact-oracle comparison"
        elif output_match_missing:
            exact_oracle_all_match = None
            exact_oracle_reason = (
                "output_match missing from paired runs: "
                + ", ".join(output_match_missing)
            )
        else:
            exact_oracle_all_match = all(
                run["amplification_evidence"]["output_match"]
                for run in paired_runs
            )
            exact_oracle_reason = None

        pair_count = comparison["pair_count"]
        if pair_count:
            all_tps_pairs_beneficial = all(
                pair["tps_ratio"] > 1.0 for pair in comparison["pairs"]
            )
            all_tps_reason = None
        else:
            all_tps_pairs_beneficial = None
            all_tps_reason = "no valid TPS pairs"

        phase_names = tuple(
            dict.fromkeys(
                (*CSV_PHASE_NAMES, *comparison["phase_ratios"].keys())
            )
        )
        phase_ratios = {}
        phase_ratio_reasons = {}
        for name in phase_names:
            stats = comparison["phase_ratios"].get(name)
            if pair_count == 0:
                phase_ratios[name] = None
                phase_ratio_reasons[name] = "no valid pairs"
            elif stats is None or stats["count"] != pair_count:
                phase_ratios[name] = None
                available = stats["count"] if stats is not None else 0
                phase_ratio_reasons[name] = (
                    f"phase available for {available}/{pair_count} valid pairs"
                )
            else:
                phase_ratios[name] = stats
                phase_ratio_reasons[name] = None

        memory_delta_bytes = {}
        memory_delta_reasons = {}
        for name, comparison_key in (
            (
                "max_allocated",
                "cuda_max_memory_allocated_delta_bytes",
            ),
            (
                "max_reserved",
                "cuda_max_memory_reserved_delta_bytes",
            ),
        ):
            stats = comparison[comparison_key]
            if pair_count == 0:
                memory_delta_bytes[name] = None
                memory_delta_reasons[name] = "no valid pairs"
            elif stats["count"] != pair_count:
                memory_delta_bytes[name] = None
                memory_delta_reasons[name] = (
                    "memory telemetry available for "
                    f"{stats['count']}/{pair_count} valid pairs"
                )
            else:
                memory_delta_bytes[name] = stats
                memory_delta_reasons[name] = None

        scoped_runs = baseline_runs + candidate_runs
        resource_gate_failures = []
        for run in scoped_runs:
            gates = run["amplification_evidence"]["resource_gates"]
            if run["valid"] or not gates:
                continue
            resource_gate_failures.append(
                {
                    "run_id": run["run_id"],
                    "config_name": run["config_name"],
                    "repetition": run["repetition"],
                    "requested_resource_gates": gates,
                    "errors": run["invalid_reasons"],
                    "source": "result.json validation errors",
                }
            )

        inputs[candidate_name] = {
            "baseline": baseline_name,
            "candidate": candidate_name,
            "valid_pair_count": pair_count,
            "end_to_end_tps": _metric_amplification_input(
                configs,
                comparison,
                baseline_name,
                candidate_name,
                "steady_tps",
                "parsed.steady_tps (steady decode after warmup)",
            ),
            "physical_read_bytes_approx_per_token": _metric_amplification_input(
                configs,
                comparison,
                baseline_name,
                candidate_name,
                "physical_read_bytes_approx_per_token",
                "parsed.steady_physical_read_bytes_approx_per_token",
            ),
            "phase_ratios": phase_ratios,
            "phase_ratio_reasons": phase_ratio_reasons,
            "cuda_memory_delta_bytes": memory_delta_bytes,
            "cuda_memory_delta_reasons": memory_delta_reasons,
            "spec_totals": {
                "source": "valid candidate raw result.json runs",
                "valid_candidate_raw_run_count": len(valid_candidate_runs),
                "accepted_total": accepted_total,
                "accepted_total_reason": accepted_reason,
                "passes_total": passes_total,
                "passes_total_reason": passes_reason,
            },
            "exact_oracle_all_match": exact_oracle_all_match,
            "exact_oracle_all_match_reason": exact_oracle_reason,
            "all_tps_pairs_beneficial": all_tps_pairs_beneficial,
            "all_tps_pairs_beneficial_reason": all_tps_reason,
            "config_summary": _paired_evidence_summary(
                paired_runs,
                missing_paired_run_ids,
                "config_spec",
                "config spec",
            ),
            "exact_config_summary": _paired_evidence_summary(
                paired_runs,
                missing_paired_run_ids,
                "exact_config",
                "exactness config",
            ),
            "oracle_summary": _oracle_summary(
                paired_runs, missing_paired_run_ids
            ),
            "resource_gate_summary": _paired_evidence_summary(
                paired_runs,
                missing_paired_run_ids,
                "resource_gates",
                "resource gates",
            ),
            "resource_gate_failures": resource_gate_failures,
            "generalization_claim": None,
            "generalization_claim_reason": (
                "paired campaign evidence does not prove generalization "
                "beyond observed configs, repetitions, prompt, token count, "
                "model, runtime, and resource gates"
            ),
        }
    return inputs


def analyze_campaign(campaign_dir: Path, baseline: str | None = None) -> dict[str, Any]:
    campaign_dir = campaign_dir.resolve()
    paths = sorted(campaign_dir.glob("run-*/result.json"))
    runs = sorted((load_run(path, campaign_dir) for path in paths), key=_sort_key)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        grouped.setdefault(run["config_name"], []).append(run)
    configs = {
        name: _config_summary(grouped[name]) for name in sorted(grouped)
    }
    paired_comparisons = (
        _paired_comparisons(runs, baseline) if baseline is not None else {}
    )
    amplification_inputs = (
        _amplification_inputs(
            runs,
            configs,
            paired_comparisons,
            baseline,
        )
        if baseline is not None
        else {}
    )
    # Evidence retained during aggregation comes directly from raw results.
    # Keep existing normalized-run output compact and schema-compatible.
    for run in runs:
        run.pop("amplification_evidence", None)
    return {
        "schema": SCHEMA,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "campaign_dir": str(campaign_dir),
        "baseline": baseline,
        "run_count": len(runs),
        "valid_count": sum(1 for run in runs if run["valid"]),
        "invalid_count": sum(1 for run in runs if not run["valid"]),
        "runs": runs,
        "configs": configs,
        "paired_comparisons": paired_comparisons,
        "amplification_inputs": amplification_inputs,
    }


def _format_number(value: Any, digits: int = 6) -> str:
    return "-" if value is None else f"{value:.{digits}g}"


def render_table(summary: dict[str, Any]) -> str:
    headers = (
        "config",
        "valid",
        "invalid",
        "TPS median",
        "TPS MAD",
        "read B/tok",
        "paired TPS",
    )
    rows = []
    paired = summary["paired_comparisons"]
    for name, config in summary["configs"].items():
        metrics = config["metrics"]
        paired_tps = paired.get(name, {}).get("tps_ratio", {}).get("median")
        rows.append(
            (
                name,
                str(config["valid_count"]),
                str(config["invalid_count"]),
                _format_number(metrics["steady_tps"]["median"]),
                _format_number(metrics["steady_tps"]["mad"]),
                _format_number(
                    metrics["physical_read_bytes_approx_per_token"]["median"], 8
                ),
                _format_number(paired_tps),
            )
        )
    widths = [len(header) for header in headers]
    for row in rows:
        widths = [max(width, len(cell)) for width, cell in zip(widths, row)]
    lines = ["  ".join(cell.ljust(width) for cell, width in zip(headers, widths))]
    lines.append("  ".join("-" * width for width in widths))
    lines.extend(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths))
        for row in rows
    )
    return "\n".join(lines)


def write_json_atomic(document: dict[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=output.parent,
        prefix=f".{output.name}.",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        json.dump(document, stream, indent=2, sort_keys=True)
        stream.write("\n")
    os.replace(temporary, output)


def write_pairs_csv_atomic(summary: dict[str, Any], output: Path) -> None:
    """Write one fixed-schema row for every valid repetition pair."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="",
        dir=output.parent,
        prefix=f".{output.name}.",
        delete=False,
    ) as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for candidate_name, comparison in summary[
            "paired_comparisons"
        ].items():
            for pair in comparison["pairs"]:
                phase_ratios = pair["phase_ratios"]
                row = {
                    "baseline": comparison["baseline"],
                    "candidate": candidate_name,
                    "repetition": pair["repetition"],
                    "baseline_run_id": pair["baseline_run_id"],
                    "candidate_run_id": pair["candidate_run_id"],
                    "tps_ratio": pair["tps_ratio"],
                    "physical_read_ratio": pair["physical_read_ratio"],
                    "cuda_allocated_delta_bytes": pair[
                        "cuda_max_memory_allocated_delta_bytes"
                    ],
                    "cuda_reserved_delta_bytes": pair[
                        "cuda_max_memory_reserved_delta_bytes"
                    ],
                }
                row.update(
                    {
                        f"{name}_ratio": phase_ratios.get(name)
                        for name in CSV_PHASE_NAMES
                    }
                )
                writer.writerow(row)
    os.replace(temporary, output)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign_dir", type=Path)
    parser.add_argument(
        "--baseline",
        help="config_name used for repetition-paired TPS/read ratios",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "summary path (default: CAMPAIGN_DIR/summary.json); "
            "'-' writes JSON to stdout"
        ),
    )
    parser.add_argument(
        "--csv-output",
        type=Path,
        help="optional fixed-schema CSV path with one row per valid pair",
    )
    parser.add_argument("--table", action="store_true", help="print compact table")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.campaign_dir.is_dir():
        print(f"campaign directory not found: {args.campaign_dir}", file=sys.stderr)
        return 2
    if args.csv_output is not None and args.baseline is None:
        print("--csv-output requires --baseline", file=sys.stderr)
        return 2
    summary = analyze_campaign(args.campaign_dir, args.baseline)
    if summary["run_count"] == 0:
        print("no run-*/result.json files found", file=sys.stderr)
        return 3
    if args.output == Path("-"):
        json.dump(summary, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
        if args.table:
            print(render_table(summary), file=sys.stderr)
    else:
        output = args.output or args.campaign_dir / "summary.json"
        write_json_atomic(summary, output)
        if args.table:
            print(render_table(summary))
    if args.csv_output is not None:
        write_pairs_csv_atomic(summary, args.csv_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
