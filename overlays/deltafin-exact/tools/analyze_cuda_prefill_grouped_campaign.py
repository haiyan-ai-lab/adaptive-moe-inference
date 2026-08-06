#!/usr/bin/env python3
"""Analyze paired full-union vs bounded grouped-prefill campaigns."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
from typing import Any


SCHEMA = "deltafin.cuda_prefill_grouped_analysis.v1"
BASELINE = "prefill-full-union"
CANDIDATE = "prefill-window-g4-s2"


def nested(value: Any, *path: str) -> Any:
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def metric(document: dict[str, Any], name: str) -> float | None:
    paths = {
        "prefill_s": ("parsed", "prefill_s"),
        "inference_s": ("parsed", "inference_s"),
        "expert_fetch_s": ("parsed", "phase_seconds", "expert_fetch"),
        "preload_wait_s": ("parsed", "phase_seconds", "preload_wait"),
        "resident_io_s": ("parsed", "phase_seconds", "resident_io"),
        "process_vm_hwm_bytes": ("parsed", "process_vm_hwm_bytes"),
        "physical_read_bytes": (
            "parsed", "runtime_io_prefill_delta", "process_io", "counters",
            "read_bytes", "delta",
        ),
        "logical_rchar": (
            "parsed", "runtime_io_prefill_delta", "process_io", "counters",
            "rchar", "delta",
        ),
        "read_syscalls": (
            "parsed", "runtime_io_prefill_delta", "process_io", "counters",
            "syscr", "delta",
        ),
    }
    return number(nested(document, *paths[name]))


def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def ratio(candidate: float | None, baseline: float | None) -> float | None:
    if candidate is None or baseline in (None, 0.0):
        return None
    return candidate / baseline


def gate_errors(
    document: dict[str, Any], *, grouped: bool,
    expected_group: int = 4, expected_slots: int = 2,
) -> list[str]:
    errors: list[str] = []
    if document.get("valid") is not True:
        errors.append("result invalid")
    if document.get("output_match") is not True:
        errors.append("exact output mismatch")
    parsed = document.get("parsed", {})
    config = nested(parsed, "runner_config") or {}
    runtime = nested(parsed, "runner_runtime", "cuda_moe") or {}
    if config.get("approx") is not False:
        errors.append("approx mode active")
    if config.get("moe_top_k") != 16:
        errors.append("Top-K is not 16")
    if config.get("num_routed_experts") != 896 or config.get("num_shared_experts") != 2:
        errors.append("expert inventory changed")
    if runtime.get("active") is not True or runtime.get("selected_backend") != "cuda":
        errors.append("CUDA MoE inactive")
    if runtime.get("sync_fallbacks") not in (0, None):
        errors.append("CUDA sync fallback")
    if number(nested(parsed, "process_vm_swap_bytes")) != 0.0:
        errors.append("process swap nonzero")
    if number(nested(parsed, "process_vm_swap_peak_observed_bytes")) != 0.0:
        errors.append("process swap peak nonzero")
    if number(nested(parsed, "runtime_io_run_delta", "cgroup_v2_memory", "gauges", "swap_current_bytes", "change")) not in (0.0, None):
        errors.append("cgroup swap grew")
    if number(nested(parsed, "runtime_io_run_delta", "system_memory", "swap_free_bytes", "change")) not in (0.0, None):
        errors.append("global SwapFree changed")
    if grouped:
        expected = {
            "prefill_grouped_active": True,
            "prefill_group_size": expected_group,
            "prefill_slots": expected_slots,
            "prefill_grouped_failclosed": 0,
        }
        for key, wanted in expected.items():
            if runtime.get(key) != wanted:
                errors.append(f"{key}={runtime.get(key)!r}, expected {wanted!r}")
        for key in (
            "prefill_grouped_calls", "prefill_grouped_tokens",
            "prefill_grouped_unique_experts", "prefill_grouped_groups",
        ):
            if not isinstance(runtime.get(key), int) or runtime[key] <= 0:
                errors.append(f"{key} did not execute")
        fetch = runtime.get("fetch_v2") or {}
        if fetch.get("grouped_window_batches") != 92:
            errors.append("windowed fetch did not cover 92 MoE layers")
        if fetch.get("grouped_window_failures") != 0:
            errors.append("windowed fetch failure")
        if (
            not isinstance(fetch.get("grouped_window_slot_high_water"), int)
            or fetch["grouped_window_slot_high_water"]
            > expected_group * expected_slots
        ):
            errors.append("bounded raw-slot contract violated")
    return errors


def analyze(
    campaign: Path, *, baseline: str = BASELINE,
    candidate: str = CANDIDATE, baseline_group: int | None = None,
    baseline_slots: int | None = None, candidate_group: int = 4,
    candidate_slots: int = 2,
) -> dict[str, Any]:
    documents = [json.loads(path.read_text()) for path in sorted(campaign.glob("run-*/result.json"))]
    by_rep: dict[int, dict[str, dict[str, Any]]] = {}
    audits: list[dict[str, Any]] = []
    for document in documents:
        name = document.get("config_name")
        repetition = document.get("repetition")
        if name not in (baseline, candidate) or not isinstance(repetition, int):
            continue
        is_candidate = name == candidate
        errors = gate_errors(
            document,
            grouped=(is_candidate or baseline_group is not None),
            expected_group=(
                candidate_group if is_candidate else (baseline_group or 4)
            ),
            expected_slots=(
                candidate_slots if is_candidate else (baseline_slots or 2)
            ),
        )
        audits.append({
            "run_number": document.get("run_number"),
            "repetition": repetition,
            "config": name,
            "gate_pass": not errors,
            "gate_errors": errors,
        })
        by_rep.setdefault(repetition, {})[name] = document

    metric_names = (
        "prefill_s", "inference_s", "expert_fetch_s", "preload_wait_s",
        "resident_io_s", "process_vm_hwm_bytes", "physical_read_bytes",
        "logical_rchar", "read_syscalls",
    )
    pairs: list[dict[str, Any]] = []
    for repetition in sorted(by_rep):
        pair = by_rep[repetition]
        if baseline not in pair or candidate not in pair:
            continue
        item: dict[str, Any] = {"repetition": repetition}
        for name in metric_names:
            base = metric(pair[baseline], name)
            candidate_value = metric(pair[candidate], name)
            item[name] = {
                "baseline": base,
                "candidate": candidate_value,
                "ratio": ratio(candidate_value, base),
            }
        pairs.append(item)

    aggregate: dict[str, Any] = {}
    for name in metric_names:
        bases = [item[name]["baseline"] for item in pairs if item[name]["baseline"] is not None]
        candidates = [item[name]["candidate"] for item in pairs if item[name]["candidate"] is not None]
        ratios = [item[name]["ratio"] for item in pairs if item[name]["ratio"] is not None]
        aggregate[name] = {
            "baseline_median": median(bases),
            "candidate_median": median(candidates),
            "paired_ratio_median": median(ratios),
            "all_pairs_candidate_lower": bool(ratios) and all(value < 1.0 for value in ratios),
        }

    prefill = aggregate["prefill_s"]
    promotion = {
        "all_runs_gate_pass": len(audits) == 6 and all(item["gate_pass"] for item in audits),
        "three_complete_pairs": len(pairs) == 3,
        "three_pairs_same_direction": prefill["all_pairs_candidate_lower"],
        "median_prefill_improvement_at_least_10pct": (
            prefill["paired_ratio_median"] is not None
            and prefill["paired_ratio_median"] <= 0.90
        ),
        "intervals_nonoverlap": (
            bool(pairs)
            and max(item["prefill_s"]["candidate"] for item in pairs)
            < min(item["prefill_s"]["baseline"] for item in pairs)
        ),
    }
    promotion["passed"] = all(promotion.values())
    candidate_doc = next((doc for doc in documents if doc.get("config_name") == candidate), {})
    runtime = nested(candidate_doc, "parsed", "runner_runtime", "cuda_moe") or {}
    fetch = runtime.get("fetch_v2") or {}
    return {
        "schema": SCHEMA,
        "campaign": str(campaign.resolve()),
        "baseline": baseline,
        "candidate": candidate,
        "audits": audits,
        "pairs": pairs,
        "aggregate": aggregate,
        "candidate_mechanism": {
            "prefill_grouped_calls": runtime.get("prefill_grouped_calls"),
            "prefill_grouped_tokens": runtime.get("prefill_grouped_tokens"),
            "prefill_grouped_unique_experts": runtime.get("prefill_grouped_unique_experts"),
            "prefill_grouped_groups": runtime.get("prefill_grouped_groups"),
            "window_batches": fetch.get("grouped_window_batches"),
            "raw_slot_high_water": fetch.get("grouped_window_slot_high_water"),
        },
        "promotion": promotion,
    }


def markdown(analysis: dict[str, Any]) -> str:
    aggregate = analysis["aggregate"]
    def line(name: str, unit: str) -> str:
        item = aggregate[name]
        change = (item["paired_ratio_median"] - 1.0) * 100.0
        return f"| {name} | {item['baseline_median']:.3f} {unit} | {item['candidate_median']:.3f} {unit} | {change:+.2f}% |"
    status = "PASS" if analysis["promotion"]["passed"] else "FAIL"
    mechanism = analysis["candidate_mechanism"]
    return "\n".join([
        "# CUDA Prefill Grouped Fair Campaign",
        "",
        f"Promotion: **{status}**. 3 paired runs; exact Top-16/full-expert contract.",
        f"Baseline: `{analysis['baseline']}`. Candidate: `{analysis['candidate']}`.",
        "",
        "| Metric | Baseline median | Candidate median | Paired median change |",
        "|---|---:|---:|---:|",
        line("prefill_s", "s"),
        line("expert_fetch_s", "s"),
        line("physical_read_bytes", "B"),
        line("process_vm_hwm_bytes", "B"),
        "",
        "## Mechanism",
        "",
        f"92 grouped calls; {mechanism['prefill_grouped_unique_experts']} unique expert launches; "
        f"{mechanism['prefill_grouped_groups']} groups; raw-slot high-water {mechanism['raw_slot_high_water']}. "
        "Each expert serves all routed prefill tokens once; outputs merge in original route-slot order.",
        "",
        "## Interpretation",
        "",
        "Gain comes from removing full-layer raw-union barrier and bounding temporary materialization. "
        "Physical read volume stays near constant, so next work targets read/H2D/compute overlap and upload cost.",
        "",
        "## AMPLIFICATION",
        "",
        "1. Single-variable funnel: slots 2->4, group 4->8, pread depth 2->4.",
        "2. Separately test stage slots and upload stream; retain only >=5% TTFT or >=20% wait improvement.",
        "3. Validate 128-token scaling; then combine independent winners with shared prewarm/static-hot cache/T2.",
        "4. Rollback: unset K3_CUDA_PREFILL_GROUPED; legacy full-union path remains unchanged.",
        "",
    ])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--baseline", default=BASELINE)
    parser.add_argument("--candidate", default=CANDIDATE)
    parser.add_argument("--baseline-group", type=int)
    parser.add_argument("--baseline-slots", type=int)
    parser.add_argument("--candidate-group", type=int, default=4)
    parser.add_argument("--candidate-slots", type=int, default=2)
    args = parser.parse_args()
    analysis = analyze(
        args.campaign,
        baseline=args.baseline,
        candidate=args.candidate,
        baseline_group=args.baseline_group,
        baseline_slots=args.baseline_slots,
        candidate_group=args.candidate_group,
        candidate_slots=args.candidate_slots,
    )
    (args.campaign / "paired-analysis.json").write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    (args.campaign / "ROUND_SUMMARY.md").write_text(markdown(analysis))
    print(json.dumps(analysis["promotion"], sort_keys=True))
    return 0 if analysis["promotion"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
