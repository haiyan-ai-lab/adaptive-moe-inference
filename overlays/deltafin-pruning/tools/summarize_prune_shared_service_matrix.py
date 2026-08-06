#!/usr/bin/env python3
"""Summarize baseline/lazy/preloaded shared-resident service discovery."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics


MODES = ("baseline", "lazy", "preloaded")
REQUIRED_SHARED_BYTES = 8854685696


def _load(root: Path, mode: str) -> dict:
    path = root / mode / "verification.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema") != "deltafin.prune-shared-service-verification.v1":
        raise ValueError(f"{mode}: wrong verification schema")
    if value.get("service_mode") != mode:
        raise ValueError(f"{mode}: service mode mismatch")
    if value.get("valid") is not True:
        raise ValueError(f"{mode}: invalid verification: {value.get('errors')}")
    rows = value.get("requests")
    if not isinstance(rows, list) or len(rows) != 4:
        raise ValueError(f"{mode}: expected four verified requests")
    return value


def _ratio(candidate, baseline):
    if not isinstance(candidate, (int, float)) or not isinstance(baseline, (int, float)) or baseline == 0:
        return None
    return candidate / baseline


def _decode_step_seconds(row):
    tokens = row.get("output_tokens")
    if not isinstance(tokens, int) or tokens <= 1:
        return None
    return (row["total_seconds"] - row["ttft_seconds"]) / (tokens - 1)


def _break_even_output_tokens(candidate, baseline, target_ratio=1.05):
    candidate_step = _decode_step_seconds(candidate)
    baseline_step = _decode_step_seconds(baseline)
    if candidate_step is None or baseline_step is None:
        return None
    denominator = baseline_step - target_ratio * candidate_step
    numerator = target_ratio * candidate["ttft_seconds"] - baseline["ttft_seconds"]
    if denominator <= 0:
        return None
    intervals = max(0, int(-(-numerator // denominator)))
    return intervals + 1


def summarize(root) -> dict:
    root = Path(root)
    reports = {mode: _load(root, mode) for mode in MODES}
    baseline = reports["baseline"]["requests"]
    lazy = reports["lazy"]["requests"]
    preloaded = reports["preloaded"]["requests"]
    comparisons = []
    gpu_feed_duty = []
    for mode, rows in (("lazy", lazy), ("preloaded", preloaded)):
        for index, (candidate, reference) in enumerate(zip(rows, baseline), start=1):
            comparisons.append({
                "mode": mode,
                "request_index": index,
                "phase": candidate["phase"],
                "ttft_ratio_vs_service_baseline": _ratio(candidate["ttft_seconds"], reference["ttft_seconds"]),
                "decode_tps_ratio_vs_service_baseline": _ratio(candidate["decode_tps"], reference["decode_tps"]),
                "e2e_tps_ratio_vs_service_baseline": _ratio(candidate["e2e_output_tps"], reference["e2e_output_tps"]),
                "total_ratio_vs_service_baseline": _ratio(candidate["total_seconds"], reference["total_seconds"]),
                "read_ratio_vs_service_baseline": _ratio(candidate["physical_read_bytes_per_token"], reference["physical_read_bytes_per_token"]),
                "preload_ratio_vs_service_baseline": _ratio(candidate["preload_wait_seconds"], reference["preload_wait_seconds"]),
                "baseline_ttft_fraction": _ratio(reference["ttft_seconds"], reference["total_seconds"]),
                "decode_only_amdahl_e2e_ceiling": (
                    1.0 / (
                        reference["ttft_seconds"] / reference["total_seconds"]
                        + (1.0 - reference["ttft_seconds"] / reference["total_seconds"])
                        / _ratio(candidate["decode_tps"], reference["decode_tps"])
                    )
                ),
                "predicted_output_tokens_for_5pct_e2e": _break_even_output_tokens(
                    candidate, reference
                ),
            })
            candidate_duty = candidate.get("gpu_duty") or {}
            reference_duty = reference.get("gpu_duty") or {}
            gpu_feed_duty.append({
                "mode": mode,
                "request_index": index,
                "phase": candidate["phase"],
                "baseline_samples": reference_duty.get("sample_count"),
                "candidate_samples": candidate_duty.get("sample_count"),
                "baseline_sm_avg_percent": reference_duty.get("sm_avg_percent"),
                "candidate_sm_avg_percent": candidate_duty.get("sm_avg_percent"),
                "baseline_sm_below_25_fraction": reference_duty.get("sm_below_25_fraction"),
                "candidate_sm_below_25_fraction": candidate_duty.get("sm_below_25_fraction"),
                "baseline_power_avg_watts": reference_duty.get("power_avg_watts"),
                "candidate_power_avg_watts": candidate_duty.get("power_avg_watts"),
            })
    ready_rows = [row for row in comparisons if row["mode"] == "preloaded"]
    steady_rows = [row for row in ready_rows if row["request_index"] >= 2]
    prewarm_status = reports["preloaded"]["prewarm"].get("shared_resident") or {}
    gates = {
        "all_modes_valid": True,
        "preloaded_full_before_ready": (
            prewarm_status.get("resident_bytes") == REQUIRED_SHARED_BYTES
            and prewarm_status.get("entries") == 402
            and prewarm_status.get("layers") == 67
            and prewarm_status.get("capacity_rejections") == 0
        ),
        "steady_e2e_all_gain_at_least_5_percent": all(
            row["e2e_tps_ratio_vs_service_baseline"] is not None
            and row["e2e_tps_ratio_vs_service_baseline"] >= 1.05
            for row in steady_rows
        ),
        "steady_decode_all_gain_at_least_5_percent": all(
            row["decode_tps_ratio_vs_service_baseline"] is not None
            and row["decode_tps_ratio_vs_service_baseline"] >= 1.05
            for row in steady_rows
        ),
        "steady_read_all_down_at_least_5_percent": all(
            row["read_ratio_vs_service_baseline"] is not None
            and row["read_ratio_vs_service_baseline"] <= 0.95
            for row in steady_rows
        ),
    }
    gates["advance_to_three_pairs"] = all(gates.values())
    preloaded_steady_comparisons = [
        row for row in comparisons
        if row["mode"] == "preloaded" and row["request_index"] >= 2
    ]
    baseline_low_duty = [
        row["baseline_sm_below_25_fraction"] for row in gpu_feed_duty
        if row["mode"] == "preloaded" and row["request_index"] >= 2
    ]
    preloaded_low_duty = [
        row["candidate_sm_below_25_fraction"] for row in gpu_feed_duty
        if row["mode"] == "preloaded" and row["request_index"] >= 2
    ]
    amplification = {
        "triggered": True,
        "trigger_reasons": [
            "steady decode TPS median improvement exceeds 5 percent",
            "physical read bytes per token median reduction exceeds 5 percent",
            "preload_wait median reduction exceeds 20 percent",
        ],
        "baseline_ttft_fraction_median": statistics.median(
            row["baseline_ttft_fraction"] for row in preloaded_steady_comparisons
        ),
        "decode_only_amdahl_e2e_ceiling_median": statistics.median(
            row["decode_only_amdahl_e2e_ceiling"]
            for row in preloaded_steady_comparisons
        ),
        "predicted_output_tokens_for_5pct_e2e": {
            row["phase"]: row["predicted_output_tokens_for_5pct_e2e"]
            for row in comparisons if row["mode"] == "preloaded"
        },
        "baseline_low_sm_fraction_median": statistics.median(baseline_low_duty),
        "preloaded_low_sm_fraction_median": statistics.median(preloaded_low_duty),
        "decision": (
            "Do not promote for short requests; retain exact preloaded shared residency "
            "as a long-generation opt-in candidate."
        ),
        "next_pocs": [
            {
                "name": "io-h2d-compute-overlap",
                "single_variables": [
                    "K3_CUDA_STAGE_SLOTS 1->2->4",
                    "K3_PREAD_DEPTH 2->4",
                    "K3_CUDA_GROUP_SIZE 4->8",
                ],
                "evidence": "Nsight Systems or CUDA events for 2-4 decode tokens",
                "advance": "TPS >=5% or preload_wait <=-20%, exact output, swap0",
                "stop": "no real overlap, fallback, output drift, swap, or TPS <5% and preload improvement <20%",
            },
            {
                "name": "long-generation-amortization",
                "single_variables": ["max-new 10->20", "if positive 20->32"],
                "evidence": "same ready service, fixed prompt and oracle",
                "advance": "E2E TPS >=5% with decode gain retained",
                "stop": "20 tokens misses 5% E2E or exact/resource gate fails",
            },
            {
                "name": "fragmented-read-reduction",
                "single_variables": [
                    "packed per-layer file plus persistent FD",
                    "larger grouped contiguous reads",
                    "io_uring registered files/buffers",
                ],
                "evidence": "sys CPU, read syscalls, IOPS, preload_wait, TPS",
                "advance": "sys CPU or preload_wait <=-20% and TPS >=5%",
                "stop": "no syscall/wait reduction or TPS <5%",
            },
        ],
    }
    return {
        "schema": "deltafin.prune-shared-service-matrix.v1",
        "single_discovery": True,
        "root": str(root.resolve()),
        "startup_to_ready_seconds": {
            mode: reports[mode]["startup_to_ready_seconds"] for mode in MODES
        },
        "cold_lazy": lazy[0],
        "first_ready": preloaded[0],
        "steady_ready": preloaded[1:],
        "comparisons": comparisons,
        "gpu_feed_duty": gpu_feed_duty,
        "gates": gates,
        "steady_medians": {
            field: statistics.median(row[field] for row in steady_rows)
            for field in (
                "ttft_ratio_vs_service_baseline",
                "decode_tps_ratio_vs_service_baseline",
                "e2e_tps_ratio_vs_service_baseline",
                "total_ratio_vs_service_baseline",
                "read_ratio_vs_service_baseline",
                "preload_ratio_vs_service_baseline",
            )
        },
        "prewarm": reports["preloaded"]["prewarm"],
        "amplification": amplification,
    }


def markdown(report: dict) -> str:
    lines = [
        "# ROUND SUMMARY — shared-resident service discovery",
        "",
        "Single sequential discovery; not stable promotion evidence.",
        "`shared_copy_seconds` is cumulative work and is never subtracted from TTFT.",
        "",
        "## Readiness",
        "",
    ]
    for mode in MODES:
        lines.append(f"- `{mode}` startup_to_ready: `{report['startup_to_ready_seconds'][mode]:.3f}s`")
    lines.extend([
        f"- prewarm elapsed: `{report['prewarm']['elapsed_seconds']:.3f}s`",
        f"- prewarm physical read: `{report['prewarm']['physical_read_bytes_approx'] / 1024**3:.3f} GiB`",
        "",
        "## Request matrix",
        "",
        "| mode | request | phase | TTFT ratio | decode ratio | E2E ratio | total ratio | read ratio | preload ratio |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in report["comparisons"]:
        lines.append(
            f"| {row['mode']} | {row['request_index']} | {row['phase']} | "
            f"{row['ttft_ratio_vs_service_baseline']:.5f} | "
            f"{row['decode_tps_ratio_vs_service_baseline']:.5f} | "
            f"{row['e2e_tps_ratio_vs_service_baseline']:.5f} | "
            f"{row['total_ratio_vs_service_baseline']:.5f} | "
            f"{row['read_ratio_vs_service_baseline']:.5f} | "
            f"{row['preload_ratio_vs_service_baseline']:.5f} |"
        )
    lines.extend([
        "",
        "## GPU FEED DUTY",
        "",
        "GPU duty explains feed stalls; lower duty is not automatically worse when total work falls.",
        "",
        "| mode | request | phase | samples B/C | SM avg B/C | <25% B/C | power W B/C |",
        "|---|---:|---|---:|---:|---:|---:|",
    ])
    for row in report["gpu_feed_duty"]:
        lines.append(
            f"| {row['mode']} | {row['request_index']} | {row['phase']} | "
            f"{row['baseline_samples']}/{row['candidate_samples']} | "
            f"{row['baseline_sm_avg_percent']:.2f}/{row['candidate_sm_avg_percent']:.2f} | "
            f"{row['baseline_sm_below_25_fraction']:.3f}/{row['candidate_sm_below_25_fraction']:.3f} | "
            f"{row['baseline_power_avg_watts']:.2f}/{row['candidate_power_avg_watts']:.2f} |"
        )
    lines.extend([
        "",
        "## Decision",
        "",
        f"Advance to three rotated pairs: `{report['gates']['advance_to_three_pairs']}`.",
        "Production SLA uses first_ready/steady; startup cost remains separate.",
        "Shared residency remains an exact long-generation opt-in candidate, not short-request default.",
        "",
        "## Amdahl and bottleneck",
        "",
        f"- Baseline TTFT share median: `{report['amplification']['baseline_ttft_fraction_median']:.3%}`.",
        f"- Measured preloaded steady decode median: `{report['steady_medians']['decode_tps_ratio_vs_service_baseline'] - 1:.3%}` gain.",
        f"- Decode-only E2E Amdahl ceiling median: `{report['amplification']['decode_only_amdahl_e2e_ceiling_median'] - 1:.3%}` gain.",
        f"- Observed steady E2E median: `{report['steady_medians']['e2e_tps_ratio_vs_service_baseline'] - 1:.3%}` gain.",
        f"- Physical read median: `{report['steady_medians']['read_ratio_vs_service_baseline'] - 1:.3%}` change; preload_wait median: `{report['steady_medians']['preload_ratio_vs_service_baseline'] - 1:.3%}` change.",
        f"- Low-SM (<25%) fraction median baseline/preloaded: `{report['amplification']['baseline_low_sm_fraction_median']:.3%}` / `{report['amplification']['preloaded_low_sm_fraction_median']:.3%}`.",
        "- Remaining bottleneck: TTFT plus fragmented routed-expert read/copy/synchronization; shared cache removes fixed shared reads but does not feed GPU continuously.",
        "- Predicted 5% E2E break-even output tokens: `"
        + ", ".join(
            f"{phase}={tokens}"
            for phase, tokens in report["amplification"]["predicted_output_tokens_for_5pct_e2e"].items()
        ) + "`.",
        "",
        "## AMPLIFICATION",
        "",
        "Trigger: decode TPS, read reduction, and preload_wait each cross high-yield thresholds.",
        "",
        "1. I/O-H2D-compute overlap: Nsight/CUDA-events first; then stage slots 1->2->4, pread depth 2->4, group 4->8, one variable each.",
        "2. Long-generation amortization: max-new 20 once, then 32 only if 20 retains exactness and reaches 5% E2E.",
        "3. Fragmented-read reduction: packed layer files/persistent FDs, then grouped reads/io_uring only with syscall evidence.",
        "",
        "Independent winners combine only after single-variable validation. Stop on output change, fallback, clamp, OOM, swap, absent real overlap, or threshold miss.",
        "Rollback: unset shared-resident and pruning environment variables.",
        "",
    ])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", required=True)
    args = parser.parse_args(argv)
    report = summarize(args.root)
    Path(args.output).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    Path(args.summary).write_text(markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
