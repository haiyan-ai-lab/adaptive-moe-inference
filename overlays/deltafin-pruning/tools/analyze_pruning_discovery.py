#!/usr/bin/env python3
"""Fail-closed funnel gate for one approximate pruning discovery run.

This intentionally does not assess quality.  A promoted candidate must still
pass three short chat prompts and paired confirmation before recommendation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


THRESHOLDS = {
    "decode_tps_gain": 0.05,
    "physical_read_reduction": 0.20,
    "ttft_reduction": 0.30,
    "memory_peak_reduction_bytes": 4 * 1024**3,
    "phase_reduction": 0.20,
}


def _ratio_improvement(baseline, candidate):
    if baseline is None or candidate is None or baseline <= 0:
        return None
    return 1.0 - (candidate / baseline)


def _ratio_gain(baseline, candidate):
    if baseline is None or candidate is None or baseline <= 0:
        return None
    return (candidate / baseline) - 1.0


def decide(baseline: dict, candidate: dict) -> dict:
    reasons: list[str] = []
    rejected: list[str] = []
    if not baseline.get("valid_resource_and_cuda_gates"):
        rejected.append("baseline resource/CUDA gates failed")
    if not candidate.get("valid_resource_and_cuda_gates"):
        rejected.append("candidate resource/CUDA gates failed")
    if not candidate.get("completion_text") or not candidate.get("output_tokens"):
        rejected.append("candidate has no visible completion")

    tps = _ratio_gain(baseline.get("decode_tps"), candidate.get("decode_tps"))
    if tps is not None and tps >= THRESHOLDS["decode_tps_gain"]:
        reasons.append("decode_tps_gain")
    read = _ratio_improvement(
        baseline.get("physical_read_bytes_per_token"),
        candidate.get("physical_read_bytes_per_token"),
    )
    if read is not None and read >= THRESHOLDS["physical_read_reduction"]:
        reasons.append("physical_read_reduction")
    ttft = _ratio_improvement(baseline.get("ttft_seconds"), candidate.get("ttft_seconds"))
    if ttft is not None and ttft >= THRESHOLDS["ttft_reduction"]:
        reasons.append("ttft_reduction")
    base_peak = baseline.get("cgroup_memory_peak_bytes")
    candidate_peak = candidate.get("cgroup_memory_peak_bytes")
    memory_saved = (
        int(base_peak) - int(candidate_peak)
        if base_peak is not None and candidate_peak is not None else None
    )
    if memory_saved is not None and memory_saved >= THRESHOLDS["memory_peak_reduction_bytes"]:
        reasons.append("memory_peak_reduction")

    # Phase telemetry is optional.  Compare only identical named components.
    phases = {}
    for key, base_value in (baseline.get("phase_seconds") or {}).items():
        candidate_value = (candidate.get("phase_seconds") or {}).get(key)
        gain = _ratio_improvement(base_value, candidate_value)
        phases[key] = gain
        if gain is not None and gain >= THRESHOLDS["phase_reduction"]:
            reasons.append(f"phase_reduction:{key}")
    return {
        "schema": "deltafin.pruning_discovery_gate.v1",
        "thresholds": THRESHOLDS,
        "metrics": {
            "decode_tps_gain": tps,
            "physical_read_reduction": read,
            "ttft_reduction": ttft,
            "memory_peak_saved_bytes": memory_saved,
            "phase_reductions": phases,
        },
        "promoted": not rejected and bool(reasons),
        "promotion_reasons": reasons,
        "rejection_reasons": rejected,
        "next_step": (
            "quick_quality_gate" if not rejected and reasons
            else "record_discovery_rejected_or_paused"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = decide(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()))
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
