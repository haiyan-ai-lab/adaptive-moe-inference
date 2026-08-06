#!/usr/bin/env python3
"""Fail-closed one-pair analysis for K3 residency discovery."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _ratio(candidate, baseline):
    if candidate is None or baseline in (None, 0):
        return None
    return float(candidate) / float(baseline)


def _e2e_tps(run):
    output_tokens = run.get("output_tokens")
    total_seconds = run.get("total_seconds")
    if output_tokens is None or total_seconds in (None, 0):
        return None
    return float(output_tokens) / float(total_seconds)


def compare(baseline: dict, candidate: dict) -> dict:
    errors = []
    for label, run in (("baseline", baseline), ("candidate", candidate)):
        if not run.get("valid_resource_and_cuda_gates"):
            errors.append(f"{label} resource/CUDA gates failed")
    exact_output = (
        baseline.get("completion_token_ids") == candidate.get("completion_token_ids")
        and baseline.get("completion_text") == candidate.get("completion_text")
    )
    if not exact_output:
        errors.append("candidate output differs from baseline")

    tps_ratio = _ratio(candidate.get("decode_tps"), baseline.get("decode_tps"))
    ttft_ratio = _ratio(candidate.get("ttft_seconds"), baseline.get("ttft_seconds"))
    read_ratio = _ratio(
        candidate.get("physical_read_bytes_per_token"),
        baseline.get("physical_read_bytes_per_token"),
    )
    preload_ratio = _ratio(
        (candidate.get("phase_seconds") or {}).get("preload_wait"),
        (baseline.get("phase_seconds") or {}).get("preload_wait"),
    )
    baseline_e2e = _e2e_tps(baseline)
    candidate_e2e = _e2e_tps(candidate)
    e2e_ratio = _ratio(candidate_e2e, baseline_e2e)
    total_ratio = _ratio(candidate.get("total_seconds"), baseline.get("total_seconds"))
    peak_ratio = _ratio(
        candidate.get("cgroup_memory_peak_bytes"),
        baseline.get("cgroup_memory_peak_bytes"),
    )
    anon_ratio = _ratio(
        candidate.get("cgroup_anon_bytes"), baseline.get("cgroup_anon_bytes")
    )
    file_ratio = _ratio(
        candidate.get("cgroup_file_bytes"), baseline.get("cgroup_file_bytes")
    )
    speed_gate = tps_ratio is not None and tps_ratio >= 1.05
    io_gate = (
        read_ratio is not None and read_ratio <= 0.95
        and preload_ratio is not None and preload_ratio <= 0.90
    )
    pause_read_only = bool(
        read_ratio is not None and read_ratio < 1.0
        and tps_ratio is not None and tps_ratio < 1.03
    )
    passes = not errors and (speed_gate or io_gate)
    return {
        "schema": "deltafin.residency_pair.v1",
        "valid": not errors,
        "errors": errors,
        "exact_output": exact_output,
        "ratios": {
            "decode_tps": tps_ratio,
            "ttft": ttft_ratio,
            "physical_read_bytes_per_token": read_ratio,
            "preload_wait": preload_ratio,
            "e2e_output_tps": e2e_ratio,
            "total_seconds": total_ratio,
            "cgroup_memory_peak": peak_ratio,
            "cgroup_anon": anon_ratio,
            "cgroup_file": file_ratio,
        },
        "gates": {
            "tps_gain_at_least_5_percent": speed_gate,
            "read_down_5_and_preload_wait_down_10_percent": io_gate,
            "pause_if_read_only_and_tps_below_3_percent": pause_read_only,
            "advance": passes,
        },
        "baseline": {
            "decode_tps": baseline.get("decode_tps"),
            "ttft_seconds": baseline.get("ttft_seconds"),
            "physical_read_bytes_per_token": baseline.get("physical_read_bytes_per_token"),
            "preload_wait_seconds": (baseline.get("phase_seconds") or {}).get("preload_wait"),
            "cgroup_memory_peak_bytes": baseline.get("cgroup_memory_peak_bytes"),
            "cgroup_anon_bytes": baseline.get("cgroup_anon_bytes"),
            "cgroup_file_bytes": baseline.get("cgroup_file_bytes"),
            "output_tokens": baseline.get("output_tokens"),
            "e2e_output_tps": baseline_e2e,
            "total_seconds": baseline.get("total_seconds"),
        },
        "candidate": {
            "decode_tps": candidate.get("decode_tps"),
            "ttft_seconds": candidate.get("ttft_seconds"),
            "physical_read_bytes_per_token": candidate.get("physical_read_bytes_per_token"),
            "preload_wait_seconds": (candidate.get("phase_seconds") or {}).get("preload_wait"),
            "cgroup_memory_peak_bytes": candidate.get("cgroup_memory_peak_bytes"),
            "cgroup_anon_bytes": candidate.get("cgroup_anon_bytes"),
            "cgroup_file_bytes": candidate.get("cgroup_file_bytes"),
            "output_tokens": candidate.get("output_tokens"),
            "e2e_output_tps": candidate_e2e,
            "total_seconds": candidate.get("total_seconds"),
            "shared_resident": candidate.get("shared_resident"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = compare(
        json.loads(args.baseline.read_text(encoding="utf-8")),
        json.loads(args.candidate.read_text(encoding="utf-8")),
    )
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
