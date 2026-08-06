#!/usr/bin/env python3
"""Rank K3 layer residency candidates from opt-in runtime evidence.

Input is analyze_prune_topk_run.py summary JSON.  Payload bytes are logical
read requests; process read_bytes remains the physical-I/O approximation.
Scores estimate time saved per resident GiB and must be confirmed by A/B.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


GIB = 1024 ** 3


def _per_call(record: dict, key: str) -> float:
    calls = int(record.get("calls") or 0)
    return float(record.get(key) or 0) / calls if calls else 0.0


def _layer_id(prefix: str) -> int:
    return int(str(prefix).rsplit("layers.", 1)[-1].rstrip("."))


def analyze(summary: dict, fixed_budget_gib: float = 4.0) -> dict:
    spine = summary.get("spine_layer_io") or {}
    expert = summary.get("expert_layer_io") or {}
    phase = summary.get("layer_phase") or {}
    for label, evidence in (("spine", spine), ("expert", expert), ("phase", phase)):
        if not evidence.get("enabled"):
            raise ValueError(f"{label} layer telemetry is not enabled")

    spine_layers = spine.get("by_layer") or {}
    expert_layers = expert.get("by_layer") or {}
    phase_layers = phase.get("by_layer") or {}
    if not spine_layers or not phase_layers:
        raise ValueError("layer telemetry is empty")

    rows = []
    for raw_layer in sorted(spine_layers, key=_layer_id):
        layer = _layer_id(raw_layer)
        spine_record = spine_layers[raw_layer]
        phase_record = phase_layers.get(str(layer)) or {}
        expert_record = expert_layers.get(str(layer)) or {}
        fixed_bytes = _per_call(spine_record, "fixed_bytes")
        shared_bytes = _per_call(spine_record, "shared_bytes")
        spine_bytes = fixed_bytes + shared_bytes
        read_s = _per_call(spine_record, "read_s")
        preload_wait_s = _per_call(phase_record, "preload_wait_s")
        apply_s = _per_call(phase_record, "resident_apply_s")
        compute_s = _per_call(phase_record, "compute_s")
        fixed_gib = fixed_bytes / GIB
        rows.append({
            "layer": layer,
            "calls": int(spine_record.get("calls") or 0),
            "fixed_unique_bytes": int(fixed_bytes),
            "shared_unique_bytes": int(shared_bytes),
            "spine_unique_bytes": int(spine_bytes),
            "spine_read_s_per_call": read_s,
            "preload_wait_s_per_call": preload_wait_s,
            "resident_apply_s_per_call": apply_s,
            "compute_s_per_call": compute_s,
            "expert_bytes_per_call": _per_call(expert_record, "expert_bytes"),
            "expert_wait_s_per_call": _per_call(expert_record, "wait_ns") / 1e9,
            "estimated_wait_s_per_fixed_gib": (
                preload_wait_s / fixed_gib if fixed_gib else 0.0
            ),
        })

    ranked = sorted(
        (row for row in rows if row["fixed_unique_bytes"]),
        key=lambda row: (
            row["estimated_wait_s_per_fixed_gib"],
            row["preload_wait_s_per_call"],
        ),
        reverse=True,
    )
    budget = max(0, int(float(fixed_budget_gib) * GIB))
    selected = []
    used = 0
    for row in ranked:
        size = row["fixed_unique_bytes"]
        if used + size > budget:
            continue
        selected.append(row["layer"])
        used += size

    shared_unique_bytes = sum(row["shared_unique_bytes"] for row in rows)
    return {
        "schema": "deltafin.layer_io_profile.v1",
        "source_valid": bool(summary.get("valid_resource_and_cuda_gates")),
        "physical_read_bytes": summary.get("physical_read_bytes"),
        "decode_tps": summary.get("decode_tps"),
        "ttft_seconds": summary.get("ttft_seconds"),
        "shared_resident_unique_bytes": shared_unique_bytes,
        "shared_resident_unique_gib": shared_unique_bytes / GIB,
        "fixed_budget_bytes": budget,
        "selected_slow_fixed_layers": selected,
        "selected_slow_fixed_bytes": used,
        "rows": rows,
        "ranking_note": (
            "estimated_wait_s_per_fixed_gib attributes whole-layer preload "
            "wait to fixed bytes; it is a PoC ranking, not causal proof"
        ),
    }


def write_csv(path: Path, report: dict) -> None:
    fields = list(report["rows"][0]) if report["rows"] else ["layer"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report["rows"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("--fixed-budget-gib", type=float, default=4.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    report = analyze(
        json.loads(args.summary.read_text(encoding="utf-8")),
        args.fixed_budget_gib,
    )
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    if args.csv:
        write_csv(args.csv, report)
    print(rendered, end="")


if __name__ == "__main__":
    main()
