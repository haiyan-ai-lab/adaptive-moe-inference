#!/usr/bin/env python3
"""Summarize rotated baseline/shared-resident fresh-child pairs."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def _stats(values):
    values = sorted(float(value) for value in values)
    return {
        "count": len(values),
        "median": statistics.median(values) if values else None,
        "min": values[0] if values else None,
        "max": values[-1] if values else None,
    }


def _ratio(candidate, baseline, key):
    base = baseline.get(key)
    value = candidate.get(key)
    return float(value) / float(base) if base not in (None, 0) and value is not None else None


def summarize(campaign: Path) -> dict:
    rows = []
    lines = (campaign / "batch-events.tsv").read_text(encoding="utf-8").splitlines()
    for line in lines[1:]:
        pair, position, arm, result_dir = line.split("\t")
        rows.append({
            "pair": int(pair),
            "position": position,
            "arm": arm,
            "result_dir": result_dir,
            "summary": json.loads((Path(result_dir) / "summary.json").read_text(encoding="utf-8")),
        })
    if len(rows) != 6:
        raise ValueError("need exactly six completed runs")

    pairs = []
    all_valid = True
    all_outputs = []
    for pair_id in (1, 2, 3):
        pair_rows = [row for row in rows if row["pair"] == pair_id]
        arms = {row["arm"]: row["summary"] for row in pair_rows}
        if set(arms) != {"baseline", "shared"}:
            raise ValueError(f"pair {pair_id} lacks baseline/shared arms")
        baseline, shared = arms["baseline"], arms["shared"]
        all_valid &= bool(
            baseline.get("valid_resource_and_cuda_gates")
            and shared.get("valid_resource_and_cuda_gates")
        )
        exact = (
            baseline.get("completion_token_ids") == shared.get("completion_token_ids")
            and baseline.get("completion_text") == shared.get("completion_text")
        )
        all_outputs.append(exact)
        pairs.append({
            "pair": pair_id,
            "exact_output": exact,
            "tps_ratio": _ratio(shared, baseline, "decode_tps"),
            "ttft_ratio": _ratio(shared, baseline, "ttft_seconds"),
            "read_ratio": _ratio(shared, baseline, "physical_read_bytes_per_token"),
            "preload_wait_ratio": (
                float(shared["phase_seconds"]["preload_wait"])
                / float(baseline["phase_seconds"]["preload_wait"])
            ),
            "baseline_tps": baseline.get("decode_tps"),
            "shared_tps": shared.get("decode_tps"),
        })

    baseline_tps = [row["summary"]["decode_tps"] for row in rows if row["arm"] == "baseline"]
    shared_tps = [row["summary"]["decode_tps"] for row in rows if row["arm"] == "shared"]
    tps_ratios = [pair["tps_ratio"] for pair in pairs]
    three_wins = all(ratio > 1 for ratio in tps_ratios)
    median_gain = statistics.median(tps_ratios)
    nonoverlap = min(shared_tps) > max(baseline_tps)
    promote = bool(
        all_valid and all(all_outputs) and three_wins
        and median_gain >= 1.05 and nonoverlap
    )
    return {
        "schema": "deltafin.shared_resident_campaign.v1",
        "valid": all_valid and all(all_outputs),
        "pairs": pairs,
        "baseline_tps": _stats(baseline_tps),
        "shared_tps": _stats(shared_tps),
        "tps_ratio": _stats(tps_ratios),
        "read_ratio": _stats(pair["read_ratio"] for pair in pairs),
        "preload_wait_ratio": _stats(pair["preload_wait_ratio"] for pair in pairs),
        "gates": {
            "three_paired_tps_wins": three_wins,
            "median_tps_gain_at_least_5_percent": median_gain >= 1.05,
            "tps_ranges_nonoverlap": nonoverlap,
            "all_outputs_exact": all(all_outputs),
            "promote": promote,
        },
    }


def markdown(report: dict) -> str:
    lines = [
        "# ROUND SUMMARY — shared-expert resident nocache fair matrix",
        "",
        f"Status: **{'PROMOTE' if report['gates']['promote'] else 'do not promote'}**.",
        "",
        "| pair | baseline TPS | shared TPS | TPS ratio | read ratio | preload-wait ratio | exact |",
        "|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for pair in report["pairs"]:
        lines.append(
            f"| {pair['pair']} | {pair['baseline_tps']:.6f} | "
            f"{pair['shared_tps']:.6f} | {pair['tps_ratio']:.5f} | "
            f"{pair['read_ratio']:.5f} | {pair['preload_wait_ratio']:.5f} | "
            f"{pair['exact_output']} |"
        )
    lines.extend([
        "",
        f"Median TPS ratio: **{report['tps_ratio']['median']:.5f}x**. "
        f"Median read ratio: **{report['read_ratio']['median']:.5f}x**. "
        f"Median preload-wait ratio: **{report['preload_wait_ratio']['median']:.5f}x**.",
        "",
        "Promotion requires three paired TPS wins, median gain >=5%, nonoverlap, "
        "identical token IDs/text, and every resource/CUDA gate passing.",
        "",
        "## AMPLIFICATION",
        "",
        "If promoted, next single-variable test is a long-lived service: cold request, "
        "same prompt, cross-domain prompt, then original prompt. Report TTFT/decode/E2E "
        "and residency hit bytes per request. First-request admission cost remains separate.",
        "",
        "Rollback: unset `K3_SHARED_RESIDENT_GB` and "
        "`K3_REQUIRE_SHARED_RESIDENT_BYTES`.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    report = summarize(args.campaign)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    if args.summary:
        args.summary.write_text(markdown(report), encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
