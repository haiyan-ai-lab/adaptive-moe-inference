#!/usr/bin/env python3
"""Summarize K3 router traces without mistaking prefill batches for decode."""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path


def _entropy(counts: collections.Counter[int]) -> float:
    total = sum(counts.values())
    if not total:
        return 0.0
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


def split_steps(rows: list[dict], top_k: int = 16) -> tuple[list[tuple[int, list[dict]]], list[tuple[int, list[dict]]], list[dict]]:
    if top_k < 1:
        raise ValueError("top_k must be positive")
    grouped: dict[int, list[dict]] = collections.defaultdict(list)
    for row in rows:
        if not {"step", "layer", "ids", "w"} <= row.keys():
            raise ValueError("trace row missing step/layer/ids/w")
        grouped[int(row["step"])].append(row)
    decode_steps: list[tuple[int, list[dict]]] = []
    prefill_steps = []
    malformed_steps = []
    for step, batch in sorted(grouped.items()):
        widths = {len(row["ids"]) for row in batch}
        if len(batch) == 92 and widths == {top_k}:
            decode_steps.append((step, batch))
        elif len(batch) == 92 and all(width > top_k and width % top_k == 0 for width in widths):
            prefill_steps.append((step, batch))
        else:
            malformed_steps.append({"step": step, "rows": len(batch), "widths": sorted(widths)})

    return decode_steps, prefill_steps, malformed_steps


def summarize(rows: list[dict], top_k: int = 16) -> dict:
    decode_steps, prefill_steps, malformed_steps = split_steps(rows, top_k)
    per_layer: dict[int, collections.Counter[int]] = collections.defaultdict(collections.Counter)
    for _, batch in decode_steps:
        for row in batch:
            per_layer[int(row["layer"])].update(map(int, row["ids"]))
    overlaps: list[float] = []
    for (_, previous), (_, current) in zip(decode_steps, decode_steps[1:]):
        before = {int(row["layer"]): set(map(int, row["ids"])) for row in previous}
        after = {int(row["layer"]): set(map(int, row["ids"])) for row in current}
        for layer in sorted(set(before) & set(after)):
            overlaps.append(len(before[layer] & after[layer]) / top_k)
    layer_summary = {
        str(layer): {
            "positions": sum(counts.values()) // top_k,
            "unique_experts": len(counts),
            "entropy_bits": _entropy(counts),
            "top_experts": counts.most_common(16),
        }
        for layer, counts in sorted(per_layer.items())
    }
    return {
        "schema": "deltafin.router_trace_summary.v1",
        "top_k": top_k,
        "raw_rows": len(rows),
        "decode_positions": len(decode_steps),
        "decode_rows": sum(len(batch) for _, batch in decode_steps),
        "decode_layers_complete": len(per_layer) == 92,
        "prefill_positions": len(prefill_steps),
        "prefill_rows_excluded": sum(len(batch) for _, batch in prefill_steps),
        "malformed_steps": malformed_steps,
        "neighbor_same_layer_overlap_mean": (sum(overlaps) / len(overlaps) if overlaps else None),
        "neighbor_same_layer_overlap_samples": len(overlaps),
        "layers": layer_summary,
        "decision_scope": "descriptive only; requires multi-domain, resource-gated trace campaign before pruning decisions",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace_jsonl", type=Path)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.trace_jsonl.read_text().splitlines() if line.strip()]
    rendered = json.dumps(summarize(rows, args.top_k), indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
