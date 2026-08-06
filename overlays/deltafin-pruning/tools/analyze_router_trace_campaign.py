#!/usr/bin/env python3
"""Aggregate only resource-gated, decode-only K3 route traces."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from analyze_router_trace import split_steps, summarize


def infer_domain(prompt: str | None, run_name: str) -> str:
    """Classify fixed trace-suite prompts; unknown prompts never add a domain."""
    text = (prompt or "").casefold()
    if "python" in text or "with statement" in text:
        return "code"
    if "prime number" in text or "prime" in text:
        return "math"
    if "randomized controlled" in text or "confounding" in text:
        return "science"
    if "two-factor authentication" in text:
        return "en_daily"
    if any("\u4e00" <= char <= "\u9fff" for char in (prompt or "")):
        return "zh_daily"
    # Support intentionally named suite directories without guessing arbitrary content.
    for domain in ("code", "math", "science", "en_daily", "zh_daily"):
        if domain in run_name.casefold():
            return domain
    return "unknown"


def aggregate(run_dirs: list[Path], *, top_k: int = 16, min_domains: int = 5,
              min_decode_positions: int = 1000) -> dict:
    accepted = []
    rejected = []
    per_layer: dict[int, collections.Counter[int]] = collections.defaultdict(collections.Counter)
    domains: set[str] = set()
    total_positions = 0
    for run_dir in run_dirs:
        summary_path = run_dir / "summary.json"
        trace_path = run_dir / "router_trace.jsonl"
        review_path = run_dir / "quality_review.json"
        if not summary_path.exists() or not trace_path.exists() or not review_path.exists():
            rejected.append({"run": str(run_dir), "reason": "missing summary, trace, or quality review"})
            continue
        run = json.loads(summary_path.read_text())
        review = json.loads(review_path.read_text())
        if not run.get("valid_resource_and_cuda_gates"):
            rejected.append({"run": str(run_dir), "reason": "resource/CUDA gates invalid"})
            continue
        if review.get("accepted") is not True:
            rejected.append({"run": str(run_dir), "reason": "semantic review rejected"})
            continue
        if run.get("event_config", {}).get("moe_top_k") != top_k:
            rejected.append({"run": str(run_dir), "reason": "unexpected Top-K"})
            continue
        rows = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
        decode_steps, _, malformed = split_steps(rows, top_k)
        trace = summarize(rows, top_k)
        if malformed or not trace["decode_layers_complete"]:
            rejected.append({"run": str(run_dir), "reason": "incomplete or malformed decode trace"})
            continue
        for _, batch in decode_steps:
            for row in batch:
                per_layer[int(row["layer"])].update(map(int, row["ids"]))
        prompt = ((run_dir / "prompt.txt").read_text().strip()
                  if (run_dir / "prompt.txt").exists() else None)
        domain = infer_domain(prompt, run_dir.name)
        if domain != "unknown":
            domains.add(domain)
        total_positions += len(decode_steps)
        accepted.append({"run": str(run_dir), "decode_positions": len(decode_steps),
                         "prompt": prompt, "domain": domain})
    return {
        "schema": "deltafin.router_trace_campaign.v1",
        "top_k": top_k,
        "accepted_runs": accepted,
        "rejected_runs": rejected,
        "accepted_domains": len(domains),
        "accepted_domain_names": sorted(domains),
        "total_decode_positions": total_positions,
        "per_layer_top_experts": {str(layer): counts.most_common(16)
                                  for layer, counts in sorted(per_layer.items())},
        "ready_for_selection": (len(domains) >= min_domains and
                                total_positions >= min_decode_positions and
                                len(per_layer) == 92),
        "selection_gate": {"min_domains": min_domains,
                           "min_decode_positions": min_decode_positions,
                           "complete_layers": len(per_layer) == 92},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--min-domains", type=int, default=5)
    parser.add_argument("--min-decode-positions", type=int, default=1000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = aggregate(args.run_dirs, top_k=args.top_k, min_domains=args.min_domains,
                       min_decode_positions=args.min_decode_positions)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
