#!/usr/bin/env python3
"""Freeze one semantically reviewed structural-68 B1 run as B4 oracle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _one_event(path: Path, name: str) -> dict:
    matches = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            event = json.loads(line)
            if event.get("event") == name:
                matches.append(event)
    if len(matches) != 1:
        raise ValueError(f"expected one {name} event, got {len(matches)}")
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--quality-review", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    domains = [item for item in manifest["domains"] if item["id"] == args.domain]
    if len(domains) != 1:
        raise ValueError("domain must resolve exactly once")
    review = json.loads(args.quality_review.read_text(encoding="utf-8"))
    if review.get("domain") != args.domain or review.get("accepted") is not True:
        raise ValueError("explicit accepted semantic review is required")
    start = _one_event(args.run_dir / "events.jsonl", "run_start")
    end = _one_event(args.run_dir / "events.jsonl", "run_end")
    if end.get("status") not in ("ok", "interrupted"):
        raise ValueError(f"B1 run status is not acceptable: {end.get('status')}")
    tokens = [int(token) for token in end.get("completion_token_ids") or ()]
    if not tokens or len(tokens) > int(manifest["max_new"]):
        raise ValueError("B1 completion length is outside quality contract")
    config = start.get("config") or {}
    structural = config.get("structural_pruning") or {}
    if len(structural.get("active_layers") or ()) != 68:
        raise ValueError("B1 oracle is not structural-68")
    input_ids = [int(token) for token in start.get("input_token_ids") or ()]
    if not input_ids:
        raise ValueError("B1 input token IDs are missing")
    payload = {
        "schema": "deltafin.prune68-b4-chat-oracle.v2",
        "domain": args.domain,
        "source_run": str(args.run_dir.resolve()),
        "semantic_review": review,
        "prompts": [{
            "prompt": domains[0]["prompt"],
            "input_token_ids": input_ids,
            "completion_token_ids": tokens,
            "completion_text": end.get("completion_text"),
        }],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
