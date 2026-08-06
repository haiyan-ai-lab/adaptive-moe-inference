#!/usr/bin/env python3
"""Extract fixed token-count checkpoints from one K3 event stream."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def extract(events: list[dict], checkpoints: list[int]) -> dict:
    starts = [event for event in events if event.get("event") == "run_start"]
    ends = [event for event in events if event.get("event") == "run_end"]
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError("expected exactly one run_start and run_end")
    by_length: dict[int, dict] = {}
    for event in events:
        tokens = event.get("cumulative_token_ids")
        if event.get("event") == "decode_step" and isinstance(tokens, list):
            by_length[len(tokens)] = event
    final_ids = [int(token) for token in ends[0].get("completion_token_ids") or ()]
    records = []
    for target in checkpoints:
        event = by_length.get(target)
        records.append({
            "target_tokens": target,
            "reached": event is not None,
            "token_ids": event.get("cumulative_token_ids") if event else None,
            "text": event.get("cumulative_text") if event else None,
        })
    return {
        "schema": "deltafin.quality_checkpoints.v1",
        "input_token_ids": starts[0].get("input_token_ids"),
        "checkpoints": records,
        "final": {
            "token_count": len(final_ids),
            "token_ids": final_ids,
            "text": ends[0].get("completion_text"),
            "status": ends[0].get("status"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("events_jsonl", type=Path)
    parser.add_argument("--checkpoints", default="16,32,50")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoints = [int(value) for value in args.checkpoints.split(",")]
    if not checkpoints or any(value <= 0 for value in checkpoints):
        parser.error("checkpoints must be positive integers")
    events = [
        json.loads(line)
        for line in args.events_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    payload = extract(events, checkpoints)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
