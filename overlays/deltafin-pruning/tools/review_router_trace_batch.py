#!/usr/bin/env python3
"""Rule-review fixed K3 chat trace prompts against manually accepted oracles."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


ORACLES = {
    "Answer in ten words or fewer: What does Python's with statement guarantee?":
        "Guarantees resources are properly acquired and released, even if errors occur.",
    "Answer in one sentence using at most 20 words: Is 17 a prime number?":
        "Yes, 17 is a prime number because it is only divisible by 1 and itself.",
    "Answer in one sentence using at most 20 words: How do randomized controlled trials reduce confounding?":
        "Randomization balances known and unknown confounders across groups, isolating the treatment’s causal effect.",
    "Answer in one sentence using at most 20 words: What is two-factor authentication?":
        "Two-factor authentication is a security process requiring two different verification methods to confirm a user's identity before granting access",
    "用不超过15字回答：如何备份重要文件？": "云端加本地双备份，定期更新。",
}


def review(run_dir: Path) -> dict:
    prompt_path = run_dir / "prompt.txt"
    summary_path = run_dir / "summary.json"
    if not prompt_path.exists() or not summary_path.exists():
        return {"accepted": False, "review": "rule-oracle",
                "reason": "missing prompt.txt or summary.json"}
    prompt = prompt_path.read_text().strip()
    actual = json.loads(summary_path.read_text()).get("completion_text", "").strip()
    expected = ORACLES.get(prompt)
    if expected is None:
        return {"accepted": False, "review": "rule-oracle",
                "reason": "prompt has no manually accepted semantic oracle"}
    if actual != expected:
        return {"accepted": False, "review": "rule-oracle",
                "reason": "completion differs from accepted semantic oracle",
                "expected": expected, "actual": actual}
    return {"accepted": True, "review": "semantic-oracle-match",
            "reason": "exact text matches first-pass manually accepted semantic oracle"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    failed = False
    for run_dir in args.run_dirs:
        output = run_dir / "quality_review.json"
        if output.exists() and not args.force:
            print(json.dumps({"run": str(run_dir), "skipped": "quality_review.json exists"}))
            continue
        result = review(run_dir)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps({"run": str(run_dir), **result}, ensure_ascii=False))
        failed = failed or not result["accepted"]
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
