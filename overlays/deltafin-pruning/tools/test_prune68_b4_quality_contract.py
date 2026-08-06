#!/usr/bin/env python3
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


TOOLS = Path(__file__).resolve().parent
PYTHON = os.environ.get("DELTAFIN_PYTHON", "python3")


class Prune68B4QualityContractTests(unittest.TestCase):
    def test_manifest_has_six_unique_domains_and_longest_pass(self):
        payload = json.loads(
            (TOOLS / "oracles/prune68_b4_quality_manifest.json").read_text()
        )
        domains = payload["domains"]
        self.assertEqual(len(domains), 6)
        self.assertEqual(len({item["id"] for item in domains}), 6)
        self.assertEqual(payload["max_new"], 50)
        self.assertEqual(payload["checkpoints"], [8, 16, 32, 50])
        self.assertIn("long-context", {item["id"] for item in domains})

    def test_b1_and_b4_runners_keep_100g_exact_quality_contract(self):
        b1 = (TOOLS / "run_prune_68_b1_quality.sh").read_text()
        self.assertIn("K3_MEMORY_MAX_GIB=100", b1)
        self.assertIn("K3_DISCOVERY_MAX_NEW=50", b1)
        self.assertIn("K3_QUALITY_GATE=1", b1)
        self.assertIn("K3_PRUNE_LAYER_MASK", b1)
        b4 = (TOOLS / "run_prune_68_b4_discovery.sh").read_text()
        self.assertIn("quality-duplicate", b4)
        self.assertIn("K3_B4_QUALITY_PROMPT_FILE", b4)
        self.assertIn("K3_MAX_SYSTEM_SWAP_GROWTH_MIB", b4)
        self.assertIn("swapfree_tolerance_kib", b4)
        self.assertIn("K3_B4_ORACLE_JSON", b4)
        self.assertIn("quality B4 K3_B4_MAX_NEW must be in [1,50]", b4)

    def test_oracle_builder_requires_accepted_review_and_structural68(self):
        manifest = TOOLS / "oracles/prune68_b4_quality_manifest.json"
        prompt = json.loads(manifest.read_text())["domains"][0]["prompt"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            run.mkdir()
            records = [
                {
                    "event": "run_start",
                    "input_token_ids": [1, 2, 3],
                    "config": {
                        "structural_pruning": {
                            "active_layers": list(range(68)),
                        }
                    },
                },
                {
                    "event": "run_end",
                    "status": "ok",
                    "completion_token_ids": [4, 5],
                    "completion_text": "valid",
                },
            ]
            (run / "events.jsonl").write_text(
                "".join(json.dumps(item) + "\n" for item in records)
            )
            review = root / "review.json"
            review.write_text(json.dumps({
                "domain": "zh-daily", "accepted": True,
                "reason": "semantic review",
            }))
            output = root / "oracle.json"
            result = subprocess.run(
                [
                    PYTHON,
                    str(TOOLS / "build_prune68_quality_oracle.py"),
                    str(run), "--domain", "zh-daily",
                    "--manifest", str(manifest),
                    "--quality-review", str(review),
                    "--output", str(output),
                ],
                text=True,
                capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(output.read_text())
            self.assertEqual(payload["prompts"][0]["prompt"], prompt)
            self.assertEqual(payload["prompts"][0]["completion_token_ids"], [4, 5])


if __name__ == "__main__":
    unittest.main()
