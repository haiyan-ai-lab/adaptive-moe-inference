#!/usr/bin/env python3
"""GPU-free public CLI tests for expert pipeline campaign summaries."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.test_verify_expert_pipeline_campaign import (
    MATRIX,
    run_verifier,
    write_valid_campaign,
)


SUMMARIZER = Path(__file__).with_name("summarize_expert_pipeline_campaign.py")
COMPARISONS = {
    "ring-g0",
    "ring-g4",
    "ring-g8",
    "group4-r0",
    "group8-r0",
    "group4-r1",
    "group8-r1",
}


def run_summarizer(root, analysis, summary, verification):
    return subprocess.run(
        [
            sys.executable,
            str(SUMMARIZER),
            str(root),
            "--verification",
            str(verification),
            "--output",
            str(analysis),
            "--summary",
            str(summary),
        ],
        check=False,
        capture_output=True,
        text=True,
    )


class ExpertPipelineSummaryTests(unittest.TestCase):
    def test_valid_six_cell_campaign_writes_paired_analysis_and_round_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_valid_campaign(root)
            verification = root / "expert-pipeline-verification.json"
            verified = run_verifier(root, verification)
            self.assertEqual(verified.returncode, 0, verified.stdout)

            analysis = root / "expert-pipeline-analysis.json"
            summary = root / "ROUND_SUMMARY.md"
            result = run_summarizer(root, analysis, summary, verification)
            self.assertEqual(result.returncode, 0, result.stderr)

            payload = json.loads(analysis.read_text(encoding="utf-8"))
            self.assertTrue(payload["valid"])
            self.assertEqual(set(payload["configs"]), set(MATRIX))
            self.assertEqual(set(payload["comparisons"]), COMPARISONS)
            self.assertTrue(all(
                comparison["pair_count"] == 3
                for comparison in payload["comparisons"].values()
            ))
            self.assertTrue(all(
                {"coverage", "counterforces", "amdahl"} <= set(comparison)
                for comparison in payload["comparisons"].values()
            ))
            self.assertFalse(payload["overlap_timeline"]["proven"])
            self.assertIn(
                "full read-H2D-compute overlap",
                payload["overlap_timeline"]["reason"],
            )
            self.assertTrue(payload["amplification"]["triggered"])
            self.assertGreaterEqual(
                len(payload["amplification"]["next_single_variable_pocs"]),
                1,
            )
            for config in payload["configs"].values():
                for field in (
                    "steady_tps",
                    "physical_read_bytes_per_token",
                    "logical_rchar_per_token",
                    "phase_seconds",
                    "cache",
                    "grouped",
                    "ring",
                ):
                    self.assertIn(field, config)

            markdown = summary.read_text(encoding="utf-8")
            self.assertIn("## AMPLIFICATION", markdown)
            self.assertIn("full read-H2D-compute overlap is not proven", markdown)
            for name in MATRIX:
                self.assertIn(name, markdown)
            for comparison in COMPARISONS:
                self.assertIn(comparison, markdown)

    def test_rejected_verification_fails_closed_but_preserves_diagnostic_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_valid_campaign(root)
            verification = root / "expert-pipeline-verification.json"
            verified = run_verifier(root, verification)
            self.assertEqual(verified.returncode, 0, verified.stdout)
            evidence = json.loads(verification.read_text(encoding="utf-8"))
            evidence["valid"] = False
            evidence["errors"] = ["synthetic rejection"]
            verification.write_text(json.dumps(evidence), encoding="utf-8")

            analysis = root / "expert-pipeline-analysis.json"
            summary = root / "ROUND_SUMMARY.md"
            result = run_summarizer(root, analysis, summary, verification)
            self.assertEqual(result.returncode, 1)
            payload = json.loads(analysis.read_text(encoding="utf-8"))
            self.assertFalse(payload["valid"])
            self.assertIn("verifier did not accept", "\n".join(payload["errors"]))
            self.assertIn("Status: **INVALID**", summary.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
