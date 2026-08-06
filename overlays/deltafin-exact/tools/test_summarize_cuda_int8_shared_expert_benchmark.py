#!/usr/bin/env python3
"""CPU-only tests for shared-expert microbenchmark analysis."""

from __future__ import annotations

import os
import json
from pathlib import Path
import sys
import tempfile
import unittest


TOOLS = os.path.dirname(os.path.abspath(__file__))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import cuda_int8_shared_expert_benchmark as benchmark  # noqa: E402
import test_cuda_int8_shared_expert_benchmark as fixtures  # noqa: E402
import summarize_cuda_int8_shared_expert_benchmark as summary  # noqa: E402


class TestAnalysis(unittest.TestCase):
    def test_amdal_gate_requires_measured_full_model_stage_fraction(self):
        config = benchmark.BenchmarkConfig(
            repo_root=Path("/tmp/deltafin"), warmup=2, iterations=4
        )
        result = benchmark.run_campaign(config, fixtures.FakeRuntime())

        analysis = summary.analyze_result(result)

        self.assertEqual(analysis["schema"], summary.SCHEMA)
        self.assertEqual(analysis["aggregate"]["1"]["local_speedup"], 10.0)
        self.assertEqual(analysis["aggregate"]["2"]["local_speedup"], 10.0)
        self.assertAlmostEqual(
            analysis["amdahl"]["1"]["minimum_stage_fraction_for_5pct"],
            (1.0 - 1.0 / 1.05) / (1.0 - 1.0 / 10.0),
        )
        self.assertEqual(
            analysis["full_model_poc_gate"]["status"], "not_evaluable"
        )
        self.assertFalse(analysis["default_promotion_gate"]["passed"])
        self.assertTrue(analysis["amplification"]["triggered"])
        self.assertIn("A_coverage", analysis["amplification"])

    def test_measured_profile_can_open_poc_gate_and_writes_round_summary(self):
        config = benchmark.BenchmarkConfig(
            repo_root=Path("/tmp/deltafin"), warmup=2, iterations=4
        )
        result = benchmark.run_campaign(config, fixtures.FakeRuntime())
        analysis = summary.analyze_result(
            result,
            baseline_token_ms=1_000.0,
            shared_expert_ms_per_token=100.0,
        )

        self.assertTrue(analysis["full_model_poc_gate"]["passed"])
        self.assertGreaterEqual(
            analysis["full_model_poc_gate"]["predicted_e2e_speedup"]["1"],
            1.05,
        )
        markdown = summary.render_round_summary(analysis)
        self.assertIn("## AMPLIFICATION", markdown)
        self.assertIn("Default promotion: blocked", markdown)

        with tempfile.TemporaryDirectory() as directory:
            analysis_path = Path(directory) / "analysis.json"
            summary_path = Path(directory) / "ROUND_SUMMARY.md"
            summary.write_json_new(analysis_path, analysis)
            summary.write_text_new(summary_path, markdown)
            self.assertEqual(
                json.loads(analysis_path.read_text())["schema"],
                summary.SCHEMA,
            )
            self.assertTrue(summary_path.read_bytes().endswith(b"\n"))
            with self.assertRaises(FileExistsError):
                summary.write_text_new(summary_path, markdown)


if __name__ == "__main__":
    unittest.main(verbosity=2)
