#!/usr/bin/env python3
"""CPU-only tests for the CUDA GEMV A/B benchmark's public helpers."""

from __future__ import annotations

import argparse
import math
import os
import sys
import unittest


TOOLS = os.path.dirname(os.path.abspath(__file__))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import cuda_moe_ab_benchmark as benchmark  # noqa: E402


class TestArgumentsAndShapes(unittest.TestCase):
    def test_k3_cases_cover_real_w1_w2_w3_shapes(self):
        self.assertEqual(
            benchmark.K3_GEMV_CASES,
            (
                benchmark.GemvCase("w1", 3072, 3584),
                benchmark.GemvCase("w2", 3584, 3072),
                benchmark.GemvCase("w3", 3072, 3584),
            ),
        )

    def test_parse_batches_preserves_unique_order(self):
        self.assertEqual(benchmark.parse_batches("4, 1,2"), (4, 1, 2))
        for invalid in ("", "1,,2", "0,1", "1,-2", "1,1"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(argparse.ArgumentTypeError):
                    benchmark.parse_batches(invalid)

    def test_default_matrix_stays_well_below_one_gibibyte(self):
        peak = benchmark.enforce_memory_budget(
            benchmark.K3_GEMV_CASES, (1, 2, 4), 1024 * benchmark.MIB
        )
        self.assertLess(peak, 32 * benchmark.MIB)

    def test_memory_limit_rejects_oversized_batch(self):
        with self.assertRaisesRegex(ValueError, "exceeds"):
            benchmark.enforce_memory_budget(
                benchmark.K3_GEMV_CASES, (100_000,), 1024 * benchmark.MIB
            )

    def test_projected_bytes_include_two_outputs(self):
        case = benchmark.GemvCase("tiny", 64, 32)
        expected = 64 * 16 + 64 + 3 * 32 * 4 + 2 * 3 * 64 * 4
        self.assertEqual(benchmark.projected_tensor_bytes(case, 3), expected)


class TestStatistics(unittest.TestCase):
    def test_summary_reports_required_microsecond_statistics(self):
        result = benchmark.summarize_us([10, 20, 30, 40])
        self.assertEqual(result["samples"], 4)
        self.assertEqual(result["median_us"], 25)
        self.assertEqual(result["min_us"], 10)
        self.assertEqual(result["max_us"], 40)
        self.assertEqual(result["mean_us"], 25)
        self.assertEqual(result["mad_us"], 10)

    def test_speedup_is_baseline_time_divided_by_candidate_time(self):
        stats_a = benchmark.summarize_us([20, 20, 20])
        stats_b = benchmark.summarize_us([10, 10, 10])
        comparison = benchmark.compare_summaries(stats_a, stats_b)
        self.assertEqual(comparison["b_speedup_vs_a"], 2)
        self.assertEqual(comparison["b_change_percent_vs_a"], 100)
        self.assertEqual(comparison["winner"], "b")

    def test_geometric_mean(self):
        self.assertAlmostEqual(benchmark.geometric_mean([2, 8]), 4)
        with self.assertRaises(ValueError):
            benchmark.geometric_mean([1, 0])

    def test_non_finite_or_negative_samples_are_rejected(self):
        for samples in ([], [math.nan], [math.inf], [-0.1]):
            with self.subTest(samples=samples):
                with self.assertRaises(ValueError):
                    benchmark.summarize_us(samples)


if __name__ == "__main__":
    unittest.main(verbosity=2)
