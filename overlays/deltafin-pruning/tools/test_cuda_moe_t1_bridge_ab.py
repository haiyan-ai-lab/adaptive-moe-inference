#!/usr/bin/env python3
"""CPU-only helper tests for the CUDA T=1 bridge A/B benchmark."""

from __future__ import annotations

import argparse
import math
import os
import sys
import unittest


TOOLS = os.path.dirname(os.path.abspath(__file__))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import cuda_moe_t1_bridge_ab as benchmark  # noqa: E402


class TestArgumentsAndMemory(unittest.TestCase):
    def test_warmup_requires_at_least_twenty(self):
        self.assertEqual(benchmark.warmup_count("20"), 20)
        self.assertEqual(benchmark.warmup_count("100"), 100)
        for invalid in ("19", "0", "-1", "many"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(argparse.ArgumentTypeError):
                    benchmark.warmup_count(invalid)

    def test_sixteen_expert_projection_is_below_one_gibibyte(self):
        projection = benchmark.enforce_memory_budget(1024 * benchmark.MIB)
        self.assertLess(
            projection["projected_combined_peak"], 1024 * benchmark.MIB
        )
        self.assertEqual(
            projection["host_raw_experts"],
            benchmark.EXPERT_COUNT * benchmark.EXPERT_SPAN,
        )
        self.assertEqual(
            projection["device_expert_cache"],
            benchmark.EXPERT_COUNT * benchmark.EXPERT_SPAN,
        )

    def test_memory_limit_is_strict(self):
        peak = benchmark.projected_memory_bytes()["projected_combined_peak"]
        with self.assertRaisesRegex(ValueError, "not below"):
            benchmark.enforce_memory_budget(peak)

    def test_sparse_recipe_is_deterministic_and_finite(self):
        first = [benchmark.sparse_codes(7, i)
                 for i in range(benchmark.EXPERT_COUNT)]
        second = [benchmark.sparse_codes(7, i)
                  for i in range(benchmark.EXPERT_COUNT)]
        self.assertEqual(first, second)
        self.assertTrue(all(1 <= code <= 7
                            for triple in first for code in triple))


class TestStatisticsAndCounters(unittest.TestCase):
    def test_summary_reports_required_microseconds(self):
        stats = benchmark.summarize_us([10, 20, 30, 40])
        self.assertEqual(stats["samples"], 4)
        self.assertEqual(stats["median_us"], 25)
        self.assertEqual(stats["min_us"], 10)
        self.assertEqual(stats["max_us"], 40)
        self.assertEqual(stats["mean_us"], 25)
        self.assertEqual(stats["mad_us"], 10)

    def test_speedup_direction(self):
        generic = benchmark.summarize_us([20, 20, 20])
        fast = benchmark.summarize_us([10, 10, 10])
        result = benchmark.speedup(generic, fast)
        self.assertEqual(result["fast_speedup_vs_generic"], 2)
        self.assertEqual(result["fast_change_percent_vs_generic"], 100)
        self.assertEqual(result["winner"], "fast")

    def test_counter_delta_and_expected_paths(self):
        before = {field: 10 for field in benchmark.COUNTER_FIELDS}
        after = dict(before)
        expected_per_mode = 22
        after.update(
            calls=10 + 44,
            routes=10 + 44 * benchmark.EXPERT_COUNT,
            hits=10 + 44 * benchmark.EXPERT_COUNT,
            t1_fast_calls=10 + expected_per_mode,
            generic_calls=10 + expected_per_mode,
        )
        delta = benchmark.counter_delta(before, after)
        benchmark.validate_path_counters(delta, expected_per_mode)
        self.assertEqual(delta["calls"], 44)

    def test_bad_path_counter_is_rejected(self):
        delta = {field: 0 for field in benchmark.COUNTER_FIELDS}
        with self.assertRaisesRegex(ValueError, "unexpected bridge counters"):
            benchmark.validate_path_counters(delta, 1)

    def test_invalid_samples_are_rejected(self):
        for samples in ([], [math.nan], [math.inf], [-0.1]):
            with self.subTest(samples=samples):
                with self.assertRaises(ValueError):
                    benchmark.summarize_us(samples)


if __name__ == "__main__":
    unittest.main(verbosity=2)
