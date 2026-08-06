#!/usr/bin/env python3
"""CPU-only helper tests for the CUDA T=1 scratch A/B benchmark."""

from __future__ import annotations

import argparse
import math
import os
import sys
from types import SimpleNamespace
import unittest


TOOLS = os.path.dirname(os.path.abspath(__file__))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import cuda_moe_t1_scratch_ab as benchmark  # noqa: E402


class TestScheduleArgumentsAndMemory(unittest.TestCase):
    def test_warmup_requires_ten_abba_blocks(self):
        self.assertEqual(benchmark.warmup_blocks("10"), 10)
        self.assertEqual(benchmark.warmup_blocks("30"), 30)
        for invalid in ("9", "0", "-1", "many"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(argparse.ArgumentTypeError):
                    benchmark.warmup_blocks(invalid)

    def test_abba_schedule_is_balanced_and_ordered(self):
        schedule = benchmark.abba_schedule(3)
        self.assertEqual(schedule[:4], benchmark.ABBA)
        self.assertEqual(schedule[-4:], benchmark.ABBA)
        self.assertEqual(schedule.count("scratch_off"), 6)
        self.assertEqual(schedule.count("scratch_on"), 6)
        with self.assertRaises(ValueError):
            benchmark.abba_schedule(0)

    def test_calls_per_mode_includes_checks_warmup_and_timed(self):
        self.assertEqual(benchmark.calls_per_mode(10, 25), 72)
        for invalid in ((0, 1), (1, 0), (-1, 1)):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    benchmark.calls_per_mode(*invalid)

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
            projection["scratch_arena"], 2 * benchmark.INTERMEDIATE * 4
        )

    def test_memory_limit_is_strict(self):
        peak = benchmark.projected_memory_bytes()["projected_combined_peak"]
        with self.assertRaisesRegex(ValueError, "not below"):
            benchmark.enforce_memory_budget(peak)

    def test_sparse_recipe_is_deterministic_and_finite(self):
        first = [
            benchmark.sparse_codes(7, i)
            for i in range(benchmark.EXPERT_COUNT)
        ]
        second = [
            benchmark.sparse_codes(7, i)
            for i in range(benchmark.EXPERT_COUNT)
        ]
        self.assertEqual(first, second)
        self.assertTrue(
            all(1 <= code <= 7 for triple in first for code in triple)
        )


class TestStatisticsAndCounters(unittest.TestCase):
    def test_summary_reports_required_microseconds(self):
        stats = benchmark.summarize_us([10, 20, 30, 40])
        self.assertEqual(stats["samples"], 4)
        self.assertEqual(stats["median_us"], 25)
        self.assertEqual(stats["min_us"], 10)
        self.assertEqual(stats["max_us"], 40)
        self.assertEqual(stats["mean_us"], 25)
        self.assertEqual(stats["mad_us"], 10)

    def test_scratch_comparison_direction(self):
        scratch_off = benchmark.summarize_us([20, 20, 20])
        scratch_on = benchmark.summarize_us([10, 10, 10])
        result = benchmark.scratch_comparison(scratch_off, scratch_on)
        self.assertEqual(result["scratch_on_speedup_vs_off"], 2)
        self.assertEqual(result["scratch_on_change_percent_vs_off"], 100)
        self.assertEqual(result["winner"], "scratch_on")

    def test_counter_delta_and_expected_paths(self):
        before = {field: 10 for field in benchmark.COUNTER_FIELDS}
        after = dict(before)
        expected_per_mode = 72
        total = 2 * expected_per_mode
        after.update(
            calls=10 + total,
            routes=10 + total * benchmark.EXPERT_COUNT,
            hits=10 + total * benchmark.EXPERT_COUNT,
            t1_fast_calls=10 + total,
            t1_scratch_calls=10 + expected_per_mode,
        )
        delta = benchmark.counter_delta(before, after)
        benchmark.validate_path_counters(delta, expected_per_mode)
        self.assertEqual(delta["t1_scratch_calls"], expected_per_mode)

    def test_bad_scratch_counter_is_rejected(self):
        expected_per_mode = 2
        total = 2 * expected_per_mode
        delta = {field: 0 for field in benchmark.COUNTER_FIELDS}
        delta.update(
            calls=total,
            routes=total * benchmark.EXPERT_COUNT,
            hits=total * benchmark.EXPERT_COUNT,
            t1_fast_calls=total,
            t1_scratch_calls=expected_per_mode - 1,
        )
        with self.assertRaisesRegex(ValueError, "t1_scratch_calls"):
            benchmark.validate_path_counters(delta, expected_per_mode)

    def test_invalid_samples_are_rejected(self):
        for samples in ([], [math.nan], [math.inf], [-0.1]):
            with self.subTest(samples=samples):
                with self.assertRaises(ValueError):
                    benchmark.summarize_us(samples)


class TestModeIsolation(unittest.TestCase):
    def test_fixed_fast_and_scratch_toggle_restore_original_flags(self):
        cuda_moe = SimpleNamespace(T1_FAST=False, T1_SCRATCH=True)
        with benchmark.fixed_t1_fast(cuda_moe):
            self.assertIs(cuda_moe.T1_FAST, True)
            self.assertIs(cuda_moe.T1_SCRATCH, False)
            with benchmark.selected_scratch_mode(cuda_moe, True):
                self.assertIs(cuda_moe.T1_FAST, True)
                self.assertIs(cuda_moe.T1_SCRATCH, True)
            self.assertIs(cuda_moe.T1_FAST, True)
            self.assertIs(cuda_moe.T1_SCRATCH, False)
        self.assertIs(cuda_moe.T1_FAST, False)
        self.assertIs(cuda_moe.T1_SCRATCH, True)

    def test_scratch_toggle_rejects_fast_path_drift(self):
        cuda_moe = SimpleNamespace(T1_FAST=False, T1_SCRATCH=False)
        with self.assertRaisesRegex(benchmark.BenchmarkError, "T1_FAST changed"):
            with benchmark.selected_scratch_mode(cuda_moe, True):
                self.fail("context body must not run")


if __name__ == "__main__":
    unittest.main(verbosity=2)
