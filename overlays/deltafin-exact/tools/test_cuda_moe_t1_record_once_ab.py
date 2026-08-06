#!/usr/bin/env python3
"""CPU-only tests for the T=1 record-once A/B benchmark."""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace
import unittest


TOOLS = os.path.dirname(os.path.abspath(__file__))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import cuda_moe_t1_record_once_ab as benchmark  # noqa: E402


class TestScheduleAndCounters(unittest.TestCase):
    def test_abba_schedule_is_balanced(self):
        schedule = benchmark.abba_schedule(3)
        self.assertEqual(schedule[:4], benchmark.ABBA)
        self.assertEqual(schedule.count("record_once_off"), 6)
        self.assertEqual(schedule.count("record_once_on"), 6)

    def test_calls_per_mode(self):
        self.assertEqual(benchmark.calls_per_mode(10, 25), 72)
        for values in ((0, 1), (1, 0)):
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    benchmark.calls_per_mode(*values)

    def test_counter_gate_accepts_exact_record_once_split(self):
        expected_per_mode = 72
        total = 2 * expected_per_mode
        delta = {field: 0 for field in benchmark.COUNTER_FIELDS}
        delta.update(
            calls=total,
            routes=total * benchmark.EXPERT_COUNT,
            hits=total * benchmark.EXPERT_COUNT,
            t1_fast_calls=total,
            t1_record_once_calls=expected_per_mode,
        )
        benchmark.validate_path_counters(delta, expected_per_mode)

    def test_counter_gate_rejects_scratch_or_record_drift(self):
        expected_per_mode = 2
        total = 2 * expected_per_mode
        delta = {field: 0 for field in benchmark.COUNTER_FIELDS}
        delta.update(
            calls=total,
            routes=total * benchmark.EXPERT_COUNT,
            hits=total * benchmark.EXPERT_COUNT,
            t1_fast_calls=total,
            t1_record_once_calls=expected_per_mode,
            t1_scratch_calls=1,
        )
        with self.assertRaisesRegex(ValueError, "t1_scratch_calls"):
            benchmark.validate_path_counters(delta, expected_per_mode)
        delta["t1_scratch_calls"] = 0
        delta["t1_record_once_calls"] -= 1
        with self.assertRaisesRegex(ValueError, "t1_record_once_calls"):
            benchmark.validate_path_counters(delta, expected_per_mode)


class TestComparisonAndIsolation(unittest.TestCase):
    def test_comparison_direction(self):
        off = {"median_us": 20}
        on = {"median_us": 10}
        result = benchmark.record_once_comparison(off, on)
        self.assertEqual(result["record_once_on_speedup_vs_off"], 2)
        self.assertEqual(result["winner"], "record_once_on")

    def test_fixed_configuration_and_toggle_restore(self):
        cuda_moe = SimpleNamespace(
            T1_FAST=False,
            T1_SCRATCH=True,
            T1_RECORD_ONCE=True,
        )
        with benchmark.fixed_t1_configuration(cuda_moe):
            self.assertIs(cuda_moe.T1_FAST, True)
            self.assertIs(cuda_moe.T1_SCRATCH, False)
            self.assertIs(cuda_moe.T1_RECORD_ONCE, False)
            with benchmark.selected_record_once_mode(cuda_moe, True):
                self.assertIs(cuda_moe.T1_RECORD_ONCE, True)
            self.assertIs(cuda_moe.T1_RECORD_ONCE, False)
        self.assertIs(cuda_moe.T1_FAST, False)
        self.assertIs(cuda_moe.T1_SCRATCH, True)
        self.assertIs(cuda_moe.T1_RECORD_ONCE, True)

    def test_toggle_rejects_fixed_configuration_drift(self):
        cuda_moe = SimpleNamespace(
            T1_FAST=True,
            T1_SCRATCH=True,
            T1_RECORD_ONCE=False,
        )
        with self.assertRaisesRegex(benchmark.BenchmarkError, "drifted"):
            with benchmark.selected_record_once_mode(cuda_moe, True):
                self.fail("context body must not run")


if __name__ == "__main__":
    unittest.main(verbosity=2)
