#!/usr/bin/env python3
"""CPU-only helper tests for cuda_pinned_pread_ab.py."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

TOOLS = os.path.dirname(os.path.abspath(__file__))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import cuda_pinned_pread_ab as bench


class LayoutAndPackingTests(unittest.TestCase):
    def test_real_layout_is_exact_six_part_partition(self):
        bench.validate_layout()
        self.assertEqual(len(bench.LAYOUT), 6)
        self.assertEqual(
            sum(nbytes for _name, _offset, nbytes in bench.LAYOUT),
            bench.EXPERT_SPAN,
        )

    def test_pack_segments_preserves_every_byte(self):
        layout = (("a", 0, 3), ("b", 3, 2), ("c", 5, 4))
        source = np.arange(9, dtype=np.uint8)
        destination = np.zeros_like(source)
        with mock.patch.object(np, "copyto", wraps=np.copyto) as copyto:
            bench.pack_segments(destination, source, layout)
        self.assertTrue(np.array_equal(destination, source))
        self.assertEqual(copyto.call_count, 3)

    def test_invalid_layout_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "contiguous partition"):
            bench.validate_layout((("a", 1, 2),), span=3)


class PreadTests(unittest.TestCase):
    def test_preadv_exact_fills_writable_destination(self):
        payload = bytes(range(251)) * 7
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.bin"
            path.write_bytes(payload)
            target = bytearray(len(payload))
            bench.preadv_exact(path, memoryview(target), len(payload))
        self.assertEqual(bytes(target), payload)

    def test_short_read_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "short.bin"
            path.write_bytes(b"abc")
            with self.assertRaisesRegex(IOError, "short read"):
                bench.preadv_exact(path, memoryview(bytearray(4)), 4)

    def test_hash_buffer_matches_file(self):
        payload = b"direct-pread-byte-gate" * 17
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "value.bin"
            path.write_bytes(payload)
            self.assertEqual(
                bench.sha256_buffer(bytearray(payload)), bench.sha256_file(path)
            )


class SelectionAndScheduleTests(unittest.TestCase):
    def test_selection_is_numeric_and_requires_complete_regular_files(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(
            bench, "EXPERT_SPAN", 4
        ):
            root = Path(directory)
            for name in ("L10-E2.bin", "L2-E11.bin", "L2-E3.bin"):
                (root / name).write_bytes(b"data")
            (root / "L1-E0.bin").write_bytes(b"bad")
            (root / "notes.txt").write_text("ignore", encoding="utf-8")
            selected = bench.select_expert_files(root, 3)
        self.assertEqual(
            [path.name for path in selected],
            ["L2-E3.bin", "L2-E11.bin", "L10-E2.bin"],
        )

    def test_abba_schedule_uses_one_fixed_path_per_round(self):
        paths = [Path("a.bin"), Path("b.bin")]
        schedule = list(bench.abba_schedule(2, paths))
        self.assertEqual([item[1] for item in schedule[:4]], list(bench.ABBA))
        self.assertEqual({item[2] for item in schedule[:4]}, {paths[0]})
        self.assertEqual({item[2] for item in schedule[4:]}, {paths[1]})

    def test_paired_round_comparison_keeps_abba_pairs(self):
        samples = [
            {"round": 0, "arm": "a_current", "e2e_us": 10.0},
            {"round": 0, "arm": "b_direct", "e2e_us": 5.0},
            {"round": 0, "arm": "b_direct", "e2e_us": 7.0},
            {"round": 0, "arm": "a_current", "e2e_us": 14.0},
            {"round": 1, "arm": "a_current", "e2e_us": 9.0},
            {"round": 1, "arm": "b_direct", "e2e_us": 6.0},
            {"round": 1, "arm": "b_direct", "e2e_us": 6.0},
            {"round": 1, "arm": "a_current", "e2e_us": 9.0},
        ]
        result = bench.paired_round_comparison(samples, "e2e_us")
        self.assertEqual(len(result["rounds"]), 2)
        self.assertEqual(
            result["direct_speedup_vs_current"]["median"], 1.75
        )
        self.assertEqual(result["direct_saved_us"]["median"], 4.5)

    def test_memory_projection_obeys_limit(self):
        projection = bench.enforce_memory_budget(6 * 100, span=100)
        self.assertEqual(projection["projected_combined_peak"], 500)
        with self.assertRaises(ValueError):
            bench.enforce_memory_budget(500, span=100)


class ProtectionTests(unittest.TestCase):
    def test_proc_scan_reports_k3_and_protected_workload_without_self_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for pid, command in (
                ("10", b"python\0tools/kimi_run.py\0"),
                ("11", b"python\0/protected/workload/protected-job\0"),
                ("12", b"python\0harmless.py\0"),
            ):
                proc = root / pid
                proc.mkdir()
                (proc / "cmdline").write_bytes(command)
            matches = bench.scan_protected_processes(
                root,
                own_pid=12,
                markers=("kimi_run.py", "protected-job"),
            )
        self.assertEqual([item["pid"] for item in matches], [10, 11])

    def test_protection_refuses_service_or_process(self):
        with self.assertRaisesRegex(bench.BenchmarkError, "refusing"):
            bench.require_clear_protection({
                "service": bench.PROTECTED_SERVICE,
                "service_active": True,
                "process_matches": [],
                "clear": False,
            })
        bench.require_clear_protection({
            "service": bench.PROTECTED_SERVICE,
            "service_active": False,
            "process_matches": [],
            "clear": True,
        })

    def test_run_checks_protection_before_torch_or_file_scan(self):
        args = bench.build_parser().parse_args([])
        blocked = {
            "service": bench.PROTECTED_SERVICE,
            "service_active": True,
            "process_matches": [],
            "clear": False,
        }
        with (
            mock.patch.object(bench, "protection_snapshot", return_value=blocked),
            mock.patch.object(
                bench, "select_expert_files",
                side_effect=AssertionError("must not scan files"),
            ),
        ):
            with self.assertRaises(bench.BenchmarkError):
                bench.run(args)


if __name__ == "__main__":
    unittest.main(verbosity=2)
