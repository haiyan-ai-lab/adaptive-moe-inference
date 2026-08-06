#!/usr/bin/env python3
"""Tests for fail-open Linux runtime I/O and memory telemetry."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest


TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import runtime_io_telemetry as telemetry  # noqa: E402


class TestParsers(unittest.TestCase):
    def test_proc_io_keeps_logical_and_physical_counters_separate(self):
        parsed = telemetry.parse_proc_io(
            "rchar: 12345\n"
            "wchar: 22\n"
            "syscr: 7\n"
            "read_bytes: 8192\n"
            "write_bytes: 4096\n"
        )
        self.assertEqual(parsed["rchar"], 12345)
        self.assertEqual(parsed["read_bytes"], 8192)
        self.assertIsNone(parsed["syscw"])
        self.assertIsNone(parsed["cancelled_write_bytes"])

    def test_proc_io_malformed_or_missing_fields_are_safe(self):
        parsed = telemetry.parse_proc_io(
            "rchar: not-a-number\nread_bytes:\nunknown: 99\n"
        )
        self.assertIsNone(parsed["rchar"])
        self.assertIsNone(parsed["read_bytes"])
        self.assertEqual(set(parsed), set(telemetry.PROC_IO_FIELDS))

    def test_status_and_meminfo_convert_kib_to_bytes(self):
        status = telemetry.parse_proc_status(
            "Name:\tpython\nVmHWM:\t2048 kB\nVmRSS:\t1024 kB\n"
        )
        self.assertEqual(status["vm_hwm_bytes"], 2048 * 1024)
        self.assertEqual(status["vm_rss_bytes"], 1024 * 1024)
        self.assertIsNone(status["vm_swap_bytes"])
        meminfo = telemetry.parse_meminfo(
            "MemAvailable: 4096 kB\nSwapTotal: 1024 kB\nSwapFree: 512 kB\n"
        )
        self.assertEqual(meminfo["mem_available_bytes"], 4096 * 1024)
        self.assertEqual(meminfo["swap_total_bytes"], 1024 * 1024)
        self.assertEqual(meminfo["swap_free_bytes"], 512 * 1024)

    def test_cgroup_multi_device_totals_preserve_raw_devices(self):
        parsed = telemetry.parse_cgroup_io_stat(
            "259:0 rbytes=100 wbytes=20 rios=2 wios=1\n"
            "8:16 rbytes=300 wbytes=40 rios=3 wios=4 dbytes=5\n"
        )
        self.assertEqual(parsed["device_count"], 2)
        self.assertEqual(parsed["devices"]["259:0"]["rbytes"], 100)
        self.assertEqual(parsed["devices"]["8:16"]["dbytes"], 5)
        self.assertEqual(parsed["totals"]["rbytes"], 400)
        self.assertEqual(parsed["totals"]["wbytes"], 60)
        self.assertEqual(parsed["totals"]["dbytes"], 5)

    def test_cgroup_v2_membership_parser(self):
        self.assertEqual(
            telemetry.parse_cgroup_v2_path("0::/user.slice/test.scope\n"),
            "/user.slice/test.scope",
        )
        self.assertIsNone(
            telemetry.parse_cgroup_v2_path("2:memory:/legacy\n")
        )

    def test_cgroup_key_values_ignore_malformed_and_negative_values(self):
        parsed = telemetry.parse_cgroup_key_values(
            "anon 123\nfile 456 extra\nbad nope\nnegative -1\nmissing\n"
        )
        self.assertEqual(parsed, {"anon": 123, "file": 456})


class TestSnapshotFixtures(unittest.TestCase):
    def _fixture(self, root: Path, pid: int = 4321):
        proc = root / "proc"
        cgroup = root / "cgroup"
        process = proc / str(pid)
        process.mkdir(parents=True)
        (process / "io").write_text(
            "rchar: 1000\nread_bytes: 2000\nwrite_bytes: 3000\n",
            encoding="utf-8",
        )
        (process / "status").write_text(
            "VmHWM: 10 kB\nVmRSS: 8 kB\nVmSwap: 2 kB\n",
            encoding="utf-8",
        )
        (proc / "meminfo").write_text(
            "MemAvailable: 100 kB\nSwapTotal: 50 kB\nSwapFree: 40 kB\n",
            encoding="utf-8",
        )
        (process / "cgroup").write_text(
            "0::/user.slice/test.scope\n", encoding="utf-8"
        )
        io_stat = cgroup / "user.slice" / "test.scope" / "io.stat"
        io_stat.parent.mkdir(parents=True)
        io_stat.write_text(
            "259:0 rbytes=11 wbytes=12 rios=1 wios=2\n"
            "8:0 rbytes=21 wbytes=22 rios=3 wios=4\n",
            encoding="utf-8",
        )
        (io_stat.parent / "memory.current").write_text(
            "123456\n", encoding="utf-8"
        )
        (io_stat.parent / "memory.peak").write_text(
            "234567\n", encoding="utf-8"
        )
        (io_stat.parent / "memory.swap.current").write_text(
            "4096\n", encoding="utf-8"
        )
        (io_stat.parent / "memory.events").write_text(
            "low 1\nhigh 2\noom 0\noom_kill 0\n", encoding="utf-8"
        )
        (io_stat.parent / "memory.stat").write_text(
            "anon 100000\n"
            "file 20000\n"
            "workingset_refault_file 30\n"
            "workingset_activate_file 4\n"
            "pgfault 99\n",
            encoding="utf-8",
        )
        return proc, cgroup

    def test_snapshot_reads_all_fixture_sources_and_is_json_safe(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            proc, cgroup = self._fixture(root)
            result = telemetry.snapshot(
                4321, proc_root=proc, cgroup_root=cgroup
            )
        self.assertTrue(result["available"])
        self.assertEqual(result["process_io"]["values"]["rchar"], 1000)
        self.assertEqual(result["process_io"]["values"]["read_bytes"], 2000)
        semantics = result["process_io"]["semantics"]
        self.assertFalse(semantics["rchar"]["is_physical_io"])
        self.assertEqual(
            semantics["read_bytes"]["classification"],
            "physical_read_bytes_approximation",
        )
        self.assertEqual(
            result["process_io"]["physical_read_approximation_counter"],
            "read_bytes",
        )
        self.assertEqual(
            result["process_io"]["logical_read_activity_counter"], "rchar"
        )
        self.assertEqual(
            result["process_memory"]["values"]["vm_hwm_bytes"], 10 * 1024
        )
        self.assertEqual(
            result["system_memory"]["values"]["mem_available_bytes"],
            100 * 1024,
        )
        self.assertEqual(result["cgroup_v2_io"]["totals"]["rbytes"], 32)
        cgroup_memory = result["cgroup_v2_memory"]
        self.assertTrue(cgroup_memory["available"])
        self.assertEqual(cgroup_memory["values"]["current_bytes"], 123456)
        self.assertEqual(cgroup_memory["values"]["peak_bytes"], 234567)
        self.assertEqual(cgroup_memory["values"]["swap_current_bytes"], 4096)
        self.assertEqual(cgroup_memory["events"]["values"]["high"], 2)
        self.assertEqual(cgroup_memory["stat"]["values"]["anon"], 100000)
        self.assertEqual(cgroup_memory["stat"]["values"]["file"], 20000)
        self.assertEqual(
            cgroup_memory["stat"]["values"]["workingset_refault_file"],
            30,
        )
        self.assertEqual(
            cgroup_memory["stat"]["values"]["workingset_activate_file"],
            4,
        )
        json.dumps(result)

    def test_cgroup_memory_missing_files_and_fields_are_structured(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            proc, cgroup = self._fixture(root)
            group = cgroup / "user.slice" / "test.scope"
            (group / "memory.peak").unlink()
            (group / "memory.stat").write_text(
                "anon 7\nfile malformed\n", encoding="utf-8"
            )
            result = telemetry.snapshot(
                4321, proc_root=proc, cgroup_root=cgroup
            )
        memory = result["cgroup_v2_memory"]
        self.assertTrue(memory["available"])
        self.assertFalse(memory["gauges"]["peak_bytes"]["available"])
        self.assertIn(
            "FileNotFoundError", memory["gauges"]["peak_bytes"]["error"]
        )
        self.assertFalse(memory["stat"]["fields"]["file"]["available"])
        self.assertEqual(
            memory["stat"]["fields"]["file"]["error"],
            "field unavailable",
        )
        self.assertIn("file", memory["stat"]["missing_fields"])
        self.assertIn("workingset_refault_file", memory["stat"]["missing_fields"])
        json.dumps(result)

    def test_snapshot_missing_files_fails_open_per_section(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = telemetry.snapshot(
                9999,
                proc_root=root / "missing-proc",
                cgroup_root=root / "missing-cgroup",
            )
        self.assertFalse(result["available"])
        self.assertFalse(result["process_io"]["available"])
        self.assertIn("FileNotFoundError", result["process_io"]["error"])
        self.assertFalse(result["cgroup_v2_io"]["available"])
        self.assertFalse(result["cgroup_v2_memory"]["available"])
        json.dumps(result)

    def test_snapshot_partial_fields_remain_available(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            proc = root / "proc"
            process = proc / "71"
            process.mkdir(parents=True)
            (process / "io").write_text("rchar: 9\n", encoding="utf-8")
            result = telemetry.snapshot(
                71, proc_root=proc, cgroup_root=root / "cgroup"
            )
        self.assertTrue(result["available"])
        self.assertTrue(result["process_io"]["available"])
        self.assertEqual(result["process_io"]["values"]["rchar"], 9)
        self.assertIn("read_bytes", result["process_io"]["missing_fields"])

    def test_invalid_pid_fails_open(self):
        result = telemetry.snapshot(-1)
        self.assertFalse(result["available"])
        self.assertIn("pid must be positive", result["error"])


class TestDelta(unittest.TestCase):
    @staticmethod
    def _snap(
        *,
        rchar,
        read_bytes,
        cgroup_rbytes=0,
        memory_current=100,
        memory_peak=120,
        swap_current=0,
        memory_high=0,
        stat_anon=80,
        stat_file=20,
        stat_refault=0,
        stat_activate=0,
    ):
        return {
            "pid": os.getpid(),
            "process_io": {
                "values": {
                    "rchar": rchar,
                    "read_bytes": read_bytes,
                    "wchar": 0,
                    "syscr": 0,
                    "syscw": 0,
                    "write_bytes": 0,
                }
            },
            "process_memory": {
                "values": {
                    "vm_hwm_bytes": 100,
                    "vm_rss_bytes": 80,
                    "vm_swap_bytes": 0,
                }
            },
            "system_memory": {
                "values": {
                    "mem_available_bytes": 1000,
                    "swap_total_bytes": 500,
                    "swap_free_bytes": 400,
                }
            },
            "cgroup_v2_io": {"totals": {"rbytes": cgroup_rbytes}},
            "cgroup_v2_memory": {
                "values": {
                    "current_bytes": memory_current,
                    "peak_bytes": memory_peak,
                    "swap_current_bytes": swap_current,
                },
                "events": {"values": {"high": memory_high}},
                "stat": {
                    "values": {
                        "anon": stat_anon,
                        "file": stat_file,
                        "workingset_refault_file": stat_refault,
                        "workingset_activate_file": stat_activate,
                    }
                },
            },
        }

    def test_delta_separates_logical_and_physical_read_evidence(self):
        before = self._snap(rchar=100, read_bytes=1000, cgroup_rbytes=500)
        after = self._snap(rchar=175, read_bytes=1120, cgroup_rbytes=550)
        result = telemetry.delta(before, after)
        counters = result["process_io"]["counters"]
        self.assertEqual(counters["rchar"]["delta"], 75)
        self.assertEqual(counters["read_bytes"]["delta"], 120)
        self.assertFalse(counters["rchar"]["semantics"]["is_physical_io"])
        self.assertTrue(counters["read_bytes"]["semantics"]["is_physical_io"])
        self.assertEqual(
            result["process_io"]["physical_read_approximation_counter"],
            "read_bytes",
        )
        self.assertEqual(result["cgroup_v2_io"]["totals"]["rbytes"]["delta"], 50)

    def test_delta_reports_cgroup_memory_gauges_events_and_workingset(self):
        before = self._snap(
            rchar=1,
            read_bytes=2,
            memory_current=100,
            memory_peak=200,
            swap_current=10,
            memory_high=2,
            stat_anon=70,
            stat_file=30,
            stat_refault=5,
            stat_activate=3,
        )
        after = self._snap(
            rchar=2,
            read_bytes=4,
            memory_current=125,
            memory_peak=240,
            swap_current=0,
            memory_high=3,
            stat_anon=90,
            stat_file=35,
            stat_refault=9,
            stat_activate=4,
        )
        result = telemetry.delta(before, after)["cgroup_v2_memory"]
        self.assertEqual(result["gauges"]["current_bytes"]["change"], 25)
        self.assertEqual(result["gauges"]["swap_current_bytes"]["change"], -10)
        self.assertEqual(result["events"]["high"]["delta"], 1)
        self.assertEqual(result["stat"]["anon"]["change"], 20)
        self.assertEqual(
            result["stat"]["workingset_refault_file"]["delta"], 4
        )

    def test_counter_decrease_is_detected_and_never_negative(self):
        before = self._snap(rchar=1000, read_bytes=2000)
        after = self._snap(rchar=10, read_bytes=20)
        result = telemetry.delta(before, after)
        for field in ("rchar", "read_bytes"):
            counter = result["process_io"]["counters"][field]
            self.assertEqual(counter["delta"], 0)
            self.assertTrue(counter["reset_detected"])

    def test_missing_counter_is_unavailable_not_fabricated(self):
        before = self._snap(rchar=None, read_bytes=100)
        after = self._snap(rchar=50, read_bytes=None)
        result = telemetry.delta(before, after)
        for field in ("rchar", "read_bytes"):
            counter = result["process_io"]["counters"][field]
            self.assertFalse(counter["available"])
            self.assertIsNone(counter["delta"])

    def test_malformed_delta_input_fails_open(self):
        result = telemetry.delta(None, {"pid": 2})
        self.assertFalse(result["available"])
        self.assertIsNotNone(result["error"])
        json.dumps(result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
