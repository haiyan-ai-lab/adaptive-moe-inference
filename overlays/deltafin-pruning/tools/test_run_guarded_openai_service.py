#!/usr/bin/env python3
"""GPU-free tests for guarded long-lived OpenAI benchmark launcher."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_guarded_model as model_guard
import run_guarded_openai_service as service_guard


class ServiceProcessGateTests(unittest.TestCase):
    def test_existing_openai_or_long_benchmark_process_fails_closed(self):
        for argv in (
            ["python", "/repo/tools/serve_openai.py"],
            ["python", "/repo/tools/long_service_cache_benchmark.py"],
        ):
            with self.subTest(argv=argv), mock.patch.object(
                model_guard, "_process_argvs", return_value=iter([("42", argv)])
            ):
                with self.assertRaisesRegex(
                    model_guard.GuardFailure, "OpenAI/Kimi service"
                ):
                    service_guard._check_no_concurrent_service(Path("/proc"))

    def test_unrelated_process_is_ignored(self):
        with mock.patch.object(
            model_guard,
            "_process_argvs",
            return_value=iter([("42", ["python", "harmless.py"])]),
        ):
            service_guard._check_no_concurrent_service(Path("/proc"))


class GuardEvidenceTests(unittest.TestCase):
    @staticmethod
    def _clear_scan():
        return {
            "captured_at_utc": "2026-08-02T00:00:00+00:00",
            "clear": True,
            "visible_process_count": 1,
            "protected_workload_pids": [],
            "concurrent_kimi_pids": [],
            "blocked_uvm_clients": [],
            "allowed_ui_uvm_clients": [],
            "concurrent_openai_service_pids": [],
            "uvm_visibility": {
                "scope": "injected_proc_fd_scan",
                "effective_uid": os.getuid(),
                "cross_uid_complete": False,
                "visible_holder_pids": [],
                "foreign_uid_processes_not_fd_scanned": 0,
            },
        }

    def test_evidence_names_real_guard_target_and_resource_contract(self):
        scans = (self._clear_scan(), self._clear_scan())
        evidence = service_guard._build_guard_evidence(
            events_path=Path("/tmp/events.jsonl"),
            resources={
                "cgroup_path": "/user/test.service",
                "memory_max_bytes": 96 * 1024**3,
                "memory_swap_max_bytes": 0,
                "mem_available_bytes": 80 * 1024**3,
            },
            process_scans=scans,
        )
        self.assertEqual(evidence["schema"], service_guard.GUARD_SCHEMA)
        self.assertEqual(evidence["memory_max_bytes"], 96 * 1024**3)
        self.assertEqual(evidence["memory_swap_max_bytes"], 0)
        self.assertTrue(
            evidence["resolved_service_runner_path"].endswith(
                "/tools/long_service_cache_benchmark.py"
            )
        )
        self.assertTrue(evidence["checks"]["concurrent_openai_service_clear"])
        self.assertTrue(
            evidence["checks"][
                "unrelated_same_uid_nvidia_uvm_clients_clear"
            ]
        )
        self.assertTrue(evidence["checks"]["two_process_scans_clear"])
        self.assertEqual(evidence["process_scans"], list(scans))

    def test_evidence_rejects_missing_or_unclear_process_scan(self):
        resources = {
            "cgroup_path": "/user/test.service",
            "memory_max_bytes": 96 * 1024**3,
            "memory_swap_max_bytes": 0,
            "mem_available_bytes": 80 * 1024**3,
        }
        for scans in (
            (self._clear_scan(),),
            (self._clear_scan(), {**self._clear_scan(), "clear": False}),
            (
                self._clear_scan(),
                {
                    **self._clear_scan(),
                    "concurrent_openai_service_pids": [42],
                },
            ),
        ):
            with self.subTest(scans=scans), self.assertRaises(
                model_guard.GuardFailure
            ):
                service_guard._build_guard_evidence(
                    events_path=Path("/tmp/events.jsonl"),
                    resources=resources,
                    process_scans=scans,
                )

    def test_check_only_reuses_full_model_resource_gate_without_exec(self):
        fake_resources = {
            "cgroup_path": "/user/test.service",
            "memory_max_bytes": 96 * 1024**3,
            "memory_swap_max_bytes": 0,
            "mem_available_bytes": 80 * 1024**3,
        }
        order = []

        def scan(_root):
            order.append("process")
            return self._clear_scan()

        def service_scan(_root):
            order.append("service")

        def resources(_proc_root, _cgroup_root):
            order.append("resources")
            return fake_resources

        with (
            mock.patch.object(model_guard, "_acquire_lock", return_value=99),
            mock.patch.object(model_guard, "_check_processes", side_effect=scan),
            mock.patch.object(
                service_guard,
                "_check_no_concurrent_service",
                side_effect=service_scan,
            ),
            mock.patch.object(
                model_guard, "_check_resources", side_effect=resources
            ),
            mock.patch.object(os, "close"),
        ):
            self.assertEqual(service_guard.main(["--check-only"]), 0)
        self.assertEqual(
            order,
            ["process", "service", "resources", "process", "service"],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
