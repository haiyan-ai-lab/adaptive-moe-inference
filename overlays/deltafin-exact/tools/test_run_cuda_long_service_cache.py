#!/usr/bin/env python3
"""GPU-free contract tests for long-service cache campaign harness."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_long_service_cache as verifier


SCRIPT = Path(__file__).with_name("run_cuda_long_service_cache.sh")


class HarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = SCRIPT.read_text(encoding="utf-8")

    def test_shell_syntax(self):
        result = subprocess.run(
            ["bash", "-n", str(SCRIPT)], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_environment_is_complete_exact_contract(self):
        values = re.findall(r'^\s+"(K3_[A-Z0-9_]+=[^"]*)"$', self.source, re.MULTILINE)
        observed = dict(item.split("=", 1) for item in values)
        self.assertEqual(observed, verifier.REQUIRED_ENV)

    def test_guard_manifest_verifier_and_summary_are_mandatory(self):
        for marker in (
            "run_guarded_openai_service.py",
            "long_service_cache_oracle.json",
            "verify_long_service_cache.py",
            '"${guarded_runner}" --check-only',
            "--manifest",
            "--events-jsonl",
            "long-service-cache-verification.json",
            "--summary",
            "ROUND_SUMMARY.md",
            "benchmark_status=0",
            "verification_status=0",
            "MemoryMax=96G",
            "MemorySwapMax=0",
            "read_bytes is a physical-read approximation",
            "rchar is logical read activity",
        ):
            with self.subTest(marker=marker):
                self.assertIn(marker, self.source)

    def test_harness_does_not_manage_or_modify_user_services(self):
        self.assertNotRegex(self.source, r"systemctl\s+--user\s+(start|stop|restart)")
        self.assertNotIn("serve_openai.py", self.source)
        self.assertIn("caller must launch this harness as a user systemd service", self.source)

    def test_inherited_k3_controls_are_cleared_before_exact_env(self):
        self.assertIn("clear_inherited_performance_environment", self.source)
        self.assertIn('unset "${key}"', self.source)
        self.assertIn("K3_*|PYTORCH_*|OMP_*|MKL_*|VECLIB_*|METAL_*|MLX_*", self.source)
        self.assertLess(
            self.source.index("clear_inherited_performance_environment\n"),
            self.source.index("readonly -a exact_env=("),
        )

    def test_cli_rejects_missing_or_existing_output_before_model(self):
        env = dict(os.environ)
        env["DELTAFIN_PYTHON"] = sys.executable
        missing = subprocess.run(
            ["bash", str(SCRIPT)], capture_output=True, text=True, env=env
        )
        self.assertEqual(missing.returncode, 2)
        self.assertIn("usage:", missing.stderr)
        with tempfile.TemporaryDirectory() as directory:
            existing = subprocess.run(
                ["bash", str(SCRIPT), directory],
                capture_output=True,
                text=True,
                env=env,
            )
        self.assertEqual(existing.returncode, 2)
        self.assertIn("output directory already exists", existing.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
