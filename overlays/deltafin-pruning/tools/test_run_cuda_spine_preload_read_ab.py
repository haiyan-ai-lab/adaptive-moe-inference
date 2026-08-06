#!/usr/bin/env python3
"""GPU-free contract tests for controlled spine preload read A/B harness."""

from pathlib import Path
import os
import re
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("run_cuda_spine_preload_read_ab.sh")


class SpinePreloadReadABScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = SCRIPT.read_text(encoding="utf-8")

    def test_shell_syntax(self):
        result = subprocess.run(
            ["bash", "-n", str(SCRIPT)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_only_depth_changes_in_two_cell_matrix(self):
        match = re.search(r'^common="([^"]+)"$', self.source, re.MULTILINE)
        self.assertIsNotNone(match)
        common = dict(token.split("=", 1) for token in match.group(1).split())
        self.assertNotIn("K3_SPINE_PRELOAD_DEPTH", common)
        self.assertEqual(common["K3_CUDA_EXPERT_CACHE"], "368")
        self.assertEqual(common["K3_PREAD_NOCACHE"], "0")
        self.assertEqual(common["K3_PREAD_WORKERS"], "8")
        self.assertEqual(common["K3_PREAD_MAX_FREE"], "40")
        self.assertEqual(common["K3_PREAD_DEPTH"], "2")
        self.assertEqual(common["K3_PREAD_RING"], "0")
        self.assertEqual(common["K3_SPINE_STREAM_NOCACHE"], "1")
        self.assertEqual(common["K3_APPROX"], "0")
        self.assertEqual(common["K3_MOE_TOP_K"], "16")
        self.assertEqual(common["K3_REQUIRE_EXACT_FULL_MOE"], "1")
        self.assertEqual(common["K3_SPEC"], "1")
        self.assertEqual(common["K3_SPEC_DEPTH"], "1")
        cells = re.findall(
            r'^\s+"\$\{common\} ([^"]+)"$', self.source, re.MULTILINE
        )
        self.assertEqual(
            [dict(token.split("=", 1) for token in cell.split()) for cell in cells],
            [
                {"K3_SPINE_PRELOAD_DEPTH": "1"},
                {"K3_SPINE_PRELOAD_DEPTH": "2"},
            ],
        )

    def test_campaign_is_guarded_rotated_and_keep_going(self):
        for marker in (
            '"${python_bin}" "${guarded_runner}" --check-only',
            '--runner "${guarded_runner}"',
            "--names read-ab-depth1 read-ab-depth2",
            "--order rotate",
            "--reps 3",
            "--tokens 17",
            "--warmup-steps 2",
            "--timeout 1800",
            "--keep-going",
            '"${python_bin}" "${summarizer}" "${output_dir}"',
            '"${output_dir}/spine-read-ab-evidence.json"',
            '"${output_dir}/ROUND_SUMMARY.md"',
        ):
            with self.subTest(marker=marker):
                self.assertIn(marker, self.source)

    def test_oracle_and_resource_gates(self):
        self.assertIn(
            "readonly expect_token_ids='[17374,13,646,606,142957,37092,387,"
            "7081,306,17374,13,646,14715,91527,16575,387,1280]'",
            self.source,
        )
        self.assertIn(
            "readonly expect_text=' Paris. The Eiffel Tower is located in Paris. "
            "The Louvre Museum is also'",
            self.source,
        )
        for marker in (
            "[k]imi_run.py",
            "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}",
            "MemAvailable below 64 GiB",
            "MemoryMax=96G",
            "memory.swap.max=0",
            "clear_inherited_k3_environment",
            "read_bytes approximates physical reads; rchar is logical I/O only",
            "per-run cgroup io.stat is not used",
            "kernel page cache is not dropped",
        ):
            with self.subTest(marker=marker):
                self.assertIn(marker, self.source)
        self.assertNotIn("drop_caches", self.source)
        self.assertNotIn("systemctl --user start", self.source)
        self.assertNotIn("systemctl --user restart", self.source)
        self.assertNotIn("systemctl --user stop", self.source)

    def test_cli_rejects_missing_and_existing_output_without_model_execution(self):
        env = dict(os.environ)
        env["DELTAFIN_PYTHON"] = sys.executable
        missing = subprocess.run(
            ["bash", str(SCRIPT)],
            check=False,
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(missing.returncode, 2)
        self.assertIn("usage:", missing.stderr)

        with tempfile.TemporaryDirectory() as existing:
            rejected = subprocess.run(
                ["bash", str(SCRIPT), existing],
                check=False,
                capture_output=True,
                text=True,
                env=env,
            )
        self.assertEqual(rejected.returncode, 2)
        self.assertIn("output directory already exists", rejected.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
