#!/usr/bin/env python3
"""Static safety contract for shared-expert CUDA microbenchmark runner."""

from __future__ import annotations

from pathlib import Path
import unittest


class TestRunnerContract(unittest.TestCase):
    def test_runner_is_guarded_and_emits_complete_evidence_bundle(self):
        script = (
            Path(__file__).with_name("run_cuda_int8_shared_expert_micro.sh")
        ).read_text(encoding="utf-8")
        self.assertIn("DELTAFIN_PROTECTED_PROCESS_PATTERN", script)
        self.assertIn("[k]imi_run.py", script)
        self.assertIn("MemAvailable", script)
        self.assertIn("SwapFree", script)
        self.assertIn("K3_CUDA_INT8_GEMV_WARPS=1", script)
        self.assertIn("cuda_int8_shared_expert_benchmark.py", script)
        self.assertIn("--output-json", script)
        self.assertIn("--output-csv", script)
        self.assertIn("summarize_cuda_int8_shared_expert_benchmark.py", script)
        self.assertIn("ROUND_SUMMARY.md", script)


if __name__ == "__main__":
    unittest.main(verbosity=2)
