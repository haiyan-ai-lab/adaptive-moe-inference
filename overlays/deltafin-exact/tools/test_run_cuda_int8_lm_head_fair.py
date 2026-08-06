#!/usr/bin/env python3
"""Static contract tests for the packed INT8 LM-head full-model campaign."""

from pathlib import Path
import unittest


SCRIPT = Path(__file__).with_name("run_cuda_int8_lm_head_fair.sh")


class FairCampaignScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = SCRIPT.read_text(encoding="utf-8")

    def test_resource_and_exactness_gates_are_present(self):
        for fragment in (
            "MemorySwapMax=0",
            "memory.swap.max",
            "MemAvailable below 48 GiB",
            "DELTAFIN_PROTECTED_PROCESS_PATTERN",
            "kimi_run.py",
            "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=1",
            "K3_REQUIRE_EXACT_FULL_MOE=1",
            "--expect-token-ids",
            "--expect-text",
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, self.source)

    def test_only_head_representation_changes(self):
        self.assertIn("K3_INT8_LM_HEAD=0", self.source)
        self.assertIn("K3_INT8_LM_HEAD=1", self.source)
        self.assertIn("K3_CUDA_EXPERT_CACHE=368", self.source)
        self.assertIn("--order rotate", self.source)
        self.assertIn("--reps 3", self.source)
        self.assertIn("K3_CUDA_INT8_GEMV_WARPS=${warps}", self.source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
