#!/usr/bin/env python3
"""Static contract for guarded multi-prompt T1 oracle collection."""
from pathlib import Path
import unittest


SOURCE = Path(__file__).with_name(
    "run_cuda_multi_prompt_oracle_collection.sh"
).read_text()


class OracleCollectorContractTest(unittest.TestCase):
    def test_exact_prompt_set_and_fresh_confirmation(self):
        for prompt_id in ("zh-daily", "en-daily", "code", "math", "research"):
            self.assertIn(prompt_id, SOURCE)
        self.assertIn("--names t1-oracle --reps 2 --order fixed", SOURCE)
        self.assertIn("K3_SPEC=0", SOURCE)
        self.assertIn("K3_INT8_LM_HEAD=0", SOURCE)
        self.assertIn("K3_MOE_TOP_K=16", SOURCE)
        self.assertIn("K3_REQUIRE_EXACT_FULL_MOE=1", SOURCE)

    def test_resource_and_isolation_contract(self):
        for value in (
            "MemoryMax=96G", "MemorySwapMax=0", "protected MusicGen",
            "refusing Kimi overlap", "MemAvailable below 64 GiB",
            "K3_CUDA_EXPERT_CACHE=0", "K3_SPINE_PRELOAD_DEPTH=2",
        ):
            self.assertIn(value, SOURCE)


if __name__ == "__main__":
    unittest.main()
