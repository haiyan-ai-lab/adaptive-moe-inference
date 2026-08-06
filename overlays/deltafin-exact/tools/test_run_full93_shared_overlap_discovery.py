#!/usr/bin/env python3
"""Static fail-closed contract for full93 shared overlap discovery."""

from pathlib import Path
import unittest


SCRIPT = Path(__file__).with_name("run_full93_shared_overlap_discovery.sh")


class Full93SharedOverlapRunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = SCRIPT.read_text(encoding="utf-8")

    def test_full_exact_model_contract(self):
        for fragment in (
            "K3_REQUIRE_EXACT_FULL_MOE=1",
            "K3_MOE_TOP_K=16",
            "K3_CUDA_EXPERT_CACHE_LAYERS=92",
            "K3_DTYPE=fp32",
            "K3_APPROX=0",
            "K3_SPEC=0",
        ):
            self.assertIn(fragment, self.text)

    def test_only_candidate_enables_resident_overlap(self):
        self.assertIn("K3_INT8_SHARED_OVERLAP=0", self.text)
        self.assertIn("K3_INT8_SHARED_OVERLAP=1", self.text)
        self.assertIn("K3_PREWARM_SHARED_RESIDENT=0", self.text)
        self.assertIn("K3_PREWARM_SHARED_RESIDENT=1", self.text)
        self.assertIn("K3_REQUIRE_SHARED_RESIDENT_BYTES=12158672896", self.text)
        self.assertIn("K3_REQUIRE_SHARED_RESIDENT_ENTRIES=552", self.text)
        self.assertIn("K3_REQUIRE_SHARED_RESIDENT_LAYERS=92", self.text)
        self.assertIn("resident-only", self.text)
        self.assertIn("overlap-only", self.text)
        self.assertIn("mode=${2:-ab}", self.text)
        self.assertIn("confirm-resident", self.text)
        self.assertIn('reps=3', self.text)
        self.assertIn('order=rotate', self.text)
        self.assertIn('--evict-flat-file-cache-dir "$root/k3-experts"', self.text)

    def test_resident_prewarm_evicts_only_duplicated_shared_file_pages(self):
        self.assertIn("K3_SHARED_RESIDENT_PREWARM_NOCACHE=1", self.text)
        self.assertIn("K3_SHARED_RESIDENT_PREWARM_NOCACHE=0", self.text)

    def test_resource_and_protected_process_gates(self):
        self.assertIn("MemoryMax=100G", self.text)
        self.assertIn("MemorySwapMax=0", self.text)
        self.assertIn("DELTAFIN_MEMORY_MAX_GIB=100", self.text)
        self.assertIn("DELTAFIN_PROTECTED_PROCESS_PATTERN", self.text)
        self.assertIn("[k]imi_run.py", self.text)

    def test_uses_grouped_prefill_winner_and_short_discovery(self):
        self.assertIn("K3_CUDA_PREFILL_GROUPED=1", self.text)
        self.assertIn("K3_CUDA_PREFILL_GROUP_SIZE=4", self.text)
        self.assertIn("K3_CUDA_PREFILL_SLOTS=4", self.text)
        self.assertIn("--tokens 6", self.text)
        self.assertIn("--warmup-steps 2", self.text)


if __name__ == "__main__":
    unittest.main()
