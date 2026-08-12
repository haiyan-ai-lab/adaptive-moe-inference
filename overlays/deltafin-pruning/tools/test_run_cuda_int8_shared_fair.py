#!/usr/bin/env python3
"""Static contract for exact shared-expert packed-INT8 fair harness."""
from pathlib import Path
import unittest


SOURCE = Path(__file__).with_name("run_cuda_int8_shared_fair.sh").read_text()


class SharedHarnessTest(unittest.TestCase):
    def test_only_shared_switch_changes(self):
        self.assertIn('K3_INT8_SHARED_EXPERTS=0', SOURCE)
        self.assertIn('K3_INT8_SHARED_EXPERTS=1', SOURCE)
        self.assertIn('--names packed-t2-shared-off packed-t2-shared-on', SOURCE)
        self.assertIn('--order rotate --reps 3', SOURCE)

    def test_exact_and_resource_contracts_exist(self):
        for value in (
            'K3_REQUIRE_EXACT_FULL_MOE=1', 'K3_MOE_TOP_K=16',
            'K3_CUDA_EXPERT_CACHE=368', 'K3_INT8_KDA_QKV=0',
            'K3_CUDA_INT8_DEQUANT=on', 'K3_INT8_SHARED_MAX_T=64',
            'MemoryMax=96G', 'MemorySwapMax=0', 'protected workload',
        ):
            self.assertIn(value, SOURCE)


if __name__ == '__main__':
    unittest.main()
