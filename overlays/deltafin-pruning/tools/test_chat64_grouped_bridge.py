import json
import pathlib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]


class Chat64GroupedBridgeTest(unittest.TestCase):
    def setUp(self):
        self.oracle = json.loads((ROOT / "tools/oracles/chat64_code_python_oracle.json").read_text())
        self.runner = (ROOT / "tools/run_chat64_grouped_bridge.sh").read_text()

    def test_oracle_is_frozen_from_completed_slow_run(self):
        self.assertEqual(self.oracle["profile"], "chat64_v1")
        self.assertEqual(len(self.oracle["completion_token_ids"]), 31)
        self.assertEqual(self.oracle["baseline"]["ttft_seconds"], 124.8527634)
        self.assertIn("context manager", self.oracle["completion_text"])

    def test_bridge_uses_required_exact_performance_contract(self):
        for required in (
            "MemoryMax=100G",
            "MemorySwapMax=0",
            "K3_CUDA_PREFILL_GROUPED=1",
            "K3_CUDA_PREFILL_GROUP_SIZE=4",
            "K3_CUDA_PREFILL_SLOTS=4",
            "K3_CUDA_PREFILL_COMPLETION_ORDER=0",
            "K3_PREAD_RING=1",
            "K3_CUDA_STAGE_SLOTS=2",
            "K3_CUDA_UPLOAD_STREAM=1",
            "K3_CUDA_UPLOAD_PROFILE=1",
            "K3_CUDA_T1_FAST=1",
            "K3_CUDA_GROUP_SIZE=4",
            "K3_MOE_TOP_K=16",
            "K3_PRUNE_LAYER_MASK=$mask",
            "--expect-token-ids",
            "--expect-text",
        ):
            self.assertIn(required, self.runner)


if __name__ == "__main__":
    unittest.main()
