import json
import pathlib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]


class Chat64QualityContractTest(unittest.TestCase):
    def setUp(self):
        self.suite = json.loads((ROOT / "tools/oracles/chat64_quality_suite.json").read_text())
        self.runner = (ROOT / "tools/run_chat64_quality_case.sh").read_text()

    def test_six_domains_and_longest_pass(self):
        self.assertEqual(self.suite["profile"], "chat64_v1")
        self.assertEqual(self.suite["max_new"], 64)
        self.assertEqual(self.suite["checkpoints"], [8, 16, 32, 50, 64])
        self.assertEqual(
            set(self.suite["domains"]),
            {"zh-daily", "en-daily", "code-python", "math-bayes", "research-rct", "long-context"},
        )
        for case in self.suite["domains"].values():
            self.assertTrue(case["prompt"])
            self.assertGreaterEqual(len(case["required_concepts"]), 2)

    def test_runner_is_fail_closed_and_uses_frozen_profile(self):
        for required in (
            "INVOCATION_ID",
            "MemoryMax=100G",
            "MemorySwapMax=0",
            "profile=chat64_v1",
            "K3_DISCOVERY_MAX_NEW=\"$max_new\"",
            "K3_QUALITY_EARLY_STOP=0",
            "validate_prune_arch_profile.py",
            "extract_quality_checkpoints.py",
            "K3_CUDA_PREFILL_GROUPED=1",
            "K3_CUDA_PREFILL_GROUP_SIZE=4",
            "K3_CUDA_PREFILL_SLOTS=4",
            "K3_PREAD_RING=1",
            "K3_CUDA_STAGE_SLOTS=2",
            "K3_CUDA_UPLOAD_STREAM=1",
        ):
            self.assertIn(required, self.runner)


if __name__ == "__main__":
    unittest.main()
