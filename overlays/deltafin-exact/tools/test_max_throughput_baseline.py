import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "tools/baselines/max-throughput-b4-exact.json"
ORACLE = ROOT / "tools/oracles/max-throughput-b4-exact.json"
RUNNER = ROOT / "tools/run_cuda_max_throughput_baseline.sh"


class MaxThroughputBaselineTest(unittest.TestCase):
    def test_manifest_freezes_exact_b4_contract(self):
        manifest = json.loads(MANIFEST.read_text())
        runtime = manifest["runtime"]
        self.assertEqual(manifest["name"], "max-throughput-b4-exact")
        self.assertEqual(manifest["classification"], "exact_bulk_throughput")
        self.assertEqual(runtime["blocks"], 93)
        self.assertEqual(runtime["active_blocks"], 93)
        self.assertEqual(runtime["routed_experts"], 896)
        self.assertEqual(runtime["shared_experts"], 2)
        self.assertEqual(runtime["top_k"], 16)
        self.assertFalse(runtime["approximate"])
        self.assertEqual(runtime["batch_size"], 4)
        self.assertGreaterEqual(
            manifest["frozen_evidence"]["aggregate_steady_tps"], 0.19
        )
        self.assertTrue(
            manifest["promotion_override"][
                "does_not_replace_single_stream_baseline"
            ]
        )

    def test_oracles_have_four_equal_width_rows(self):
        payload = json.loads(ORACLE.read_text())
        rows = payload["prompts"]
        self.assertEqual(len(rows), 4)
        self.assertEqual({len(row["input_token_ids"]) for row in rows}, {5})
        self.assertTrue(all(len(row["completion_token_ids"]) >= 8 for row in rows))
        self.assertEqual(len({row["prompt"] for row in rows}), 4)

    def test_runner_contains_fail_closed_resource_and_exact_gates(self):
        text = RUNNER.read_text()
        for marker in (
            'K3_APPROX=0',
            'K3_MOE_TOP_K=16',
            'K3_REQUIRE_EXACT_FULL_MOE=1',
            'K3_CUDA_PREFILL_GROUPED=1',
            'K3_CUDA_PREFILL_GROUP_SIZE=4',
            'K3_CUDA_PREFILL_SLOTS=4',
            'K3_SPINE_PRELOAD_DEPTH=2',
            'K3_INT8_LM_HEAD_MAX_T=4',
            'K3_SPEC=0',
            'global SwapFree declined',
        ):
            self.assertIn(marker, text)


if __name__ == "__main__":
    unittest.main()
