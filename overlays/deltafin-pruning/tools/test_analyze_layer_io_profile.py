import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).parent))
from analyze_layer_io_profile import GIB, analyze


class AnalyzeLayerIOProfileTests(unittest.TestCase):
    def test_ranks_wait_per_fixed_gib_and_sums_shared_once(self):
        summary = {
            "valid_resource_and_cuda_gates": True,
            "decode_tps": 0.1,
            "ttft_seconds": 100,
            "physical_read_bytes": 123,
            "spine_layer_io": {
                "enabled": True,
                "by_layer": {
                    "model.layers.1.": {"calls": 2, "fixed_bytes": 2 * GIB, "shared_bytes": GIB, "read_s": 2.0},
                    "model.layers.2.": {"calls": 2, "fixed_bytes": 4 * GIB, "shared_bytes": GIB, "read_s": 4.0},
                },
            },
            "expert_layer_io": {
                "enabled": True,
                "by_layer": {
                    "1": {"calls": 2, "expert_bytes": 200, "wait_ns": 2_000_000_000},
                    "2": {"calls": 2, "expert_bytes": 400, "wait_ns": 4_000_000_000},
                },
            },
            "layer_phase": {
                "enabled": True,
                "by_layer": {
                    "1": {"calls": 2, "preload_wait_s": 4.0, "resident_apply_s": 1.0, "compute_s": 6.0},
                    "2": {"calls": 2, "preload_wait_s": 2.0, "resident_apply_s": 2.0, "compute_s": 8.0},
                },
            },
        }
        report = analyze(summary, fixed_budget_gib=2)
        self.assertEqual(report["shared_resident_unique_bytes"], GIB)
        self.assertEqual(report["selected_slow_fixed_layers"], [1])
        self.assertEqual(report["selected_slow_fixed_bytes"], GIB)
        first = report["rows"][0]
        self.assertAlmostEqual(first["estimated_wait_s_per_fixed_gib"], 2.0)
        self.assertEqual(first["expert_bytes_per_call"], 100)
        self.assertAlmostEqual(first["expert_wait_s_per_call"], 1.0)

    def test_rejects_disabled_evidence(self):
        with self.assertRaisesRegex(ValueError, "spine layer telemetry"):
            analyze({
                "spine_layer_io": {"enabled": False},
                "expert_layer_io": {"enabled": True},
                "layer_phase": {"enabled": True},
            })


if __name__ == "__main__":
    unittest.main()
