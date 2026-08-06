import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze_pruning_discovery import decide


def summary(**overrides):
    value = {
        "valid_resource_and_cuda_gates": True,
        "completion_text": "ok",
        "output_tokens": 8,
        "decode_tps": 1.0,
        "physical_read_bytes_per_token": 100.0,
        "ttft_seconds": 10.0,
        "cgroup_memory_peak_bytes": 12 * 1024**3,
    }
    value.update(overrides)
    return value


class DiscoveryGateTests(unittest.TestCase):
    def test_promotes_tps_gain(self):
        result = decide(summary(), summary(decode_tps=1.06))
        self.assertTrue(result["promoted"])
        self.assertIn("decode_tps_gain", result["promotion_reasons"])

    def test_promotes_large_read_reduction(self):
        result = decide(summary(), summary(physical_read_bytes_per_token=79))
        self.assertTrue(result["promoted"])
        self.assertIn("physical_read_reduction", result["promotion_reasons"])

    def test_rejects_failed_resource_gate_even_with_speedup(self):
        result = decide(summary(), summary(decode_tps=2.0, valid_resource_and_cuda_gates=False))
        self.assertFalse(result["promoted"])
        self.assertTrue(result["rejection_reasons"])

    def test_does_not_promote_noise(self):
        result = decide(summary(), summary(decode_tps=1.02, physical_read_bytes_per_token=95))
        self.assertFalse(result["promoted"])
        self.assertEqual(result["next_step"], "record_discovery_rejected_or_paused")


if __name__ == "__main__":
    unittest.main()
