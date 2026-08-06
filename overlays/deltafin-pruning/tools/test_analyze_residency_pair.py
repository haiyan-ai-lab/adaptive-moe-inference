import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).parent))
from analyze_residency_pair import compare


def _run(tps=1.0, read=100.0, wait=10.0, text="same"):
    return {
        "valid_resource_and_cuda_gates": True,
        "completion_token_ids": [1, 2],
        "completion_text": text,
        "decode_tps": tps,
        "ttft_seconds": 50.0,
        "physical_read_bytes_per_token": read,
        "phase_seconds": {"preload_wait": wait},
        "cgroup_memory_peak_bytes": 10,
        "output_tokens": 10,
        "total_seconds": 100.0,
    }


class AnalyzeResidencyPairTests(unittest.TestCase):
    def test_speed_gate_advances(self):
        result = compare(_run(), _run(tps=1.06, read=99, wait=10))
        self.assertTrue(result["gates"]["advance"])
        self.assertTrue(result["gates"]["tps_gain_at_least_5_percent"])

    def test_io_gate_requires_both_read_and_wait(self):
        result = compare(_run(), _run(tps=1.02, read=94, wait=8.9))
        self.assertTrue(result["gates"]["advance"])
        self.assertTrue(result["gates"]["read_down_5_and_preload_wait_down_10_percent"])

    def test_output_change_fails_closed(self):
        result = compare(_run(), _run(tps=2.0, read=50, wait=5, text="changed"))
        self.assertFalse(result["valid"])
        self.assertFalse(result["gates"]["advance"])

    def test_small_read_only_gain_pauses(self):
        result = compare(_run(), _run(tps=1.02, read=97, wait=9.5))
        self.assertFalse(result["gates"]["advance"])
        self.assertTrue(result["gates"]["pause_if_read_only_and_tps_below_3_percent"])

    def test_reports_e2e_and_total_ratios(self):
        baseline = _run()
        candidate = _run(tps=1.1)
        candidate["total_seconds"] = 80.0
        result = compare(baseline, candidate)
        self.assertAlmostEqual(result["ratios"]["e2e_output_tps"], 1.25)
        self.assertAlmostEqual(result["ratios"]["total_seconds"], 0.8)


if __name__ == "__main__":
    unittest.main()
