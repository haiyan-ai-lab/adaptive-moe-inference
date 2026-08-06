import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import summarize_prune_shared_service_matrix as subject


def _request(index, phase, scale=1.0):
    return {
        "request_index": index, "phase": phase,
        "output_tokens": 10,
        "ttft_seconds": 100.0 * scale, "total_seconds": 200.0 * scale,
        "decode_tps": 0.10 / scale, "e2e_output_tps": 0.05 / scale,
        "physical_read_bytes_per_token": 80_000_000_000 * scale,
        "preload_wait_seconds": 30.0 * scale,
        "gpu_duty": {
            "sample_count": 100,
            "sm_avg_percent": 30.0,
            "sm_below_25_fraction": 0.6,
            "power_avg_watts": 22.0,
        },
    }


class SummarizePruneSharedServiceMatrixTest(unittest.TestCase):
    def test_preloaded_steady_gain_advances(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            phases = ("cold", "same", "cross-domain", "return")
            for mode, scale in (("baseline", 1.0), ("lazy", 0.95), ("preloaded", 0.90)):
                target = root / mode
                target.mkdir()
                status = {
                    "resident_bytes": subject.REQUIRED_SHARED_BYTES,
                    "entries": 402, "layers": 67, "capacity_rejections": 0,
                }
                report = {
                    "schema": "deltafin.prune-shared-service-verification.v1",
                    "service_mode": mode, "valid": True, "errors": [],
                    "startup_to_ready_seconds": 10.0,
                    "prewarm": {
                        "elapsed_seconds": 4.0 if mode == "preloaded" else None,
                        "physical_read_bytes_approx": 9_000_000_000 if mode == "preloaded" else None,
                        "shared_resident": status if mode == "preloaded" else None,
                    },
                    "requests": [_request(i, phase, scale) for i, phase in enumerate(phases, 1)],
                }
                (target / "verification.json").write_text(json.dumps(report))
            report = subject.summarize(root)
        self.assertTrue(report["gates"]["advance_to_three_pairs"])
        self.assertAlmostEqual(report["steady_medians"]["e2e_tps_ratio_vs_service_baseline"], 1 / 0.9)
        self.assertGreater(report["amplification"]["baseline_ttft_fraction_median"], 0)
        self.assertGreater(report["amplification"]["decode_only_amdahl_e2e_ceiling_median"], 1)
        self.assertTrue(all(
            value is not None
            for value in report["amplification"]["predicted_output_tokens_for_5pct_e2e"].values()
        ))
        self.assertIn("GPU FEED DUTY", subject.markdown(report))
        self.assertIn("Amdahl and bottleneck", subject.markdown(report))


if __name__ == "__main__":
    unittest.main()
