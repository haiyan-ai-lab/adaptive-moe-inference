import json
import sys
import tempfile
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).parent))
from summarize_shared_resident_campaign import summarize


class SummarizeSharedResidentCampaignTests(unittest.TestCase):
    def test_promotes_three_exact_nonoverlapping_wins(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lines = ["pair\tposition\tarm\tresult_dir"]
            for pair in (1, 2, 3):
                for position, arm, tps in (
                    ("first", "baseline", 1.0 + pair * 0.001),
                    ("second", "shared", 1.1 + pair * 0.001),
                ):
                    case = root / f"p{pair}-{position}-{arm}"
                    case.mkdir()
                    payload = {
                        "valid_resource_and_cuda_gates": True,
                        "completion_token_ids": [1, 2],
                        "completion_text": "same",
                        "decode_tps": tps,
                        "ttft_seconds": 10,
                        "physical_read_bytes_per_token": 90 if arm == "shared" else 100,
                        "phase_seconds": {"preload_wait": 8 if arm == "shared" else 10},
                    }
                    (case / "summary.json").write_text(json.dumps(payload))
                    lines.append(f"{pair}\t{position}\t{arm}\t{case}")
            (root / "batch-events.tsv").write_text("\n".join(lines) + "\n")
            report = summarize(root)
        self.assertTrue(report["gates"]["promote"])
        self.assertEqual(report["tps_ratio"]["count"], 3)


if __name__ == "__main__":
    unittest.main()
