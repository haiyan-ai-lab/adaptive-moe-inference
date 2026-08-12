"""Static safety checks for 68-vs-66 fair matrix harness."""
from pathlib import Path
import unittest


class FairMatrixHarnessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = Path(__file__).with_name("run_prune_68_66_fair.sh").read_text()

    def test_sequential_resource_contract(self):
        for value in (
            "INVOCATION_ID",
            "protected workload appeared",
            "concurrent Kimi appeared",
            "valid_resource_and_cuda_gates == true",
            "performance_comparable == true",
            "K3_DISCOVERY_MAX_NEW=8",
        ):
            self.assertIn(value, self.text)

    def test_rotated_three_pairs(self):
        expected = (
            "run_one 1 first  68",
            "run_one 1 second 66",
            "run_one 2 first  66",
            "run_one 2 second 68",
            "run_one 3 first  68",
            "run_one 3 second 66",
        )
        for value in expected:
            self.assertIn(value, self.text)


if __name__ == "__main__":
    unittest.main()
