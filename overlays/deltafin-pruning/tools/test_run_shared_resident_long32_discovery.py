"""GPU-free safety contract for shared-resident long-decode discovery."""
from pathlib import Path
import subprocess
import unittest


SCRIPT = Path(__file__).with_name("run_shared_resident_long32_discovery.sh")


class SharedResidentLong32RunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = SCRIPT.read_text(encoding="utf-8")

    def test_shell_syntax(self):
        result = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_contract_is_guarded_single_pair(self):
        for marker in (
            "INVOCATION_ID",
            "K3_LONG_DECODE_DISCOVERY=1",
            "K3_DISCOVERY_MAX_NEW=32",
            "K3_PREAD_NOCACHE=1",
            "K3_SHARED_RESIDENT_GB",
            "K3_REQUIRE_SHARED_RESIDENT_BYTES",
            "run_one first baseline",
            "run_one second shared",
            "analyze_residency_pair.py",
            "ratios[\"decode_tps\"] >= 1.08",
            "ratios[\"e2e_output_tps\"] >= 1.05",
        ):
            self.assertIn(marker, self.text)


if __name__ == "__main__":
    unittest.main()
