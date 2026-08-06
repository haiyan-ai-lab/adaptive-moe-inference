from pathlib import Path
import subprocess
import unittest


SCRIPT = Path(__file__).with_name("run_prune_shared_long_service.sh")


class PruneSharedLongServiceHarnessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = SCRIPT.read_text(encoding="utf-8")

    def test_shell_syntax(self):
        result = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_harness_has_resource_and_runtime_contract(self):
        for marker in (
            "INVOCATION_ID",
            "run_guarded_prune_shared_service.py",
            "verify_prune_shared_service.py",
            "K3_PRUNE_ACTIVE_LAYERS=68",
            "K3_PRUNE_LAYER_MASK=$mask68",
            "K3_MOE_TOP_K=16",
            "K3_PRUNE_SHARED_EXPERTS=2",
            "K3_SHARED_RESIDENT_GB=9",
            "K3_REQUIRE_SHARED_RESIDENT_BYTES=8854685696",
            "K3_PREAD_NOCACHE=1",
            "K3_REQUIRE_GPU_DUTY=1",
            "K3_RESPONSE_MEMO_ENTRIES=0",
            "K3_SERVER_MAX_TOKENS=10",
        ):
            self.assertIn(marker, self.text)

    def test_harness_does_not_manage_services(self):
        self.assertNotIn("systemctl", self.text)

    def test_guard_failure_skips_verifier(self):
        self.assertIn("if (( benchmark_status == 0 )); then", self.text)
        self.assertIn("verification skipped because guarded benchmark failed", self.text)


if __name__ == "__main__":
    unittest.main()
