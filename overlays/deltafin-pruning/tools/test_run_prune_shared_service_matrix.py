from pathlib import Path
import subprocess
import unittest


class PruneSharedServiceMatrixHarnessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = Path(__file__).with_name("run_prune_shared_service_matrix.sh")
        cls.text = cls.path.read_text()

    def test_shell_syntax(self):
        subprocess.run(["bash", "-n", str(self.path)], check=True)

    def test_sequential_modes_and_guards(self):
        self.assertIn("run_mode baseline", self.text)
        self.assertIn("run_mode lazy", self.text)
        self.assertIn("run_mode preloaded", self.text)
        self.assertIn("DELTAFIN_PROTECTED_PROCESS_PATTERN", self.text)
        self.assertIn("[k]imi_run.py", self.text)
        self.assertIn("[l]lama-server", self.text)
        self.assertIn("INVOCATION_ID", self.text)

    def test_mode_is_bound_before_result_uses_it(self):
        self.assertIn("local mode=$1\n  local result=\"$out/$mode\"", self.text)
        self.assertNotIn('local mode=$1 result="$out/$mode"', self.text)


if __name__ == "__main__":
    unittest.main()
