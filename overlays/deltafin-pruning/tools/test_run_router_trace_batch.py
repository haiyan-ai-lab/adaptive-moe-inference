"""Static safety contract for sequential trace collection."""
from pathlib import Path
import unittest


SOURCE = Path(__file__).with_name("run_router_trace_batch.sh").read_text()


class RouterTraceBatchTests(unittest.TestCase):
    def test_serial_protected_workload_preemption_contract(self):
        self.assertIn("pgrep -af \"$protected_workload_re\"", SOURCE)
        self.assertIn("pgrep -af '[k]imi_run.py'", SOURCE)
        self.assertIn("setsid env K3_TRACE_OVERRIDE=buffered", SOURCE)
        self.assertIn('kill -TERM -- "-$child"', SOURCE)
        self.assertIn("trace_child_stopped_for_protected_workload", SOURCE)

    def test_keeps_top16_and_short_quality_script(self):
        self.assertIn('"$single" 16 "$out"', SOURCE)
        self.assertIn("run_prune_topk_chat_quality_smoke.sh", SOURCE)
        self.assertIn("repetitions=${2:-1}", SOURCE)


if __name__ == "__main__":
    unittest.main()
