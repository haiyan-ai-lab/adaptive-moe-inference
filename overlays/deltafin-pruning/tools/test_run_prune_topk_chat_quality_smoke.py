"""Static safety contract for short chat-template Top-K quality smokes."""
from pathlib import Path
import unittest


SOURCE = Path(__file__).with_name("run_prune_topk_chat_quality_smoke.sh").read_text()


class PruneTopKChatQualitySmokeTests(unittest.TestCase):
    def test_is_explicit_approximate_chat_contract(self):
        self.assertIn("K3_PRUNE_MODE=topk", SOURCE)
        self.assertIn("K3_MOE_TOP_K=$top_k", SOURCE)
        self.assertIn("--chat --chat-no-thinking", SOURCE)
        self.assertIn("max_new=${K3_PRUNE_MAX_NEW:-20}", SOURCE)
        self.assertIn("K3_PRUNE_MAX_NEW must be an integer in [6,20]", SOURCE)
        self.assertIn("--max-new \"$max_new\"", SOURCE)
        self.assertNotIn("K3_REQUIRE_EXACT_FULL_MOE=1", SOURCE)

    def test_keeps_resource_and_protected_workload_gates(self):
        self.assertIn("protected workload", SOURCE)
        self.assertIn("MemAvailable below 64 GiB", SOURCE)
        self.assertIn("K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=1", SOURCE)

    def test_adaptive_mode_keeps_top16_candidate_contract(self):
        self.assertIn("K3_PRUNE_MODE_OVERRIDE", SOURCE)
        self.assertIn("K3_PRUNE_MODE=adaptive K3_MOE_TOP_K=16", SOURCE)
        self.assertIn("TOP_K must be 16", SOURCE)

    def test_trace_override_is_explicit_and_validated(self):
        self.assertIn("K3_TRACE_OVERRIDE", SOURCE)
        self.assertIn("off|buffered|sync", SOURCE)
        self.assertIn("K3_TRACE=$trace_mode", SOURCE)
        self.assertIn("K3_TRACE_PATH=$out/router_trace.jsonl", SOURCE)


if __name__ == "__main__":
    unittest.main()
