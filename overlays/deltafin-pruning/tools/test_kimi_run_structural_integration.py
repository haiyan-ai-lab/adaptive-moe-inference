"""Static contract: structural pruning reaches K3 execution before spine I/O."""
from pathlib import Path
import unittest


class KimiRunStructuralIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = Path(__file__).with_name("kimi_run.py").read_text()

    def test_plan_is_explicit_and_approximate(self):
        self.assertIn("STRUCTURAL_PLAN = structural_pruning_policy.structural_plan(", self.text)
        self.assertIn(
            'PRUNE_MODE in {"topk", "adaptive", "structural", "structural_topk", "structural_layer_topk"}',
            self.text,
        )
        self.assertIn('PRUNE_MODE in {"topk", "structural_topk"}', self.text)
        self.assertIn('"structural_pruning": (', self.text)

    def test_skipped_layers_precede_spine_readahead_and_compute(self):
        start = self.text.index("def forward_pass(")
        body = self.text[start:]
        skip = body.index("if i not in active_layers:")
        read = body.index("read_ahead.take(i)")
        call = body.index("hidden, block_residual = layer(")
        self.assertLess(skip, read)
        self.assertLess(skip, call)
        self.assertIn("STRUCTURAL_RUNTIME.record_layer_skip(i)", body)

    def test_speculative_state_inventory_uses_the_active_structural_roster(self):
        self.assertIn(
            "tuple(STRUCTURAL_PLAN.active_layers)", self.text
        )
        self.assertIn(
            "i for i in _SPEC_ACTIVE_LAYER_IDS if config.is_kda_layer(i)",
            self.text,
        )
        self.assertIn(
            "i for i in _SPEC_ACTIVE_LAYER_IDS if not config.is_kda_layer(i)",
            self.text,
        )

    def test_dspark_taps_are_post_layer_and_optional(self):
        start = self.text.index("def forward_pass(")
        body = self.text[start:]
        call = body.index("hidden, block_residual = layer(")
        tap = body.index("target_tap_capture.capture(i, hidden)")
        dematerialize = body.index("dematerialize(layer)")
        self.assertLess(call, tap)
        self.assertLess(tap, dematerialize)
        self.assertIn('uag_mode == "native-dspark"', self.text)

    def test_native_runtime_disable_stops_future_python_proposals(self):
        start = self.text.index("draft_decision = commit(")
        body = self.text[start:]
        disabled = body.index('"proposals_enabled"')
        stop = body.index("uag_active = False")
        self.assertLess(disabled, stop)


if __name__ == "__main__":
    unittest.main()
