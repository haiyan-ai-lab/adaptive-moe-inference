"""CPU-only contract tests for structural pruning plans."""
from __future__ import annotations

import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
import structural_pruning_policy as policy


class StructuralPruningPolicyTest(unittest.TestCase):
    def test_exact_mode_has_no_structural_plan(self):
        self.assertIsNone(policy.structural_plan(total_layers=93, mode=None))

    def test_layer_counts_preserve_boundaries_and_are_deterministic(self):
        for count in (93, 92, 84, 80, 78, 76, 72, 64, 32, 24, 16):
            selected = policy.selected_active_layers(93, count)
            self.assertEqual(len(selected), count)
            self.assertEqual(selected[0], 0)
            self.assertEqual(selected[-1], 92)
            self.assertEqual(selected, policy.selected_active_layers(93, count))

    def test_bypass_is_interior_and_unique(self):
        selected = policy.selected_moe_bypass_layers(93, 23)
        self.assertEqual(len(selected), 23)
        self.assertEqual(len(set(selected)), 23)
        self.assertNotIn(0, selected)
        self.assertNotIn(92, selected)

    def test_explicit_mask_and_calibration_are_fail_closed(self):
        mask = ",".join(str(index) for index in range(15)) + ",92"
        selected = policy.selected_explicit_active_layers(93, mask)
        self.assertEqual(selected, tuple(range(15)) + (92,))
        with self.assertRaisesRegex(ValueError, "sorted and unique"):
            policy.selected_explicit_active_layers(93, "0,2,1," + ",".join(str(index) for index in range(3, 15)) + ",92")
        with self.assertRaisesRegex(ValueError, "first and final"):
            policy.selected_explicit_active_layers(93, ",".join(str(index) for index in range(1, 17)))
        full_mask = ",".join(str(index) for index in range(93))
        plan = policy.structural_plan(
            total_layers=93, explicit_active_layers=full_mask,
            calibration=True, mode="structural",
        )
        self.assertTrue(plan.calibration)
        self.assertEqual(plan.strategy, "calibration-v1")

    def test_structural_plan_is_explicit_and_rejects_overlap(self):
        plan = policy.structural_plan(
            total_layers=93, active_layers=84, moe_bypass_layers=0,
            shared_experts_kept=2, mode="structural",
        )
        self.assertEqual(len(plan.active_layers), 84)
        self.assertEqual(len(plan.skipped_layers), 9)
        self.assertEqual(plan.shared_experts_kept, 2)
        self.assertIsNotNone(policy.structural_plan(
            total_layers=93, active_layers=84, mode="structural_topk",
        ))
        compound = policy.structural_plan(
            total_layers=93, active_layers=72, moe_bypass_layers=23,
            shared_experts_kept=2, mode="structural",
        )
        self.assertTrue(set(compound.bypass_moe_layers).issubset(compound.active_layers))
        self.assertEqual(len(compound.bypass_moe_layers), 23)
        with self.assertRaisesRegex(ValueError, "explicit pruning change"):
            policy.structural_plan(total_layers=93, mode="structural")

    def test_invalid_inputs_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "ACTIVE_LAYERS"):
            policy.selected_active_layers(93, 15)
        with self.assertRaisesRegex(ValueError, "MOE_BYPASS"):
            policy.selected_moe_bypass_layers(93, 1)
        with self.assertRaisesRegex(ValueError, "SHARED"):
            policy.structural_plan(
                total_layers=93, active_layers=84, shared_experts_kept=3,
                mode="structural",
            )


if __name__ == "__main__":
    unittest.main()
