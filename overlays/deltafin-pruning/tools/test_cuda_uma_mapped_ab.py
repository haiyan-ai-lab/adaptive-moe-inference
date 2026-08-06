import importlib.util
from pathlib import Path
import unittest


MODULE_PATH = Path(__file__).with_name("cuda_uma_mapped_ab.py")
SPEC = importlib.util.spec_from_file_location("cuda_uma_mapped_ab", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class CudaUmaMappedHelpersTests(unittest.TestCase):
    def test_layout_is_exact_contiguous_span(self):
        MODULE.validate_layout()
        self.assertEqual(
            sum(nbytes for _name, _offset, nbytes in MODULE.LAYOUT),
            MODULE.EXPERT_SPAN,
        )

    def test_layout_rejects_gap(self):
        with self.assertRaises(ValueError):
            MODULE.validate_layout((("a", 0, 4), ("b", 5, 3)), 7)

    def test_projection_scales_both_residency_modes(self):
        one = MODULE.projected_memory_bytes(1)
        sixteen = MODULE.projected_memory_bytes(16)
        self.assertEqual(one["mapped_slots"], MODULE.EXPERT_SPAN)
        self.assertEqual(sixteen["mapped_slots"], 16 * MODULE.EXPERT_SPAN)
        self.assertEqual(sixteen["device_slots"], 16 * MODULE.EXPERT_SPAN)
        self.assertGreater(
            sixteen["projected_combined_peak"],
            one["projected_combined_peak"],
        )

    def test_projection_scales_top16_staging_and_outputs(self):
        one = MODULE.projected_memory_bytes(16, 1)
        top16 = MODULE.projected_memory_bytes(16, 16)
        self.assertEqual(
            top16["pinned_stage"], 16 * MODULE.EXPERT_SPAN
        )
        self.assertEqual(
            top16["activation_and_outputs"],
            16 * one["activation_and_outputs"],
        )

    def test_sample_slots_preserve_route_order_and_rotate(self):
        self.assertEqual(
            MODULE.sample_slot_indices(0, 32, 16), tuple(range(16))
        )
        self.assertEqual(
            MODULE.sample_slot_indices(1, 32, 16), tuple(range(16, 32))
        )
        wrapped = MODULE.sample_slot_indices(1, 20, 16)
        self.assertEqual(wrapped[:4], (16, 17, 18, 19))
        self.assertEqual(wrapped[4:], tuple(range(12)))
        self.assertEqual(len(set(wrapped)), 16)

    def test_experts_per_sample_validation(self):
        MODULE.validate_experts_per_sample(16, 16)
        with self.assertRaises(ValueError):
            MODULE.validate_experts_per_sample(15, 16)
        with self.assertRaises(ValueError):
            MODULE.validate_experts_per_sample(16, 0)

    def test_fixed_router_weights_are_deterministic_fp32(self):
        self.assertEqual(MODULE.fixed_router_weights(1), (1.0,))
        first = MODULE.fixed_router_weights(16)
        second = MODULE.fixed_router_weights(16)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 16)
        self.assertTrue(all(left < right for left, right in zip(first, first[1:])))
        self.assertAlmostEqual(sum(first), 1.0, places=6)

    def test_ordered_route_combine_runs_on_cpu_in_slot_order(self):
        import torch

        expert_outputs = [
            torch.full((1, 4), float(slot + 1), dtype=torch.float32)
            for slot in range(16)
        ]
        weights = torch.tensor(
            MODULE.fixed_router_weights(16), dtype=torch.float32
        )
        expected = torch.zeros_like(expert_outputs[0])
        for slot in range(16):
            expected.addcmul_(
                expert_outputs[slot], weights[slot].reshape(1, 1)
            )
        actual = MODULE.ordered_route_combine(
            torch, expert_outputs, weights
        )
        self.assertTrue(torch.equal(actual, expected))
        reversed_actual = MODULE.ordered_route_combine(
            torch, list(reversed(expert_outputs)), weights
        )
        self.assertFalse(torch.equal(actual, reversed_actual))

        singleton = torch.ones((1, 4), dtype=torch.float32)
        singleton_result = MODULE.ordered_route_combine(
            torch, [singleton], torch.tensor([1.0], dtype=torch.float32)
        )
        self.assertIs(singleton_result, singleton)

    def test_group_bitwise_checks_each_tensor_and_combination(self):
        import torch

        def outputs(seed):
            return (
                torch.full((1, 3), seed, dtype=torch.float32),
                torch.full((1, 3), seed + 1, dtype=torch.float32),
                torch.full((1, 4), seed + 2, dtype=torch.float32),
            )

        left = [outputs(1.0), outputs(4.0)]
        right = [tuple(value.clone() for value in row) for row in left]
        left_combined = left[0][2] + left[1][2]
        right_combined = right[0][2] + right[1][2]
        exact = MODULE._group_bitwise(
            torch, left, right, left_combined, right_combined
        )
        self.assertTrue(exact["all_equal"])
        self.assertEqual(len(exact["experts"]), 2)
        right[1][0][0, 0] += 1.0
        mismatch = MODULE._group_bitwise(
            torch, left, right, left_combined, right_combined
        )
        self.assertFalse(mismatch["all_equal"])
        self.assertEqual(
            mismatch["experts"][1]["gate"]["mismatch_count"], 1
        )

    def test_summarize_rejects_invalid_and_reports_median(self):
        summary = MODULE.summarize_us([1, 3, 2])
        self.assertEqual(summary["median_us"], 2)
        with self.assertRaises(ValueError):
            MODULE.summarize_us([])
        with self.assertRaises(ValueError):
            MODULE.summarize_us([-1])

    def test_paired_ratio_uses_per_round_medians(self):
        samples = []
        for round_index, left, right in ((0, 10, 5), (1, 12, 6)):
            samples.extend([
                {"round": round_index, "arm": "old", "wall_us": left},
                {"round": round_index, "arm": "old", "wall_us": left},
                {"round": round_index, "arm": "new", "wall_us": right},
                {"round": round_index, "arm": "new", "wall_us": right},
            ])
        result = MODULE.paired_ratios(samples, "old", "new", "wall_us")
        self.assertEqual(result["ratio"]["samples"], 2)
        self.assertEqual(result["ratio"]["median"], 2)

    def test_paired_ratio_rejects_missing_arm(self):
        with self.assertRaises(ValueError):
            MODULE.paired_ratios(
                [{"round": 0, "arm": "old", "wall_us": 10}],
                "old", "new", "wall_us",
            )

    def test_cli_rejects_zero_slots(self):
        with self.assertRaises(SystemExit):
            MODULE.parse_args([
                "--hostmap-library", "/tmp/a.so",
                "--expert-dir", "/tmp/experts",
                "--slots", "0",
            ])

    def test_cli_defaults_to_one_expert_and_accepts_top16(self):
        default = MODULE.parse_args([
            "--hostmap-library", "/tmp/a.so",
            "--expert-dir", "/tmp/experts",
            "--slots", "16",
        ])
        self.assertEqual(default.experts_per_sample, 1)
        top16 = MODULE.parse_args([
            "--hostmap-library", "/tmp/a.so",
            "--expert-dir", "/tmp/experts",
            "--slots", "16",
            "--experts-per-sample", "16",
        ])
        self.assertEqual(top16.experts_per_sample, 16)

    def test_cli_rejects_more_experts_than_slots(self):
        with self.assertRaises(SystemExit):
            MODULE.parse_args([
                "--hostmap-library", "/tmp/a.so",
                "--expert-dir", "/tmp/experts",
                "--slots", "15",
                "--experts-per-sample", "16",
            ])


if __name__ == "__main__":
    unittest.main()
