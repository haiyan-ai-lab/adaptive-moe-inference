import unittest

import numpy as np

import evaluate_w3_activation_capture as evaluate


class EvaluateW3ActivationCaptureTest(unittest.TestCase):
    def test_metric_identity(self):
        values = np.asarray([1.0, -2.0, 3.0], dtype=np.float32)
        metric = evaluate._metric(values, values.copy())
        self.assertAlmostEqual(metric["cosine"], 1.0)
        self.assertEqual(metric["nrmse"], 0.0)
        self.assertEqual(metric["max_abs_error"], 0.0)

    def test_metric_detects_error(self):
        reference = np.asarray([1.0, 2.0], dtype=np.float32)
        candidate = np.asarray([1.0, 1.0], dtype=np.float32)
        metric = evaluate._metric(reference, candidate)
        self.assertGreater(metric["nrmse"], 0.0)
        self.assertLess(metric["cosine"], 1.0)

    def test_silu_zero_and_sign(self):
        result = evaluate._silu(np.asarray([-1.0, 0.0, 1.0], np.float32))
        self.assertLess(result[0], 0.0)
        self.assertEqual(result[1], 0.0)
        self.assertGreater(result[2], 0.0)

    def test_sensitive_rows_restore_largest_calibrated_error(self):
        reference = np.asarray([
            [4.0, 0.0],
            [0.0, 1.0],
            [0.0, 2.0],
            [0.0, 3.0],
        ], dtype=np.float32)
        candidate = np.zeros_like(reference)
        calibration = np.asarray([[1.0, 0.0]], dtype=np.float32)
        retained = evaluate.retain_sensitive_rows(
            reference, candidate, calibration, 0.25
        )
        np.testing.assert_array_equal(retained, [0])
        np.testing.assert_array_equal(candidate[0], reference[0])
        np.testing.assert_array_equal(candidate[1:], 0.0)

    def test_sensitive_row_budget_keeps_eighteen_percent_reduction(self):
        budget = evaluate.format_budget(
            "sensitive_rows_up_mxfp4_down", 64, 0.0546875
        )
        self.assertEqual(budget["retained_rows_per_up_matrix"], 168)
        self.assertGreaterEqual(budget["disk_reduction_pct"], 18.0)

    def test_sensitive_rows_reject_bad_calibration_shape(self):
        with self.assertRaisesRegex(ValueError, "calibration"):
            evaluate.retain_sensitive_rows(
                np.zeros((2, 4), np.float32),
                np.zeros((2, 4), np.float32),
                np.zeros((2, 3), np.float32),
                0.5,
            )


if __name__ == "__main__":
    unittest.main()
