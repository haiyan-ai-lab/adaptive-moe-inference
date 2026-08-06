from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from w3_activation_capture import ActivationCapture


class W3ActivationCaptureTest(unittest.TestCase):
    def test_bounded_capture_and_atomic_flush(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "capture.npz"
            capture = ActivationCapture(output, (3,), max_per_layer=1)
            record = {
                "ids": [[1, 2], [3, 4]],
                "weights": [[0.7, 0.3], [0.6, 0.4]],
            }
            self.assertTrue(capture.record(
                step=5, layer=3,
                activation=torch.ones((2, 4), dtype=torch.float32),
                routing_record=record,
            ))
            self.assertFalse(capture.record(
                step=6, layer=3,
                activation=torch.zeros((2, 4), dtype=torch.float32),
                routing_record=record,
            ))
            self.assertFalse(capture.record(
                step=5, layer=4,
                activation=torch.ones((2, 4), dtype=torch.float32),
                routing_record=record,
            ))
            capture.flush()
            with np.load(output) as payload:
                self.assertEqual(int(payload["record_count"][0]), 1)
                self.assertEqual(int(payload["r0_step"][0]), 5)
                self.assertEqual(int(payload["r0_layer"][0]), 3)
                np.testing.assert_array_equal(
                    payload["r0_activation"], np.ones((2, 4), np.float32)
                )
            self.assertEqual(capture.flush(), output)

    def test_disabled_capture_is_inert(self):
        capture = ActivationCapture(None, (3,), max_per_layer=1)
        self.assertFalse(capture.enabled)
        self.assertFalse(capture.record(
            step=0, layer=3, activation=torch.ones((1, 2)),
            routing_record={"ids": [[1]], "weights": [[1.0]]},
        ))


if __name__ == "__main__":
    unittest.main()
