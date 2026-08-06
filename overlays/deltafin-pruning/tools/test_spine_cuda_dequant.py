#!/usr/bin/env python3
"""CPU-only contracts for CUDA spine-dequant selection and evidence."""

import os
import sys
import unittest
from unittest import mock

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spine_fast  # noqa: E402


class CudaSpineDequantTests(unittest.TestCase):
    def test_only_explicit_truthy_mode_is_fail_closed(self):
        for mode in ("1", "true", "yes", "on", "enabled"):
            with self.subTest(mode=mode):
                self.assertTrue(
                    spine_fast._cuda_dequant_fail_closed_for_config(mode, True)
                )
        for mode, explicit in (("auto", True), ("off", True), ("on", False)):
            with self.subTest(mode=mode, explicit=explicit):
                self.assertFalse(
                    spine_fast._cuda_dequant_fail_closed_for_config(
                        mode, explicit
                    )
                )

    def test_explicit_fail_closed_rejects_non_cuda_destination(self):
        stats = {key: 0 for key in spine_fast._cuda_deq_stats}
        stats["last_error"] = None
        with (
            mock.patch.object(spine_fast, "_cuda_deq_requested", True),
            mock.patch.object(spine_fast, "_cuda_deq_fail_closed", True),
            mock.patch.object(spine_fast, "_cuda_deq_stats", stats),
        ):
            dst = torch.empty((2, 3), dtype=torch.float32)
            q = torch.empty((2, 3), dtype=torch.int8)
            sc = torch.ones(2, dtype=torch.float16)
            with self.assertRaisesRegex(RuntimeError, "CUDA destination"):
                spine_fast.cuda_dequant_into(dst, q, sc)
            self.assertEqual(stats["attempts"], 1)
            self.assertEqual(stats["layout_rejections"], 1)
            self.assertEqual(stats["fallback_calls"], 0)


if __name__ == "__main__":
    unittest.main()
