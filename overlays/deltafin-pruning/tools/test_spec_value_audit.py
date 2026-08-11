#!/usr/bin/env python3
from __future__ import annotations

import os
import unittest
from unittest import mock

import torch

import spec_value_audit as audit


class FakeCache:
    def __init__(self):
        self.recurrent_states = [torch.arange(4, dtype=torch.float32)]
        self.conv_states = [[
            torch.tensor([1.0]),
            torch.tensor([2.0]),
            torch.tensor([3.0]),
        ]]
        self.key_cache = [None, torch.tensor([[[[4.0]]]])]
        self.value_cache = [None, torch.tensor([[[[5.0]]]])]


class ValueAuditTests(unittest.TestCase):
    def test_disabled_by_default_and_rejects_invalid_flag(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(audit.enabled())
        with mock.patch.dict(
            os.environ, {"K3_DSPARK_VALUE_AUDIT": "maybe"}, clear=True
        ):
            with self.assertRaisesRegex(ValueError, "K3_DSPARK_VALUE_AUDIT"):
                audit.enabled()

    def test_combined_t1_rows_locate_first_wide_layer_mismatch(self):
        wide = audit.LayerValueCapture(2, [0, 2])
        wide.capture(0, torch.zeros(1, 2, 3))
        wide.capture(2, torch.zeros(1, 2, 3))

        first = audit.LayerValueCapture(1, [0, 2])
        first.capture(0, torch.zeros(1, 1, 3))
        first.capture(2, torch.zeros(1, 1, 3))
        second = audit.LayerValueCapture(1, [0, 2])
        second.capture(0, torch.zeros(1, 1, 3))
        second.capture(2, torch.ones(1, 1, 3))

        result = audit.compare_layer_captures(
            wide, audit.combine_layer_captures([first, second])
        )
        self.assertFalse(result["exact"])
        self.assertEqual(result["mismatch_layers"], [2])
        self.assertEqual(result["first_mismatch"]["first_row"], 1)

    def test_cache_digest_comparison_names_first_state_difference(self):
        replay = audit.cache_digests(FakeCache(), [0], [1])
        changed = FakeCache()
        changed.conv_states[0][1] = torch.tensor([9.0])
        sequential = audit.cache_digests(changed, [0], [1])
        result = audit.compare_cache_digests(replay, sequential)
        self.assertFalse(result["exact"])
        self.assertEqual(result["first_mismatch"], "kda.0.shortconv.1")
        self.assertIn("kda.0.shortconv.1", result["mismatch_digests"])


if __name__ == "__main__":
    unittest.main()
