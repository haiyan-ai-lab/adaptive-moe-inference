#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import continuous_batch as cb  # noqa: E402
import kimi_run as kr  # noqa: E402


def _logits(tokens, positions=1, vocab=64):
    result = torch.zeros(len(tokens), positions, vocab)
    for row, token in enumerate(tokens):
        result[row, -1, token] = 1
    return result


class FixedBatchTests(unittest.TestCase):
    def test_two_rows_share_each_forward_and_match_oracles(self):
        outputs = [[3, 4], [5, 6], [7, 8]]
        embedded = []
        calls = []

        def embed(rows):
            embedded.append([list(row) for row in rows])
            return rows

        def forward(hidden, step):
            calls.append((hidden, step))
            return _logits(outputs[step])

        result = cb.generate_fixed_batch(
            [[10, 11], [20, 21]],
            max_new=3,
            embed_batch=embed,
            forward_batch=forward,
            expected_token_ids=[[3, 5, 7], [4, 6, 8]],
        )
        self.assertEqual(result.token_ids, ((3, 5, 7), (4, 6, 8)))
        self.assertEqual(len(calls), 3)
        self.assertEqual(embedded[0], [[10, 11], [20, 21]])
        self.assertEqual(embedded[1], [[3], [4]])

    def test_exact_mismatch_fails_at_first_bad_row(self):
        with self.assertRaisesRegex(RuntimeError, "row 1 exact mismatch"):
            cb.generate_fixed_batch(
                [[10], [20]],
                max_new=1,
                embed_batch=lambda rows: rows,
                forward_batch=lambda hidden, step: _logits([3, 4]),
                expected_token_ids=[[3], [9]],
            )

    def test_unequal_prompt_rows_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "equal length"):
            cb.generate_fixed_batch(
                [[10], [20, 21]],
                max_new=1,
                embed_batch=lambda rows: rows,
                forward_batch=lambda hidden, step: _logits([3, 4]),
            )

    def test_early_stop_rejects_ragged_execution(self):
        with self.assertRaisesRegex(RuntimeError, "early stop"):
            cb.generate_fixed_batch(
                [[10], [20]],
                max_new=1,
                embed_batch=lambda rows: rows,
                forward_batch=lambda hidden, step: _logits([3, 4]),
                stop_token_ids={4},
            )


class LazyEmbedBatchTests(unittest.TestCase):
    def test_batch_flattens_then_restores_rows(self):
        captured = []

        def single(ids):
            captured.append(list(ids))
            return torch.arange(len(ids) * kr.H, dtype=torch.float32).reshape(
                1, len(ids), kr.H
            )

        # Special method lookup ignores an instance __call__; invoke the class
        # method with a small stand-in instead of touching model files.
        class StandIn:
            __call__ = staticmethod(single)

        output = kr.LazyEmbed.batch(StandIn(), [[1, 2], [3, 4]])
        self.assertEqual(captured, [[1, 2, 3, 4]])
        self.assertEqual(tuple(output.shape), (2, 2, kr.H))

    def test_batch_rejects_ragged_rows(self):
        class StandIn:
            def __call__(self, ids):
                raise AssertionError("must reject before read")

        with self.assertRaisesRegex(ValueError, "equal length"):
            kr.LazyEmbed.batch(StandIn(), [[1], [2, 3]])


class ForwardBatchShapeTests(unittest.TestCase):
    def test_forward_pass_preserves_batch_dimension_through_tail(self):
        class Cache:
            def get_seq_length(self):
                return 0

        class Layer:
            _k3_res = True
            self_attn = SimpleNamespace(layer_idx=0)
            is_linear_attn = False

            def __call__(self, hidden, **kwargs):
                return hidden, kwargs["block_residual"]

        tail = SimpleNamespace(
            norm=lambda value: value,
            output_attn_res_proj=object(),
            output_attn_res_norm=object(),
        )
        hidden = torch.zeros(2, 1, kr.H, dtype=torch.float32)
        with (
            mock.patch.object(kr, "NL", 1),
            mock.patch.object(kr, "PIN_N", 1),
            mock.patch.object(kr.pilot, "PILOT", False),
            mock.patch.object(kr, "_tail_module", return_value=tail),
            mock.patch.object(kr, "_ensure_lm_head_loaded"),
            mock.patch.object(kr, "_lm_head_forward", side_effect=lambda x: x),
            mock.patch.object(
                kr.ml, "_apply_attn_res", side_effect=lambda flat, *_: flat,
                create=True,
            ),
        ):
            output = kr.forward_pass(
                [Layer()], Cache(), hidden, step=1, verbose=False
            )
        self.assertEqual(tuple(output.shape), (2, 1, kr.H))


if __name__ == "__main__":
    unittest.main()
