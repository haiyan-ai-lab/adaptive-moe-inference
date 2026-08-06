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

    def test_logits_callback_observes_prefill_and_decode_before_argmax(self):
        seen = []

        def forward(_hidden, step):
            return _logits([[3, 5], [4, 6]][step])

        result = cb.generate_fixed_batch(
            [[10], [20]],
            max_new=2,
            embed_batch=lambda rows: rows,
            forward_batch=forward,
            on_logits=lambda step, logits: seen.append(
                (step, logits[:, -1, :].argmax(dim=-1).tolist())
            ),
        )

        self.assertEqual(result.token_ids, ((3, 4), (5, 6)))
        self.assertEqual(seen, [(0, [3, 5]), (1, [4, 6])])

    def test_single_row_requires_explicit_diagnostic_opt_in(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            cb.generate_fixed_batch(
                [[10]],
                max_new=1,
                embed_batch=lambda rows: rows,
                forward_batch=lambda hidden, step: _logits([3]),
            )
        result = cb.generate_fixed_batch(
            [[10]],
            max_new=1,
            embed_batch=lambda rows: rows,
            forward_batch=lambda hidden, step: _logits([3]),
            allow_single=True,
        )
        self.assertEqual(result.token_ids, ((3,),))

    def test_exact_mismatch_fails_at_first_bad_row(self):
        with self.assertRaisesRegex(RuntimeError, "row 1 exact mismatch"):
            cb.generate_fixed_batch(
                [[10], [20]],
                max_new=1,
                embed_batch=lambda rows: rows,
                forward_batch=lambda hidden, step: _logits([3, 4]),
                expected_token_ids=[[3], [9]],
            )

    def test_oracle_audit_records_all_mismatches_and_continues(self):
        outputs = [[3, 4], [5, 6]]

        result = cb.generate_fixed_batch(
            [[10], [20]],
            max_new=2,
            embed_batch=lambda rows: rows,
            forward_batch=lambda hidden, step: _logits(outputs[step]),
            expected_token_ids=[[3, 9], [8, 6]],
            fail_on_oracle_mismatch=False,
        )

        self.assertEqual(result.token_ids, ((3, 5), (4, 6)))
        self.assertEqual(
            result.oracle_mismatches,
            ((1, 0, 8, 4), (0, 1, 9, 5)),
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
    def test_row_exact_batch_ops_keep_b1_linear_shapes_and_restore_globals(self):
        torch.manual_seed(7)
        batch, tokens, hidden, output = 4, 3, 16, 7
        value = torch.randn(batch, tokens, hidden)
        weight = torch.randn(output, hidden)
        original_linear = torch.nn.functional.linear
        expected = torch.cat([
            original_linear(value[row:row + 1], weight)
            for row in range(batch)
        ])
        with kr._row_exact_batch_ops(batch, tokens, True):
            actual = torch.nn.functional.linear(value, weight)
        self.assertTrue(torch.equal(actual, expected))
        self.assertIs(torch.nn.functional.linear, original_linear)

    def test_row_exact_batch_ops_keep_b1_mla_contractions(self):
        torch.manual_seed(9)
        batch, heads, query_tokens, key_tokens, width = 4, 2, 1, 5, 8
        query = torch.randn(batch, heads, query_tokens, width)
        key = torch.randn(batch, heads, key_tokens, width)
        value = torch.randn(batch, heads, key_tokens, width)
        original_attention = kr.ml.eager_attention_forward
        expected = [
            original_attention(
                SimpleNamespace(num_key_value_groups=1, training=False),
                query[row:row + 1],
                key[row:row + 1],
                value[row:row + 1],
                None,
                width ** -0.5,
            )
            for row in range(batch)
        ]
        with kr._row_exact_batch_ops(batch, 1, True):
            actual_output, actual_probs = kr.ml.eager_attention_forward(
                SimpleNamespace(num_key_value_groups=1, training=False),
                query,
                key,
                value,
                None,
                width ** -0.5,
            )
        self.assertTrue(torch.equal(
            actual_output,
            torch.cat([item[0] for item in expected]),
        ))
        self.assertTrue(torch.equal(
            actual_probs,
            torch.cat([item[1] for item in expected]),
        ))
        self.assertIs(kr.ml.eager_attention_forward, original_attention)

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
