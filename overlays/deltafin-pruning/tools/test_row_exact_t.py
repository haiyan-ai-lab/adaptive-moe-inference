"""CPU-only contract tests for the token-axis linear split."""

from __future__ import annotations

import os
import sys
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

import row_exact_t  # noqa: E402


class _UnusedGated:
    """Stands in for the gated norm in tests that only exercise the plain one."""

    @staticmethod
    def forward(self, x, g):
        return x


class RowExactTokenSplitTest(unittest.TestCase):
    def setUp(self):
        row_exact_t.reset()
        self.original_linear = torch.nn.functional.linear

    def tearDown(self):
        self.assertIs(
            torch.nn.functional.linear,
            self.original_linear,
            "the patch must be restored even when a test fails",
        )

    def test_three_dim_input_splits_on_the_token_axis(self):
        value = torch.randn(1, 4, 8, dtype=torch.float32)
        weight = torch.randn(5, 8, dtype=torch.float32)
        expected = torch.cat(
            [self.original_linear(value[:, t:t + 1, :], weight) for t in range(4)],
            dim=1,
        )
        with row_exact_t.token_exact_ops(torch, 1, 4, True):
            actual = torch.nn.functional.linear(value, weight)
        self.assertEqual(tuple(actual.shape), (1, 4, 5))
        self.assertTrue(torch.equal(actual, expected))
        stats = row_exact_t.status()
        self.assertEqual(stats["linear_split_calls"], 1)
        self.assertEqual(stats["linear_row_calls"], 4)
        self.assertEqual(stats["linear_unmatched_calls"], 0)

    def test_flattened_input_splits_on_the_leading_axis(self):
        value = torch.randn(3, 8, dtype=torch.float32)
        weight = torch.randn(5, 8, dtype=torch.float32)
        expected = torch.cat(
            [self.original_linear(value[t:t + 1], weight) for t in range(3)],
            dim=0,
        )
        with row_exact_t.token_exact_ops(torch, 1, 3, True):
            actual = torch.nn.functional.linear(value, weight)
        self.assertEqual(tuple(actual.shape), (3, 5))
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(row_exact_t.status()["linear_row_calls"], 3)

    def test_block_residual_layout_splits_on_the_leading_axis(self):
        value = torch.randn(3, 6, 8, dtype=torch.float32)
        weight = torch.randn(1, 8, dtype=torch.float32)
        with row_exact_t.token_exact_ops(torch, 1, 3, True):
            actual = torch.nn.functional.linear(value, weight)
        self.assertEqual(tuple(actual.shape), (3, 6, 1))
        self.assertEqual(row_exact_t.status()["linear_unmatched_calls"], 0)

    def test_routed_expert_scope_is_never_split(self):
        value = torch.randn(3, 8, dtype=torch.float32)
        weight = torch.randn(5, 8, dtype=torch.float32)
        expected = self.original_linear(value, weight)
        with row_exact_t.token_exact_ops(torch, 1, 3, True):
            with row_exact_t.routed_expert_scope():
                actual = torch.nn.functional.linear(value, weight)
        self.assertTrue(torch.equal(actual, expected))
        stats = row_exact_t.status()
        self.assertEqual(stats["linear_routed_expert_calls"], 1)
        self.assertEqual(stats["linear_split_calls"], 0)

    def test_single_token_pass_is_a_no_op(self):
        with row_exact_t.token_exact_ops(torch, 1, 1, True):
            self.assertIs(torch.nn.functional.linear, self.original_linear)
        self.assertEqual(row_exact_t.status()["passes"], 0)

    def test_disabled_pass_is_a_no_op(self):
        with row_exact_t.token_exact_ops(torch, 1, 4, False):
            self.assertIs(torch.nn.functional.linear, self.original_linear)
        self.assertEqual(row_exact_t.status()["passes"], 0)

    def test_batch_greater_than_one_is_refused(self):
        with self.assertRaises(ValueError):
            with row_exact_t.token_exact_ops(torch, 2, 4, True):
                pass
        self.assertIs(torch.nn.functional.linear, self.original_linear)

    def test_unmatched_shape_is_recorded_and_fails_the_invariant(self):
        value = torch.randn(7, 8, dtype=torch.float32)
        weight = torch.randn(5, 8, dtype=torch.float32)
        with row_exact_t.token_exact_ops(torch, 1, 4, True):
            torch.nn.functional.linear(value, weight)
        stats = row_exact_t.status()
        self.assertEqual(stats["linear_unmatched_calls"], 1)
        self.assertIn("(7, 8)@(5, 8)", stats["linear_unmatched_shapes"])
        with self.assertRaises(RuntimeError):
            row_exact_t.assert_pass_invariants(4)

    def test_clean_pass_satisfies_the_invariant(self):
        value = torch.randn(1, 4, 8, dtype=torch.float32)
        weight = torch.randn(5, 8, dtype=torch.float32)
        with row_exact_t.token_exact_ops(torch, 1, 4, True):
            torch.nn.functional.linear(value, weight)
            torch.nn.functional.linear(value, weight)
            # A real KDA layer runs three depthwise convolutions; spec_decode
            # reports each split through this counter.
            for _ in range(3):
                row_exact_t.note_shortconv_split(4)
            self._record_norm_splits(4, count=2)
            self._record_attn_res_splits(4, count=1)
            self._record_mla_attention_splits(4, count=1)
        row_exact_t.assert_pass_invariants(4)

    def _record_norm_splits(self, tokens, count):
        """Stand in for the two KimiRMSNorm calls a decoder layer runs."""
        stats = row_exact_t._STATS
        stats["norm_split_calls"] += count
        stats["norm_row_calls"] += count * tokens

    def _record_attn_res_splits(self, tokens, count):
        stats = row_exact_t._STATS
        stats["attn_res_split_calls"] += count
        stats["attn_res_row_calls"] += count * tokens

    def _record_mla_attention_splits(self, tokens, count):
        stats = row_exact_t._STATS
        stats["mla_attention_split_calls"] += count
        stats["mla_attention_row_calls"] += count * tokens

    def test_pass_without_a_norm_split_fails_the_invariant(self):
        """A wide pass that kept the T-shaped normalisation is not exact.

        The layer-0 operand trace caught KimiRMSNorm returning different bits at
        position 0 for a T=3 pass than for the T=1 control, with the same input
        tensor and the same weight.
        """
        value = torch.randn(1, 4, 8, dtype=torch.float32)
        weight = torch.randn(5, 8, dtype=torch.float32)
        with row_exact_t.token_exact_ops(torch, 1, 4, True):
            torch.nn.functional.linear(value, weight)
            for _ in range(3):
                row_exact_t.note_shortconv_split(4)
        with self.assertRaises(RuntimeError):
            row_exact_t.assert_pass_invariants(4)

    def test_norm_split_matches_per_token_evaluation(self):
        """Splitting must not change the mathematics, only the launch shape."""

        class FakeNorm:
            @staticmethod
            def forward(self, hidden_states):
                v = hidden_states.float()
                return v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-5)

        module = types.SimpleNamespace(
            KimiRMSNorm=FakeNorm, FusedRMSNormGated=_UnusedGated
        )
        original = FakeNorm.forward
        hidden = torch.randn(1, 4, 8, dtype=torch.float32)
        expected = torch.cat(
            [original(None, hidden[:, t:t + 1]) for t in range(4)], dim=1
        )
        with row_exact_t.norm_exact_scope(torch, module, 4, True):
            got = module.KimiRMSNorm.forward(None, hidden)
        self.assertTrue(torch.equal(got, expected))
        self.assertIs(module.KimiRMSNorm.forward, original)
        self.assertEqual(row_exact_t.status()["norm_split_calls"], 1)
        self.assertEqual(row_exact_t.status()["norm_row_calls"], 4)

    def test_gated_norm_is_split_on_the_token_axis(self):
        """The KDA output norm is a second class the split has to cover.

        Layer 0's own operands all matched while its output hidden still
        differed; `FusedRMSNormGated` was the only normalisation between them.
        """

        class FakeNorm:
            @staticmethod
            def forward(self, hidden_states):
                return hidden_states

        class FakeGated:
            @staticmethod
            def forward(self, x, g):
                return x * torch.sigmoid(g)

        module = types.SimpleNamespace(
            KimiRMSNorm=FakeNorm, FusedRMSNormGated=FakeGated
        )
        original = FakeGated.forward
        x = torch.randn(1, 3, 4, dtype=torch.float32)
        g = torch.randn(1, 3, 4, dtype=torch.float32)
        expected = torch.cat(
            [
                original(None, x[:, t:t + 1].contiguous(),
                         g[:, t:t + 1].contiguous())
                for t in range(3)
            ],
            dim=1,
        )
        with row_exact_t.norm_exact_scope(torch, module, 3, True):
            got = module.FusedRMSNormGated.forward(None, x, g)
        self.assertTrue(torch.equal(got, expected))
        self.assertIs(module.FusedRMSNormGated.forward, original)
        self.assertEqual(row_exact_t.status()["norm_split_calls"], 1)

    def test_norm_scope_is_a_no_op_at_one_token(self):
        class FakeNorm:
            @staticmethod
            def forward(self, hidden_states):
                return hidden_states

        module = types.SimpleNamespace(
            KimiRMSNorm=FakeNorm, FusedRMSNormGated=_UnusedGated
        )
        original = FakeNorm.forward
        with row_exact_t.norm_exact_scope(torch, module, 1, True):
            self.assertIs(module.KimiRMSNorm.forward, original)
        self.assertEqual(row_exact_t.status()["norm_split_calls"], 0)

    def test_pass_without_a_shortconv_split_fails_the_invariant(self):
        """A wide pass that kept the T-shaped depthwise reduction is not exact.

        The GB10 probe measured that reduction differing from the T=1 call by
        up to 9.54e-7 at widths 2 and 3, so a pass reporting no split must not
        be allowed to commit its state.
        """
        value = torch.randn(1, 4, 8, dtype=torch.float32)
        weight = torch.randn(5, 8, dtype=torch.float32)
        with row_exact_t.token_exact_ops(torch, 1, 4, True):
            torch.nn.functional.linear(value, weight)
        with self.assertRaises(RuntimeError):
            row_exact_t.assert_pass_invariants(4)

    def test_shortconv_split_is_active_only_inside_the_scope(self):
        self.assertFalse(row_exact_t.shortconv_split_active())
        with row_exact_t.token_exact_ops(torch, 1, 4, True):
            self.assertTrue(row_exact_t.shortconv_split_active())
        self.assertFalse(row_exact_t.shortconv_split_active())
        with row_exact_t.token_exact_ops(torch, 1, 1, True):
            self.assertFalse(row_exact_t.shortconv_split_active())

    def test_patch_is_restored_when_the_body_raises(self):
        with self.assertRaises(ZeroDivisionError):
            with row_exact_t.token_exact_ops(torch, 1, 4, True):
                raise ZeroDivisionError
        self.assertIs(torch.nn.functional.linear, self.original_linear)

    @unittest.skipUnless(
        torch.cuda.is_available(),
        "cross-allocation bitwise equality is a CUDA GEMM property; the CPU "
        "backend selects its own vectorisation and is not the target",
    )
    def test_split_matches_true_single_token_evaluation_on_cuda(self):
        """The split must equal what T separate one-token passes produce.

        GB10 evidence shows why the split is needed there, but another CUDA
        implementation is allowed to make the unsplit path exact already.  The
        portable contract is only that enabling the split reproduces separate
        one-token calls bit for bit.
        """
        device = torch.device("cuda")
        weight = torch.randn(2048, 7168, device=device, dtype=torch.float32)
        rows = [
            torch.randn(1, 1, 7168, device=device, dtype=torch.float32)
            for _ in range(4)
        ]
        separate = torch.cat(
            [self.original_linear(row, weight) for row in rows], dim=1
        )
        wide = torch.cat(rows, dim=1)
        with row_exact_t.token_exact_ops(torch, 1, 4, True):
            split = torch.nn.functional.linear(wide, weight)
        self.assertTrue(torch.equal(split, separate))

    def test_split_is_deterministic_and_shape_correct(self):
        """Portable companion to the CUDA test: same inputs, same outputs."""
        weight = torch.randn(5, 8, dtype=torch.float32)
        wide = torch.randn(1, 4, 8, dtype=torch.float32)
        with row_exact_t.token_exact_ops(torch, 1, 4, True):
            first = torch.nn.functional.linear(wide, weight)
            second = torch.nn.functional.linear(wide, weight)
        self.assertTrue(torch.equal(first, second))
        self.assertEqual(tuple(first.shape), (1, 4, 5))



class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(4, 4, bias=False)
        self.b = torch.nn.Linear(4, 4, bias=False)

    def forward(self, hidden):
        return self.b(self.a(hidden))


class BoundaryTraceTest(unittest.TestCase):
    """The trace has to name every boundary of the layer, in a stable order.

    The quota it replaces recorded the first three projections of the whole
    pass, which layer 0's q/k/v always consumed, so the layer's tail was never
    compared and "everything traced matched" said nothing about it.
    """

    def tearDown(self):
        row_exact_t.trace_linear(0, 1)
        row_exact_t.linear_trace_take()

    def _run(self, tokens):
        layer = _Tiny()
        row_exact_t.trace_linear(0, tokens)
        with row_exact_t.boundary_trace_scope(layer, True):
            layer(torch.randn(1, tokens, 4, dtype=torch.float32))
        return row_exact_t.linear_trace_take()

    def test_every_submodule_contributes_an_input_and_an_output(self):
        names = [name for name, _ in self._run(2)]
        self.assertEqual(names, ["a.in", "a.out", "b.in", "b.out"])

    def test_each_boundary_carries_one_digest_per_token_position(self):
        for _name, digests in self._run(3):
            self.assertEqual(len(digests), 3)

    def test_name_sequence_is_identical_at_one_token(self):
        """The comparator pairs the wide pass with T=1 controls by name."""
        self.assertEqual(
            [name for name, _ in self._run(2)],
            [name for name, _ in self._run(1)],
        )

    def test_scope_removes_its_hooks(self):
        layer = _Tiny()
        row_exact_t.trace_linear(0, 1)
        with row_exact_t.boundary_trace_scope(layer, True):
            pass
        row_exact_t.linear_trace_take()
        layer(torch.randn(1, 1, 4, dtype=torch.float32))
        self.assertEqual(row_exact_t.linear_trace_take(), [])

    def test_disabled_scope_records_nothing(self):
        layer = _Tiny()
        row_exact_t.trace_linear(0, 1)
        with row_exact_t.boundary_trace_scope(layer, False):
            layer(torch.randn(1, 1, 4, dtype=torch.float32))
        self.assertEqual(row_exact_t.linear_trace_take(), [])

    def test_flattened_layout_is_digested_per_position(self):
        """A [T, H] intermediate digested whole would compare all T positions
        against a control's one and report a shape mismatch as a divergence."""
        row_exact_t.trace_linear(0, 3)
        rows = torch.randn(3, 5, dtype=torch.float32)
        digests = row_exact_t._row_digests(rows)
        self.assertEqual(len(digests), 3)
        for index, digest in enumerate(digests):
            row_exact_t.trace_linear(0, 1)
            self.assertEqual(
                row_exact_t._row_digests(rows[index:index + 1])[0], digest
            )
            row_exact_t.trace_linear(0, 3)


class AttnResExactScopeTest(unittest.TestCase):
    def setUp(self):
        row_exact_t.reset()

    def test_wide_attn_res_is_called_once_per_token_row(self):
        calls = []

        def original(prefix_sum, block_residual, _proj, _norm):
            calls.append((tuple(prefix_sum.shape), tuple(block_residual.shape)))
            return prefix_sum + block_residual.sum(dim=1)

        modeling = types.SimpleNamespace(_apply_attn_res=original)
        prefix = torch.randn(3, 4)
        residual = torch.randn(3, 2, 4)
        expected = torch.cat(
            [original(prefix[t:t + 1], residual[t:t + 1], None, None)
             for t in range(3)],
            dim=0,
        )
        calls.clear()
        with row_exact_t.attn_res_exact_scope(
            torch, modeling, 3, True
        ):
            actual = modeling._apply_attn_res(
                prefix, residual, None, None
            )
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(calls, [((1, 4), (1, 2, 4))] * 3)
        self.assertIs(modeling._apply_attn_res, original)
        stats = row_exact_t.status()
        self.assertEqual(stats["attn_res_split_calls"], 1)
        self.assertEqual(stats["attn_res_row_calls"], 3)
        self.assertEqual(stats["attn_res_unmatched_calls"], 0)

    def test_single_token_scope_is_a_no_op(self):
        def original(prefix_sum, block_residual, _proj, _norm):
            return prefix_sum + block_residual.sum(dim=1)

        modeling = types.SimpleNamespace(_apply_attn_res=original)
        with row_exact_t.attn_res_exact_scope(
            torch, modeling, 1, True
        ):
            self.assertIs(modeling._apply_attn_res, original)


class MlaAttentionExactScopeTest(unittest.TestCase):
    def setUp(self):
        row_exact_t.reset()

    def test_wide_mla_uses_the_sequential_query_and_kv_shapes(self):
        calls = []

        def original(
            _module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=0.0,
            **_kwargs,
        ):
            calls.append((
                tuple(query.shape),
                tuple(key.shape),
                attention_mask is None,
            ))
            scores = torch.einsum("bhqd,bhkd->bhqk", query, key) * scaling
            if attention_mask is not None:
                scores = scores + attention_mask[:, :, :, :key.shape[-2]]
            probs = torch.softmax(scores, dim=-1)
            out = torch.einsum(
                "bhqk,bhkd->bhqd", probs, value
            ).transpose(1, 2).contiguous()
            return out, probs

        modeling = types.SimpleNamespace(eager_attention_forward=original)
        module = types.SimpleNamespace()
        query = torch.randn(1, 2, 3, 4)
        key = torch.randn(1, 2, 8, 4)
        value = torch.randn(1, 2, 8, 5)
        mask = torch.zeros(1, 1, 3, 8)
        mask[:, :, 0, 6:] = torch.finfo(mask.dtype).min
        mask[:, :, 1, 7:] = torch.finfo(mask.dtype).min
        expected = torch.cat([
            original(
                module,
                query[:, :, t:t + 1].contiguous(),
                key[:, :, :6 + t].contiguous(),
                value[:, :, :6 + t].contiguous(),
                None,
                0.5,
            )[0]
            for t in range(3)
        ], dim=1)
        calls.clear()

        with row_exact_t.mla_attention_exact_scope(
            torch, modeling, 3, True
        ):
            actual, probs = modeling.eager_attention_forward(
                module, query, key, value, mask, scaling=0.5
            )

        self.assertTrue(torch.equal(actual, expected))
        self.assertIsNone(probs)
        self.assertEqual(calls, [
            ((1, 2, 1, 4), (1, 2, 6, 4), True),
            ((1, 2, 1, 4), (1, 2, 7, 4), True),
            ((1, 2, 1, 4), (1, 2, 8, 4), True),
        ])
        self.assertIs(modeling.eager_attention_forward, original)
        stats = row_exact_t.status()
        self.assertEqual(stats["mla_attention_split_calls"], 1)
        self.assertEqual(stats["mla_attention_row_calls"], 3)
        self.assertEqual(stats["mla_attention_unmatched_calls"], 0)

    def test_single_token_mla_scope_is_a_no_op(self):
        def original(*_args, **_kwargs):
            return None, None

        modeling = types.SimpleNamespace(eager_attention_forward=original)
        with row_exact_t.mla_attention_exact_scope(
            torch, modeling, 1, True
        ):
            self.assertIs(modeling.eager_attention_forward, original)


if __name__ == "__main__":
    unittest.main()
