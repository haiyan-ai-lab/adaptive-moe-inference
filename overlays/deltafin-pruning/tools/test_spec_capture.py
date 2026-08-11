"""CPU-only tests for speculative capture/cache audit contracts."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

import spec_decode  # noqa: E402


class _ShortConvolution:
    def forward(self, *args, **kwargs):
        x = kwargs.get("x", args[0] if args else None)
        cache = kwargs.get("cache", args[3] if len(args) > 3 else None)
        return x, cache


class _Modeling:
    ShortConvolution = _ShortConvolution

    @staticmethod
    def chunk_kda(**kwargs):
        return kwargs["q"], kwargs["initial_state"]

    fused_recurrent_kda = chunk_kda


class _MutatingModeling:
    """Kernel double that mutates its operands after reading them.

    The real verifier may retain views whose owners continue through the layer.
    Replay must therefore own an immutable transaction-boundary copy rather
    than relying on those tensors remaining untouched until rollback.
    """

    ShortConvolution = _ShortConvolution

    @staticmethod
    def chunk_kda(**kwargs):
        state = kwargs["initial_state"] + kwargs["q"].sum()
        kwargs["initial_state"].add_(1)
        kwargs["q"].add_(2)
        return kwargs["q"], state

    fused_recurrent_kda = chunk_kda


class _Cache:
    def __init__(self, mla_length, kda_layers=(1, 2)):
        size = max((0, *kda_layers)) + 1
        self.key_cache = [None] * size
        self.value_cache = [None] * size
        self.recurrent_states = [None] * size
        self.conv_states = [None] * size
        self.key_cache[0] = torch.zeros(1, 2, mla_length, 3)
        self.value_cache[0] = torch.zeros(1, 2, mla_length, 5)
        for layer in kda_layers:
            self.recurrent_states[layer] = torch.zeros(1, 2, 3, 5)
            self.conv_states[layer] = tuple(
                torch.zeros(1, width, 4) for width in (6, 6, 10)
            )


class CaptureAuditTests(unittest.TestCase):
    def tearDown(self):
        spec_decode.release()

    def _capture(
        self,
        layer_ids,
        expected_layers=(1, 2),
        token_count=4,
        bad_recurrence_shape=None,
        bad_conv_count=None,
        bad_conv_shape=None,
        bad_conv_feature_shape=None,
        layer_token_counts=None,
        skip_recurrence=None,
    ):
        layer = {"id": -1}
        modeling = _Modeling()
        # install() patches this class, so give every test an unwrapped copy.
        modeling.ShortConvolution = type(
            "ShortConvolution",
            (_ShortConvolution,),
            {},
        )
        spec_decode.install(modeling, lambda: layer["id"])
        spec_decode.arm(expected_layers=expected_layers)

        for layer_id in layer_ids:
            layer_tokens = (
                layer_token_counts.get(layer_id, token_count)
                if layer_token_counts else token_count
            )
            layer["id"] = layer_id
            conv = modeling.ShortConvolution()
            conv_calls = 2 if layer_id == bad_conv_count else 3
            for conv_index in range(conv_calls):
                feature_width = (6, 6, 10)[conv_index]
                if (
                    layer_id == bad_conv_feature_shape
                    and conv_index == 0
                ):
                    feature_width += 1
                conv.forward(
                    x=torch.zeros(
                        1,
                        layer_tokens - (
                            layer_id == bad_conv_shape and conv_index == 0
                        ),
                        feature_width,
                    ),
                    cache=torch.zeros(1, feature_width, 4),
                )
            if layer_id == skip_recurrence:
                continue
            modeling.chunk_kda(
                q=torch.zeros(1, layer_tokens, 2, 3),
                k=torch.zeros(
                    1,
                    layer_tokens - (layer_id == bad_recurrence_shape),
                    2,
                    3,
                ),
                v=torch.zeros(1, layer_tokens, 2, 5),
                g=torch.zeros(1, layer_tokens, 2, 3),
                beta=torch.zeros(1, layer_tokens, 2),
                initial_state=torch.zeros(1, 2, 3, 5),
                output_final_state=True,
            )
        return modeling, layer

    def test_complete_capture_reports_expected_layers_and_verify_width(self):
        self._capture((1, 2))

        telemetry = spec_decode.audit_capture(phase="verify")

        self.assertEqual(telemetry["phase"], "verify")
        self.assertTrue(telemetry["armed"])
        self.assertTrue(telemetry["complete"])
        self.assertEqual(telemetry["expected_layers"], [1, 2])
        self.assertEqual(telemetry["captured_layers"], [1, 2])
        self.assertEqual(telemetry["token_count"], 4)
        self.assertEqual(telemetry["recurrence_calls"], 2)
        self.assertEqual(telemetry["short_conv_calls"], 6)

    def test_replay_owns_immutable_recurrence_operands(self):
        layer = {"id": 1}
        modeling = _MutatingModeling()
        modeling.ShortConvolution = type(
            "ShortConvolution",
            (_ShortConvolution,),
            {},
        )
        spec_decode.install(modeling, lambda: layer["id"])
        spec_decode.arm(expected_layers=(1,))
        q = torch.arange(4, dtype=torch.float32).reshape(1, 2, 1, 2)
        initial_state = torch.zeros(1, 1, 2, 1)

        _, wide_state = modeling.chunk_kda(
            q=q,
            k=torch.zeros_like(q),
            v=torch.zeros_like(q),
            g=torch.zeros_like(q),
            beta=torch.zeros(1, 2, 1),
            initial_state=initial_state,
            output_final_state=True,
        )
        replay_state, _ = spec_decode._replay_layer(
            spec_decode._CAP[1], keep=2
        )

        self.assertTrue(torch.equal(replay_state, wide_state))

    def test_replay_owns_immutable_shortconv_inputs(self):
        layer = {"id": 1}
        modeling = _Modeling()
        modeling.ShortConvolution = type(
            "ShortConvolution",
            (_ShortConvolution,),
            {},
        )
        spec_decode.install(modeling, lambda: layer["id"])
        spec_decode.arm(expected_layers=(1,))
        x = torch.arange(12, dtype=torch.float32).reshape(1, 2, 6)
        pre = torch.arange(24, dtype=torch.float32).reshape(1, 6, 4)
        original_x = x.clone()
        original_pre = pre.clone()
        modeling.ShortConvolution().forward(x=x, cache=pre)
        modeling.chunk_kda(
            q=torch.zeros(1, 2, 1, 2),
            k=torch.zeros(1, 2, 1, 2),
            v=torch.zeros(1, 2, 1, 2),
            g=torch.zeros(1, 2, 1, 2),
            beta=torch.zeros(1, 2, 1),
            initial_state=torch.zeros(1, 1, 2, 2),
            output_final_state=True,
        )
        x.add_(100)
        pre.add_(200)

        _, convs = spec_decode._replay_layer(spec_decode._CAP[1], keep=2)
        full = torch.cat(
            [original_pre, original_x.transpose(1, 2)], dim=-1
        )
        expected = full[:, :, 2:6].contiguous()

        self.assertTrue(torch.equal(convs[0], expected))

    def test_missing_expected_layer_fails_closed_with_telemetry(self):
        self._capture((1,))

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"missing expected KDA layers: 2",
        ) as caught:
            spec_decode.audit_capture(phase="verify")

        self.assertEqual(caught.exception.telemetry["missing_layers"], [2])
        self.assertEqual(caught.exception.telemetry["unexpected_layers"], [])

    def test_unexpected_layer_fails_closed_with_telemetry(self):
        self._capture((1, 2, 7))

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"unexpected KDA layers: 7",
        ) as caught:
            spec_decode.audit_capture(phase="verify")

        self.assertEqual(caught.exception.telemetry["missing_layers"], [])
        self.assertEqual(caught.exception.telemetry["unexpected_layers"], [7])

    def test_duplicate_layer_capture_fails_closed_with_call_counts(self):
        self._capture((1, 1, 2))

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"duplicate KDA layer capture: 1",
        ) as caught:
            spec_decode.audit_capture(phase="verify")

        self.assertEqual(caught.exception.telemetry["duplicate_layers"], [1])
        self.assertEqual(
            caught.exception.telemetry["recurrence_calls_by_layer"],
            {1: 2, 2: 1},
        )

    def test_duplicate_expected_layer_ids_are_rejected(self):
        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"expected KDA layer IDs contain duplicates: 1",
        ) as caught:
            spec_decode.arm(expected_layers=[1, 1, 2])

        self.assertEqual(caught.exception.telemetry["duplicate_layers"], [1])
        self.assertFalse(caught.exception.telemetry["armed"])

    def test_recurrence_shape_mismatch_fails_closed(self):
        self._capture((1, 2), bad_recurrence_shape=2)

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"layer 2 recurrence shapes disagree",
        ) as caught:
            spec_decode.audit_capture(phase="verify")

        self.assertEqual(caught.exception.telemetry["shape_error_layers"], [2])
        self.assertIn("k", caught.exception.telemetry["shape_errors"][2])

    def test_missing_short_conv_capture_fails_closed(self):
        self._capture((1, 2), bad_conv_count=2)

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"layer 2 short-conv capture invalid",
        ) as caught:
            spec_decode.audit_capture(phase="verify")

        self.assertEqual(caught.exception.telemetry["conv_error_layers"], [2])
        self.assertEqual(
            caught.exception.telemetry["short_conv_calls_by_layer"],
            {1: 3, 2: 2},
        )

    def test_missing_recurrence_capture_fails_closed(self):
        self._capture((1, 2), skip_recurrence=2)

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"missing KDA recurrence capture: 2",
        ) as caught:
            spec_decode.audit_capture(phase="verify")

        self.assertEqual(
            caught.exception.telemetry["missing_recurrence_layers"], [2]
        )
        self.assertEqual(caught.exception.telemetry["duplicate_layers"], [])

    def test_short_conv_shape_mismatch_fails_closed(self):
        self._capture((1, 2), bad_conv_shape=2)

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"layer 2 short-conv capture invalid",
        ) as caught:
            spec_decode.audit_capture(phase="verify")

        errors = caught.exception.telemetry["conv_errors"][2]
        self.assertEqual(errors["calls"][0]["x_shape"], [1, 3, 6])
        self.assertEqual(errors["expected_batch_tokens"], [1, 4])

    def test_short_conv_feature_shape_mismatch_fails_closed(self):
        self._capture((1, 2), bad_conv_feature_shape=2)

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"layer 2 short-conv capture invalid",
        ) as caught:
            spec_decode.audit_capture(phase="verify")

        errors = caught.exception.telemetry["conv_errors"][2]
        self.assertEqual(errors["calls"][0]["x_shape"], [1, 4, 7])
        self.assertEqual(errors["calls"][0]["expected_shape"], [1, 4, 6])

    def test_cross_layer_token_count_mismatch_fails_closed(self):
        self._capture((1, 2), layer_token_counts={1: 4, 2: 3})

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"captured token counts disagree",
        ) as caught:
            spec_decode.audit_capture(phase="verify")

        self.assertEqual(
            caught.exception.telemetry["token_count_by_layer"],
            {1: 4, 2: 3},
        )
        self.assertIsNone(caught.exception.telemetry["token_count"])

    def test_capture_expected_width_mismatch_fails_closed(self):
        self._capture((1, 2), token_count=4)

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"verify: expected 8 tokens, captured 4",
        ) as caught:
            spec_decode.audit_capture(
                phase="verify",
                expected_token_count=8,
            )

        self.assertEqual(caught.exception.telemetry["expected_token_count"], 8)
        self.assertEqual(caught.exception.telemetry["token_count"], 4)

    def test_cache_audit_reports_verify_lengths_and_kda_state(self):
        cache = _Cache(mla_length=9)

        telemetry = spec_decode.audit_cache(
            cache,
            mla_len={0: 5},
            keep=4,
            expected_layers=[1, 2],
            phase="verify-cache",
        )

        self.assertTrue(telemetry["complete"])
        self.assertEqual(telemetry["expected_keep"], 4)
        self.assertEqual(
            telemetry["mla_lengths"],
            {0: {"base": 5, "expected": 9, "key": 9, "value": 9}},
        )
        self.assertEqual(telemetry["kda_state_layers"], [1, 2])
        self.assertEqual(telemetry["kda_conv_layers"], [1, 2])

    def test_snapshot_mla_missing_expected_layer_fails_closed(self):
        cache = _Cache(mla_length=9)
        cache.key_cache[0] = None
        cache.value_cache[0] = None

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"snapshot: missing MLA cache layers: 0",
        ) as caught:
            spec_decode.snapshot_mla(
                cache,
                len(cache.key_cache),
                expected_mla_layers=[0],
            )

        self.assertEqual(caught.exception.telemetry["missing_mla_layers"], [0])

    def test_cache_audit_missing_expected_mla_layer_fails_closed(self):
        cache = _Cache(mla_length=9)

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"verify-cache: missing MLA cache layers: 3",
        ) as caught:
            spec_decode.audit_cache(
                cache,
                mla_len={0: 5},
                keep=4,
                expected_mla_layers=[0, 3],
                expected_kda_layers=[1, 2],
                phase="verify-cache",
            )

        self.assertEqual(caught.exception.telemetry["missing_mla_layers"], [3])

    def test_cache_audit_requires_length_snapshot_for_every_expected_mla_layer(self):
        cache = _Cache(mla_length=9)

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"verify-cache: missing MLA snapshot lengths: 0",
        ) as caught:
            spec_decode.audit_cache(
                cache,
                mla_len={},
                keep=4,
                expected_mla_layers=[0],
                expected_kda_layers=[1, 2],
                phase="verify-cache",
            )

        self.assertEqual(
            caught.exception.telemetry["missing_mla_snapshot_layers"], [0]
        )

    def test_snapshot_mla_unexpected_layer_fails_closed(self):
        cache = _Cache(mla_length=9)
        cache.key_cache[1] = torch.zeros(1, 2, 9, 3)
        cache.value_cache[1] = torch.zeros(1, 2, 9, 5)

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"snapshot: unexpected MLA cache layers: 1",
        ) as caught:
            spec_decode.snapshot_mla(
                cache,
                len(cache.key_cache),
                expected_mla_layers=[0],
            )

        self.assertEqual(
            caught.exception.telemetry["unexpected_mla_layers"], [1]
        )

    def test_snapshot_mla_rejects_unexpected_layer_beyond_declared_count(self):
        cache = _Cache(mla_length=9)
        cache.key_cache.append(torch.zeros(1, 2, 9, 3))
        cache.value_cache.append(torch.zeros(1, 2, 9, 5))

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"snapshot: unexpected MLA cache layers: 3",
        ):
            spec_decode.snapshot_mla(
                cache,
                3,
                expected_mla_layers=[0],
            )

    def test_snapshot_mla_mismatched_key_value_shape_fails_closed(self):
        cache = _Cache(mla_length=9)
        cache.value_cache[0] = torch.zeros(1, 2, 8, 5)

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"snapshot: MLA cache shape mismatch at layers: 0",
        ) as caught:
            spec_decode.snapshot_mla(
                cache,
                len(cache.key_cache),
                expected_mla_layers=[0],
            )

        self.assertEqual(caught.exception.telemetry["mla_shape_error_layers"], [0])

    def test_cache_length_mismatch_fails_closed_with_lengths(self):
        cache = _Cache(mla_length=10)

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"verify-cache: MLA cache length mismatch at layers: 0",
        ) as caught:
            spec_decode.audit_cache(
                cache,
                mla_len={0: 5},
                keep=4,
                expected_layers=[1, 2],
                phase="verify-cache",
            )

        self.assertFalse(caught.exception.telemetry["complete"])
        self.assertEqual(
            caught.exception.telemetry["mla_lengths"][0],
            {"base": 5, "expected": 9, "key": 10, "value": 10},
        )

    def test_mla_cache_shape_mismatch_fails_closed(self):
        cache = _Cache(mla_length=9)
        cache.value_cache[0] = torch.zeros(2, 2, 9, 5)

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"verify-cache: MLA cache shape mismatch at layers: 0",
        ) as caught:
            spec_decode.audit_cache(
                cache,
                mla_len={0: 5},
                keep=4,
                expected_layers=[1, 2],
                phase="verify-cache",
            )

        self.assertEqual(
            caught.exception.telemetry["mla_shape_error_layers"], [0]
        )
        self.assertEqual(
            caught.exception.telemetry["mla_shape_errors"][0]["value"],
            [2, 2, 9, 5],
        )

    def test_cache_audit_covers_rerun_before_and_after_boundaries(self):
        before = spec_decode.audit_cache(
            _Cache(mla_length=5),
            mla_len={0: 5},
            keep=0,
            expected_layers=[1, 2],
            phase="rerun-before",
        )
        after = spec_decode.audit_cache(
            _Cache(mla_length=7),
            mla_len={0: 5},
            keep=2,
            expected_layers=[1, 2],
            phase="rerun-after",
        )

        self.assertEqual(before["phase"], "rerun-before")
        self.assertEqual(before["mla_lengths"][0]["expected"], 5)
        self.assertEqual(after["phase"], "rerun-after")
        self.assertEqual(after["mla_lengths"][0]["expected"], 7)

    def test_missing_kda_cache_state_fails_closed(self):
        cache = _Cache(mla_length=9)
        cache.recurrent_states[2] = None

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"verify-cache: missing KDA cache layers: 2",
        ) as caught:
            spec_decode.audit_cache(
                cache,
                mla_len={0: 5},
                keep=4,
                expected_layers=[1, 2],
                phase="verify-cache",
            )

        self.assertEqual(caught.exception.telemetry["missing_layers"], [2])
        self.assertEqual(
            caught.exception.telemetry["missing_state_layers"], [2]
        )
        self.assertEqual(caught.exception.telemetry["missing_conv_layers"], [])

    def test_unexpected_kda_cache_state_fails_closed(self):
        cache = _Cache(mla_length=9, kda_layers=(1, 2, 3))

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"verify-cache: unexpected KDA cache layers: 3",
        ) as caught:
            spec_decode.audit_cache(
                cache,
                mla_len={0: 5},
                keep=4,
                expected_layers=[1, 2],
                phase="verify-cache",
            )

        self.assertEqual(caught.exception.telemetry["unexpected_layers"], [3])
        self.assertEqual(
            caught.exception.telemetry["unexpected_state_layers"], [3]
        )
        self.assertEqual(
            caught.exception.telemetry["unexpected_conv_layers"], [3]
        )

    def test_kda_cache_shape_mismatch_fails_closed(self):
        cache = _Cache(mla_length=9)
        cache.conv_states[2] = (
            torch.zeros(1, 6, 3),
            torch.zeros(1, 6, 4),
            torch.zeros(1, 10, 4),
        )

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"verify-cache: KDA cache shape mismatch at layers: 2",
        ) as caught:
            spec_decode.audit_cache(
                cache,
                mla_len={0: 5},
                keep=4,
                expected_layers=[1, 2],
                phase="verify-cache",
            )

        self.assertEqual(caught.exception.telemetry["shape_error_layers"], [2])
        self.assertEqual(
            caught.exception.telemetry["cache_shape_errors"][2]["conv"][0],
            [1, 6, 3],
        )

    def test_kda_cache_feature_shape_mismatch_fails_closed(self):
        cache = _Cache(mla_length=9)
        cache.conv_states[2] = (
            torch.zeros(1, 7, 4),
            torch.zeros(1, 6, 4),
            torch.zeros(1, 10, 4),
        )

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"verify-cache: KDA cache shape mismatch at layers: 2",
        ) as caught:
            spec_decode.audit_cache(
                cache,
                mla_len={0: 5},
                keep=4,
                expected_layers=[1, 2],
                phase="verify-cache",
            )

        errors = caught.exception.telemetry["cache_shape_errors"][2]
        self.assertEqual(errors["conv"][0], [1, 7, 4])
        self.assertEqual(errors["expected_conv"][0], [1, 6, 4])

    def test_rollback_replay_audits_capture_and_cache_boundaries(self):
        self._capture((1, 2), token_count=4)
        cache = _Cache(mla_length=9)

        telemetry = spec_decode.rollback_replay(
            cache,
            keep=2,
            mla_len={0: 5},
        )

        self.assertTrue(telemetry["complete"])
        self.assertEqual(telemetry["capture"]["token_count"], 4)
        self.assertEqual(telemetry["before"]["expected_keep"], 4)
        self.assertEqual(telemetry["after"]["expected_keep"], 2)
        self.assertEqual(cache.key_cache[0].shape[2], 7)
        self.assertEqual(cache.value_cache[0].shape[2], 7)

    def test_rollback_replay_rejects_invalid_keep_before_mutation(self):
        self._capture((1, 2), token_count=4)
        cache = _Cache(mla_length=9)

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"keep must be between 0 and captured token count 4, got 5",
        ) as caught:
            spec_decode.rollback_replay(cache, keep=5, mla_len={0: 5})

        self.assertFalse(caught.exception.telemetry["complete"])
        self.assertEqual(caught.exception.telemetry["captured_tokens"], 4)
        self.assertEqual(cache.key_cache[0].shape[2], 9)

    def test_rollback_replay_rejects_wide_cache_length_before_mutation(self):
        self._capture((1, 2), token_count=4)
        cache = _Cache(mla_length=10)

        with self.assertRaisesRegex(
            spec_decode.CaptureAuditError,
            r"replay-before: MLA cache length mismatch at layers: 0",
        ) as caught:
            spec_decode.rollback_replay(cache, keep=2, mla_len={0: 5})

        self.assertEqual(caught.exception.telemetry["phase"], "replay-before")
        self.assertEqual(cache.key_cache[0].shape[2], 10)


if __name__ == "__main__":
    unittest.main()
