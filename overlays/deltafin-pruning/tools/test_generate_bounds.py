#!/usr/bin/env python3
"""Regression tests for speculative emission bounds and capture lifetime."""
from __future__ import annotations

import contextlib
import os
import hashlib
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

import torch


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kimi_run as kr  # noqa: E402
import universal_draft as ud  # noqa: E402


def _logits(token: int, positions: int = 1, vocab: int = 64):
    vocab = max(vocab, token + 1)
    result = torch.zeros(1, positions, vocab)
    result[..., token] = 1
    return result


class GenerateBoundsTests(unittest.TestCase):
    def _run(self, burst, *, max_new=3, first=1, stop_token_ids=None):
        streamed = []
        logged = []
        with (
            mock.patch.object(
                kr, "forward_pass", return_value=_logits(first)
            ) as forward,
            mock.patch.object(
                kr, "_spec_step_deep", return_value=(list(burst), " spec-test")
            ),
            mock.patch.object(kr.spec_decode, "enabled", return_value=True),
            mock.patch.object(kr, "prefetch_prev_token"),
            mock.patch.dict(os.environ, {"K3_PREFETCH": "0"}),
        ):
            generated = kr.generate(
                [],
                object(),
                lambda ids: ids,
                [41],
                max_new=max_new,
                spec=True,
                on_token=streamed.append,
                log=lambda step, tag, start, tokens: logged.append(tokens),
                stop_token_ids=stop_token_ids,
            )
        return generated, streamed, logged, forward.call_count

    def test_deep_burst_cannot_exceed_max_new(self):
        generated, streamed, logged, calls = self._run(
            range(2, 10), max_new=3
        )
        self.assertEqual(generated, [1, 2, 3])
        self.assertEqual(streamed, generated)
        self.assertEqual(logged, [generated])
        self.assertEqual(calls, 1)

    def test_eos_trims_burst_before_streaming(self):
        generated, streamed, logged, _ = self._run(
            [2, kr.EOS_ID, 3, 4], max_new=10
        )
        self.assertEqual(generated, [1, 2, kr.EOS_ID])
        self.assertEqual(streamed, generated)
        self.assertEqual(logged, [generated])

    def test_extra_chat_stop_trims_burst_before_streaming(self):
        stop = kr.CHAT_RESPONSE_CLOSE_ID
        generated, streamed, logged, _ = self._run(
            [2, stop, 3, 4], max_new=10,
            stop_token_ids={kr.EOS_ID, stop},
        )
        self.assertEqual(generated, [1, 2, stop])
        self.assertEqual(streamed, generated)
        self.assertEqual(logged, [generated])

    def test_zero_budget_does_not_run_prefill(self):
        generated, streamed, logged, calls = self._run(
            [2, 3], max_new=0
        )
        self.assertEqual(generated, [])
        self.assertEqual(streamed, [])
        self.assertEqual(logged, [])
        self.assertEqual(calls, 0)

    def test_prefilled_tokens_forward_only_uncached_suffix(self):
        class Cache:
            def get_seq_length(self):
                return 2

        embedded = []

        def embed(ids):
            embedded.append(list(ids))
            return ids

        with mock.patch.object(
            kr, "forward_pass", return_value=_logits(7)
        ) as forward:
            generated = kr.generate(
                [], Cache(), embed, [10, 11, 12, 13],
                max_new=1, spec=False, prefilled_tokens=2,
            )
        self.assertEqual(generated, [7])
        self.assertEqual(embedded, [[12, 13]])
        self.assertEqual(forward.call_count, 1)

    def test_prefilled_tokens_require_matching_cache_length(self):
        class Cache:
            def get_seq_length(self):
                return 1

        with self.assertRaisesRegex(ValueError, "cache length mismatch"):
            kr.generate(
                [], Cache(), lambda ids: ids, [10, 11, 12], 1,
                spec=False, prefilled_tokens=2,
            )

    def test_prefilled_tokens_must_leave_suffix(self):
        with self.assertRaisesRegex(ValueError, "leave at least one"):
            kr.generate(
                [], object(), lambda ids: ids, [10, 11], 1,
                spec=False, prefilled_tokens=2,
            )

    def test_prefill_eos_stops_immediately(self):
        generated, streamed, logged, calls = self._run(
            [2, 3], max_new=10, first=kr.EOS_ID
        )
        self.assertEqual(generated, [kr.EOS_ID])
        self.assertEqual(streamed, generated)
        self.assertEqual(logged, [])
        self.assertEqual(calls, 1)

    def test_explicit_logger_receives_snapshot_not_generation_state(self):
        snapshots = []

        def mutate_snapshot(step, tag, start, tokens):
            snapshots.append(list(tokens))
            tokens.clear()

        with (
            mock.patch.object(
                kr,
                "forward_pass",
                side_effect=[_logits(1), _logits(2), _logits(3)],
            ),
            mock.patch.object(kr.spec_decode, "enabled", return_value=False),
            mock.patch.object(kr, "prefetch_prev_token"),
            mock.patch.dict(os.environ, {"K3_PREFETCH": "0"}),
        ):
            generated = kr.generate(
                [],
                object(),
                lambda ids: ids,
                [41],
                max_new=3,
                spec=False,
                log=mutate_snapshot,
            )
        self.assertEqual(generated, [1, 2, 3])
        self.assertEqual(snapshots, [[1, 2], [1, 2, 3]])


class GenerationBookkeepingTests(unittest.TestCase):
    def test_fixed_self_draft_is_not_adaptively_disabled_on_miss(self):
        class FixedSelfDraft:
            fixed_target_drafts = 3
            is_self_draft = True
            source = "self-draft"

            def __init__(self):
                self.failures = 0
                self.widths = []
                self.commits = []

            def propose(self, history, width):
                del history
                self.widths.append(width)
                return ud.Proposal(tuple(range(20, 20 + width)), width, 0.1)

            def commit_verified(self, accepted, drafts, emitted):
                self.commits.append((accepted, tuple(drafts), tuple(emitted)))

        drafter = FixedSelfDraft()
        with (
            mock.patch.object(
                kr,
                "forward_pass",
                side_effect=[_logits(1), _logits(55)],
            ),
            mock.patch.object(
                kr,
                "_verify_draft_tokens_exact",
                side_effect=[
                    ([50], " self-draft+1", 0),
                    ([51], " self-draft+1", 0),
                    ([52], " self-draft+1", 0),
                ],
            ) as verify,
            mock.patch.object(kr.spec_decode, "enabled", return_value=False),
            mock.patch.object(kr, "prefetch_prev_token"),
            mock.patch.dict(os.environ, {"K3_PREFETCH": "0"}),
        ):
            generated = kr.generate(
                [], object(), lambda ids: ids, [41], max_new=5,
                spec=True, universal_drafter=drafter,
            )
        self.assertEqual(generated, [1, 50, 51, 52, 55])
        self.assertEqual(drafter.widths, [3, 2, 1])
        self.assertEqual(len(drafter.commits), 3)
        self.assertEqual(verify.call_count, 3)

    def test_speculation_reuses_one_private_rolling_history(self):
        refs = []
        snapshots = []

        def deep_step(
            layers, cache, embed, ctx, pending, step, remaining
        ):
            refs.append(ctx)
            snapshots.append(tuple(ctx))
            return [step + 1], " spec-history"

        prompt = [40, 41]
        with (
            mock.patch.object(kr, "forward_pass", return_value=_logits(1)),
            mock.patch.object(
                kr, "_spec_step_deep", side_effect=deep_step
            ),
            mock.patch.object(kr.spec_decode, "enabled", return_value=True),
            mock.patch.object(kr, "prefetch_prev_token"),
            mock.patch.dict(os.environ, {"K3_PREFETCH": "0"}),
        ):
            generated = kr.generate(
                [],
                object(),
                lambda ids: ids,
                prompt,
                max_new=4,
                spec=True,
            )
        self.assertEqual(generated, [1, 2, 3, 4])
        self.assertEqual(
            snapshots,
            [(40, 41, 1), (40, 41, 1, 2), (40, 41, 1, 2, 3)],
        )
        self.assertTrue(all(ref is refs[0] for ref in refs))
        self.assertEqual(prompt, [40, 41])

    def test_non_speculative_path_does_not_build_history(self):
        with (
            mock.patch.object(
                kr,
                "forward_pass",
                side_effect=[_logits(1), _logits(2), _logits(3)],
            ),
            mock.patch.object(kr, "ngram_draft") as draft,
            mock.patch.object(kr.spec_decode, "enabled") as deep_enabled,
            mock.patch.object(kr, "prefetch_prev_token"),
            mock.patch.object(kr.time, "perf_counter_ns") as clock,
            mock.patch.dict(os.environ, {"K3_PREFETCH": "0"}),
        ):
            generated = kr.generate(
                [],
                object(),
                lambda ids: ids,
                [41],
                max_new=3,
                spec=False,
            )
        self.assertEqual(generated, [1, 2, 3])
        draft.assert_not_called()
        deep_enabled.assert_not_called()
        clock.assert_not_called()

    def test_prefetch_environment_is_snapshotted_once_per_request(self):
        original_get = kr.os.environ.get
        keys = []

        def counted_get(key, default=None):
            keys.append(key)
            if key == "K3_PREFETCH":
                return "1"
            return original_get(key, default)

        with (
            mock.patch.object(
                kr,
                "forward_pass",
                side_effect=[
                    _logits(1),
                    _logits(2),
                    _logits(3),
                    _logits(4),
                ],
            ),
            mock.patch.object(kr.spec_decode, "enabled", return_value=False),
            mock.patch.object(kr, "prefetch_prev_token") as prefetch,
            mock.patch.object(kr, "PREAD", False),
            mock.patch.object(kr.os.environ, "get", side_effect=counted_get),
        ):
            generated = kr.generate(
                [],
                object(),
                lambda ids: ids,
                [41],
                max_new=4,
                spec=False,
            )
        self.assertEqual(generated, [1, 2, 3, 4])
        self.assertEqual(keys.count("K3_PREFETCH"), 1)
        self.assertEqual(prefetch.call_count, 3)

    def test_pread_path_skips_guaranteed_noop_prefetch_calls(self):
        original_get = kr.os.environ.get
        keys = []

        def counted_get(key, default=None):
            keys.append(key)
            return original_get(key, default)

        with (
            mock.patch.object(
                kr,
                "forward_pass",
                side_effect=[_logits(1), _logits(2), _logits(3)],
            ),
            mock.patch.object(kr.spec_decode, "enabled", return_value=False),
            mock.patch.object(kr, "prefetch_prev_token") as prefetch,
            mock.patch.object(kr, "PREAD", True),
            mock.patch.object(kr.os.environ, "get", side_effect=counted_get),
        ):
            generated = kr.generate(
                [],
                object(),
                lambda ids: ids,
                [41],
                max_new=3,
                spec=False,
            )
        self.assertEqual(generated, [1, 2, 3])
        self.assertNotIn("K3_PREFETCH", keys)
        prefetch.assert_not_called()


class _ArgmaxVector:
    def __init__(self, values, counters):
        self._values = list(values)
        self._counters = counters

    def tolist(self):
        self._counters["bulk_transfers"] += 1
        return list(self._values)


class _VerifierRows:
    def __init__(self, values, counters):
        self._values = values
        self._counters = counters

    def argmax(self, dim):
        if dim != -1:
            raise AssertionError(f"unexpected argmax dim {dim}")
        self._counters["row_argmax_calls"] += 1
        return _ArgmaxVector(self._values, self._counters)


class _VerifierLogits:
    """Reject scalar-position reads so the test enforces one bulk handoff."""

    def __init__(self, values, counters):
        self._values = values
        self._counters = counters

    def __getitem__(self, index):
        if index != 0:
            self._counters["scalar_position_reads"] += 1
            raise AssertionError(f"unexpected scalar verifier read {index!r}")
        return _VerifierRows(self._values, self._counters)


class ShallowSpecArgmaxTests(unittest.TestCase):
    def test_accept_reads_both_argmax_ids_in_one_bulk_transfer(self):
        counters = {
            "row_argmax_calls": 0,
            "bulk_transfers": 0,
            "scalar_position_reads": 0,
        }
        verifier = _VerifierLogits([7, 8], counters)
        streamed = []
        with (
            mock.patch.object(
                kr,
                "forward_pass",
                side_effect=[_logits(1), verifier, _logits(10)],
            ),
            mock.patch.object(kr, "ngram_draft", return_value=7),
            mock.patch.object(kr, "snapshot_states", return_value={}),
            mock.patch.object(kr, "restore_states") as restore,
            mock.patch.object(kr.spec_decode, "ROLLBACK", "replay"),
            mock.patch.object(kr.spec_decode, "snapshot_mla", return_value={}),
            mock.patch.object(kr.spec_decode, "arm"),
            mock.patch.object(kr.spec_decode, "release"),
            mock.patch.object(kr.spec_decode, "rollback_replay"),
            mock.patch.object(kr.spec_decode, "enabled", return_value=False),
            mock.patch.object(kr, "prefetch_prev_token"),
            mock.patch.dict(os.environ, {"K3_PREFETCH": "0"}),
        ):
            generated = kr.generate(
                [],
                object(),
                lambda ids: ids,
                [41],
                max_new=3,
                spec=True,
                on_token=streamed.append,
            )
        self.assertEqual(generated, [1, 7, 8])
        self.assertEqual(streamed, generated)
        self.assertEqual(
            counters,
            {
                "row_argmax_calls": 1,
                "bulk_transfers": 1,
                "scalar_position_reads": 0,
            },
        )
        restore.assert_not_called()

    def test_miss_uses_first_bulk_id_and_replays_one_cache_row(self):
        counters = {
            "row_argmax_calls": 0,
            "bulk_transfers": 0,
            "scalar_position_reads": 0,
        }
        verifier = _VerifierLogits([9, 63], counters)
        streamed = []
        snapshot = object()
        with (
            mock.patch.object(
                kr,
                "forward_pass",
                side_effect=[_logits(1), verifier, _logits(10)],
            ),
            mock.patch.object(kr, "ngram_draft", return_value=7),
            mock.patch.object(
                kr, "snapshot_states", return_value=snapshot
            ),
            mock.patch.object(kr, "restore_states") as restore,
            mock.patch.object(kr.spec_decode, "ROLLBACK", "replay"),
            mock.patch.object(kr.spec_decode, "snapshot_mla", return_value={}),
            mock.patch.object(kr.spec_decode, "arm"),
            mock.patch.object(kr.spec_decode, "release"),
            mock.patch.object(
                kr.spec_decode, "rollback_replay"
            ) as replay,
            mock.patch.object(kr.spec_decode, "enabled", return_value=False),
            mock.patch.object(kr, "prefetch_prev_token"),
            mock.patch.dict(os.environ, {"K3_PREFETCH": "0"}),
        ):
            generated = kr.generate(
                [],
                object(),
                lambda ids: ids,
                [41],
                max_new=3,
                spec=True,
                on_token=streamed.append,
            )
        self.assertEqual(generated, [1, 9, 10])
        self.assertEqual(streamed, generated)
        self.assertEqual(counters["row_argmax_calls"], 1)
        self.assertEqual(counters["bulk_transfers"], 1)
        self.assertEqual(counters["scalar_position_reads"], 0)
        restore.assert_not_called()
        replay.assert_called_once_with(mock.ANY, 1, {})


class ReplayCaptureLifetimeTests(unittest.TestCase):
    def _step(self, rollback):
        logits = torch.zeros(1, 3, 32)
        logits[0, 0, 7] = 1
        logits[0, 1, 8] = 1
        logits[0, 2, 9] = 1
        with (
            mock.patch.object(kr.spec_decode, "ROLLBACK", rollback),
            mock.patch.object(kr.spec_decode, "next_depth", return_value=2),
            mock.patch.object(kr.spec_decode, "draft", return_value=[7, 8]),
            mock.patch.object(kr.spec_decode, "snapshot_mla", return_value={}),
            mock.patch.object(kr.spec_decode, "arm") as arm,
            mock.patch.object(kr.spec_decode, "release") as release,
            mock.patch.object(kr.spec_decode, "record"),
            mock.patch.object(kr, "snapshot_states", return_value={}),
            mock.patch.object(kr, "forward_pass", return_value=logits),
        ):
            new, _ = kr._spec_step_deep(
                [], object(), lambda ids: ids, [1, 2], 2, 1
            )
        return new, arm.call_count, release.call_count

    def test_replay_arms_and_releases_once(self):
        new, arms, releases = self._step("replay")
        self.assertEqual(new, [7, 8, 9])
        self.assertEqual((arms, releases), (1, 1))

    def test_rerun_never_arms_unused_capture(self):
        new, arms, releases = self._step("rerun")
        self.assertEqual(new, [7, 8, 9])
        self.assertEqual((arms, releases), (0, 0))

    def test_replay_releases_capture_after_forward_failure(self):
        with (
            mock.patch.object(kr.spec_decode, "ROLLBACK", "replay"),
            mock.patch.object(kr.spec_decode, "next_depth", return_value=2),
            mock.patch.object(kr.spec_decode, "draft", return_value=[7, 8]),
            mock.patch.object(kr.spec_decode, "snapshot_mla", return_value={}),
            mock.patch.object(kr.spec_decode, "arm") as arm,
            mock.patch.object(kr.spec_decode, "release") as release,
            mock.patch.object(
                kr, "forward_pass", side_effect=RuntimeError("synthetic")
            ),
            mock.patch.object(kr, "snapshot_states", return_value={}),
            mock.patch.object(kr, "restore_states"),
        ):
            with self.assertRaisesRegex(RuntimeError, "synthetic"):
                kr._spec_step_deep(
                    [], object(), lambda ids: ids, [1, 2], 2, 1
                )
        self.assertEqual((arm.call_count, release.call_count), (1, 1))


class ExactExternalDraftVerifierTests(unittest.TestCase):
    def test_native_dspark_value_audit_compares_replay_with_t1_oracle(self):
        class Capture:
            def __init__(self, rows):
                self.rows = rows
                self.discarded = False

            def discard(self):
                self.discarded = True

        class Owner:
            target_commit_mode = "sequential"

            def __init__(self):
                self.captures = []
                self.staged = None

            def new_target_capture(self, rows):
                result = Capture(rows)
                self.captures.append(result)
                return result

            def combine_target_captures(self, captures):
                return tuple(captures)

            def stage_verified_target(self, **kwargs):
                self.staged = kwargs

        class ValueCapture:
            pass

        def logits(tokens):
            result = torch.zeros(1, len(tokens), 64)
            for row, token in enumerate(tokens):
                result[0, row, token] = 1
            return result

        owner = Owner()
        evidence = {}
        cache = object()
        captures = [ValueCapture(), ValueCapture(), ValueCapture()]
        with (
            mock.patch.dict(
                os.environ, {"K3_DSPARK_VALUE_AUDIT": "1"}
            ),
            mock.patch.object(kr.spec_decode, "ROLLBACK", "replay"),
            mock.patch.object(kr.spec_decode, "snapshot_mla", return_value={}),
            mock.patch.object(kr.spec_decode, "arm") as arm,
            mock.patch.object(kr.spec_decode, "release") as release,
            mock.patch.object(
                kr.spec_decode, "rollback_replay", return_value={"keep": 2}
            ) as replay,
            mock.patch.object(kr, "snapshot_states", return_value=object()),
            mock.patch.object(kr, "restore_states") as restore,
            mock.patch.object(
                kr, "forward_pass",
                side_effect=[logits([7, 8]), logits([7]), logits([8])],
            ),
            mock.patch.object(
                kr.spec_value_audit,
                "LayerValueCapture",
                side_effect=captures,
            ),
            mock.patch.object(
                kr.spec_value_audit,
                "cache_digests",
                side_effect=[{"state": "replay"}, {"state": "sequential"}],
            ),
            mock.patch.object(
                kr.spec_value_audit,
                "combine_layer_captures",
                return_value="combined",
            ),
            mock.patch.object(
                kr.spec_value_audit,
                "compare_layer_captures",
                return_value={"exact": False, "first_mismatch": {"physical_layer": 2}},
            ),
            mock.patch.object(
                kr.spec_value_audit,
                "compare_logits",
                return_value={"exact": True},
            ),
            mock.patch.object(
                kr.spec_value_audit,
                "compare_cache_digests",
                return_value={"exact": False, "first_mismatch": "kda.2.recurrent"},
            ),
        ):
            new, _tag, accepted = kr._verify_draft_tokens_exact(
                [], cache, lambda ids: ids, 6, [7], 1,
                remaining=2,
                source="native-dspark",
                evidence=evidence,
                target_tap_owner=owner,
            )

        self.assertEqual(new, [7, 8])
        self.assertEqual(accepted, 1)
        arm.assert_called_once_with()
        replay.assert_called_once_with(
            cache,
            2,
            {},
            expected_mla_layers=kr._EXPECTED_MLA_LAYER_IDS,
            expected_kda_layers=kr._EXPECTED_KDA_LAYER_IDS,
        )
        release.assert_called_once_with()
        restore.assert_called_once()
        self.assertEqual(evidence["value_audit"]["layers"]["exact"], False)
        self.assertEqual(
            evidence["value_audit"]["cache"]["first_mismatch"],
            "kda.2.recurrent",
        )
        self.assertEqual(owner.staged["rows"], tuple(owner.captures[1:]))

    def test_native_dspark_full_accept_commits_target_state_token_by_token(self):
        class Capture:
            def __init__(self, rows):
                self.rows = rows
                self.discarded = False

            def discard(self):
                self.discarded = True

        class Owner:
            def __init__(self):
                self.target_commit_mode = "sequential"
                self.captures = []
                self.staged = None

            def new_target_capture(self, rows):
                capture = Capture(rows)
                self.captures.append(capture)
                return capture

            def combine_target_captures(self, captures):
                return tuple(captures)

            def stage_verified_target(self, **kwargs):
                self.staged = kwargs

        owner = Owner()
        verifier = _VerifierLogits(
            [7, 8, 9],
            {
                "row_argmax_calls": 0,
                "bulk_transfers": 0,
                "scalar_position_reads": 0,
            },
        )
        sequential = [
            _VerifierLogits(
                [token],
                {
                    "row_argmax_calls": 0,
                    "bulk_transfers": 0,
                    "scalar_position_reads": 0,
                },
            )
            for token in (7, 8, 9)
        ]
        forwarded = []

        def forward(_layers, _cache, hidden, **kwargs):
            forwarded.append((list(hidden), kwargs.get("target_tap_capture")))
            return [verifier, *sequential][len(forwarded) - 1]

        snapshot = object()
        evidence = {}
        with (
            mock.patch.object(kr.spec_decode, "ROLLBACK", "replay"),
            mock.patch.object(kr.spec_decode, "snapshot_mla", return_value={}),
            mock.patch.object(kr, "snapshot_states", return_value=snapshot),
            mock.patch.object(kr, "restore_states") as restore,
            mock.patch.object(kr, "forward_pass", side_effect=forward),
        ):
            new, _tag, accepted = kr._verify_draft_tokens_exact(
                [],
                object(),
                lambda ids: ids,
                6,
                [7, 8],
                1,
                remaining=3,
                source="native-dspark",
                evidence=evidence,
                target_tap_owner=owner,
            )

        self.assertEqual(new, [7, 8, 9])
        self.assertEqual(accepted, 2)
        self.assertEqual([ids for ids, _capture in forwarded], [
            [6, 7, 8],
            [6],
            [7],
            [8],
        ])
        restore.assert_called_once_with(mock.ANY, snapshot)
        self.assertTrue(owner.captures[0].discarded)
        self.assertEqual(
            owner.staged["rows"], tuple(owner.captures[1:])
        )
        self.assertEqual(
            owner.staged["committed_input_ids"], [6, 7, 8]
        )
        self.assertEqual(evidence["rollback_executed"], "sequential-rerun")

    def test_replay_full_accept_rebuilds_state(self):
        """Full accept certifies decisions, not wide-pass cache equality."""
        class Capture:
            pass

        class Owner:
            target_commit_mode = "replay"

            def __init__(self):
                self.capture = Capture()
                self.staged = None

            def new_target_capture(self, rows):
                self.rows = rows
                return self.capture

            def prefix_target_capture(self, capture, rows):
                return (capture, rows)

            def stage_verified_target(self, **kwargs):
                self.staged = kwargs

        owner = Owner()
        verifier = _VerifierLogits(
            [7, 8, 9],
            {
                "row_argmax_calls": 0,
                "bulk_transfers": 0,
                "scalar_position_reads": 0,
            },
        )
        evidence = {}
        cache = object()
        with (
            mock.patch.object(kr.spec_decode, "ROLLBACK", "replay"),
            mock.patch.object(kr.spec_decode, "snapshot_mla", return_value={}),
            mock.patch.object(kr.spec_decode, "arm") as arm,
            mock.patch.object(kr.spec_decode, "release") as release,
            mock.patch.object(kr.spec_decode, "rollback_replay") as replay,
            mock.patch.object(kr, "snapshot_states", return_value=object()),
            mock.patch.object(kr, "restore_states") as restore,
            mock.patch.object(kr, "forward_pass", return_value=verifier),
        ):
            new, _tag, accepted = kr._verify_draft_tokens_exact(
                [],
                cache,
                lambda ids: ids,
                6,
                [7, 8],
                1,
                remaining=3,
                source="native-dspark",
                evidence=evidence,
                target_tap_owner=owner,
            )

        self.assertEqual(new, [7, 8, 9])
        self.assertEqual(accepted, 2)
        arm.assert_called_once_with()
        release.assert_called_once_with()
        replay.assert_called_once_with(cache, 3, {})
        restore.assert_not_called()
        self.assertEqual(owner.staged["rows"], (owner.capture, 3))
        self.assertEqual(evidence["rollback_executed"], "state-replay")
        self.assertEqual(evidence["state_exactness"], "rebuilt")

    def test_row_exact_t_full_accept_still_rebuilds_state(self):
        class Capture:
            pass

        class Owner:
            target_commit_mode = "row-exact-T"

            def __init__(self):
                self.capture = Capture()
                self.staged = None

            def new_target_capture(self, rows):
                self.rows = rows
                return self.capture

            def prefix_target_capture(self, capture, rows):
                return (capture, rows)

            def stage_verified_target(self, **kwargs):
                self.staged = kwargs

        owner = Owner()
        verifier = _VerifierLogits(
            [7, 8, 9],
            {
                "row_argmax_calls": 0,
                "bulk_transfers": 0,
                "scalar_position_reads": 0,
            },
        )
        evidence = {}
        cache = object()
        recurrent_enabled = []

        @contextlib.contextmanager
        def recurrent_scope(_modeling, enabled):
            recurrent_enabled.append(enabled)
            yield

        with (
            mock.patch.object(kr.spec_decode, "ROLLBACK", "replay"),
            mock.patch.object(kr.spec_decode, "snapshot_mla", return_value={}),
            mock.patch.object(kr.spec_decode, "arm"),
            mock.patch.object(kr.spec_decode, "release"),
            mock.patch.object(kr.spec_decode, "rollback_replay") as replay,
            mock.patch.object(kr, "snapshot_states", return_value=object()),
            mock.patch.object(kr, "restore_states"),
            mock.patch.object(kr, "forward_pass", return_value=verifier),
            mock.patch.object(kr.row_exact_t, "assert_pass_invariants"),
            mock.patch.object(
                kr.row_exact_t,
                "kda_recurrent_scope",
                side_effect=recurrent_scope,
            ),
        ):
            new, _tag, accepted = kr._verify_draft_tokens_exact(
                [],
                cache,
                lambda ids: ids,
                6,
                [7, 8],
                1,
                remaining=3,
                source="native-dspark",
                evidence=evidence,
                target_tap_owner=owner,
            )

        self.assertEqual(new, [7, 8, 9])
        self.assertEqual(accepted, 2)
        # The exactness profile must never assume the equality it is trying to
        # establish, so it rebuilds even when nothing was rejected.
        replay.assert_called_once_with(cache, 3, {})
        self.assertEqual(evidence["rollback_executed"], "row-exact-T-replay")
        self.assertEqual(evidence["state_exactness"], "rebuilt")
        self.assertEqual(recurrent_enabled, [True])

    def test_wrong_hybrid_consensus_cannot_cross_target_verifier(self):
        class FixedAssistant:
            device = torch.device("cpu")
            max_assistant_tokens = 20
            confidence_threshold = 0.3

            def propose(self, _history, width):
                wrong = tuple(range(100, 100 + width))
                return ud.Proposal(
                    wrong,
                    width,
                    0.01,
                    raw_token_ids=wrong,
                    minimum_confidence=0.99,
                )

        hybrid = ud.HybridTextDrafter(
            FixedAssistant(), FixedAssistant()
        )
        proposal = hybrid.propose([6], 3)
        self.assertEqual(proposal.token_ids, (100, 101, 102))
        verifier = _VerifierLogits(
            [7, 20, 30, 40],
            {
                "row_argmax_calls": 0,
                "bulk_transfers": 0,
                "scalar_position_reads": 0,
            },
        )
        narrow = _VerifierLogits(
            [7],
            {
                "row_argmax_calls": 0,
                "bulk_transfers": 0,
                "scalar_position_reads": 0,
            },
        )
        with (
            mock.patch.object(
                kr.spec_decode, "snapshot_mla", return_value={}
            ),
            mock.patch.object(kr, "snapshot_states", return_value={}),
            mock.patch.object(kr, "restore_states"),
            mock.patch.object(
                kr, "forward_pass", side_effect=[verifier, narrow]
            ),
        ):
            new, _tag, accepted = kr._verify_draft_tokens_exact(
                [],
                object(),
                lambda ids: ids,
                6,
                list(proposal.token_ids),
                1,
                remaining=4,
                source="uag",
            )
        self.assertEqual(new, [7])
        self.assertEqual(accepted, 0)
        self.assertNotIn(100, new)

    def test_partial_uag_match_restores_and_reruns_certified_prefix(self):
        counters = {
            "row_argmax_calls": 0,
            "bulk_transfers": 0,
            "scalar_position_reads": 0,
        }
        verifier = _VerifierLogits([7, 20, 30, 40], counters)
        narrow = _VerifierLogits([7, 20], counters)
        snapshot = object()
        with (
            mock.patch.object(kr.spec_decode, "ROLLBACK", "replay"),
            mock.patch.object(
                kr.spec_decode, "snapshot_mla", return_value={2: 10}
            ),
            mock.patch.object(kr.spec_decode, "arm"),
            mock.patch.object(kr.spec_decode, "release"),
            mock.patch.object(kr.spec_decode, "rollback_replay") as replay,
            mock.patch.object(kr, "snapshot_states", return_value=snapshot),
            mock.patch.object(kr, "restore_states") as restore,
            mock.patch.object(
                kr, "forward_pass", side_effect=[verifier, narrow]
            ),
        ):
            new, tag, accepted = kr._verify_draft_tokens_exact(
                [],
                object(),
                lambda ids: ids,
                6,
                [7, 8, 9],
                1,
                remaining=9,
                source="uag",
            )
        self.assertEqual(new, [7, 20])
        self.assertEqual(accepted, 1)
        self.assertIn("uag+2", tag)
        replay.assert_not_called()
        restore.assert_called_once_with(mock.ANY, snapshot)
        self.assertEqual(counters["bulk_transfers"], 2)

    def test_output_budget_truncates_cache_even_on_full_match(self):
        verifier = _VerifierLogits(
            [7, 8, 9, 10],
            {
                "row_argmax_calls": 0,
                "bulk_transfers": 0,
                "scalar_position_reads": 0,
            },
        )
        narrow = _VerifierLogits(
            [7, 8],
            {
                "row_argmax_calls": 0,
                "bulk_transfers": 0,
                "scalar_position_reads": 0,
            },
        )
        snapshot = object()
        with (
            mock.patch.object(kr.spec_decode, "ROLLBACK", "replay"),
            mock.patch.object(kr.spec_decode, "snapshot_mla", return_value={}),
            mock.patch.object(kr.spec_decode, "arm"),
            mock.patch.object(kr.spec_decode, "release"),
            mock.patch.object(kr.spec_decode, "rollback_replay") as replay,
            mock.patch.object(
                kr, "snapshot_states", return_value=snapshot
            ),
            mock.patch.object(kr, "restore_states") as restore,
            mock.patch.object(
                kr, "forward_pass", side_effect=[verifier, narrow]
            ),
        ):
            new, _tag, accepted = kr._verify_draft_tokens_exact(
                [],
                object(),
                lambda ids: ids,
                6,
                [7, 8, 9],
                1,
                remaining=2,
                source="uag",
            )
        self.assertEqual(new, [7, 8])
        self.assertEqual(accepted, 2)
        replay.assert_not_called()
        restore.assert_called_once_with(mock.ANY, snapshot)

    def test_eos_is_the_last_emitted_and_cached_boundary(self):
        verifier = _VerifierLogits(
            [7, kr.EOS_ID, 9, 10],
            {
                "row_argmax_calls": 0,
                "bulk_transfers": 0,
                "scalar_position_reads": 0,
            },
        )
        narrow = _VerifierLogits(
            [7, kr.EOS_ID],
            {
                "row_argmax_calls": 0,
                "bulk_transfers": 0,
                "scalar_position_reads": 0,
            },
        )
        snapshot = object()
        with (
            mock.patch.object(kr.spec_decode, "ROLLBACK", "replay"),
            mock.patch.object(kr.spec_decode, "snapshot_mla", return_value={}),
            mock.patch.object(kr.spec_decode, "arm"),
            mock.patch.object(kr.spec_decode, "release"),
            mock.patch.object(kr.spec_decode, "rollback_replay") as replay,
            mock.patch.object(
                kr, "snapshot_states", return_value=snapshot
            ),
            mock.patch.object(kr, "restore_states") as restore,
            mock.patch.object(
                kr, "forward_pass", side_effect=[verifier, narrow]
            ),
        ):
            new, _tag, accepted = kr._verify_draft_tokens_exact(
                [],
                object(),
                lambda ids: ids,
                6,
                [7, 8, 9],
                1,
                remaining=8,
                source="uag",
            )
        self.assertEqual(new, [7, kr.EOS_ID])
        self.assertEqual(accepted, 1)
        replay.assert_not_called()
        restore.assert_called_once_with(mock.ANY, snapshot)

    def test_verifier_failure_restores_pristine_target_state(self):
        snapshot = object()
        with (
            mock.patch.object(kr.spec_decode, "ROLLBACK", "replay"),
            mock.patch.object(kr.spec_decode, "snapshot_mla", return_value={}),
            mock.patch.object(kr.spec_decode, "arm"),
            mock.patch.object(kr.spec_decode, "release"),
            mock.patch.object(kr, "snapshot_states", return_value=snapshot),
            mock.patch.object(kr, "restore_states") as restore,
            mock.patch.object(
                kr, "forward_pass", side_effect=RuntimeError("synthetic")
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "synthetic"):
                kr._verify_draft_tokens_exact(
                    [],
                    object(),
                    lambda ids: ids,
                    6,
                    [7],
                    1,
                    remaining=2,
                    source="uag",
                )
        restore.assert_called_once_with(mock.ANY, snapshot)

    def test_restore_failure_is_distinct_and_fatal(self):
        with (
            mock.patch.object(kr.spec_decode, "ROLLBACK", "replay"),
            mock.patch.object(kr.spec_decode, "snapshot_mla", return_value={}),
            mock.patch.object(kr.spec_decode, "arm"),
            mock.patch.object(kr.spec_decode, "release"),
            mock.patch.object(kr, "snapshot_states", return_value={}),
            mock.patch.object(
                kr, "restore_states", side_effect=RuntimeError("restore")
            ),
            mock.patch.object(
                kr, "forward_pass", side_effect=RuntimeError("verifier")
            ),
        ):
            with self.assertRaises(kr.ExactVerifierRestoreError):
                kr._verify_draft_tokens_exact(
                    [],
                    object(),
                    lambda ids: ids,
                    6,
                    [7],
                    1,
                    remaining=2,
                    source="uag",
                )


class UniversalDraftGeneratePolicyTests(unittest.TestCase):
    class Drafter:
        def __init__(self, fail=False, bookkeeping_fail=False):
            self.widths = []
            self.fail = fail
            self.bookkeeping_fail = bookkeeping_fail
            self.failures = 0
            self.verified = []

        def propose(self, history, width):
            self.widths.append(width)
            if self.fail:
                raise RuntimeError("synthetic draft failure")
            return type("Proposal", (), {
                "token_ids": tuple(range(100, 100 + width))
            })()

        def record_verified(self, accepted, emitted):
            if self.bookkeeping_fail:
                raise RuntimeError("synthetic bookkeeping failure")
            self.verified.append((accepted, emitted))

    def test_probe_qualifies_then_expands_to_eight_drafts(self):
        drafter = self.Drafter()
        with (
            mock.patch.object(kr, "forward_pass", return_value=_logits(1)),
            mock.patch.object(
                kr,
                "_verify_draft_tokens_exact",
                side_effect=[
                    ([2, 3, 4], " uag+3", 2),
                    (list(range(5, 14)), " uag+9", 8),
                ],
            ),
            mock.patch.object(kr, "prefetch_prev_token"),
            mock.patch.dict(
                os.environ,
                {
                    "K3_PREFETCH": "0",
                    "K3_UAG_PROBE_DRAFTS": "2",
                    "K3_UAG_MAX_DRAFTS": "8",
                },
            ),
        ):
            generated = kr.generate(
                [],
                object(),
                lambda ids: ids,
                [41],
                max_new=13,
                spec=True,
                universal_drafter=drafter,
            )
        self.assertEqual(generated, list(range(1, 14)))
        self.assertEqual(drafter.widths, [2, 8])
        self.assertEqual(drafter.verified, [(2, 3), (8, 9)])

    def test_confidence_skip_uses_one_target_token_then_retries_wide(self):
        class ConfidenceDrafter(self.Drafter):
            def propose(self, history, width):
                self.widths.append(width)
                if len(self.widths) == 2:
                    return type("Proposal", (), {
                        "token_ids": (),
                        "confidence_stopped": True,
                    })()
                return type("Proposal", (), {
                    "token_ids": tuple(range(100, 100 + width)),
                    "confidence_stopped": False,
                })()

        drafter = ConfidenceDrafter()
        with (
            mock.patch.object(
                kr, "forward_pass", side_effect=[_logits(1), _logits(5)]
            ),
            mock.patch.object(
                kr,
                "_verify_draft_tokens_exact",
                side_effect=[
                    ([2, 3, 4], " uag+3", 2),
                    (list(range(6, 15)), " uag+9", 8),
                ],
            ),
            mock.patch.object(kr, "prefetch_prev_token"),
            mock.patch.dict(
                os.environ,
                {
                    "K3_PREFETCH": "0",
                    "K3_UAG_PROBE_DRAFTS": "2",
                    "K3_UAG_MAX_DRAFTS": "8",
                },
            ),
        ):
            generated = kr.generate(
                [],
                object(),
                lambda ids: ids,
                [41],
                max_new=14,
                spec=True,
                universal_drafter=drafter,
            )
        self.assertEqual(generated, list(range(1, 15)))
        self.assertEqual(drafter.widths, [2, 8, 8])
        self.assertEqual(drafter.verified, [(2, 3), (8, 9)])

    def test_failed_proposal_disables_only_this_request(self):
        drafter = self.Drafter(fail=True)
        notices = []
        with (
            mock.patch.object(
                kr,
                "forward_pass",
                side_effect=[_logits(1), _logits(2), _logits(3)],
            ),
            mock.patch.object(kr, "prefetch_prev_token"),
            mock.patch.dict(os.environ, {"K3_PREFETCH": "0"}),
        ):
            generated = kr.generate(
                [],
                object(),
                lambda ids: ids,
                [41],
                max_new=3,
                spec=True,
                on_notice=notices.append,
                universal_drafter=drafter,
            )
        self.assertEqual(generated, [1, 2, 3])
        self.assertEqual(drafter.widths, [1])
        self.assertEqual(drafter.failures, 1)
        self.assertEqual(len(notices), 1)
        self.assertIn("proposal failed safely", notices[0])

    def test_bookkeeping_failure_keeps_already_certified_tokens(self):
        drafter = self.Drafter(bookkeeping_fail=True)
        with (
            mock.patch.object(kr, "forward_pass", return_value=_logits(1)) as fwd,
            mock.patch.object(
                kr,
                "_verify_draft_tokens_exact",
                return_value=([2, 3], " uag+2", 1),
            ),
            mock.patch.object(kr, "prefetch_prev_token"),
            mock.patch.dict(os.environ, {"K3_PREFETCH": "0"}),
        ):
            generated = kr.generate(
                [],
                object(),
                lambda ids: ids,
                [41],
                max_new=3,
                spec=True,
                universal_drafter=drafter,
            )
        self.assertEqual(generated, [1, 2, 3])
        self.assertEqual(fwd.call_count, 1)
        self.assertEqual(drafter.failures, 1)

    def test_one_token_request_never_calls_assistant(self):
        drafter = self.Drafter()
        with mock.patch.object(
            kr, "forward_pass", return_value=_logits(1)
        ):
            generated = kr.generate(
                [],
                object(),
                lambda ids: ids,
                [41],
                max_new=1,
                spec=True,
                universal_drafter=drafter,
            )
        self.assertEqual(generated, [1])
        self.assertEqual(drafter.widths, [])

    def test_fatal_restore_error_is_not_swallowed_into_t1_fallback(self):
        drafter = self.Drafter()
        finish_calls = []
        drafter.finish_request = lambda: finish_calls.append("finish")
        with (
            mock.patch.object(kr, "forward_pass", return_value=_logits(1)) as fwd,
            mock.patch.object(
                kr,
                "_verify_draft_tokens_exact",
                side_effect=kr.ExactVerifierRestoreError("fatal"),
            ),
            mock.patch.object(kr, "prefetch_prev_token"),
            mock.patch.dict(os.environ, {"K3_PREFETCH": "0"}),
        ):
            with self.assertRaises(kr.ExactVerifierRestoreError):
                kr.generate(
                    [],
                    object(),
                    lambda ids: ids,
                    [41],
                    max_new=3,
                    spec=True,
                    universal_drafter=drafter,
                )
        self.assertEqual(fwd.call_count, 1)
        self.assertEqual(finish_calls, ["finish"])

    def test_cleanup_failure_does_not_mask_fatal_generation_error(self):
        drafter = self.Drafter()
        drafter.finish_request = mock.Mock(
            side_effect=RuntimeError("synthetic cleanup failure")
        )
        notices = []
        with (
            mock.patch.object(kr, "forward_pass", return_value=_logits(1)),
            mock.patch.object(
                kr,
                "_verify_draft_tokens_exact",
                side_effect=kr.ExactVerifierRestoreError("original fatal"),
            ),
            mock.patch.object(kr, "prefetch_prev_token"),
            mock.patch.dict(os.environ, {"K3_PREFETCH": "0"}),
        ):
            with self.assertRaisesRegex(
                kr.ExactVerifierRestoreError, "original fatal"
            ):
                kr.generate(
                    [],
                    object(),
                    lambda ids: ids,
                    [41],
                    max_new=3,
                    spec=True,
                    universal_drafter=drafter,
                    on_notice=notices.append,
                )

        drafter.finish_request.assert_called_once_with()
        self.assertEqual(len(notices), 1)
        self.assertIn("synthetic cleanup failure", notices[0])


class ExactSpecAuditTests(unittest.TestCase):
    def test_restore_removes_mla_state_created_after_snapshot(self):
        class Cache:
            recurrent_states = [None] * kr.NL
            conv_states = [None] * kr.NL
            key_cache = [None] * kr.NL
            value_cache = [None] * kr.NL

        cache = Cache()
        snap = kr.snapshot_states(cache, expected_mla_layers=[0])
        cache.key_cache[0] = torch.zeros(1, 2, 1, 3)
        cache.value_cache[0] = torch.zeros(1, 2, 1, 5)

        kr.restore_states(cache, snap)

        self.assertIsNone(cache.key_cache[0])
        self.assertIsNone(cache.value_cache[0])

    def test_oracle_rejects_wrong_prefill_token_before_emit(self):
        import spec_exact_oracle as oracle

        manifest = oracle.build_manifest(
            {
                "token_ids": list(range(1, 21)),
                "text": "reference",
                "input_token_ids": [41],
                "chat": False,
                "exactness_config": {},
            },
            vocab_size=64,
        )
        case_data = next(
            case for case in manifest["cases"]
            if case["case_id"] == "t2-full"
        )
        runtime = oracle.RuntimeCase(manifest, case_data, "rerun")
        emitted = []
        with mock.patch.object(
            kr, "forward_pass", return_value=_logits(9, vocab=64)
        ) as forward:
            with self.assertRaisesRegex(
                RuntimeError,
                r"oracle completion_token_ids exact mismatch",
            ):
                kr.generate(
                    [],
                    object(),
                    lambda ids: ids,
                    [41],
                    max_new=20,
                    spec=True,
                    on_token=emitted.append,
                    exact_spec_case=runtime,
                )

        self.assertEqual(emitted, [])
        self.assertEqual(forward.call_count, 1)
        self.assertFalse(runtime.status()["used"])

    def test_truthy_spec_env_runs_depth_one_oracle_path(self):
        class RuntimeCase:
            def __init__(self):
                self.calls = []
                self.used = False

            def draft(self, history, depth):
                self.calls.append((list(history), depth))
                if self.used:
                    return []
                self.used = True
                return [7]

            def status(self):
                return {
                    "case_id": "t2-full",
                    "used": self.used,
                    "requested_d": 1,
                    "verify_t": 2,
                    "expected_accepted_drafts": 1,
                    "expected_emitted_token_ids": [7, 8],
                    "expected_tail_token_ids": [],
                    "expected_completion_token_ids": [1, 7, 8],
                }

        runtime = RuntimeCase()
        verifier = torch.zeros(1, 2, 32)
        verifier[0, 0, 7] = 1
        verifier[0, 1, 8] = 1
        with (
            mock.patch.object(kr, "_spec_audit_enabled", return_value=False),
            mock.patch.object(kr.spec_decode, "enabled", return_value=False),
            mock.patch.object(kr.spec_decode, "next_depth", return_value=1),
            mock.patch.object(kr.spec_decode, "ROLLBACK", "rerun"),
            mock.patch.object(kr.spec_decode, "snapshot_mla", return_value={}),
            mock.patch.object(kr.spec_decode, "record"),
            mock.patch.object(kr, "snapshot_states", return_value={}),
            mock.patch.object(
                kr,
                "forward_pass",
                side_effect=[_logits(1), verifier, _logits(9)],
            ),
            mock.patch.object(kr, "prefetch_prev_token"),
            mock.patch.dict(
                os.environ,
                {"K3_PREFETCH": "0", "K3_SPEC": "true"},
            ),
        ):
            generated = kr.generate(
                [],
                object(),
                lambda ids: ids,
                [41],
                max_new=3,
                spec=None,
                exact_spec_case=runtime,
            )

        self.assertEqual(generated, [1, 7, 8])
        self.assertEqual(runtime.calls, [([41, 1], 1)])

    def test_oracle_rejects_wrong_verifier_outcome_before_emit(self):
        import spec_exact_oracle as oracle

        manifest = oracle.build_manifest(
            {
                "token_ids": list(range(1, 21)),
                "text": "reference",
                "input_token_ids": [41],
                "chat": False,
                "exactness_config": {},
            },
            vocab_size=64,
        )
        case_data = next(
            case for case in manifest["cases"]
            if case["case_id"] == "t2-full"
        )
        runtime = oracle.RuntimeCase(manifest, case_data, "rerun")
        emitted = []
        calls = {"count": 0}

        def wrong_forward(_layers, _cache, embedded, **_kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                return _logits(1)
            if len(embedded) == 2:
                logits = torch.zeros(1, 2, 64)
                logits[0, 0, 9] = 1
                logits[0, 1, 10] = 1
                return logits
            return _logits(9, vocab=64)

        with (
            mock.patch.object(kr, "_spec_audit_enabled", return_value=False),
            mock.patch.object(kr.spec_decode, "enabled", return_value=False),
            mock.patch.object(kr.spec_decode, "next_depth", return_value=1),
            mock.patch.object(kr.spec_decode, "ROLLBACK", "rerun"),
            mock.patch.object(kr.spec_decode, "snapshot_mla", return_value={}),
            mock.patch.object(kr.spec_decode, "record"),
            mock.patch.object(kr, "snapshot_states", return_value={}),
            mock.patch.object(kr, "restore_states"),
            mock.patch.object(kr, "forward_pass", side_effect=wrong_forward),
            mock.patch.object(kr, "prefetch_prev_token"),
            mock.patch.dict(os.environ, {"K3_PREFETCH": "0"}),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                r"oracle accepted_drafts exact mismatch",
            ):
                kr.generate(
                    [],
                    object(),
                    lambda ids: ids,
                    [41],
                    max_new=20,
                    spec=True,
                    on_token=emitted.append,
                    exact_spec_case=runtime,
                )

        self.assertEqual(emitted, [1])

    def test_oracle_rejects_wrong_tail_token_before_emit(self):
        import spec_exact_oracle as oracle

        manifest = oracle.build_manifest(
            {
                "token_ids": list(range(1, 21)),
                "text": "reference",
                "input_token_ids": [41],
                "chat": False,
                "exactness_config": {},
            },
            vocab_size=64,
        )
        case_data = next(
            case for case in manifest["cases"]
            if case["case_id"] == "t2-full"
        )
        runtime = oracle.RuntimeCase(manifest, case_data, "rerun")
        emitted = []
        calls = {"count": 0}

        def wrong_tail(_layers, _cache, embedded, **_kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                return _logits(1)
            if len(embedded) == 2:
                logits = torch.zeros(1, 2, 64)
                logits[0, 0, 2] = 1
                logits[0, 1, 3] = 1
                return logits
            return _logits(9, vocab=64)

        with (
            mock.patch.object(kr, "_spec_audit_enabled", return_value=False),
            mock.patch.object(kr.spec_decode, "enabled", return_value=False),
            mock.patch.object(kr.spec_decode, "next_depth", return_value=1),
            mock.patch.object(kr.spec_decode, "ROLLBACK", "rerun"),
            mock.patch.object(kr.spec_decode, "snapshot_mla", return_value={}),
            mock.patch.object(kr.spec_decode, "record"),
            mock.patch.object(kr, "snapshot_states", return_value={}),
            mock.patch.object(kr, "forward_pass", side_effect=wrong_tail),
            mock.patch.object(kr, "prefetch_prev_token"),
            mock.patch.dict(os.environ, {"K3_PREFETCH": "0"}),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                r"oracle tail token 0 exact mismatch",
            ):
                kr.generate(
                    [],
                    object(),
                    lambda ids: ids,
                    [41],
                    max_new=20,
                    spec=True,
                    on_token=emitted.append,
                    exact_spec_case=runtime,
                )

        self.assertEqual(emitted, [1, 2, 3])

    def test_oracle_rejects_wrong_completion_token_after_tail_window(self):
        import spec_exact_oracle as oracle

        manifest = oracle.build_manifest(
            {
                "token_ids": list(range(1, 21)),
                "text": "reference",
                "input_token_ids": [41],
                "chat": False,
                "exactness_config": {},
            },
            vocab_size=64,
        )
        case_data = next(
            case for case in manifest["cases"]
            if case["case_id"] == "t2-full"
        )
        runtime = oracle.RuntimeCase(manifest, case_data, "rerun")
        emitted = []
        calls = {"count": 0, "tail": 0}

        def late_wrong(_layers, _cache, embedded, **_kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                return _logits(1)
            if len(embedded) == 2:
                logits = torch.zeros(1, 2, 64)
                logits[0, 0, 2] = 1
                logits[0, 1, 3] = 1
                return logits
            token = 4 + calls["tail"] if calls["tail"] < 8 else 60
            calls["tail"] += 1
            return _logits(token, vocab=64)

        with (
            mock.patch.object(kr, "_spec_audit_enabled", return_value=False),
            mock.patch.object(kr.spec_decode, "enabled", return_value=False),
            mock.patch.object(kr.spec_decode, "next_depth", return_value=1),
            mock.patch.object(kr.spec_decode, "ROLLBACK", "rerun"),
            mock.patch.object(kr.spec_decode, "snapshot_mla", return_value={}),
            mock.patch.object(kr.spec_decode, "record"),
            mock.patch.object(kr, "snapshot_states", return_value={}),
            mock.patch.object(kr, "forward_pass", side_effect=late_wrong),
            mock.patch.object(kr, "prefetch_prev_token"),
            mock.patch.dict(os.environ, {"K3_PREFETCH": "0"}),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                r"oracle completion_token_ids exact mismatch",
            ):
                kr.generate(
                    [],
                    object(),
                    lambda ids: ids,
                    [41],
                    max_new=20,
                    spec=True,
                    on_token=emitted.append,
                    exact_spec_case=runtime,
                )

        self.assertEqual(emitted, list(range(1, 12)))

    def test_oracle_rejects_incomplete_exact_completion(self):
        import spec_exact_oracle as oracle

        manifest = oracle.build_manifest(
            {
                "token_ids": list(range(1, 21)),
                "text": "reference",
                "input_token_ids": [41],
                "chat": False,
                "exactness_config": {},
            },
            vocab_size=64,
        )
        case_data = next(
            case for case in manifest["cases"]
            if case["case_id"] == "t2-full"
        )
        runtime = oracle.RuntimeCase(manifest, case_data, "rerun")
        calls = {"count": 0}

        def correct_prefix(_layers, _cache, embedded, **_kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                return _logits(1)
            if len(embedded) == 2:
                logits = torch.zeros(1, 2, 64)
                logits[0, 0, 2] = 1
                logits[0, 1, 3] = 1
                return logits
            return _logits(int(embedded[-1]) + 1, vocab=64)

        with (
            mock.patch.object(kr, "_spec_audit_enabled", return_value=False),
            mock.patch.object(kr.spec_decode, "enabled", return_value=False),
            mock.patch.object(kr.spec_decode, "next_depth", return_value=1),
            mock.patch.object(kr.spec_decode, "ROLLBACK", "rerun"),
            mock.patch.object(kr.spec_decode, "snapshot_mla", return_value={}),
            mock.patch.object(kr.spec_decode, "record"),
            mock.patch.object(kr, "snapshot_states", return_value={}),
            mock.patch.object(kr, "forward_pass", side_effect=correct_prefix),
            mock.patch.object(kr, "prefetch_prev_token"),
            mock.patch.dict(os.environ, {"K3_PREFETCH": "0"}),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                r"oracle completion length exact mismatch",
            ):
                kr.generate(
                    [],
                    object(),
                    lambda ids: ids,
                    [41],
                    max_new=11,
                    spec=True,
                    exact_spec_case=runtime,
                )

    def test_verifier_evidence_records_actual_width_and_decisions(self):
        verifier = _VerifierLogits(
            [7, 20, 30],
            {
                "row_argmax_calls": 0,
                "bulk_transfers": 0,
                "scalar_position_reads": 0,
            },
        )
        narrow = _VerifierLogits(
            [7, 20],
            {
                "row_argmax_calls": 0,
                "bulk_transfers": 0,
                "scalar_position_reads": 0,
            },
        )
        evidence = {}
        with (
            mock.patch.object(kr, "_spec_audit_enabled", return_value=False),
            mock.patch.object(kr.spec_decode, "ROLLBACK", "rerun"),
            mock.patch.object(kr.spec_decode, "snapshot_mla", return_value={}),
            mock.patch.object(kr, "snapshot_states", return_value=object()),
            mock.patch.object(kr, "restore_states"),
            mock.patch.object(
                kr, "forward_pass", side_effect=[verifier, narrow]
            ),
        ):
            new, _tag, accepted = kr._verify_draft_tokens_exact(
                [],
                object(),
                lambda ids: ids,
                6,
                [7, 8],
                4,
                remaining=3,
                source="oracle",
                evidence=evidence,
            )
        self.assertEqual(new, [7, 20])
        self.assertEqual(accepted, 1)
        self.assertEqual(evidence["requested_d"], 2)
        self.assertEqual(evidence["actual_verify_t"], 3)
        self.assertEqual(evidence["target_argmax_ids"], [7, 20, 30])
        self.assertEqual(evidence["emitted_token_ids"], [7, 20])

    def test_partial_rerun_audits_wide_restore_and_commit_cache(self):
        verifier = _VerifierLogits(
            [7, 20, 30],
            {
                "row_argmax_calls": 0,
                "bulk_transfers": 0,
                "scalar_position_reads": 0,
            },
        )
        narrow = _VerifierLogits(
            [7, 20],
            {
                "row_argmax_calls": 0,
                "bulk_transfers": 0,
                "scalar_position_reads": 0,
            },
        )
        evidence = {}
        audits = []

        def audit_cache(
            _cache,
            mla_len,
            keep,
            expected_mla_layers=None,
            expected_kda_layers=None,
            phase="cache",
        ):
            del mla_len
            audits.append((
                phase,
                keep,
                tuple(expected_mla_layers or ()),
                tuple(expected_kda_layers or ()),
            ))
            return {"phase": phase, "complete": True, "expected_keep": keep}

        with (
            mock.patch.object(kr, "_spec_audit_enabled", return_value=True),
            mock.patch.object(kr.spec_decode, "ROLLBACK", "rerun"),
            mock.patch.object(
                kr.spec_decode, "snapshot_mla", return_value={0: 5}
            ),
            mock.patch.object(
                kr.spec_decode, "audit_cache", side_effect=audit_cache
            ),
            mock.patch.object(kr, "snapshot_states", return_value=object()),
            mock.patch.object(kr, "restore_states"),
            mock.patch.object(
                kr, "forward_pass", side_effect=[verifier, narrow]
            ),
        ):
            new, _tag, accepted = kr._verify_draft_tokens_exact(
                [],
                object(),
                lambda ids: ids,
                6,
                [7, 8],
                4,
                remaining=3,
                source="oracle",
                evidence=evidence,
            )

        self.assertEqual(new, [7, 20])
        self.assertEqual(accepted, 1)
        self.assertEqual(
            [(phase, keep) for phase, keep, _mla, _kda in audits],
            [
                ("oracle-before", 0),
                ("oracle-rerun-wide", 3),
                ("oracle-rerun-restored", 0),
                ("oracle-committed", 2),
            ],
        )
        self.assertTrue(all(
            mla == tuple(kr._EXPECTED_MLA_LAYER_IDS)
            for _phase, _keep, mla, _kda in audits
        ))
        self.assertTrue(all(
            kda == tuple(kr._EXPECTED_KDA_LAYER_IDS)
            for _phase, _keep, _mla, kda in audits
        ))
        self.assertTrue(evidence["cache_after_verify"]["complete"])
        self.assertTrue(evidence["cache_restored"]["complete"])

    def test_verifier_events_use_explicit_request_log_not_process_global(self):
        verifier = _VerifierLogits(
            [7, 8],
            {
                "row_argmax_calls": 0,
                "bulk_transfers": 0,
                "scalar_position_reads": 0,
            },
        )
        request_events = []
        evidence = {}
        prior_events = list(kr._SPEC_VERIFIER_EVENTS)
        kr._SPEC_VERIFIER_EVENTS.clear()
        try:
            with (
                mock.patch.object(
                    kr, "_spec_audit_enabled", return_value=False
                ),
                mock.patch.object(kr.spec_decode, "ROLLBACK", "rerun"),
                mock.patch.object(
                    kr.spec_decode, "snapshot_mla", return_value={}
                ),
                mock.patch.object(kr, "snapshot_states", return_value={}),
                mock.patch.object(kr, "forward_pass", return_value=verifier),
            ):
                kr._verify_draft_tokens_exact(
                    [],
                    object(),
                    lambda ids: ids,
                    6,
                    [7],
                    4,
                    remaining=2,
                    source="oracle",
                    evidence=evidence,
                    verifier_events=request_events,
                )

            self.assertEqual(kr._SPEC_VERIFIER_EVENTS, [])
            self.assertEqual(len(request_events), 1)
            self.assertEqual(request_events[0]["emitted_token_ids"], [7, 8])
            self.assertEqual(evidence["emitted_token_ids"], [7, 8])
        finally:
            kr._SPEC_VERIFIER_EVENTS[:] = prior_events

    def test_runtime_status_only_includes_explicit_complete_event_log(self):
        events = [{"step": step} for step in range(70)]
        prior_events = list(kr._SPEC_VERIFIER_EVENTS)
        kr._SPEC_VERIFIER_EVENTS[:] = events
        try:
            self.assertEqual(
                kr._spec_runtime_status()["verifier_events"], []
            )
            self.assertEqual(
                kr._spec_runtime_status(
                    verifier_events=events
                )["verifier_events"],
                events,
            )
        finally:
            kr._SPEC_VERIFIER_EVENTS[:] = prior_events

    def test_oracle_injects_once_then_runs_t1_tail_with_step_evidence(self):
        class RuntimeCase:
            def __init__(self):
                self.used = False
                self.calls = []

            def draft(self, history, depth):
                self.calls.append((list(history), depth))
                if self.used:
                    return []
                self.used = True
                return [7, 8]

            def status(self):
                return {
                    "case_id": "t3-full",
                    "used": self.used,
                    "requested_d": 2,
                    "verify_t": 3,
                    "expected_accepted_drafts": 2,
                    "expected_emitted_token_ids": [7, 8, 9],
                    "expected_tail_token_ids": [10],
                    "expected_completion_token_ids": [1, 7, 8, 9, 10],
                }

        runtime = RuntimeCase()
        verifier = torch.zeros(1, 3, 32)
        verifier[0, 0, 7] = 1
        verifier[0, 1, 8] = 1
        verifier[0, 2, 9] = 1
        evidence = []
        with (
            mock.patch.object(kr, "_spec_audit_enabled", return_value=False),
            mock.patch.object(kr.spec_decode, "enabled", return_value=False),
            mock.patch.object(kr.spec_decode, "next_depth", return_value=2),
            mock.patch.object(kr.spec_decode, "ROLLBACK", "replay"),
            mock.patch.object(kr.spec_decode, "snapshot_mla", return_value={}),
            mock.patch.object(kr.spec_decode, "arm"),
            mock.patch.object(kr.spec_decode, "release"),
            mock.patch.object(kr.spec_decode, "record"),
            mock.patch.object(kr, "snapshot_states", return_value={}),
            mock.patch.object(
                kr,
                "forward_pass",
                side_effect=[_logits(1), verifier, _logits(10)],
            ),
            mock.patch.object(kr, "prefetch_prev_token"),
            mock.patch.dict(os.environ, {"K3_PREFETCH": "0"}),
        ):
            generated = kr.generate(
                [],
                object(),
                lambda ids: ids,
                [41],
                max_new=5,
                spec=True,
                exact_spec_case=runtime,
                on_step_evidence=lambda step, item: evidence.append(
                    (step, item)
                ),
            )
        self.assertEqual(generated, [1, 7, 8, 9, 10])
        self.assertEqual(runtime.calls, [([41, 1], 2), ([41, 1, 7, 8, 9], 0)])
        self.assertEqual([item[1]["source"] for item in evidence], [
            "oracle", "oracle-tail"
        ])
        self.assertEqual(evidence[0][1]["actual_verify_t"], 3)
        self.assertEqual(evidence[1][1]["actual_verify_t"], 1)

    def test_oracle_rejects_parallel_universal_drafter_before_forward(self):
        with mock.patch.object(kr, "forward_pass") as forward:
            with self.assertRaisesRegex(ValueError, "universal drafter"):
                kr.generate(
                    [],
                    object(),
                    lambda ids: ids,
                    [41],
                    max_new=2,
                    spec=True,
                    exact_spec_case=object(),
                    universal_drafter=object(),
                )
        forward.assert_not_called()

    def test_oracle_manifest_binds_request_before_model_forward(self):
        import spec_exact_oracle as oracle

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(kr, "DEV", torch.device("cuda")),
            mock.patch.object(kr, "CUDA_GROUP_SIZE", 0),
            mock.patch.object(kr, "MOE_BACKEND", "cuda"),
            mock.patch.object(kr, "_CUDA_MOE_ACTIVE", True),
            mock.patch.object(kr.spec_decode, "DEPTH", 3),
            mock.patch.object(kr.spec_decode, "ROLLBACK", "replay"),
        ):
            path = pathlib.Path(tmp) / "manifest.json"
            manifest = oracle.build_manifest({
                "token_ids": list(range(10, 30)),
                "text": "reference",
                "input_token_ids": [41],
                "chat": False,
                "exactness_config": kr._spec_exactness_config(),
            })
            path.write_text(json.dumps(manifest), encoding="utf-8")
            env = {
                "K3_SPEC_ORACLE_MANIFEST": str(path),
                "K3_SPEC_ORACLE_CASE": "t4-mid",
                "K3_SPEC": "1",
                "K3_UAG_DRAFT": "off",
            }
            with mock.patch.dict(os.environ, env, clear=False):
                runtime = kr._load_spec_oracle(
                    [41], chat=False, max_new=20
                )
                with self.assertRaisesRegex(
                    oracle.RuntimeCaseError, "input token exact mismatch"
                ):
                    kr._load_spec_oracle([42], chat=False, max_new=20)
        self.assertEqual(runtime.status()["case_id"], "t4-mid")
        self.assertFalse(runtime.status()["used"])

    def test_exactness_config_binds_execution_and_checkpoint_semantics(self):
        source = kr.k3loader.model_source
        with (
            mock.patch.object(kr, "MOE_BACKEND", "cuda"),
            mock.patch.object(kr, "_CUDA_MOE_ACTIVE", True),
            mock.patch.object(kr, "INT8_LM_HEAD", True),
            mock.patch.object(kr, "INT8_KDA_QKV", True),
            mock.patch.object(kr.attn_fast, "RECUR", "device"),
            mock.patch.object(kr.attn_fast, "SHORTCONV", "conv1d"),
            mock.patch.object(kr.attn_fast, "COMPILE", "attn"),
            mock.patch.object(
                kr.attn_fast, "COMPILE_MODE", "reduce-overhead"
            ),
            mock.patch.object(kr.attn_fast, "CPU_SDPA_REQUESTED", True),
            mock.patch.object(kr.attn_fast, "_CPU_SDPA_INSTALLED", True),
            mock.patch.object(
                kr.attn_fast, "MLA_QUERY_ALIAS_REQUESTED", True
            ),
            mock.patch.object(
                kr.attn_fast, "_MLA_QUERY_ALIAS_INSTALLED", True
            ),
        ):
            exact = kr._spec_exactness_config()

        self.assertEqual(exact["model_repository"], source.MODEL_REPOSITORY)
        self.assertEqual(exact["model_revision"], source.MODEL_REVISION)
        self.assertEqual(
            exact["model_inventory_sha256"],
            "sha256:" + source.PINNED_INVENTORY_SHA256,
        )
        self.assertEqual(exact["moe_backend"], "cuda")
        self.assertTrue(exact["cuda_moe_active"])
        self.assertTrue(exact["int8_lm_head"])
        self.assertTrue(exact["int8_kda_qkv"])
        self.assertEqual(exact["attention_recur"], "device")
        self.assertEqual(exact["attention_shortconv"], "conv1d")
        self.assertEqual(exact["attention_compile"], "attn")
        self.assertEqual(
            exact["attention_compile_mode"], "reduce-overhead"
        )
        self.assertTrue(exact["mla_cpu_sdpa_requested"])
        self.assertTrue(exact["mla_cpu_sdpa_installed"])
        self.assertTrue(exact["mla_query_alias_requested"])
        self.assertTrue(exact["mla_query_alias_installed"])

    def test_exactness_config_hash_binds_auto_shortconv_threshold_and_operators(self):
        modules = kr.attn_fast._fla_modules

        def digest(value):
            return hashlib.sha256(json.dumps(
                value, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")).hexdigest()

        with (
            mock.patch.object(kr.attn_fast, "SHORTCONV", "auto"),
            mock.patch.object(
                modules, "resolve_shortconv_mode", return_value="mulsum"
            ),
            mock.patch.object(modules, "shortconv_auto_max_t", return_value=1),
        ):
            narrow = kr._spec_exactness_config()
        with (
            mock.patch.object(kr.attn_fast, "SHORTCONV", "auto"),
            mock.patch.object(
                modules, "resolve_shortconv_mode", return_value="mulsum"
            ),
            mock.patch.object(modules, "shortconv_auto_max_t", return_value=9),
        ):
            wide = kr._spec_exactness_config()

        self.assertEqual(narrow["attention_shortconv_auto_max_t"], 1)
        self.assertEqual(wide["attention_shortconv_auto_max_t"], 9)
        self.assertEqual(narrow["attention_shortconv_effective"], {
            "t1": "mulsum", "t2": "conv1d",
            "t4": "conv1d", "t8": "conv1d",
        })
        self.assertEqual(wide["attention_shortconv_effective"], {
            "t1": "mulsum", "t2": "mulsum",
            "t4": "mulsum", "t8": "mulsum",
        })
        self.assertNotEqual(digest(narrow), digest(wide))

    def test_oracle_loader_rejects_inactive_cuda_moe_before_manifest_io(self):
        env = {
            "K3_SPEC_ORACLE_MANIFEST": "/missing/exact-oracle.json",
            "K3_SPEC_ORACLE_CASE": "t2-full",
            "K3_SPEC": "1",
            "K3_UAG_DRAFT": "off",
        }
        scenarios = (("cpu", False), ("cuda", False))
        for backend, active in scenarios:
            with (
                self.subTest(backend=backend, active=active),
                mock.patch.object(kr, "DEV", torch.device("cuda")),
                mock.patch.object(kr, "CUDA_GROUP_SIZE", 0),
                mock.patch.object(kr, "MOE_BACKEND", backend),
                mock.patch.object(kr, "_CUDA_MOE_ACTIVE", active),
                mock.patch.dict(os.environ, env, clear=False),
            ):
                with self.assertRaisesRegex(ValueError, "active CUDA MoE"):
                    kr._load_spec_oracle([41], chat=False, max_new=20)


class PackedHeadLifecycleTests(unittest.TestCase):
    _HEAD_GLOBALS = (
        "INT8_LM_HEAD",
        "_INT8_LM_HEAD_MODE",
        "_INT8_LM_HEAD_REQUESTED",
        "_INT8_LM_HEAD_REQUIRED",
        "_PACKED_Q8_HEAD_BACKEND",
        "_LM_Q",
        "_LM_SC",
        "_LM_W",
        "_LM_PACKED_CALLS",
        "_LM_NATIVE_TOKENS",
        "_LM_NATIVE_T1_CALLS",
        "_LM_NATIVE_WIDE_CALLS",
        "_LM_CHUNKED_CALLS",
        "_LM_DENSE_CALLS",
        "_LM_DENSE_CROSSOVERS",
        "_LM_RUNTIME_FAILURES",
        "_LM_FALLBACK_CALLS",
        "_LM_DISABLE_REASON",
    )

    def setUp(self):
        self._head_prior = {
            name: getattr(kr, name) for name in self._HEAD_GLOBALS
        }
        kr.INT8_LM_HEAD = True
        kr._INT8_LM_HEAD_MODE = "1"
        kr._INT8_LM_HEAD_REQUESTED = True
        kr._INT8_LM_HEAD_REQUIRED = True
        kr._LM_Q = None
        kr._LM_SC = None
        kr._LM_W = None
        kr._LM_PACKED_CALLS = 0
        kr._LM_NATIVE_TOKENS = 0
        kr._LM_NATIVE_T1_CALLS = 0
        kr._LM_NATIVE_WIDE_CALLS = 0
        kr._LM_CHUNKED_CALLS = 0
        kr._LM_DENSE_CALLS = 0
        kr._LM_DENSE_CROSSOVERS = 0
        kr._LM_RUNTIME_FAILURES = 0
        kr._LM_FALLBACK_CALLS = 0
        kr._LM_DISABLE_REASON = None

    def tearDown(self):
        for name, value in self._head_prior.items():
            setattr(kr, name, value)

    @staticmethod
    def _backend(*, max_tokens=1, matmul=None):
        backend = mock.Mock()
        backend.max_tokens = max_tokens
        if matmul is not None:
            backend.matmul.side_effect = matmul
        backend.status.return_value = {
            "available": True,
            "provider": "deltafin_native_cuda",
            "operator_name": "k3_cuda_int8_gemv",
            "shape": [163840, kr.H],
            "max_tokens": max_tokens,
        }
        return backend

    def test_dense_fallback_is_not_followed_by_packed_reload(self):
        sentinel = torch.ones(2, 2)
        prior = (
            kr.INT8_LM_HEAD,
            kr._LM_Q,
            kr._LM_SC,
            kr._LM_W,
        )
        try:
            kr.INT8_LM_HEAD = True
            kr._LM_Q = None
            kr._LM_SC = None
            kr._LM_W = sentinel
            with mock.patch.object(kr, "_load_int8_packed") as load_packed:
                kr._ensure_lm_head_loaded()
            load_packed.assert_not_called()
            self.assertIs(kr._LM_W, sentinel)
            self.assertIsNone(kr._LM_Q)
        finally:
            (
                kr.INT8_LM_HEAD,
                kr._LM_Q,
                kr._LM_SC,
                kr._LM_W,
            ) = prior

    def test_wide_input_chunks_at_t1_without_dense_crossover(self):
        rows = 4
        q = torch.arange(rows * kr.H, dtype=torch.int32).remainder(7)
        q = q.to(torch.int8).reshape(rows, kr.H)
        sc = torch.ones(rows, dtype=torch.float32)

        def packed_matmul(hidden, qweight, scale):
            self.assertEqual(tuple(hidden.shape), (1, kr.H))
            self.assertIs(qweight, q)
            self.assertIs(scale, sc)
            return hidden @ (qweight.float() * scale[:, None]).T

        backend = self._backend(max_tokens=1, matmul=packed_matmul)
        kr._PACKED_Q8_HEAD_BACKEND = backend
        kr._LM_Q = q
        kr._LM_SC = sc
        hidden = torch.arange(3 * kr.H, dtype=torch.float32).reshape(
            1, 3, kr.H
        ).remainder(13)

        output = kr._lm_head_forward(hidden)

        self.assertEqual(tuple(output.shape), (1, 3, rows))
        self.assertEqual(backend.matmul.call_count, 3)
        self.assertIs(kr._LM_Q, q)
        self.assertIs(kr._LM_SC, sc)
        self.assertIsNone(kr._LM_W)
        status = kr._lm_head_runtime_status()
        self.assertEqual(status["native_calls"], 3)
        self.assertEqual(status["native_tokens"], 3)
        self.assertEqual(status["native_t1_calls"], 3)
        self.assertEqual(status["native_wide_calls"], 0)
        self.assertEqual(status["chunked_calls"], 1)
        self.assertEqual(status["dense_calls"], 0)
        self.assertEqual(status["dense_crossovers"], 0)
        self.assertEqual(status["runtime_failures"], 0)
        self.assertEqual(status["fallback_calls"], 0)

    def test_explicit_runtime_failure_preserves_packed_and_never_builds_dense(self):
        q = torch.ones(2, kr.H, dtype=torch.int8)
        sc = torch.ones(2, dtype=torch.float32)

        def fail_native(*_args):
            raise RuntimeError("synthetic native launch")

        kr._PACKED_Q8_HEAD_BACKEND = self._backend(
            max_tokens=1, matmul=fail_native
        )
        kr._LM_Q = q
        kr._LM_SC = sc

        with self.assertRaisesRegex(
            RuntimeError, "explicit packed-int8 LM head failed closed"
        ):
            kr._lm_head_forward(torch.zeros(1, 1, kr.H))

        self.assertIs(kr._LM_Q, q)
        self.assertIs(kr._LM_SC, sc)
        self.assertIsNone(kr._LM_W)
        status = kr._lm_head_runtime_status()
        self.assertEqual(status["native_calls"], 0)
        self.assertEqual(status["dense_calls"], 0)
        self.assertEqual(status["runtime_failures"], 1)
        self.assertEqual(status["fallback_calls"], 0)
        self.assertIn("synthetic native launch", status["disable_reason"])

    def test_auto_runtime_failure_records_dense_crossover(self):
        q = torch.ones(2, kr.H, dtype=torch.int8)
        sc = torch.ones(2, dtype=torch.float32)
        kr._INT8_LM_HEAD_MODE = "auto"
        kr._INT8_LM_HEAD_REQUIRED = False
        kr._PACKED_Q8_HEAD_BACKEND = self._backend(
            max_tokens=1,
            matmul=lambda *_args: (_ for _ in ()).throw(
                RuntimeError("synthetic auto fallback")
            ),
        )
        kr._LM_Q = q
        kr._LM_SC = sc

        output = kr._lm_head_forward(torch.zeros(1, 1, kr.H))

        self.assertEqual(tuple(output.shape), (1, 1, 2))
        self.assertIsNone(kr._LM_Q)
        self.assertIsNone(kr._LM_SC)
        self.assertIsNotNone(kr._LM_W)
        status = kr._lm_head_runtime_status()
        self.assertEqual(status["dense_calls"], 1)
        self.assertEqual(status["dense_crossovers"], 1)
        self.assertEqual(status["runtime_failures"], 1)
        self.assertEqual(status["fallback_calls"], 1)

    def test_explicit_missing_packed_files_fails_before_dense_load(self):
        with (
            mock.patch.object(kr, "_load_int8_packed", return_value=None),
            mock.patch.object(kr, "_load_int8") as load_dense,
            mock.patch.object(kr.k3loader, "load_resident") as load_resident,
        ):
            with self.assertRaisesRegex(FileNotFoundError, "files are missing"):
                kr._ensure_lm_head_loaded()

        load_dense.assert_not_called()
        load_resident.assert_not_called()
        self.assertIsNone(kr._LM_Q)
        self.assertIsNone(kr._LM_SC)
        self.assertIsNone(kr._LM_W)

    def test_runtime_status_reports_provider_shape_bytes_and_counters(self):
        q = torch.ones(2, kr.H, dtype=torch.int8)
        sc = torch.ones(2, dtype=torch.float32)
        kr._PACKED_Q8_HEAD_BACKEND = self._backend(max_tokens=1)
        kr._LM_Q = q
        kr._LM_SC = sc
        kr._LM_PACKED_CALLS = 4
        kr._LM_NATIVE_TOKENS = 5
        kr._LM_NATIVE_T1_CALLS = 3
        kr._LM_NATIVE_WIDE_CALLS = 1
        kr._LM_CHUNKED_CALLS = 2

        status = kr._lm_head_runtime_status()

        self.assertEqual(status["mode"], "1")
        self.assertTrue(status["explicit"])
        self.assertTrue(status["requested"])
        self.assertTrue(status["eligible"])
        self.assertTrue(status["active_at_end"])
        self.assertEqual(status["provider"], "deltafin_native_cuda")
        self.assertEqual(status["operator_name"], "k3_cuda_int8_gemv")
        self.assertEqual(status["shape"], [163840, kr.H])
        self.assertEqual(status["max_tokens"], 1)
        self.assertTrue(status["packed_resident"])
        self.assertFalse(status["dense_resident"])
        self.assertEqual(status["packed_weight_bytes"], q.numel())
        self.assertEqual(
            status["packed_scale_bytes"], sc.numel() * sc.element_size()
        )
        self.assertEqual(status["dense_weight_bytes"], 0)
        self.assertEqual(status["packed_calls"], 4)
        self.assertEqual(status["native_calls"], 4)
        self.assertEqual(status["native_tokens"], 5)
        self.assertEqual(status["native_t1_calls"], 3)
        self.assertEqual(status["native_wide_calls"], 1)
        self.assertEqual(status["chunked_calls"], 2)
        self.assertEqual(status["dense_calls"], 0)
        self.assertEqual(status["runtime_failures"], 0)
        self.assertEqual(status["fallback_calls"], 0)
        self.assertIsNone(status["disable_reason"])
        self.assertEqual(status["backend"]["provider"], "deltafin_native_cuda")

    def test_runtime_status_reports_selected_cuda_kernel_variant(self):
        kr._PACKED_Q8_HEAD_BACKEND = self._backend(max_tokens=1)
        provider = mock.Mock()
        provider.stats.return_value = {
            "int8_gemv_warps": 8,
            "int8_gemv_variant": "warp8",
            "int8_gemv_symbol": "k3_cuda_int8_gemv_warp8",
        }

        with (
            mock.patch.object(kr, "DEV", torch.device("cuda:0")),
            mock.patch.object(kr, "_CUDA_INT8_PROVIDER", provider),
        ):
            status = kr._lm_head_runtime_status()

        provider.stats.assert_called_once_with(torch.device("cuda:0"))
        self.assertEqual(status["native_warps"], 8)
        self.assertEqual(status["native_variant"], "warp8")
        self.assertEqual(
            status["native_symbol"], "k3_cuda_int8_gemv_warp8"
        )
        self.assertIsNone(status["native_telemetry_error"])



class CompareOperandTraceTest(unittest.TestCase):
    """The comparator must fail closed.

    It used to `continue` past an operand it could not pair, so a trace that
    compared nothing produced the same `first_divergent: None` as a trace that
    compared everything and matched.  Two probe defects reached a written
    conclusion that way.
    """

    def test_matching_trace_is_clean_and_trusted(self):
        wide = [("x", ["a", "b"])]
        parts = [[("x", ["a"])], [("x", ["b"])]]
        result = kr._compare_operand_trace(0, wide, parts)
        self.assertIsNone(result["first_divergent"])
        self.assertTrue(result["trusted"])
        self.assertEqual(result["probe_errors"], [])

    def test_real_divergence_is_named_by_operand_and_position(self):
        wide = [("x", ["a", "b"])]
        parts = [[("x", ["a"])], [("x", ["ZZ"])]]
        result = kr._compare_operand_trace(0, wide, parts)
        self.assertEqual(
            result["first_divergent"], {"operand": "x", "position": 1}
        )
        self.assertTrue(result["trusted"])

    def test_operand_missing_from_a_control_is_reported_not_skipped(self):
        wide = [("x", ["a", "b"])]
        parts = [[("x", ["a"])], [("other", ["b"])]]
        result = kr._compare_operand_trace(0, wide, parts)
        self.assertFalse(result["trusted"])
        self.assertEqual(
            result["first_divergent"], {"operand": "<probe-error>", "position": -1}
        )

    def test_rejected_wide_tail_does_not_require_controls(self):
        wide = [("x", ["a", "b", "c"])]
        parts = [[("x", ["a"])], [("x", ["b"])]]
        result = kr._compare_operand_trace(0, wide, parts)
        self.assertTrue(result["trusted"])
        self.assertIsNone(result["first_divergent"])

    def test_wide_trace_shorter_than_controls_is_reported(self):
        wide = [("x", ["a", "b"])]
        parts = [
            [("x", ["a"])],
            [("x", ["b"])],
            [("x", ["c"])],
        ]
        result = kr._compare_operand_trace(0, wide, parts)
        self.assertFalse(result["trusted"])

    def test_no_control_pass_is_reported(self):
        result = kr._compare_operand_trace(0, [("x", ["a"])], [])
        self.assertFalse(result["trusted"])

    def test_operand_without_a_token_axis_must_match_every_position(self):
        wide = [("weight", ["w"])]
        self.assertIsNone(
            kr._compare_operand_trace(
                0, wide, [[("weight", ["w"])], [("weight", ["w"])]]
            )["first_divergent"]
        )
        self.assertEqual(
            kr._compare_operand_trace(
                0, wide, [[("weight", ["w"])], [("weight", ["OTHER"])]]
            )["first_divergent"],
            {"operand": "weight", "position": 1},
        )

    def test_final_state_compares_last_against_last(self):
        """The pass reports one state after all T positions; the controls
        report one each, so only their last one is the comparable value."""
        wide = [("kda.out.state_final", ["end"])]
        parts = [
            [("kda.out.state_final", ["mid"])],
            [("kda.out.state_final", ["end"])],
        ]
        self.assertIsNone(
            kr._compare_operand_trace(0, wide, parts)["first_divergent"]
        )

    def test_initial_state_compares_only_transaction_boundary(self):
        wide = [("kda.in.initial_state", ["start"])]
        parts = [
            [("kda.in.initial_state", ["start"])],
            [("kda.in.initial_state", ["evolved"])],
        ]
        result = kr._compare_operand_trace(0, wide, parts)
        self.assertTrue(result["trusted"])
        self.assertIsNone(result["first_divergent"])

    def test_shortconv_cache_output_compares_last_against_last(self):
        wide = [("self_attn.q_conv1d.out[1]", ["end"])]
        parts = [
            [("self_attn.q_conv1d.out[1]", ["mid"])],
            [("self_attn.q_conv1d.out[1]", ["end"])],
        ]
        result = kr._compare_operand_trace(0, wide, parts)
        self.assertTrue(result["trusted"])
        self.assertIsNone(result["first_divergent"])


if __name__ == "__main__":
    unittest.main()
