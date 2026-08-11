#!/usr/bin/env python3
"""Contract tests for the mature-Python DSpark adapter."""
from __future__ import annotations

import unittest

import torch

import dspark_draft


class FakeBridge:
    def __init__(self):
        self.calls = []
        self.active = False

    def begin_request(self, prompt_ids):
        self.active = True
        self.calls.append(("begin", tuple(prompt_ids)))

    def append_committed(self, token_ids, rows):
        self.calls.append(("append", tuple(token_ids), rows.rows))

    def propose(self, pending, width):
        self.calls.append(("propose", pending, width))
        return tuple(range(100, 100 + width)), {"proposal_seconds": 0.25}

    def resolve(self, accepted, drafts, emitted, committed_ids, rows, verifier_seconds):
        self.calls.append(
            (
                "resolve",
                accepted,
                tuple(drafts),
                tuple(emitted),
                tuple(committed_ids),
                rows.rows,
                verifier_seconds,
            )
        )
        return {"proposals_enabled": True, "next_width": 7}

    def abort_proposal(self):
        self.calls.append(("abort",))

    def finish_request(self):
        self.active = False
        self.calls.append(("finish",))

    def status(self):
        return {"active": self.active}

    def close(self):
        self.calls.append(("close",))


def capture(rows=2, hidden=4):
    result = dspark_draft.TargetTapCapture(rows, hidden_size=hidden)
    for layer in dspark_draft.TARGET_TAP_LAYER_IDS:
        value = torch.full((1, rows, hidden), float(layer), dtype=torch.float32)
        result.capture(layer, value)
    return result


class TargetTapCaptureTests(unittest.TestCase):
    def test_capture_preserves_physical_order_and_builds_one_bf16_matrix(self):
        result = capture(rows=2, hidden=4).finalize()
        self.assertEqual(result.rows, 2)
        self.assertEqual(result.columns, 20)
        self.assertEqual(result.tensor.dtype, torch.bfloat16)
        self.assertEqual(result.tensor.device.type, "cpu")
        expected = []
        for layer in dspark_draft.TARGET_TAP_LAYER_IDS:
            expected.extend([float(layer)] * 4)
        self.assertEqual(result.tensor[0].float().tolist(), expected)

    def test_drafter_combines_sequential_target_rows_in_order(self):
        drafter = dspark_draft.NativeDSparkDrafter(
            FakeBridge(), hidden_size=4
        )
        result = drafter.combine_target_captures([
            capture(rows=1, hidden=4),
            capture(rows=1, hidden=4),
        ])
        self.assertEqual(result.rows, 2)
        self.assertEqual(result.columns, 20)
        self.assertEqual(result.tensor.dtype, torch.bfloat16)

    def test_drafter_slices_replay_capture_to_committed_prefix(self):
        drafter = dspark_draft.NativeDSparkDrafter(
            FakeBridge(), hidden_size=4
        )
        result = drafter.prefix_target_capture(capture(rows=3, hidden=4), 2)
        self.assertEqual(result.rows, 2)
        self.assertEqual(result.columns, 20)
        self.assertEqual(tuple(result.tensor.shape), (2, 20))

    def test_missing_duplicate_and_out_of_order_taps_fail_closed(self):
        missing = dspark_draft.TargetTapCapture(1, hidden_size=4)
        missing.capture(2, torch.zeros(1, 1, 4))
        with self.assertRaisesRegex(RuntimeError, "missing"):
            missing.finalize()

        duplicate = dspark_draft.TargetTapCapture(1, hidden_size=4)
        duplicate.capture(2, torch.zeros(1, 1, 4))
        with self.assertRaisesRegex(RuntimeError, "expected physical layer 23"):
            duplicate.capture(2, torch.zeros(1, 1, 4))

        out_of_order = dspark_draft.TargetTapCapture(1, hidden_size=4)
        with self.assertRaisesRegex(RuntimeError, "expected physical layer 2"):
            out_of_order.capture(23, torch.zeros(1, 1, 4))


class NativeDSparkDrafterTests(unittest.TestCase):
    def setUp(self):
        self.bridge = FakeBridge()
        self.drafter = dspark_draft.NativeDSparkDrafter(
            self.bridge, hidden_size=4
        )

    def test_default_target_commit_is_fail_closed_sequential(self):
        self.assertEqual(self.drafter.target_commit_mode, "sequential")

    def test_prefill_primes_all_prompt_rows_before_first_proposal(self):
        self.drafter.prime_target_context([10, 11], capture().finalize())
        proposal = self.drafter.propose([10, 11, 12], 2)
        self.assertEqual(proposal.token_ids, (100, 101))
        self.assertEqual(
            self.bridge.calls[:3],
            [
                ("begin", (10, 11)),
                ("append", (10, 11), 2),
                ("propose", 12, 2),
            ],
        )
        status = self.drafter.status()
        self.assertEqual(status["target_drafts"], 0)
        self.assertEqual(status["assistant_tokens"], 0)
        self.assertEqual(status["seconds"], 0.25)

    def test_partial_accept_commits_only_authoritative_target_inputs(self):
        self.drafter.prime_target_context([10, 11], capture().finalize())
        proposal = self.drafter.propose([10, 11, 12], 3)
        committed = capture(rows=2).finalize()
        self.drafter.stage_verified_target(
            accepted=1,
            drafts=proposal.token_ids,
            emitted=[100, 77],
            committed_input_ids=[12, 100],
            rows=committed,
            verifier_seconds=1.5,
        )
        decision = self.drafter.commit_verified(
            1, proposal.token_ids, [100, 77]
        )
        self.assertEqual(decision["next_width"], 7)
        self.assertEqual(
            self.bridge.calls[-1],
            (
                "resolve",
                1,
                (100, 101, 102),
                (100, 77),
                (12, 100),
                2,
                1.5,
            ),
        )

    def test_staged_rows_must_match_emitted_and_commit_arguments(self):
        self.drafter.prime_target_context([10], capture(rows=1).finalize())
        proposal = self.drafter.propose([10, 12], 2)
        with self.assertRaisesRegex(ValueError, "row count"):
            self.drafter.stage_verified_target(
                accepted=1,
                drafts=proposal.token_ids,
                emitted=[100, 77],
                committed_input_ids=[12, 100],
                rows=capture(rows=1).finalize(),
                verifier_seconds=1.0,
            )

        self.drafter.stage_verified_target(
            accepted=0,
            drafts=proposal.token_ids,
            emitted=[77],
            committed_input_ids=[12],
            rows=capture(rows=1).finalize(),
            verifier_seconds=1.0,
        )
        with self.assertRaisesRegex(RuntimeError, "staged verifier result"):
            self.drafter.commit_verified(1, proposal.token_ids, [100, 77])

    def test_abort_discards_staged_rows_and_finishes_request(self):
        self.drafter.prime_target_context([10], capture(rows=1).finalize())
        proposal = self.drafter.propose([10, 12], 2)
        self.drafter.stage_verified_target(
            accepted=0,
            drafts=proposal.token_ids,
            emitted=[77],
            committed_input_ids=[12],
            rows=capture(rows=1).finalize(),
            verifier_seconds=1.0,
        )
        self.drafter.abort_proposal()
        self.drafter.finish_request()
        self.assertEqual(self.bridge.calls[-2:], [("abort",), ("finish",)])

    def test_abort_failure_still_finishes_native_request(self):
        self.drafter.prime_target_context([10], capture(rows=1).finalize())
        self.drafter.propose([10, 12], 2)

        def fail_abort():
            self.bridge.calls.append(("abort",))
            raise RuntimeError("synthetic abort failure")

        self.bridge.abort_proposal = fail_abort
        with self.assertRaisesRegex(RuntimeError, "synthetic abort failure"):
            self.drafter.finish_request()
        self.assertEqual(self.bridge.calls[-2:], [("abort",), ("finish",)])
        self.assertFalse(self.drafter.status()["request_active"])
        self.assertFalse(self.drafter.status()["proposal_active"])

    def test_resolve_failure_keeps_proposal_abortable(self):
        self.drafter.prime_target_context([10], capture(rows=1).finalize())
        proposal = self.drafter.propose([10, 12], 2)
        self.drafter.stage_verified_target(
            accepted=0,
            drafts=proposal.token_ids,
            emitted=[77],
            committed_input_ids=[12],
            rows=capture(rows=1).finalize(),
            verifier_seconds=1.0,
        )

        def fail_resolve(*_arguments):
            raise RuntimeError("synthetic resolve failure")

        self.bridge.resolve = fail_resolve
        with self.assertRaisesRegex(RuntimeError, "synthetic resolve failure"):
            self.drafter.commit_verified(0, proposal.token_ids, [77])
        self.drafter.abort_proposal()
        self.assertEqual(self.bridge.calls[-1], ("abort",))

    def test_failure_accounting_is_explicit_and_observable(self):
        self.assertEqual(self.drafter.status()["failures"], 0)
        self.drafter.record_failure()
        self.assertEqual(self.drafter.status()["failures"], 1)


if __name__ == "__main__":
    unittest.main()
