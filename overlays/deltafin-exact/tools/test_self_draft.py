import unittest

import torch

import self_draft


class _Cache:
    def __init__(self):
        self.tokens = []

    def get_seq_length(self):
        return len(self.tokens)


def _forward(cache, token_ids, active_layers, phase):
    del active_layers, phase
    rows = []
    for token in token_ids:
        cache.tokens.append(int(token))
        logits = torch.full((32,), -100.0)
        logits[(int(token) + 1) % 32] = 1.0
        rows.append(logits)
    return torch.stack(rows).reshape(1, len(rows), 32)


def _snapshot(cache):
    return tuple(cache.tokens)


def _restore(cache, snapshot):
    cache.tokens[:] = snapshot


class LayerSubsetSelfDraftTests(unittest.TestCase):
    def make_drafter(self):
        return self_draft.LayerSubsetSelfDrafter(
            total_layers=6,
            active_layers=(0, 2, 3, 5),
            fixed_target_drafts=3,
            make_cache=_Cache,
            forward_tokens=_forward,
            snapshot_states=_snapshot,
            restore_states=_restore,
            device="test",
        )

    def test_partial_accept_restores_exact_committed_prefix(self):
        drafter = self.make_drafter()
        proposal = drafter.propose([10, 11], 3)
        self.assertEqual(proposal.token_ids, (12, 13, 14))

        drafter.commit_verified(1, proposal.token_ids, [12, 29])
        self.assertEqual(drafter.cache.tokens, [10, 11, 12])
        self.assertEqual(drafter.context, [10, 11, 12])

        next_proposal = drafter.propose([10, 11, 12, 29], 3)
        self.assertEqual(next_proposal.token_ids, (30, 31, 0))

    def test_full_accept_defers_and_fuses_bonus_pending_catchup(self):
        drafter = self.make_drafter()
        proposal = drafter.propose([4, 5], 3)
        self.assertEqual(proposal.token_ids, (6, 7, 8))

        drafter.commit_verified(3, proposal.token_ids, [6, 7, 8, 9])
        self.assertEqual(drafter.cache.tokens, [4, 5, 6, 7])
        self.assertEqual(drafter.context, [4, 5, 6, 7, 8])
        self.assertEqual(drafter.status()["deferred_inputs"], [8])

        next_proposal = drafter.propose([4, 5, 6, 7, 8, 9], 3)
        self.assertEqual(next_proposal.token_ids, (10, 11, 12))
        self.assertEqual(drafter.cache.tokens, [4, 5, 6, 7, 8, 9, 10, 11])
        self.assertEqual(drafter.status()["deferred_catchup_batches"], 1)
        self.assertEqual(drafter.status()["extra_commit_forwards"], 0)

    def test_abort_after_fused_catchup_restores_deferred_state(self):
        drafter = self.make_drafter()
        first = drafter.propose([4, 5], 3)
        drafter.commit_verified(3, first.token_ids, [6, 7, 8, 9])
        drafter.propose([4, 5, 6, 7, 8, 9], 3)
        drafter.abort_proposal()
        self.assertEqual(drafter.cache.tokens, [4, 5, 6, 7])
        self.assertEqual(drafter.status()["deferred_inputs"], [8])

    def test_abort_restores_preproposal_state(self):
        drafter = self.make_drafter()
        drafter.propose([1, 2], 3)
        drafter.abort_proposal()
        self.assertEqual(drafter.cache.tokens, [1])
        self.assertEqual(drafter.context, [1])
        self.assertEqual(drafter.status()["failures"], 1)

    def test_history_mismatch_fails_closed(self):
        drafter = self.make_drafter()
        proposal = drafter.propose([7, 8], 3)
        drafter.commit_verified(0, proposal.token_ids, [22])
        with self.assertRaisesRegex(RuntimeError, "history/cache mismatch"):
            drafter.propose([7, 9, 23], 3)


if __name__ == "__main__":
    unittest.main()
