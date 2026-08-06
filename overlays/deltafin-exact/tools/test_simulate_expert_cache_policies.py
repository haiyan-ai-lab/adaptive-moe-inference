import unittest

from tools import simulate_expert_cache_policies as sim


class ExpertCacheReplayTests(unittest.TestCase):
    def test_belady_is_not_worse_than_lru(self):
        sequence = [
            (1, 1), (1, 2), (1, 3), (1, 1), (1, 2), (1, 3),
        ]
        lru_hits, total = sim.replay_lru([], [[key] for key in sequence], 2)
        oracle_hits, oracle_total = sim.replay_belady(sequence, 0, 2)
        self.assertEqual(total, oracle_total)
        self.assertGreaterEqual(oracle_hits, lru_hits)
        self.assertEqual(oracle_hits, 2)

    def test_layer_quota_never_exceeds_total_capacity(self):
        quotas = sim.layer_quotas(17, list(range(1, 93)))
        self.assertEqual(sum(quotas.values()), 17)
        self.assertTrue(all(value in (0, 1) for value in quotas.values()))

    def test_previous_token_full_layer_budget_matches_overlap(self):
        forwards = [
            {"layer_batches": [[(1, expert) for expert in range(16)]]},
            {"layer_batches": [[(1, expert) for expert in range(8, 24)]]},
        ]
        hits, total = sim.replay_previous_token(
            forwards[:1], forwards[1:], capacity=16, layers=[1]
        )
        self.assertEqual((hits, total), (8, 16))

    def test_runtime_layer_lru_probes_batch_before_admission(self):
        train = [[(1, expert) for expert in range(16)]]
        # Quota four retains 12..15. They appear late in next route, but all
        # must hit before misses 16..27 can evict them.
        evaluate = [[(1, expert) for expert in range(16, 28)] + [
            (1, expert) for expert in range(12, 16)
        ]]
        hits, total = sim.replay_layer_lru(
            train, evaluate, capacity=4, layers=[1]
        )
        self.assertEqual((hits, total), (4, 16))


if __name__ == "__main__":
    unittest.main()
