#!/usr/bin/env python3
"""Focused exact fixed-prefix state-cache tests."""
from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import prefix_state_cache as pc


class Cache:
    def __init__(self):
        self.length = 0
        self.state = None

    def get_seq_length(self):
        return self.length


class ExactPrefixStateCacheTests(unittest.TestCase):
    def _cache(self, ids=(1, 2, 3)):
        def snapshot(cache):
            return {"length": cache.length, "state": cache.state}

        def restore(cache, snap):
            cache.length = snap["length"]
            cache.state = snap["state"]

        return pc.ExactPrefixStateCache(
            ids,
            cache_factory=Cache,
            snapshot_states=snapshot,
            restore_states=restore,
        )

    def test_build_and_exact_prefix_hit(self):
        prefix = self._cache()

        def forward(_layers, cache, embedded, **_kwargs):
            cache.length += len(embedded)
            cache.state = tuple(embedded)

        prefix.build([], list, forward)
        cache, count = prefix.lease([1, 2, 3, 9])
        self.assertEqual(count, 3)
        self.assertEqual(cache.length, 3)
        self.assertEqual(cache.state, (1, 2, 3))
        self.assertEqual(prefix.status()["hits"], 1)

    def test_mismatch_and_full_match_fail_closed_to_fresh(self):
        prefix = self._cache()

        def forward(_layers, cache, embedded, **_kwargs):
            cache.length = len(embedded)

        prefix.build([], list, forward)
        for ids in ([1, 2, 4, 9], [1, 2, 3]):
            cache, count = prefix.lease(ids)
            self.assertEqual(count, 0)
            self.assertEqual(cache.length, 0)
        self.assertEqual(prefix.status()["misses"], 2)

    def test_environment_accepts_inline_and_file(self):
        self.assertEqual(
            pc.token_ids_from_environment({
                "K3_PREFIX_CACHE_TOKEN_IDS": "[4,5,6]"
            }),
            (4, 5, 6),
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "prefix.json"
            path.write_text(json.dumps({"token_ids": [7, 8]}))
            self.assertEqual(
                pc.token_ids_from_environment({
                    "K3_PREFIX_CACHE_FILE": str(path)
                }),
                (7, 8),
            )

    def test_environment_rejects_ambiguous_or_bad_tokens(self):
        with self.assertRaisesRegex(ValueError, "only one"):
            pc.token_ids_from_environment({
                "K3_PREFIX_CACHE_TOKEN_IDS": "[1]",
                "K3_PREFIX_CACHE_FILE": "prefix.json",
            })
        with self.assertRaisesRegex(ValueError, "non-negative integer"):
            pc.token_ids_from_environment({
                "K3_PREFIX_CACHE_TOKEN_IDS": "[true]"
            })


if __name__ == "__main__":
    unittest.main()
