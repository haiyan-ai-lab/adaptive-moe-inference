"""Exact fixed-prefix KV/KDA cache for long-lived Deltafin services."""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import time


def _validate_token_ids(value):
    if not isinstance(value, list) or not value:
        raise ValueError("prefix cache token_ids must be a non-empty JSON list")
    result = []
    for index, token in enumerate(value):
        if isinstance(token, bool) or not isinstance(token, int) or token < 0:
            raise ValueError(
                f"prefix cache token_ids[{index}] must be a non-negative integer"
            )
        result.append(int(token))
    return tuple(result)


def token_ids_from_environment(env=None):
    """Return configured token IDs, or an empty tuple when disabled."""
    env = os.environ if env is None else env
    inline = str(env.get("K3_PREFIX_CACHE_TOKEN_IDS", "")).strip()
    filename = str(env.get("K3_PREFIX_CACHE_FILE", "")).strip()
    if inline and filename:
        raise ValueError(
            "set only one of K3_PREFIX_CACHE_TOKEN_IDS or K3_PREFIX_CACHE_FILE"
        )
    if not inline and not filename:
        return ()
    if filename:
        payload = json.loads(pathlib.Path(filename).read_text(encoding="utf-8"))
    else:
        payload = json.loads(inline)
    if isinstance(payload, dict):
        payload = payload.get("token_ids")
    return _validate_token_ids(payload)


class ExactPrefixStateCache:
    """One immutable target-state prefix; mismatches always use a fresh cache."""

    def __init__(
        self,
        token_ids,
        *,
        cache_factory,
        snapshot_states,
        restore_states,
    ):
        self.token_ids = tuple(int(token) for token in token_ids)
        self._cache_factory = cache_factory
        self._snapshot_states = snapshot_states
        self._restore_states = restore_states
        self._snapshot = None
        self.build_seconds = 0.0
        self.hits = 0
        self.misses = 0
        self.prefix_sha256 = (
            hashlib.sha256(
                json.dumps(
                    self.token_ids, separators=(",", ":")
                ).encode("ascii")
            ).hexdigest()
            if self.token_ids
            else None
        )

    @property
    def enabled(self):
        return bool(self.token_ids)

    @property
    def ready(self):
        return self._snapshot is not None

    def build(self, layers, embed, forward_pass):
        if not self.enabled:
            return 0.0
        if self.ready:
            raise RuntimeError("exact prefix cache is already built")
        cache = self._cache_factory()
        started = time.perf_counter()
        forward_pass(
            layers,
            cache,
            embed(list(self.token_ids)),
            step=0,
            verbose=False,
        )
        actual = int(cache.get_seq_length() or 0)
        if actual != len(self.token_ids):
            raise RuntimeError(
                "prefix cache build length mismatch: "
                f"expected {len(self.token_ids)}, got {actual}"
            )
        self._snapshot = self._snapshot_states(cache)
        self.build_seconds = time.perf_counter() - started
        return self.build_seconds

    def lease(self, request_token_ids):
        """Return ``(cache, prefix_length)``; never reuse on partial mismatch."""
        ids = tuple(int(token) for token in request_token_ids)
        matched = (
            self.ready
            and len(ids) > len(self.token_ids)
            and ids[:len(self.token_ids)] == self.token_ids
        )
        cache = self._cache_factory()
        if not matched:
            self.misses += 1
            return cache, 0
        self._restore_states(cache, self._snapshot)
        actual = int(cache.get_seq_length() or 0)
        if actual != len(self.token_ids):
            raise RuntimeError(
                "restored prefix cache length mismatch: "
                f"expected {len(self.token_ids)}, got {actual}"
            )
        self.hits += 1
        return cache, len(self.token_ids)

    def status(self):
        return {
            "enabled": self.enabled,
            "ready": self.ready,
            "tokens": len(self.token_ids),
            "prefix_sha256": self.prefix_sha256,
            "build_seconds": self.build_seconds,
            "hits": self.hits,
            "misses": self.misses,
        }


__all__ = ["ExactPrefixStateCache", "token_ids_from_environment"]
