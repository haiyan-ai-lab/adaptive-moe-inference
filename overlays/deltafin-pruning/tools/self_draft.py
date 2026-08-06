"""Layer-subset self-draft runtime for exact speculative K3 decoding.

The drafter reuses the target model's modules and immutable weight files, but
owns an independent KV/KDA cache.  Its proposals are never emitted directly:
the full target verifies every token.  This module deliberately knows nothing
about Kimi internals; callbacks supplied by ``kimi_run`` own forward execution
and exact cache snapshots.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Callable, Iterable


@dataclass(frozen=True)
class Proposal:
    token_ids: tuple[int, ...]
    assistant_tokens: int
    seconds: float
    confidence_stopped: bool = False


def _at(document: Any, *path: str) -> Any:
    current = document
    for key in path:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _counter_delta(before: Any, after: Any, path: tuple[str, ...]) -> int | None:
    left = _at(before, *path)
    right = _at(after, *path)
    if type(left) is not int or type(right) is not int:
        return None
    return right - left


class LayerSubsetSelfDrafter:
    """Greedy layer-subset assistant with exact, transaction-like cache state."""

    is_self_draft = True
    source = "self-draft"

    def __init__(
        self,
        *,
        total_layers: int,
        active_layers: Iterable[int],
        fixed_target_drafts: int,
        make_cache: Callable[[], Any],
        forward_tokens: Callable[[Any, list[int], tuple[int, ...], str], Any],
        snapshot_states: Callable[[Any], Any],
        restore_states: Callable[[Any, Any], None],
        io_snapshot: Callable[[], dict[str, Any]] | None = None,
        io_delta: Callable[[Any, Any], dict[str, Any]] | None = None,
        cuda_status: Callable[[], dict[str, Any]] | None = None,
        device: str = "cuda",
    ) -> None:
        if type(total_layers) is not int or total_layers < 1:
            raise ValueError("total_layers must be a positive integer")
        normalized = tuple(sorted({int(layer) for layer in active_layers}))
        if not normalized:
            raise ValueError("self-draft requires at least one active layer")
        if normalized[0] < 0 or normalized[-1] >= total_layers:
            raise ValueError("self-draft active layer is outside model range")
        if type(fixed_target_drafts) is not int or fixed_target_drafts < 1:
            raise ValueError("fixed_target_drafts must be a positive integer")
        self.total_layers = total_layers
        self.active_layers = normalized
        self.skipped_layers = tuple(
            layer for layer in range(total_layers) if layer not in normalized
        )
        self.fixed_target_drafts = fixed_target_drafts
        self.make_cache = make_cache
        self.forward_tokens = forward_tokens
        self.snapshot_states = snapshot_states
        self.restore_states = restore_states
        self.io_snapshot = io_snapshot
        self.io_delta = io_delta
        self.cuda_status = cuda_status
        self.device = str(device)

        self.cache = None
        self.context: list[int] = []
        self.proposals = 0
        self.failures = 0
        self.assistant_tokens = 0
        self.target_drafts = 0
        self.accepted_drafts = 0
        self.emitted_tokens = 0
        self.seconds = 0.0
        self.prefill_seconds = 0.0
        self.prefill_read_bytes = 0
        self.decode_read_bytes = 0
        self.decode_rchar = 0
        self.extra_commit_forwards = 0
        self.deferred_catchup_batches = 0
        self.deferred_catchup_tokens = 0
        self._deferred_inputs: list[int] = []
        self._pending: dict[str, Any] | None = None
        self._last_evidence: dict[str, Any] | None = None
        self._initialization_evidence: dict[str, Any] | None = None

    def _cache_length(self) -> int | None:
        getter = getattr(self.cache, "get_seq_length", None)
        if not callable(getter):
            return None
        return int(getter() or 0)

    def _phase(self, name: str, fn: Callable[[], Any]) -> tuple[Any, dict[str, Any]]:
        io_before = self.io_snapshot() if self.io_snapshot is not None else None
        cuda_before = self.cuda_status() if self.cuda_status is not None else None
        started = time.perf_counter_ns()
        value = fn()
        elapsed_ns = time.perf_counter_ns() - started
        io_after = self.io_snapshot() if self.io_snapshot is not None else None
        cuda_after = self.cuda_status() if self.cuda_status is not None else None
        evidence: dict[str, Any] = {
            "phase": name,
            "duration_ns": elapsed_ns,
            "runtime_io_before": io_before,
            "runtime_io_after": io_after,
            "runtime_io_delta": (
                self.io_delta(io_before, io_after)
                if self.io_delta is not None and io_before is not None
                and io_after is not None else None
            ),
            "cuda_counter_delta": {
                key: _counter_delta(cuda_before, cuda_after, path)
                for key, path in {
                    "calls": ("calls",),
                    "routes": ("routes",),
                    "prefill_grouped_calls": ("prefill_grouped_calls",),
                    "prefill_grouped_groups": ("prefill_grouped_groups",),
                    "prefill_grouped_unique_experts": (
                        "prefill_grouped_unique_experts",
                    ),
                    "pread_bytes": ("fetch_v2", "pread_bytes"),
                    "pread_experts": ("fetch_v2", "pread_experts"),
                }.items()
            },
        }
        return value, evidence

    @staticmethod
    def _io_counter(evidence: dict[str, Any], key: str) -> int:
        value = _at(
            evidence,
            "runtime_io_delta",
            "process_io",
            "counters",
            key,
            "delta",
        )
        return int(value) if type(value) is int and value >= 0 else 0

    def _initialize(self, prefix: list[int]) -> None:
        if not prefix:
            raise ValueError("self-draft initialization requires a non-empty prefix")
        self.cache = self.make_cache()
        _, evidence = self._phase(
            "self-draft-prefill",
            lambda: self.forward_tokens(
                self.cache, prefix, self.active_layers, "self-draft-prefill"
            ),
        )
        self.context = list(prefix)
        length = self._cache_length()
        if length is not None and length != len(self.context):
            raise RuntimeError(
                "self-draft prefill cache length mismatch: "
                f"expected {len(self.context)}, got {length}"
            )
        self.prefill_seconds += evidence["duration_ns"] / 1e9
        self.prefill_read_bytes += self._io_counter(evidence, "read_bytes")
        evidence.update({
            "active_layers": list(self.active_layers),
            "skipped_layers": list(self.skipped_layers),
            "cache_length": length,
        })
        self._initialization_evidence = evidence

    def propose(self, target_history: Iterable[int], max_target_drafts: int) -> Proposal:
        history = [int(token) for token in target_history]
        width = min(int(max_target_drafts), self.fixed_target_drafts)
        if width < 1:
            return Proposal((), 0, 0.0)
        if len(history) < 2:
            raise ValueError("self-draft needs prefix plus pending target token")
        if self._pending is not None:
            raise RuntimeError("previous self-draft proposal was not committed")
        if self.cache is None:
            self._initialize(history[:-1])
        if self.context != history[:-1]:
            raise RuntimeError(
                "self-draft history/cache mismatch: proposal prefix is not "
                "the last committed target prefix"
            )
        length = self._cache_length()
        expected_cache_length = len(self.context) - len(self._deferred_inputs)
        if length is not None and length != expected_cache_length:
            raise RuntimeError(
                "self-draft cache length mismatch before proposal: "
                f"expected {expected_cache_length}, got {length}"
            )

        initial_snapshot = self.snapshot_states(self.cache)
        deferred_before = tuple(self._deferred_inputs)
        snapshots: list[Any] = []
        drafts: list[int] = []

        def run_proposal() -> None:
            pending = int(history[-1])
            remaining = width
            if deferred_before:
                # A previous full acceptance leaves its final draft absent
                # from the assistant cache. Fuse that catch-up token with the
                # new target pending token in one causal T>1 pass rather than
                # paying two serial T=1 forwards. The assistant may change
                # numerically; the full target remains the only token authority.
                logits = self.forward_tokens(
                    self.cache,
                    [*deferred_before, pending],
                    self.active_layers,
                    "self-draft-catchup",
                )
                pending = int(logits[0, -1].argmax())
                drafts.append(pending)
                snapshots.append(self.snapshot_states(self.cache))
                remaining -= 1
            for _ in range(remaining):
                logits = self.forward_tokens(
                    self.cache,
                    [pending],
                    self.active_layers,
                    "self-draft-decode",
                )
                pending = int(logits[0, -1].argmax())
                drafts.append(pending)
                snapshots.append(self.snapshot_states(self.cache))

        try:
            _, evidence = self._phase("self-draft-proposal", run_proposal)
        except BaseException:
            self.failures += 1
            self.restore_states(self.cache, initial_snapshot)
            raise
        self.proposals += 1
        if deferred_before:
            self.deferred_catchup_batches += 1
            self.deferred_catchup_tokens += len(deferred_before)
            self._deferred_inputs.clear()
        self.assistant_tokens += len(drafts)
        self.target_drafts += len(drafts)
        elapsed = evidence["duration_ns"] / 1e9
        self.seconds += elapsed
        self.decode_read_bytes += self._io_counter(evidence, "read_bytes")
        self.decode_rchar += self._io_counter(evidence, "rchar")
        evidence.update({
            "active_layers": list(self.active_layers),
            "draft_token_ids": list(drafts),
            "requested_drafts": width,
            "actual_drafts": len(drafts),
            "cache_length_before": len(self.context),
            "cache_length_after": self._cache_length(),
            "deferred_catchup_inputs": list(deferred_before),
            "initialization": self._initialization_evidence,
        })
        self._pending = {
            "history": history,
            "drafts": tuple(drafts),
            "initial_snapshot": initial_snapshot,
            "snapshots": snapshots,
            "deferred_before": deferred_before,
        }
        self._last_evidence = evidence
        return Proposal(tuple(drafts), len(drafts), elapsed)

    def commit_verified(
        self,
        accepted_drafts: int,
        draft_tokens: Iterable[int],
        emitted_tokens: Iterable[int],
    ) -> None:
        if self._pending is None:
            raise RuntimeError("self-draft has no pending proposal to commit")
        pending = self._pending
        drafts = tuple(int(token) for token in draft_tokens)
        emitted = [int(token) for token in emitted_tokens]
        if drafts != pending["drafts"]:
            raise RuntimeError("self-draft verifier returned a different draft list")
        accepted = int(accepted_drafts)
        if accepted < 0 or accepted > len(drafts):
            raise RuntimeError("self-draft accepted count is outside proposal")
        if not emitted:
            raise RuntimeError("self-draft verifier emitted no target token")
        if emitted[:accepted] != list(drafts[:accepted]):
            raise RuntimeError("self-draft accepted prefix disagrees with target output")

        # Cache for the next proposal must contain all committed history except
        # the new last token; that token becomes the next pending input.
        needed_inputs = [pending["history"][-1], *emitted[:-1]]
        snapshots = pending["snapshots"]
        if len(needed_inputs) <= len(snapshots):
            self.restore_states(self.cache, snapshots[len(needed_inputs) - 1])
        elif len(needed_inputs) == len(snapshots) + 1:
            # Full acceptance plus target bonus: proposal generation produced
            # the final draft logit but had not fed that draft into cache. Keep
            # it deferred; next proposal fuses catch-up + pending into T=2.
            self._deferred_inputs[:] = [needed_inputs[-1]]
        else:
            self.restore_states(self.cache, pending["initial_snapshot"])
            replay_inputs = [*pending["deferred_before"], *needed_inputs]
            for token in replay_inputs:
                self.forward_tokens(
                    self.cache,
                    [token],
                    self.active_layers,
                    "self-draft-reconcile",
                )

        self.context = [*pending["history"], *emitted[:-1]]
        length = self._cache_length()
        expected_length = len(self.context) - len(self._deferred_inputs)
        if length is not None and length != expected_length:
            raise RuntimeError(
                "self-draft cache length mismatch after commit: "
                f"expected {expected_length}, got {length}"
            )
        self.accepted_drafts += accepted
        self.emitted_tokens += len(emitted)
        if self._last_evidence is not None:
            self._last_evidence.update({
                "accepted_drafts": accepted,
                "emitted_token_ids": emitted,
                "cache_length_committed": length,
                "deferred_inputs": list(self._deferred_inputs),
            })
        self._pending = None

    def abort_proposal(self) -> None:
        if self._pending is None:
            return
        self.restore_states(self.cache, self._pending["initial_snapshot"])
        self._deferred_inputs[:] = self._pending["deferred_before"]
        self._pending = None
        self.failures += 1

    def last_proposal_evidence(self) -> dict[str, Any] | None:
        return dict(self._last_evidence) if self._last_evidence is not None else None

    def record_verified(self, accepted_drafts: int, emitted_tokens: int) -> None:
        raise RuntimeError(
            "self-draft requires commit_verified with exact emitted token IDs"
        )

    def status(self) -> dict[str, Any]:
        return {
            "type": "layer_subset_self_draft",
            "weight_sharing": True,
            "independent_state": True,
            "total_layers": self.total_layers,
            "active_layers": list(self.active_layers),
            "skipped_layers": list(self.skipped_layers),
            "fixed_target_drafts": self.fixed_target_drafts,
            "proposals": self.proposals,
            "failures": self.failures,
            "assistant_tokens": self.assistant_tokens,
            "target_drafts": self.target_drafts,
            "accepted_drafts": self.accepted_drafts,
            "emitted_tokens": self.emitted_tokens,
            "seconds": self.seconds,
            "prefill_seconds": self.prefill_seconds,
            "prefill_read_bytes": self.prefill_read_bytes,
            "decode_read_bytes": self.decode_read_bytes,
            "decode_rchar": self.decode_rchar,
            "extra_commit_forwards": self.extra_commit_forwards,
            "deferred_catchup_batches": self.deferred_catchup_batches,
            "deferred_catchup_tokens": self.deferred_catchup_tokens,
            "deferred_inputs": list(self._deferred_inputs),
            "cache_length": self._cache_length(),
            "device": self.device,
        }


__all__ = ["LayerSubsetSelfDrafter", "Proposal"]
