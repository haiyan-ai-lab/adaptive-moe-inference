#!/usr/bin/env python3
"""Fixed-width, equal-length exact decode batching.

This module contains no model globals. It is the fail-closed scheduling layer
used by the GB10 continuous-batch PoC: one target forward consumes B request
rows while each row retains independent recurrent/cache state in the batch
dimension. Dynamic admission and ragged requests intentionally remain out of
scope until the fixed contract passes real-CUDA exactness gates.
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Callable, Iterable, Sequence


@dataclass(frozen=True)
class FixedBatchResult:
    token_ids: tuple[tuple[int, ...], ...]
    prefill_ns: int
    decode_step_ns: tuple[int, ...]
    oracle_mismatches: tuple[tuple[int, int, int, int], ...] = ()

    @property
    def batch_size(self) -> int:
        return len(self.token_ids)

    @property
    def output_tokens_per_request(self) -> int:
        return len(self.token_ids[0]) if self.token_ids else 0

    @property
    def decode_ns(self) -> int:
        return sum(self.decode_step_ns)

    @property
    def aggregate_decode_tps(self) -> float | None:
        emitted = self.batch_size * max(0, self.output_tokens_per_request - 1)
        return emitted * 1e9 / self.decode_ns if emitted and self.decode_ns else None

    @property
    def per_request_decode_tps(self) -> float | None:
        emitted = max(0, self.output_tokens_per_request - 1)
        return emitted * 1e9 / self.decode_ns if emitted and self.decode_ns else None


def _normalize_rows(
    rows: Sequence[Sequence[int]], *, allow_single: bool = False
) -> list[list[int]]:
    result = [[int(token) for token in row] for row in rows]
    if len(result) < (1 if allow_single else 2):
        raise ValueError("fixed continuous batch requires at least two requests")
    if not result[0]:
        raise ValueError("fixed continuous batch prompt rows cannot be empty")
    width = len(result[0])
    if any(len(row) != width for row in result):
        raise ValueError("fixed continuous batch prompt rows must have equal length")
    return result


def _argmax_rows(logits, expected_rows: int) -> list[int]:
    if logits.ndim != 3 or logits.shape[0] != expected_rows:
        raise RuntimeError(
            "batched target logits must have shape [B, T, vocab], got "
            f"{tuple(logits.shape)}"
        )
    return [int(token) for token in logits[:, -1, :].argmax(dim=-1).tolist()]


def generate_fixed_batch(
    prompt_rows: Sequence[Sequence[int]],
    *,
    max_new: int,
    embed_batch: Callable[[Sequence[Sequence[int]]], object],
    forward_batch: Callable[[object, int], object],
    expected_token_ids: Sequence[Sequence[int]] | None = None,
    fail_on_oracle_mismatch: bool = True,
    stop_token_ids: Iterable[int] = (),
    on_step: Callable[[int, Sequence[int], int], None] | None = None,
    on_logits: Callable[[int, object], None] | None = None,
    allow_single: bool = False,
) -> FixedBatchResult:
    """Generate equal-length rows with one model forward per batch step.

    Any early stop is rejected: this first PoC must keep all rows aligned and
    cannot silently turn into a ragged scheduler. When supplied, independent
    greedy token oracles are checked immediately after every step.
    """
    rows = _normalize_rows(prompt_rows, allow_single=allow_single)
    if isinstance(max_new, bool) or not isinstance(max_new, int) or max_new <= 0:
        raise ValueError("max_new must be a positive integer")
    batch = len(rows)
    stop_ids = {int(token) for token in stop_token_ids}
    oracles = None
    if expected_token_ids is not None:
        oracles = [[int(token) for token in row] for row in expected_token_ids]
        if len(oracles) != batch or any(len(row) != max_new for row in oracles):
            raise ValueError("each exact oracle must contain max_new tokens")

    generated = [[] for _ in range(batch)]
    oracle_mismatches = []
    prefill_started = time.perf_counter_ns()
    logits = forward_batch(embed_batch(rows), 0)
    if on_logits is not None:
        on_logits(0, logits)
    prefill_ns = time.perf_counter_ns() - prefill_started
    first = _argmax_rows(logits, batch)
    for index, token in enumerate(first):
        generated[index].append(token)
        if oracles is not None and token != oracles[index][0]:
            mismatch = (index, 0, oracles[index][0], token)
            oracle_mismatches.append(mismatch)
            if fail_on_oracle_mismatch:
                raise RuntimeError(
                    f"batch row {index} exact mismatch at output 0: "
                    f"expected {oracles[index][0]}, got {token}"
                )
    if stop_ids.intersection(first):
        raise RuntimeError("fixed continuous batch encountered an early stop token")

    step_times = []
    for step in range(1, max_new):
        pending = [[generated[index][-1]] for index in range(batch)]
        started = time.perf_counter_ns()
        logits = forward_batch(embed_batch(pending), step)
        if on_logits is not None:
            on_logits(step, logits)
        elapsed = time.perf_counter_ns() - started
        tokens = _argmax_rows(logits, batch)
        for index, token in enumerate(tokens):
            generated[index].append(token)
            if oracles is not None and token != oracles[index][step]:
                mismatch = (index, step, oracles[index][step], token)
                oracle_mismatches.append(mismatch)
                if fail_on_oracle_mismatch:
                    raise RuntimeError(
                        f"batch row {index} exact mismatch at output {step}: "
                        f"expected {oracles[index][step]}, got {token}"
                    )
        step_times.append(elapsed)
        if on_step is not None:
            on_step(step, tuple(tokens), elapsed)
        if stop_ids.intersection(tokens):
            raise RuntimeError("fixed continuous batch encountered an early stop token")

    return FixedBatchResult(
        token_ids=tuple(tuple(row) for row in generated),
        prefill_ns=prefill_ns,
        decode_step_ns=tuple(step_times),
        oracle_mismatches=tuple(oracle_mismatches),
    )
