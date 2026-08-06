#!/usr/bin/env python3
"""Offline exact-residency cache replay for K3 router traces.

Only residency changes: every routed expert remains required and route order is
unchanged. Runtime cache lookups happen for a whole layer batch before any miss
is admitted; replay preserves that ordering. The report compares Deltafin's
current layer-stratified LRU with bounded exact-safe policies and a future-aware
Belady upper bound before runtime work is allowed.
"""

from __future__ import annotations

import argparse
import collections
import heapq
import json
import math
import os
from pathlib import Path


TOP_K = 16
LAYERS = 92
EXPERT_BYTES = 17_547_264
DEFAULT_CAPACITIES = (368, 736, 1104, 1472, 2048)


def load_forwards(path: Path):
    records = []
    with path.open() as stream:
        for line in stream:
            if line.strip():
                records.append(json.loads(line))
    passes = []
    current = []
    previous_layer = 1 << 30
    for record in records:
        layer = int(record["layer"])
        if layer <= previous_layer and current:
            passes.append(current)
            current = []
        current.append(record)
        previous_layer = layer
    if current:
        passes.append(current)
    decoded = []
    for forward in passes:
        token_count = min(len(row["ids"]) // TOP_K for row in forward)
        layer_batches = []
        for row in forward:
            layer = int(row["layer"])
            # CUDA probes the unique expert union for this layer, then admits
            # misses. Preserve first-occurrence order used by the runtime.
            experts = []
            seen = set()
            for expert in row["ids"]:
                expert = int(expert)
                if expert not in seen:
                    seen.add(expert)
                    experts.append((layer, expert))
            layer_batches.append(experts)
        decoded.append({
            "token_count": token_count,
            "layer_batches": layer_batches,
        })
    return records, passes, decoded


def flatten(forwards):
    return [
        key
        for forward in forwards
        for batch in forward["layer_batches"]
        for key in batch
    ]


def batches(forwards):
    return [
        batch
        for forward in forwards
        for batch in forward["layer_batches"]
    ]


def replay_lru(train_batches, evaluate_batches, capacity):
    cache = collections.OrderedDict()

    def touch_batch(batch):
        # Match runtime: retain every initial hit before any admission can
        # evict another member of this same layer/forward batch.
        resident = [key for key in batch if key in cache]
        for key in resident:
            cache.move_to_end(key)
        for key in batch:
            if key not in resident:
                cache[key] = None
                if len(cache) > capacity:
                    cache.popitem(last=False)
        return len(resident), len(batch)

    for batch in train_batches:
        touch_batch(batch)
    measured = [touch_batch(batch) for batch in evaluate_batches]
    return sum(row[0] for row in measured), sum(row[1] for row in measured)


def layer_quotas(capacity, layers):
    ordered = sorted(layers)
    strata = len(ordered)
    base, extra = divmod(capacity, strata)
    return {
        layer: base + (((((layer % strata) * 53) + 17) % strata) < extra)
        for layer in ordered
    }


def replay_layer_lru(train_batches, evaluate_batches, capacity, layers):
    quotas = layer_quotas(capacity, layers)
    caches = {layer: collections.OrderedDict() for layer in layers}

    def touch_batch(batch):
        layer = batch[0][0]
        cache = caches[layer]
        resident = [expert for _, expert in batch if expert in cache]
        for expert in resident:
            cache.move_to_end(expert)
        for _, expert in batch:
            if expert not in resident:
                cache[expert] = None
                if len(cache) > quotas[layer]:
                    cache.popitem(last=False)
        return len(resident), len(batch)

    for batch in train_batches:
        touch_batch(batch)
    measured = [touch_batch(batch) for batch in evaluate_batches]
    return sum(row[0] for row in measured), sum(row[1] for row in measured)


def replay_tinylfu(
    train_batches, evaluate_batches, capacity, per_layer=False, layers=()
):
    frequency = collections.Counter()
    if per_layer:
        quotas = layer_quotas(capacity, layers)
        caches = {layer: collections.OrderedDict() for layer in layers}
    else:
        caches = {None: collections.OrderedDict()}
        quotas = {None: capacity}

    def touch_batch(batch):
        bucket = batch[0][0] if per_layer else None
        cache = caches[bucket]
        resident = []
        for key in batch:
            frequency[key] += 1
            resident_key = key[1] if per_layer else key
            if resident_key in cache:
                resident.append(resident_key)
        for resident_key in resident:
            cache.move_to_end(resident_key)
        quota = quotas[bucket]
        for key in batch:
            resident_key = key[1] if per_layer else key
            if resident_key in resident or quota <= 0:
                continue
            if len(cache) < quota:
                cache[resident_key] = None
                continue
            victim_resident = next(iter(cache))
            victim_key = (
                (bucket, victim_resident) if per_layer else victim_resident
            )
            if frequency[key] > frequency[victim_key]:
                cache.popitem(last=False)
                cache[resident_key] = None
        return len(resident), len(batch)

    for batch in train_batches:
        touch_batch(batch)
    measured = [touch_batch(batch) for batch in evaluate_batches]
    return sum(row[0] for row in measured), sum(row[1] for row in measured)


def replay_static_lfu(train_batches, evaluate_batches, capacity):
    frequency = collections.Counter(key for batch in train_batches for key in batch)
    resident = {key for key, _ in frequency.most_common(capacity)}
    evaluate = [key for batch in evaluate_batches for key in batch]
    return sum(key in resident for key in evaluate), len(evaluate)


def replay_previous_token(train_forwards, evaluate_forwards, capacity, layers):
    quotas = layer_quotas(capacity, layers)
    previous = {layer: [] for layer in layers}
    hits = total = 0

    def consume(forward, measure):
        nonlocal previous, hits, total
        current = {}
        for batch in forward["layer_batches"]:
            layer = batch[0][0]
            experts = [expert for _, expert in batch]
            retained = set(previous[layer][-quotas[layer]:])
            if measure:
                hits += sum(expert in retained for expert in experts)
                total += len(experts)
            current[layer] = experts
        previous = current

    for forward in train_forwards:
        consume(forward, False)
    for forward in evaluate_forwards:
        consume(forward, True)
    return hits, total


def replay_belady(sequence, eval_start, capacity):
    future = collections.defaultdict(collections.deque)
    for position, key in enumerate(sequence):
        future[key].append(position)
    cache = {}
    farthest = []
    hits = total = 0
    infinity = len(sequence) + 1
    for position, key in enumerate(sequence):
        queue = future[key]
        if not queue or queue[0] != position:
            raise AssertionError("future-use index drift")
        queue.popleft()
        hit = key in cache
        if position >= eval_start:
            hits += hit
            total += 1
        next_use = future[key][0] if future[key] else infinity
        if not hit and len(cache) >= capacity:
            while farthest:
                negative_next, victim = heapq.heappop(farthest)
                recorded = -negative_next
                if cache.get(victim) == recorded:
                    del cache[victim]
                    break
            else:
                raise AssertionError("Belady heap lost every resident")
        cache[key] = next_use
        heapq.heappush(farthest, (-next_use, key))
    return hits, total


def metric(hits, total):
    rate = hits / total if total else 0.0
    cold_bytes_per_token = LAYERS * TOP_K * EXPERT_BYTES
    return {
        "hits": int(hits),
        "accesses": int(total),
        "hit_rate": rate,
        "miss_rate": 1.0 - rate,
        "estimated_expert_bytes_per_token": cold_bytes_per_token * (1.0 - rate),
    }


def write_markdown(path, report):
    lines = [
        "# ROUND SUMMARY - offline expert-cache policy replay",
        "",
        f"Trace: `{report['trace']['path']}`; "
        f"{report['trace']['forward_passes']} forwards "
        f"({report['trace']['prefill_forwards']} prefill, "
        f"{report['trace']['decode_forwards']} decode); held-out decode split "
        f"{report['trace']['train_decode_forwards']}/"
        f"{report['trace']['eval_decode_forwards']}.",
        "",
        "All policies are exact-safe residency simulations. Belady uses future "
        "knowledge and is an unattainable upper bound, not a runtime candidate.",
        "",
        "| capacity | policy | hit rate | est. expert GB/token | vs runtime layer-LRU hit |",
        "|---:|---|---:|---:|---:|",
    ]
    for capacity in report["capacities"]:
        cell = report["results"][str(capacity)]
        base = cell["runtime_layer_lru"]["hit_rate"]
        for policy, values in cell.items():
            lines.append(
                f"| {capacity} | {policy} | {values['hit_rate']*100:.2f}% | "
                f"{values['estimated_expert_bytes_per_token']/1e9:.3f} | "
                f"{(values['hit_rate']-base)*100:+.2f} pp |"
            )
    decision = report["decision"]
    lines.extend([
        "",
        "## Decision",
        "",
        f"{decision['text']}",
        "",
        "Runtime implementation gate: practical policy must beat calibrated "
        "runtime layer-LRU by "
        "at least 5 percentage points or reduce estimated miss bytes by at least "
        "10% on held-out data. Oracle-only gains do not qualify.",
        "",
        f"Calibration: c368 simulated runtime hit "
        f"{report['calibration']['simulated_hit_rate']*100:.2f}% vs observed "
        f"{report['calibration']['observed_hit_rate']*100:.2f}% "
        f"(delta {report['calibration']['delta_pp']:+.2f} pp; "
        f"{'PASS' if report['calibration']['passes'] else 'FAIL'}).",
        "",
        "Rollback: no runtime change was made.",
    ])
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    parser.add_argument("--train-fraction", type=float, default=0.60)
    parser.add_argument(
        "--observed-c368-hit-rate", type=float, default=0.077955,
        help="historic steady runtime c368 cache hit rate for calibration",
    )
    parser.add_argument(
        "--calibration-tolerance-pp", type=float, default=3.0,
    )
    parser.add_argument(
        "--capacities", type=int, nargs="+", default=DEFAULT_CAPACITIES
    )
    args = parser.parse_args()
    records, raw_forwards, forwards = load_forwards(args.trace)
    prefill = [row for row in forwards if row["token_count"] > 1]
    decode = [row for row in forwards if row["token_count"] == 1]
    if len(decode) < 8:
        raise SystemExit("trace needs at least 8 decode forwards")
    split = max(1, min(len(decode) - 1,
                       int(len(decode) * args.train_fraction)))
    train_forwards = prefill + decode[:split]
    evaluate_forwards = decode[split:]
    train_batches = batches(train_forwards)
    evaluate_batches = batches(evaluate_forwards)
    train = flatten(train_forwards)
    evaluate = flatten(evaluate_forwards)
    all_sequence = train + evaluate
    layers = sorted({layer for key in all_sequence for layer in (key[0],)})
    results = {}
    practical_best_pp = 0.0
    practical_best = None
    oracle_best_pp = 0.0
    for capacity in args.capacities:
        eval_start = len(train)
        cell = {
            "global_lru_aux": metric(*replay_lru(
                train_batches, evaluate_batches, capacity
            )),
            "runtime_layer_lru": metric(*replay_layer_lru(
                train_batches, evaluate_batches, capacity, layers
            )),
            "global_tinylfu": metric(*replay_tinylfu(
                train_batches, evaluate_batches, capacity, per_layer=False
            )),
            "per_layer_tinylfu": metric(*replay_tinylfu(
                train_batches, evaluate_batches, capacity,
                per_layer=True, layers=layers
            )),
            "static_lfu_holdout": metric(*replay_static_lfu(
                train_batches, evaluate_batches, capacity
            )),
            "previous_token": metric(*replay_previous_token(
                train_forwards, evaluate_forwards, capacity, layers
            )),
            "belady_oracle": metric(*replay_belady(
                all_sequence, eval_start, capacity
            )),
        }
        base = cell["runtime_layer_lru"]["hit_rate"]
        for policy in (
            "global_lru_aux", "global_tinylfu", "per_layer_tinylfu",
            "static_lfu_holdout", "previous_token",
        ):
            gain = cell[policy]["hit_rate"] - base
            if gain > practical_best_pp:
                practical_best_pp = gain
                practical_best = (capacity, policy)
        oracle_best_pp = max(
            oracle_best_pp, cell["belady_oracle"]["hit_rate"] - base
        )
        results[str(capacity)] = cell
    qualifies = practical_best_pp >= 0.05
    if qualifies:
        decision_text = (
            f"Practical candidate {practical_best[1]} at capacity "
            f"{practical_best[0]} improves held-out hit rate by "
            f"{practical_best_pp*100:.2f} pp. It qualifies for a small "
            "runtime PoC, pending broader trace coverage."
        )
    else:
        decision_text = (
            f"No practical policy beats runtime layer-LRU by 5 pp; best gain is "
            f"{practical_best_pp*100:.2f} pp. Belady's largest advantage is "
            f"{oracle_best_pp*100:.2f} pp. Do not implement runtime TinyLFU "
            "from this trace; collect broader held-out routes first."
        )
    report = {
        "schema": "deltafin.expert_cache_replay.v2",
        "trace": {
            "path": str(args.trace.resolve()),
            "bytes": args.trace.stat().st_size,
            "records": len(records),
            "forward_passes": len(forwards),
            "prefill_forwards": len(prefill),
            "decode_forwards": len(decode),
            "train_decode_forwards": split,
            "eval_decode_forwards": len(decode) - split,
            "layers": layers,
            "train_unique_expert_lookups": len(train),
            "eval_unique_expert_lookups": len(evaluate),
        },
        "capacities": args.capacities,
        "results": results,
        "calibration": {},
        "decision": {
            "runtime_poc_qualifies": qualifies,
            "best_practical": practical_best,
            "best_practical_hit_gain_pp": practical_best_pp * 100,
            "best_oracle_hit_gain_pp": oracle_best_pp * 100,
            "text": decision_text,
        },
    }
    simulated = results["368"]["runtime_layer_lru"]["hit_rate"]
    delta_pp = (simulated - args.observed_c368_hit_rate) * 100
    calibration_passes = abs(delta_pp) <= args.calibration_tolerance_pp
    report["calibration"] = {
        "capacity": 368,
        "simulated_hit_rate": simulated,
        "observed_hit_rate": args.observed_c368_hit_rate,
        "delta_pp": delta_pp,
        "tolerance_pp": args.calibration_tolerance_pp,
        "passes": calibration_passes,
    }
    if not calibration_passes:
        report["decision"]["runtime_poc_qualifies"] = False
        report["decision"]["text"] += (
            " Calibration failed, so runtime implementation is blocked."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    write_markdown(args.markdown, report)
    print(json.dumps(report["decision"], indent=2))


if __name__ == "__main__":
    main()
