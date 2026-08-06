#!/usr/bin/env python3
"""One-process exact full-model KAT for fixed-prefix state reuse."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time

import kimi_run as kr
import prefix_state_cache


def _proc_io():
    values = {}
    for line in pathlib.Path("/proc/self/io").read_text().splitlines():
        key, value = line.split(":", 1)
        values[key] = int(value.strip())
    return values


def _meminfo():
    values = {}
    for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        values[key] = int(value.strip().split()[0]) * 1024
    return values


def _timed(label, fn):
    before_io = _proc_io()
    before_mem = _meminfo()
    started = time.perf_counter()
    value = fn()
    kr._device_synchronize()
    elapsed = time.perf_counter() - started
    after_io = _proc_io()
    after_mem = _meminfo()
    return value, {
        "label": label,
        "elapsed_seconds": elapsed,
        "read_bytes": after_io["read_bytes"] - before_io["read_bytes"],
        "rchar": after_io["rchar"] - before_io["rchar"],
        "swap_free_change_bytes": (
            after_mem["SwapFree"] - before_mem["SwapFree"]
        ),
        "mem_available_change_bytes": (
            after_mem["MemAvailable"] - before_mem["MemAvailable"]
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--prompt-token-ids",
        default="[1008,10484,318,15383,387]",
    )
    parser.add_argument("--prefix-tokens", type=int, default=4)
    parser.add_argument("--expect-token", type=int, default=17374)
    args = parser.parse_args()

    ids = json.loads(args.prompt_token_ids)
    if not 0 < args.prefix_tokens < len(ids):
        raise ValueError("prefix-tokens must leave a non-empty request suffix")

    kr.check_expert_pool()
    layers = kr.build_layers()
    embed = kr.LazyEmbed()
    factory = lambda: kr.ml.KimiDynamicCache(kr.config)
    prefix = prefix_state_cache.ExactPrefixStateCache(
        ids[:args.prefix_tokens],
        cache_factory=factory,
        snapshot_states=kr.snapshot_states,
        restore_states=kr.restore_states,
    )

    _, build = _timed(
        "startup_to_ready_prefix_build",
        lambda: prefix.build(layers, embed, kr.forward_pass),
    )

    def fresh():
        return kr.generate(
            layers, factory(), embed, ids, 1, spec=False
        )

    def cached():
        cache, count = prefix.lease(ids)
        return kr.generate(
            layers,
            cache,
            embed,
            ids,
            1,
            spec=False,
            prefilled_tokens=count,
        )

    fresh_tokens, fresh_metrics = _timed("ready_fresh", fresh)
    cached1_tokens, cached1_metrics = _timed("first_ready_cached", cached)
    cached2_tokens, cached2_metrics = _timed("steady_cached", cached)
    expected = [args.expect_token]
    outputs = [fresh_tokens, cached1_tokens, cached2_tokens]
    if any(tokens != expected for tokens in outputs):
        raise RuntimeError(
            f"prefix KAT exact mismatch: expected {expected}, got {outputs}"
        )

    status = kr._cuda_moe_runtime_status()
    result = {
        "schema": "deltafin.prefix_cache_full_kat.v1",
        "status": "ok",
        "prompt_token_ids": ids,
        "prefix_tokens": args.prefix_tokens,
        "expected_token_ids": expected,
        "outputs": outputs,
        "phases": [
            build, fresh_metrics, cached1_metrics, cached2_metrics
        ],
        "prefix_cache": prefix.status(),
        "cuda_moe": status,
        "environment": {
            key: value for key, value in sorted(os.environ.items())
            if key.startswith("K3_")
        },
    }
    output = pathlib.Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
