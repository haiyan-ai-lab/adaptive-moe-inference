#!/usr/bin/env python3
"""Single-process equal-length exact continuous-decode discovery runner."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time


HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import continuous_batch  # noqa: E402
import kimi_run as kr  # noqa: E402
import runtime_io_telemetry  # noqa: E402


def _parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", action="append", required=True)
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--warmup-decode", type=int, default=2)
    ap.add_argument("--oracle-json", required=True)
    ap.add_argument("--events-jsonl", required=True)
    ap.add_argument("--result-json", required=True)
    return ap


def _delta_number(before, after, key):
    left = before.get(key)
    right = after.get(key)
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return right - left
    return None


def _counter(status, key):
    value = status.get(key, 0)
    return int(value) if isinstance(value, (int, float)) else 0


def _require_exact_target_contract():
    errors = []
    if kr.NL != 93:
        errors.append(f"runtime_blocks={kr.NL}")
    if int(kr.config.num_experts) != 896:
        errors.append(f"routed_experts={kr.config.num_experts}")
    if int(kr.config.num_shared_experts) != 2:
        errors.append(f"shared_experts={kr.config.num_shared_experts}")
    if int(kr.MOE_TOP_K) != 16:
        errors.append(f"top_k={kr.MOE_TOP_K}")
    if bool(kr.APPROX):
        errors.append("approx=true")
    if str(kr.DT) != "torch.float32":
        errors.append(f"dtype={kr.DT}")
    if str(kr.DEV).split(":", 1)[0] != "cuda":
        errors.append(f"device={kr.DEV}")
    if not kr.CUDA_PREFILL_GROUPED_ACTIVE:
        errors.append("prefill_grouped=false")
    if errors:
        raise RuntimeError(
            "fixed batch requires exact full target contract: "
            + ", ".join(errors)
        )


def _load_oracles(path, prompts, input_rows, max_new):
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    entries = payload.get("prompts")
    if not isinstance(entries, list):
        raise ValueError("oracle-json must contain a prompts list")
    by_prompt = {str(entry.get("prompt")): entry for entry in entries}
    result = []
    for prompt, input_ids in zip(prompts, input_rows, strict=True):
        entry = by_prompt.get(prompt)
        if entry is None:
            raise ValueError(f"missing exact oracle for prompt: {prompt!r}")
        expected_input = [int(token) for token in entry["input_token_ids"]]
        if expected_input != input_ids:
            raise ValueError(
                f"oracle input mismatch for {prompt!r}: "
                f"{expected_input!r} != {input_ids!r}"
            )
        completion = [int(token) for token in entry["completion_token_ids"]]
        if len(completion) < max_new:
            raise ValueError(
                f"oracle for {prompt!r} has {len(completion)} tokens, "
                f"requires {max_new}"
            )
        result.append(completion[:max_new])
    return result


def _cache_batch_evidence(cache, batch_size):
    evidence = {"batch_size": batch_size, "errors": [], "layers": {}}
    for layer in range(kr.NL):
        shapes = {}
        for name in ("key_cache", "value_cache", "recurrent_states"):
            value = getattr(cache, name)[layer]
            if value is not None:
                shapes[name] = list(value.shape)
                if value.shape[0] != batch_size:
                    evidence["errors"].append(
                        f"layer {layer} {name} batch {value.shape[0]}"
                    )
        conv = cache.conv_states[layer]
        if conv is not None:
            shapes["conv_states"] = [list(value.shape) for value in conv]
            for index, value in enumerate(conv):
                if value.shape[0] != batch_size:
                    evidence["errors"].append(
                        f"layer {layer} conv[{index}] batch {value.shape[0]}"
                    )
        if shapes:
            evidence["layers"][str(layer)] = shapes
    evidence["valid"] = not evidence["errors"]
    return evidence


def main():
    args = _parser().parse_args()
    _require_exact_target_contract()
    if len(args.prompt) < 2:
        raise ValueError("provide at least two --prompt arguments")
    if args.max_new <= 0:
        raise ValueError("--max-new must be positive")
    if args.warmup_decode < 0 or args.warmup_decode >= args.max_new - 1:
        raise ValueError("warmup decode must leave at least one measured step")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(kr.ROOT, "k3-meta"), trust_remote_code=True
    )
    input_rows = [tokenizer.encode(prompt) for prompt in args.prompt]
    widths = {len(row) for row in input_rows}
    if len(widths) != 1:
        raise ValueError(
            f"fixed batch requires equal tokenized lengths, got "
            f"{[len(row) for row in input_rows]}"
        )
    expected = _load_oracles(
        args.oracle_json, args.prompt, input_rows, args.max_new
    )

    events = kr.EventLog(args.events_jsonl)
    io_start = runtime_io_telemetry.snapshot()
    cuda_start = kr._cuda_moe_runtime_status()
    started_ns = time.perf_counter_ns()
    step_records = []
    events.emit(
        "batch_run_start",
        prompts=args.prompt,
        input_token_ids=input_rows,
        expected_completion_token_ids=expected,
        max_new=args.max_new,
        warmup_decode=args.warmup_decode,
        batch_size=len(input_rows),
        runtime_io=io_start,
        cuda_moe=cuda_start,
        contract={
            "target_layers": kr.NL,
            "moe_top_k": kr.MOE_TOP_K,
            "num_routed_experts": int(kr.config.num_experts),
            "num_shared_experts": int(kr.config.num_shared_experts),
            "dtype": str(kr.DT),
            "device": str(kr.DEV),
            "approx": bool(kr.APPROX),
            "fixed_equal_length": True,
            "ragged": False,
        },
    )
    kr.check_expert_pool()
    layers = kr.build_layers()
    cache = kr.ml.KimiDynamicCache(kr.config)
    embed = kr.LazyEmbed()

    def forward_batch(hidden, step):
        kr._step_ctx["step"] = int(step)
        io_before = runtime_io_telemetry.snapshot()
        cuda_before = kr._cuda_moe_runtime_status()
        logits = kr.forward_pass(
            layers, cache, hidden, step=step, verbose=False
        )
        kr._device_synchronize()
        io_after = runtime_io_telemetry.snapshot()
        cuda_after = kr._cuda_moe_runtime_status()
        record = {
            "step": int(step),
            "runtime_io": runtime_io_telemetry.delta(io_before, io_after),
            "cuda_delta": {
                key: _delta_number(cuda_before, cuda_after, key)
                for key in (
                    "calls", "routes", "generic_calls", "grouped_calls",
                    "grouped_experts", "prefill_grouped_calls",
                    "prefill_grouped_tokens", "prefill_grouped_unique_experts",
                    "prefill_grouped_groups", "prefill_grouped_hits",
                    "prefill_grouped_misses", "direct_fallbacks",
                    "grouped_failclosed",
                )
            },
        }
        step_records.append(record)
        return logits

    result = continuous_batch.generate_fixed_batch(
        input_rows,
        max_new=args.max_new,
        embed_batch=embed.batch,
        forward_batch=forward_batch,
        expected_token_ids=expected,
        stop_token_ids={kr.EOS_ID},
        on_step=lambda step, tokens, elapsed: events.emit(
            "batch_decode_step",
            step=step,
            token_ids=list(tokens),
            elapsed_ns=elapsed,
        ),
    )
    finished_ns = time.perf_counter_ns()
    io_end = runtime_io_telemetry.snapshot()
    cuda_end = kr._cuda_moe_runtime_status()
    cache_evidence = _cache_batch_evidence(cache, len(input_rows))
    if not cache_evidence["valid"]:
        raise RuntimeError(
            "batched cache state isolation failed: "
            + "; ".join(cache_evidence["errors"])
        )
    if not cuda_end.get("active") or _counter(cuda_end, "calls") <= 0:
        raise RuntimeError("CUDA MoE was not active during fixed batch")
    if _counter(cuda_end, "direct_fallbacks") != _counter(
        cuda_start, "direct_fallbacks"
    ):
        raise RuntimeError("CUDA direct fallback occurred during fixed batch")
    if _counter(cuda_end, "grouped_failclosed") != _counter(
        cuda_start, "grouped_failclosed"
    ):
        raise RuntimeError("CUDA grouped path failed closed during fixed batch")

    steady_records = step_records[1 + args.warmup_decode:]
    steady_ns = sum(result.decode_step_ns[args.warmup_decode:])
    steady_tokens = len(input_rows) * len(steady_records)
    steady_io = None
    if steady_records:
        first_step = step_records[1 + args.warmup_decode]
        last_step = step_records[-1]
        # Per-step deltas are already independent. Aggregate physical and
        # logical counters explicitly instead of subtracting unrelated phases.
        def sum_process_counter(counter):
            total = 0
            available = True
            for record in steady_records:
                value = (
                    record["runtime_io"]
                    .get("process_io", {})
                    .get("counters", {})
                    .get(counter, {})
                    .get("delta")
                )
                if not isinstance(value, int):
                    available = False
                    break
                total += value
            return total if available else None

        steady_io = {
            "physical_read_bytes_approx": sum_process_counter("read_bytes"),
            "logical_rchar": sum_process_counter("rchar"),
            "first_measured_step": first_step["step"],
            "last_measured_step": last_step["step"],
        }
    aggregate_steady_tps = (
        steady_tokens * 1e9 / steady_ns if steady_tokens and steady_ns else None
    )
    per_request_steady_tps = (
        (steady_tokens // len(input_rows)) * 1e9 / steady_ns
        if steady_tokens and steady_ns else None
    )
    payload = {
        "schema": "deltafin.fixed-continuous-batch.v1",
        "status": "ok",
        "prompts": args.prompt,
        "input_token_ids": input_rows,
        "completion_token_ids": [list(row) for row in result.token_ids],
        "completion_text": [
            tokenizer.decode(list(row)) for row in result.token_ids
        ],
        "exact_output_match": True,
        "batch_size": len(input_rows),
        "max_new": args.max_new,
        "prefill_ns": result.prefill_ns,
        "decode_step_ns": list(result.decode_step_ns),
        "aggregate_decode_tps": result.aggregate_decode_tps,
        "per_request_decode_tps": result.per_request_decode_tps,
        "steady_warmup_steps_dropped": args.warmup_decode,
        "steady_decode_ns": steady_ns,
        "steady_total_emitted_tokens": steady_tokens,
        "aggregate_steady_tps": aggregate_steady_tps,
        "per_request_steady_tps": per_request_steady_tps,
        "steady_runtime_io": steady_io,
        "wall_ns": finished_ns - started_ns,
        "runtime_io": runtime_io_telemetry.delta(io_start, io_end),
        "cuda_start": cuda_start,
        "cuda_end": cuda_end,
        "step_records": step_records,
        "cache_batch_evidence": cache_evidence,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.result_json)), exist_ok=True)
    with open(args.result_json, "x", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True, ensure_ascii=False, indent=2)
        handle.write("\n")
    events.emit("batch_run_end", **payload)
    events.close()
    print(json.dumps(payload, sort_keys=True, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
