#!/usr/bin/env python3
"""Single-process equal-length continuous-decode discovery runner.

The default contract remains full-model exact.  The pruning worktree may opt
into one fail-closed structural-68 profile whose rows must exactly match
independent structural-68 greedy oracles.
"""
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
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--chat-no-thinking", action="store_true")
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--warmup-decode", type=int, default=2)
    ap.add_argument("--oracle-json", required=True)
    ap.add_argument(
        "--oracle-audit",
        action="store_true",
        help="structural68 only: record oracle divergence without early exit",
    )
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


def _require_target_contract():
    profile = os.environ.get("K3_FIXED_BATCH_APPROX_PROFILE", "").strip().lower()
    errors = []
    if kr.NL != 93:
        errors.append(f"runtime_blocks={kr.NL}")
    if int(kr.config.num_experts) != 896:
        errors.append(f"routed_experts={kr.config.num_experts}")
    if int(kr.config.num_shared_experts) != 2:
        errors.append(f"shared_experts={kr.config.num_shared_experts}")
    if int(kr.MOE_TOP_K) != 16:
        errors.append(f"top_k={kr.MOE_TOP_K}")
    if str(kr.DT) != "torch.float32":
        errors.append(f"dtype={kr.DT}")
    if str(kr.DEV).split(":", 1)[0] != "cuda":
        errors.append(f"device={kr.DEV}")
    if not kr.CUDA_PREFILL_GROUPED_ACTIVE:
        errors.append("prefill_grouped=false")
    structural = (
        kr.STRUCTURAL_RUNTIME.status()
        if kr.STRUCTURAL_RUNTIME is not None else None
    )
    if profile:
        expected_active = {
            "structural68": 68,
            "structural66": 66,
        }.get(profile)
        if expected_active is None:
            errors.append(f"unsupported_approx_profile={profile}")
        if not bool(kr.APPROX):
            errors.append("approx=false")
        if str(kr.PRUNE_MODE) != "structural":
            errors.append(f"prune_mode={kr.PRUNE_MODE}")
        if not isinstance(structural, dict) or not structural.get("active"):
            errors.append("structural_runtime=inactive")
        elif expected_active is not None:
            active = tuple(int(layer) for layer in structural.get("active_layers", ()))
            skipped = tuple(int(layer) for layer in structural.get("skipped_layers", ()))
            if len(active) != expected_active:
                errors.append(f"active_layers={len(active)}")
            if len(skipped) != kr.NL - expected_active:
                errors.append(f"skipped_layers={len(skipped)}")
            if int(structural.get("shared_experts_kept", -1)) != 2:
                errors.append(
                    f"shared_experts_kept={structural.get('shared_experts_kept')}"
                )
            if structural.get("bypass_moe_layers"):
                errors.append("moe_bypass_active=true")
    elif bool(kr.APPROX):
        errors.append("approx=true_without_explicit_profile")
    if errors:
        raise RuntimeError(
            "fixed batch target contract failed: "
            + ", ".join(errors)
        )
    return {
        "profile": profile or "full93_exact",
        "target_layers": kr.NL,
        "active_layers": (
            list(structural.get("active_layers", ()))
            if isinstance(structural, dict) else list(range(kr.NL))
        ),
        "skipped_layers": (
            list(structural.get("skipped_layers", ()))
            if isinstance(structural, dict) else []
        ),
        "moe_top_k": kr.MOE_TOP_K,
        "num_routed_experts": int(kr.config.num_experts),
        "num_shared_experts": int(kr.config.num_shared_experts),
        "dtype": str(kr.DT),
        "device": str(kr.DEV),
        "approx": bool(kr.APPROX),
        "oracle_semantics": (
            "exact_within_structural68"
            if profile == "structural68"
            else "structural68_reference_audit"
            if profile == "structural66"
            else "full93_exact"
        ),
        "fixed_equal_length": True,
        "ragged": False,
        "shared_resident_requested_bytes": int(
            os.environ.get("K3_REQUIRE_SHARED_RESIDENT_BYTES", "0") or 0
        ),
        "shared_resident_prewarm": (
            os.environ.get("K3_B4_PREWARM_SHARED", "0") == "1"
        ),
    }


def _shared_resident_contract(status):
    required = int(os.environ.get("K3_REQUIRE_SHARED_RESIDENT_BYTES", "0") or 0)
    if required:
        if not status.get("enabled"):
            raise RuntimeError("required shared-resident cache is disabled")
        actual = int(status.get("resident_bytes") or 0)
        if actual != required:
            raise RuntimeError(
                "shared-resident byte contract failed: "
                f"expected {required}, got {actual}"
            )
        if int(status.get("capacity_rejections") or 0):
            raise RuntimeError("shared-resident cache reported capacity rejection")
    return status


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
    target_contract = _require_target_contract()
    single_row_diagnostic = (
        os.environ.get("K3_FIXED_BATCH_SINGLE_DIAGNOSTIC", "0") == "1"
    )
    row_exact_batched = (
        os.environ.get("K3_FIXED_BATCH_ROW_EXACT_BATCHED", "0") == "1"
    )
    if row_exact_batched and target_contract["profile"] != "structural68":
        raise ValueError(
            "row-exact batched mode is restricted to structural68"
        )
    if args.oracle_audit and target_contract["profile"] not in (
        "structural68", "structural66"
    ):
        raise ValueError("--oracle-audit is restricted to structural profiles")
    if len(args.prompt) < 2 and not single_row_diagnostic:
        raise ValueError("provide at least two --prompt arguments")
    if single_row_diagnostic and len(args.prompt) != 1:
        raise ValueError("single-row diagnostic requires exactly one prompt")
    if args.max_new <= 0:
        raise ValueError("--max-new must be positive")
    if args.warmup_decode < 0 or args.warmup_decode >= args.max_new - 1:
        raise ValueError("warmup decode must leave at least one measured step")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(kr.ROOT, "k3-meta"), trust_remote_code=True
    )
    if args.chat_no_thinking and not args.chat:
        raise ValueError("--chat-no-thinking requires --chat")
    if args.chat:
        input_rows = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
                thinking=not args.chat_no_thinking,
            )
            for prompt in args.prompt
        ]
    else:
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
        chat=args.chat,
        chat_thinking=(not args.chat_no_thinking) if args.chat else None,
        contract=target_contract,
    )
    kr.check_expert_pool()
    layers = kr.build_layers()
    prewarm_mode = os.environ.get("K3_B4_PREWARM_SHARED", "0")
    if prewarm_mode not in ("0", "1"):
        raise ValueError("K3_B4_PREWARM_SHARED must be 0 or 1")
    shared_ready = kr.spine_fast.shared_resident_status()
    startup_to_shared_ready_ns = 0
    if prewarm_mode == "1":
        prewarm_started = time.perf_counter_ns()
        shared_ready = kr.prewarm_shared_resident(layers)
        startup_to_shared_ready_ns = time.perf_counter_ns() - prewarm_started
        _shared_resident_contract(shared_ready)
        events.emit(
            "batch_shared_prewarm_end",
            startup_to_shared_ready_ns=startup_to_shared_ready_ns,
            shared_resident=shared_ready,
        )
    cache = kr.ml.KimiDynamicCache(kr.config)
    embed = kr.LazyEmbed()

    def forward_batch(hidden, step):
        kr._step_ctx["step"] = int(step)
        io_before = runtime_io_telemetry.snapshot()
        cuda_before = kr._cuda_moe_runtime_status()
        logits = kr.forward_pass(
            layers,
            cache,
            hidden,
            step=step,
            verbose=False,
            row_exact_batched=row_exact_batched,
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
        fail_on_oracle_mismatch=not args.oracle_audit,
        stop_token_ids={kr.EOS_ID},
        on_step=lambda step, tokens, elapsed: events.emit(
            "batch_decode_step",
            step=step,
            token_ids=list(tokens),
            elapsed_ns=elapsed,
        ),
        allow_single=single_row_diagnostic,
    )
    finished_ns = time.perf_counter_ns()
    io_end = runtime_io_telemetry.snapshot()
    cuda_end = kr._cuda_moe_runtime_status()
    structural_end = (
        kr.STRUCTURAL_RUNTIME.status()
        if kr.STRUCTURAL_RUNTIME is not None else None
    )
    shared_end = _shared_resident_contract(
        kr.spine_fast.shared_resident_status()
    )
    cache_evidence = _cache_batch_evidence(cache, len(input_rows))
    row_exact_batch = kr.row_exact_batch_status()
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
    if target_contract["profile"] in ("structural68", "structural66"):
        active = set(target_contract["active_layers"])
        streamed = set(structural_end.get("streamed_spine_read_layers", ()))
        if not structural_end.get("active"):
            raise RuntimeError("structural runtime became inactive")
        if int(structural_end.get("layer_skip_calls", 0)) <= 0:
            raise RuntimeError("structural runtime recorded no skipped-layer calls")
        if streamed != active:
            raise RuntimeError(
                "structural streamed spine layer mismatch: "
                f"expected {sorted(active)}, got {sorted(streamed)}"
            )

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
        "exact_output_match": not result.oracle_mismatches,
        "oracle_output_match": not result.oracle_mismatches,
        "oracle_audit": bool(args.oracle_audit),
        "oracle_mismatches": [
            {
                "row": row,
                "step": step,
                "expected": expected,
                "actual": actual,
            }
            for row, step, expected, actual in result.oracle_mismatches
        ],
        "target_contract": target_contract,
        "row_exact_batched": row_exact_batched,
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
        "startup_to_shared_ready_ns": startup_to_shared_ready_ns,
        "startup_to_shared_ready_s": startup_to_shared_ready_ns / 1e9,
        "shared_resident_ready": shared_ready,
        "shared_resident_end": shared_end,
        "runtime_io": runtime_io_telemetry.delta(io_start, io_end),
        "cuda_start": cuda_start,
        "cuda_end": cuda_end,
        "structural_end": structural_end,
        "step_records": step_records,
        "cache_batch_evidence": cache_evidence,
        "row_exact_batch": row_exact_batch,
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
