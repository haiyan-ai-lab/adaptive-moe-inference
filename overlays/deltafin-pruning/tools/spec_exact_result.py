#!/usr/bin/env python3
"""Strict CPU-only aggregation for exact speculative-decode evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import spec_exact_oracle as oracle


EVENT_SCHEMA = "deltafin.run_event.v1"
REFERENCE_SCHEMA = "deltafin.spec-exact-reference.v1"
MIN_REFERENCE_TOKENS = 17
EOS_ID = 163_586
ALLOWED_EVENT_TYPES = frozenset(
    {"run_start", "prefill_done", "decode_step", "run_end", "run_error"}
)


class AggregationError(ValueError):
    """Run events are incomplete or disagree with exact-spec contract."""


def _fail(path: str, message: str) -> None:
    raise AggregationError(f"{path}: {message}")


def _field(value, name: str, path: str):
    if not isinstance(value, dict):
        _fail(path, "must be an object")
    if name not in value:
        _fail(path, f"missing field {name!r}")
    return value[name]


def _object(value, path: str) -> dict:
    if not isinstance(value, dict):
        _fail(path, "must be an object")
    return value


def _string(value, path: str) -> str:
    if not isinstance(value, str):
        _fail(path, "must be a string")
    return value


def _boolean(value, path: str) -> bool:
    if not isinstance(value, bool):
        _fail(path, "must be a boolean")
    return value


def _integer(value, path: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(path, "must be an integer")
    return value


def _tokens(value, path: str) -> list[int]:
    if not isinstance(value, list):
        _fail(path, "must be a list")
    return [_integer(token, f"{path}.{index}") for index, token in enumerate(value)]


def _exact(actual, expected, path: str) -> None:
    if type(actual) is not type(expected) or actual != expected:
        _fail(path, f"exact mismatch: expected {expected!r}, got {actual!r}")


def _required_object(parent: dict, name: str, path: str) -> dict:
    return _object(_field(parent, name, path), f"{path}.{name}")


def _required_tokens(parent: dict, name: str, path: str) -> list[int]:
    return _tokens(_field(parent, name, path), f"{path}.{name}")


def _required_int(parent: dict, name: str, path: str) -> int:
    return _integer(_field(parent, name, path), f"{path}.{name}")


def _required_bool(parent: dict, name: str, path: str) -> bool:
    return _boolean(_field(parent, name, path), f"{path}.{name}")


def _required_string(parent: dict, name: str, path: str) -> str:
    return _string(_field(parent, name, path), f"{path}.{name}")


def _normalise_events(events) -> list[dict]:
    if isinstance(events, (str, bytes, Path)) or not hasattr(events, "__iter__"):
        _fail("events", "must be an iterable of event objects")
    rows = []
    for index, event in enumerate(events):
        path = f"events.{index}"
        event = _object(event, path)
        _exact(_field(event, "schema", path), EVENT_SCHEMA, f"{path}.schema")
        event_type = _required_string(event, "event", path)
        if event_type not in ALLOWED_EVENT_TYPES:
            _fail(f"{path}.event", f"unsupported event type {event_type!r}")
        rows.append(event)
    if not rows:
        _fail("events", "must not be empty")
    return rows


def _single_event(events: list[dict], kind: str) -> tuple[int, dict]:
    matches = [(index, row) for index, row in enumerate(events) if row["event"] == kind]
    if len(matches) != 1:
        _fail("events", f"expected exactly one {kind}, got {len(matches)}")
    return matches[0]


def _validate_cuda(status, path: str, *, require_activity: bool = False) -> None:
    status = _object(status, path)
    _exact(_required_bool(status, "active", path), True, f"{path}.active")
    _exact(
        _required_string(status, "selected_backend", path),
        "cuda",
        f"{path}.selected_backend",
    )
    _exact(_required_bool(status, "enabled", path), True, f"{path}.enabled")
    if _field(status, "reason", path) is not None:
        _fail(f"{path}.reason", "must be null")
    for name in ("calls", "routes"):
        value = _required_int(status, name, path)
        if value < 0 or (require_activity and value <= 0):
            condition = "positive" if require_activity else "non-negative"
            _fail(f"{path}.{name}", f"must be {condition}, got {value}")
    for name in (
        "admission_rejections",
        "direct_errors",
        "direct_release_failures",
        "sync_fallbacks",
        "grouped_failclosed",
        "grouped_plan_mismatches",
        "grouped_plan_or_slot_mismatches",
        "grouped_slot_mismatches",
        "upload_h2d_timing_errors",
    ):
        _exact(_required_int(status, name, path), 0, f"{path}.{name}")
    for name in ("cache_trim_error", "direct_last_error"):
        if _field(status, name, path) is not None:
            _fail(f"{path}.{name}", "must be null")

    direct_fallbacks = _required_int(status, "direct_fallbacks", path)
    if direct_fallbacks < 0:
        _fail(f"{path}.direct_fallbacks", "must be non-negative")
    direct = _required_object(status, "cuda_direct_pread", path)
    direct_enabled = _required_bool(direct, "enabled", f"{path}.cuda_direct_pread")
    direct_reason = _field(status, "direct_last_fallback_reason", path)
    if direct_reason is not None and not isinstance(direct_reason, str):
        _fail(f"{path}.direct_last_fallback_reason", "must be null or a string")
    if direct_enabled:
        _exact(direct_fallbacks, 0, f"{path}.direct_fallbacks")
        if direct_reason is not None:
            _fail(f"{path}.direct_last_fallback_reason", "must be null")
    elif direct_fallbacks:
        if not isinstance(direct_reason, str) or not direct_reason.startswith(
            "disabled:"
        ):
            _fail(
                f"{path}.direct_last_fallback_reason",
                "disabled direct path needs a disabled:* reason",
            )
    elif direct_reason is not None and not direct_reason.startswith("disabled:"):
        _fail(
            f"{path}.direct_last_fallback_reason",
            "disabled direct path reason must start with disabled:",
        )

    fetch = _required_object(status, "fetch_v2", path)
    for name in (
        "cache_write_failures",
        "cache_write_sync_fallbacks",
        "cuda_direct_quarantines",
        "cuda_direct_read_failures",
        "grouped_eager_failures",
        "grouped_fallbacks",
        "pread_local_failures",
        "pread_retries",
        "pread_ring_failures",
        "retries",
    ):
        _exact(_required_int(fetch, name, f"{path}.fetch_v2"), 0,
               f"{path}.fetch_v2.{name}")
    _exact(
        _required_int(fetch, "cuda_direct_fallbacks", f"{path}.fetch_v2"),
        direct_fallbacks,
        f"{path}.fetch_v2.cuda_direct_fallbacks",
    )
    for forbidden in ("telemetry_error", "fetch_v2_status_error"):
        if forbidden in status:
            _fail(f"{path}.{forbidden}", "must be absent")


def _validate_common_config(config: dict, path: str) -> dict:
    config = _object(config, path)
    device = _required_string(config, "device", f"{path}.config")
    if device != "cuda" and not device.startswith("cuda:"):
        _fail(f"{path}.device", f"expected CUDA device, got {device!r}")
    expected = {
        "dtype": "torch.float32",
        "approx": False,
        "moe_backend": "cuda",
        "moe_top_k": 16,
        "base_moe_top_k": 16,
        "num_routed_experts": 896,
        "num_shared_experts": 2,
    }
    for name, wanted in expected.items():
        _exact(_field(config, name, path), wanted, f"{path}.{name}")
    spine = _required_string(config, "spine", path)
    cuda_group_size = _required_int(config, "cuda_group_size", path)
    _exact(cuda_group_size, 0, f"{path}.cuda_group_size")
    exactness = _required_object(
        config, "spec_exactness_config", path
    )
    exact_expected = {
        "schema": "deltafin.spec-exactness-config.v1",
        "device_type": "cuda",
        "spine": spine,
        "dtype": "torch.float32",
        "approx": False,
        "moe_top_k": 16,
        "num_routed_experts": 896,
        "num_shared_experts": 2,
        "cuda_group_size": cuda_group_size,
    }
    exact_path = f"{path}.spec_exactness_config"
    for name, wanted in exact_expected.items():
        _exact(_field(exactness, name, exact_path), wanted,
               f"{exact_path}.{name}")
    config_digest = _required_string(
        exactness, "model_config_sha256", exact_path
    )
    if (
        len(config_digest) != 71
        or not config_digest.startswith("sha256:")
        or any(char not in "0123456789abcdef" for char in config_digest[7:])
    ):
        _fail(f"{exact_path}.model_config_sha256",
              "must be sha256: followed by 64 lowercase hex digits")
    return exactness


def _validate_exact_config(start: dict, reference: dict) -> tuple[dict, dict]:
    path = "run_start"
    config = _required_object(start, "config", path)
    exactness = _validate_common_config(config, f"{path}.config")
    _exact(exactness, reference["exactness_config"],
           f"{path}.config.spec_exactness_config")
    return config, exactness


def _case_for_start(manifest: dict, start: dict) -> tuple[dict, dict, str]:
    reference = manifest["reference"]
    _exact(
        _required_tokens(start, "input_token_ids", "run_start"),
        reference["input_token_ids"],
        "run_start.input_token_ids",
    )
    _exact(_field(start, "chat", "run_start"), reference["chat"], "run_start.chat")
    _exact(
        _required_int(start, "max_new", "run_start"),
        len(reference["token_ids"]),
        "run_start.max_new",
    )
    config, _ = _validate_exact_config(start, reference)
    spec = _required_object(config, "spec", "run_start.config")
    _exact(_required_bool(spec, "audit", "run_start.config.spec"), True,
           "run_start.config.spec.audit")
    _exact(_field(spec, "verifier_events", "run_start.config.spec"), [],
           "run_start.config.spec.verifier_events")
    status = _required_object(spec, "oracle", "run_start.config.spec")
    case_id = _required_string(status, "case_id", "run_start.config.spec.oracle")
    matches = [case for case in manifest["cases"] if case["case_id"] == case_id]
    if len(matches) != 1:
        _fail("run_start.config.spec.oracle.case_id", f"unknown case {case_id!r}")
    return matches[0], spec, case_id


def _validate_oracle_status(
    status,
    manifest: dict,
    case: dict,
    rollback: str,
    *,
    used: bool,
    path: str,
) -> None:
    status = _object(status, path)
    expected = {
        "manifest_id": manifest["manifest_id"],
        "case_id": case["case_id"],
        "rollback": rollback,
        "verify_t": case["verify_tokens"],
        "requested_d": case["draft_count"],
        "expected_accepted_drafts": case["expected_accepted_drafts"],
        "expected_emitted_token_ids": case["expected_emitted_token_ids"],
        "expected_tail_token_ids": case["expected_tail_token_ids"],
        "expected_completion_token_ids": manifest["reference"]["token_ids"],
        "expected_completion_text": manifest["reference"]["text"],
        "input_sha256": manifest["reference"]["input_sha256"],
        "exactness_config_sha256": manifest["reference"][
            "exactness_config_sha256"
        ],
        "used": used,
    }
    for name, wanted in expected.items():
        _exact(_field(status, name, path), wanted, f"{path}.{name}")


def _validate_verifier(
    evidence: dict,
    outer: dict,
    manifest: dict,
    case: dict,
    rollback: str,
    path: str,
) -> tuple[bool, bool]:
    evidence = _object(evidence, path)
    expected = {
        "source": "oracle",
        "requested_d": case["draft_count"],
        "actual_d": case["draft_count"],
        "actual_verify_t": case["verify_tokens"],
        "pending_token_id": case["pending_token_id"],
        "draft_token_ids": case["draft_token_ids"],
        "draft_sha256": "sha256:" + hashlib.sha256(
            json.dumps(case["draft_token_ids"], separators=(",", ":")).encode("ascii")
        ).hexdigest(),
        "accepted_drafts": case["expected_accepted_drafts"],
        "committed_accepted_drafts": case["expected_accepted_drafts"],
        "keep": len(case["expected_emitted_token_ids"]),
        "emitted_token_ids": case["expected_emitted_token_ids"],
        "committed_emitted_token_ids": case["expected_emitted_token_ids"],
        "rollback_mode": rollback,
        "rollback_executed": (
            "none" if case["mismatch_index"] is None else rollback
        ),
        "capture_required": rollback == "replay",
        "audit_enabled": True,
        "tail_continuation": False,
    }
    for name, wanted in expected.items():
        _exact(_field(evidence, name, path), wanted, f"{path}.{name}")
    target_argmax = _required_tokens(evidence, "target_argmax_ids", path)
    _exact(len(target_argmax), case["verify_tokens"],
           f"{path}.target_argmax_ids.length")
    decision_count = len(case["expected_emitted_token_ids"])
    _exact(
        target_argmax[:decision_count],
        case["expected_emitted_token_ids"],
        f"{path}.target_argmax_ids.decision_prefix",
    )
    evidence_step = _required_int(evidence, "step", path)
    outer_path = path.removesuffix(".speculation")
    _exact(
        evidence_step,
        _required_int(outer, "step", outer_path),
        f"{path}.step",
    )
    _validate_oracle_status(
        _field(evidence, "oracle", path),
        manifest,
        case,
        rollback,
        used=True,
        path=f"{path}.oracle",
    )
    capture = _required_object(evidence, "capture", path)
    if rollback == "replay":
        _exact(_required_bool(capture, "complete", f"{path}.capture"), True,
               f"{path}.capture.complete")
    else:
        _exact(_required_bool(capture, "required", f"{path}.capture"), False,
               f"{path}.capture.required")
        _required_string(capture, "reason", f"{path}.capture")
    cache_before = _required_object(evidence, "cache_before", path)
    cache_after = _required_object(evidence, "cache_after", path)
    for name, cache in (("cache_before", cache_before), ("cache_after", cache_after)):
        _exact(_required_bool(cache, "complete", f"{path}.{name}"), True,
               f"{path}.{name}.complete")
    return True, True


def _validate_tail(
    evidence: dict,
    outer: dict,
    manifest: dict,
    case: dict,
    rollback: str,
    path: str,
    *,
    expected_pending: int,
) -> int:
    expected = {
        "source": "oracle-tail",
        "requested_d": 0,
        "actual_d": 0,
        "actual_verify_t": 1,
        "draft_token_ids": [],
        "accepted_drafts": 0,
        "committed_accepted_drafts": 0,
        "keep": 1,
        "rollback_mode": rollback,
        "rollback_executed": "none",
        "capture_required": False,
        "tail_continuation": True,
    }
    for name, wanted in expected.items():
        _exact(_field(evidence, name, path), wanted, f"{path}.{name}")
    step = _required_int(evidence, "step", path)
    _exact(_required_int(outer, "step", path.removesuffix(".speculation")), step,
           f"{path}.step")
    _exact(
        _required_int(evidence, "pending_token_id", path),
        expected_pending,
        f"{path}.pending_token_id",
    )
    emitted = _required_tokens(evidence, "emitted_token_ids", path)
    _exact(len(emitted), 1, f"{path}.emitted_token_ids.length")
    _exact(_required_tokens(evidence, "target_argmax_ids", path), emitted,
           f"{path}.target_argmax_ids")
    _exact(_required_tokens(evidence, "committed_emitted_token_ids", path), emitted,
           f"{path}.committed_emitted_token_ids")
    _exact(_required_tokens(outer, "emitted_token_ids", path.removesuffix(".speculation")),
           emitted, f"{path}.outer_emitted_token_ids")
    _required_tokens(outer, "cumulative_token_ids", path.removesuffix(".speculation"))
    _validate_oracle_status(
        _field(evidence, "oracle", path), manifest, case, rollback, used=True,
        path=f"{path}.oracle",
    )
    return emitted[0]


def aggregate_case(manifest: dict, events) -> dict:
    """Build one strict ``RESULTS_SCHEMA`` case from one run event stream."""
    oracle.validate_manifest(manifest)
    reference = manifest["reference"]
    for name in ("input_token_ids", "chat", "exactness_config",
                 "input_sha256", "exactness_config_sha256"):
        if name not in reference:
            _fail("manifest.reference", f"missing field {name!r}")
    rows = _normalise_events(events)
    if any(row["event"] in {"run_error", "run_interrupted"} for row in rows):
        _fail("events", "contains failed or interrupted run evidence")
    start_index, start = _single_event(rows, "run_start")
    prefill_index, prefill = _single_event(rows, "prefill_done")
    end_index, end = _single_event(rows, "run_end")
    if not start_index < prefill_index < end_index:
        _fail("events", "run_start, prefill_done, run_end order invalid")
    if end_index != len(rows) - 1:
        _fail("events", "run_end must be final event")
    case, start_spec, case_id = _case_for_start(manifest, start)
    rollback = _required_string(start_spec, "rollback", "run_start.config.spec")
    if rollback not in {"replay", "rerun"}:
        _fail("run_start.config.spec.rollback", "must be replay or rerun")
    _exact(_required_int(start_spec, "depth", "run_start.config.spec"),
           case["draft_count"], "run_start.config.spec.depth")
    _validate_oracle_status(
        _field(start_spec, "oracle", "run_start.config.spec"), manifest, case,
        rollback, used=False, path="run_start.config.spec.oracle",
    )
    _exact(
        _required_tokens(prefill, "emitted_token_ids", "prefill_done"),
        [case["pending_token_id"]],
        "prefill_done.emitted_token_ids",
    )
    _validate_cuda(_field(prefill, "cuda_moe", "prefill_done"),
                   "prefill_done.cuda_moe")

    decode = [(index, row) for index, row in enumerate(rows)
              if row["event"] == "decode_step"]
    if not decode:
        _fail("events", "missing decode_step events")
    verifier_rows = []
    tail_rows = []
    expected_step = 1
    for index, row in decode:
        path = f"events.{index}"
        if index <= prefill_index or index >= end_index:
            _fail(path, "decode_step must be between prefill_done and run_end")
        _exact(_required_int(row, "step", path), expected_step, f"{path}.step")
        expected_step += 1
        _validate_cuda(_field(row, "cuda_moe", path), f"{path}.cuda_moe")
        evidence = _required_object(row, "speculation", path)
        source = _required_string(evidence, "source", f"{path}.speculation")
        if source == "oracle":
            verifier_rows.append((index, row, evidence))
        elif source == "oracle-tail":
            tail_rows.append((index, row, evidence))
        else:
            _fail(f"{path}.speculation.source", f"unexpected source {source!r}")
    if len(verifier_rows) != 1:
        _fail("decode_step.speculation", f"case {case_id!r} used {len(verifier_rows)} times")
    verifier_index, verifier_outer, verifier = verifier_rows[0]
    capture_complete, cache_complete = _validate_verifier(
        verifier,
        verifier_outer,
        manifest,
        case,
        rollback,
        f"events.{verifier_index}.speculation",
    )
    _exact(
        _required_tokens(verifier_outer, "emitted_token_ids", f"events.{verifier_index}"),
        case["expected_emitted_token_ids"],
        f"events.{verifier_index}.emitted_token_ids",
    )
    cumulative = [case["pending_token_id"]]
    pending_by_index = {}
    for index, row in decode:
        pending_by_index[index] = cumulative[-1]
        outer_emitted = _required_tokens(row, "emitted_token_ids", f"events.{index}")
        cumulative.extend(outer_emitted)
        _exact(
            _required_tokens(row, "cumulative_token_ids", f"events.{index}"),
            cumulative,
            f"events.{index}.cumulative_token_ids",
        )
    if any(index < verifier_index for index, _, _ in tail_rows):
        _fail("decode_step.speculation", "oracle-tail precedes oracle verifier")
    if len(tail_rows) < oracle.TAIL_TOKEN_COUNT:
        _fail("decode_step.speculation", f"needs at least {oracle.TAIL_TOKEN_COUNT} oracle-tail T=1 steps")
    observed_tail = [
        _validate_tail(evidence, row, manifest, case, rollback,
                       f"events.{index}.speculation",
                       expected_pending=pending_by_index[index])
        for index, row, evidence in tail_rows
    ]
    _exact(observed_tail[:oracle.TAIL_TOKEN_COUNT], case["expected_tail_token_ids"],
           "decode_step.speculation.oracle_tail_token_ids")

    _exact(_field(end, "status", "run_end"), "ok", "run_end.status")
    completion_ids = _required_tokens(end, "completion_token_ids", "run_end")
    completion_text = _required_string(end, "completion_text", "run_end")
    end_emitted = _required_tokens(end, "emitted_token_ids", "run_end")
    _exact(end_emitted, cumulative, "run_end.emitted_token_ids")
    _exact(completion_ids, reference["token_ids"], "run_end.completion_token_ids")
    _exact(completion_text, reference["text"], "run_end.completion_text")
    runtime = _required_object(end, "runtime", "run_end")
    _validate_cuda(
        _field(runtime, "cuda_moe", "run_end.runtime"),
        "run_end.runtime.cuda_moe",
        require_activity=True,
    )
    end_spec = _required_object(runtime, "spec", "run_end.runtime")
    _exact(_required_int(end_spec, "depth", "run_end.runtime.spec"),
           case["draft_count"], "run_end.runtime.spec.depth")
    _exact(_required_string(end_spec, "rollback", "run_end.runtime.spec"),
           rollback, "run_end.runtime.spec.rollback")
    _exact(_required_bool(end_spec, "audit", "run_end.runtime.spec"), True,
           "run_end.runtime.spec.audit")
    _validate_oracle_status(
        _field(end_spec, "oracle", "run_end.runtime.spec"), manifest, case,
        rollback, used=True, path="run_end.runtime.spec.oracle",
    )
    verifier_events = _field(end_spec, "verifier_events", "run_end.runtime.spec")
    if not isinstance(verifier_events, list):
        _fail("run_end.runtime.spec.verifier_events", "must be a list")
    if len(verifier_events) != 1:
        _fail("run_end.runtime.spec.verifier_events",
              f"case must be recorded once, got {len(verifier_events)}")
    stored = _object(verifier_events[0], "run_end.runtime.spec.verifier_events.0")
    for name in (
        "step", "source", "requested_d", "actual_d", "actual_verify_t",
        "pending_token_id", "draft_token_ids", "draft_sha256",
        "target_argmax_ids",
        "accepted_drafts", "committed_accepted_drafts", "keep",
        "emitted_token_ids", "rollback_mode", "rollback_executed",
        "capture_required", "audit_enabled", "cache_before", "cache_after",
    ):
        _exact(_field(stored, name, "run_end.runtime.spec.verifier_events.0"),
               _field(verifier, name, f"events.{verifier_index}.speculation"),
               f"run_end.runtime.spec.verifier_events.0.{name}")

    observation = {
        "case_id": case_id,
        "verify_tokens": case["verify_tokens"],
        "requested_d": case["draft_count"],
        "actual_d": case["draft_count"],
        "actual_verify_t": case["verify_tokens"],
        "pending_token_id": case["pending_token_id"],
        "draft_token_ids": list(case["draft_token_ids"]),
        "draft_sha256": verifier["draft_sha256"],
        "accepted_drafts": case["expected_accepted_drafts"],
        "keep": len(case["expected_emitted_token_ids"]),
        "emitted_token_ids": list(case["expected_emitted_token_ids"]),
        "rollback_mode": rollback,
        "rollback_executed": verifier["rollback_executed"],
        "capture_required": rollback == "replay",
        "capture_complete": capture_complete,
        "cache_complete": cache_complete,
        "case_used_count": 1,
        "tail_token_id": case["tail_assertion"]["token_id"],
        "tail_token_ids": observed_tail[:oracle.TAIL_TOKEN_COUNT],
        "completion_token_ids": completion_ids,
        "completion_text": completion_text,
    }
    results = oracle.build_results(manifest, [observation])
    comparison = oracle.compare_results(manifest, results)
    case_prefix = f"cases.{case_id}."
    case_mismatches = [m for m in comparison["mismatches"]
                       if m["path"].startswith(case_prefix)]
    if case_mismatches:
        _fail(case_prefix.rstrip("."), case_mismatches[0]["message"])
    return results


def merge_case_results(manifest: dict, single_results) -> dict:
    """Merge exactly one validated observation for every manifest case."""
    oracle.validate_manifest(manifest)
    if isinstance(single_results, (str, bytes, Path)) or not hasattr(
        single_results, "__iter__"
    ):
        _fail("results", "must be an iterable of single-case result objects")
    by_id = {}
    for index, item in enumerate(single_results):
        path = f"results.{index}"
        try:
            oracle.validate_results(item)
        except oracle.ResultError as exc:
            _fail(path, str(exc))
        _exact(item["manifest_id"], manifest["manifest_id"], f"{path}.manifest_id")
        if len(item["cases"]) != 1:
            _fail(f"{path}.cases", f"must contain exactly one case, got {len(item['cases'])}")
        observation = item["cases"][0]
        case_id = observation["case_id"]
        if case_id in by_id:
            _fail(path, f"duplicate case_id {case_id!r}")
        by_id[case_id] = observation
    expected_ids = [case["case_id"] for case in manifest["cases"]]
    missing = [case_id for case_id in expected_ids if case_id not in by_id]
    unexpected = sorted(set(by_id) - set(expected_ids))
    if missing:
        _fail("results", f"missing case IDs: {', '.join(missing)}")
    if unexpected:
        _fail("results", f"unexpected case IDs: {', '.join(unexpected)}")
    merged = oracle.build_results(
        manifest, [by_id[case_id] for case_id in expected_ids]
    )
    comparison = oracle.compare_results(manifest, merged)
    if not comparison["ok"]:
        _fail("results", comparison["mismatches"][0]["message"])
    return merged


def _validate_t1_spec(spec, path: str, *, rollback: str | None = None) -> str:
    spec = _object(spec, path)
    _exact(_required_int(spec, "depth", path), 1, f"{path}.depth")
    actual_rollback = _required_string(spec, "rollback", path)
    if actual_rollback not in {"replay", "rerun"}:
        _fail(f"{path}.rollback", "must be replay or rerun")
    if rollback is not None:
        _exact(actual_rollback, rollback, f"{path}.rollback")
    _required_bool(spec, "audit", path)
    if _field(spec, "oracle", path) is not None:
        _fail(f"{path}.oracle", "must be null for sequential T=1 reference")
    _exact(_field(spec, "verifier_events", path), [],
           f"{path}.verifier_events")
    return actual_rollback


def extract_reference(events) -> dict:
    """Extract canonical manifest input from one complete sequential T=1 run."""
    rows = _normalise_events(events)
    if any(row["event"] in {"run_error", "run_interrupted"} for row in rows):
        _fail("events", "contains failed or interrupted run evidence")
    start_index, start = _single_event(rows, "run_start")
    prefill_index, prefill = _single_event(rows, "prefill_done")
    end_index, end = _single_event(rows, "run_end")
    if not (start_index < prefill_index < end_index):
        _fail("events", "run_start, prefill_done, run_end order invalid")
    if end_index != len(rows) - 1:
        _fail("events", "run_end must be final event")

    input_ids = _required_tokens(start, "input_token_ids", "run_start")
    if not input_ids:
        _fail("run_start.input_token_ids", "must not be empty")
    chat = _required_bool(start, "chat", "run_start")
    max_new = _required_int(start, "max_new", "run_start")
    if max_new < MIN_REFERENCE_TOKENS:
        _fail("run_start.max_new",
              f"must be at least {MIN_REFERENCE_TOKENS}, got {max_new}")
    config = _required_object(start, "config", "run_start")
    exactness = _validate_common_config(config, "run_start.config")
    start_spec = _required_object(config, "spec", "run_start.config")
    rollback = _validate_t1_spec(start_spec, "run_start.config.spec")

    emitted = _required_tokens(prefill, "emitted_token_ids", "prefill_done")
    if len(emitted) != 1:
        _fail("prefill_done.emitted_token_ids",
              f"sequential T=1 needs one token, got {len(emitted)}")
    _validate_cuda(_field(prefill, "cuda_moe", "prefill_done"),
                   "prefill_done.cuda_moe")
    decode = [(index, row) for index, row in enumerate(rows)
              if row["event"] == "decode_step"]
    expected_step = 1
    for index, row in decode:
        path = f"events.{index}"
        if not prefill_index < index < end_index:
            _fail(path, "decode_step must follow prefill and precede run_end")
        _exact(_required_int(row, "step", path), expected_step,
               f"{path}.step")
        expected_step += 1
        one = _required_tokens(row, "emitted_token_ids", path)
        if len(one) != 1:
            _fail(f"{path}.emitted_token_ids",
                  f"sequential T=1 needs one token, got {len(one)}")
        emitted.extend(one)
        _exact(_required_tokens(row, "cumulative_token_ids", path), emitted,
               f"{path}.cumulative_token_ids")
        if _field(row, "speculation", path) is not None:
            _fail(f"{path}.speculation",
                  "must be null for sequential T=1 reference")
        _validate_cuda(_field(row, "cuda_moe", path), f"{path}.cuda_moe")

    _exact(_field(end, "status", "run_end"), "ok", "run_end.status")
    end_emitted = _required_tokens(end, "emitted_token_ids", "run_end")
    _exact(end_emitted, emitted, "run_end.emitted_token_ids")
    completion_ids = _required_tokens(end, "completion_token_ids", "run_end")
    expected_completion = (
        emitted[:-1] if emitted and emitted[-1] == EOS_ID else emitted
    )
    _exact(completion_ids, expected_completion, "run_end.completion_token_ids")
    if len(completion_ids) < MIN_REFERENCE_TOKENS:
        _fail("run_end.completion_token_ids",
              f"needs at least {MIN_REFERENCE_TOKENS} ordered tokens")
    completion_text = _required_string(end, "completion_text", "run_end")
    runtime = _required_object(end, "runtime", "run_end")
    _validate_cuda(
        _field(runtime, "cuda_moe", "run_end.runtime"),
        "run_end.runtime.cuda_moe",
        require_activity=True,
    )
    _validate_t1_spec(_field(runtime, "spec", "run_end.runtime"),
                      "run_end.runtime.spec", rollback=rollback)

    def digest(value) -> str:
        payload = json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return "sha256:" + hashlib.sha256(payload).hexdigest()

    return {
        "schema": REFERENCE_SCHEMA,
        "token_ids": completion_ids,
        "text": completion_text,
        "input_token_ids": input_ids,
        "input_sha256": digest(input_ids),
        "chat": chat,
        "exactness_config": dict(exactness),
        "exactness_config_sha256": digest(exactness),
    }


def read_events_jsonl(path) -> list[dict]:
    """Read strict UTF-8 JSONL without importing runner or CUDA modules."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise AggregationError(f"cannot read JSONL {path}: {exc}") from exc
    if not lines:
        raise AggregationError(f"JSONL is empty: {path}")
    events = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise AggregationError(f"{path}:{line_number}: blank JSONL record")
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AggregationError(
                f"{path}:{line_number}: invalid JSON: {exc.msg}"
            ) from exc
        if not isinstance(value, dict):
            raise AggregationError(
                f"{path}:{line_number}: event must be an object"
            )
        events.append(value)
    return events


def aggregate_case_files(manifest_path, events_path) -> dict:
    return aggregate_case(
        oracle.read_json(manifest_path), read_events_jsonl(events_path)
    )


def merge_case_result_files(manifest_path, result_paths) -> dict:
    manifest = oracle.read_json(manifest_path)
    return merge_case_results(
        manifest, [oracle.read_json(path) for path in result_paths]
    )


def extract_reference_file(events_path) -> dict:
    return extract_reference(read_events_jsonl(events_path))


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate strict exact-spec run event evidence"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    case = commands.add_parser("case", help="aggregate one case event stream")
    case.add_argument("--manifest", required=True)
    case.add_argument("--events", required=True)
    case.add_argument("--output", required=True)

    merge = commands.add_parser("merge", help="merge all 12 single-case results")
    merge.add_argument("--manifest", required=True)
    merge.add_argument("--result", action="append", required=True)
    merge.add_argument("--output", required=True)

    reference = commands.add_parser(
        "reference", help="extract canonical reference from sequential T=1 events"
    )
    reference.add_argument("--events", required=True)
    reference.add_argument("--output", required=True)
    return parser


def main(argv=None) -> int:
    args = _argument_parser().parse_args(argv)
    try:
        if args.command == "reference":
            output = extract_reference_file(args.events)
        elif args.command == "case":
            output = aggregate_case_files(args.manifest, args.events)
        else:
            output = merge_case_result_files(args.manifest, args.result)
        oracle.write_json(args.output, output)
        return 0
    except (
        AggregationError,
        oracle.ManifestError,
        oracle.ResultError,
        oracle.RuntimeCaseError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
