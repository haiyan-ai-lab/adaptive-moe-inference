#!/usr/bin/env python3
"""Build a read-only index over explicitly selected bench result evidence.

Raw ``result.json`` files remain in their original campaigns. Selection is
manifest-driven and content-addressed; this tool never copies or edits them.

Manifest schema ``deltafin.bench_campaign_selection.v1`` requires:

* ``name``, ``baseline_config``, ordered ``expected_configs``;
* ``expected_repetitions`` exactly ``[1, 2, 3]``;
* fixed completion-token/text ``oracle``;
* exact ``environment_contract`` split into ``common`` and ``per_config``;
* fixed ``selection_policy`` and complete ``candidate_campaigns`` inventory;
* one ``selections`` entry per target cell with ``result``, ``sha256``,
  source chronology metadata, ``target_config``, and ``target_repetition``;
* every unselected candidate in ``excluded_evidence`` with hash and reason.

Source repetition may differ from target repetition. This supports mapping two
recovery-campaign repetitions onto target repetitions 2 and 3 while preserving
the original source record unchanged.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
from typing import Any


MANIFEST_SCHEMA = "deltafin.bench_campaign_selection.v1"
SPINE_PRELOAD_CONFIG_DEPTHS = {
    "packed-t2-spine-preload-depth1": 1,
    "packed-t2-spine-preload-depth2": 2,
    "packed-t2-spine-preload-depth4": 4,
}
SERVICE_LIMITS_REASON = (
    "selected result.json files lack content-addressed service sidecars proving "
    "MemoryMax=96G and MemorySwapMax=0"
)
RESOURCE_VALIDATION = {
    "all_environments_match_contract": True,
    "all_oracles_and_outputs_match": True,
    "all_resource_gates_pass": None,
    "all_runs_valid": True,
    "all_source_hashes_match": True,
    "raw_results_copied": False,
    "result_json_resource_gates_pass": True,
    "service_memory_limits_reason": SERVICE_LIMITS_REASON,
    "service_memory_limits_verified": None,
}
REQUIRED_SELECTION_POLICY = {
    "chronology": ["source_mtime_ns", "source_run_number", "source_result"],
    "invalid_handling": "record-exclusion-reason",
    "name": "earliest-three-valid-per-config",
    "promotion": {
        "all_cross_product_tps_ratios_strictly_gt": 1.05,
        "candidate_min_gt_baseline_max": True,
    },
    "target_repetition_semantics": "ordinal-display-only",
    "valid_per_config": 3,
    "surplus_valid_handling": "record-reason-and-prove-after-earliest-three",
}


class EvidenceError(ValueError):
    """Manifest or selected evidence failed a fail-closed contract."""


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise EvidenceError(f"{label} must be an object")
    return value


def _load_object(path: Path, label: str) -> tuple[dict[str, Any], bytes]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise EvidenceError(f"{label} cannot be read: {exc}") from exc
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvidenceError(f"{label} is not valid JSON: {exc}") from exc
    return _object(value, label), raw


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _canonical_environment(value: Any, label: str) -> dict[str, str]:
    environment = _object(value, label)
    if not all(
        isinstance(key, str) and isinstance(item, str)
        for key, item in environment.items()
    ):
        raise EvidenceError(f"{label} must contain only string keys and values")
    return dict(sorted(environment.items()))


def _positive_metric(value: Any, field: str, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise EvidenceError(
            f"{label}: {field} must be a finite positive number, got {value!r}"
        )
    return float(value)


def _validate_run_verdict(
    result: dict[str, Any], target_config: str, label: str
) -> None:
    checks = (
        ("schema", result.get("schema"), "deltafin.benchmark.v1"),
        ("record_type", result.get("record_type"), "run"),
        ("config_name", result.get("config_name"), target_config),
        ("returncode", result.get("returncode"), 0),
        ("timed_out", result.get("timed_out"), False),
        ("valid", result.get("valid"), True),
        ("errors", result.get("errors"), []),
        ("output_match", result.get("output_match"), True),
    )
    for field, actual, expected in checks:
        if actual != expected or type(actual) is not type(expected):
            expected_words = (
                "true"
                if expected is True
                else "false"
                if expected is False
                else repr(expected)
            )
            raise EvidenceError(
                f"{label}: {field} must be {expected_words}, got {actual!r}"
            )
    repetition = result.get("repetition")
    if type(repetition) is not int or repetition <= 0:
        raise EvidenceError(f"{label}: source repetition must be a positive integer")


def _validate_source_metadata(
    selection: dict[str, Any],
    result: dict[str, Any],
    result_path: Path,
    manifest_dir: Path,
    label: str,
) -> dict[str, Any]:
    raw_run_number = result.get("run_number")
    raw_repetition = result.get("repetition")
    if type(raw_run_number) is not int or raw_run_number <= 0:
        raise EvidenceError(
            f"{label}: source metadata mismatch: raw run_number is invalid"
        )
    if type(raw_repetition) is not int or raw_repetition <= 0:
        raise EvidenceError(
            f"{label}: source metadata mismatch: raw repetition is invalid"
        )
    campaign_root = result_path.parent.parent
    campaign_relative = Path(
        os.path.relpath(campaign_root, manifest_dir.resolve())
    ).as_posix()
    rotate_block = f"{campaign_relative}#rep={raw_repetition}"
    expected = {
        "source_mtime_ns": result_path.stat().st_mtime_ns,
        "source_repetition": raw_repetition,
        "source_rotate_block": rotate_block,
        "source_run_number": raw_run_number,
    }
    for field, expected_value in expected.items():
        actual = selection.get(field)
        if actual != expected_value or type(actual) is not type(expected_value):
            raise EvidenceError(
                f"{label}: source metadata mismatch: {field} must be "
                f"{expected_value!r}, got {actual!r}"
            )
    return {
        "source_campaign": campaign_relative,
        **expected,
    }


def _validate_oracle(
    result: dict[str, Any], token_ids: list[int], completion_text: str, label: str
) -> None:
    parsed = _object(result.get("parsed"), f"{label}.parsed")
    checks = (
        (
            "expected_completion_token_ids",
            result.get("expected_completion_token_ids"),
            token_ids,
        ),
        (
            "expected_completion_text",
            result.get("expected_completion_text"),
            completion_text,
        ),
        ("parsed.completion_token_ids", parsed.get("completion_token_ids"), token_ids),
        ("parsed.completion_text", parsed.get("completion_text"), completion_text),
    )
    for field, actual, expected in checks:
        if actual != expected or type(actual) is not type(expected):
            raise EvidenceError(
                f"{label}: oracle mismatch at {field}: expected {expected!r}, got {actual!r}"
            )


def _validate_full_exact_runner(result: dict[str, Any], label: str) -> None:
    parsed = _object(result.get("parsed"), f"{label}.parsed")
    if parsed.get("runner_status") != "ok":
        raise EvidenceError(
            f"{label}: full exact runner contract failed: runner_status must be 'ok'"
        )
    config = _object(parsed.get("runner_config"), f"{label}.runner_config")
    expected = {
        "approx": False,
        "base_moe_top_k": 16,
        "device": "cuda",
        "dtype": "torch.float32",
        "moe_backend": "cuda",
        "moe_top_k": 16,
        "num_routed_experts": 896,
        "num_shared_experts": 2,
    }
    for field, expected_value in expected.items():
        actual = config.get(field)
        if actual != expected_value or type(actual) is not type(expected_value):
            raise EvidenceError(
                f"{label}: full exact runner contract failed: {field} must be "
                f"{expected_value!r}, got {actual!r}"
            )


def _validate_cuda_moe(result: dict[str, Any], label: str) -> None:
    runtime = _object(
        _at(result, "parsed", "runner_runtime"), f"{label}.runner_runtime"
    )
    cuda = _object(runtime.get("cuda_moe"), f"{label}.runner_runtime.cuda_moe")
    expected = {
        "active": True,
        "allocator_telemetry_error": None,
        "budget_ready": True,
        "capacity": 368,
        "enabled": True,
        "reason": None,
        "requested_backend": "cuda",
        "requested_capacity": 368,
        "selected_backend": "cuda",
        "sync_fallbacks": 0,
        "telemetry_error": None,
    }
    for field, expected_value in expected.items():
        actual = cuda.get(field)
        if actual != expected_value or type(actual) is not type(expected_value):
            raise EvidenceError(
                f"{label}: CUDA MoE contract failed: {field} must be "
                f"{expected_value!r}, got {actual!r}"
            )
    for field in ("calls", "routes"):
        value = cuda.get(field)
        if type(value) is not int or value <= 0:
            raise EvidenceError(
                f"{label}: CUDA MoE contract failed: {field} must be positive, "
                f"got {value!r}"
            )
    raw_counts = cuda.get("layer_counts")
    expected_layer_keys = {str(layer) for layer in range(92)}
    if not isinstance(raw_counts, dict) or set(raw_counts) != expected_layer_keys:
        raise EvidenceError(
            f"{label}: CUDA MoE contract failed: layer_counts must be exact "
            "string keys '0' through '91'"
        )
    if any(type(value) is not int or value != 4 for value in raw_counts.values()):
        raise EvidenceError(
            f"{label}: CUDA MoE contract failed: layer_counts must be 92x4"
        )


def _validate_spine_preload(
    result: dict[str, Any], target_config: str, label: str
) -> None:
    expected_depth = SPINE_PRELOAD_CONFIG_DEPTHS[target_config]
    config = _object(
        _at(result, "parsed", "runner_config"), f"{label}.runner_config"
    )
    for field, expected in (
        ("preload", True),
        ("spine_preload", True),
        ("spine_preload_depth", expected_depth),
    ):
        actual = config.get(field)
        if actual != expected or type(actual) is not type(expected):
            raise EvidenceError(
                f"{label}: spine preload contract failed: runner_config.{field} "
                f"must be {expected!r}, got {actual!r}"
            )
    status = _object(
        _at(result, "parsed", "runner_runtime", "spine_preload"),
        f"{label}.runner_runtime.spine_preload",
    )
    expected_runtime = {
        "canceled": 0,
        "depth": expected_depth,
        "enabled": True,
        "max_pending": expected_depth,
    }
    for field, expected in expected_runtime.items():
        actual = status.get(field)
        if actual != expected or type(actual) is not type(expected):
            raise EvidenceError(
                f"{label}: spine preload contract failed: {field} must be "
                f"{expected!r}, got {actual!r}"
            )
    passes = status.get("passes")
    submitted = status.get("submitted")
    completed = status.get("completed")
    if type(passes) is not int or passes <= 0:
        raise EvidenceError(
            f"{label}: spine preload contract failed: passes must be positive"
        )
    if type(submitted) is not int or submitted <= 0:
        raise EvidenceError(
            f"{label}: spine preload contract failed: submitted must be positive"
        )
    if completed != submitted or type(completed) is not int:
        raise EvidenceError(
            f"{label}: spine preload contract failed: submitted/completed differ: "
            f"{submitted!r}/{completed!r}"
        )


def _validate_runtime_io_evidence(result: dict[str, Any], label: str) -> None:
    parsed = _object(result.get("parsed"), f"{label}.parsed")
    config = _object(parsed.get("runner_config"), f"{label}.runner_config")
    if config.get("runtime_io_evidence") is not True:
        raise EvidenceError(
            f"{label}: runtime I/O contract failed: runner_config did not "
            "record runtime_io_evidence=true"
        )
    for field in ("runtime_io_start", "runtime_io_run_end", "runtime_io_run_delta"):
        if not isinstance(parsed.get(field), dict):
            raise EvidenceError(
                f"{label}: runtime I/O contract failed: {field} unavailable"
            )
    steady = parsed.get("runtime_io_steady_delta")
    if not isinstance(steady, dict):
        raise EvidenceError(
            f"{label}: runtime I/O contract failed: runtime_io_steady_delta "
            "unavailable"
        )
    for counter_name in ("read_bytes", "rchar"):
        counter = _at(steady, "process_io", "counters", counter_name)
        if not isinstance(counter, dict):
            raise EvidenceError(
                f"{label}: runtime I/O contract failed: {counter_name} counter "
                "unavailable"
            )
        if counter.get("available") is not True:
            raise EvidenceError(
                f"{label}: runtime I/O contract failed: {counter_name} not available"
            )
        if counter.get("reset_detected") is not False:
            raise EvidenceError(
                f"{label}: runtime I/O contract failed: {counter_name} reset"
            )
        delta = counter.get("delta")
        if type(delta) is not int or delta <= 0:
            raise EvidenceError(
                f"{label}: runtime I/O contract failed: {counter_name}.delta "
                f"must be positive, got {delta!r}"
            )


def _validate_packed_lm_head(result: dict[str, Any], label: str) -> None:
    config = _object(
        _at(result, "parsed", "runner_config"), f"{label}.runner_config"
    )
    if config.get("int8_lm_head_requested") is not True:
        raise EvidenceError(
            f"{label}: packed LM-head contract failed: request not recorded"
        )
    backend = _object(
        config.get("packed_q8_head_backend"),
        f"{label}.runner_config.packed_q8_head_backend",
    )
    for field, expected in (
        ("available", True),
        ("device", "cuda"),
        ("dtype", "torch.float32"),
        ("operator", "k3_cuda_int8_gemv"),
        ("provider", "deltafin_native_cuda"),
        ("symbol_present", True),
    ):
        actual = backend.get(field)
        if actual != expected or type(actual) is not type(expected):
            raise EvidenceError(
                f"{label}: packed LM-head contract failed: backend.{field} "
                f"must be {expected!r}, got {actual!r}"
            )
    canary = _object(backend.get("canary"), f"{label}.packed_head.canary")
    if canary.get("analytical_exact") is not True or canary.get("max_abs") != 0.0:
        raise EvidenceError(
            f"{label}: packed LM-head contract failed: exact canary failed"
        )

    status = _object(
        _at(result, "parsed", "runner_runtime", "int8_lm_head"),
        f"{label}.runner_runtime.int8_lm_head",
    )
    expected_runtime = {
        "active": True,
        "active_at_end": True,
        "dense_calls": 0,
        "dense_crossovers": 0,
        "dense_resident": False,
        "eligible": True,
        "explicit": True,
        "fallback_calls": 0,
        "native_symbol": "k3_cuda_int8_gemv",
        "native_telemetry_error": None,
        "native_variant": "warp1",
        "native_warps": 1,
        "provider": "deltafin_native_cuda",
        "requested": True,
        "runtime_failures": 0,
    }
    for field, expected in expected_runtime.items():
        actual = status.get(field)
        if actual != expected or type(actual) is not type(expected):
            raise EvidenceError(
                f"{label}: packed LM-head contract failed: {field} must be "
                f"{expected!r}, got {actual!r}"
            )
    for field in ("native_calls", "native_tokens", "packed_calls"):
        value = status.get(field)
        if type(value) is not int or value <= 0:
            raise EvidenceError(
                f"{label}: packed LM-head contract failed: {field} must be positive"
            )
    if status.get("native_calls") != status.get("packed_calls"):
        raise EvidenceError(
            f"{label}: packed LM-head contract failed: native/packed calls differ"
        )


def _validate_cuda_int8_dequant(result: dict[str, Any], label: str) -> None:
    config_status = _object(
        _at(result, "parsed", "runner_config", "cuda_int8_dequant"),
        f"{label}.runner_config.cuda_int8_dequant",
    )
    for field, expected in (
        ("effective_backend", "cuda"),
        ("error", None),
        ("explicit", True),
        ("fail_closed", True),
        ("failures", 0),
        ("fallback_calls", 0),
        ("last_error", None),
        ("layout_rejections", 0),
        ("mode", "on"),
        ("pack", True),
        ("requested", True),
    ):
        actual = config_status.get(field)
        if actual != expected or type(actual) is not type(expected):
            raise EvidenceError(
                f"{label}: CUDA INT8 dequant contract failed: config.{field} "
                f"must be {expected!r}, got {actual!r}"
            )

    status = _object(
        _at(result, "parsed", "runner_runtime", "cuda_int8_dequant"),
        f"{label}.runner_runtime.cuda_int8_dequant",
    )
    expected_runtime = {
        "active_at_end": True,
        "effective_backend": "cuda",
        "error": None,
        "explicit": True,
        "fail_closed": True,
        "failures": 0,
        "fallback_calls": 0,
        "last_error": None,
        "layout_rejections": 0,
        "mode": "on",
        "pack": True,
        "requested": True,
    }
    for field, expected in expected_runtime.items():
        actual = status.get(field)
        if actual != expected or type(actual) is not type(expected):
            raise EvidenceError(
                f"{label}: CUDA INT8 dequant contract failed: {field} must be "
                f"{expected!r}, got {actual!r}"
            )
    for field in (
        "attempts",
        "calls",
        "elements",
        "output_bytes",
        "quantized_bytes",
        "scale_bytes",
    ):
        value = status.get(field)
        if type(value) is not int or value <= 0:
            raise EvidenceError(
                f"{label}: CUDA INT8 dequant contract failed: {field} must be positive"
            )
    if status.get("attempts") != status.get("calls"):
        raise EvidenceError(
            f"{label}: CUDA INT8 dequant contract failed: attempts/calls differ"
        )


def _validate_exact_t2(result: dict[str, Any], label: str) -> None:
    config = _object(
        _at(result, "parsed", "runner_config", "spec"),
        f"{label}.runner_config.spec",
    )
    runtime = _object(
        _at(result, "parsed", "runner_runtime", "spec"),
        f"{label}.runner_runtime.spec",
    )
    for source_name, status in (("config", config), ("runtime", runtime)):
        for field, expected in (
            ("audit", True),
            ("depth", 1),
            ("rollback", "replay"),
        ):
            actual = status.get(field)
            if actual != expected or type(actual) is not type(expected):
                raise EvidenceError(
                    f"{label}: exact T2 contract failed: {source_name}.{field} "
                    f"must be {expected!r}, got {actual!r}"
                )

    stats = _object(runtime.get("stats"), f"{label}.runner_runtime.spec.stats")
    for field in ("passes", "drafted", "accepted", "full_accepts"):
        value = stats.get(field)
        if type(value) is not int or value <= 0:
            raise EvidenceError(
                f"{label}: exact T2 contract failed: stats.{field} must be positive"
            )
    for field in ("nodraft", "replays", "reruns"):
        value = stats.get(field)
        if type(value) is not int or value != 0:
            raise EvidenceError(
                f"{label}: exact T2 contract failed: stats.{field} must be 0, "
                f"got {value!r}"
            )
    if stats.get("accepted") > stats.get("drafted"):
        raise EvidenceError(
            f"{label}: exact T2 contract failed: accepted exceeded drafted"
        )
    events = runtime.get("verifier_events")
    if not isinstance(events, list) or not events:
        raise EvidenceError(
            f"{label}: exact T2 contract failed: verifier_events unavailable"
        )
    expected_event = {
        "actual_d": 1,
        "actual_verify_t": 2,
        "audit_enabled": True,
        "capture_required": True,
        "requested_d": 1,
        "source": "spec",
    }
    for event_index, event in enumerate(events):
        if not isinstance(event, dict):
            raise EvidenceError(
                f"{label}: exact T2 contract failed: verifier event is not an object"
            )
        for field, expected in expected_event.items():
            actual = event.get(field)
            if actual != expected or type(actual) is not type(expected):
                raise EvidenceError(
                    f"{label}: exact T2 contract failed: verifier_events[{event_index}]."
                    f"{field} must be {expected!r}, got {actual!r}"
                )


def _at(value: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _require_zero(value: Any, field: str, label: str) -> None:
    if type(value) is not int or value != 0:
        raise EvidenceError(
            f"{label}: resource gate failed: {field} must be integer 0, got {value!r}"
        )


def _validate_resource_gates(result: dict[str, Any], label: str) -> None:
    parsed = _object(result.get("parsed"), f"{label}.parsed")
    for field in ("process_vm_swap_bytes", "process_vm_swap_peak_observed_bytes"):
        _require_zero(parsed.get(field), field, label)

    for phase in ("runtime_io_start", "runtime_io_run_end"):
        cgroup = _at(parsed, phase, "cgroup_v2_memory")
        if not isinstance(cgroup, dict) or cgroup.get("available") is not True:
            raise EvidenceError(
                f"{label}: resource gate failed: {phase}.cgroup_v2_memory unavailable"
            )
        _require_zero(
            _at(cgroup, "gauges", "swap_current_bytes", "value"),
            f"{phase}.cgroup swap_current_bytes",
            label,
        )
        for event in ("oom", "oom_kill", "oom_group_kill"):
            _require_zero(
                _at(cgroup, "events", "values", event),
                f"{phase}.cgroup event {event}",
                label,
            )

    delta = _at(parsed, "runtime_io_run_delta", "cgroup_v2_memory")
    if not isinstance(delta, dict):
        raise EvidenceError(
            f"{label}: resource gate failed: runtime_io_run_delta.cgroup_v2_memory missing"
        )
    _require_zero(
        _at(delta, "gauges", "swap_current_bytes", "after"),
        "runtime delta cgroup swap_current_bytes.after",
        label,
    )
    for event in ("oom", "oom_kill", "oom_group_kill"):
        _require_zero(
            _at(delta, "events", event, "delta"),
            f"runtime delta cgroup event {event}",
            label,
        )

    before = _at(
        result, "state_before", "linux_system_memory", "values", "swap_free_bytes"
    )
    after = _at(
        result, "state_after", "linux_system_memory", "values", "swap_free_bytes"
    )
    minimum = parsed.get("system_swap_free_min_observed_bytes")
    for field, value in (
        ("state_before SwapFree", before),
        ("state_after SwapFree", after),
        ("minimum observed SwapFree", minimum),
    ):
        if type(value) is not int or value < 0:
            raise EvidenceError(
                f"{label}: resource gate failed: {field} must be a non-negative integer"
            )
    if after < before or minimum < before:
        raise EvidenceError(
            f"{label}: resource gate failed: global SwapFree declined: "
            f"before={before}, minimum={minimum}, after={after}"
        )
    swap_change = _at(
        parsed,
        "runtime_io_run_delta",
        "system_memory",
        "swap_free_bytes",
        "change",
    )
    if type(swap_change) is not int or swap_change < 0:
        raise EvidenceError(
            f"{label}: resource gate failed: runtime SwapFree change must be non-negative, "
            f"got {swap_change!r}"
        )


def _validate_selection_mapping(
    runs: list[dict[str, Any]],
    excluded_entries: list[dict[str, Any]],
    expected_configs: list[str],
) -> None:
    for config in expected_configs:
        selected = sorted(
            (run for run in runs if run["target_config"] == config),
            key=lambda run: (
                run["source_mtime_ns"],
                run["source_run_number"],
                run["source_result"],
            ),
        )
        observed_ordinals = [run["target_repetition"] for run in selected]
        if observed_ordinals != [1, 2, 3]:
            raise EvidenceError(
                f"selection chronology violation for {config!r}: earliest valid "
                f"sources map to target ordinals {observed_ordinals!r}"
            )

        later_valid = [
            entry
            for entry in excluded_entries
            if entry["source_config"] == config
            and entry["exclusion_class"] == "later-valid-surplus"
        ]
        all_valid = sorted(
            [*selected, *later_valid],
            key=lambda entry: (
                entry["source_mtime_ns"],
                entry["source_run_number"],
                entry["source_result"],
            ),
        )
        earliest_three_paths = {
            entry["source_result"] for entry in all_valid[:3]
        }
        selected_paths = {entry["source_result"] for entry in selected}
        if len(all_valid) < 3 or earliest_three_paths != selected_paths:
            raise EvidenceError(
                f"selection chronology violation for {config!r}: selected sources "
                "must be exactly earliest three valid results"
            )


def validate_selection(manifest_path: Path) -> dict[str, Any]:
    """Validate one manifest and return a source-reference-only index."""
    manifest, manifest_raw = _load_object(manifest_path, "manifest")
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise EvidenceError(
            f"manifest schema must be {MANIFEST_SCHEMA!r}, got {manifest.get('schema')!r}"
        )
    name = manifest.get("name")
    if not isinstance(name, str) or not name:
        raise EvidenceError("manifest name must be a non-empty string")

    expected_configs = manifest.get("expected_configs")
    if (
        not isinstance(expected_configs, list)
        or not expected_configs
        or not all(isinstance(item, str) and item for item in expected_configs)
        or len(set(expected_configs)) != len(expected_configs)
    ):
        raise EvidenceError("expected_configs must be a non-empty unique string list")
    if expected_configs != list(SPINE_PRELOAD_CONFIG_DEPTHS):
        raise EvidenceError(
            "expected_configs must equal exact spine preload config matrix: "
            f"{list(SPINE_PRELOAD_CONFIG_DEPTHS)!r}"
        )
    expected_repetitions = manifest.get("expected_repetitions")
    if expected_repetitions != [1, 2, 3]:
        raise EvidenceError("expected_repetitions must be exactly [1, 2, 3]")
    selection_policy = manifest.get("selection_policy")
    if selection_policy != REQUIRED_SELECTION_POLICY:
        raise EvidenceError(
            "selection_policy must equal fixed earliest-three-valid-per-config "
            f"contract: {REQUIRED_SELECTION_POLICY!r}"
        )
    baseline_config = manifest.get("baseline_config")
    if baseline_config != next(iter(SPINE_PRELOAD_CONFIG_DEPTHS)):
        raise EvidenceError(
            "baseline_config must be packed-t2-spine-preload-depth1"
        )

    oracle = _object(manifest.get("oracle"), "oracle")
    token_ids = oracle.get("completion_token_ids")
    completion_text = oracle.get("completion_text")
    if not isinstance(token_ids, list) or not all(type(item) is int for item in token_ids):
        raise EvidenceError("oracle.completion_token_ids must be an integer list")
    if not isinstance(completion_text, str):
        raise EvidenceError("oracle.completion_text must be a string")

    environment_contract = _object(
        manifest.get("environment_contract"), "environment_contract"
    )
    common_environment = _canonical_environment(
        environment_contract.get("common"), "environment_contract.common"
    )
    per_config_raw = _object(
        environment_contract.get("per_config"), "environment_contract.per_config"
    )
    if set(per_config_raw) != set(expected_configs):
        raise EvidenceError(
            "environment_contract.per_config keys must match expected_configs"
        )
    per_config = {
        config: _canonical_environment(
            per_config_raw[config], f"environment_contract.per_config.{config}"
        )
        for config in expected_configs
    }
    for config, values in per_config.items():
        overlap = set(common_environment) & set(values)
        if overlap:
            raise EvidenceError(
                f"environment contract for {config!r} overlaps common keys: "
                f"{sorted(overlap)!r}"
            )

    selections = manifest.get("selections")
    if not isinstance(selections, list):
        raise EvidenceError("selections must be a list")
    candidate_campaigns = manifest.get("candidate_campaigns")
    if (
        not isinstance(candidate_campaigns, list)
        or not candidate_campaigns
        or not all(isinstance(item, str) and item for item in candidate_campaigns)
        or len(set(candidate_campaigns)) != len(candidate_campaigns)
    ):
        raise EvidenceError(
            "candidate_campaigns must be a non-empty unique string list"
        )
    expected_cells = {
        (config, repetition)
        for config in expected_configs
        for repetition in expected_repetitions
    }
    manifest_dir = manifest_path.parent
    candidate_roots: list[Path] = []
    for position, campaign_name in enumerate(candidate_campaigns, 1):
        try:
            campaign_root = (manifest_dir / campaign_name).resolve(strict=True)
        except OSError as exc:
            raise EvidenceError(
                f"candidate campaign {position} cannot be resolved: "
                f"{campaign_name!r}: {exc}"
            ) from exc
        if not campaign_root.is_dir():
            raise EvidenceError(
                f"candidate campaign {position} is not a directory: "
                f"{campaign_name!r}"
            )
        if campaign_root in candidate_roots:
            raise EvidenceError(
                f"candidate campaign {position} resolves to a duplicate directory: "
                f"{campaign_name!r}"
            )
        candidate_roots.append(campaign_root)
    discovered_paths = {
        path.resolve(strict=True)
        for campaign_root in candidate_roots
        for path in campaign_root.glob("run-*/result.json")
    }
    if not discovered_paths:
        raise EvidenceError("candidate campaigns contain no run-*/result.json files")

    index_entries: list[dict[str, Any]] = []
    excluded_entries: list[dict[str, Any]] = []
    selected_cells: set[tuple[str, int]] = set()
    evidence_hashes: set[str] = set()
    evidence_paths: set[Path] = set()
    evidence_run_keys: set[tuple[str, int]] = set()
    selected_paths: set[Path] = set()
    variable_environment_keys = {
        key for values in per_config.values() for key in values
    }
    normalized_environment_reference: dict[str, str] | None = None

    for position, raw_selection in enumerate(selections, 1):
        selection = _object(raw_selection, f"selections[{position - 1}]")
        result_name = selection.get("result")
        expected_hash = selection.get("sha256")
        target_config = selection.get("target_config")
        target_repetition = selection.get("target_repetition")
        if not isinstance(result_name, str) or not result_name:
            raise EvidenceError(
                f"selection {position}: result must be a non-empty path string"
            )
        if not isinstance(expected_hash, str) or len(expected_hash) != 64:
            raise EvidenceError(
                f"selection {position}: sha256 must be 64 hex characters"
            )
        try:
            int(expected_hash, 16)
        except ValueError as exc:
            raise EvidenceError(f"selection {position}: sha256 is not hexadecimal") from exc
        cell = (target_config, target_repetition)
        if cell not in expected_cells:
            raise EvidenceError(f"selection {position}: unexpected target cell {cell!r}")
        if cell in selected_cells:
            raise EvidenceError(f"selection {position}: duplicate target cell {cell!r}")

        result_path = (manifest_dir / result_name).resolve(strict=True)
        if result_path in selected_paths:
            raise EvidenceError(
                f"selection {position}: duplicate source result path {result_name!r}"
            )
        result, result_raw = _load_object(result_path, f"selection {position} result")
        observed_hash = _sha256(result_raw)
        if observed_hash != expected_hash.lower():
            raise EvidenceError(
                f"selection {position}: sha256 mismatch for {result_name!r}: "
                f"expected {expected_hash.lower()}, observed {observed_hash}"
            )
        if observed_hash in evidence_hashes:
            raise EvidenceError(
                f"selection {position}: duplicate source sha256 {observed_hash}"
            )
        evidence_hashes.add(observed_hash)
        evidence_paths.add(result_path)
        source_metadata = _validate_source_metadata(
            selection,
            result,
            result_path,
            manifest_dir,
            f"selection {position}",
        )
        source_run_key = (
            source_metadata["source_campaign"],
            source_metadata["source_run_number"],
        )
        if source_run_key in evidence_run_keys:
            raise EvidenceError(
                f"selection {position}: duplicate source run_number within campaign: "
                f"{source_run_key!r}"
            )
        evidence_run_keys.add(source_run_key)
        _validate_run_verdict(result, target_config, f"selection {position}")
        _validate_oracle(
            result, token_ids, completion_text, f"selection {position}"
        )
        _validate_full_exact_runner(result, f"selection {position}")
        _validate_cuda_moe(result, f"selection {position}")
        _validate_spine_preload(
            result, target_config, f"selection {position}"
        )
        _validate_runtime_io_evidence(result, f"selection {position}")
        _validate_packed_lm_head(result, f"selection {position}")
        _validate_cuda_int8_dequant(result, f"selection {position}")
        _validate_exact_t2(result, f"selection {position}")
        _validate_resource_gates(result, f"selection {position}")
        environment = _canonical_environment(
            result.get("effective_performance_environment"),
            f"selection {position} effective_performance_environment",
        )
        declared_environment = {**common_environment, **per_config[target_config]}
        for key, expected in declared_environment.items():
            if environment.get(key) != expected:
                raise EvidenceError(
                    f"selection {position}: environment {key} expected {expected!r}, "
                    f"got {environment.get(key)!r}"
                )
        if environment != dict(sorted(declared_environment.items())):
            changed_keys = sorted(
                key
                for key in set(environment) | set(declared_environment)
                if environment.get(key) != declared_environment.get(key)
            )
            raise EvidenceError(
                f"selection {position}: environment drift outside per-config keys; "
                f"outside declared common contract: {changed_keys!r}"
            )
        parsed = _object(result.get("parsed"), f"selection {position}.parsed")
        steady_tps = _positive_metric(
            parsed.get("steady_tps"), "parsed.steady_tps", f"selection {position}"
        )
        physical_read = _positive_metric(
            parsed.get("steady_physical_read_bytes_approx_per_token"),
            "parsed.steady_physical_read_bytes_approx_per_token",
            f"selection {position}",
        )
        logical_rchar = _positive_metric(
            parsed.get("steady_logical_rchar_per_token"),
            "parsed.steady_logical_rchar_per_token",
            f"selection {position}",
        )
        normalized_environment = {
            key: value
            for key, value in environment.items()
            if key not in variable_environment_keys
        }
        if normalized_environment_reference is None:
            normalized_environment_reference = normalized_environment
        elif normalized_environment != normalized_environment_reference:
            changed_keys = sorted(
                key
                for key in set(normalized_environment_reference) | set(normalized_environment)
                if normalized_environment_reference.get(key)
                != normalized_environment.get(key)
            )
            raise EvidenceError(
                f"selection {position}: environment drift outside per-config keys: "
                f"{changed_keys!r}"
            )

        selected_cells.add(cell)
        selected_paths.add(result_path)
        index_entries.append(
            {
                "target_config": target_config,
                "target_repetition": target_repetition,
                "source_result": result_name,
                "source_result_resolved": str(result_path),
                "source_sha256": observed_hash,
                "source_config": result.get("config_name"),
                **source_metadata,
                "valid": result.get("valid"),
                "output_match": result.get("output_match"),
                "steady_tps": steady_tps,
                "physical_read_bytes_approx_per_token": physical_read,
                "logical_rchar_per_token": logical_rchar,
            }
        )

    raw_excluded = manifest.get("excluded_evidence")
    if not isinstance(raw_excluded, list):
        raise EvidenceError("excluded_evidence must be a list")
    for position, raw_entry in enumerate(raw_excluded, 1):
        label = f"excluded_evidence[{position - 1}]"
        entry = _object(raw_entry, label)
        result_name = entry.get("result")
        expected_hash = entry.get("sha256")
        exclusion_class = entry.get("exclusion_class")
        exclusion_reason = entry.get("exclusion_reason")
        if not isinstance(result_name, str) or not result_name:
            raise EvidenceError(f"{label}: result must be a non-empty path string")
        if not isinstance(exclusion_reason, str) or not exclusion_reason.strip():
            raise EvidenceError(
                f"{label}: exclusion_reason must be a non-empty string"
            )
        if exclusion_class not in ("invalid", "later-valid-surplus"):
            raise EvidenceError(
                f"{label}: exclusion_class must be 'invalid' or "
                "'later-valid-surplus'"
            )
        if not isinstance(expected_hash, str) or len(expected_hash) != 64:
            raise EvidenceError(f"{label}: sha256 must be 64 hex characters")
        try:
            int(expected_hash, 16)
        except ValueError as exc:
            raise EvidenceError(f"{label}: sha256 is not hexadecimal") from exc

        result_path = (manifest_dir / result_name).resolve(strict=True)
        if result_path in evidence_paths:
            raise EvidenceError(
                f"{label}: duplicate source result path {result_name!r}"
            )
        result, result_raw = _load_object(result_path, f"{label} result")
        observed_hash = _sha256(result_raw)
        if observed_hash != expected_hash.lower():
            raise EvidenceError(
                f"{label}: sha256 mismatch for {result_name!r}: expected "
                f"{expected_hash.lower()}, observed {observed_hash}"
            )
        if observed_hash in evidence_hashes:
            raise EvidenceError(f"{label}: duplicate source sha256 {observed_hash}")
        evidence_hashes.add(observed_hash)
        evidence_paths.add(result_path)

        source_metadata = _validate_source_metadata(
            entry, result, result_path, manifest_dir, label
        )
        source_run_key = (
            source_metadata["source_campaign"],
            source_metadata["source_run_number"],
        )
        if source_run_key in evidence_run_keys:
            raise EvidenceError(
                f"{label}: duplicate source run_number within campaign: "
                f"{source_run_key!r}"
            )
        evidence_run_keys.add(source_run_key)

        source_config = result.get("config_name")
        if source_config not in expected_configs:
            raise EvidenceError(
                f"{label}: source config must be one of {expected_configs!r}, "
                f"got {source_config!r}"
            )
        raw_verdict_checks = (
            (result.get("schema"), "deltafin.benchmark.v1"),
            (result.get("record_type"), "run"),
            (result.get("returncode"), 0),
            (result.get("timed_out"), False),
            (result.get("valid"), True),
            (result.get("errors"), []),
            (result.get("output_match"), True),
        )
        raw_verdict_invalid = any(
            actual != expected or type(actual) is not type(expected)
            for actual, expected in raw_verdict_checks
        )
        if exclusion_class == "invalid":
            if not raw_verdict_invalid:
                raise EvidenceError(
                    f"{label}: excluded evidence must be invalid in raw result verdict"
                )
        else:
            if raw_verdict_invalid:
                raise EvidenceError(
                    f"{label}: later-valid-surplus must have a valid raw verdict"
                )
            _validate_run_verdict(result, source_config, label)
            _validate_oracle(result, token_ids, completion_text, label)
            _validate_full_exact_runner(result, label)
            _validate_cuda_moe(result, label)
            _validate_spine_preload(result, source_config, label)
            _validate_runtime_io_evidence(result, label)
            _validate_packed_lm_head(result, label)
            _validate_cuda_int8_dequant(result, label)
            _validate_exact_t2(result, label)
            _validate_resource_gates(result, label)
            surplus_environment = _canonical_environment(
                result.get("effective_performance_environment"),
                f"{label} effective_performance_environment",
            )
            declared_environment = {
                **common_environment,
                **per_config[source_config],
            }
            if surplus_environment != dict(sorted(declared_environment.items())):
                changed_keys = sorted(
                    key
                    for key in set(surplus_environment) | set(declared_environment)
                    if surplus_environment.get(key) != declared_environment.get(key)
                )
                raise EvidenceError(
                    f"{label}: later-valid-surplus environment drift: "
                    f"{changed_keys!r}"
                )
            surplus_parsed = _object(result.get("parsed"), f"{label}.parsed")
            _positive_metric(
                surplus_parsed.get("steady_tps"),
                "parsed.steady_tps",
                label,
            )
            _positive_metric(
                surplus_parsed.get(
                    "steady_physical_read_bytes_approx_per_token"
                ),
                "parsed.steady_physical_read_bytes_approx_per_token",
                label,
            )
            _positive_metric(
                surplus_parsed.get("steady_logical_rchar_per_token"),
                "parsed.steady_logical_rchar_per_token",
                label,
            )
        excluded_entries.append(
            {
                "source_result": result_name,
                "source_result_resolved": str(result_path),
                "source_sha256": observed_hash,
                "source_config": source_config,
                **source_metadata,
                "valid": result.get("valid"),
                "output_match": result.get("output_match"),
                "returncode": result.get("returncode"),
                "timed_out": result.get("timed_out"),
                "errors": result.get("errors"),
                "exclusion_class": exclusion_class,
                "exclusion_reason": exclusion_reason.strip(),
            }
        )

    if selected_cells != expected_cells:
        missing = sorted(expected_cells - selected_cells)
        raise EvidenceError(f"selection matrix incomplete; missing cells: {missing!r}")
    if len(index_entries) != len(expected_cells):
        raise EvidenceError("selection count does not match complete matrix")
    if len(selected_paths) != len(index_entries):
        raise EvidenceError("one source result path was selected more than once")
    _validate_selection_mapping(index_entries, excluded_entries, expected_configs)

    if evidence_paths != discovered_paths:
        missing_paths = sorted(
            Path(os.path.relpath(path, manifest_dir.resolve())).as_posix()
            for path in discovered_paths - evidence_paths
        )
        unexpected_paths = sorted(
            Path(os.path.relpath(path, manifest_dir.resolve())).as_posix()
            for path in evidence_paths - discovered_paths
        )
        raise EvidenceError(
            "candidate inventory mismatch: every discovered result must be "
            "selected or excluded; "
            f"unreferenced={missing_paths!r}, outside_candidates={unexpected_paths!r}"
        )

    index_entries.sort(
        key=lambda item: (
            expected_configs.index(item["target_config"]),
            item["target_repetition"],
        )
    )
    index = {
        "schema": "deltafin.bench_campaign_combined_index.v1",
        "status": "valid",
        "name": name,
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": _sha256(manifest_raw),
        "selected_runs": len(index_entries),
        "baseline_config": baseline_config,
        "configs": expected_configs,
        "repetitions": expected_repetitions,
        "oracle": oracle,
        "environment_contract": environment_contract,
        "candidate_campaigns": candidate_campaigns,
        "excluded_evidence": excluded_entries,
        "selection_policy": selection_policy,
        "resource_validation": dict(RESOURCE_VALIDATION),
        "runs": index_entries,
    }
    # Dry-run gets same final race check as materialization: manifest, every
    # selected/excluded source, source mtimes, and candidate inventory.
    _recheck_evidence(index, "at end of validation")
    return index


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _ratio_distribution(values: list[float]) -> dict[str, float | int]:
    return {
        "count": len(values),
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def _paired_analysis(index: dict[str, Any]) -> dict[str, Any]:
    baseline_name = index["baseline_config"]
    by_cell = {
        (run["target_config"], run["target_repetition"]): run
        for run in index["runs"]
    }
    comparisons: dict[str, Any] = {}
    for candidate in index["configs"]:
        if candidate == baseline_name:
            continue
        pairs = []
        tps_ratios = []
        read_ratios = []
        for repetition in index["repetitions"]:
            baseline = by_cell[(baseline_name, repetition)]
            candidate_run = by_cell[(candidate, repetition)]
            tps_ratio = candidate_run["steady_tps"] / baseline["steady_tps"]
            read_ratio = (
                candidate_run["physical_read_bytes_approx_per_token"]
                / baseline["physical_read_bytes_approx_per_token"]
            )
            tps_ratios.append(tps_ratio)
            read_ratios.append(read_ratio)
            pairs.append(
                {
                    "target_repetition": repetition,
                    "baseline_source_result": baseline["source_result"],
                    "candidate_source_result": candidate_run["source_result"],
                    "baseline_steady_tps": baseline["steady_tps"],
                    "candidate_steady_tps": candidate_run["steady_tps"],
                    "tps_ratio": tps_ratio,
                    "baseline_physical_read_bytes_approx_per_token": baseline[
                        "physical_read_bytes_approx_per_token"
                    ],
                    "candidate_physical_read_bytes_approx_per_token": candidate_run[
                        "physical_read_bytes_approx_per_token"
                    ],
                    "physical_read_ratio": read_ratio,
                }
            )
        baseline_tps = [
            by_cell[(baseline_name, repetition)]["steady_tps"]
            for repetition in index["repetitions"]
        ]
        candidate_tps = [
            by_cell[(candidate, repetition)]["steady_tps"]
            for repetition in index["repetitions"]
        ]
        cross_product_tps_ratios = [
            candidate_value / baseline_value
            for candidate_value in candidate_tps
            for baseline_value in baseline_tps
        ]
        candidate_min_gt_baseline_max = min(candidate_tps) > max(baseline_tps)
        all_cross_product_ratios_pass = all(
            value > 1.05 for value in cross_product_tps_ratios
        )
        comparisons[candidate] = {
            "pairs": pairs,
            "tps_ratio": _ratio_distribution(tps_ratios),
            "physical_read_ratio": _ratio_distribution(read_ratios),
            "all_tps_pairs_beneficial": all(value > 1.0 for value in tps_ratios),
            "three_tps_pairs_same_direction": (
                all(value > 1.0 for value in tps_ratios)
                or all(value < 1.0 for value in tps_ratios)
            ),
            "all_tps_pairs_gain_ge_5_percent": all(
                value >= 1.05 for value in tps_ratios
            ),
            "paired_median_tps_gain_ge_5_percent": (
                statistics.median(tps_ratios) >= 1.05
            ),
            "all_physical_read_pairs_lower": all(value < 1.0 for value in read_ratios),
            "formal_promotion": {
                "candidate_min_steady_tps": min(candidate_tps),
                "baseline_max_steady_tps": max(baseline_tps),
                "candidate_min_gt_baseline_max": candidate_min_gt_baseline_max,
                "cross_product_tps_ratio": _ratio_distribution(
                    cross_product_tps_ratios
                ),
                "all_cross_product_tps_ratios_strictly_gt_1_05": (
                    all_cross_product_ratios_pass
                ),
                "pass": (
                    candidate_min_gt_baseline_max
                    and all_cross_product_ratios_pass
                ),
            },
        }
    return {
        "baseline_config": baseline_name,
        "pairing_key": "target_repetition",
        "pairing_semantics": "descriptive-ordinal-not-statistical-pair",
        "comparisons": comparisons,
    }


def _recheck_evidence(index: dict[str, Any], phase: str) -> None:
    manifest = Path(index["manifest"])
    try:
        manifest_raw = manifest.read_bytes()
    except OSError as exc:
        raise EvidenceError(
            f"manifest changed or disappeared {phase}: {manifest}: {exc}"
        ) from exc
    observed_manifest_hash = _sha256(manifest_raw)
    if observed_manifest_hash != index["manifest_sha256"]:
        raise EvidenceError(
            f"manifest changed {phase}: {manifest}: expected "
            f"{index['manifest_sha256']}, observed {observed_manifest_hash}"
        )

    for entry in [*index["runs"], *index["excluded_evidence"]]:
        path = Path(entry["source_result_resolved"])
        try:
            stat_before = path.stat()
            raw = path.read_bytes()
            stat_after = path.stat()
        except OSError as exc:
            raise EvidenceError(
                f"source changed or disappeared {phase}: {path}: {exc}"
            ) from exc
        expected_mtime_ns = entry["source_mtime_ns"]
        if (
            stat_before.st_mtime_ns != expected_mtime_ns
            or stat_after.st_mtime_ns != expected_mtime_ns
        ):
            raise EvidenceError(
                f"source changed {phase}: {path}: expected mtime_ns "
                f"{expected_mtime_ns}, observed "
                f"{stat_before.st_mtime_ns}/{stat_after.st_mtime_ns}"
            )
        observed_hash = _sha256(raw)
        if observed_hash != entry["source_sha256"]:
            raise EvidenceError(
                f"source changed {phase}: {path}: expected "
                f"{entry['source_sha256']}, observed {observed_hash}"
            )

    manifest_dir = manifest.parent
    referenced_paths = {
        Path(entry["source_result_resolved"])
        for entry in [*index["runs"], *index["excluded_evidence"]]
    }
    try:
        discovered_paths = {
            path.resolve(strict=True)
            for campaign_name in index["candidate_campaigns"]
            for path in (
                (manifest_dir / campaign_name)
                .resolve(strict=True)
                .glob("run-*/result.json")
            )
        }
    except OSError as exc:
        raise EvidenceError(f"candidate inventory changed {phase}: {exc}") from exc
    if discovered_paths != referenced_paths:
        unreferenced = sorted(
            Path(os.path.relpath(path, manifest_dir)).as_posix()
            for path in discovered_paths - referenced_paths
        )
        disappeared = sorted(
            Path(os.path.relpath(path, manifest_dir)).as_posix()
            for path in referenced_paths - discovered_paths
        )
        raise EvidenceError(
            f"candidate inventory changed {phase}: unreferenced={unreferenced!r}, "
            f"disappeared={disappeared!r}"
        )


def _materialized_files(index: dict[str, Any]) -> dict[str, bytes]:
    """Render deterministic, source-reference-only evidence products."""
    _recheck_evidence(index, "before render")

    fields = (
        "target_config",
        "target_repetition",
        "source_config",
        "source_repetition",
        "source_result",
        "source_result_resolved",
        "source_sha256",
        "valid",
        "output_match",
        "steady_tps",
        "physical_read_bytes_approx_per_token",
        "logical_rchar_per_token",
    )
    csv_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(csv_buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for run in index["runs"]:
        writer.writerow({field: run.get(field) for field in fields})

    excluded_fields = (
        "source_config",
        "source_repetition",
        "source_run_number",
        "source_rotate_block",
        "source_result",
        "source_result_resolved",
        "source_sha256",
        "valid",
        "output_match",
        "returncode",
        "timed_out",
        "errors",
        "exclusion_class",
        "exclusion_reason",
    )
    excluded_csv_buffer = io.StringIO(newline="")
    excluded_writer = csv.DictWriter(
        excluded_csv_buffer, fieldnames=excluded_fields, lineterminator="\n"
    )
    excluded_writer.writeheader()
    for entry in index["excluded_evidence"]:
        row = {field: entry.get(field) for field in excluded_fields}
        row["errors"] = json.dumps(row["errors"], sort_keys=True)
        excluded_writer.writerow(row)

    counts = {
        config: sum(run["target_config"] == config for run in index["runs"])
        for config in index["configs"]
    }
    paired_analysis = _paired_analysis(index)
    paired_fields = (
        "candidate_config",
        "target_repetition",
        "baseline_source_result",
        "candidate_source_result",
        "baseline_steady_tps",
        "candidate_steady_tps",
        "tps_ratio",
        "baseline_physical_read_bytes_approx_per_token",
        "candidate_physical_read_bytes_approx_per_token",
        "physical_read_ratio",
        "paired_tps_ratio_min",
        "paired_tps_ratio_max",
        "three_tps_pairs_same_direction",
        "all_tps_pairs_gain_ge_5_percent",
        "paired_median_tps_gain_ge_5_percent",
        "cross_product_tps_ratio_min",
        "cross_product_tps_ratio_max",
        "formal_promotion_pass",
    )
    paired_csv_buffer = io.StringIO(newline="")
    paired_writer = csv.DictWriter(
        paired_csv_buffer, fieldnames=paired_fields, lineterminator="\n"
    )
    paired_writer.writeheader()
    for candidate, comparison in paired_analysis["comparisons"].items():
        for pair in comparison["pairs"]:
            promotion = comparison["formal_promotion"]
            paired_writer.writerow(
                {
                    "candidate_config": candidate,
                    **pair,
                    "paired_tps_ratio_min": comparison["tps_ratio"]["min"],
                    "paired_tps_ratio_max": comparison["tps_ratio"]["max"],
                    "three_tps_pairs_same_direction": comparison[
                        "three_tps_pairs_same_direction"
                    ],
                    "all_tps_pairs_gain_ge_5_percent": comparison[
                        "all_tps_pairs_gain_ge_5_percent"
                    ],
                    "paired_median_tps_gain_ge_5_percent": comparison[
                        "paired_median_tps_gain_ge_5_percent"
                    ],
                    "cross_product_tps_ratio_min": promotion[
                        "cross_product_tps_ratio"
                    ]["min"],
                    "cross_product_tps_ratio_max": promotion[
                        "cross_product_tps_ratio"
                    ]["max"],
                    "formal_promotion_pass": promotion["pass"],
                }
            )

    summary = {
        "schema": "deltafin.bench_campaign_combined_summary.v1",
        "status": "valid",
        "name": index["name"],
        "manifest": index["manifest"],
        "manifest_sha256": index["manifest_sha256"],
        "selected_runs": index["selected_runs"],
        "configs": index["configs"],
        "repetitions": index["repetitions"],
        "runs_per_config": counts,
        "paired_analysis": paired_analysis,
        "candidate_campaigns": index["candidate_campaigns"],
        "excluded_evidence": index["excluded_evidence"],
        "selection_policy": index["selection_policy"],
        "oracle": index["oracle"],
        "environment_contract": index["environment_contract"],
        "validation": index["resource_validation"],
    }
    markdown = [
        f"# Combined campaign evidence: {index['name']}",
        "",
        f"- Selected runs: {index['selected_runs']}",
        f"- Repetitions: {', '.join(map(str, index['repetitions']))}",
        "- Raw result files: referenced in place; not copied or modified",
        "- MemoryMax=96G / MemorySwapMax=0: UNVERIFIED (no hashed service sidecars)",
        f"- Manifest SHA-256: `{index['manifest_sha256']}`",
        f"- Excluded candidate runs: {len(index['excluded_evidence'])}",
        "",
        "| Config | Runs |",
        "|---|---:|",
    ]
    markdown.extend(
        f"| `{config}` | {counts[config]} |" for config in index["configs"]
    )
    markdown.extend(
        [
            "",
            "## Selection policy",
            "",
            "Earliest three valid results per config, ordered by source mtime, "
            "source run number, then source path. Target repetitions are display "
            "ordinals only.",
            "",
            "## Excluded evidence",
            "",
            "| Source | Config | Class | Reason |",
            "|---|---|---|---|",
        ]
    )
    for entry in index["excluded_evidence"]:
        reason = entry["exclusion_reason"].replace("|", "\\|")
        markdown.append(
            f"| `{entry['source_result']}` | `{entry['source_config']}` | "
            f"`{entry['exclusion_class']}` | {reason} |"
        )
    markdown.extend(
        [
            "",
            "## Paired analysis",
            "",
            f"Baseline: `{index['baseline_config']}`. Pairing key: target repetition.",
            "Ordinal pairs are descriptive only; formal promotion uses all nine "
            "candidate-by-baseline cross-products.",
            "",
            "| Candidate | Median TPS ratio | Median physical-read ratio |",
            "|---|---:|---:|",
        ]
    )
    for candidate, comparison in paired_analysis["comparisons"].items():
        markdown.append(
            f"| `{candidate}` | {comparison['tps_ratio']['median']:.9f} | "
            f"{comparison['physical_read_ratio']['median']:.9f} |"
        )
    for candidate, comparison in paired_analysis["comparisons"].items():
        promotion = comparison["formal_promotion"]
        markdown.extend(
            [
                "",
                f"### `{candidate}`",
                "",
                "| Ordinal | Baseline TPS | Candidate TPS | TPS ratio | "
                "Physical-read ratio |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        for pair in comparison["pairs"]:
            markdown.append(
                f"| {pair['target_repetition']} | "
                f"{pair['baseline_steady_tps']:.9f} | "
                f"{pair['candidate_steady_tps']:.9f} | "
                f"{pair['tps_ratio']:.9f} | "
                f"{pair['physical_read_ratio']:.9f} |"
            )
        markdown.extend(
            [
                "",
                f"- Paired TPS ratio min/max: "
                f"{comparison['tps_ratio']['min']:.9f} / "
                f"{comparison['tps_ratio']['max']:.9f}",
                f"- Paired physical-read ratio min/max: "
                f"{comparison['physical_read_ratio']['min']:.9f} / "
                f"{comparison['physical_read_ratio']['max']:.9f}",
                "- Three paired TPS results same direction: "
                f"{'PASS' if comparison['three_tps_pairs_same_direction'] else 'FAIL'}",
                "- All paired TPS gains >=5%: "
                f"{'PASS' if comparison['all_tps_pairs_gain_ge_5_percent'] else 'FAIL'}",
                "- Paired median TPS gain >=5%: "
                f"{'PASS' if comparison['paired_median_tps_gain_ge_5_percent'] else 'FAIL'}",
                "- Cross-product TPS ratio min/max: "
                f"{promotion['cross_product_tps_ratio']['min']:.9f} / "
                f"{promotion['cross_product_tps_ratio']['max']:.9f}",
                "- Formal promotion: "
                f"{'PASS' if promotion['pass'] else 'FAIL'}",
            ]
        )
    markdown.append("")

    return {
        "combined-index.json": _json_bytes(index),
        "excluded-runs.csv": excluded_csv_buffer.getvalue().encode("utf-8"),
        "paired-ratios.csv": paired_csv_buffer.getvalue().encode("utf-8"),
        "runs.csv": csv_buffer.getvalue().encode("utf-8"),
        "summary.json": _json_bytes(summary),
        "SUMMARY.md": "\n".join(markdown).encode("utf-8"),
    }


def materialize(index: dict[str, Any], output_dir: Path) -> None:
    """Atomically publish a fresh directory after final evidence revalidation."""
    if output_dir.exists():
        raise EvidenceError(f"output directory already exists: {output_dir}")
    files = _materialized_files(index)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir: Path | None = None
    try:
        temp_dir = Path(
            tempfile.mkdtemp(
                prefix=f".{output_dir.name}.tmp-", dir=str(output_dir.parent)
            )
        )
        for name, content in files.items():
            with (temp_dir / name).open("xb") as stream:
                stream.write(content)
        _recheck_evidence(index, "before atomic publish")
        if output_dir.exists():
            raise EvidenceError(f"output directory already exists: {output_dir}")
        os.rename(temp_dir, output_dir)
        temp_dir = None
    finally:
        if temp_dir is not None and temp_dir.exists():
            shutil.rmtree(temp_dir)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        index = validate_selection(args.manifest)
        if not args.dry_run:
            materialize(index, args.output_dir)
    except (EvidenceError, OSError) as exc:
        print(f"evidence selection rejected: {exc}", file=sys.stderr)
        return 2
    public_status = {
        key: index[key]
        for key in ("status", "name", "selected_runs", "configs", "repetitions")
    }
    public_status.update(
        {
            key: index["resource_validation"][key]
            for key in (
                "all_resource_gates_pass",
                "service_memory_limits_reason",
                "service_memory_limits_verified",
            )
        }
    )
    print(json.dumps(public_status, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
