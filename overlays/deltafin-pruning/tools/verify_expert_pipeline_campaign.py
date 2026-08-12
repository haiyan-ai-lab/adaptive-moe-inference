#!/usr/bin/env python3
"""Fail-closed verifier for exact expert execution-bundle fair evidence."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import shlex
import sys


SCHEMA = "deltafin.expert-pipeline-verification.v3"
GUARD_SCHEMA = "deltafin.guarded-model-preexec.v2"
MATRIX = {
    "pipeline-a-g0-r0": (0, False),
    "pipeline-b-g4-r0": (4, False),
    "pipeline-c-g8-r0": (8, False),
    "pipeline-d-g0-r1": (0, True),
    "pipeline-e-g4-r1": (4, True),
    "pipeline-f-g8-r1": (8, True),
}
REPETITIONS = 3
MIN_GROUPED_T1_COVERAGE = 0.95
MEMORY_MAX_BYTES = 96 * 1024**3
MINIMUM_MEM_AVAILABLE_BYTES = 64 * 1024**3
EXPECTED_TOKEN_IDS = [
    17374, 13, 646, 606, 142957, 37092, 387, 7081, 306,
    17374, 13, 646, 14715, 91527, 16575, 387, 1280,
]
EXPECTED_TEXT = (
    " Paris. The Eiffel Tower is located in Paris. The Louvre Museum is also"
)
COMMON_ENV = {
    "K3_DEV": "cuda", "K3_SPINE": "int8", "K3_DTYPE": "fp32",
    "K3_APPROX": "0", "K3_MOE_TOP_K": "16",
    "K3_REQUIRE_EXACT_FULL_MOE": "1", "K3_REQUIRE_RUNTIME_IO": "1",
    "K3_REQUIRE_MIN_MEM_AVAILABLE_GIB": "64",
    "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH": "1", "K3_FAST_MOE": "1",
    "K3_FETCH": "v2", "K3_EXPERT_READ": "pread", "K3_PREAD_NOCACHE": "0",
    "K3_PREAD_WORKERS": "8", "K3_PREAD_MAX_FREE": "40", "K3_PREAD_DEPTH": "2",
    "K3_PRELOAD": "1", "K3_PREFETCH": "1", "K3_EXPERT_PREFETCH": "0",
    "K3_PILOT": "0", "K3_SPEC": "1", "K3_SPEC_DEPTH": "1",
    "K3_SPEC_ROLLBACK": "replay", "K3_SPEC_AUDIT": "1",
    "K3_REQUIRE_SPEC_PASSES": "1", "K3_REQUIRE_SPEC_DRAFTED": "1",
    "K3_REQUIRE_SPEC_ACCEPTED": "1", "K3_REQUIRE_SPEC_FULL_ACCEPTS": "1",
    "K3_UAG_DRAFT": "off", "K3_TEMPLATES": "1", "K3_TRACE": "off",
    "K3_PROFILE": "0", "K3_INT8_KDA_QKV": "0", "K3_MLA_QUERY_ALIAS": "0",
    "K3_CUDA_INT8_DEQUANT": "on", "K3_MOE": "cuda",
    "K3_CUDA_EXPERT_CACHE_LAYERS": "92",
    "K3_CUDA_EXPERT_CACHE_RESERVE": "2GiB", "K3_CUDA_EXPERT_CACHE": "0",
    "K3_CUDA_CACHE_TRIM": "1", "K3_CUDA_T1_FAST": "1",
    "K3_CUDA_T1_RECORD_ONCE": "0", "K3_CUDA_T1_SCRATCH": "0",
    "K3_CUDA_DIRECT_PREAD": "0", "K3_CUDA_UPLOAD_PROFILE": "0",
    "K3_CUDA_STAGE_SLOTS": "1", "K3_CUDA_UPLOAD_STREAM": "0",
    "K3_COMPILE": "0", "K3_SHORTCONV": "auto",
    "K3_SHORTCONV_AUTO_MAX_T": "1", "K3_INT8_LM_HEAD": "1",
    "K3_NATIVE_INT8": "on", "K3_INT8_LM_HEAD_MAX_T": "1",
    "K3_CUDA_INT8_GEMV_WARPS": "1", "K3_SPINE_STREAM_NOCACHE": "1",
    "K3_SPINE_RESIDENT_GB": "0", "K3_REQUIRE_SPINE_RESIDENT_LAYERS": "0",
    "K3_REQUIRE_SPINE_RESIDENT_BYTES": "0", "K3_SPINE_PRELOAD_DEPTH": "2",
}
PHASES = (
    "runtime_io_start",
    "runtime_io_prefill_end",
    "runtime_io_decode_end",
    "runtime_io_run_end",
)
MEMORY_EVENT_FAILURES = ("max", "oom", "oom_kill", "oom_group_kill")


def _expected_env(group_size, ring):
    result = dict(COMMON_ENV)
    result.update({
        "K3_CUDA_GROUP_SIZE": str(group_size),
        "K3_PREAD_RING": "1" if ring else "0",
    })
    return result


def _load_json(path, errors, label):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        errors.append(f"{label}: cannot load JSON: {type(exc).__name__}: {exc}")
        return None
    if not isinstance(value, dict):
        errors.append(f"{label}: top-level JSON must be an object")
        return None
    return value


def _at(value, *keys):
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _positive_int(value):
    return type(value) is int and value > 0


def _eq(errors, label, actual, expected):
    if actual != expected:
        errors.append(f"{label}: expected {expected!r}, got {actual!r}")


def _parse_env_spec(spec):
    if not isinstance(spec, str):
        return None
    result = {}
    try:
        tokens = shlex.split(spec)
    except ValueError:
        return None
    for token in tokens:
        if "=" not in token:
            return None
        key, value = token.split("=", 1)
        if not key or key in result:
            return None
        result[key] = value
    return result


def _resolved_path(value):
    if not isinstance(value, str) or not value:
        return None
    return str(Path(value).resolve())


def _k3_environment(mapping):
    if not isinstance(mapping, dict):
        return None
    return {
        key: value
        for key, value in mapping.items()
        if isinstance(key, str) and key.startswith("K3_")
    }


def _check_campaign(campaign, errors):
    contract = {"runner": None, "python": None, "model_runner": None}
    arguments = campaign.get("arguments")
    if not isinstance(arguments, dict):
        errors.append("campaign contract: arguments object is missing")
        return contract
    names = list(MATRIX)
    expected_deltas = [_expected_env(*MATRIX[name]) for name in names]
    checks = (
        ("names", names), ("parsed_environment_deltas", expected_deltas),
        ("repetitions", 3), ("order", "rotate"), ("max_new_tokens", 17),
        ("prompt", "The capital of France is"), ("chat", False),
        ("warmup_steps", 2), ("timeout_s", 1800.0),
        ("expected_completion_token_ids", EXPECTED_TOKEN_IDS),
        ("expected_completion_text", EXPECTED_TEXT), ("keep_going", False),
    )
    for field, expected in checks:
        _eq(errors, f"campaign contract.{field}", arguments.get(field), expected)
    runner = arguments.get("runner")
    if (
        not isinstance(runner, str)
        or not Path(runner).is_absolute()
        or Path(runner).name != "run_guarded_model.py"
    ):
        errors.append(f"campaign contract: guarded runner not selected: {runner!r}")
    else:
        contract["runner"] = _resolved_path(runner)
        contract["model_runner"] = _resolved_path(
            str(Path(runner).with_name("kimi_run.py"))
        )
    python = arguments.get("python")
    if not isinstance(python, str) or not Path(python).is_absolute():
        errors.append(f"campaign contract: absolute Python path required: {python!r}")
    else:
        contract["python"] = _resolved_path(python)
    config_specs = arguments.get("configs")
    if not isinstance(config_specs, list):
        errors.append("campaign contract.configs: expected list")
    else:
        parsed_specs = [_parse_env_spec(spec) for spec in config_specs]
        _eq(errors, "campaign contract.configs", parsed_specs, expected_deltas)
    base_environment = campaign.get("base_performance_environment")
    base_k3 = _k3_environment(base_environment)
    if base_k3 is None:
        errors.append("campaign base_performance_environment: missing object")
    elif base_k3:
        errors.append(
            "campaign base_performance_environment unexpected K3 keys: "
            + ",".join(sorted(base_k3))
        )
    return contract


def _check_summary(summary, errors):
    for field in ("all_runs_valid", "all_outputs_exact"):
        _eq(errors, f"summary.{field}", summary.get(field), True)
    _eq(errors, "summary.stopped_early", summary.get("stopped_early"), False)
    expected_runs = len(MATRIX) * REPETITIONS
    _eq(errors, "summary.attempted_runs", summary.get("attempted_runs"), expected_runs)
    _eq(errors, "summary.valid_runs", summary.get("valid_runs"), expected_runs)
    configs = summary.get("configs")
    if not isinstance(configs, dict):
        errors.append("summary.configs: missing object")
        return
    _eq(errors, "summary config names", set(configs), set(MATRIX))
    for name in MATRIX:
        cell = configs.get(name)
        if not isinstance(cell, dict):
            errors.append(f"summary.configs.{name}: missing object")
            continue
        for field, expected in (
            ("attempted_runs", 3), ("valid_runs", 3), ("invalid_runs", 0),
            ("all_exact_output_match", True),
        ):
            _eq(errors, f"summary.{name}.{field}", cell.get(field), expected)


def _check_phase_resources(result, parsed, guard_cgroup_path, errors, label):
    peaks = []
    phase_cgroup_paths = []
    before_swap = _at(
        result, "state_before", "linux_system_memory", "values", "swap_free_bytes"
    )
    after_swap = _at(
        result, "state_after", "linux_system_memory", "values", "swap_free_bytes"
    )
    minimum_swap = parsed.get("system_swap_free_min_observed_bytes")
    if not all(type(value) is int for value in (before_swap, after_swap, minimum_swap)):
        errors.append(f"{label}: missing integer global SwapFree evidence")
    elif after_swap < before_swap or minimum_swap < before_swap:
        errors.append(
            f"{label}: global SwapFree declined: before={before_swap}, "
            f"minimum={minimum_swap}, after={after_swap}"
        )
    _eq(
        errors, f"{label}.process swap peak",
        parsed.get("process_vm_swap_peak_observed_bytes"), 0,
    )
    for phase in PHASES:
        snapshot = parsed.get(phase)
        if not isinstance(snapshot, dict) or snapshot.get("available") is not True:
            errors.append(f"{label}.{phase}: runtime I/O snapshot unavailable")
            continue
        process_swap = _at(snapshot, "process_memory", "values", "vm_swap_bytes")
        if process_swap != 0:
            errors.append(f"{label}.{phase}: process phase swap is {process_swap!r}")
        phase_swap_free = _at(snapshot, "system_memory", "values", "swap_free_bytes")
        if type(phase_swap_free) is not int:
            errors.append(f"{label}.{phase}: missing phase SwapFree")
        elif type(before_swap) is int and phase_swap_free < before_swap:
            errors.append(
                f"{label}.{phase}: global SwapFree declined to {phase_swap_free}"
            )
        cgroup = snapshot.get("cgroup_v2_memory")
        if not isinstance(cgroup, dict) or cgroup.get("available") is not True:
            errors.append(f"{label}.{phase}: cgroup memory telemetry unavailable")
            continue
        phase_cgroup_path = cgroup.get("cgroup_path")
        if (
            not isinstance(phase_cgroup_path, str)
            or not phase_cgroup_path.startswith("/")
            or ".." in Path(phase_cgroup_path).parts
        ):
            errors.append(
                f"{label}.{phase}: phase cgroup_path is missing or unsafe: "
                f"{phase_cgroup_path!r}"
            )
        else:
            phase_cgroup_paths.append(phase_cgroup_path)
            if (
                isinstance(guard_cgroup_path, str)
                and phase_cgroup_path != guard_cgroup_path
            ):
                errors.append(
                    f"{label}.{phase}: phase cgroup_path {phase_cgroup_path!r} "
                    f"does not match guard {guard_cgroup_path!r}"
                )
        current = _at(cgroup, "values", "current_bytes")
        peak = _at(cgroup, "values", "peak_bytes")
        swap = _at(cgroup, "values", "swap_current_bytes")
        if type(current) is not int or current < 0:
            errors.append(f"{label}.{phase}: invalid MemoryCurrent {current!r}")
        if not _positive_int(peak):
            errors.append(f"{label}.{phase}: invalid MemoryPeak {peak!r}")
        else:
            peaks.append(peak)
            if peak > MEMORY_MAX_BYTES:
                errors.append(
                    f"{label}.{phase}: MemoryPeak exceeds 96GiB: {peak}"
                )
        if swap != 0:
            errors.append(f"{label}.{phase}: cgroup swap is {swap!r}")
        events = cgroup.get("events")
        if not isinstance(events, dict) or events.get("available") is not True:
            errors.append(f"{label}.{phase}: memory.events unavailable")
            continue
        values = events.get("values")
        if not isinstance(values, dict):
            errors.append(f"{label}.{phase}: memory.events values missing")
            continue
        for field in MEMORY_EVENT_FAILURES:
            if values.get(field) != 0:
                errors.append(
                    f"{label}.{phase}: memory.events.{field}="
                    f"{values.get(field)!r}"
                )
    if len(set(phase_cgroup_paths)) > 1:
        errors.append(
            f"{label}: phase cgroup_path values differ: "
            + ",".join(sorted(set(phase_cgroup_paths)))
        )
    return max(peaks, default=None)


def _check_quota(cuda, errors, label):
    counts = cuda.get("layer_counts")
    try:
        normalized = {int(key): value for key, value in counts.items()}
    except (AttributeError, TypeError, ValueError):
        normalized = None
    capacity = cuda.get("capacity")
    if type(capacity) is not int or capacity < 0 or capacity % 92:
        errors.append(f"{label}: CUDA cache capacity must be a non-negative 92-layer multiple")
        return
    expected = {layer: capacity // 92 for layer in range(92)} if capacity else {}
    if normalized != expected:
        errors.append(f"{label}: CUDA cache quota mismatch")


def _check_grouped_and_ring(parsed, cuda, group_size, ring, errors, label):
    grouped = group_size > 0
    fetch = cuda.get("fetch_v2")
    if not isinstance(fetch, dict):
        errors.append(f"{label}: missing fetch_v2 telemetry")
        return {"coverage": None, "decode_ring_jobs": None, "decode_ring_batches": None}
    for field in (
        "expert_http", "npz_experts", "grouped_fallbacks",
        "grouped_eager_failures", "grouped_eager_canceled",
        "grouped_eager_drained", "pread_retries", "pread_local_failures",
        "pread_ring_canceled", "pread_ring_failures",
    ):
        if fetch.get(field) != 0:
            errors.append(f"{label}.fetch_v2.{field}: expected 0, got {fetch.get(field)!r}")
    for field in (
        "grouped_failclosed", "grouped_plan_mismatches", "grouped_slot_mismatches",
    ):
        if cuda.get(field) != 0:
            errors.append(f"{label}.cuda.{field}: expected 0, got {cuda.get(field)!r}")
    _eq(errors, f"{label}.group_size_requested", cuda.get("group_size_requested"), group_size)
    _eq(errors, f"{label}.grouped_active", cuda.get("grouped_active"), grouped)

    cuda_group_fields = (
        "grouped_calls", "grouped_hits", "grouped_misses", "grouped_groups",
        "grouped_experts", "grouped_hits_first",
    )
    fetch_group_fields = (
        "grouped_calls", "grouped_yields", "grouped_eager_batches",
        "grouped_eager_submitted", "grouped_eager_wait_ns",
        "grouped_eager_first_ready_ns", "grouped_eager_retired",
        "grouped_eager_max_inflight",
    )
    coverage = 0.0
    total_routes = cuda.get("routes")
    prefill_routes = _at(parsed, "cuda_moe_prefill", "routes")
    decode_routes = None
    if type(total_routes) is int and type(prefill_routes) is int:
        decode_routes = total_routes - prefill_routes
        if prefill_routes <= 0 or decode_routes <= 0:
            errors.append(f"{label}: invalid prefill/decode route partition")
    else:
        errors.append(f"{label}: missing prefill/decode route counters")
    if not grouped:
        for field in cuda_group_fields:
            _eq(errors, f"{label}.cuda.{field}", cuda.get(field), 0)
        for field in fetch_group_fields:
            _eq(errors, f"{label}.fetch_v2.{field}", fetch.get(field), 0)
    else:
        calls = cuda.get("grouped_calls")
        experts = cuda.get("grouped_experts")
        hits = cuda.get("grouped_hits")
        misses = cuda.get("grouped_misses")
        groups = cuda.get("grouped_groups")
        t1_calls = cuda.get("t1_fast_calls")
        if not _positive_int(calls):
            errors.append(f"{label}: grouped calls must be positive")
        if not _positive_int(t1_calls):
            errors.append(f"{label}: eligible T1 calls must be positive")
        if _positive_int(calls) and type(experts) is int and experts != 16 * calls:
            errors.append(
                f"{label}: experts conservation failed: {experts} != 16*{calls}"
            )
        if type(experts) is int and type(decode_routes) is int and experts > decode_routes:
            errors.append(
                f"{label}: experts<=decode routes conservation failed: "
                f"{experts}>{decode_routes}"
            )
        # This campaign deliberately uses c0.  Every routed expert therefore
        # misses CUDA cache and grouping must still execute correctly.  A
        # positive cache hit requirement would reject the exact workload being
        # measured, while accepting a nonzero hit would hide a cache leak.
        if cuda.get("capacity") == 0:
            if hits != 0:
                errors.append(f"{label}: c0 requires grouped_hits=0, got {hits!r}")
        elif not _positive_int(hits):
            errors.append(f"{label}: positive grouped_hits required, got {hits!r}")
        if hits != cuda.get("grouped_hits_first"):
            errors.append(f"{label}: hits_first must equal grouped_hits")
        if not all(type(value) is int for value in (hits, misses, experts)) or (
            hits + misses != experts
        ):
            errors.append(f"{label}: hits+misses must equal experts")
        if fetch.get("grouped_calls") != calls:
            errors.append(f"{label}: fetch grouped_calls must equal CUDA calls")
        if fetch.get("grouped_eager_batches") != calls:
            errors.append(f"{label}: eager_batches must equal CUDA calls")
        if fetch.get("grouped_yields") != groups:
            errors.append(f"{label}: yields=groups conservation failed")
        submitted = fetch.get("grouped_eager_submitted")
        retired = fetch.get("grouped_eager_retired")
        if submitted != retired or retired != misses:
            errors.append(f"{label}: submitted=retired=misses conservation failed")
        for field in ("grouped_eager_wait_ns", "grouped_eager_first_ready_ns"):
            if not _positive_int(fetch.get(field)):
                errors.append(f"{label}: {field} must be positive")
        inflight = fetch.get("grouped_eager_max_inflight")
        if type(inflight) is not int or not (1 <= inflight <= 16):
            errors.append(f"{label}: grouped max inflight outside Top-16 bound")
        if _positive_int(calls) and _positive_int(t1_calls):
            coverage = calls / t1_calls
            if coverage < MIN_GROUPED_T1_COVERAGE or coverage > 1.0:
                errors.append(
                    f"{label}: coverage {coverage:.6f} outside "
                    f"[{MIN_GROUPED_T1_COVERAGE}, 1.0]"
                )

    prefill_fetch = _at(parsed, "cuda_moe_prefill", "fetch_v2")
    if not isinstance(prefill_fetch, dict):
        errors.append(f"{label}: missing prefill fetch_v2 telemetry")
        prefill_fetch = {}
    final_batches = fetch.get("pread_ring_batches")
    final_jobs = fetch.get("pread_ring_jobs")
    prefill_batches = prefill_fetch.get("pread_ring_batches")
    prefill_jobs = prefill_fetch.get("pread_ring_jobs")
    decode_batches = None
    decode_jobs = None
    if all(type(value) is int for value in (
        final_batches, final_jobs, prefill_batches, prefill_jobs,
    )):
        decode_batches = final_batches - prefill_batches
        decode_jobs = final_jobs - prefill_jobs
    if not ring:
        for field, value in (
            ("final ring batches", final_batches), ("final ring jobs", final_jobs),
            ("prefill ring batches", prefill_batches), ("prefill ring jobs", prefill_jobs),
        ):
            _eq(errors, f"{label}.{field}", value, 0)
    else:
        if not all(_positive_int(value) for value in (
            final_batches, final_jobs, prefill_batches, prefill_jobs,
            decode_batches, decode_jobs,
        )):
            errors.append(
                f"{label}: ring requested but did not execute in both prefill and decode"
            )
        if grouped and type(decode_jobs) is int:
            submitted = fetch.get("grouped_eager_submitted")
            if type(submitted) is not int or decode_jobs < submitted:
                errors.append(
                    f"{label}: decode ring jobs must be >= grouped eager submitted; "
                    "cumulative equality is invalid because prefill/T2 reads also use ring"
                )
    return {
        "coverage": coverage,
        "eligible_t1_calls": cuda.get("t1_fast_calls"),
        "grouped_calls": cuda.get("grouped_calls"),
        "decode_routes": decode_routes,
        "prefill_ring_jobs": prefill_jobs,
        "decode_ring_jobs": decode_jobs,
        "prefill_ring_batches": prefill_batches,
        "decode_ring_batches": decode_batches,
    }


def _command_events_path(command):
    if not isinstance(command, list):
        return None
    values = []
    for index, argument in enumerate(command):
        if argument == "--events-jsonl" and index + 1 < len(command):
            values.append(command[index + 1])
        elif isinstance(argument, str) and argument.startswith("--events-jsonl="):
            values.append(argument.split("=", 1)[1])
    if len(values) != 1 or not isinstance(values[0], str):
        return None
    return _resolved_path(values[0])


def _check_process_scans(guard, errors, label):
    scans = guard.get("process_scans")
    if not isinstance(scans, list) or len(scans) != 2:
        errors.append(f"{label}: guard must contain exactly two process scans")
        return
    timestamps = []
    for index, scan in enumerate(scans, start=1):
        prefix = f"{label}: guard process scan {index}"
        if not isinstance(scan, dict):
            errors.append(f"{prefix} must be an object")
            continue
        if scan.get("clear") is not True:
            errors.append(f"{prefix} clear is not true")
        for field in (
            "protected_workload_pids",
            "concurrent_kimi_pids",
            "blocked_uvm_clients",
        ):
            if scan.get(field) != []:
                errors.append(f"{prefix} {field} is not empty")
        visibility = scan.get("uvm_visibility")
        if not isinstance(visibility, dict):
            errors.append(f"{prefix} uvm_visibility is missing")
        else:
            if visibility.get("scope") != "fuser_visible_pids":
                errors.append(f"{prefix} scope is not fuser_visible_pids")
            if type(visibility.get("cross_uid_complete")) is not bool:
                errors.append(f"{prefix} cross_uid_complete is not boolean")
        captured = scan.get("captured_at_utc")
        try:
            timestamp = datetime.fromisoformat(captured)
            if timestamp.tzinfo is None:
                raise ValueError("timezone required")
        except (TypeError, ValueError):
            errors.append(f"{prefix} captured_at_utc is invalid")
        else:
            timestamps.append(timestamp)
    if len(timestamps) == 2 and timestamps[1] < timestamps[0]:
        errors.append(f"{label}: guard process scans are not chronological")


def _check_guard(path, result, expected_env, campaign_contract, errors, label):
    guard_path = path.parent / "guard.json"
    if not guard_path.is_file():
        errors.append(f"{label}: guard.json is missing")
        return None
    guard = _load_json(guard_path, errors, f"{label}/guard.json")
    if guard is None:
        return None
    _eq(errors, f"{label}.guard schema", guard.get("schema"), GUARD_SCHEMA)
    if not isinstance(guard.get("captured_at_utc"), str) or not guard.get(
        "captured_at_utc"
    ):
        errors.append(f"{label}: guard captured_at_utc is missing")
    if not _positive_int(guard.get("pid")):
        errors.append(f"{label}: guard pid must be positive")

    guard_cgroup_path = guard.get("cgroup_path")
    if (
        not isinstance(guard_cgroup_path, str)
        or not guard_cgroup_path.startswith("/")
        or ".." in Path(guard_cgroup_path).parts
        or guard_cgroup_path == "/"
    ):
        errors.append(
            f"{label}: guard cgroup_path is missing or unsafe: "
            f"{guard_cgroup_path!r}"
        )
        guard_cgroup_path = None
    _eq(
        errors,
        f"{label}.guard memory.max",
        guard.get("memory_max_bytes"),
        MEMORY_MAX_BYTES,
    )
    _eq(
        errors,
        f"{label}.guard memory.swap.max",
        guard.get("memory_swap_max_bytes"),
        0,
    )
    _eq(
        errors,
        f"{label}.guard minimum MemAvailable",
        guard.get("minimum_mem_available_bytes"),
        MINIMUM_MEM_AVAILABLE_BYTES,
    )
    available = guard.get("mem_available_bytes")
    if type(available) is not int or available < MINIMUM_MEM_AVAILABLE_BYTES:
        errors.append(
            f"{label}: guard MemAvailable below 64GiB: {available!r}"
        )

    expected_runner = campaign_contract.get("runner")
    expected_model_runner = campaign_contract.get("model_runner")
    _eq(
        errors,
        f"{label}.guarded runner path",
        _resolved_path(guard.get("guarded_runner_path")),
        expected_runner,
    )
    _eq(
        errors,
        f"{label}.model runner path",
        _resolved_path(guard.get("resolved_model_runner_path")),
        expected_model_runner,
    )

    artifacts = result.get("artifacts")
    artifact_events = (
        _resolved_path(artifacts.get("events")) if isinstance(artifacts, dict) else None
    )
    expected_events = _resolved_path(str(path.parent / "events.jsonl"))
    if artifact_events != expected_events:
        errors.append(
            f"{label}: result events artifact mismatch: "
            f"expected {expected_events!r}, got {artifact_events!r}"
        )
    _eq(
        errors,
        f"{label}.guard events path",
        _resolved_path(guard.get("events_jsonl_path")),
        expected_events,
    )

    command = result.get("command")
    if not isinstance(command, list) or len(command) < 2:
        errors.append(f"{label}: result command is missing")
    else:
        _eq(
            errors,
            f"{label}.resolved command Python",
            _resolved_path(command[0]),
            campaign_contract.get("python"),
        )
        _eq(
            errors,
            f"{label}.resolved command runner",
            _resolved_path(command[1]),
            expected_runner,
        )
        _eq(
            errors,
            f"{label}.command events path",
            _command_events_path(command),
            expected_events,
        )

    keys = guard.get("k3_environment_keys")
    expected_keys = sorted(expected_env)
    if keys != expected_keys:
        errors.append(
            f"{label}: guard K3 environment keys mismatch: "
            f"expected {expected_keys!r}, got {keys!r}"
        )
    checks = guard.get("checks")
    expected_checks = {
        "protected_workload_clear": True,
        "concurrent_kimi_clear": True,
        "unrelated_same_uid_nvidia_uvm_clients_clear": True,
        "two_process_scans_clear": True,
        "lock_held": True,
    }
    if checks != expected_checks:
        errors.append(
            f"{label}: guard checks mismatch: expected {expected_checks!r}, "
            f"got {checks!r}"
        )
    _check_process_scans(guard, errors, label)
    return guard_cgroup_path


def _check_result(path, result, campaign_contract):
    errors = []
    label = path.parent.name
    name = result.get("config_name")
    repetition = result.get("repetition")
    matrix_cell = MATRIX.get(name)
    if matrix_cell is None:
        errors.append(f"{label}: unexpected config_name {name!r}")
        return None, errors, {}
    if type(repetition) is not int or repetition not in range(1, REPETITIONS + 1):
        errors.append(f"{label}: invalid repetition {repetition!r}")
        return None, errors, {}
    group_size, ring = matrix_cell
    for field, expected in (
        ("valid", True), ("returncode", 0), ("timed_out", False),
        ("output_match", True), ("errors", []),
        ("expected_completion_token_ids", EXPECTED_TOKEN_IDS),
        ("expected_completion_text", EXPECTED_TEXT),
    ):
        _eq(errors, f"{label}.{field}", result.get(field), expected)

    expected_env = _expected_env(group_size, ring)
    environment = result.get("environment_delta")
    if environment != expected_env:
        errors.append(
            f"{label}: complete environment contract mismatch: "
            f"expected {expected_env!r}, got {environment!r}"
        )
    if _parse_env_spec(result.get("config_spec")) != expected_env:
        errors.append(f"{label}: config_spec complete environment contract mismatch")
    effective = result.get("effective_performance_environment")
    effective_k3 = _k3_environment(effective)
    if effective_k3 is None:
        errors.append(f"{label}: effective_performance_environment missing object")
    else:
        unexpected = sorted(set(effective_k3) - set(expected_env))
        if unexpected:
            errors.append(
                f"{label}: effective_performance_environment unexpected K3 keys: "
                + ",".join(unexpected)
            )
        if effective_k3 != expected_env:
            errors.append(
                f"{label}: effective_performance_environment complete K3 "
                "contract mismatch"
            )
    guard_cgroup_path = _check_guard(
        path,
        result,
        expected_env,
        campaign_contract,
        errors,
        label,
    )

    parsed = result.get("parsed")
    if not isinstance(parsed, dict):
        errors.append(f"{label}: missing parsed evidence")
        return (name, repetition), errors, {}
    _eq(errors, f"{label}.runner_status", parsed.get("runner_status"), "ok")
    _eq(errors, f"{label}.parse_errors", parsed.get("parse_errors"), [])
    _eq(errors, f"{label}.token oracle", parsed.get("completion_token_ids"), EXPECTED_TOKEN_IDS)
    _eq(errors, f"{label}.text oracle", parsed.get("completion_text"), EXPECTED_TEXT)
    for field in ("steady_physical_read_bytes_approx", "steady_logical_rchar"):
        if not _positive_int(parsed.get(field)):
            errors.append(f"{label}.{field}: missing positive I/O evidence")
    peak = _check_phase_resources(
        result, parsed, guard_cgroup_path, errors, label
    )

    config = parsed.get("runner_config")
    if not isinstance(config, dict):
        errors.append(f"{label}: missing runner_config")
    else:
        for field, expected in (
            ("device", "cuda"), ("moe_backend", "cuda"),
            ("dtype", "torch.float32"), ("approx", False),
            ("moe_top_k", 16), ("base_moe_top_k", 16),
            ("num_routed_experts", 896), ("num_shared_experts", 2),
            ("cuda_group_size", group_size), ("cuda_grouped_active", group_size > 0),
        ):
            _eq(errors, f"{label}.runner_config.{field}", config.get(field), expected)

    runtime = parsed.get("runner_runtime")
    cuda = _at(runtime, "cuda_moe")
    metrics = {}
    if not isinstance(cuda, dict):
        errors.append(f"{label}: missing CUDA MoE telemetry")
    else:
        for field, expected in (
            ("active", True), ("selected_backend", "cuda"), ("enabled", True),
            ("reason", None), ("budget_ready", True), ("capacity", 0),
            ("requested_capacity", 0), ("entries", 0),
            ("stage_slots", 1),
            ("upload_stream_enabled", False), ("upload_stream_created", False),
            ("upload_events", 0), ("upload_waits", 0), ("sync_fallbacks", 0),
        ):
            _eq(errors, f"{label}.cuda.{field}", cuda.get(field), expected)
        for field in ("calls", "routes", "t1_fast_calls"):
            if not _positive_int(cuda.get(field)):
                errors.append(f"{label}.cuda.{field}: expected positive integer")
        admission_rejections = cuda.get("admission_rejections")
        if cuda.get("capacity") == 0:
            if admission_rejections != cuda.get("misses"):
                errors.append(
                    f"{label}.cuda.admission_rejections: c0 must equal misses, "
                    f"got {admission_rejections!r}!={cuda.get('misses')!r}"
                )
        elif admission_rejections != 0:
            errors.append(
                f"{label}.cuda.admission_rejections: expected 0, "
                f"got {admission_rejections!r}"
            )
        for field in ("telemetry_error", "allocator_telemetry_error", "fetch_v2_status_error"):
            if cuda.get(field) not in (None, ""):
                errors.append(f"{label}.cuda.{field}: {cuda.get(field)!r}")
        _check_quota(cuda, errors, label)
        metrics = _check_grouped_and_ring(
            parsed, cuda, group_size, ring, errors, label
        )

    spec = _at(runtime, "spec", "stats")
    if not isinstance(spec, dict):
        errors.append(f"{label}: missing exact speculative telemetry")
    else:
        for field in ("passes", "drafted", "accepted", "full_accepts"):
            if not _positive_int(spec.get(field)):
                errors.append(f"{label}.spec.{field}: expected positive integer")
    metrics.update({
        "memory_peak_bytes": peak,
        "group_size": group_size,
        "pread_ring": ring,
        "cgroup_path": guard_cgroup_path,
    })
    return (name, repetition), errors, metrics


def verify(campaign_dir):
    errors = []
    campaign_contract = {"runner": None, "python": None, "model_runner": None}
    campaign_path = campaign_dir / "campaign.json"
    summary_path = campaign_dir / "summary.json"
    campaign = (
        _load_json(campaign_path, errors, "campaign.json")
        if campaign_path.is_file() else None
    )
    if campaign is None:
        if not campaign_path.is_file():
            errors.append("campaign: campaign.json is missing")
    else:
        campaign_contract = _check_campaign(campaign, errors)
    summary = (
        _load_json(summary_path, errors, "summary.json")
        if summary_path.is_file() else None
    )
    if summary is None:
        if not summary_path.is_file():
            errors.append("campaign: summary.json is missing")
    else:
        _check_summary(summary, errors)

    paths = sorted(campaign_dir.glob("run-*/result.json"))
    expected_count = len(MATRIX) * REPETITIONS
    if len(paths) != expected_count:
        errors.append(f"campaign: expected {expected_count} result files, got {len(paths)}")
    seen = []
    reports = []
    peaks = []
    for path in paths:
        result = _load_json(path, errors, str(path.relative_to(campaign_dir)))
        if result is None:
            continue
        cell, run_errors, metrics = _check_result(
            path, result, campaign_contract
        )
        errors.extend(run_errors)
        if cell is not None:
            seen.append(cell)
        peak = metrics.get("memory_peak_bytes")
        if _positive_int(peak):
            peaks.append(peak)
        reports.append({
            "path": str(path.relative_to(campaign_dir)),
            "config_name": result.get("config_name"),
            "repetition": result.get("repetition"),
            "valid": not run_errors,
            "errors": run_errors,
            "group_size": metrics.get("group_size"),
            "pread_ring": metrics.get("pread_ring"),
            "eligible_t1_calls": metrics.get("eligible_t1_calls"),
            "grouped_calls": metrics.get("grouped_calls"),
            "grouped_t1_coverage": metrics.get("coverage"),
            "decode_routes": metrics.get("decode_routes"),
            "prefill_ring_jobs": metrics.get("prefill_ring_jobs"),
            "decode_ring_jobs": metrics.get("decode_ring_jobs"),
            "memory_peak_bytes": peak,
            "cgroup_path": metrics.get("cgroup_path"),
        })
    expected_cells = {
        (name, repetition)
        for name in MATRIX
        for repetition in range(1, REPETITIONS + 1)
    }
    if set(seen) != expected_cells or len(seen) != len(expected_cells):
        errors.append("campaign: config/repetition cells are missing or duplicated")
    return {
        "schema": SCHEMA,
        "campaign_dir": str(campaign_dir),
        "valid": not errors,
        "validated_runs": len(paths),
        "expected_runs": expected_count,
        "max_memory_peak_bytes": max(peaks, default=None),
        "minimum_grouped_t1_coverage": MIN_GROUPED_T1_COVERAGE,
        "overlap_timeline": {
            "proven": False,
            "reason": (
                "this round measures eager grouped reads and the pread worker ring; "
                "one staging slot plus synchronous H2D is fixed, and cumulative "
                "execution counters lack read/H2D/kernel timestamps; use Nsight "
                "Systems or explicit timestamped events before claiming full "
                "read-H2D-compute overlap"
            ),
        },
        "errors": errors,
        "runs": reports,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = verify(args.campaign_dir)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(args.output)
    sys.stdout.write(payload)
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
