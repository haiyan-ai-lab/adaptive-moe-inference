#!/usr/bin/env python3
"""Fail-closed verifier for repeated-request OpenAI cache campaigns."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_service_cache_contract as contract


EXPECTED_GUARD = Path(__file__).with_name("run_guarded_openai_service.py").resolve()
EXPECTED_RUNNER = Path(__file__).with_name("long_service_cache_benchmark.py").resolve()
MEMORY_MAX_BYTES = 96 * 1024**3
MIN_MEM_AVAILABLE_BYTES = 64 * 1024**3
CUDA_EXPERT_CACHE_CAPACITY = 0
CACHE_COUNTERS = ("hits", "misses", "uploads", "evictions", "calls", "routes")
CACHE_CONTINUITY_FIELDS = (
    *CACHE_COUNTERS,
    "capacity",
    "entries",
    "cache_lru_digest",
)
SPEC_COUNTERS = (
    "passes",
    "drafted",
    "accepted",
    "full_accepts",
    "emitted",
    "nodraft",
    "replays",
    "reruns",
)
PHASE_TIMES = (
    "resident_io",
    "expert_fetch",
    "compute",
    "moe_kernel",
    "preload_wait",
)

# Complete, accepted exact substrate. Unknown inherited K3 controls are rejected
# by the shell harness before this environment is installed.
REQUIRED_ENV = {
    "K3_APPROX": "0",
    "K3_COMPILE": "0",
    "K3_CUDA_CACHE_TRIM": "1",
    "K3_CUDA_DIRECT_PREAD": "0",
    "K3_CUDA_EXPERT_CACHE": "0",
    "K3_CUDA_EXPERT_CACHE_LAYERS": "92",
    "K3_CUDA_EXPERT_CACHE_RESERVE": "2GiB",
    "K3_CUDA_GROUP_SIZE": "0",
    "K3_CUDA_INT8_DEQUANT": "on",
    "K3_CUDA_INT8_GEMV_WARPS": "1",
    "K3_CUDA_STAGE_SLOTS": "1",
    "K3_CUDA_T1_FAST": "1",
    "K3_CUDA_T1_RECORD_ONCE": "0",
    "K3_CUDA_T1_SCRATCH": "0",
    "K3_CUDA_UPLOAD_PROFILE": "0",
    "K3_CUDA_UPLOAD_STREAM": "0",
    "K3_DEV": "cuda",
    "K3_DISABLE_GC": "1",
    "K3_DTYPE": "fp32",
    "K3_EXPERT_PREFETCH": "0",
    "K3_EXPERT_READ": "pread",
    "K3_FAST_MOE": "1",
    "K3_FETCH": "v2",
    "K3_INT8_KDA_QKV": "0",
    # Exact default stays dense until packed LM-head has multi-prompt parity.
    "K3_INT8_LM_HEAD": "0",
    "K3_INT8_LM_HEAD_MAX_T": "1",
    "K3_MLA_QUERY_ALIAS": "0",
    "K3_MOE": "cuda",
    "K3_MOE_TOP_K": "16",
    "K3_NATIVE_INT8": "on",
    "K3_PILOT": "0",
    "K3_PREAD_DEPTH": "2",
    "K3_PREAD_MAX_FREE": "40",
    "K3_PREAD_NOCACHE": "0",
    "K3_PREAD_RING": "0",
    "K3_PREAD_WORKERS": "8",
    "K3_PREFETCH": "1",
    "K3_PRELOAD": "1",
    "K3_PROFILE": "0",
    "K3_REQUIRE_EXACT_FULL_MOE": "1",
    "K3_REQUIRE_MIN_MEM_AVAILABLE_GIB": "64",
    "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH": "1",
    "K3_REQUIRE_RUNTIME_IO": "1",
    "K3_REQUIRE_SPEC_ACCEPTED": "1",
    "K3_REQUIRE_SPEC_DRAFTED": "1",
    "K3_REQUIRE_SPEC_FULL_ACCEPTS": "1",
    "K3_REQUIRE_SPEC_PASSES": "1",
    "K3_REQUIRE_SPINE_RESIDENT_BYTES": "0",
    "K3_REQUIRE_SPINE_RESIDENT_LAYERS": "0",
    "K3_RESPONSE_MEMO_ENTRIES": "0",
    "K3_SERVER_GIGATOKEN": "off",
    "K3_SERVER_MAX_TOKENS": "17",
    "K3_SHORTCONV": "auto",
    "K3_SHORTCONV_AUTO_MAX_T": "1",
    "K3_SPEC": "1",
    "K3_SPEC_AUDIT": "1",
    "K3_SPEC_DEPTH": "1",
    "K3_SPEC_ROLLBACK": "replay",
    "K3_SPINE": "int8",
    "K3_SPINE_PRELOAD_DEPTH": "2",
    "K3_SPINE_RESIDENT_GB": "0",
    "K3_SPINE_STREAM_NOCACHE": "1",
    "K3_TEMPLATES": "1",
    "K3_TRACE": "off",
    "K3_UAG_DRAFT": "off",
}


def canonical_sha256(value):
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _read_json(path, errors, label):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"cannot read {label}: {exc}")
        return None
    if not isinstance(value, dict):
        errors.append(f"{label} root must be an object")
        return None
    return value


def _read_events(path, errors):
    events = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        errors.append(f"cannot read events.jsonl: {exc}")
        return events
    if not lines:
        errors.append("events.jsonl is empty")
        return events
    for number, line in enumerate(lines, start=1):
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"events.jsonl line {number} is invalid JSON: {exc}")
            continue
        if not isinstance(value, dict):
            errors.append(f"events.jsonl line {number} is not an object")
            continue
        if value.get("schema") != contract.SERVICE_EVENT_SCHEMA:
            errors.append(f"events.jsonl line {number} has wrong schema")
        events.append(value)
    return events


def _one(events, name, errors):
    selected = [event for event in events if event.get("event") == name]
    if len(selected) != 1:
        errors.append(f"expected exactly one {name} event, got {len(selected)}")
        return None
    return selected[0]


def _nested(value, *keys):
    current = value
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _require_zero_swap(snapshot, label, errors):
    process = _nested(snapshot, "process_memory", "values", "vm_swap_bytes")
    cgroup = _nested(snapshot, "cgroup_v2_memory", "values", "swap_current_bytes")
    if process != 0:
        errors.append(f"{label} process swap must be 0, got {process!r}")
    if cgroup != 0:
        errors.append(f"{label} cgroup swap must be 0, got {cgroup!r}")
    for field in ("oom", "oom_kill", "oom_group_kill"):
        value = _nested(snapshot, "cgroup_v2_memory", "events", "values", field)
        if value != 0:
            errors.append(f"{label} cgroup {field} must be 0, got {value!r}")


def _require_swap_free_no_drop(before, after, label, errors):
    old = _nested(before, "system_memory", "values", "swap_free_bytes")
    new = _nested(after, "system_memory", "values", "swap_free_bytes")
    if type(old) is not int or type(new) is not int:
        errors.append(f"{label} global SwapFree evidence unavailable")
    elif new < old:
        errors.append(f"{label} global SwapFree decreased by {old - new} bytes")


def _require_cuda_after(status, label, errors):
    required = {
        "active": True,
        "enabled": True,
        "selected_backend": "cuda",
        "requested_backend": "cuda",
        "budget_ready": True,
        "capacity": CUDA_EXPERT_CACHE_CAPACITY,
        "requested_capacity": CUDA_EXPERT_CACHE_CAPACITY,
        "entries": CUDA_EXPERT_CACHE_CAPACITY,
        "reason": None,
        "telemetry_error": None,
        "sync_fallbacks": 0,
        "grouped_failclosed": 0,
        "grouped_plan_or_slot_mismatches": 0,
        "direct_errors": 0,
        "direct_release_failures": 0,
        "allocator_telemetry_error": None,
    }
    if not isinstance(status, dict):
        errors.append(f"{label} CUDA telemetry is missing")
        return
    for field, expected in required.items():
        actual = status.get(field)
        if actual != expected:
            errors.append(
                f"{label} CUDA {field} must be {expected!r}, got {actual!r}"
            )


def _require_resident_backends(before, after, label, errors):
    if not isinstance(after, dict):
        errors.append(f"{label} resident backend telemetry is missing")
        return
    dequant = after.get("cuda_int8_dequant")
    head = after.get("int8_lm_head")
    expected_dequant = {
        "requested": True,
        "explicit": True,
        "fail_closed": True,
        "effective_backend": "cuda",
        "active_at_end": True,
        "failures": 0,
        "layout_rejections": 0,
        "fallback_calls": 0,
        "error": None,
    }
    expected_head = {
        "requested": True,
        "explicit": True,
        "eligible": True,
        "active_at_end": True,
        "active": True,
        "provider": "deltafin_native_cuda",
        "operator_name": "k3_cuda_int8_gemv",
        "native_warps": 1,
        "native_variant": "warp1",
        "native_symbol": "k3_cuda_int8_gemv",
        "native_telemetry_error": None,
        "packed_resident": True,
        "dense_resident": False,
        "dense_calls": 0,
        "dense_crossovers": 0,
        "runtime_failures": 0,
        "fallback_calls": 0,
        "disable_reason": None,
    }
    for name, status, expected in (
        ("CUDA int8 dequant", dequant, expected_dequant),
        ("int8 LM head", head, expected_head),
    ):
        if not isinstance(status, dict):
            errors.append(f"{label} resident {name} telemetry is missing")
            continue
        for field, wanted in expected.items():
            if status.get(field) != wanted:
                errors.append(
                    f"{label} resident {name} {field} must be {wanted!r}, "
                    f"got {status.get(field)!r}"
                )
    if isinstance(before, dict) and isinstance(dequant, dict):
        old = _nested(before, "cuda_int8_dequant", "calls")
        new = dequant.get("calls")
        if type(old) is not int or type(new) is not int or new <= old:
            errors.append(f"{label} resident CUDA int8 dequant calls did not increase")
    if isinstance(before, dict) and isinstance(head, dict):
        old = _nested(before, "int8_lm_head", "native_calls")
        new = head.get("native_calls")
        if type(old) is not int or type(new) is not int or new <= old:
            errors.append(f"{label} resident int8 LM head native_calls did not increase")


def _counter(delta, field, label, errors):
    value = _nested(delta, "process_io", "counters", field)
    if not isinstance(value, dict) or value.get("available") is not True:
        errors.append(f"{label} {field} counter unavailable")
        return None
    if value.get("reset_detected") is not False:
        errors.append(f"{label} {field} counter reset detected")
        return None
    observed = value.get("delta")
    if type(observed) is not int or observed < 0:
        errors.append(f"{label} {field} delta is invalid: {observed!r}")
        return None
    return observed


def _stats(values):
    selected = [float(value) for value in values if value is not None]
    if not selected:
        return None
    median = float(statistics.median(selected))
    return {
        "samples": len(selected),
        "median": median,
        "mad": float(statistics.median(abs(value - median) for value in selected)),
        "min": min(selected),
        "max": max(selected),
    }


def _phase_metrics(requests, phase):
    selected = [request for request in requests if request["phase"] == phase]
    fields = (
        "ttft_s",
        "total_s",
        "client_ttft_s",
        "client_total_s",
        "total_tps",
        "steady_tps",
        "physical_read_bytes_approx",
        "physical_read_bytes_approx_per_token",
        "logical_rchar",
        "logical_rchar_per_token",
        "cache_hit_rate",
        "cache_hits",
        "cache_misses",
        "cache_uploads",
        "cache_evictions",
        "resident_io_s",
        "expert_fetch_s",
        "compute_s",
        "moe_kernel_s",
        "preload_wait_s",
        "spec_passes",
        "spec_drafted",
        "spec_accepted",
        "spec_full_accepts",
        "accepted_tokens_per_pass",
    )
    return {
        "samples": len(selected),
        **{field: _stats(item[field] for item in selected) for field in fields},
    }


def verify_campaign(root):
    root = Path(root).resolve()
    errors = []
    manifest_raw = _read_json(root / "manifest.json", errors, "manifest.json")
    manifest = None
    if manifest_raw is not None:
        try:
            manifest = contract.validate_manifest(manifest_raw)
        except contract.ContractError as exc:
            errors.append(f"manifest contract: {exc}")
    guard = _read_json(root / "guard.json", errors, "guard.json")
    events = _read_events(root / "events.jsonl", errors)

    if guard is not None:
        expected_guard = {
            "schema": "deltafin.guarded-openai-service-preexec.v2",
            "memory_max_bytes": MEMORY_MAX_BYTES,
            "memory_swap_max_bytes": 0,
            "minimum_mem_available_bytes": MIN_MEM_AVAILABLE_BYTES,
            "guarded_runner_path": str(EXPECTED_GUARD),
            "resolved_service_runner_path": str(EXPECTED_RUNNER),
            "events_jsonl_path": str((root / "events.jsonl").resolve()),
        }
        for field, expected in expected_guard.items():
            if guard.get(field) != expected:
                errors.append(
                    f"guard {field} must be {expected!r}, got {guard.get(field)!r}"
                )
        if guard.get("mem_available_bytes", -1) < MIN_MEM_AVAILABLE_BYTES:
            errors.append("guard MemAvailable was below 64 GiB")
        checks = guard.get("checks")
        for field in (
            "protected_workload_clear",
            "concurrent_kimi_clear",
            "concurrent_openai_service_clear",
            "unrelated_same_uid_nvidia_uvm_clients_clear",
            "two_process_scans_clear",
            "lock_held",
        ):
            if not isinstance(checks, dict) or checks.get(field) is not True:
                errors.append(f"guard check {field} did not pass")
        scans = guard.get("process_scans")
        if not isinstance(scans, list) or len(scans) != 2:
            errors.append("guard must contain exactly two process scans")
        else:
            for index, scan in enumerate(scans, start=1):
                label = f"guard process scan {index}"
                if not isinstance(scan, dict):
                    errors.append(f"{label} is not an object")
                    continue
                for field in (
                    "protected_workload_pids",
                    "concurrent_kimi_pids",
                    "blocked_uvm_clients",
                    "concurrent_openai_service_pids",
                ):
                    if scan.get(field) != []:
                        errors.append(f"{label} {field} is not empty")
                if scan.get("clear") is not True:
                    errors.append(f"{label} is not clear")
                visibility = scan.get("uvm_visibility")
                if not isinstance(visibility, dict):
                    errors.append(f"{label} UVM visibility is missing")
                else:
                    if visibility.get("scope") != "fuser_visible_pids":
                        errors.append(
                            f"{label} UVM visibility must use fuser_visible_pids"
                        )
                    if type(visibility.get("cross_uid_complete")) is not bool:
                        errors.append(
                            f"{label} cross_uid_complete must be boolean"
                        )

    for event in events:
        if event.get("event") in {"benchmark_error", "request_server_error"}:
            errors.append(
                f"runtime recorded {event.get('event')}: "
                f"{event.get('error_type')}: {event.get('error')}"
            )
    start = _one(events, "service_start", errors)
    ready = _one(events, "service_ready", errors)
    end = _one(events, "service_end", errors)
    if manifest is not None and start is not None:
        if start.get("manifest") != manifest:
            errors.append("service_start embedded manifest differs from manifest.json")
        if start.get("manifest_sha256") != canonical_sha256(manifest):
            errors.append("service_start manifest sha256 mismatch")
    if ready is not None:
        if ready.get("response_memo_entries") != 0:
            errors.append("response memo must be disabled, got nonzero entries")
        config = ready.get("config")
        expected_config = {
            "device": "cuda",
            "spine": "int8",
            "dtype": "torch.float32",
            "approx": False,
            "moe_backend": "cuda",
            "moe_top_k": 16,
            "num_routed_experts": 896,
            "num_shared_experts": 2,
        }
        if not isinstance(config, dict):
            errors.append("service_ready config is missing")
        else:
            for field, expected in expected_config.items():
                if config.get(field) != expected:
                    errors.append(
                        f"service config {field} must be {expected!r}, got "
                        f"{config.get(field)!r}"
                    )
            environment = config.get("performance_environment")
            if environment != REQUIRED_ENV:
                errors.append("service exact K3 environment does not match fixed contract")
            exactness = config.get("spec_exactness_config")
            expected_exactness = {
                "schema": "deltafin.spec-exactness-config.v1",
                "approx": False,
                "device_type": "cuda",
                "dtype": "torch.float32",
                "spine": "int8",
                "moe_backend": "cuda",
                "moe_top_k": 16,
                "num_routed_experts": 896,
                "num_shared_experts": 2,
                "cuda_moe_active": True,
                "int8_lm_head": True,
                "int8_lm_head_requested": True,
                "int8_kda_qkv": False,
                "int8_kda_qkv_requested": False,
            }
            if not isinstance(exactness, dict):
                errors.append("service exactness telemetry is missing")
            else:
                for field, expected in expected_exactness.items():
                    if exactness.get(field) != expected:
                        errors.append(
                            f"service exactness {field} must be {expected!r}, "
                            f"got {exactness.get(field)!r}"
                        )

    requests = []
    if manifest is not None:
        expected_phases = contract.request_phases(manifest["repetitions"])
        server_events = [e for e in events if e.get("event") == "request_server_end"]
        client_events = [e for e in events if e.get("event") == "request_client_end"]
        previous_cuda_after = None
        previous_spec_after = None
        for index, phase in enumerate(expected_phases, start=1):
            selected_server = [e for e in server_events if e.get("request_index") == index]
            selected_client = [e for e in client_events if e.get("request_index") == index]
            if len(selected_server) != 1:
                errors.append(
                    f"request {index} server evidence count must be 1, got {len(selected_server)}"
                )
                continue
            if len(selected_client) != 1:
                errors.append(
                    f"request {index} client evidence count must be 1, got {len(selected_client)}"
                )
                continue
            server_event = selected_server[0]
            client_event = selected_client[0]
            label = f"request {index}"
            if server_event.get("phase") != phase or client_event.get("phase") != phase:
                errors.append(f"{label} phase must be {phase}")
            oracle = manifest["oracle"]
            exact_pairs = (
                (server_event.get("input_token_ids"), oracle["input_token_ids"], "input token oracle"),
                (server_event.get("completion_token_ids"), oracle["completion_token_ids"], "completion token oracle"),
                (server_event.get("completion_text"), oracle["completion_text"], "completion text oracle"),
                (server_event.get("finish_reason"), oracle["finish_reason"], "finish oracle"),
                (client_event.get("response_text"), oracle["completion_text"], "client text oracle"),
                (client_event.get("finish_reason"), oracle["finish_reason"], "client finish oracle"),
            )
            for actual, expected, oracle_label in exact_pairs:
                if actual != expected:
                    errors.append(
                        f"{label} {oracle_label} mismatch: {actual!r} != {expected!r}"
                    )
            if server_event.get("max_new") != manifest["request"]["body"]["max_tokens"]:
                errors.append(f"{label} max_new differs from fixed request")
            if client_event.get("endpoint") != manifest["request"]["endpoint"]:
                errors.append(f"{label} endpoint differs from fixed request")

            server_ttft = server_event.get("server_ttft_ns")
            server_total = server_event.get("server_total_ns")
            client_ttft = client_event.get("client_ttft_ns")
            client_total = client_event.get("client_total_ns")
            for value, timing_label in (
                (server_ttft, "server TTFT"),
                (server_total, "server total"),
                (client_ttft, "client TTFT"),
                (client_total, "client total"),
            ):
                if type(value) is not int or value <= 0:
                    errors.append(f"{label} {timing_label} must be positive")
            if type(server_ttft) is int and type(server_total) is int and server_ttft > server_total:
                errors.append(f"{label} server TTFT exceeds total")
            if type(client_ttft) is int and type(client_total) is int and client_ttft > client_total:
                errors.append(f"{label} client TTFT exceeds total")

            before_io = server_event.get("runtime_io_before")
            after_io = server_event.get("runtime_io_after")
            _require_zero_swap(before_io, f"{label} before", errors)
            _require_zero_swap(after_io, f"{label} after", errors)
            _require_swap_free_no_drop(before_io, after_io, label, errors)
            physical = _counter(
                server_event.get("runtime_io_delta"), "read_bytes", label, errors
            )
            logical = _counter(
                server_event.get("runtime_io_delta"), "rchar", label, errors
            )
            cuda_before = server_event.get("cuda_moe_before")
            cuda_after = server_event.get("cuda_moe_after")
            _require_cuda_after(cuda_after, label, errors)
            if previous_cuda_after is not None:
                for field in CACHE_CONTINUITY_FIELDS:
                    if cuda_before.get(field) != previous_cuda_after.get(field):
                        errors.append(
                            f"{label} CUDA cache {field} continuity broke across requests"
                        )
            cache_delta = server_event.get("cuda_moe_delta")
            for field in CACHE_COUNTERS:
                before_value = cuda_before.get(field) if isinstance(cuda_before, dict) else None
                after_value = cuda_after.get(field) if isinstance(cuda_after, dict) else None
                expected_delta = (
                    after_value - before_value
                    if type(before_value) is int and type(after_value) is int and after_value >= before_value
                    else None
                )
                actual_delta = cache_delta.get(field) if isinstance(cache_delta, dict) else None
                if expected_delta is None or actual_delta != expected_delta:
                    errors.append(f"{label} CUDA {field} delta mismatch")
            calls = cache_delta.get("calls") if isinstance(cache_delta, dict) else None
            routes = cache_delta.get("routes") if isinstance(cache_delta, dict) else None
            if type(calls) is not int or calls <= 0:
                errors.append(f"{label} CUDA calls delta must be positive")
            if type(routes) is not int or routes <= 0:
                errors.append(f"{label} CUDA routes delta must be positive")
            previous_cuda_after = cuda_after

            phase_delta = server_event.get("phase_time_delta_s")
            phases_observed = {}
            for field in PHASE_TIMES:
                value = phase_delta.get(field) if isinstance(phase_delta, dict) else None
                if type(value) not in {int, float} or value < 0:
                    errors.append(f"{label} phase {field} telemetry is invalid")
                    phases_observed[field] = None
                else:
                    phases_observed[field] = float(value)
            spec_before = server_event.get("spec_before")
            spec_after = server_event.get("spec_after")
            spec_delta = server_event.get("spec_stats_delta")
            if not isinstance(spec_after, dict):
                errors.append(f"{label} exact speculative telemetry is missing")
            else:
                if spec_after.get("depth") != 1:
                    errors.append(f"{label} exact speculative depth must be 1")
                if spec_after.get("audit") is not True:
                    errors.append(f"{label} exact speculative audit must be active")
            if previous_spec_after is not None:
                before_stats = spec_before.get("stats") if isinstance(spec_before, dict) else None
                previous_stats = previous_spec_after.get("stats")
                for field in SPEC_COUNTERS:
                    if not isinstance(before_stats, dict) or before_stats.get(field) != previous_stats.get(field):
                        errors.append(f"{label} speculative {field} continuity broke")
            spec_values = {}
            for field in SPEC_COUNTERS:
                value = spec_delta.get(field) if isinstance(spec_delta, dict) else None
                if type(value) not in {int, float} or value < 0:
                    errors.append(f"{label} speculative {field} delta is invalid")
                    spec_values[field] = None
                else:
                    spec_values[field] = float(value)
            for field in ("passes", "drafted", "accepted", "full_accepts"):
                if not spec_values.get(field):
                    errors.append(f"{label} spec {field} must be positive")
            previous_spec_after = spec_after
            _require_resident_backends(
                server_event.get("resident_backends_before"),
                server_event.get("resident_backends_after"),
                label,
                errors,
            )

            tokens = len(oracle["completion_token_ids"])
            server_ttft_s = server_ttft / 1e9 if type(server_ttft) is int and server_ttft > 0 else None
            server_total_s = server_total / 1e9 if type(server_total) is int and server_total > 0 else None
            client_ttft_s = client_ttft / 1e9 if type(client_ttft) is int and client_ttft > 0 else None
            client_total_s = client_total / 1e9 if type(client_total) is int and client_total > 0 else None
            steady_seconds = (
                (server_total - server_ttft) / 1e9
                if type(server_total) is int and type(server_ttft) is int and server_total > server_ttft
                else None
            )
            hits = cache_delta.get("hits") if isinstance(cache_delta, dict) else None
            misses = cache_delta.get("misses") if isinstance(cache_delta, dict) else None
            denominator = hits + misses if type(hits) is int and type(misses) is int else 0
            requests.append({
                "request_index": index,
                "phase": phase,
                "ttft_s": server_ttft_s,
                "total_s": server_total_s,
                "client_ttft_s": client_ttft_s,
                "client_total_s": client_total_s,
                "total_tps": tokens / server_total_s if server_total_s else None,
                "steady_tps": (tokens - 1) / steady_seconds if steady_seconds and tokens > 1 else None,
                "physical_read_bytes_approx": physical,
                "physical_read_bytes_approx_per_token": physical / tokens if physical is not None else None,
                "logical_rchar": logical,
                "logical_rchar_per_token": logical / tokens if logical is not None else None,
                "cache_hit_rate": hits / denominator if denominator else 0.0,
                "cache_hits": hits,
                "cache_misses": misses,
                "cache_uploads": cache_delta.get("uploads") if isinstance(cache_delta, dict) else None,
                "cache_evictions": cache_delta.get("evictions") if isinstance(cache_delta, dict) else None,
                "resident_io_s": phases_observed["resident_io"],
                "expert_fetch_s": phases_observed["expert_fetch"],
                "compute_s": phases_observed["compute"],
                "moe_kernel_s": phases_observed["moe_kernel"],
                "preload_wait_s": phases_observed["preload_wait"],
                "spec_passes": spec_values["passes"],
                "spec_drafted": spec_values["drafted"],
                "spec_accepted": spec_values["accepted"],
                "spec_full_accepts": spec_values["full_accepts"],
                "accepted_tokens_per_pass": (
                    spec_values["accepted"] / spec_values["passes"]
                    if spec_values["accepted"] is not None
                    and spec_values["passes"]
                    else None
                ),
            })

        if len(server_events) != manifest["repetitions"]:
            errors.append("server request count does not equal manifest repetitions")
        if len(client_events) != manifest["repetitions"]:
            errors.append("client request count does not equal manifest repetitions")

    if start is not None and end is not None:
        _require_zero_swap(start.get("runtime_io"), "service start", errors)
        _require_zero_swap(end.get("runtime_io"), "service end", errors)
        _require_swap_free_no_drop(
            start.get("runtime_io"), end.get("runtime_io"), "service lifetime", errors
        )
        _require_cuda_after(end.get("cuda_moe"), "service end", errors)
        _require_resident_backends(
            None, end.get("resident_backends"), "service end", errors
        )

    metrics = {
        phase: _phase_metrics(requests, phase)
        for phase in ("cold", "second", "steady")
    }
    cold_tps = _nested(metrics, "cold", "steady_tps", "median")
    second_tps = _nested(metrics, "second", "steady_tps", "median")
    steady_tps = _nested(metrics, "steady", "steady_tps", "median")
    cold_read = _nested(metrics, "cold", "physical_read_bytes_approx_per_token", "median")
    steady_read = _nested(metrics, "steady", "physical_read_bytes_approx_per_token", "median")
    comparison = {
        "second_vs_cold_steady_tps_ratio": (
            second_tps / cold_tps if cold_tps and second_tps else None
        ),
        "steady_vs_cold_steady_tps_ratio": (
            steady_tps / cold_tps if cold_tps and steady_tps else None
        ),
        "steady_vs_cold_physical_read_ratio": (
            steady_read / cold_read if cold_read and steady_read is not None else None
        ),
    }
    cold_total = _nested(metrics, "cold", "total_s", "median")
    cold_fetch = _nested(metrics, "cold", "expert_fetch_s", "median")
    fetch_fraction = (
        cold_fetch / cold_total
        if cold_total and cold_fetch is not None and 0 <= cold_fetch < cold_total
        else None
    )
    amplification = {
        "cold_expert_fetch_fraction_of_total": fetch_fraction,
        "cold_expert_fetch_zero_time_upper_bound": (
            1.0 / (1.0 - fetch_fraction) if fetch_fraction is not None else None
        ),
        "amdahl_scope": (
            "diagnostic bound from cumulative expert_fetch wall time; phase "
            "timers may overlap, so this is not an additive decomposition"
        ),
        "next_single_variable_pocs": [
            {
                "name": "service-cache-re-admission",
                "change": "after independent c92 safety preflight, repeat this exact sequence at c92",
                "success": "all requests retain >=64GiB available, swap=0, and three steady requests improve TPS with lower read_bytes/token",
                "stop": "MemAvailable guard failure, capacity clamp, oracle change, fallback, swap, or <5% repeatable TPS gain",
            },
            {
                "name": "service-prompt-diversity",
                "change": "same long process, fixed exact daily/code/science request sequence",
                "success": "cross-request hit rate and read reduction survive prompt diversity",
                "stop": "oracle/fallback/swap failure or no read reduction",
            },
            {
                "name": "service-cache-policy",
                "change": "offline trace replay before any runtime TinyLFU change",
                "success": "same capacity beats global LRU hit rate on fixed trace",
                "stop": "oracle upper bound or replay shows no material hit advantage",
            },
        ],
    }
    return {
        "schema": contract.VERIFICATION_SCHEMA,
        "evidence_root": str(root),
        "valid": not errors,
        "errors": errors,
        "request_count": len(requests),
        "requests": requests,
        "metrics": metrics,
        "comparison": comparison,
        "amplification": amplification,
        "io_semantics": {
            "read_bytes": "physical storage read approximation from /proc/<pid>/io",
            "rchar": "logical read activity; never substituted for physical reads",
        },
    }


def _atomic_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, indent=2, sort_keys=True, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
    temporary.replace(path)


def _display(value, digits=4):
    return "n/a" if value is None else f"{float(value):.{digits}f}"


def render_round_summary(report):
    """Render decision-ready Markdown from verified evidence only."""
    status = "VALID" if report.get("valid") else "INVALID"
    lines = [
        "# ROUND_SUMMARY",
        "",
        f"Status: **{status}**",
        "",
        "Long-lived process; real `/v1/completions` SSE requests; response memo disabled.",
        "`read_bytes` = physical-read approximation. `rchar` = logical read activity.",
        "This c0 campaign isolates long-process Linux page-cache and resident-spine "
        "reuse; CUDA expert-cache residency is deliberately disabled by the 64GiB gate.",
        "",
        "## Results",
        "",
        "| phase | n | steady TPS | server TTFT s | client TTFT s | server total s | read_bytes GB/token | rchar GB/token | cache hit | uploads | evictions |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for phase in ("cold", "second", "steady"):
        metrics = report.get("metrics", {}).get(phase, {})
        def median(field):
            value = metrics.get(field)
            return value.get("median") if isinstance(value, dict) else None
        read_gb = median("physical_read_bytes_approx_per_token")
        rchar_gb = median("logical_rchar_per_token")
        hit = median("cache_hit_rate")
        lines.append(
            f"| {phase} | {metrics.get('samples', 0)} | "
            f"{_display(median('steady_tps'))} | {_display(median('ttft_s'), 3)} | "
            f"{_display(median('client_ttft_s'), 3)} | "
            f"{_display(median('total_s'), 3)} | "
            f"{_display(read_gb / 1e9 if read_gb is not None else None, 3)} | "
            f"{_display(rchar_gb / 1e9 if rchar_gb is not None else None, 3)} | "
            f"{_display(hit * 100 if hit is not None else None, 2)}% | "
            f"{_display(median('cache_uploads'), 0)} | "
            f"{_display(median('cache_evictions'), 0)} |"
        )
    comparison = report.get("comparison", {})
    lines.extend(
        [
            "",
            "## Bottleneck and gain",
            "",
            "- Second/cold steady TPS ratio: "
            + _display(comparison.get("second_vs_cold_steady_tps_ratio")),
            "- Steady/cold steady TPS ratio: "
            + _display(comparison.get("steady_vs_cold_steady_tps_ratio")),
            "- Steady/cold physical read_bytes/token ratio: "
            + _display(comparison.get("steady_vs_cold_physical_read_ratio")),
            "- Exact contract: 896 routed experts, 2 shared experts, Top-16, "
            f"FP32, token IDs/text oracle, CUDA c{CUDA_EXPERT_CACHE_CAPACITY}, zero fallback/swap.",
            "",
            "## Amdahl",
            "",
        ]
    )
    amplification = report.get("amplification", {})
    lines.extend(
        [
            "- Cold expert-fetch fraction of request total: "
            + _display(amplification.get("cold_expert_fetch_fraction_of_total")),
            "- Zero expert-fetch diagnostic upper bound: "
            + _display(amplification.get("cold_expert_fetch_zero_time_upper_bound"))
            + "x",
            "- Scope: " + str(amplification.get("amdahl_scope", "unavailable")),
            "",
            "## AMPLIFICATION",
            "",
        ]
    )
    for poc in amplification.get("next_single_variable_pocs", []):
        lines.extend(
            [
                f"### {poc.get('name', 'unnamed')}",
                "",
                f"- Change: {poc.get('change')}",
                f"- Success: {poc.get('success')}",
                f"- Stop: {poc.get('stop')}",
                "",
            ]
        )
    lines.extend(
        [
            "## Evidence and rollback",
            "",
            f"- Root: `{report.get('evidence_root')}`",
            "- Raw: `manifest.json`, `guard.json`, `events.jsonl`",
            "- Verification: `long-service-cache-verification.json`",
            "- Rollback: stop/disable only benchmark transient user unit; unset "
            "`K3_RESPONSE_MEMO_ENTRIES`, `K3_SERVER_MAX_TOKENS`, and benchmark "
            "K3 variables. Runtime source/defaults remain unchanged.",
        ]
    )
    if report.get("errors"):
        lines.extend(["", "## Errors", ""])
        lines.extend(f"- {error}" for error in report["errors"])
    return "\n".join(lines) + "\n"


def _atomic_write_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as stream:
        temporary = Path(stream.name)
        stream.write(value)
        stream.flush()
    temporary.replace(path)


def _build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("evidence_dir")
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary")
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    report = verify_campaign(args.evidence_dir)
    _atomic_write(args.output, report)
    if args.summary:
        _atomic_write_text(args.summary, render_round_summary(report))
    if report["valid"]:
        print(f"long-service cache evidence valid: {report['request_count']} requests")
        return 0
    for error in report["errors"]:
        print(f"ERROR: {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
