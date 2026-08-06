#!/usr/bin/env python3
"""Fail-closed verifier for pruning shared-resident four-request service."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).parent))
import gpu_duty_telemetry
import prune_shared_service_contract as contract


REQUIRED_SHARED_BYTES = 8854685696
EXPECTED_ACTIVE = [
    0,1,2,3,4,5,6,7,8,9,10,11,12,17,18,19,20,21,22,23,24,33,34,35,36,
    44,45,46,47,48,53,54,55,56,57,58,59,60,62,63,64,65,66,67,68,69,70,
    71,72,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,
]


def _nested(value, *keys):
    current = value
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _read_events(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def _one(events, name, errors):
    selected = [event for event in events if event.get("event") == name]
    if len(selected) != 1:
        errors.append(f"expected one {name}, got {len(selected)}")
        return None
    return selected[0]


def _counter(delta, field):
    value = _nested(delta, "process_io", "counters", field)
    if isinstance(value, dict) and value.get("available") is True:
        return value.get("delta")
    return None


def _snapshot_value(snapshot, section, field):
    return _nested(snapshot, section, "values", field)


def _swap_ok(snapshot):
    return (
        _nested(snapshot, "process_memory", "values", "vm_swap_bytes") == 0
        and _nested(snapshot, "cgroup_v2_memory", "values", "swap_current_bytes") == 0
    )


def verify(root):
    root = Path(root)
    errors = []
    manifest = contract.validate_manifest(
        json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    )
    guard = json.loads((root / "guard.json").read_text(encoding="utf-8"))
    events = _read_events(root / "events.jsonl")
    if guard.get("schema") != "deltafin.guarded-prune-shared-service-preexec.v1":
        errors.append("wrong guard schema")
    if guard.get("memory_max_bytes") != 96 * 1024**3 or guard.get("memory_swap_max_bytes") != 0:
        errors.append("guard lacks MemoryMax=96G/MemorySwapMax=0")
    if guard.get("mem_available_bytes", 0) < 64 * 1024**3:
        errors.append("guard MemAvailable below 64 GiB")
    for field, passed in (guard.get("checks") or {}).items():
        if passed is not True:
            errors.append(f"guard check failed: {field}")

    start = _one(events, "service_start", errors)
    ready = _one(events, "service_ready", errors)
    end = _one(events, "service_end", errors)
    mode = ready.get("service_mode") if ready is not None else None
    if mode not in {"baseline", "lazy", "preloaded"}:
        errors.append("service mode missing or invalid")
    gpu_duty_required = bool(ready and ready.get("gpu_duty_required") is True)
    gpu_sample_events = [event for event in events if event.get("event") == "gpu_duty_sample"]
    gpu_sampler_errors = [event for event in events if event.get("event") == "gpu_duty_sampler_error"]
    gpu_sampler_end = None
    if gpu_duty_required:
        _one(events, "gpu_duty_sampler_start", errors)
        gpu_sampler_end = _one(events, "gpu_duty_sampler_end", errors)
        if gpu_sampler_errors:
            errors.append("GPU duty sampler recorded an error")
        if not gpu_sample_events:
            errors.append("GPU duty sampler produced no samples")
        if (
            gpu_sampler_end is not None
            and gpu_sampler_end.get("sample_count") != len(gpu_sample_events)
        ):
            errors.append("GPU duty sampler count mismatch")
    prewarm_events = [event for event in events if event.get("event") == "shared_prewarm_end"]
    server_events = sorted(
        [event for event in events if event.get("event") == "request_server_end"],
        key=lambda event: event.get("request_index", 0),
    )
    client_events = sorted(
        [event for event in events if event.get("event") == "request_client_end"],
        key=lambda event: event.get("request_index", 0),
    )
    if len(server_events) != 4 or len(client_events) != 4:
        errors.append("need exactly four server and four client request events")
    if any(event.get("event") in {"benchmark_error", "request_server_error"} for event in events):
        errors.append("benchmark recorded an error event")
    if ready is not None:
        config = ready.get("config") or {}
        if config.get("moe_top_k") != 16 or config.get("num_routed_experts") != 896 or config.get("num_shared_experts") != 2:
            errors.append("service model expert contract changed")
        initial = _nested(ready, "resident_backends", "shared_resident") or {}
        if mode == "baseline":
            if initial.get("resident_bytes") != 0 or initial.get("enabled") is not False:
                errors.append("baseline service must have disabled empty shared cache")
            if prewarm_events:
                errors.append("baseline service must not prewarm")
        elif mode == "lazy":
            if initial.get("resident_bytes") != 0 or initial.get("enabled") is not True:
                errors.append("lazy service must publish ready with enabled empty shared cache")
            if prewarm_events:
                errors.append("lazy service must not prewarm")
        elif mode == "preloaded":
            if (
                initial.get("resident_bytes") != REQUIRED_SHARED_BYTES
                or initial.get("entries") != 402
                or initial.get("layers") != 67
                or initial.get("capacity_rejections") != 0
            ):
                errors.append("preloaded service published ready before full shared residency")
            if len(prewarm_events) != 1:
                errors.append("preloaded service needs exactly one prewarm event")

    rows = []
    for index, request in enumerate(manifest["requests"], start=1):
        if index > len(server_events) or index > len(client_events):
            break
        server = server_events[index - 1]
        client = client_events[index - 1]
        oracle = request["oracle"]
        label = request["phase"]
        if server.get("request_index") != index or server.get("phase") != label:
            errors.append(f"{label} server ordering mismatch")
        if client.get("request_index") != index or client.get("phase") != label:
            errors.append(f"{label} client ordering mismatch")
        for observed, expected, field in (
            (server.get("input_token_ids"), oracle["input_token_ids"], "input ids"),
            (server.get("completion_token_ids"), oracle["completion_token_ids"], "completion ids"),
            (server.get("completion_text"), oracle["completion_text"], "completion text"),
            (server.get("finish_reason"), oracle["finish_reason"], "finish reason"),
            (client.get("response_text"), oracle["completion_text"], "client text"),
            (client.get("finish_reason"), oracle["finish_reason"], "client finish"),
        ):
            if observed != expected:
                errors.append(f"{label} {field} differs from oracle")
        before_io = server.get("runtime_io_before")
        after_io = server.get("runtime_io_after")
        if not _swap_ok(before_io) or not _swap_ok(after_io):
            errors.append(f"{label} process/cgroup swap is nonzero")
        swap_before = _nested(before_io, "system_memory", "values", "swap_free_bytes")
        swap_after = _nested(after_io, "system_memory", "values", "swap_free_bytes")
        if not isinstance(swap_before, int) or not isinstance(swap_after, int) or swap_after < swap_before:
            errors.append(f"{label} global SwapFree decreased or unavailable")
        cuda_after = server.get("cuda_moe_after") or {}
        cuda_delta = server.get("cuda_moe_delta") or {}
        if cuda_after.get("active") is not True or cuda_after.get("sync_fallbacks") != 0:
            errors.append(f"{label} CUDA MoE inactive or fallback")
        if not isinstance(cuda_delta.get("calls"), int) or cuda_delta["calls"] <= 0:
            errors.append(f"{label} CUDA calls did not increase")
        if not isinstance(cuda_delta.get("routes"), int) or cuda_delta["routes"] <= 0:
            errors.append(f"{label} CUDA routes did not increase")
        before = _nested(server, "resident_backends_before", "shared_resident") or {}
        after = _nested(server, "resident_backends_after", "shared_resident") or {}
        structural = _nested(server, "resident_backends_after", "structural_pruning") or {}
        if structural.get("active_layers") != EXPECTED_ACTIVE or structural.get("shared_experts_kept") != 2:
            errors.append(f"{label} structural 68-layer contract failed")
        if mode == "baseline":
            if after.get("enabled") is not False or after.get("resident_bytes") != 0:
                errors.append(f"{label} baseline unexpectedly enabled shared cache")
        else:
            if after.get("resident_bytes") != REQUIRED_SHARED_BYTES or after.get("layers") != 67 or after.get("capacity_rejections") != 0:
                errors.append(f"{label} shared cache capacity/layer contract failed")
        lazy_cold = mode == "lazy" and index == 1
        stable_resident = mode == "preloaded" or (mode == "lazy" and index > 1)
        if lazy_cold:
            if before.get("resident_bytes") != 0 or after.get("admissions") != 402 or after.get("misses") != 402:
                errors.append("cold request did not perform exactly one shared-cache admission")
        elif stable_resident:
            for field in ("resident_bytes", "admissions", "misses", "admission_bytes"):
                if before.get(field) != after.get(field):
                    errors.append(f"{label} shared cache unexpectedly changed {field}")
            if after.get("hits", 0) <= before.get("hits", 0):
                errors.append(f"{label} shared cache hits did not increase")
            copy_before = before.get("copy_s")
            copy_after = after.get("copy_s")
            if (
                not isinstance(copy_before, (int, float))
                or not isinstance(copy_after, (int, float))
                or copy_after < copy_before
            ):
                errors.append(f"{label} shared cache copy_s decreased or unavailable")
        total = server.get("server_total_ns", 0) / 1e9
        ttft = server.get("server_ttft_ns", 0) / 1e9
        tokens = len(server.get("completion_token_ids") or [])
        request_gpu_samples = [
            event.get("gpu")
            for event in gpu_sample_events
            if isinstance(event.get("gpu"), dict)
            and isinstance(client.get("started_monotonic_ns"), int)
            and isinstance(client.get("ended_monotonic_ns"), int)
            and client["started_monotonic_ns"] <= event.get("monotonic_ns", -1)
            <= client["ended_monotonic_ns"]
        ]
        gpu_duty = gpu_duty_telemetry.summarize_samples(request_gpu_samples)
        if gpu_duty_required:
            minimum_samples = max(3, int(total * 0.5))
            if gpu_duty["sample_count"] < minimum_samples:
                errors.append(
                    f"{label} GPU duty coverage too low: "
                    f"{gpu_duty['sample_count']} < {minimum_samples}"
                )
        decode_tps = (tokens - 1) / (total - ttft) if tokens > 1 and total > ttft else None
        e2e_tps = tokens / total if tokens and total > 0 else None
        read_bytes = _counter(server.get("runtime_io_delta") or {}, "read_bytes")
        logical_rchar = _counter(server.get("runtime_io_delta") or {}, "rchar")
        preload = _nested(server, "phase_time_delta_s", "preload_wait")
        cgroup_peak = _snapshot_value(after_io, "cgroup_v2_memory", "peak_bytes")
        cgroup_current = _snapshot_value(after_io, "cgroup_v2_memory", "current_bytes")
        cgroup_swap = _snapshot_value(after_io, "cgroup_v2_memory", "swap_current_bytes")
        process_hwm = _snapshot_value(after_io, "process_memory", "vm_hwm_bytes")
        process_swap = _snapshot_value(after_io, "process_memory", "vm_swap_bytes")
        if not all(isinstance(value, int) for value in (
            read_bytes, logical_rchar, cgroup_peak, cgroup_current,
            cgroup_swap, process_hwm, process_swap,
        )):
            errors.append(f"{label} required I/O or memory evidence unavailable")
        baseline = request["fresh_child_baseline"]
        rows.append({
            "request_index": index,
            "phase": label,
            "input_tokens": len(server.get("input_token_ids") or []),
            "output_tokens": tokens,
            "ttft_seconds": ttft,
            "total_seconds": total,
            "decode_tps": decode_tps,
            "e2e_output_tps": e2e_tps,
            "physical_read_bytes_approx": read_bytes,
            "physical_read_bytes_per_token": read_bytes / tokens if isinstance(read_bytes, int) and tokens else None,
            "logical_rchar": logical_rchar,
            "logical_rchar_per_token": logical_rchar / tokens if isinstance(logical_rchar, int) and tokens else None,
            "preload_wait_seconds": preload,
            "cgroup_memory_current_bytes": cgroup_current,
            "cgroup_memory_peak_bytes": cgroup_peak,
            "process_hwm_bytes": process_hwm,
            "process_swap_bytes": process_swap,
            "cgroup_swap_bytes": cgroup_swap,
            "shared_resident_bytes": after.get("resident_bytes"),
            "shared_admissions": after.get("admissions"),
            "shared_admission_bytes": after.get("admission_bytes"),
            "shared_misses": after.get("misses"),
            "shared_miss_bytes": after.get("miss_bytes"),
            "shared_hits": after.get("hits"),
            "shared_hit_bytes": after.get("hit_bytes"),
            "shared_copy_seconds": after.get("copy_s"),
            "shared_copy_delta_seconds": (
                after.get("copy_s") - before.get("copy_s")
                if isinstance(after.get("copy_s"), (int, float))
                and isinstance(before.get("copy_s"), (int, float))
                else None
            ),
            "gpu_duty": gpu_duty,
            "shared_hit_delta": after.get("hits", 0) - before.get("hits", 0),
            "shared_admission_delta": after.get("admissions", 0) - before.get("admissions", 0),
            "decode_tps_ratio_vs_fresh": decode_tps / baseline["decode_tps"] if decode_tps else None,
            "e2e_tps_ratio_vs_fresh": e2e_tps / baseline["e2e_output_tps"] if e2e_tps else None,
            "read_ratio_vs_fresh": ((read_bytes / tokens) / baseline["physical_read_bytes_per_token"]) if isinstance(read_bytes, int) and tokens else None,
            "preload_ratio_vs_fresh": preload / baseline["preload_wait_seconds"] if isinstance(preload, (int, float)) else None,
        })

    production_rows = rows if mode == "preloaded" else rows[1:]
    persistent = bool(
        mode in {"lazy", "preloaded"}
        and len(production_rows) == (4 if mode == "preloaded" else 3)
        and all(
            row["shared_admission_delta"] == 0 and row["shared_hit_delta"] > 0
            for row in production_rows
        )
    )
    warm_e2e = [row["e2e_tps_ratio_vs_fresh"] for row in production_rows if row["e2e_tps_ratio_vs_fresh"] is not None]
    warm_decode = [row["decode_tps_ratio_vs_fresh"] for row in production_rows if row["decode_tps_ratio_vs_fresh"] is not None]
    warm_read = [row["read_ratio_vs_fresh"] for row in production_rows if row["read_ratio_vs_fresh"] is not None]
    expected_production = 4 if mode == "preloaded" else 3
    promote = bool(
        mode == "preloaded" and not errors and persistent
        and len(warm_e2e) == expected_production and len(warm_decode) == expected_production
        and min(warm_e2e) >= 1.05 and min(warm_decode) >= 1.05
        and len(warm_read) == expected_production and max(warm_read) <= 0.95
    )
    prewarm = prewarm_events[0] if len(prewarm_events) == 1 else None
    prewarm_delta = (prewarm or {}).get("runtime_io_delta") or {}
    return {
        "schema": "deltafin.prune-shared-service-verification.v1",
        "service_mode": mode,
        "gpu_duty": {
            "required": gpu_duty_required,
            "sample_count": len(gpu_sample_events),
            "sampler_errors": [event.get("error") for event in gpu_sampler_errors],
        },
        "startup_to_ready_seconds": (
            ready.get("startup_to_ready_ns") / 1e9
            if ready is not None and isinstance(ready.get("startup_to_ready_ns"), int)
            else None
        ),
        "prewarm": {
            "elapsed_seconds": (
                (prewarm.get("ended_monotonic_ns") - prewarm.get("started_monotonic_ns")) / 1e9
                if prewarm is not None
                and isinstance(prewarm.get("started_monotonic_ns"), int)
                and isinstance(prewarm.get("ended_monotonic_ns"), int)
                else None
            ),
            "physical_read_bytes_approx": _counter(prewarm_delta, "read_bytes"),
            "logical_rchar": _counter(prewarm_delta, "rchar"),
            "shared_resident": (prewarm or {}).get("shared_resident"),
        },
        "valid": not errors,
        "errors": errors,
        "requests": rows,
        "gates": {
            "cache_persistent_production_requests": persistent,
            "warm_e2e_all_gain_at_least_5_percent": len(warm_e2e) == expected_production and min(warm_e2e) >= 1.05,
            "warm_decode_all_gain_at_least_5_percent": len(warm_decode) == expected_production and min(warm_decode) >= 1.05,
            "warm_read_all_down_at_least_5_percent": len(warm_read) == expected_production and max(warm_read) <= 0.95,
            "promote_production": promote,
        },
        "warm_medians": {
            "decode_tps_ratio_vs_fresh": statistics.median(warm_decode) if warm_decode else None,
            "e2e_tps_ratio_vs_fresh": statistics.median(warm_e2e) if warm_e2e else None,
            "read_ratio_vs_fresh": statistics.median(warm_read) if warm_read else None,
        },
        "service_end_present": end is not None,
        "service_start_present": start is not None,
    }


def markdown(report):
    lines = [
        "# ROUND SUMMARY — pruning shared-resident long service",
        "",
        f"Mode: `{report['service_mode']}`. Status: **{'PROMOTE' if report['gates']['promote_production'] else 'evidence only'}**.",
        f"Startup to ready: `{report['startup_to_ready_seconds']}` seconds.",
        f"Prewarm elapsed: `{report['prewarm']['elapsed_seconds']}` seconds; "
        f"physical read: `{report['prewarm']['physical_read_bytes_approx']}` bytes.",
        "`shared_copy_seconds` is cumulative work, not subtracted from TTFT.",
        "",
        "| request | phase | in/out tok | TTFT s | decode TPS | E2E TPS | read GiB/tok | preload s | peak GiB | resident GiB | admissions | hits |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["requests"]:
        lines.append(
            f"| {row['request_index']} | {row['phase']} | {row['input_tokens']}/{row['output_tokens']} | "
            f"{row['ttft_seconds']:.3f} | "
            f"{row['decode_tps']:.6f} | {row['e2e_output_tps']:.6f} | "
            f"{row['physical_read_bytes_per_token'] / 1024**3:.3f} | "
            f"{row['preload_wait_seconds']:.3f} | "
            f"{row['cgroup_memory_peak_bytes'] / 1024**3:.3f} | "
            f"{row['shared_resident_bytes'] / 1024**3:.3f} | "
            f"{row['shared_admission_delta']} | {row['shared_hit_delta']} |"
        )
    lines.extend([
        "",
        f"Cache persistent for production requests: `{report['gates']['cache_persistent_production_requests']}`.",
        "",
        "## GPU FEED DUTY",
        "",
        f"Required: `{report['gpu_duty']['required']}`; total samples: `{report['gpu_duty']['sample_count']}`.",
        "",
        "| request | phase | samples | SM avg/P50/P95 | SM min/max | <25% | >=80% | power W |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in report["requests"]:
        duty = row["gpu_duty"]
        if duty["sample_count"]:
            lines.append(
                f"| {row['request_index']} | {row['phase']} | {duty['sample_count']} | "
                f"{duty['sm_avg_percent']:.2f}/{duty['sm_p50_percent']:.2f}/{duty['sm_p95_percent']:.2f} | "
                f"{duty['sm_min_percent']:.2f}/{duty['sm_max_percent']:.2f} | "
                f"{duty['sm_below_25_fraction']:.3f} | {duty['sm_at_least_80_fraction']:.3f} | "
                f"{duty['power_avg_watts']:.2f} |"
            )
        else:
            lines.append(f"| {row['request_index']} | {row['phase']} | 0 | - | - | - | - | - |")
    lines.extend([
        "",
        "## AMPLIFICATION",
        "",
        "If promoted: add startup prewarm/ready gate, then test shared + held-out hot Top4 as one added variable.",
        "Rollback: unset `K3_SHARED_RESIDENT_GB`, `K3_REQUIRE_SHARED_RESIDENT_BYTES`, and pruning controls.",
        "",
    ])
    if report["errors"]:
        lines.extend(["## Errors", "", *[f"- {error}" for error in report["errors"]], ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    report = verify(args.root)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    if args.summary:
        args.summary.write_text(markdown(report), encoding="utf-8")
    print(rendered, end="")
    raise SystemExit(0 if report["valid"] else 1)


if __name__ == "__main__":
    main()
