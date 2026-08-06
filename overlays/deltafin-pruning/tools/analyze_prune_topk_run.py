#!/usr/bin/env python3
"""Extract comparable, short-chat Top-K pruning evidence from one event log."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _delta(record: dict, *path: str):
    value = record
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _snapshot_value(event: dict, *path: str):
    """Read one absolute runtime-I/O counter from a point-in-time event."""
    return _delta(event.get("runtime_io") or {}, *path)


def summarize(
    events: list[dict], top_k: int | None = None, adaptive: bool = False,
    structural: bool = False, layer_aware: bool = False,
    allow_quality_early_stop: bool = False,
) -> dict:
    starts = [e for e in events if e.get("event") == "run_start"]
    ends = [e for e in events if e.get("event") == "run_end"]
    prefill = [e for e in events if e.get("event") == "prefill_done"]
    decodes = [e for e in events if e.get("event") == "decode_step"]
    if len(starts) != 1 or len(ends) != 1:
        raise ValueError("need exactly one run_start and one run_end")
    start_config = starts[0].get("config") or {}
    end = ends[0]
    emitted = end.get("emitted_token_ids") or []
    decode_ns = sum(int(e.get("duration_ns") or 0) for e in decodes)
    decode_tokens = sum(len(e.get("emitted_token_ids") or []) for e in decodes)
    # EOS-only or one-token collapse has no stable decode interval. Keep its
    # total forward/I/O evidence, but never divide it into a headline TPS or
    # bytes-per-token comparison.
    performance_comparable = bool(
        len(emitted) > 1 and decode_tokens > 0 and end.get("completion_text")
    )
    runtime = end.get("runtime") or {}
    cuda = runtime.get("cuda_moe") or {}
    adaptive_runtime = runtime.get("adaptive_routing") or {}
    structural_runtime = runtime.get("structural_pruning") or {}
    structural_config = start_config.get("structural_pruning") or {}
    layer_aware_runtime = runtime.get("layer_aware_topk") or {}
    spine_layer_io = runtime.get("spine_layer_io") or {}
    expert_layer_io = runtime.get("expert_layer_io") or {}
    layer_phase = runtime.get("layer_phase") or {}
    shared_resident = runtime.get("shared_resident") or {}
    io = end.get("runtime_io_deltas") or {}
    lifetime = io.get("process_lifetime") or {}
    counters = _delta(lifetime, "process_io", "counters") or {}
    read_bytes = _delta(counters, "read_bytes", "delta")
    rchar = _delta(counters, "rchar", "delta")
    cgroup_swap = _delta(lifetime, "cgroup_v2_memory", "gauges", "swap_current_bytes", "after")
    cgroup_peak = _delta(lifetime, "cgroup_v2_memory", "gauges", "peak_bytes", "after")
    cgroup_current = _delta(lifetime, "cgroup_v2_memory", "gauges", "current_bytes", "after")
    cgroup_anon = _delta(lifetime, "cgroup_v2_memory", "stat", "anon", "after")
    cgroup_file = _delta(lifetime, "cgroup_v2_memory", "stat", "file", "after")
    cgroup_file_refaults = _delta(
        lifetime, "cgroup_v2_memory", "stat", "workingset_refault_file", "delta"
    )
    proc_swap = _delta(lifetime, "process_memory", "vm_swap_bytes", "after")
    mem_available = _delta(lifetime, "system_memory", "mem_available_bytes", "after")
    swap_free_change = _delta(lifetime, "system_memory", "swap_free_bytes", "change")
    # max-new=1 prefill discovery cannot yield a meaningful decode TPS.  Keep
    # prefill physical I/O separate from lifetime I/O, using /proc/<pid>/io
    # read_bytes as its documented physical-I/O approximation.
    prefill_read_start = _snapshot_value(starts[0], "process_io", "values", "read_bytes")
    prefill_read_end = _snapshot_value(prefill[0], "process_io", "values", "read_bytes") if prefill else None
    prefill_rchar_start = _snapshot_value(starts[0], "process_io", "values", "rchar")
    prefill_rchar_end = _snapshot_value(prefill[0], "process_io", "values", "rchar") if prefill else None
    prefill_read_bytes = (
        prefill_read_end - prefill_read_start
        if isinstance(prefill_read_start, int) and isinstance(prefill_read_end, int)
        else None
    )
    prefill_rchar = (
        prefill_rchar_end - prefill_rchar_start
        if isinstance(prefill_rchar_start, int) and isinstance(prefill_rchar_end, int)
        else None
    )
    errors = []
    early_stop = allow_quality_early_stop and end.get("status") == "interrupted"
    if end.get("status") != "ok" and not early_stop:
        errors.append("run status is not ok")
    if not emitted or not end.get("completion_text"):
        errors.append("missing completion")
    if not cuda.get("active") or not cuda.get("calls") or not cuda.get("routes"):
        errors.append("CUDA MoE telemetry inactive or empty")
    configured_top_k = start_config.get("moe_top_k")
    if top_k is not None and configured_top_k != top_k:
        errors.append("event configuration Top-K differs from requested Top-K")
    if start_config.get("base_moe_top_k") != 16:
        errors.append("unexpected base Top-K")
    if start_config.get("num_routed_experts") != 896:
        errors.append("routed-expert inventory changed")
    if start_config.get("num_shared_experts") != 2:
        errors.append("shared-expert count changed")
    if start_config.get("device") != "cuda":
        errors.append("event configuration is not CUDA")
    if adaptive:
        adaptive_config = start_config.get("adaptive_pruning") or {}
        if start_config.get("prune_mode") != "adaptive":
            errors.append("adaptive run mode not recorded")
        if not adaptive_config:
            errors.append("adaptive configuration missing")
        if not adaptive_runtime.get("calls"):
            errors.append("adaptive router telemetry empty")
        selected_min = adaptive_runtime.get("selected_k_min")
        selected_max = adaptive_runtime.get("selected_k_max")
        if selected_min is None or selected_max is None:
            errors.append("adaptive selected-K range missing")
        elif adaptive_config and not (
            int(adaptive_config.get("min_k", 0)) <= selected_min <= selected_max <= 16
        ):
            errors.append("adaptive selected-K outside declared range")
    if structural:
        if start_config.get("prune_mode") not in {"structural", "structural_topk", "structural_layer_topk"}:
            errors.append("structural run mode not recorded")
        if not structural_config:
            errors.append("structural configuration missing")
        elif structural_config.get("total_layers") != 93:
            errors.append("structural plan has unexpected layer count")
        elif not structural_config.get("active"):
            errors.append("structural plan is inactive")
        if not structural_runtime.get("active"):
            errors.append("structural runtime telemetry inactive")
        skipped = structural_config.get("skipped_layers") or []
        if skipped and not structural_runtime.get("layer_skip_calls"):
            errors.append("structural layer skips were planned but not observed")
        streamed = set(structural_runtime.get("streamed_spine_read_layers") or [])
        if streamed.intersection(skipped):
            errors.append("streamed spine reads observed for skipped layers")
        if not structural_runtime.get("active_layer_calls"):
            errors.append("structural active decoder layers were not observed")
    if layer_aware:
        if start_config.get("prune_mode") != "structural_layer_topk":
            errors.append("layer-aware run mode not recorded")
        if not layer_aware_runtime.get("active"):
            errors.append("layer-aware router telemetry inactive")
        if not layer_aware_runtime.get("calls_by_layer"):
            errors.append("layer-aware per-layer calls empty")
        routes_by_k = layer_aware_runtime.get("routes_by_k") or {}
        if not routes_by_k.get("16") or not any(key != "16" for key in routes_by_k):
            errors.append("layer-aware route split not observed")
    if start_config.get("layer_io_telemetry"):
        if not spine_layer_io.get("enabled"):
            errors.append("spine per-layer I/O telemetry missing")
        if not expert_layer_io.get("enabled"):
            errors.append("expert per-layer I/O telemetry missing")
        if not layer_phase.get("enabled"):
            errors.append("per-layer phase telemetry missing")
        active_layers = structural_runtime.get("active_layers") or []
        active_count = len(active_layers)
        # K3 block 0 is dense; routed-expert fetch evidence begins at block 1.
        active_moe_count = sum(int(layer) != 0 for layer in active_layers)
        if structural and active_count:
            for label, evidence, expected in (
                ("spine", spine_layer_io, active_count),
                ("expert", expert_layer_io, active_moe_count),
                ("phase", layer_phase, active_count),
            ):
                observed = len(evidence.get("by_layer") or {})
                if observed != expected:
                    errors.append(
                        f"{label} per-layer telemetry count {observed} "
                        f"differs from expected layer count {expected}"
                    )
    required_shared_bytes = int(
        start_config.get("required_shared_resident_bytes") or 0
    )
    if required_shared_bytes:
        if not shared_resident.get("enabled"):
            errors.append("required shared residency is inactive")
        if int(shared_resident.get("resident_bytes") or 0) != required_shared_bytes:
            errors.append("shared resident bytes differ from requirement")
        if int(shared_resident.get("capacity_rejections") or 0):
            errors.append("shared resident capacity rejection observed")
        active_moe_count = sum(
            int(layer) != 0
            for layer in (structural_runtime.get("active_layers") or [])
        )
        if structural and int(shared_resident.get("layers") or 0) != active_moe_count:
            errors.append("shared resident layer count differs from active MoE layers")
    if cuda.get("sync_fallbacks", 0):
        errors.append("CUDA MoE sync fallback observed")
    if cgroup_swap not in (0, None) or proc_swap not in (0, None):
        errors.append("process/cgroup swap observed")
    if swap_free_change is not None and swap_free_change < 0:
        errors.append("system SwapFree decreased")
    return {
        "schema": "deltafin.prune_topk_summary.v1",
        "top_k": top_k,
        "event_config": {key: start_config.get(key) for key in ("moe_top_k", "base_moe_top_k", "num_routed_experts", "num_shared_experts", "device", "approx", "prune_mode", "adaptive_pruning", "layer_aware_topk", "structural_pruning", "layer_io_telemetry", "shared_resident", "required_shared_resident_bytes")},
        "semantic_contract": "chat-short; manual/rule acceptance required",
        "status": end.get("status"),
        "quality_early_stop_accepted": early_stop,
        "completion_text": end.get("completion_text"),
        "completion_token_ids": end.get("completion_token_ids"),
        "output_tokens": len(emitted),
        "performance_comparable": performance_comparable,
        "ttft_seconds": (float(prefill[0].get("duration_ns")) / 1e9 if prefill else None),
        "prefill_physical_read_bytes": prefill_read_bytes,
        "prefill_logical_rchar": prefill_rchar,
        "decode_physical_read_bytes": (
            read_bytes - prefill_read_bytes
            if isinstance(read_bytes, int) and isinstance(prefill_read_bytes, int)
            else None
        ),
        "total_seconds": float(end.get("duration_ns") or 0) / 1e9,
        "phase_seconds": end.get("phase_seconds") or {},
        "decode_tps": (
            decode_tokens / (decode_ns / 1e9)
            if performance_comparable and decode_ns else None
        ),
        "physical_read_bytes": read_bytes,
        "total_physical_read_bytes": read_bytes,
        "physical_read_bytes_per_token": (
            read_bytes / len(emitted)
            if performance_comparable and read_bytes is not None else None
        ),
        "logical_rchar": rchar,
        "cgroup_memory_peak_bytes": cgroup_peak,
        "cgroup_memory_current_bytes": cgroup_current,
        "cgroup_anon_bytes": cgroup_anon,
        "cgroup_file_bytes": cgroup_file,
        "cgroup_file_refaults": cgroup_file_refaults,
        "mem_available_after_bytes": mem_available,
        "cuda_moe": {key: cuda.get(key) for key in ("active", "calls", "routes", "hits", "misses", "uploads", "capacity", "sync_fallbacks")},
        "adaptive_routing": adaptive_runtime if adaptive else None,
        "layer_aware_topk": layer_aware_runtime if layer_aware else None,
        "structural_pruning": structural_runtime if structural else None,
        "spine_layer_io": spine_layer_io or None,
        "expert_layer_io": expert_layer_io or None,
        "layer_phase": layer_phase or None,
        "shared_resident": shared_resident or None,
        "swap": {"cgroup_bytes": cgroup_swap, "process_bytes": proc_swap, "system_free_change_bytes": swap_free_change},
        "valid_resource_and_cuda_gates": not errors,
        "gate_errors": errors,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("events_jsonl", type=Path)
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--adaptive", action="store_true")
    ap.add_argument("--structural", action="store_true")
    ap.add_argument("--layer-aware", action="store_true")
    ap.add_argument("--allow-quality-early-stop", action="store_true",
                    help="manual semantic acceptance after SIGINT checkpoint")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    events = [json.loads(line) for line in args.events_jsonl.read_text().splitlines() if line.strip()]
    if args.adaptive and args.structural:
        ap.error("--adaptive and --structural are mutually exclusive")
    if args.layer_aware and not args.structural:
        ap.error("--layer-aware requires --structural")
    result = summarize(
        events, args.top_k, adaptive=args.adaptive, structural=args.structural,
        layer_aware=args.layer_aware,
        allow_quality_early_stop=args.allow_quality_early_stop,
    )
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
