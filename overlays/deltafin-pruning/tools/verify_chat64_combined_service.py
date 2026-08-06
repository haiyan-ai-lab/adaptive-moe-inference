#!/usr/bin/env python3
"""Summarize and fail-close the chat64 combined-service discovery."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
import chat64_combined_service_contract as contract


EXPECTED_SHARED_BYTES = 8_326_047_744
EXPECTED_SHARED_ENTRIES = 378
EXPECTED_SHARED_LAYERS = 63
MAX_GLOBAL_SWAP_JITTER = 512 * 1024**2


def _nested(value, *keys):
    for key in keys:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _counter(delta, field):
    value = _nested(delta, "process_io", "counters", field)
    return value.get("delta") if isinstance(value, dict) and value.get("available") is True else None


def _events(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def _metric(event):
    total = event.get("server_total_ns", 0) / 1e9
    ttft = event.get("server_ttft_ns", 0) / 1e9
    tokens = len(event.get("completion_token_ids") or [])
    return {
        "output_tokens": tokens,
        "finish_reason": event.get("finish_reason"),
        "ttft_seconds": ttft,
        "total_seconds": total,
        "decode_tps": ((tokens - 1) / (total - ttft) if tokens > 1 and total > ttft else None),
        "e2e_tps": (tokens / total if tokens and total > 0 else None),
        "physical_read_bytes": _counter(event.get("runtime_io_delta") or {}, "read_bytes"),
        "logical_rchar": _counter(event.get("runtime_io_delta") or {}, "rchar"),
        "preload_wait_seconds": _nested(event, "phase_time_delta_s", "preload_wait"),
        "spec_stats": event.get("spec_stats_delta"),
        "completion_token_ids": event.get("completion_token_ids"),
        "completion_text": event.get("completion_text"),
    }


def verify(root):
    root = Path(root)
    manifest = contract.validate_manifest(json.loads((root / "manifest.json").read_text(encoding="utf-8")))
    guard = json.loads((root / "guard.json").read_text(encoding="utf-8"))
    events = _events(root / "events.jsonl")
    errors = []
    warnings = []
    if guard.get("memory_max_bytes") != 100 * 1024**3 or guard.get("memory_swap_max_bytes") != 0:
        errors.append("guard lacks MemoryMax=100G/MemorySwapMax=0")
    if guard.get("mem_available_bytes", 0) < 48 * 1024**3:
        errors.append("guard MemAvailable below 48 GiB")
    if any(event.get("event") == "benchmark_error" for event in events):
        errors.append("benchmark_error recorded")
    ready = next((event for event in events if event.get("event") == "service_ready"), None)
    end = next((event for event in events if event.get("event") == "service_end"), None)
    prewarm = next((event for event in events if event.get("event") == "shared_prewarm_end"), None)
    if ready is None or prewarm is None or end is None:
        errors.append("service lifecycle evidence incomplete")
    if ready is not None:
        cfg = ready.get("config") or {}
        if cfg.get("profile") != "chat64_v1" or cfg.get("moe_top_k") != 16:
            errors.append("chat64/Top16 contract changed")
        if cfg.get("num_routed_experts") != 896 or cfg.get("num_shared_experts") != 2:
            errors.append("expert-count contract changed")
        shared = _nested(ready, "resident_backends", "shared_resident") or {}
        if (
            shared.get("resident_bytes") != EXPECTED_SHARED_BYTES
            or shared.get("entries") != EXPECTED_SHARED_ENTRIES
            or shared.get("layers") != EXPECTED_SHARED_LAYERS
            or shared.get("capacity_rejections") != 0
        ):
            errors.append("shared cache not fully resident before ready")
        prefix = _nested(ready, "resident_backends", "prefix_state_cache") or {}
        if not prefix.get("enabled") or not prefix.get("ready") or prefix.get("tokens") != 7:
            errors.append("prefix state cache not ready before service")

    server_events = [event for event in events if event.get("event") == "request_server_end"]
    gates = [event for event in events if event.get("event") == "paired_quality_gate"]
    audits = [event for event in events if event.get("event") == "prompt_contract_audit"]
    expected_domains = len(manifest["requests"])
    t1_only = manifest.get("run_mode") == "t1-only"
    if len(audits) != expected_domains or any(event.get("prefix_match") is not True for event in audits):
        errors.append(f"{expected_domains} prompt/prefix audits required")
    rows = []
    aggregate_spec = {key: 0 for key in ("passes", "drafted", "accepted", "emitted", "full_accepts", "nodraft", "replays", "reruns")}
    for gate in gates:
        domain = gate.get("domain")
        manifest_request = next(item for item in manifest["requests"] if item["domain"] == domain)
        matching = [event for event in server_events if event.get("phase") in {f"{domain}-t1", f"{domain}-t2"}]
        by_phase = {event.get("phase", "").rsplit("-", 1)[-1]: event for event in matching}
        candidate_mode = "t1" if t1_only else manifest_request.get("candidate_mode", "t2")
        expected_phases = {candidate_mode} if manifest_request.get("t1_oracle") else ({"t1"} if t1_only else {"t1", "t2"})
        if set(by_phase) != expected_phases:
            errors.append(f"{domain} paired request evidence missing")
            continue
        if manifest_request.get("t1_oracle"):
            t1_event, candidate_event = None, by_phase[candidate_mode]
        elif t1_only:
            t1_event, candidate_event = by_phase["t1"], by_phase["t1"]
        else:
            t1_event, candidate_event = by_phase["t1"], by_phase["t2"]
        if not t1_only and (gate.get("exact_token_ids") is not True or gate.get("exact_text") is not True):
            errors.append(f"{domain} T2 differs from T1 oracle")
        if gate.get("semantic_smoke_pass") is not True:
            errors.append(f"{domain} semantic smoke failed: {gate.get('semantic_errors')}")
        runtime_events = (("t1", candidate_event),) if t1_only else (((candidate_mode, candidate_event),) if t1_event is None else (("t1", t1_event), ("t2", candidate_event)))
        for label, event in runtime_events:
            before = event.get("runtime_io_before") or {}
            after = event.get("runtime_io_after") or {}
            if _nested(before, "process_memory", "values", "vm_swap_bytes") != 0 or _nested(after, "process_memory", "values", "vm_swap_bytes") != 0:
                errors.append(f"{domain}-{label} process swap nonzero")
            if _nested(before, "cgroup_v2_memory", "values", "swap_current_bytes") != 0 or _nested(after, "cgroup_v2_memory", "values", "swap_current_bytes") != 0:
                errors.append(f"{domain}-{label} cgroup swap nonzero")
            swap_before = _nested(before, "system_memory", "values", "swap_free_bytes")
            swap_after = _nested(after, "system_memory", "values", "swap_free_bytes")
            if isinstance(swap_before, int) and isinstance(swap_after, int) and swap_before - swap_after > MAX_GLOBAL_SWAP_JITTER:
                errors.append(f"{domain}-{label} global SwapFree fell by more than 512 MiB")
            cuda = event.get("cuda_moe_after") or {}
            if cuda.get("active") is not True or cuda.get("sync_fallbacks") != 0:
                errors.append(f"{domain}-{label} CUDA inactive/fallback")
            if cuda.get("prefill_grouped_active") is not True or cuda.get("prefill_grouped_failclosed") != 0:
                errors.append(f"{domain}-{label} grouped prefill inactive/failclosed")
            layers = cuda.get("prefill_grouped_layers") or {}
            if len(layers) != EXPECTED_SHARED_LAYERS:
                errors.append(f"{domain}-{label} grouped layer count != 63")
            shared_before = _nested(event, "resident_backends_before", "shared_resident") or {}
            shared_after = _nested(event, "resident_backends_after", "shared_resident") or {}
            for field in ("resident_bytes", "entries", "layers", "admissions", "misses", "copy_s"):
                if shared_before.get(field) != shared_after.get(field):
                    errors.append(f"{domain}-{label} shared resident changed {field} after ready")
            prefix_before = _nested(event, "resident_backends_before", "prefix_state_cache") or {}
            prefix_after = _nested(event, "resident_backends_after", "prefix_state_cache") or {}
            if prefix_after.get("hits", 0) - prefix_before.get("hits", 0) != 1 or prefix_after.get("misses") != prefix_before.get("misses"):
                errors.append(f"{domain}-{label} prefix cache did not hit exactly once")
        t1 = _metric(t1_event) if t1_event is not None else {
            "output_tokens": len(manifest_request["t1_oracle"]["completion_token_ids"]),
            "finish_reason": manifest_request["t1_oracle"]["finish_reason"],
            "completion_token_ids": manifest_request["t1_oracle"]["completion_token_ids"],
            "completion_text": manifest_request["t1_oracle"]["completion_text"],
            "ttft_seconds": None, "total_seconds": None, "decode_tps": None,
            "e2e_tps": None, "physical_read_bytes": None, "logical_rchar": None,
            "preload_wait_seconds": None, "spec_stats": None,
        }
        t2 = _metric(candidate_event)
        for key, value in (t2.get("spec_stats") or {}).items():
            if key in aggregate_spec and isinstance(value, int):
                aggregate_spec[key] += value
        rows.append({
            "domain": domain,
            "candidate_mode": candidate_mode,
            "semantic_smoke_pass": gate.get("semantic_smoke_pass"),
            "exact_t2_vs_t1": None if t1_only else gate.get("exact_token_ids") is True and gate.get("exact_text") is True,
            "t1": t1,
            "t2": t2,
            "t2_decode_ratio": (t2["decode_tps"] / t1["decode_tps"] if t1.get("decode_tps") and t2["decode_tps"] else None),
            "t2_e2e_ratio": (t2["e2e_tps"] / t1["e2e_tps"] if t1.get("e2e_tps") and t2["e2e_tps"] else None),
        })
    if len(gates) < expected_domains:
        errors.append(f"quality funnel stopped after {len(gates)} of {expected_domains} domains")
    if not t1_only and (aggregate_spec["passes"] <= 0 or aggregate_spec["drafted"] <= 0):
        warnings.append("T2 found no usable n-gram speculation signal")
    if not t1_only and aggregate_spec["accepted"] <= 0:
        warnings.append("T2 accepted no draft tokens; do not promote T2 for speed")
    summary = {
        "schema": "deltafin.chat64-combined-service-summary.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "combined-t1-quality-pilot" if t1_only else "combined-discovery",
        "baseline_scope": "chat64_v1 T1; Full93 is semantic-only comparison",
        "passed": not errors,
        "completed_domains": len(gates),
        "requested_domains": expected_domains,
        "errors": errors,
        "warnings": warnings,
        "startup_to_ready_seconds": (ready.get("startup_to_ready_ns", 0) / 1e9 if ready else None),
        "shared_resident": (_nested(ready, "resident_backends", "shared_resident") if ready else None),
        "prefix_state_cache": (_nested(ready, "resident_backends", "prefix_state_cache") if ready else None),
        "aggregate_spec_stats": aggregate_spec,
        "rows": rows,
    }
    return summary


def markdown(summary):
    lines = [
        "# Chat64 combined service ROUND_SUMMARY",
        "",
        f"- Classification: `{summary['classification']}`",
        f"- Passed: `{str(summary['passed']).lower()}`",
        f"- Exact baseline: `{summary['baseline_scope']}`",
        f"- Domains completed: `{summary['completed_domains']}/{summary['requested_domains']}`",
        f"- Startup to ready: `{summary['startup_to_ready_seconds']}` seconds",
        f"- Spec aggregate: `{json.dumps(summary['aggregate_spec_stats'], ensure_ascii=False)}`",
        "",
        "## Results",
        "",
        "| Domain | exact | semantic | T1 tokens | Candidate decode ratio | Candidate E2E ratio | Answer |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in summary["rows"]:
        answer = (row["t2"].get("completion_text") or "").replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {row['domain']} | {row['exact_t2_vs_t1']} | {row['semantic_smoke_pass']} | "
            f"{row['t1']['output_tokens']} | {row['t2_decode_ratio']} | {row['t2_e2e_ratio']} | {answer} |"
        )
    if summary["errors"]:
        lines += ["", "## Errors", ""] + [f"- {item}" for item in summary["errors"]]
    if summary["warnings"]:
        lines += ["", "## Warnings", ""] + [f"- {item}" for item in summary["warnings"]]
    lines += ["", "## AMPLIFICATION", "", "Only promote after five-domain pass and three paired repetitions. If failed, remove one suspect increment and rerun the failing domain only.", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown", required=True)
    args = parser.parse_args(argv)
    summary = verify(args.root)
    Path(args.output).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    Path(args.markdown).write_text(markdown(summary), encoding="utf-8")
    return 0 if summary["passed"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
