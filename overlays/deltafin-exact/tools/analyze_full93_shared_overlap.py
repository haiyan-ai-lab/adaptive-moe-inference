#!/usr/bin/env python3
"""Audit and summarize full93 shared residency/overlap A/B evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


EXPECTED_RESIDENT_BYTES = 12_158_672_896
EXPECTED_ENTRIES = 552
EXPECTED_LAYERS = 92
MEMORY_MAX_BYTES = 100 * 1024**3


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ratio(candidate, baseline):
    return float(candidate) / float(baseline)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    campaign = args.campaign
    rows = {}
    for path in sorted(campaign.glob("run-*/result.json")):
        record = load(path)
        rows[record["config_name"]] = record
    missing = {"sequential", "resident-overlap"} - set(rows)
    if missing:
        raise SystemExit("missing configurations: " + ", ".join(sorted(missing)))
    baseline = rows["sequential"]
    candidate = rows["resident-overlap"]
    errors = []
    for name, record in rows.items():
        parsed = record["parsed"]
        runtime = parsed["runner_runtime"]
        config = parsed["runner_config"]
        memory = parsed["runtime_io_run_end"]["cgroup_v2_memory"]["values"]
        guard = load(Path(record["artifacts"]["run_dir"]) / "guard.json")
        if not record.get("valid") or not record.get("output_match"):
            errors.append(f"{name}: invalid or oracle mismatch")
        if (config.get("moe_top_k"), config.get("num_routed_experts"),
                config.get("num_shared_experts")) != (16, 896, 2):
            errors.append(f"{name}: full MoE contract changed")
        if config.get("dtype") != "torch.float32" or config.get("approx") is not False:
            errors.append(f"{name}: precision contract changed")
        if not runtime["cuda_moe"].get("active"):
            errors.append(f"{name}: CUDA MoE inactive")
        if runtime["cuda_moe"].get("prefill_grouped_failclosed") != 0:
            errors.append(f"{name}: grouped Prefill failclosed")
        if parsed.get("process_vm_swap_bytes") != 0 or memory.get("swap_current_bytes") != 0:
            errors.append(f"{name}: process/cgroup swap nonzero")
        if memory.get("peak_bytes", MEMORY_MAX_BYTES + 1) > MEMORY_MAX_BYTES:
            errors.append(f"{name}: cgroup memory peak exceeded 100 GiB")
        if guard.get("memory_max_bytes") != MEMORY_MAX_BYTES:
            errors.append(f"{name}: MemoryMax is not 100 GiB")
        if guard.get("memory_swap_max_bytes") != 0:
            errors.append(f"{name}: MemorySwapMax is not zero")
        shared = runtime["int8_shared_experts"]
        for field in (
            "runtime_failures", "stage_bind_failures",
            "stage_stale_rejections", "stage_fence_failures",
            "stage_fence_sync_fallbacks",
        ):
            if shared.get(field) != 0:
                errors.append(f"{name}: shared {field}={shared.get(field)}")
        if shared.get("packed_operator_calls", 0) <= 0:
            errors.append(f"{name}: packed shared operator inactive")

    cruntime = candidate["parsed"]["runner_runtime"]
    cshared = cruntime["int8_shared_experts"]
    resident = cruntime["shared_resident"]
    for field, expected in (
        ("resident_bytes", EXPECTED_RESIDENT_BYTES),
        ("entries", EXPECTED_ENTRIES),
        ("layers", EXPECTED_LAYERS),
    ):
        if resident.get(field) != expected:
            errors.append(
                f"candidate: shared resident {field}={resident.get(field)} "
                f"expected {expected}"
            )
    if resident.get("capacity_rejections") != 0:
        errors.append("candidate: shared resident capacity rejection")
    if cshared.get("overlap_calls", 0) <= 0:
        errors.append("candidate: overlap path inactive")
    if cshared.get("overlap_waits") != cshared.get("overlap_calls"):
        errors.append("candidate: overlap wait/call mismatch")
    if cshared.get("overlap_failures") != 0:
        errors.append("candidate: overlap failure")

    bp = baseline["parsed"]
    cp = candidate["parsed"]
    metrics = {
        "ttft_ratio": ratio(cp["prefill_s"], bp["prefill_s"]),
        "steady_tps_ratio": ratio(cp["steady_tps"], bp["steady_tps"]),
        "total_ratio": ratio(cp["inference_s"], bp["inference_s"]),
        "physical_read_ratio": ratio(
            cp["steady_physical_read_bytes_approx"],
            bp["steady_physical_read_bytes_approx"],
        ),
        "preload_wait_ratio": ratio(
            cp["phase_seconds"]["preload_wait"],
            bp["phase_seconds"]["preload_wait"],
        ),
        "expert_fetch_ratio": ratio(
            cp["phase_seconds"]["expert_fetch"],
            bp["phase_seconds"]["expert_fetch"],
        ),
    }
    report = {
        "schema": "deltafin.full93_shared_overlap_analysis.v1",
        "classification": "single-pair-exact-discovery",
        "passed": not errors,
        "promotion_ready": False,
        "errors": errors,
        "baseline": {
            "ttft_s": bp["prefill_s"],
            "steady_tps": bp["steady_tps"],
            "total_s": bp["inference_s"],
            "steady_physical_read_bytes": bp["steady_physical_read_bytes_approx"],
            "memory_peak_bytes": bp["runtime_io_run_end"]["cgroup_v2_memory"]["values"]["peak_bytes"],
        },
        "candidate": {
            "ttft_s": cp["prefill_s"],
            "steady_tps": cp["steady_tps"],
            "total_s": cp["inference_s"],
            "steady_physical_read_bytes": cp["steady_physical_read_bytes_approx"],
            "memory_peak_bytes": cp["runtime_io_run_end"]["cgroup_v2_memory"]["values"]["peak_bytes"],
            "resident": resident,
            "overlap_calls": cshared["overlap_calls"],
            "overlap_waits": cshared["overlap_waits"],
        },
        "metrics": metrics,
        "promotion_blocker": "requires three rotated exact pairs and factor isolation",
        "rollback": [
            "unset K3_INT8_SHARED_OVERLAP",
            "unset K3_SHARED_RESIDENT_GB K3_PREWARM_SHARED_RESIDENT",
            "unset K3_REQUIRE_SHARED_RESIDENT_BYTES K3_REQUIRE_SHARED_RESIDENT_ENTRIES K3_REQUIRE_SHARED_RESIDENT_LAYERS",
        ],
    }
    (campaign / "analysis.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    summary = f"""# Full93 shared resident + overlap ROUND_SUMMARY

- Classification: single-pair exact discovery; not promotion evidence.
- Passed: `{str(report['passed']).lower()}`
- Exact contract: 93 blocks, 896 routed experts, 2 shared experts, Top-16, FP32 activation/accumulation.
- Candidate resident: {resident['resident_bytes']:,} bytes, {resident['entries']} entries, {resident['layers']} layers; rejection 0.
- Candidate overlap: {cshared['overlap_calls']} calls / {cshared['overlap_waits']} waits / {cshared['overlap_failures']} failures.
- Resource: MemoryMax 100 GiB, candidate peak {report['candidate']['memory_peak_bytes']/1024**3:.3f} GiB, process/cgroup swap 0.

| Metric | Sequential | Resident + overlap | Ratio | Change |
|---|---:|---:|---:|---:|
| TTFT | {bp['prefill_s']:.6f}s | {cp['prefill_s']:.6f}s | {metrics['ttft_ratio']:.5f}x | {(metrics['ttft_ratio']-1)*100:+.2f}% |
| Steady TPS | {bp['steady_tps']:.8f} | {cp['steady_tps']:.8f} | {metrics['steady_tps_ratio']:.5f}x | {(metrics['steady_tps_ratio']-1)*100:+.2f}% |
| Total | {bp['inference_s']:.6f}s | {cp['inference_s']:.6f}s | {metrics['total_ratio']:.5f}x | {(metrics['total_ratio']-1)*100:+.2f}% |
| Steady physical read | {bp['steady_physical_read_bytes_approx']/1e9:.3f}GB | {cp['steady_physical_read_bytes_approx']/1e9:.3f}GB | {metrics['physical_read_ratio']:.5f}x | {(metrics['physical_read_ratio']-1)*100:+.2f}% |
| Preload wait | {bp['phase_seconds']['preload_wait']:.6f}s | {cp['phase_seconds']['preload_wait']:.6f}s | {metrics['preload_wait_ratio']:.5f}x | {(metrics['preload_wait_ratio']-1)*100:+.2f}% |

## AMPLIFICATION

- Coverage: shared experts execute in all 92 MoE layers; residency removes deterministic repeated reads, overlap targets shared-vs-routed critical path.
- Amdahl signal: physical reads fell {(1-metrics['physical_read_ratio'])*100:.2f}% while steady TPS rose {(metrics['steady_tps_ratio']-1)*100:.2f}%; remaining expert fetch and fixed spine dominate.
- Isolation PoC: run resident-only and overlap-only cells against same external oracle. Stop a branch below 3% TPS and 5% critical-stage gain.
- Confirmation: only winning factor/combination receives three rotated pairs; require all exact, all same direction, median TPS >=5%, cgroup swap 0.
- Reinvestment: do not add more cache yet; candidate peak leaves only {(MEMORY_MAX_BYTES-report['candidate']['memory_peak_bytes'])/1024**3:.3f} GiB inside cap.
- Rollback: unset overlap and shared-resident variables listed in analysis.json.
"""
    (campaign / "ROUND_SUMMARY.md").write_text(summary, encoding="utf-8")
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
