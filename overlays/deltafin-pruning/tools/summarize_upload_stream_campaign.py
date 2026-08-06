#!/usr/bin/env python3
"""Fail-closed c0 upload-stream campaign analysis and ROUND_SUMMARY."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import tempfile
from typing import Any


SCHEMA = "deltafin.upload-stream-c0-analysis.v1"
CONFIGS = (
    "upload-a-g4-1stage",
    "upload-b-g4-stream-1stage",
    "upload-c-g4-stream-2stage",
)
EXPECTED = {
    "K3_APPROX": "0", "K3_CUDA_EXPERT_CACHE": "0",
    "K3_CUDA_GROUP_SIZE": "4", "K3_CUDA_INT8_DEQUANT": "on",
    "K3_MOE": "cuda", "K3_MOE_TOP_K": "16",
    "K3_REQUIRE_EXACT_FULL_MOE": "1",
    "K3_REQUIRE_MIN_MEM_AVAILABLE_GIB": "64",
    "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH": "1",
    "K3_SPEC": "1", "K3_SPEC_DEPTH": "1",
    "K3_SPINE_STREAM_NOCACHE": "1", "K3_SPINE_RESIDENT_GB": "0",
}
TOKENS = [17374,13,646,606,142957,37092,387,7081,306,17374,13,646,14715,91527,16575,387,1280]
TEXT = " Paris. The Eiffel Tower is located in Paris. The Louvre Museum is also"
PHASES = ("compute", "expert_fetch", "moe_kernel", "preload_wait", "resident_io")


def _number(value: Any) -> float | None:
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def _stats(values: list[float]) -> dict[str, Any]:
    values = sorted(values)
    if not values:
        return {"count": 0, "median": None, "min": None, "max": None, "mad": None}
    median = statistics.median(values)
    return {"count": len(values), "median": median, "min": values[0], "max": values[-1], "mad": statistics.median(abs(value - median) for value in values)}


def _atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as out:
        json.dump(value, out, indent=2, ensure_ascii=False, sort_keys=True)
        out.write("\n")
        temporary = Path(out.name)
    temporary.replace(path)


def _extract(path: Path, errors: list[str]) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    label = path.parent.name
    name = raw.get("config_name")
    repetition = raw.get("repetition")
    if name not in CONFIGS or type(repetition) is not int or repetition not in (1, 2, 3):
        errors.append(f"{label}: invalid config/repetition")
    if raw.get("valid") is not True or raw.get("output_match") is not True or raw.get("timed_out"):
        errors.append(f"{label}: benchmark did not accept exact output")
    env = raw.get("environment_delta") if isinstance(raw.get("environment_delta"), dict) else {}
    for key, expected in EXPECTED.items():
        if env.get(key) != expected:
            errors.append(f"{label}: {key} expected {expected!r}, got {env.get(key)!r}")
    expected_slots = 2 if name == CONFIGS[2] else 1
    expected_stream = name != CONFIGS[0]
    if env.get("K3_CUDA_STAGE_SLOTS") != str(expected_slots) or env.get("K3_CUDA_UPLOAD_STREAM") != ("1" if expected_stream else "0"):
        errors.append(f"{label}: stage/upload environment mismatch")
    parsed = raw.get("parsed") if isinstance(raw.get("parsed"), dict) else {}
    if parsed.get("completion_token_ids") != TOKENS or parsed.get("completion_text") != TEXT:
        errors.append(f"{label}: token/text oracle mismatch")
    cuda = parsed.get("runner_runtime", {}).get("cuda_moe", {})
    required = {"active": True, "enabled": True, "selected_backend": "cuda", "requested_capacity": 0, "capacity": 0, "entries": 0, "group_size_requested": 4, "stage_slots": expected_slots, "upload_stream_enabled": expected_stream, "sync_fallbacks": 0, "grouped_failclosed": 0}
    for key, expected in required.items():
        if cuda.get(key) != expected:
            errors.append(f"{label}: CUDA {key} expected {expected!r}, got {cuda.get(key)!r}")
    if expected_stream:
        for key in ("upload_stream_created",):
            if cuda.get(key) is not True:
                errors.append(f"{label}: CUDA {key} must be true")
        for key in ("upload_events", "upload_waits"):
            if type(cuda.get(key)) is not int or cuda[key] <= 0:
                errors.append(f"{label}: CUDA {key} must be positive")
    if parsed.get("process_vm_swap_bytes") != 0 or parsed.get("system_swap_free_change_bytes", 0) < 0:
        errors.append(f"{label}: process/global swap gate failed")
    metrics = {key: _number(parsed.get(key)) for key in ("steady_tps", "prefill_s", "inference_s", "steady_physical_read_bytes_approx_per_token", "steady_logical_rchar_per_token")}
    for key, value in metrics.items():
        if value is None or value <= 0:
            errors.append(f"{label}: missing metric {key}")
    phase_raw = parsed.get("phase_seconds") if isinstance(parsed.get("phase_seconds"), dict) else {}
    phases = {key: _number(phase_raw.get(key)) for key in PHASES}
    if any(value is None for value in phases.values()):
        errors.append(f"{label}: phase telemetry missing")
    return {"path": str(path), "name": name, "repetition": repetition, "metrics": metrics, "phases": phases, "cuda": {key: cuda.get(key) for key in ("upload_events", "upload_waits", "stage_reuse_waits", "stage_reuse_wait_ns", "max_memory_allocated", "max_memory_reserved")}}


def _ratio(candidate: float | None, baseline: float | None) -> float | None:
    return candidate / baseline if candidate and baseline else None


def build(root: Path) -> dict[str, Any]:
    errors: list[str] = []
    paths = sorted(root.glob("run-*/result.json"))
    if len(paths) != 9:
        errors.append(f"expected 9 results, got {len(paths)}")
    runs = []
    for path in paths:
        try:
            runs.append(_extract(path, errors))
        except Exception as exc:
            errors.append(f"{path}: {type(exc).__name__}: {exc}")
    cells = {(run["name"], run["repetition"]): run for run in runs}
    for name in CONFIGS:
        for repetition in (1, 2, 3):
            if (name, repetition) not in cells:
                errors.append(f"missing {name} rep{repetition}")
    configs = {}
    for name in CONFIGS:
        selected = [run for run in runs if run["name"] == name]
        configs[name] = {"runs": len(selected), "metrics": {key: _stats([run["metrics"][key] for run in selected if run["metrics"][key] is not None]) for key in next(iter(selected), {"metrics": {}})["metrics"]}, "phases": {key: _stats([run["phases"][key] for run in selected if run["phases"][key] is not None]) for key in PHASES}}
    comparisons = {}
    for ident, base, candidate in (("upload-stream", CONFIGS[0], CONFIGS[1]), ("two-stage", CONFIGS[1], CONFIGS[2])):
        pairs = []
        for rep in (1, 2, 3):
            a, b = cells.get((base, rep)), cells.get((candidate, rep))
            if not a or not b:
                continue
            pairs.append({"repetition": rep, "tps_ratio": _ratio(b["metrics"]["steady_tps"], a["metrics"]["steady_tps"]), "read_ratio": _ratio(b["metrics"]["steady_physical_read_bytes_approx_per_token"], a["metrics"]["steady_physical_read_bytes_approx_per_token"]), "phases": {key: _ratio(b["phases"][key], a["phases"][key]) for key in PHASES}})
        phase_ratios = {key: _stats([pair["phases"][key] for pair in pairs if pair["phases"][key] is not None]) for key in PHASES}
        comparisons[ident] = {"baseline": base, "candidate": candidate, "pairs": pairs, "tps_ratio": _stats([pair["tps_ratio"] for pair in pairs if pair["tps_ratio"] is not None]), "read_ratio": _stats([pair["read_ratio"] for pair in pairs if pair["read_ratio"] is not None]), "phase_ratios": phase_ratios, "three_paired_improvements": len(pairs) == 3 and all(pair["tps_ratio"] and pair["tps_ratio"] > 1 for pair in pairs), "nonoverlap": bool(pairs) and min(cells[(candidate, rep)]["metrics"]["steady_tps"] for rep in (1,2,3) if (candidate,rep) in cells) > max(cells[(base, rep)]["metrics"]["steady_tps"] for rep in (1,2,3) if (base,rep) in cells)}
    return {"schema": SCHEMA, "root": str(root.resolve()), "valid": not errors, "errors": errors, "configs": configs, "comparisons": comparisons}


def _fmt(value: Any, digits: int = 6) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def markdown(report: dict[str, Any]) -> str:
    lines = ["# ROUND_SUMMARY — Exact c0 upload-stream matrix", "", f"Status: **{'valid' if report['valid'] else 'INVALID'}**.", "", "Contract: 3×3 rotated fresh children; CUDA c0; group4; all 896 routed experts, 2 shared experts, Top-16, FP32; exact token/text; 96G/zero-swap service.", "", "| config | TPS | physical read bytes/token | prefill s |", "|---|---:|---:|---:|"]
    for name, config in report["configs"].items():
        metric = config["metrics"]
        lines.append(f"| {name} | {_fmt(metric['steady_tps']['median'])} | {_fmt(metric['steady_physical_read_bytes_approx_per_token']['median'], 1)} | {_fmt(metric['prefill_s']['median'], 3)} |")
    lines.extend(["", "## Paired comparisons", "", "| factor | TPS ratio | read ratio | 3 paired wins | nonoverlap |", "|---|---:|---:|---:|---:|"])
    for name, value in report["comparisons"].items():
        lines.append(f"| {name} | {_fmt(value['tps_ratio']['median'])}× | {_fmt(value['read_ratio']['median'])}× | {value['three_paired_improvements']} | {value['nonoverlap']} |")
    lines.extend(["", "## AMPLIFICATION", "", "- Local fetch/wait improvements matter only if a candidate reaches >=5% repeated end-to-end TPS plus lower physical reads. Otherwise this path remains opt-in/off.", "- PoC 1: use CUDA-event/Nsight timestamps only if stage2 removes >=10% preload_wait; stop if no critical-path overlap.", "- PoC 2: after independently re-admitting c92 under the 64GiB gate, repeat winning long-process sequence; do not mix cache benefit into this scheduling result.", "- Rollback: `unset K3_CUDA_STAGE_SLOTS K3_CUDA_UPLOAD_STREAM`; baseline is slots=1, stream=0.", "", f"Evidence: `{report['root']}`."])
    if report["errors"]:
        lines.extend(["", "## Errors", *[f"- {item}" for item in report["errors"]]])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign_dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    report = build(args.campaign_dir)
    _atomic(args.output or args.campaign_dir / "upload-stream-analysis.json", report)
    (args.summary or args.campaign_dir / "ROUND_SUMMARY.md").write_text(markdown(report), encoding="utf-8")
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
