#!/usr/bin/env python3
"""Fail-closed verifier and analyzer for exact multi-prompt spec campaigns."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import statistics
import sys


TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import multi_prompt_spec_campaign as campaign  # noqa: E402


REPORT_SCHEMA = "deltafin.multi-prompt-spec-verification.v1"
BENCH_SCHEMA = "deltafin.benchmark.v1"
GUARD_SCHEMA = "deltafin.guarded-model-preexec.v2"
_EXPERT_LINE = re.compile(
    r"\[experts\] decode:\s+([0-9]+(?:\.[0-9]+)?) unique/layer "
    r"over T=([0-9]+(?:\.[0-9]+)?) positions\s+=\s+"
    r"([0-9]+(?:\.[0-9]+)?)x a single-token \(top-16\) read"
)


def _read_object(path, errors, label):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        errors.append(f"{label}: cannot read JSON: {exc}")
        return None
    if not isinstance(value, dict):
        errors.append(f"{label}: JSON root is not an object")
        return None
    return value


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _positive(value):
    value = _number(value)
    return value if value is not None and value > 0 else None


def _nested(document, *path):
    value = document
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _check_equal(errors, label, actual, expected):
    if actual != expected or type(actual) is not type(expected):
        errors.append(f"{label}: expected {expected!r}, got {actual!r}")


def _guard_errors(guard, label):
    errors = []
    _check_equal(errors, f"{label}.schema", guard.get("schema"), GUARD_SCHEMA)
    _check_equal(
        errors,
        f"{label}.memory_max_bytes",
        guard.get("memory_max_bytes"),
        96 * 1024**3,
    )
    _check_equal(
        errors,
        f"{label}.memory_swap_max_bytes",
        guard.get("memory_swap_max_bytes"),
        0,
    )
    cgroup_path = guard.get("cgroup_path")
    parts = Path(cgroup_path).parts if isinstance(cgroup_path, str) else ()
    if "user.slice" not in parts or not any(
        part.endswith(".service") for part in parts
    ):
        errors.append(f"{label}: guard did not run inside a user systemd service")
    available = guard.get("mem_available_bytes")
    if not isinstance(available, int) or available < 64 * 1024**3:
        errors.append(f"{label}: guarded MemAvailable was below 64GiB")
    checks = guard.get("checks")
    if not isinstance(checks, dict):
        errors.append(f"{label}: guard checks are missing")
    else:
        for key in (
            "protected_workload_clear",
            "concurrent_kimi_clear",
            "unrelated_same_uid_nvidia_uvm_clients_clear",
            "two_process_scans_clear",
            "lock_held",
        ):
            if checks.get(key) is not True:
                errors.append(f"{label}: guard check {key} did not pass")

    scans = guard.get("process_scans")
    if not isinstance(scans, list) or len(scans) != 2:
        errors.append(f"{label}: guard must contain exactly two process scans")
        return errors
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
    return errors


def _spec_metrics(parsed):
    spec = _nested(parsed, "runner_runtime", "spec")
    stats = spec.get("stats") if isinstance(spec, dict) else None
    if not isinstance(stats, dict):
        return None, None, None
    passes = _number(stats.get("passes"))
    accepted = _number(stats.get("accepted"))
    accepted_per_pass = (
        accepted / passes
        if passes is not None and passes > 0 and accepted is not None
        else 0.0 if passes == 0 and accepted == 0 else None
    )
    return spec, stats, accepted_per_pass


def _stdout_union(path, errors, label):
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        errors.append(f"{label}: cannot read stdout expert-union evidence: {exc}")
        return None
    matches = list(_EXPERT_LINE.finditer(text))
    if len(matches) != 1:
        errors.append(
            f"{label}: expected one display-derived expert union line, got {len(matches)}"
        )
        return None
    unique, positions, factor = (float(value) for value in matches[0].groups())
    return {
        "unique_per_layer": unique,
        "positions_per_layer": positions,
        "single_token_read_factor": factor,
        "classification": "display-derived rounded average; not exact route trace",
    }


def _verify_run(
    result,
    *,
    result_path,
    unit,
    expected_config,
    plan,
):
    label = f"{unit['unit_id']}/{result_path.parent.name}"
    errors = []
    _check_equal(errors, f"{label}.schema", result.get("schema"), BENCH_SCHEMA)
    _check_equal(errors, f"{label}.valid", result.get("valid"), True)
    _check_equal(errors, f"{label}.output_match", result.get("output_match"), True)
    _check_equal(
        errors, f"{label}.config_name", result.get("config_name"), expected_config["name"]
    )
    if result.get("errors") not in ([], None):
        errors.append(f"{label}: bench errors are non-empty")
    actual_k3 = {
        key: value
        for key, value in (result.get("effective_performance_environment") or {}).items()
        if key.startswith("K3_")
    }
    if actual_k3 != expected_config["environment"]:
        errors.append(f"{label}: effective K3 environment exact mismatch")
    parsed = result.get("parsed")
    if not isinstance(parsed, dict):
        errors.append(f"{label}: parsed result is missing")
        parsed = {}
    oracle = unit["oracle"]
    _check_equal(
        errors,
        f"{label}.input_token_ids",
        parsed.get("input_token_ids"),
        oracle["input_token_ids"],
    )
    _check_equal(
        errors,
        f"{label}.completion_token_ids",
        parsed.get("completion_token_ids"),
        oracle["completion_token_ids"],
    )
    _check_equal(
        errors,
        f"{label}.completion_text",
        parsed.get("completion_text"),
        oracle["completion_text"],
    )
    config = parsed.get("runner_config")
    if not isinstance(config, dict):
        errors.append(f"{label}: runner config is missing")
        config = {}
    for key, expected in (
        ("device", "cuda"),
        ("spine", "int8"),
        ("dtype", "torch.float32"),
        ("approx", False),
        ("moe_top_k", 16),
        ("num_routed_experts", 896),
        ("num_shared_experts", 2),
        ("moe_backend", "cuda"),
    ):
        _check_equal(errors, f"{label}.runner_config.{key}", config.get(key), expected)
    runtime = parsed.get("runner_runtime")
    if not isinstance(runtime, dict):
        errors.append(f"{label}: runner runtime is missing")
        runtime = {}
    cuda = runtime.get("cuda_moe")
    if not isinstance(cuda, dict):
        errors.append(f"{label}: CUDA MoE runtime is missing")
        cuda = {}
    expected_capacity = int(expected_config["environment"]["K3_CUDA_EXPERT_CACHE"])
    for key, expected in (
        ("active", True),
        ("capacity", expected_capacity),
        ("requested_capacity", expected_capacity),
        ("sync_fallbacks", 0),
    ):
        _check_equal(errors, f"{label}.cuda_moe.{key}", cuda.get(key), expected)
    for key in ("calls", "routes"):
        if _positive(cuda.get(key)) is None:
            errors.append(f"{label}: cuda_moe.{key} must be positive")
    dequant = runtime.get("cuda_int8_dequant")
    if not isinstance(dequant, dict):
        errors.append(f"{label}: CUDA INT8 dequant telemetry is missing")
        dequant = {}
    for key, expected in (
        ("requested", True),
        ("effective_backend", "cuda"),
        ("active_at_end", True),
        ("fallback_calls", 0),
        ("failures", 0),
    ):
        _check_equal(errors, f"{label}.cuda_int8_dequant.{key}", dequant.get(key), expected)
    if _positive(dequant.get("calls")) is None:
        errors.append(f"{label}: CUDA INT8 dequant calls must be positive")
    head = runtime.get("int8_lm_head")
    if not isinstance(head, dict):
        errors.append(f"{label}: packed LM-head telemetry is missing")
        head = {}
    packed_head = expected_config["environment"].get("K3_INT8_LM_HEAD") == "1"
    for key, expected in (
        ("requested", packed_head),
        ("fallback_calls", 0),
        ("runtime_failures", 0),
    ):
        _check_equal(errors, f"{label}.int8_lm_head.{key}", head.get(key), expected)
    if packed_head:
        _check_equal(errors, f"{label}.int8_lm_head.eligible", head.get("eligible"), True)
        if _positive(head.get("native_calls")) is None:
            errors.append(f"{label}: packed LM-head native_calls must be positive")
    else:
        _check_equal(errors, f"{label}.int8_lm_head.eligible", head.get("eligible"), False)
        _check_equal(errors, f"{label}.int8_lm_head.native_calls", head.get("native_calls"), 0)

    spec, spec_stats, accepted_per_pass = _spec_metrics(parsed)
    expected_spec = expected_config["environment"]["K3_SPEC"] == "1"
    expected_depth = int(expected_config["environment"]["K3_SPEC_DEPTH"])
    if not isinstance(spec, dict):
        errors.append(f"{label}: exact speculative telemetry is missing")
        spec = {}
        spec_stats = {}
    _check_equal(errors, f"{label}.spec.depth", spec.get("depth"), expected_depth)
    _check_equal(errors, f"{label}.spec.rollback", spec.get("rollback"), "replay")
    _check_equal(errors, f"{label}.spec.audit", spec.get("audit"), True)
    if expected_spec and not isinstance(spec_stats, dict):
        errors.append(f"{label}: speculative stats are missing")
    if isinstance(spec_stats, dict):
        for key in (
            "passes", "drafted", "accepted", "emitted", "full_accepts",
            "replays", "reruns", "nodraft",
        ):
            if not isinstance(spec_stats.get(key), int) or spec_stats[key] < 0:
                errors.append(f"{label}: spec stats {key} is invalid")
    if not expected_spec and isinstance(spec_stats, dict):
        for key in ("passes", "drafted", "accepted", "emitted", "full_accepts"):
            if spec_stats.get(key) != 0:
                errors.append(f"{label}: spec-off run has nonzero {key}")

    process_swap = parsed.get("process_vm_swap_peak_observed_bytes")
    _check_equal(errors, f"{label}.process swap peak", process_swap, 0)
    start_swap = _nested(
        parsed, "runtime_io_start", "cgroup_v2_memory", "values", "swap_current_bytes"
    )
    end_swap = _nested(
        parsed, "runtime_io_run_end", "cgroup_v2_memory", "values", "swap_current_bytes"
    )
    if start_swap != 0 or end_swap != 0:
        errors.append(
            f"{label}: cgroup swap must stay zero, got start={start_swap}, end={end_swap}"
        )
    system_start = _nested(
        parsed, "runtime_io_start", "system_memory", "values", "swap_free_bytes"
    )
    system_end = _nested(
        parsed, "runtime_io_run_end", "system_memory", "values", "swap_free_bytes"
    )
    system_min = parsed.get("system_swap_free_min_observed_bytes")
    if not all(isinstance(value, int) for value in (system_start, system_end, system_min)):
        errors.append(f"{label}: whole-system SwapFree evidence is incomplete")
    elif system_end < system_start or system_min < system_start:
        errors.append(
            f"{label}: whole-system SwapFree decreased from {system_start} "
            f"to end={system_end}, min={system_min}"
        )

    guard = _read_object(result_path.parent / "guard.json", errors, f"{label}.guard")
    if guard is not None:
        errors.extend(_guard_errors(guard, f"{label}.guard"))
    union = _stdout_union(result_path.parent / "stdout.log", errors, label)

    steady_tokens = _positive(parsed.get("steady_decode_tokens"))
    decode_steps = _positive(parsed.get("decode_step_count"))
    steady_passes = (
        max(0, int(decode_steps) - int(plan["warmup_steps"]))
        if decode_steps is not None else None
    )
    spine_per_pass = _nested(plan, "io_accounting", "spine", "bytes_per_target_pass")
    spine_per_token = (
        spine_per_pass * steady_passes / steady_tokens
        if _positive(spine_per_pass) is not None
        and steady_passes is not None
        and steady_tokens is not None
        else None
    )
    union_per_token = (
        union["unique_per_layer"]
        * 92
        * steady_passes
        * plan["io_accounting"]["expert_span_bytes"]
        / steady_tokens
        if union is not None and steady_passes is not None and steady_tokens is not None
        else None
    )
    upload_bytes = _number(parsed.get("cuda_moe_steady_upload_bytes"))
    upload_per_token = (
        upload_bytes / steady_tokens
        if upload_bytes is not None and steady_tokens is not None else None
    )
    return {
        "unit_id": unit["unit_id"],
        "prompt_id": unit["prompt_id"],
        "category": unit["category"],
        "cell_id": unit["cell_id"],
        "config_name": result.get("config_name"),
        "repetition": result.get("repetition"),
        "run_number": result.get("run_number"),
        "result_path": str(result_path.resolve()),
        "valid": not errors,
        "errors": errors,
        "steady_tps": _number(parsed.get("steady_tps")),
        "ttft_proxy_s": _number(parsed.get("prefill_s")),
        "total_wall_s": _number(result.get("wall_s")),
        "physical_read_bytes_per_token": _number(
            parsed.get("steady_physical_read_bytes_approx_per_token")
        ),
        "logical_rchar_per_token": _number(
            parsed.get("steady_logical_rchar_per_token")
        ),
        "cuda_upload_bytes_per_token": upload_per_token,
        "cuda_cache_capacity": cuda.get("capacity"),
        "cuda_cache_requested_capacity": cuda.get("requested_capacity"),
        "spec_stats": spec_stats,
        "accepted_drafts_per_spec_pass": accepted_per_pass,
        "expert_union_unique_per_layer": (
            union["unique_per_layer"] if union is not None else None
        ),
        "expert_union_positions_per_layer": (
            union["positions_per_layer"] if union is not None else None
        ),
        "expert_union_classification": (
            union["classification"] if union is not None else None
        ),
        "spine_bytes_per_emitted_token": spine_per_token,
        "expert_union_bytes_per_emitted_token": union_per_token,
        "process_swap_peak_bytes": process_swap,
        "cgroup_swap_start_bytes": start_swap,
        "cgroup_swap_end_bytes": end_swap,
        "system_swap_free_start_bytes": system_start,
        "system_swap_free_min_bytes": system_min,
        "system_swap_free_end_bytes": system_end,
    }


def _median(values):
    values = [value for value in values if _number(value) is not None]
    return statistics.median(values) if values else None


def _comparison(plan, runs, errors):
    ratios = []
    read_ratios = []
    by_prompt = {}
    for unit in plan["units"]:
        cell = next(item for item in plan["cells"] if item["cell_id"] == unit["cell_id"])
        baseline_name, candidate_name = [item["name"] for item in cell["configs"]]
        unit_runs = [run for run in runs if run["unit_id"] == unit["unit_id"]]
        prompt_ratios = []
        for repetition in range(1, plan["repetitions"] + 1):
            baseline = [
                run for run in unit_runs
                if run["repetition"] == repetition and run["config_name"] == baseline_name
            ]
            candidate = [
                run for run in unit_runs
                if run["repetition"] == repetition and run["config_name"] == candidate_name
            ]
            if len(baseline) != 1 or len(candidate) != 1:
                errors.append(
                    f"{unit['unit_id']}: repetition {repetition} lacks one exact pair"
                )
                continue
            base_tps = _positive(baseline[0]["steady_tps"])
            cand_tps = _positive(candidate[0]["steady_tps"])
            if base_tps is None or cand_tps is None:
                errors.append(
                    f"{unit['unit_id']}: repetition {repetition} lacks positive TPS"
                )
                continue
            ratio = cand_tps / base_tps
            ratios.append(ratio)
            prompt_ratios.append(ratio)
            base_read = _positive(baseline[0]["physical_read_bytes_per_token"])
            cand_read = _positive(candidate[0]["physical_read_bytes_per_token"])
            if base_read is not None and cand_read is not None:
                read_ratios.append(cand_read / base_read)
        by_prompt[unit["prompt_id"]] = {
            "paired_ratio_count": len(prompt_ratios),
            "tps_ratio_median": _median(prompt_ratios),
            "all_pairs_faster": bool(prompt_ratios) and all(value > 1 for value in prompt_ratios),
        }
    return {
        "paired_ratio_count": len(ratios),
        "tps_ratio_median": _median(ratios),
        "tps_ratio_min": min(ratios) if ratios else None,
        "tps_ratio_max": max(ratios) if ratios else None,
        "all_pairs_faster": bool(ratios) and all(value > 1 for value in ratios),
        "physical_read_ratio_median": _median(read_ratios),
        "by_prompt": by_prompt,
    }


def verify_campaign(evidence_dir):
    evidence_dir = Path(evidence_dir).resolve()
    errors = []
    plan = _read_object(evidence_dir / "plan.json", errors, "plan")
    if plan is None:
        return {"schema": REPORT_SCHEMA, "valid": False, "errors": errors, "runs": []}
    if plan.get("schema") != campaign.PLAN_SCHEMA:
        errors.append("plan schema exact mismatch")
    if plan.get("launch_ready") is not True:
        errors.append("plan was not launch-ready")
    runs = []
    seen_result_paths = set()
    for unit in plan.get("units", []):
        cell = next(
            (item for item in plan.get("cells", []) if item.get("cell_id") == unit.get("cell_id")),
            None,
        )
        if cell is None:
            errors.append(f"{unit.get('unit_id')}: planned cell is missing")
            continue
        expected = {
            (config["name"], repetition): config
            for repetition in range(1, plan["repetitions"] + 1)
            for config in cell["configs"]
        }
        observed = {}
        unit_root = evidence_dir / unit["output_subdir"]
        for result_path in sorted(unit_root.glob("run-*/result.json")):
            result = _read_object(result_path, errors, str(result_path))
            if result is None:
                continue
            key = (result.get("config_name"), result.get("repetition"))
            if key in observed:
                errors.append(f"{unit['unit_id']}: duplicate run key {key}")
                continue
            if key not in expected:
                errors.append(f"{unit['unit_id']}: unexpected run key {key}")
                continue
            observed[key] = result_path
            seen_result_paths.add(result_path.resolve())
            verified = _verify_run(
                result,
                result_path=result_path,
                unit=unit,
                expected_config=expected[key],
                plan=plan,
            )
            runs.append(verified)
            errors.extend(verified["errors"])
        missing = sorted(set(expected) - set(observed))
        if missing:
            errors.append(f"{unit['unit_id']}: missing runs {missing}")
    all_results = {path.resolve() for path in evidence_dir.glob("units/**/run-*/result.json")}
    extras = sorted(str(path) for path in all_results - seen_result_paths)
    if extras:
        errors.append("unbound result artifacts: " + ",".join(extras))
    comparison = _comparison(plan, runs, errors)
    depth_ceilings = {
        config["name"]: int(config["environment"]["K3_SPEC_DEPTH"]) + 1
        for cell in plan.get("cells", [])
        for config in cell.get("configs", [])
        if config["environment"].get("K3_SPEC") == "1"
    }
    return {
        "schema": REPORT_SCHEMA,
        "evidence_dir": str(evidence_dir),
        "valid": not errors,
        "errors": errors,
        "run_count": len(runs),
        "runs": runs,
        "comparison": comparison,
        "aggregate": {
            "steady_tps_median": _median(run["steady_tps"] for run in runs),
            "physical_read_bytes_per_token_median": _median(
                run["physical_read_bytes_per_token"] for run in runs
            ),
            "accepted_drafts_per_spec_pass_median": _median(
                run["accepted_drafts_per_spec_pass"] for run in runs
                if _number(run["accepted_drafts_per_spec_pass"]) is not None
                and _number(_nested(run, "spec_stats", "passes")) is not None
                and _nested(run, "spec_stats", "passes") > 0
            ),
            "depth_target_pass_amortization_ceiling_tokens": depth_ceilings,
            "model_tps_amdahl_upper_bound": None,
            "model_tps_amdahl_upper_bound_reason": (
                "phase overlap prevents deriving whole-model Amdahl bound from "
                "component timers; report measured paired TPS instead"
            ),
        },
    }


def _fmt(value, digits=4):
    return "n/a" if _number(value) is None else f"{value:.{digits}f}"


def render_summary(report):
    comparison = report.get("comparison", {})
    ratio = comparison.get("tps_ratio_median")
    gain = (ratio - 1) * 100 if _number(ratio) is not None else None
    status = "PASS" if report.get("valid") else "FAIL"
    errors = report.get("errors", [])
    error_lines = "\n".join(f"- {error}" for error in errors[:20]) or "- 无"
    amplification_trigger = _number(gain) is not None and gain >= 5
    capacities = sorted({
        run["cuda_cache_capacity"]
        for run in report.get("runs", [])
        if type(run.get("cuda_cache_capacity")) is int
    })
    capacity_text = ", ".join(f"c{value}" for value in capacities) or "n/a"
    accepted = report.get("aggregate", {}).get(
        "accepted_drafts_per_spec_pass_median"
    )
    return f"""# ROUND_SUMMARY — multi-prompt exact speculative

## 状态

- `{status}`；有效 runs：{report.get('run_count', 0)}。
- 配对 TPS 中位提升：{_fmt(gain, 2)}%；配对数：{comparison.get('paired_ratio_count', 0)}。
- 物理读取比中位：{_fmt(comparison.get('physical_read_ratio_median'), 5)}。
- speculative accepted/pass 中位：{_fmt(accepted, 4)}（仅统计实际 spec pass）。
- token-ID/text exact、CUDA active、{capacity_text}、96G/0、swap0 为逐 run 硬门。

## 指标口径

- TTFT：structured prefill 秒数代理。
- physical：`/proc/<pid>/io read_bytes` 近似；logical：`rchar`，不可混用。
- expert union：现有 stdout 的 rounded display-derived 平均；不是 exact route trace。
- spine bytes/token：安装的 packed INT8 layer 文件总字节 × steady target passes / emitted tokens。
- expert bytes/token：union 平均 × 92 层 × 17,547,264B × steady passes / emitted tokens；另报实际 CUDA upload bytes/token。

## Amdahl

- depth D 的 target-pass 摊销绝对上限为 D+1 tokens/pass；实际由 `1 + accepted/pass` 限制。
- whole-model Amdahl：n/a。component timers 有重叠，不能相加伪造上限；以配对 TPS 为准。

## 抵消瓶颈

- 深度增加同时扩大每层专家 union、rollback/replay 和内存压力。accepted/pass 不增长时，spine 摊销会被专家读取抵消。
- 多 prompt 分布若分化，单一法国首都 prompt 收益不能代表日常、代码、数学、科研。

## AMPLIFICATION

- 高收益触发：{'是' if amplification_trigger else '否'}（端到端中位 >=5%）。
1. T2 通过：分别独立测 depth2/4/8；指标 accepted/pass、union bytes/token、physical read/token、TPS。停止：exact 变化、swap、fallback，或 TPS 无 >=5% 可重复提升。
2. 深度候选通过：长期 OpenAI 服务跨请求复测，比较冷/第二/稳态请求；保持同一 oracle 和 cache 容量。
3. accepted/pass 高但 expert union 抵消：只做 exact union-aware residency/预取 PoC，不改变路由或 Top-16。

## 错误

{error_lines}

## 回退

- `K3_SPEC=0 K3_SPEC_DEPTH=1`；保持 896+2、Top-16、FP32 exact。
"""


def _write_new(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists() or args.summary.exists():
        parser.error("output and summary paths must not already exist")
    report = verify_campaign(args.evidence_dir)
    _write_new(
        args.output,
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
    )
    _write_new(args.summary, render_summary(report))
    if report["valid"]:
        print(f"verified {report['run_count']} exact runs")
        return 0
    for error in report["errors"]:
        print(error, file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
