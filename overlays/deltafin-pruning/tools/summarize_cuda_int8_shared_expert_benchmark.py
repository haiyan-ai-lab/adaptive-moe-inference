#!/usr/bin/env python3
"""Analyze K3 shared-expert packed INT8 CUDA microbenchmark evidence."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

import cuda_int8_shared_expert_benchmark as benchmark


SCHEMA = "deltafin.cuda_int8_shared_expert_analysis.v1"
MIN_FULL_MODEL_GAIN = 0.05


class AnalysisError(RuntimeError):
    """Input evidence is incomplete or violates benchmark contract."""


def _required_stage_fraction(local_speedup: float, target: float) -> float | None:
    if local_speedup <= 1.0:
        return None
    return (1.0 - 1.0 / target) / (1.0 - 1.0 / local_speedup)


def _predict_e2e(local_speedup: float, stage_fraction: float) -> float:
    return 1.0 / ((1.0 - stage_fraction) + stage_fraction / local_speedup)


def analyze_result(
    result: dict[str, Any],
    *,
    baseline_token_ms: float | None = None,
    shared_expert_ms_per_token: float | None = None,
) -> dict[str, Any]:
    if result.get("schema") != benchmark.SCHEMA:
        raise AnalysisError("benchmark schema mismatch")
    cases = result.get("cases")
    if not isinstance(cases, list) or len(cases) != 6:
        raise AnalysisError("expected six role x token cases")
    by_key = {(case.get("role"), case.get("tokens")): case for case in cases}
    expected_keys = {
        (role, tokens) for role in benchmark.ROLES for tokens in (1, 2)
    }
    if set(by_key) != expected_keys:
        raise AnalysisError("case identity set mismatch")

    repeat_exact = True
    cross_bitwise_exact = True
    all_pairs_native_faster = True
    aggregate: dict[str, Any] = {}
    for tokens in (1, 2):
        baseline_total = 0.0
        native_total = 0.0
        pair_count = 0
        faster_count = 0
        for role in benchmark.ROLES:
            case = by_key[(role, tokens)]
            verification = case.get("verification", {})
            repeat_exact = repeat_exact and all(
                verification.get(field) is True
                for field in (
                    "all_finite",
                    "native_repeat_bitwise_exact",
                    "baseline_repeat_bitwise_exact",
                )
            )
            cross_bitwise_exact = (
                cross_bitwise_exact
                and verification.get("cross_bitwise_exact") is True
            )
            timing = case.get("timing", {})
            baseline = float(timing["dequant_dense_us"]["median"])
            native = float(timing["native_packed_us"]["median"])
            if not all(math.isfinite(value) and value > 0 for value in (baseline, native)):
                raise AnalysisError("non-positive or non-finite case median")
            baseline_total += baseline
            native_total += native
            raw_pairs = timing.get("raw_pairs")
            if not isinstance(raw_pairs, list) or not raw_pairs:
                raise AnalysisError("raw paired evidence missing")
            for pair in raw_pairs:
                pair_count += 1
                if float(pair["native_packed_us"]) < float(
                    pair["dequant_dense_us"]
                ):
                    faster_count += 1
        speedup = baseline_total / native_total
        all_pairs_native_faster = all_pairs_native_faster and (
            faster_count == pair_count
        )
        aggregate[str(tokens)] = {
            "dequant_dense_sum_of_role_medians_us": baseline_total,
            "native_packed_sum_of_role_medians_us": native_total,
            "local_speedup": speedup,
            "native_faster_pairs": faster_count,
            "paired_samples": pair_count,
        }

    provider = result.get("provider", {})
    resource = result.get("resource_contract", {})
    native_gate = bool(
        provider.get("native_enabled") is True
        and provider.get("provider_mode") == "fail-closed-native-only"
        and provider.get("fallback_calls") == 0
    )
    resource_gate = bool(
        resource.get("verified") is True
        and resource.get("memory_swap_current_bytes") == 0
        and resource.get("memory_swap_peak_bytes") == 0
        and resource.get("memory_swap_max_bytes") == 0
    )
    exact_safe_micro_gate = repeat_exact and native_gate and resource_gate

    target = 1.0 + MIN_FULL_MODEL_GAIN
    amdahl = {
        str(tokens): {
            "local_speedup": aggregate[str(tokens)]["local_speedup"],
            "target_e2e_speedup": target,
            "minimum_stage_fraction_for_5pct": _required_stage_fraction(
                aggregate[str(tokens)]["local_speedup"], target
            ),
        }
        for tokens in (1, 2)
    }

    if (baseline_token_ms is None) != (shared_expert_ms_per_token is None):
        raise AnalysisError("both full-model timing inputs are required")
    if baseline_token_ms is None:
        full_model_poc_gate = {
            "status": "not_evaluable",
            "passed": False,
            "reason": (
                "need paired full-model baseline token time and shared-expert "
                "stage time; microkernel speedup alone cannot predict TPS"
            ),
        }
    else:
        baseline = float(baseline_token_ms)
        shared = float(shared_expert_ms_per_token)
        if not (
            math.isfinite(baseline)
            and math.isfinite(shared)
            and baseline > 0
            and 0 < shared <= baseline
        ):
            raise AnalysisError("invalid full-model timing inputs")
        fraction = shared / baseline
        predictions = {
            str(tokens): _predict_e2e(
                aggregate[str(tokens)]["local_speedup"], fraction
            )
            for tokens in (1, 2)
        }
        passed = bool(
            exact_safe_micro_gate
            and all_pairs_native_faster
            and predictions["1"] >= target
        )
        full_model_poc_gate = {
            "status": "passed" if passed else "failed",
            "passed": passed,
            "baseline_token_ms": baseline,
            "shared_expert_ms_per_token": shared,
            "measured_stage_fraction": fraction,
            "predicted_e2e_speedup": predictions,
            "target_e2e_speedup": target,
            "reason": (
                "T=1 Amdahl estimate reaches >=5%; run single-variable "
                "full-model exact A/B"
                if passed
                else "T=1 Amdahl estimate or exact/resource gates miss 5%"
            ),
        }

    local_max = max(
        aggregate["1"]["local_speedup"],
        aggregate["2"]["local_speedup"],
    )
    amplification_triggered = local_max >= 2.0
    return {
        "schema": SCHEMA,
        "source_schema": benchmark.SCHEMA,
        "aggregate": aggregate,
        "exact_safe_micro_gate": {
            "passed": exact_safe_micro_gate,
            "repeat_bitwise_exact": repeat_exact,
            "cross_baseline_bitwise_exact": cross_bitwise_exact,
            "cross_baseline_semantics": (
                "recorded diagnostic; final exact gate is full-model token IDs/text"
            ),
            "native_fail_closed": native_gate,
            "resource_zero_swap": resource_gate,
            "all_pairs_native_faster": all_pairs_native_faster,
        },
        "amdahl": amdahl,
        "full_model_poc_gate": full_model_poc_gate,
        "default_promotion_gate": {
            "passed": False,
            "reason": (
                "microbenchmark cannot promote default; require full-model "
                ">=5% three-pair A/B plus exact token-ID/text oracle"
            ),
        },
        "amplification": {
            "triggered": amplification_triggered,
            "trigger": "microkernel >=2x" if amplification_triggered else None,
            "A_coverage": {
                "layers": benchmark.MODEL_LAYERS,
                "projections_per_token": len(benchmark.ROLES) * benchmark.MODEL_LAYERS,
                "packed_runtime_bytes_per_token": 12_162_252_800,
                "dense_fp32_bytes_per_token": 48_620_371_968,
                "amdahl_requires_measured_time_fraction": True,
            },
            "B_offsetting_bottleneck": (
                "expert/spine I/O, preload waits, allocation and synchronization "
                "can erase local GEMV gain"
            ),
            "C_adjacent_scope": [
                "all 92 shared-expert gate/up/down projections",
                "T=1 decode and T=2 exact target verification",
            ],
            "D_reinvestment": (
                "measure released allocator budget first; then test spine/page-cache "
                "before expert cache as separate variables"
            ),
            "E_pocs": [
                {
                    "name": "shared-expert native provider full-model A/B",
                    "metric": "exact TPS, stage time, allocator peak",
                    "stop": "<5% TPS, output drift, fallback, OOM, or swap",
                },
                {
                    "name": "released-memory spine/page-cache reinvestment",
                    "metric": "physical read bytes/token and TPS",
                    "stop": "read does not fall or TPS <5%/not repeatable",
                },
            ],
            "F_combination_rule": (
                "combine only after independent pass; rerun three paired repeats"
            ),
            "G_quality_split": (
                "exact only here; any fallback/swap/OOM/token-text change rejects"
            ),
        },
    }


def render_round_summary(analysis: dict[str, Any]) -> str:
    aggregate = analysis["aggregate"]
    gate = analysis["full_model_poc_gate"]
    exact = analysis["exact_safe_micro_gate"]
    gate_text = (
        f"{gate['status']} ({gate.get('reason', '')})"
    )
    lines = [
        "# Shared-expert packed INT8 CUDA microbenchmark",
        "",
        "## Result",
        "",
        f"- T=1 local speedup: {aggregate['1']['local_speedup']:.6f}x",
        f"- T=2 local speedup: {aggregate['2']['local_speedup']:.6f}x",
        f"- Repeat bitwise exact: {str(exact['repeat_bitwise_exact']).lower()}",
        "- Cross baseline bitwise exact: "
        f"{str(exact['cross_baseline_bitwise_exact']).lower()} "
        "(diagnostic; reduction order may differ)",
        f"- Native fail-closed: {str(exact['native_fail_closed']).lower()}",
        f"- Zero swap: {str(exact['resource_zero_swap']).lower()}",
        f"- Full-model PoC gate: {gate_text}",
        "- Default promotion: blocked; require full-model >=5%, three paired "
        "repeats, exact token IDs/text, no fallback/OOM/swap.",
        "",
        "## Amdahl",
        "",
    ]
    for tokens in ("1", "2"):
        minimum = analysis["amdahl"][tokens][
            "minimum_stage_fraction_for_5pct"
        ]
        minimum_text = "unreachable" if minimum is None else f"{minimum:.6f}"
        lines.append(
            f"- T={tokens}: shared stage must be >= {minimum_text} of baseline "
            "token time for predicted 5% end-to-end gain."
        )
    lines.extend(
        [
            "",
            "## AMPLIFICATION",
            "",
            "### A. Coverage and upper bound",
            "",
            "- 92 layers x 3 projections = 276 shared-expert projections/token.",
            "- Packed runtime bytes/token: 12,162,252,800; FP32 dense "
            "materialization bytes/token: 48,620,371,968.",
            "- Use measured shared-stage time fraction for Amdahl; byte share "
            "is not time share.",
            "",
            "### B. Offsetting bottleneck",
            "",
            "- Expert/spine I/O, preload waits, allocation, synchronization may "
            "erase local GEMV gain.",
            "",
            "### C. Adjacent scope",
            "",
            "- All shared gate/up/down projections; T=1 decode and T=2 exact "
            "target verification.",
            "",
            "### D. Reinvestment",
            "",
            "- Measure allocator savings first. Test spine/page-cache next, then "
            "expert cache separately.",
            "",
            "### E. PoCs and stop conditions",
            "",
            "1. Single-variable shared-expert native full-model A/B. Stop below "
            "5% TPS or on output drift/fallback/OOM/swap.",
            "2. Released-memory spine/page-cache matrix. Stop when physical read "
            "does not fall or TPS gain is below 5%/not repeatable.",
            "",
            "### F. Combination",
            "",
            "- Combine only after independent pass; rerun three paired repeats.",
            "",
            "### G. Exact/approx split",
            "",
            "- Exact only. Any fallback, swap, OOM, token-ID/text change rejects.",
            "",
        ]
    )
    return "\n".join(lines)


def write_json_new(path: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    output = path.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as destination:
        destination.write(encoded)
        destination.flush()
        os.fsync(destination.fileno())


def write_text_new(path: Path, text: str) -> None:
    encoded = text if text.endswith("\n") else text + "\n"
    output = path.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as destination:
        destination.write(encoded)
        destination.flush()
        os.fsync(destination.fileno())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--baseline-token-ms", type=float)
    parser.add_argument("--shared-expert-ms-per-token", type=float)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        with args.result.open("r", encoding="utf-8") as source:
            result = json.load(source)
        analysis = analyze_result(
            result,
            baseline_token_ms=args.baseline_token_ms,
            shared_expert_ms_per_token=args.shared_expert_ms_per_token,
        )
        write_json_new(args.analysis, analysis)
        write_text_new(args.summary, render_round_summary(analysis))
    except (AnalysisError, OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"analysis failed: {exc}") from exc
    print(json.dumps(analysis, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
