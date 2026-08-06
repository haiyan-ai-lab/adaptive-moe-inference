#!/usr/bin/env python3
"""Evaluate routed W3 expert output on bounded real K3 activations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

import int3_expert_poc as w3


def _silu(values):
    values = np.asarray(values, dtype=np.float32)
    return values / (np.float32(1.0) + np.exp(-values))


def _metric(reference, candidate):
    reference = np.asarray(reference, dtype=np.float32)
    candidate = np.asarray(candidate, dtype=np.float32)
    delta = candidate - reference
    ref_norm = float(np.linalg.norm(reference.astype(np.float64)))
    cand_norm = float(np.linalg.norm(candidate.astype(np.float64)))
    dot = float(np.dot(
        reference.astype(np.float64), candidate.astype(np.float64)
    ))
    return {
        "cosine": dot / (ref_norm * cand_norm),
        "nrmse": float(np.linalg.norm(delta.astype(np.float64)) / ref_norm),
        "max_abs_error": float(np.max(np.abs(delta))),
    }


def retain_sensitive_rows(
    reference, candidate, calibration, retain_fraction
):
    """Restore rows with largest held-out-calibration projection error."""
    reference = np.asarray(reference, dtype=np.float32)
    candidate = np.asarray(candidate, dtype=np.float32)
    calibration = np.asarray(calibration, dtype=np.float32)
    if calibration.ndim != 2 or calibration.shape[1] != reference.shape[1]:
        raise ValueError("calibration activation shape mismatch")
    count = int(round(reference.shape[0] * float(retain_fraction)))
    if not 0 <= count <= reference.shape[0]:
        raise ValueError("retained row count outside matrix")
    if count == 0:
        return np.empty(0, dtype=np.int64)
    projected_error = (candidate - reference) @ calibration.T
    score = np.mean(projected_error * projected_error, axis=1)
    retained = np.argpartition(score, -count)[-count:]
    candidate[retained] = reference[retained]
    return np.sort(retained)


def format_budget(strategy, group_size, retain_fraction):
    shapes = {"w1": (3072, 3584), "w2": (3584, 3072), "w3": (3072, 3584)}
    mxfp4_bytes = sum(rows * columns * 17 // 32 for rows, columns in shapes.values())
    if strategy == "symmetric_all":
        candidate_bytes = sum(
            rows * columns * 3 // 8
            + rows * (columns // int(group_size)) * 2
            for rows, columns in shapes.values()
        )
        retained_rows = 0
    else:
        up_rows, up_columns = shapes["w1"]
        w2_rows, w2_columns = shapes["w2"]
        retained_rows = (
            int(round(up_rows * float(retain_fraction)))
            if strategy == "sensitive_rows_up_mxfp4_down" else 0
        )
        w3_row_bytes = up_columns * 3 // 8 + 8 * 2
        mxfp4_row_bytes = up_columns * 17 // 32
        up_bytes = (
            (up_rows - retained_rows) * w3_row_bytes
            + retained_rows * mxfp4_row_bytes
        )
        row_masks = 2 * ((up_rows + 7) // 8) if retained_rows else 0
        candidate_bytes = (
            2 * up_bytes + row_masks + w2_rows * w2_columns * 17 // 32
        )
    return {
        "mxfp4_bytes": int(mxfp4_bytes),
        "candidate_bytes": int(candidate_bytes),
        "disk_reduction_pct": 100.0 * (1.0 - candidate_bytes / mxfp4_bytes),
        "retained_rows_per_up_matrix": int(retained_rows),
    }


def expert_forward_pair(
    path, activation, group_size, strategy, *, calibration=None,
    retain_fraction=0.0,
):
    activation = np.asarray(activation, dtype=np.float32)
    projected = {}
    retained = {}
    for name in ("w1", "w3"):
        reference = w3.read_mxfp4_matrix(path, name)
        if strategy == "symmetric_all":
            packed, metadata = w3.quantize_symmetric_w3(
                reference, group_size, method="mse"
            )
            candidate = w3.dequantize_symmetric_w3(
                packed, metadata, reference.shape, group_size
            )
        elif strategy in (
            "rowcodebook_up_mxfp4_down",
            "sensitive_rows_up_mxfp4_down",
        ):
            packed, metadata = w3.quantize_row_codebook_w3(reference)
            candidate = w3.dequantize_row_codebook_w3(
                packed, metadata, reference.shape
            )
            if strategy == "sensitive_rows_up_mxfp4_down":
                if calibration is None:
                    raise ValueError("sensitive-row strategy requires calibration")
                retained[name] = retain_sensitive_rows(
                    reference, candidate, calibration, retain_fraction
                ).tolist()
        else:
            raise ValueError(f"unsupported W3 evaluation strategy: {strategy}")
        projected[name] = (reference @ activation, candidate @ activation)
        del reference, candidate, packed, metadata
    gated_reference = _silu(projected["w1"][0]) * projected["w3"][0]
    gated_candidate = _silu(projected["w1"][1]) * projected["w3"][1]
    down = w3.read_mxfp4_matrix(path, "w2")
    if strategy == "symmetric_all":
        packed, metadata = w3.quantize_symmetric_w3(
            down, group_size, method="mse"
        )
        down_candidate = w3.dequantize_symmetric_w3(
            packed, metadata, down.shape, group_size
        )
    else:
        # Mixed format spends its byte budget on better W3 up projections and
        # keeps the numerically sensitive down projection in original MXFP4.
        packed = metadata = None
        down_candidate = down
    result = down @ gated_reference, down_candidate @ gated_candidate
    del down, down_candidate, packed, metadata
    return result, retained


def _records(path):
    with np.load(path) as payload:
        count = int(payload["record_count"][0])
        for index in range(count):
            prefix = f"r{index}_"
            yield {
                "step": int(payload[prefix + "step"][0]),
                "layer": int(payload[prefix + "layer"][0]),
                "activation": np.array(payload[prefix + "activation"]),
                "ids": np.array(payload[prefix + "ids"]),
                "weights": np.array(payload[prefix + "weights"]),
            }


def evaluate(
    capture, expert_root, group_size, token_index, strategy, *,
    retain_fraction=0.0, calibration_tokens=8,
):
    output = []
    for record in _records(capture):
        positions = record["activation"].shape[0]
        position = int(token_index)
        if position < 0:
            position += positions
        if not 0 <= position < positions:
            raise IndexError(
                f"token index {token_index} outside capture with {positions} positions"
            )
        activation = record["activation"][position]
        calibration = record["activation"][:position]
        if strategy == "sensitive_rows_up_mxfp4_down":
            if not len(calibration):
                raise ValueError("sensitive-row strategy needs earlier calibration tokens")
            count = min(int(calibration_tokens), len(calibration))
            selection = np.linspace(0, len(calibration) - 1, count, dtype=np.int64)
            calibration = calibration[selection]
        ids = record["ids"][position]
        weights = record["weights"][position]
        reference_sum = np.zeros(3584, dtype=np.float32)
        candidate_sum = np.zeros_like(reference_sum)
        experts = []
        layer_started = time.time()
        for expert, weight in zip(ids.tolist(), weights.tolist()):
            path = expert_root / f"L{record['layer']}-E{int(expert)}.bin"
            (expected, actual), retained = expert_forward_pair(
                path, activation, group_size, strategy,
                calibration=calibration, retain_fraction=retain_fraction,
            )
            reference_sum += np.float32(weight) * expected
            candidate_sum += np.float32(weight) * actual
            experts.append({
                "expert": int(expert),
                "route_weight": float(weight),
                "output": _metric(expected, actual),
                "retained_rows": {
                    name: len(indices) for name, indices in retained.items()
                },
            })
        output.append({
            "layer": record["layer"],
            "step": record["step"],
            "token_index": position,
            "route_width": int(len(ids)),
            "expert_ids": [int(value) for value in ids],
            "route_combined_output": _metric(reference_sum, candidate_sum),
            "experts": experts,
            "elapsed_seconds": time.time() - layer_started,
        })
    return output


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--expert-root", type=Path, default=Path("k3-experts"))
    parser.add_argument("--group", type=int, default=64)
    parser.add_argument("--token-index", type=int, default=-1)
    parser.add_argument(
        "--strategy",
        choices=(
            "symmetric_all",
            "rowcodebook_up_mxfp4_down",
            "sensitive_rows_up_mxfp4_down",
        ),
        default="symmetric_all",
    )
    parser.add_argument("--retain-fraction", type=float, default=0.0546875)
    parser.add_argument("--calibration-tokens", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    started = time.time()
    layers = evaluate(
        args.capture, args.expert_root, args.group, args.token_index,
        args.strategy, retain_fraction=args.retain_fraction,
        calibration_tokens=args.calibration_tokens,
    )
    result = {
        "schema": "deltafin.w3-real-activation-eval.v1",
        "classification": "approximate_opt_in",
        "capture": str(args.capture.resolve()),
        "group_size": args.group,
        "token_index": args.token_index,
        "strategy": args.strategy,
        "retain_fraction": args.retain_fraction,
        "calibration_tokens": args.calibration_tokens,
        "format_budget": format_budget(
            args.strategy, args.group, args.retain_fraction
        ),
        "layers": layers,
        "elapsed_seconds": time.time() - started,
        "quality_gate": {
            "proxy_only": True,
            "all_layer_output_nrmse_le_0_03": all(
                item["route_combined_output"]["nrmse"] <= 0.03
                for item in layers
            ),
        },
    }
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_name(args.output.name + ".tmp")
        temporary.write_text(rendered)
        temporary.replace(args.output)
    print(rendered, end="")


if __name__ == "__main__":
    main()
