#!/usr/bin/env python3
"""Representative K3 expert W3 storage/quality PoC.

Approximate opt-in research only.  Reads existing MXFP4 expert files, quantizes
selected real matrices to symmetric groupwise INT3, verifies the packed 3-bit
round-trip, and reports storage plus numerical error.  It never mutates source
experts and does not convert the full expert pool.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import mxfp4


PACKED_BYTES = 5_505_024
SCALE_BYTES = 344_064
EXPERT_BYTES = 3 * (PACKED_BYTES + SCALE_BYTES)
LAYOUT = {
    "w1": (0, PACKED_BYTES, (3072, 1792), (3072, 112)),
    "w2": (
        PACKED_BYTES + SCALE_BYTES,
        2 * PACKED_BYTES + SCALE_BYTES,
        (3584, 1536),
        (3584, 96),
    ),
    "w3": (
        2 * (PACKED_BYTES + SCALE_BYTES),
        3 * PACKED_BYTES + 2 * SCALE_BYTES,
        (3072, 1792),
        (3072, 112),
    ),
}


def pack_u3(codes):
    """Pack uint3 values, eight codes into three bytes."""
    values = np.asarray(codes, dtype=np.uint8)
    if values.size % 8:
        raise ValueError("uint3 code count must be divisible by 8")
    if values.size and int(values.max()) > 7:
        raise ValueError("uint3 code exceeds 7")
    blocks = values.reshape(-1, 8).astype(np.uint32)
    words = np.zeros(blocks.shape[0], dtype=np.uint32)
    for index in range(8):
        words |= blocks[:, index] << np.uint32(3 * index)
    packed = np.empty((blocks.shape[0], 3), dtype=np.uint8)
    packed[:, 0] = words & 0xFF
    packed[:, 1] = (words >> 8) & 0xFF
    packed[:, 2] = (words >> 16) & 0xFF
    return packed.reshape(-1)


def unpack_u3(packed, count):
    """Unpack three-byte blocks into ``count`` uint3 values."""
    raw = np.asarray(packed, dtype=np.uint8)
    if count % 8 or raw.size != count * 3 // 8:
        raise ValueError("packed uint3 byte/count mismatch")
    triples = raw.reshape(-1, 3).astype(np.uint32)
    words = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
    values = np.empty((triples.shape[0], 8), dtype=np.uint8)
    for index in range(8):
        values[:, index] = (words >> np.uint32(3 * index)) & 0x7
    return values.reshape(-1)


def quantize_symmetric_w3(matrix, group_size, *, method="absmax", iterations=4):
    """Return packed uint3 codes and FP16 group scales.

    Signed codes are -3..3 and stored as unsigned 0..6.  Accumulation behavior
    belongs to the future CUDA W3A16 kernel; this phase measures representation
    quality and disk/cache budget only.
    """
    weights = np.asarray(matrix, dtype=np.float32)
    if weights.ndim != 2 or weights.shape[1] % int(group_size):
        raise ValueError("matrix columns must be divisible by group_size")
    groups = weights.reshape(weights.shape[0], -1, int(group_size))
    absmax = np.max(np.abs(groups), axis=2)
    safe = absmax / np.float32(3.0)
    safe[safe == 0] = 1.0
    if method == "mse":
        # Alternating least squares for the symmetric {-3..3} codebook.
        # Fixed codes have closed-form optimal scale dot(w,q)/dot(q,q).
        for _ in range(int(iterations)):
            signed = np.clip(
                np.rint(groups / safe[:, :, None]), -3, 3
            )
            denominator = np.sum(signed * signed, axis=2)
            numerator = np.sum(groups * signed, axis=2)
            updated = np.divide(
                numerator,
                denominator,
                out=safe.copy(),
                where=denominator > 0,
            )
            safe = np.maximum(updated, np.finfo(np.float16).tiny)
    elif method != "absmax":
        raise ValueError(f"unsupported W3 scale method: {method}")
    scales = safe.astype(np.float16)
    # Codes must match serialized FP16 scale, not its pre-rounding FP32 value.
    safe = scales.astype(np.float32)
    signed = np.rint(groups / safe[:, :, None])
    signed = np.clip(signed, -3, 3).astype(np.int8)
    codes = (signed + 3).astype(np.uint8).reshape(-1)
    return pack_u3(codes), scales


def dequantize_symmetric_w3(packed, scales, shape, group_size):
    rows, columns = map(int, shape)
    codes = unpack_u3(packed, rows * columns)
    signed = codes.astype(np.int8) - np.int8(3)
    groups = signed.reshape(rows, columns // int(group_size), int(group_size))
    return (
        groups.astype(np.float32) * np.asarray(scales, dtype=np.float32)[:, :, None]
    ).reshape(rows, columns)


def quantize_row_codebook_w3(matrix, *, iterations=8, chunk_rows=64):
    """Three-bit per-row nonuniform codebook.

    Eight FP16 centroids per output row add only ``128 / columns`` bits per
    weight.  This is an approximate research format, separate from symmetric
    groupwise W3.
    """
    weights = np.asarray(matrix, dtype=np.float32)
    if weights.ndim != 2 or weights.size % 8:
        raise ValueError("row-codebook matrix must be 2D with uint3-aligned size")
    rows, columns = weights.shape
    codebook = np.quantile(
        weights, np.linspace(0.03, 0.97, 8), axis=1
    ).T.astype(np.float32)
    indices = np.empty((rows, columns), dtype=np.uint8)
    for _ in range(int(iterations)):
        max_change = 0.0
        for begin in range(0, rows, int(chunk_rows)):
            end = min(rows, begin + int(chunk_rows))
            values = weights[begin:end]
            current = codebook[begin:end]
            selected = np.abs(
                values[:, :, None] - current[:, None, :]
            ).argmin(axis=2).astype(np.uint8)
            indices[begin:end] = selected
            updated = current.copy()
            for code in range(8):
                mask = selected == code
                count = mask.sum(axis=1)
                total = np.where(mask, values, 0).sum(axis=1)
                updated[:, code] = np.divide(
                    total, count, out=updated[:, code], where=count > 0
                )
            max_change = max(
                max_change, float(np.max(np.abs(updated - current)))
            )
            codebook[begin:end] = updated
        if max_change < 1e-6:
            break
    serialized = codebook.astype(np.float16)
    # Reassign against serialized values so packed codes and KAT agree.
    for begin in range(0, rows, int(chunk_rows)):
        end = min(rows, begin + int(chunk_rows))
        indices[begin:end] = np.abs(
            weights[begin:end, :, None]
            - serialized[begin:end, None, :].astype(np.float32)
        ).argmin(axis=2).astype(np.uint8)
    return pack_u3(indices.reshape(-1)), serialized


def dequantize_row_codebook_w3(packed, codebook, shape):
    rows, columns = map(int, shape)
    codes = unpack_u3(packed, rows * columns).reshape(rows, columns)
    values = np.asarray(codebook, dtype=np.float32)
    if values.shape != (rows, 8):
        raise ValueError("row-codebook shape mismatch")
    return np.take_along_axis(
        values[:, None, :], codes[:, :, None], axis=2
    )[:, :, 0]


def read_mxfp4_matrix(path, name):
    packed_offset, scale_offset, packed_shape, scale_shape = LAYOUT[name]
    source = Path(path)
    if source.stat().st_size != EXPERT_BYTES:
        raise ValueError(f"unexpected expert span: {source.stat().st_size}")
    packed = np.memmap(
        source, mode="r", dtype=np.uint8,
        offset=packed_offset, shape=packed_shape,
    )
    scale = np.memmap(
        source, mode="r", dtype=np.uint8,
        offset=scale_offset, shape=scale_shape,
    )
    return mxfp4.dequant_mxfp4(packed, scale)


def _metrics(reference, candidate, *, seed, activation_count):
    delta = candidate - reference
    ref_energy = float(np.sum(reference.astype(np.float64) ** 2))
    err_energy = float(np.sum(delta.astype(np.float64) ** 2))
    dot = float(np.sum(
        reference.astype(np.float64) * candidate.astype(np.float64)
    ))
    cand_energy = float(np.sum(candidate.astype(np.float64) ** 2))
    rng = np.random.default_rng(seed)
    output = []
    for _ in range(int(activation_count)):
        activation = rng.standard_normal(reference.shape[1], dtype=np.float32)
        expected = reference @ activation
        actual = candidate @ activation
        error = actual - expected
        output.append({
            "cosine": float(np.dot(expected, actual) / (
                np.linalg.norm(expected) * np.linalg.norm(actual)
            )),
            "nrmse": float(np.linalg.norm(error) / np.linalg.norm(expected)),
        })
    return {
        "weight_cosine": dot / math.sqrt(ref_energy * cand_energy),
        "weight_nrmse": math.sqrt(err_energy / ref_energy),
        "weight_max_abs_error": float(np.max(np.abs(delta))),
        "activation_output": output,
        "activation_output_cosine_mean": float(np.mean([
            item["cosine"] for item in output
        ])),
        "activation_output_nrmse_mean": float(np.mean([
            item["nrmse"] for item in output
        ])),
    }


def evaluate_matrix(
    path, name, group_sizes, *, methods, seed, activation_count
):
    load_started = time.perf_counter()
    reference = read_mxfp4_matrix(path, name)
    load_seconds = time.perf_counter() - load_started
    values = int(reference.size)
    mxfp4_bytes = values // 2 + values // 32
    cases = []
    for method in methods:
        for group_size in group_sizes:
            started = time.perf_counter()
            packed, scales = quantize_symmetric_w3(
                reference, group_size, method=method
            )
            encode_seconds = time.perf_counter() - started
            started = time.perf_counter()
            candidate = dequantize_symmetric_w3(
                packed, scales, reference.shape, group_size
            )
            decode_seconds = time.perf_counter() - started
            w3_bytes = int(packed.nbytes + scales.nbytes)
            cases.append({
                "method": method,
                "group_size": int(group_size),
                "packed_code_bytes": int(packed.nbytes),
                "scale_bytes": int(scales.nbytes),
                "w3_total_bytes": w3_bytes,
                "mxfp4_total_bytes": int(mxfp4_bytes),
                "disk_reduction_pct": 100.0 * (1.0 - w3_bytes / mxfp4_bytes),
                "effective_bits_per_weight": 8.0 * w3_bytes / values,
                "encode_seconds": encode_seconds,
                "decode_seconds": decode_seconds,
                "metrics": _metrics(
                    reference, candidate,
                    seed=seed + int(group_size),
                    activation_count=activation_count,
                ),
            })
            del candidate
    return {
        "expert_path": str(Path(path).resolve()),
        "matrix": name,
        "shape": list(reference.shape),
        "mxfp4_load_dequant_seconds": load_seconds,
        "cases": cases,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--expert", action="append", required=True)
    parser.add_argument("--matrix", action="append", choices=sorted(LAYOUT), default=[])
    parser.add_argument("--groups", nargs="+", type=int, default=[32, 64, 128])
    parser.add_argument(
        "--methods", nargs="+", choices=("absmax", "mse"),
        default=["absmax", "mse"],
    )
    parser.add_argument("--activations", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260804)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    matrices = args.matrix or ["w1", "w2", "w3"]
    started = time.time()
    samples = []
    for expert_index, expert in enumerate(args.expert):
        for matrix_index, name in enumerate(matrices):
            samples.append(evaluate_matrix(
                expert, name, args.groups, methods=args.methods,
                seed=args.seed + expert_index * 1000 + matrix_index * 100,
                activation_count=args.activations,
            ))
    result = {
        "schema": "deltafin.int3-representative-expert.v1",
        "classification": "approximate_opt_in",
        "source_format": "MXFP4 e2m1 with e8m0 group32 scale",
        "candidate": "symmetric W3 with FP16 group scale",
        "groups": list(args.groups),
        "methods": list(args.methods),
        "samples": samples,
        "elapsed_seconds": time.time() - started,
        "full_pool_conversion": False,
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
