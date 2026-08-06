#!/usr/bin/env python3
"""QKV row-stacked packed INT8 CUDA GEMV microbenchmark.

Compares three independent Q/K/V ``cuda_moe.int8_gemv`` calls (A) with one
row-stacked ``[3N, K]`` call (B).  Import is CPU-only; CUDA dependencies load
only when the real benchmark runtime is prepared.
"""

from __future__ import annotations

import argparse
import datetime as dt
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
from typing import Any, Iterable, Protocol, Sequence


SCHEMA = "deltafin.cuda_int8_qkv_grouped_benchmark.v1"
QKV_ROLES = ("q_proj", "k_proj", "v_proj")
PROJECTION_ROWS = 12_288
HIDDEN_COLS = 7_168
STACKED_ROWS = len(QKV_ROLES) * PROJECTION_ROWS
QWEIGHT_BYTES = PROJECTION_ROWS * HIDDEN_COLS
SCALE_DISK_BYTES = PROJECTION_ROWS * 2
SCALE_RUNTIME_BYTES = PROJECTION_ROWS * 4
STACKED_QWEIGHT_BYTES = len(QKV_ROLES) * QWEIGHT_BYTES
STACKED_SCALE_DISK_BYTES = len(QKV_ROLES) * SCALE_DISK_BYTES
STACKED_SCALE_RUNTIME_BYTES = len(QKV_ROLES) * SCALE_RUNTIME_BYTES
PREFIX = "language_model.model.layers.1.self_attn"
MEASUREMENT_SCOPE = "provider-call/kernel-only"
REQUIRED_MEMORY_MAX_BYTES = 96 * (1 << 30)


class BenchmarkError(RuntimeError):
    """Input, exactness, provider, or runtime benchmark contract failed."""


@dataclass(frozen=True)
class BenchmarkConfig:
    repo_root: Path
    device: int = 0
    tokens: tuple[int, ...] = (1, 2)
    warmup: int = 5
    iterations: int = 20
    seed: int = 20_260_802
    expected_cc: tuple[int, int] = (12, 1)
    expected_warps: int = 1


class BenchmarkRuntime(Protocol):
    def prepare(self) -> None: ...
    def model_metadata(self) -> dict[str, Any]: ...
    def device_metadata(self) -> dict[str, Any]: ...
    def precision_metadata(self) -> dict[str, Any]: ...
    def verify(self, tokens: int) -> dict[str, Any]: ...
    def warmup(self, tokens: int, count: int) -> None: ...
    def measure_pairs(
        self, tokens: int, count: int
    ) -> Iterable[dict[str, Any]]: ...
    def provider_metadata(self) -> dict[str, Any]: ...
    def allocator_metadata(self) -> dict[str, Any]: ...
    def close(self) -> None: ...


def validate_model_layout(
    entries: dict[str, dict[str, Any]],
    qweight_bytes: dict[str, int],
    scale_bytes: dict[str, int],
) -> dict[str, Any]:
    """Validate fixed real K3 layer-1 QKV packed row-INT8 layout."""
    expected_shape = [PROJECTION_ROWS, HIDDEN_COLS]
    projections: list[dict[str, Any]] = []
    for role in QKV_ROLES:
        entry = entries.get(role)
        if not isinstance(entry, dict):
            raise BenchmarkError(f"inventory missing QKV role {role}")
        if entry.get("dtype") != "BF16":
            raise BenchmarkError(
                f"{role} inventory dtype mismatch: expected BF16, "
                f"got {entry.get('dtype')!r}"
            )
        if entry.get("shape") != expected_shape:
            raise BenchmarkError(
                f"{role} inventory shape mismatch: expected "
                f"{expected_shape}, got {entry.get('shape')!r}"
            )
        if qweight_bytes.get(role) != QWEIGHT_BYTES:
            raise BenchmarkError(
                f"{role} INT8 weight size mismatch: expected "
                f"{QWEIGHT_BYTES}, got {qweight_bytes.get(role)!r}"
            )
        if scale_bytes.get(role) != SCALE_DISK_BYTES:
            raise BenchmarkError(
                f"{role} FP16 scale size mismatch: expected "
                f"{SCALE_DISK_BYTES}, got {scale_bytes.get(role)!r}"
            )
        projections.append(
            {
                "role": role,
                "tensor": f"{PREFIX}.{role}.weight",
                "shape": list(expected_shape),
                "qweight_bytes": QWEIGHT_BYTES,
                "scale_disk_bytes": SCALE_DISK_BYTES,
                "scale_runtime_bytes": SCALE_RUNTIME_BYTES,
            }
        )
    packed_runtime = STACKED_QWEIGHT_BYTES + STACKED_SCALE_RUNTIME_BYTES
    return {
        "projection_shape": expected_shape,
        "row_stacked_shape": [STACKED_ROWS, HIDDEN_COLS],
        "row_stacked_qweight_bytes": STACKED_QWEIGHT_BYTES,
        "row_stacked_scale_disk_bytes": STACKED_SCALE_DISK_BYTES,
        "row_stacked_scale_runtime_bytes": STACKED_SCALE_RUNTIME_BYTES,
        "packed_runtime_bytes": packed_runtime,
        "dense_fp32_weight_bytes": STACKED_QWEIGHT_BYTES * 4,
        "single_call_count": len(QKV_ROLES),
        "grouped_call_count": 1,
        "projections": projections,
    }


def _file_metadata(
    path: Path, *, digest_content: bool = False
) -> dict[str, Any]:
    logical = path.expanduser()
    resolved = logical.resolve(strict=True)
    before = resolved.stat()
    result = {
        "path": str(logical.resolve(strict=False)),
        "resolved_path": str(resolved),
        "size_bytes": before.st_size,
        "mtime_ns": before.st_mtime_ns,
        "device_id": before.st_dev,
        "inode": before.st_ino,
    }
    if digest_content:
        digest = hashlib.sha256()
        with resolved.open("rb") as source:
            while block := source.read(1 << 20):
                digest.update(block)
        after = resolved.stat()
        identity_before = (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
        )
        identity_after = (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        )
        if identity_after != identity_before:
            raise BenchmarkError(f"file changed while hashing: {resolved}")
        result["sha256"] = digest.hexdigest()
    return result


def build_content_digest_contract(
    projections: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build deterministic six-file QKV content manifest from SHA-256s."""
    if len(projections) != len(QKV_ROLES):
        raise BenchmarkError("QKV digest manifest projection count mismatch")
    entries = []
    for expected_role, projection in zip(QKV_ROLES, projections):
        if projection.get("role") != expected_role:
            raise BenchmarkError("QKV digest manifest role order mismatch")
        for kind, expected_size in (
            ("qweight_file", QWEIGHT_BYTES),
            ("scale_file", SCALE_DISK_BYTES),
        ):
            metadata = projection.get(kind)
            if not isinstance(metadata, dict):
                raise BenchmarkError(f"QKV {kind} digest metadata missing")
            digest = metadata.get("sha256")
            if not _is_sha256(digest):
                raise BenchmarkError(f"QKV {kind} SHA-256 malformed")
            if metadata.get("size_bytes") != expected_size:
                raise BenchmarkError(f"QKV {kind} size mismatch in manifest")
            entries.append(
                {
                    "role": expected_role,
                    "kind": kind,
                    "size_bytes": expected_size,
                    "sha256": digest,
                }
            )
    encoded = json.dumps(
        entries, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return {
        "algorithm": "sha256",
        "complete": True,
        "file_count": len(entries),
        "manifest_entries": entries,
        "manifest_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def inspect_model_files(
    repo_root: Path, *, digest_contents: bool = False
) -> dict[str, Any]:
    """Validate inventory and packed Q/K/V files without loading weights."""
    root = repo_root.expanduser().resolve(strict=True)
    inventory_path = root / "k3-meta" / "tensor_inventory_offsets.json"
    with inventory_path.open("r", encoding="utf-8") as source:
        inventory = json.load(source)
    if not isinstance(inventory, dict):
        raise BenchmarkError("tensor inventory root must be an object")

    tensor_dir = root / "k3-resident-int8" / "tensors"
    entries: dict[str, dict[str, Any]] = {}
    qweight_files: dict[str, dict[str, Any]] = {}
    scale_files: dict[str, dict[str, Any]] = {}
    for role in QKV_ROLES:
        tensor = f"{PREFIX}.{role}.weight"
        entry = inventory.get(tensor)
        if not isinstance(entry, dict):
            raise BenchmarkError(f"tensor inventory missing {tensor}")
        entries[role] = entry
        qweight_files[role] = _file_metadata(
            tensor_dir / f"{tensor}.i8", digest_content=digest_contents
        )
        scale_files[role] = _file_metadata(
            tensor_dir / f"{tensor}.sc", digest_content=digest_contents
        )

    layout = validate_model_layout(
        entries,
        {role: int(meta["size_bytes"])
         for role, meta in qweight_files.items()},
        {role: int(meta["size_bytes"])
         for role, meta in scale_files.items()},
    )
    projections = []
    for projection in layout["projections"]:
        role = str(projection["role"])
        projections.append(
            {
                **projection,
                "inventory_entry": entries[role],
                "qweight_file": qweight_files[role],
                "scale_file": scale_files[role],
            }
        )
    result = {
        **layout,
        "repo_root": str(root),
        "inventory_file": _file_metadata(
            inventory_path, digest_content=digest_contents
        ),
        "projections": projections,
    }
    result["content_digest_contract"] = (
        build_content_digest_contract(projections)
        if digest_contents
        else {
            "algorithm": "sha256",
            "complete": False,
            "file_count": 0,
            "manifest_entries": [],
            "manifest_sha256": None,
        }
    )
    return result


def library_metadata(path: Path) -> dict[str, Any]:
    """Return immutable native-provider identity evidence."""
    resolved = path.expanduser().resolve(strict=True)
    digest = hashlib.sha256()
    with resolved.open("rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": digest.hexdigest(),
    }


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize_us(samples: Iterable[float]) -> dict[str, float | int]:
    values = [float(value) for value in samples]
    if not values or any(
        not math.isfinite(value) or value < 0 for value in values
    ):
        raise ValueError("timing samples must be finite and non-negative")
    median = statistics.median(values)
    return {
        "samples": len(values),
        "median_us": median,
        "p95_us": _percentile(values, 0.95),
        "mad_us": statistics.median(abs(value - median) for value in values),
        "min_us": min(values),
        "max_us": max(values),
        "mean_us": statistics.fmean(values),
    }


def summarize_pairs(samples: Iterable[dict[str, Any]]) -> dict[str, Any]:
    pairs = [dict(sample) for sample in samples]
    if not pairs:
        raise ValueError("paired timing samples must not be empty")
    expected_orders = ("AB", "BA")
    orders = {order: 0 for order in expected_orders}
    single: list[float] = []
    grouped: list[float] = []
    ratios: list[float] = []
    for index, sample in enumerate(pairs):
        if sample.get("repetition") != index:
            raise ValueError("paired timing repetitions must be contiguous")
        expected_order = expected_orders[index % 2]
        order = sample.get("order")
        if order != expected_order:
            raise ValueError(
                f"paired timing order mismatch: expected {expected_order}, "
                f"got {order!r}"
            )
        a = float(sample.get("three_single_us", math.nan))
        b = float(sample.get("row_stacked_grouped_us", math.nan))
        if not all(math.isfinite(value) and value > 0 for value in (a, b)):
            raise ValueError("paired timings must be finite and positive")
        orders[order] += 1
        single.append(a)
        grouped.append(b)
        ratios.append(a / b)
    ratio_summary = summarize_us(ratios)
    return {
        "measurement_scope": MEASUREMENT_SCOPE,
        "three_single": summarize_us(single),
        "row_stacked_grouped": summarize_us(grouped),
        "orders": orders,
        "paired_ratio": {
            "meaning": "three_single_us / row_stacked_grouped_us",
            "samples": ratio_summary["samples"],
            "median": ratio_summary["median_us"],
            "p95": ratio_summary["p95_us"],
            "mad": ratio_summary["mad_us"],
            "min": ratio_summary["min_us"],
            "max": ratio_summary["max_us"],
            "mean": ratio_summary["mean_us"],
        },
        "ratio_of_medians": (
            statistics.median(single) / statistics.median(grouped)
        ),
        "raw_pairs": pairs,
    }


def expected_grouped_output_view_contract(
    tokens: int, *, storage_data_ptr: int = 1
) -> dict[str, Any]:
    """Expected zero-copy Q/K/V views over one grouped output allocation."""
    if tokens not in (1, 2):
        raise ValueError("grouped output view contract accepts T=1 or T=2")
    if type(storage_data_ptr) is not int or storage_data_ptr <= 0:
        raise ValueError("storage_data_ptr must be a positive integer")
    return {
        "split_operation": "slice(dim=1)",
        "role_order": list(QKV_ROLES),
        "base_shape": [tokens, STACKED_ROWS],
        "base_stride": [STACKED_ROWS, 1],
        "base_contiguous": True,
        "base_storage_data_ptr": storage_data_ptr,
        "views": [
            {
                "role": role,
                "shape": [tokens, PROJECTION_ROWS],
                "stride": [STACKED_ROWS, 1],
                "storage_offset": index * PROJECTION_ROWS,
                # With T=1, leading stride is irrelevant to contiguity. For
                # T=2 the row gap makes each zero-copy column view strided.
                "contiguous": tokens == 1,
                "storage_data_ptr": storage_data_ptr,
                "shares_base_storage": True,
            }
            for index, role in enumerate(QKV_ROLES)
        ],
    }


def validate_grouped_output_view_contract(
    contract: dict[str, Any], tokens: int
) -> None:
    """Fail closed on role, shape, stride, offset, or storage drift."""
    base_ptr = contract.get("base_storage_data_ptr")
    if type(base_ptr) is not int or base_ptr <= 0:
        raise BenchmarkError("grouped output base storage identity invalid")
    expected = expected_grouped_output_view_contract(
        tokens, storage_data_ptr=base_ptr
    )
    if contract != expected:
        raise BenchmarkError(
            "grouped output view contract mismatch: expected "
            f"{expected!r}, got {contract!r}"
        )


def expected_qkv_storage_contract(
    *, qweight_storage_data_ptr: int = 101,
    scale_storage_data_ptr: int = 202,
) -> dict[str, Any]:
    """Expected Q/K/V row views over one weight and one scale allocation."""
    for name, pointer in (
        ("qweight", qweight_storage_data_ptr),
        ("scale", scale_storage_data_ptr),
    ):
        if type(pointer) is not int or pointer <= 0:
            raise ValueError(f"{name} storage pointer must be positive")
    return {
        "role_order": list(QKV_ROLES),
        "qweight_base": {
            "shape": [STACKED_ROWS, HIDDEN_COLS],
            "stride": [HIDDEN_COLS, 1],
            "storage_offset": 0,
            "contiguous": True,
            "storage_data_ptr": qweight_storage_data_ptr,
        },
        "scale_base": {
            "shape": [STACKED_ROWS],
            "stride": [1],
            "storage_offset": 0,
            "contiguous": True,
            "storage_data_ptr": scale_storage_data_ptr,
        },
        "views": [
            {
                "role": role,
                "qweight_shape": [PROJECTION_ROWS, HIDDEN_COLS],
                "qweight_stride": [HIDDEN_COLS, 1],
                "qweight_storage_offset": index * QWEIGHT_BYTES,
                "qweight_contiguous": True,
                "qweight_storage_data_ptr": qweight_storage_data_ptr,
                "qweight_shares_base_storage": True,
                "scale_shape": [PROJECTION_ROWS],
                "scale_stride": [1],
                "scale_storage_offset": index * PROJECTION_ROWS,
                "scale_contiguous": True,
                "scale_storage_data_ptr": scale_storage_data_ptr,
                "scale_shares_base_storage": True,
            }
            for index, role in enumerate(QKV_ROLES)
        ],
    }


def validate_qkv_storage_contract(contract: dict[str, Any]) -> None:
    """Reject copied, reordered, offset, strided, or noncontiguous views."""
    qweight_base = contract.get("qweight_base")
    scale_base = contract.get("scale_base")
    if not isinstance(qweight_base, dict) or not isinstance(scale_base, dict):
        raise BenchmarkError("QKV base storage evidence missing")
    qweight_ptr = qweight_base.get("storage_data_ptr")
    scale_ptr = scale_base.get("storage_data_ptr")
    if (
        type(qweight_ptr) is not int
        or qweight_ptr <= 0
        or type(scale_ptr) is not int
        or scale_ptr <= 0
    ):
        raise BenchmarkError("QKV base storage identity invalid")
    expected = expected_qkv_storage_contract(
        qweight_storage_data_ptr=qweight_ptr,
        scale_storage_data_ptr=scale_ptr,
    )
    if contract != expected:
        raise BenchmarkError(
            f"QKV storage contract mismatch: expected {expected!r}, "
            f"got {contract!r}"
        )


def _require_downstream_role_consumer(contract: dict[str, Any]) -> None:
    if contract.get("scope") != "local-correctness-only":
        raise BenchmarkError("downstream consumer scope mismatch")
    if contract.get("operation") != "role-dispatch identity":
        raise BenchmarkError("downstream consumer operation mismatch")
    if contract.get("bitwise_exact") is not True:
        raise BenchmarkError("downstream consumer bitwise contract failed")
    roles = contract.get("roles")
    if not isinstance(roles, list) or len(roles) != len(QKV_ROLES):
        raise BenchmarkError("downstream consumer role evidence malformed")
    for expected_role, evidence in zip(QKV_ROLES, roles):
        if (
            not isinstance(evidence, dict)
            or evidence.get("role") != expected_role
            or evidence.get("bitwise_exact") is not True
        ):
            raise BenchmarkError("downstream consumer role contract failed")


def expected_provider_counters(
    *, tokens: tuple[int, ...], warmup: int, iterations: int
) -> dict[str, int]:
    """Exact native counter deltas for this fixed two-mode campaign."""
    # Verification runs A/B twice. Each warmup and measurement repetition
    # runs A/B once. A is three GEMVs; B is one row-stacked GEMV.
    calls_per_token_case = 8 + 4 * (warmup + iterations)
    logical_weight_passes = 4 + 2 * (warmup + iterations)
    return {
        "native_call_delta": len(tokens) * calls_per_token_case,
        "native_token_delta": sum(tokens) * calls_per_token_case,
        "native_weight_bytes_delta": (
            len(tokens)
            * STACKED_QWEIGHT_BYTES
            * logical_weight_passes
        ),
    }


def _validate_config(config: BenchmarkConfig) -> None:
    if config.device < 0 or config.seed < 0:
        raise ValueError("device and seed must be non-negative")
    if config.tokens != (1, 2):
        raise ValueError("exact QKV grouped campaign requires tokens=(1, 2)")
    if config.warmup <= 0:
        raise ValueError("warmup must be positive")
    if config.iterations < 2 or config.iterations % 2:
        raise ValueError("iterations must be even and at least two for AB/BA")
    if config.expected_cc != (12, 1):
        raise ValueError("this GB10 benchmark requires expected_cc=(12, 1)")
    if config.expected_warps not in {1, 4, 8}:
        raise ValueError("expected_warps must be one of 1, 4, or 8")


def _config_json(config: BenchmarkConfig) -> dict[str, Any]:
    return {
        "repo_root": str(config.repo_root.expanduser().resolve(strict=False)),
        "device": config.device,
        "tokens": list(config.tokens),
        "warmup": config.warmup,
        "iterations": config.iterations,
        "seed": config.seed,
        "expected_cc": list(config.expected_cc),
        "expected_warps": config.expected_warps,
    }


def _require_model_metadata(model: dict[str, Any]) -> None:
    expected = {
        "projection_shape": [PROJECTION_ROWS, HIDDEN_COLS],
        "row_stacked_shape": [STACKED_ROWS, HIDDEN_COLS],
        "packed_runtime_bytes": (
            STACKED_QWEIGHT_BYTES + STACKED_SCALE_RUNTIME_BYTES
        ),
    }
    for field, value in expected.items():
        if model.get(field) != value:
            raise BenchmarkError(
                f"model {field} mismatch: expected {value!r}, "
                f"got {model.get(field)!r}"
            )
    storage = model.get("storage_contract")
    if not isinstance(storage, dict):
        raise BenchmarkError("model storage contract missing")
    validate_qkv_storage_contract(storage)
    projections = model.get("projections")
    if not isinstance(projections, list):
        raise BenchmarkError("model projection digest evidence missing")
    rebuilt_digest_contract = build_content_digest_contract(projections)
    if model.get("content_digest_contract") != rebuilt_digest_contract:
        raise BenchmarkError("model content digest manifest mismatch")


def _require_device(
    device: dict[str, Any], expected_cc: tuple[int, int]
) -> None:
    if device.get("capability") != list(expected_cc):
        raise BenchmarkError(
            "CUDA compute capability mismatch: expected "
            f"{list(expected_cc)}, got {device.get('capability')!r}"
        )


def _require_precision(precision: dict[str, Any]) -> None:
    expected = {
        "qweight": "int8",
        "row_scale_runtime": "float32",
        "activation": "float32",
        "accumulation": "float32",
        "allow_tf32": False,
    }
    for field, value in expected.items():
        if precision.get(field) != value:
            raise BenchmarkError(
                f"precision {field} mismatch: expected {value!r}, "
                f"got {precision.get(field)!r}"
            )


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _require_exact_verification(
    verification: dict[str, Any], tokens: int
) -> None:
    if verification.get("tokens") != tokens:
        raise BenchmarkError("verification token count mismatch")
    for field in (
        "all_finite",
        "single_repeat_exact",
        "grouped_repeat_exact",
        "cross_bitwise_exact",
    ):
        if verification.get(field) is not True:
            raise BenchmarkError(f"verification {field} failed")
    if verification.get("mismatch_count") != 0:
        raise BenchmarkError("verification mismatch_count is not zero")
    if verification.get("elements") != tokens * STACKED_ROWS:
        raise BenchmarkError("verification element count mismatch")
    if verification.get("max_abs") != 0.0:
        raise BenchmarkError("bitwise verification max_abs is not zero")
    hashes = [
        verification.get(field)
        for field in (
            "single_output_sha256",
            "single_repeat_sha256",
            "grouped_output_sha256",
            "grouped_repeat_sha256",
        )
    ]
    if not all(_is_sha256(value) for value in hashes):
        raise BenchmarkError("verification SHA-256 evidence is malformed")
    if len(set(hashes)) != 1:
        raise BenchmarkError("verification output SHA-256 values differ")
    views = verification.get("grouped_output_views")
    if not isinstance(views, dict):
        raise BenchmarkError("grouped output view evidence missing")
    validate_grouped_output_view_contract(views, tokens)
    consumer = verification.get("downstream_role_consumer")
    if not isinstance(consumer, dict):
        raise BenchmarkError("downstream consumer evidence missing")
    _require_downstream_role_consumer(consumer)


def _require_native_provider(
    provider: dict[str, Any], config: BenchmarkConfig
) -> None:
    expected = {
        "module": "cuda_moe",
        "operator": "int8_gemv",
        "schema": "deltafin::k3_cuda_int8_gemv",
        "abi_version": 2,
        "native_enabled": True,
        "native_warps": config.expected_warps,
        "native_variant": f"warp{config.expected_warps}",
        "native_symbol": {
            1: "k3_cuda_int8_gemv",
            4: "k3_cuda_int8_gemv_warp4",
            8: "k3_cuda_int8_gemv_warp8",
        }[config.expected_warps],
    }
    for field, value in expected.items():
        if provider.get(field) != value:
            raise BenchmarkError(
                f"provider {field} mismatch: expected {value!r}, "
                f"got {provider.get(field)!r}"
            )
    counters = expected_provider_counters(
        tokens=config.tokens,
        warmup=config.warmup,
        iterations=config.iterations,
    )
    for field, value in counters.items():
        if provider.get(field) != value:
            raise BenchmarkError(
                f"provider {field} mismatch: expected {value}, "
                f"got {provider.get(field)!r}"
            )
    library = provider.get("native_library")
    if not isinstance(library, dict):
        raise BenchmarkError("provider native_library metadata missing")
    if (
        not isinstance(library.get("path"), str)
        or type(library.get("size_bytes")) is not int
        or library["size_bytes"] <= 0
        or not _is_sha256(library.get("sha256"))
    ):
        raise BenchmarkError("provider native_library metadata malformed")
    _require_native_self_test(
        provider.get("native_self_test"),
        device=config.device,
        symbol=str(expected["native_symbol"]),
        variant=str(expected["native_variant"]),
        warps=config.expected_warps,
    )


def _require_native_self_test(
    self_test: Any,
    *,
    device: int,
    symbol: str,
    variant: str,
    warps: int,
) -> None:
    if not isinstance(self_test, dict):
        raise BenchmarkError("provider native_self_test evidence missing")
    expected_self_test = {
        "device": device,
        "symbol": symbol,
        "variant": variant,
        "warps": warps,
        "repeat_exact": True,
        "analytical_exact": True,
        "tokens": 2,
    }
    for field, value in expected_self_test.items():
        if self_test.get(field) != value:
            raise BenchmarkError(
                f"provider native_self_test {field} mismatch: expected "
                f"{value!r}, got {self_test.get(field)!r}"
            )
    max_abs = self_test.get("max_abs")
    if (
        isinstance(max_abs, bool)
        or not isinstance(max_abs, (int, float))
        or not math.isfinite(float(max_abs))
        or float(max_abs) != 0.0
    ):
        raise BenchmarkError(
            "provider native_self_test max_abs must be finite zero"
        )


def validate_cgroup_contract(cgroup: dict[str, Any]) -> dict[str, Any]:
    """Require systemd MemoryMax=96G and complete zero-swap evidence."""
    if cgroup.get("memory_swap_max_enforcement") != "external":
        raise BenchmarkError("cgroup enforcement metadata mismatch")
    path = cgroup.get("cgroup_v2_path")
    if not isinstance(path, str) or not path.startswith("/"):
        raise BenchmarkError("cgroup v2 service path missing")

    numeric_fields = (
        "memory_current",
        "memory_peak",
        "memory_max",
        "memory_swap_current",
        "memory_swap_peak",
        "memory_swap_max",
    )
    for field in numeric_fields:
        value = cgroup.get(field)
        if type(value) is not int or value < 0:
            raise BenchmarkError(
                f"cgroup {field} must be a non-negative integer"
            )
    if cgroup["memory_max"] != REQUIRED_MEMORY_MAX_BYTES:
        raise BenchmarkError(
            "cgroup memory.max mismatch: expected "
            f"{REQUIRED_MEMORY_MAX_BYTES}, got {cgroup['memory_max']}"
        )
    for field in ("memory_swap_current", "memory_swap_peak", "memory_swap_max"):
        if cgroup[field] != 0:
            raise BenchmarkError(f"cgroup {field} must be zero")
    if cgroup["memory_current"] > REQUIRED_MEMORY_MAX_BYTES:
        raise BenchmarkError("cgroup memory.current exceeds memory.max")
    if cgroup["memory_peak"] > REQUIRED_MEMORY_MAX_BYTES:
        raise BenchmarkError("cgroup memory.peak exceeds memory.max")
    return {
        "verified": True,
        "launcher": "external-user-systemd-service",
        "memory_max_bytes": REQUIRED_MEMORY_MAX_BYTES,
        "memory_swap_max_bytes": 0,
        "memory_swap_current_bytes": 0,
        "memory_swap_peak_bytes": 0,
        "cgroup_v2_path": path,
        "observed_memory_current_bytes": cgroup["memory_current"],
        "observed_memory_peak_bytes": cgroup["memory_peak"],
    }


def run_campaign(
    config: BenchmarkConfig, runtime: BenchmarkRuntime
) -> dict[str, Any]:
    """Run correctness-gated T=1/T=2 AB/BA microbenchmark campaign."""
    _validate_config(config)
    try:
        runtime.prepare()
        model = runtime.model_metadata()
        _require_model_metadata(model)
        device = runtime.device_metadata()
        _require_device(device, config.expected_cc)
        precision = runtime.precision_metadata()
        _require_precision(precision)

        verifications: dict[int, dict[str, Any]] = {}
        for tokens in config.tokens:
            verification = runtime.verify(tokens)
            _require_exact_verification(verification, tokens)
            verifications[tokens] = verification

        cases: list[dict[str, Any]] = []
        for tokens in config.tokens:
            runtime.warmup(tokens, config.warmup)
            pairs = list(runtime.measure_pairs(tokens, config.iterations))
            if len(pairs) != config.iterations:
                raise BenchmarkError(
                    f"runtime returned {len(pairs)} pairs; expected "
                    f"{config.iterations}"
                )
            cases.append(
                {
                    "tokens": tokens,
                    "shape_and_bytes": {
                        "hidden_shape": [tokens, HIDDEN_COLS],
                        "hidden_bytes": tokens * HIDDEN_COLS * 4,
                        "output_shape": [tokens, STACKED_ROWS],
                        "output_bytes": tokens * STACKED_ROWS * 4,
                        "three_single_logical_weight_bytes": (
                            STACKED_QWEIGHT_BYTES
                        ),
                        "row_stacked_grouped_logical_weight_bytes": (
                            STACKED_QWEIGHT_BYTES
                        ),
                        "three_single_launches": 3,
                        "row_stacked_grouped_launches": 1,
                    },
                    "verification": verifications[tokens],
                    "timing": summarize_pairs(pairs),
                }
            )

        provider = runtime.provider_metadata()
        _require_native_provider(provider, config)
        allocator = runtime.allocator_metadata()
        cgroup = allocator.get("cgroup")
        if not isinstance(cgroup, dict):
            raise BenchmarkError("allocator cgroup evidence missing")
        resource_contract = validate_cgroup_contract(cgroup)
        return {
            "schema": SCHEMA,
            "created_at": dt.datetime.now(dt.UTC).isoformat(),
            "measurement_scope": MEASUREMENT_SCOPE,
            "measurement_contract": {
                "includes": [
                    "CUDA-event time around cuda_moe.int8_gemv provider calls"
                ],
                "excludes": [
                    "weight loading",
                    "grouped output split/view construction",
                    "downstream consumer work",
                    "full-model I/O and orchestration",
                ],
                "performance_claim_scope": "local microbenchmark only",
            },
            "config": _config_json(config),
            "model": model,
            "device": device,
            "precision": precision,
            "provider": provider,
            "allocator": allocator,
            "resource_contract": resource_contract,
            "cases": cases,
        }
    finally:
        runtime.close()


def _tensor_sha256(tensor) -> str:
    cpu = tensor.detach().contiguous().cpu()
    return hashlib.sha256(cpu.numpy().tobytes()).hexdigest()


def _read_text_value(path: Path) -> str | int | None:
    try:
        value = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if value == "max":
        return value
    try:
        return int(value)
    except ValueError:
        return value


def cgroup_memory_metadata() -> dict[str, Any]:
    """Report external cgroup guard and swap state; never mutate it."""
    result: dict[str, Any] = {
        "memory_swap_max_enforcement": "external",
    }
    try:
        lines = Path("/proc/self/cgroup").read_text(
            encoding="utf-8"
        ).splitlines()
        unified = next(
            (line.split("::", 1)[1] for line in lines if "::" in line),
            None,
        )
    except OSError as exc:
        result["read_error"] = f"{type(exc).__name__}: {exc}"
        return result
    if unified is None:
        result["cgroup_v2_path"] = None
        return result
    directory = Path("/sys/fs/cgroup") / unified.lstrip("/")
    result["cgroup_v2_path"] = unified
    for name in (
        "memory.current",
        "memory.peak",
        "memory.max",
        "memory.swap.current",
        "memory.swap.peak",
        "memory.swap.max",
    ):
        result[name.replace(".", "_")] = _read_text_value(directory / name)
    return result


class CudaQkvGroupedRuntime:
    """Real CUDA runtime; construction and module import remain CPU-only."""

    def __init__(self, config: BenchmarkConfig) -> None:
        self.config = config
        self.torch = None
        self.cuda_moe = None
        self.device = None
        self.model: dict[str, Any] | None = None
        self.qweight = None
        self.scale = None
        self.hidden = None
        self._hidden_sha256: dict[int, str] = {}
        self._storage_contract: dict[str, Any] | None = None
        self._stats_before: dict[str, Any] | None = None
        self._allocated_before = 0
        self._reserved_before = 0
        self._previous_allow_tf32: bool | None = None
        self._previous_matmul_precision: str | None = None

    def prepare(self) -> None:
        self.model = inspect_model_files(
            self.config.repo_root, digest_contents=True
        )

        # cuda_moe selects native warp variant at import time. A pre-imported
        # module with different selection would invalidate attribution.
        requested_warps = str(self.config.expected_warps)
        loaded = sys.modules.get("cuda_moe")
        if loaded is not None:
            actual = getattr(loaded, "INT8_GEMV_WARPS", None)
            if actual != self.config.expected_warps:
                raise BenchmarkError(
                    "cuda_moe was already imported with INT8_GEMV_WARPS="
                    f"{actual!r}; requested {self.config.expected_warps}"
                )
        else:
            os.environ["K3_CUDA_INT8_GEMV_WARPS"] = requested_warps

        # Lazy imports preserve CPU-only test and --help behavior.
        import torch
        import cuda_moe

        self.torch = torch
        self.cuda_moe = cuda_moe
        if not torch.cuda.is_available():
            raise BenchmarkError("PyTorch reports no available CUDA device")
        visible = torch.cuda.device_count()
        if self.config.device >= visible:
            raise BenchmarkError(
                f"cuda:{self.config.device} unavailable; visible devices={visible}"
            )
        self.device = torch.device("cuda", self.config.device)
        torch.cuda.set_device(self.device)
        capability = tuple(torch.cuda.get_device_capability(self.device))
        if capability != self.config.expected_cc:
            raise BenchmarkError(
                f"cuda:{self.config.device} capability {capability} does not "
                f"match required {self.config.expected_cc}"
            )

        self._previous_allow_tf32 = bool(
            torch.backends.cuda.matmul.allow_tf32
        )
        self._previous_matmul_precision = (
            torch.get_float32_matmul_precision()
            if hasattr(torch, "get_float32_matmul_precision")
            else None
        )
        torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("highest")

        if not cuda_moe.int8_gemv_available(self.device):
            stats = cuda_moe.stats(self.device)
            raise BenchmarkError(
                "native packed-int8 provider unavailable: "
                f"{stats.get('int8_gemv_reason') or stats.get('reason')}"
            )
        initial_stats = cuda_moe.stats(self.device)
        if initial_stats.get("int8_gemv_warps") != self.config.expected_warps:
            raise BenchmarkError(
                "native packed-int8 provider warp selection mismatch: "
                f"{initial_stats.get('int8_gemv_warps')!r}"
            )
        _require_native_self_test(
            initial_stats.get("int8_gemv_self_test"),
            device=self.config.device,
            symbol={
                1: "k3_cuda_int8_gemv",
                4: "k3_cuda_int8_gemv_warp4",
                8: "k3_cuda_int8_gemv_warp8",
            }[self.config.expected_warps],
            variant=f"warp{self.config.expected_warps}",
            warps=self.config.expected_warps,
        )
        self._stats_before = initial_stats

        torch.cuda.reset_peak_memory_stats(self.device)
        self._allocated_before = int(torch.cuda.memory_allocated(self.device))
        self._reserved_before = int(torch.cuda.memory_reserved(self.device))

        # One backing allocation serves both modes. Three-single uses contiguous
        # row views; grouped uses the complete [3N,K] tensor. No duplicated
        # device copy can bias allocator or cache pressure.
        self.qweight = torch.empty(
            (STACKED_ROWS, HIDDEN_COLS),
            dtype=torch.int8,
            device=self.device,
        )
        self.scale = torch.empty(
            (STACKED_ROWS,), dtype=torch.float32, device=self.device
        )
        assert self.model is not None
        for index, projection in enumerate(self.model["projections"]):
            start = index * PROJECTION_ROWS
            end = start + PROJECTION_ROWS
            self._require_file_unchanged(projection["qweight_file"])
            qweight_cpu = torch.from_file(
                projection["qweight_file"]["resolved_path"],
                shared=False,
                size=QWEIGHT_BYTES,
                dtype=torch.int8,
            ).reshape(PROJECTION_ROWS, HIDDEN_COLS)
            self.qweight[start:end].copy_(qweight_cpu)
            del qweight_cpu
            self._require_file_unchanged(projection["qweight_file"])
            self._require_file_unchanged(projection["scale_file"])
            scale_cpu = torch.from_file(
                projection["scale_file"]["resolved_path"],
                shared=False,
                size=PROJECTION_ROWS,
                dtype=torch.float16,
            ).to(dtype=torch.float32)
            self.scale[start:end].copy_(scale_cpu)
            del scale_cpu
            self._require_file_unchanged(projection["scale_file"])
        self._storage_contract = self._qkv_storage_evidence()

        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.config.seed)
        hidden_cpu = torch.randn(
            (max(self.config.tokens), HIDDEN_COLS),
            generator=generator,
            dtype=torch.float32,
            device="cpu",
        )
        for tokens in self.config.tokens:
            self._hidden_sha256[tokens] = hashlib.sha256(
                hidden_cpu[:tokens].contiguous().numpy().tobytes()
            ).hexdigest()
        self.hidden = hidden_cpu.to(self.device)
        del hidden_cpu
        torch.cuda.synchronize(self.device)

    @staticmethod
    def _require_file_unchanged(metadata: dict[str, Any]) -> None:
        path = Path(metadata["resolved_path"])
        stat = path.stat()
        actual = (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
        )
        expected = (
            metadata.get("device_id"),
            metadata.get("inode"),
            metadata.get("size_bytes"),
            metadata.get("mtime_ns"),
        )
        if actual != expected:
            raise BenchmarkError(f"content-digested file changed: {path}")

    def model_metadata(self) -> dict[str, Any]:
        if (
            self.model is None
            or not self._hidden_sha256
            or self._storage_contract is None
        ):
            raise BenchmarkError("runtime is not prepared")
        return {
            **self.model,
            "storage_contract": self._storage_contract,
            "hidden": {
                str(tokens): {
                    "shape": [tokens, HIDDEN_COLS],
                    "dtype": "float32",
                    "bytes": tokens * HIDDEN_COLS * 4,
                    "seed": self.config.seed,
                    "sha256": self._hidden_sha256[tokens],
                }
                for tokens in self.config.tokens
            },
            "output": {
                str(tokens): {
                    "shape": [tokens, STACKED_ROWS],
                    "dtype": "float32",
                    "bytes": tokens * STACKED_ROWS * 4,
                }
                for tokens in self.config.tokens
            },
        }

    def _qkv_storage_evidence(self) -> dict[str, Any]:
        if self.qweight is None or self.scale is None:
            raise BenchmarkError("runtime is not prepared")
        qweight_ptr = int(self.qweight.untyped_storage().data_ptr())
        scale_ptr = int(self.scale.untyped_storage().data_ptr())
        views = []
        for index, role in enumerate(QKV_ROLES):
            qweight_view = self.qweight[
                index * PROJECTION_ROWS:(index + 1) * PROJECTION_ROWS
            ]
            scale_view = self.scale[
                index * PROJECTION_ROWS:(index + 1) * PROJECTION_ROWS
            ]
            qweight_view_ptr = int(
                qweight_view.untyped_storage().data_ptr()
            )
            scale_view_ptr = int(scale_view.untyped_storage().data_ptr())
            views.append(
                {
                    "role": role,
                    "qweight_shape": list(qweight_view.shape),
                    "qweight_stride": list(qweight_view.stride()),
                    "qweight_storage_offset": int(
                        qweight_view.storage_offset()
                    ),
                    "qweight_contiguous": bool(
                        qweight_view.is_contiguous()
                    ),
                    "qweight_storage_data_ptr": qweight_view_ptr,
                    "qweight_shares_base_storage": (
                        qweight_view_ptr == qweight_ptr
                    ),
                    "scale_shape": list(scale_view.shape),
                    "scale_stride": list(scale_view.stride()),
                    "scale_storage_offset": int(
                        scale_view.storage_offset()
                    ),
                    "scale_contiguous": bool(scale_view.is_contiguous()),
                    "scale_storage_data_ptr": scale_view_ptr,
                    "scale_shares_base_storage": scale_view_ptr == scale_ptr,
                }
            )
        contract = {
            "role_order": list(QKV_ROLES),
            "qweight_base": {
                "shape": list(self.qweight.shape),
                "stride": list(self.qweight.stride()),
                "storage_offset": int(self.qweight.storage_offset()),
                "contiguous": bool(self.qweight.is_contiguous()),
                "storage_data_ptr": qweight_ptr,
            },
            "scale_base": {
                "shape": list(self.scale.shape),
                "stride": list(self.scale.stride()),
                "storage_offset": int(self.scale.storage_offset()),
                "contiguous": bool(self.scale.is_contiguous()),
                "storage_data_ptr": scale_ptr,
            },
            "views": views,
        }
        validate_qkv_storage_contract(contract)
        return contract

    def device_metadata(self) -> dict[str, Any]:
        torch = self.torch
        if torch is None or self.device is None:
            raise BenchmarkError("runtime is not prepared")
        properties = torch.cuda.get_device_properties(self.device)
        free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
        return {
            "index": self.config.device,
            "name": torch.cuda.get_device_name(self.device),
            "capability": list(torch.cuda.get_device_capability(self.device)),
            "total_memory_bytes": int(properties.total_memory),
            "free_memory_after_load_bytes": int(free_bytes),
            "mem_get_info_total_bytes": int(total_bytes),
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "torch_cuda_arch_list": list(torch.cuda.get_arch_list()),
        }

    def precision_metadata(self) -> dict[str, Any]:
        torch = self.torch
        if torch is None:
            raise BenchmarkError("runtime is not prepared")
        return {
            "qweight": "int8",
            "row_scale_disk": "float16",
            "row_scale_runtime": "float32",
            "activation": "float32",
            "output": "float32",
            "accumulation": "float32",
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "float32_matmul_precision": (
                torch.get_float32_matmul_precision()
                if hasattr(torch, "get_float32_matmul_precision")
                else None
            ),
            "quality_class": "exact-safe weight semantics",
            "oracle": "bitwise three-single versus row-stacked grouped",
        }

    def _hidden(self, tokens: int):
        if self.hidden is None:
            raise BenchmarkError("runtime is not prepared")
        return self.hidden[:tokens]

    def _single_outputs(self, tokens: int):
        cuda_moe = self.cuda_moe
        if cuda_moe is None or self.qweight is None or self.scale is None:
            raise BenchmarkError("runtime is not prepared")
        hidden = self._hidden(tokens)
        return tuple(
            cuda_moe.int8_gemv(
                hidden,
                self.qweight[
                    index * PROJECTION_ROWS:(index + 1) * PROJECTION_ROWS
                ],
                self.scale[
                    index * PROJECTION_ROWS:(index + 1) * PROJECTION_ROWS
                ],
            )
            for index in range(len(QKV_ROLES))
        )

    def _grouped_output(self, tokens: int):
        cuda_moe = self.cuda_moe
        if cuda_moe is None or self.qweight is None or self.scale is None:
            raise BenchmarkError("runtime is not prepared")
        return cuda_moe.int8_gemv(
            self._hidden(tokens), self.qweight, self.scale
        )

    def _grouped_output_view_evidence(
        self, grouped, tokens: int
    ) -> dict[str, Any]:
        base_ptr = int(grouped.untyped_storage().data_ptr())
        views = []
        for index, role in enumerate(QKV_ROLES):
            view = grouped[
                :, index * PROJECTION_ROWS:(index + 1) * PROJECTION_ROWS
            ]
            view_ptr = int(view.untyped_storage().data_ptr())
            views.append(
                {
                    "role": role,
                    "shape": list(view.shape),
                    "stride": list(view.stride()),
                    "storage_offset": int(view.storage_offset()),
                    "contiguous": bool(view.is_contiguous()),
                    "storage_data_ptr": view_ptr,
                    "shares_base_storage": view_ptr == base_ptr,
                }
            )
        contract = {
            "split_operation": "slice(dim=1)",
            "role_order": list(QKV_ROLES),
            "base_shape": list(grouped.shape),
            "base_stride": list(grouped.stride()),
            "base_contiguous": bool(grouped.is_contiguous()),
            "base_storage_data_ptr": base_ptr,
            "views": views,
        }
        validate_grouped_output_view_contract(contract, tokens)
        return contract

    def verify(self, tokens: int) -> dict[str, Any]:
        torch = self.torch
        if torch is None or self.device is None:
            raise BenchmarkError("runtime is not prepared")
        single = self._single_outputs(tokens)
        grouped = self._grouped_output(tokens)
        single_repeat = self._single_outputs(tokens)
        grouped_repeat = self._grouped_output(tokens)
        torch.cuda.synchronize(self.device)

        single_joined = torch.cat(single, dim=1)
        single_repeat_joined = torch.cat(single_repeat, dim=1)
        cross_different = (
            single_joined.contiguous().view(torch.int32)
            != grouped.contiguous().view(torch.int32)
        )
        single_different = (
            single_joined.contiguous().view(torch.int32)
            != single_repeat_joined.contiguous().view(torch.int32)
        )
        grouped_different = (
            grouped.contiguous().view(torch.int32)
            != grouped_repeat.contiguous().view(torch.int32)
        )
        mismatch_count = int(cross_different.sum().item())
        grouped_output_views = self._grouped_output_view_evidence(
            grouped, tokens
        )
        role_consumer_evidence = []
        for index, role in enumerate(QKV_ROLES):
            grouped_view = grouped[
                :, index * PROJECTION_ROWS:(index + 1) * PROJECTION_ROWS
            ]
            role_different = (
                single[index].contiguous().view(torch.int32)
                != grouped_view.contiguous().view(torch.int32)
            )
            role_consumer_evidence.append(
                {
                    "role": role,
                    "bitwise_exact": int(role_different.sum().item()) == 0,
                }
            )
        result = {
            "tokens": tokens,
            "all_finite": bool(
                torch.isfinite(single_joined).all().item()
                and torch.isfinite(single_repeat_joined).all().item()
                and torch.isfinite(grouped).all().item()
                and torch.isfinite(grouped_repeat).all().item()
            ),
            "single_repeat_exact": bool(
                int(single_different.sum().item()) == 0
            ),
            "grouped_repeat_exact": bool(
                int(grouped_different.sum().item()) == 0
            ),
            "cross_bitwise_exact": mismatch_count == 0,
            "mismatch_count": mismatch_count,
            "elements": int(single_joined.numel()),
            "max_abs": float((single_joined - grouped).abs().max().item()),
            "single_output_sha256": _tensor_sha256(single_joined),
            "single_repeat_sha256": _tensor_sha256(single_repeat_joined),
            "grouped_output_sha256": _tensor_sha256(grouped),
            "grouped_repeat_sha256": _tensor_sha256(grouped_repeat),
            "grouped_output_views": grouped_output_views,
            "downstream_role_consumer": {
                "scope": "local-correctness-only",
                "operation": "role-dispatch identity",
                "bitwise_exact": all(
                    evidence["bitwise_exact"]
                    for evidence in role_consumer_evidence
                ),
                "roles": role_consumer_evidence,
            },
        }
        del (
            single_joined,
            single_repeat_joined,
            single,
            grouped,
            single_repeat,
            grouped_repeat,
        )
        return result

    def warmup(self, tokens: int, count: int) -> None:
        torch = self.torch
        if torch is None or self.device is None:
            raise BenchmarkError("runtime is not prepared")
        for repetition in range(count):
            if repetition % 2 == 0:
                single = self._single_outputs(tokens)
                grouped = self._grouped_output(tokens)
            else:
                grouped = self._grouped_output(tokens)
                single = self._single_outputs(tokens)
            del single, grouped
        torch.cuda.synchronize(self.device)

    def _time_mode(self, tokens: int, mode: str) -> float:
        torch = self.torch
        if torch is None or self.device is None:
            raise BenchmarkError("runtime is not prepared")
        stream = torch.cuda.current_stream(self.device)
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        started.record(stream)
        if mode == "A":
            output = self._single_outputs(tokens)
        elif mode == "B":
            output = self._grouped_output(tokens)
        else:
            raise ValueError(f"unknown timing mode {mode!r}")
        finished.record(stream)
        finished.synchronize()
        elapsed_us = float(started.elapsed_time(finished)) * 1000.0
        del output
        return elapsed_us

    def measure_pairs(
        self, tokens: int, count: int
    ) -> Iterable[dict[str, Any]]:
        samples: list[dict[str, Any]] = []
        for repetition in range(count):
            order = "AB" if repetition % 2 == 0 else "BA"
            timings: dict[str, float] = {}
            for mode in order:
                timings[mode] = self._time_mode(tokens, mode)
            samples.append(
                {
                    "repetition": repetition,
                    "order": order,
                    "three_single_us": timings["A"],
                    "row_stacked_grouped_us": timings["B"],
                }
            )
        return samples

    def provider_metadata(self) -> dict[str, Any]:
        cuda_moe = self.cuda_moe
        if cuda_moe is None or self.device is None or self._stats_before is None:
            raise BenchmarkError("runtime is not prepared")
        after = cuda_moe.stats(self.device)

        def delta(field: str) -> int:
            return int(after.get(field, 0)) - int(
                self._stats_before.get(field, 0)
            )

        fields = (
            "int8_gemv_calls",
            "int8_gemv_tokens",
            "int8_gemv_weight_bytes",
            "int8_gemv_enabled",
            "int8_gemv_reason",
            "int8_gemv_warps",
            "int8_gemv_variant",
            "int8_gemv_symbol",
        )
        return {
            "module": "cuda_moe",
            "operator": "int8_gemv",
            "schema": getattr(
                cuda_moe.int8_gemv, "_packed_q8_schema", None
            ),
            "abi_version": getattr(cuda_moe, "ABI_VERSION", None),
            "native_library": library_metadata(
                Path(getattr(cuda_moe, "_LIBRARY_PATH", ""))
            ),
            "native_enabled": after.get("int8_gemv_enabled"),
            "native_reason": after.get("int8_gemv_reason"),
            "native_self_test": after.get("int8_gemv_self_test"),
            "native_warps": after.get("int8_gemv_warps"),
            "native_variant": after.get("int8_gemv_variant"),
            "native_symbol": after.get("int8_gemv_symbol"),
            "native_call_delta": delta("int8_gemv_calls"),
            "native_token_delta": delta("int8_gemv_tokens"),
            "native_weight_bytes_delta": delta("int8_gemv_weight_bytes"),
            "stats_before": {
                field: self._stats_before.get(field) for field in fields
            },
            "stats_after": {field: after.get(field) for field in fields},
        }

    def allocator_metadata(self) -> dict[str, Any]:
        torch = self.torch
        if torch is None or self.device is None:
            raise BenchmarkError("runtime is not prepared")
        free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
        return {
            "allocated_before_bytes": self._allocated_before,
            "reserved_before_bytes": self._reserved_before,
            "allocated_after_bytes": int(
                torch.cuda.memory_allocated(self.device)
            ),
            "reserved_after_bytes": int(
                torch.cuda.memory_reserved(self.device)
            ),
            "peak_allocated_bytes": int(
                torch.cuda.max_memory_allocated(self.device)
            ),
            "peak_reserved_bytes": int(
                torch.cuda.max_memory_reserved(self.device)
            ),
            "free_after_bytes": int(free_bytes),
            "mem_get_info_total_bytes": int(total_bytes),
            "cgroup": cgroup_memory_metadata(),
        }

    def close(self) -> None:
        torch = self.torch
        device = self.device
        if torch is not None and device is not None:
            try:
                torch.cuda.synchronize(device)
            except Exception:
                pass
        self.hidden = None
        self.scale = None
        self.qweight = None
        if torch is not None:
            if self._previous_allow_tf32 is not None:
                torch.backends.cuda.matmul.allow_tf32 = (
                    self._previous_allow_tf32
                )
            if (
                self._previous_matmul_precision is not None
                and hasattr(torch, "set_float32_matmul_precision")
            ):
                torch.set_float32_matmul_precision(
                    self._previous_matmul_precision
                )


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def nonnegative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def compute_capability(value: str) -> tuple[int, int]:
    parts = value.split(".")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("must use MAJOR.MINOR form")
    try:
        capability = tuple(int(part) for part in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must use MAJOR.MINOR form") from exc
    if any(part < 0 for part in capability):
        raise argparse.ArgumentTypeError("compute capability must be non-negative")
    return capability  # type: ignore[return-value]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Deltafin root containing k3-meta and k3-resident-int8",
    )
    parser.add_argument("--device", type=nonnegative_int, default=0)
    parser.add_argument(
        "--tokens", nargs="+", type=positive_int, default=[1, 2]
    )
    parser.add_argument("--warmup", type=positive_int, default=5)
    parser.add_argument("--iterations", type=positive_int, default=20)
    parser.add_argument("--seed", type=nonnegative_int, default=20_260_802)
    parser.add_argument(
        "--require-cc", type=compute_capability, default=(12, 1)
    )
    parser.add_argument("--warps", type=int, choices=(1, 4, 8), default=1)
    parser.add_argument(
        "--output",
        type=Path,
        help="optional new JSON evidence file; never overwrites existing data",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> BenchmarkConfig:
    return BenchmarkConfig(
        repo_root=args.root,
        device=args.device,
        tokens=tuple(args.tokens),
        warmup=args.warmup,
        iterations=args.iterations,
        seed=args.seed,
        expected_cc=tuple(args.require_cc),
        expected_warps=args.warps,
    )


def write_json_new(path: Path, result: dict[str, Any]) -> None:
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    output = path.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as destination:
        destination.write(encoded)
        destination.flush()
        os.fsync(destination.fileno())


def run(config: BenchmarkConfig) -> dict[str, Any]:
    return run_campaign(config, CudaQkvGroupedRuntime(config))


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = run(config_from_args(args))
        if args.output is not None:
            write_json_new(args.output, result)
    except (BenchmarkError, ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
