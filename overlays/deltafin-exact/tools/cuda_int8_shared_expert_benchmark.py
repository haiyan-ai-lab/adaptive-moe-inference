#!/usr/bin/env python3
"""Real-shape K3 shared-expert packed INT8 CUDA microbenchmark.

Module import stays CPU-only. CUDA and checkpoint payloads load only when
``CudaSharedExpertRuntime.prepare`` runs.
"""

from __future__ import annotations

import argparse
import csv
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


ROLES = ("gate_proj", "up_proj", "down_proj")
ROLE_SHAPES = {
    "gate_proj": (6_144, 7_168),
    "up_proj": (6_144, 7_168),
    "down_proj": (7_168, 6_144),
}
MODEL_LAYERS = 92
PREFIX = "language_model.model.layers.1.block_sparse_moe.shared_experts"
SCHEMA = "deltafin.cuda_int8_shared_expert_benchmark.v1"
REQUIRED_MEMORY_MAX_BYTES = 96 * (1 << 30)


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
    def verify(self, role: str, tokens: int) -> dict[str, Any]: ...
    def warmup(self, role: str, tokens: int, count: int) -> None: ...
    def measure_pairs(
        self, role: str, tokens: int, count: int
    ) -> Iterable[dict[str, Any]]: ...
    def provider_metadata(self) -> dict[str, Any]: ...
    def allocator_metadata(self) -> dict[str, Any]: ...
    def close(self) -> None: ...


class BenchmarkError(RuntimeError):
    """Benchmark input, exactness, provider, or resource contract failed."""


def validate_model_layout(
    entries: dict[str, dict[str, Any]],
    qweight_bytes: dict[str, int],
    scale_bytes: dict[str, int],
) -> dict[str, Any]:
    """Validate real K3 shared-expert row-INT8 layouts and byte counts."""
    projections = []
    packed_qweight_bytes = 0
    packed_scale_runtime_bytes = 0
    for role in ROLES:
        rows, cols = ROLE_SHAPES[role]
        entry = entries.get(role)
        if not isinstance(entry, dict):
            raise BenchmarkError(f"inventory missing shared-expert {role}")
        expected_shape = [rows, cols]
        if entry.get("dtype") != "BF16" or entry.get("shape") != expected_shape:
            raise BenchmarkError(
                f"{role} inventory mismatch: expected BF16 {expected_shape}, "
                f"got {entry!r}"
            )
        expected_qweight_bytes = rows * cols
        expected_scale_bytes = rows * 2
        if qweight_bytes.get(role) != expected_qweight_bytes:
            raise BenchmarkError(f"{role} INT8 weight size mismatch")
        if scale_bytes.get(role) != expected_scale_bytes:
            raise BenchmarkError(f"{role} FP16 scale size mismatch")
        packed_qweight_bytes += expected_qweight_bytes
        packed_scale_runtime_bytes += rows * 4
        projections.append(
            {
                "role": role,
                "shape": expected_shape,
                "qweight_bytes": expected_qweight_bytes,
                "scale_disk_bytes": expected_scale_bytes,
                "scale_runtime_bytes": rows * 4,
            }
        )
    packed_runtime_bytes = packed_qweight_bytes + packed_scale_runtime_bytes
    return {
        "role_order": list(ROLES),
        "projection_count_per_layer": len(ROLES),
        "projection_count_per_token": len(ROLES) * MODEL_LAYERS,
        "packed_qweight_bytes_per_layer": packed_qweight_bytes,
        "packed_scale_runtime_bytes_per_layer": packed_scale_runtime_bytes,
        "packed_runtime_bytes_per_layer": packed_runtime_bytes,
        "packed_runtime_bytes_per_token": packed_runtime_bytes * MODEL_LAYERS,
        "dense_fp32_bytes_per_token": packed_qweight_bytes * 4 * MODEL_LAYERS,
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
        if (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
        ) != (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
        ):
            raise BenchmarkError(f"file changed while hashing: {resolved}")
        result["sha256"] = digest.hexdigest()
    return result


def inspect_model_files(
    repo_root: Path, *, digest_contents: bool = False
) -> dict[str, Any]:
    """Validate real layer-1 checkpoint q/sc files without CUDA import."""
    root = repo_root.expanduser().resolve(strict=True)
    inventory_path = root / "k3-meta" / "tensor_inventory_offsets.json"
    with inventory_path.open("r", encoding="utf-8") as source:
        inventory = json.load(source)
    if not isinstance(inventory, dict):
        raise BenchmarkError("tensor inventory root must be an object")
    tensor_dir = root / "k3-resident-int8" / "tensors"
    entries = {}
    qweight_files = {}
    scale_files = {}
    for role in ROLES:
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
        {role: metadata["size_bytes"] for role, metadata in qweight_files.items()},
        {role: metadata["size_bytes"] for role, metadata in scale_files.items()},
    )
    projections = []
    manifest_entries = []
    for projection in layout["projections"]:
        role = projection["role"]
        tensor = f"{PREFIX}.{role}.weight"
        enriched = {
            **projection,
            "tensor": tensor,
            "inventory_entry": entries[role],
            "qweight_file": qweight_files[role],
            "scale_file": scale_files[role],
        }
        projections.append(enriched)
        if digest_contents:
            for kind in ("qweight_file", "scale_file"):
                manifest_entries.append(
                    {
                        "role": role,
                        "kind": kind,
                        "size_bytes": enriched[kind]["size_bytes"],
                        "sha256": enriched[kind]["sha256"],
                    }
                )
    manifest_encoded = json.dumps(
        manifest_entries, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return {
        **layout,
        "repo_root": str(root),
        "inventory_file": _file_metadata(
            inventory_path, digest_content=digest_contents
        ),
        "projections": projections,
        "content_digest_contract": {
            "algorithm": "sha256",
            "complete": digest_contents,
            "file_count": len(manifest_entries),
            "manifest_entries": manifest_entries,
            "manifest_sha256": (
                hashlib.sha256(manifest_encoded).hexdigest()
                if digest_contents else None
            ),
        },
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
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def summarize_values(values: Iterable[float]) -> dict[str, float | int]:
    samples = [float(value) for value in values]
    if not samples or any(
        not math.isfinite(value) or value <= 0 for value in samples
    ):
        raise ValueError("timing samples must be finite and positive")
    median = statistics.median(samples)
    return {
        "samples": len(samples),
        "median": median,
        "p95": _percentile(samples, 0.95),
        "mad": statistics.median(abs(value - median) for value in samples),
        "min": min(samples),
        "max": max(samples),
        "mean": statistics.fmean(samples),
    }


def summarize_pairs(samples: Iterable[dict[str, Any]]) -> dict[str, Any]:
    pairs = [dict(sample) for sample in samples]
    if not pairs:
        raise ValueError("paired samples must not be empty")
    dequant_dense = []
    native_packed = []
    speedups = []
    orders = {"AB": 0, "BA": 0}
    for index, sample in enumerate(pairs):
        expected_order = "AB" if index % 2 == 0 else "BA"
        if sample.get("repetition") != index:
            raise ValueError("repetitions must be contiguous")
        if sample.get("order") != expected_order:
            raise ValueError("AB/BA order mismatch")
        baseline = float(sample.get("dequant_dense_us", math.nan))
        native = float(sample.get("native_packed_us", math.nan))
        if not all(math.isfinite(value) and value > 0 for value in (baseline, native)):
            raise ValueError("paired timings must be finite and positive")
        dequant_dense.append(baseline)
        native_packed.append(native)
        speedups.append(baseline / native)
        orders[expected_order] += 1
    return {
        "measurement_scope": "provider-call-plus-baseline-materialization",
        "dequant_dense_us": summarize_values(dequant_dense),
        "native_packed_us": summarize_values(native_packed),
        "paired_speedup": summarize_values(speedups),
        "ratio_of_medians": (
            statistics.median(dequant_dense) / statistics.median(native_packed)
        ),
        "orders": orders,
        "raw_pairs": pairs,
    }


def expected_provider_counters(
    *, tokens: tuple[int, ...], warmup: int, iterations: int
) -> dict[str, int]:
    calls_per_case = 2 + warmup + iterations
    qweight_bytes_per_layer = sum(
        rows * cols for rows, cols in ROLE_SHAPES.values()
    )
    return {
        "native_call_delta": len(ROLES) * len(tokens) * calls_per_case,
        "native_token_delta": len(ROLES) * sum(tokens) * calls_per_case,
        "native_weight_bytes_delta": (
            qweight_bytes_per_layer * len(tokens) * calls_per_case
        ),
    }


def _native_symbol(warps: int) -> str:
    return {
        1: "k3_cuda_int8_gemv",
        4: "k3_cuda_int8_gemv_warp4",
        8: "k3_cuda_int8_gemv_warp8",
    }[warps]


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _validate_verification(
    verification: dict[str, Any], role: str, tokens: int
) -> None:
    if verification.get("role") != role or verification.get("tokens") != tokens:
        raise BenchmarkError("verification case identity mismatch")
    for field in (
        "all_finite",
        "native_repeat_bitwise_exact",
        "baseline_repeat_bitwise_exact",
    ):
        if verification.get(field) is not True:
            raise BenchmarkError(f"verification {field} failed")
    rows, _cols = ROLE_SHAPES[role]
    if verification.get("elements") != rows * tokens:
        raise BenchmarkError("verification element count mismatch")
    for field in ("max_abs", "mean_abs"):
        value = verification.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise BenchmarkError(f"verification {field} malformed")
        if not math.isfinite(float(value)) or float(value) < 0:
            raise BenchmarkError(f"verification {field} invalid")
    native_hashes = [
        verification.get("native_output_sha256"),
        verification.get("native_repeat_sha256"),
    ]
    baseline_hashes = [
        verification.get("baseline_output_sha256"),
        verification.get("baseline_repeat_sha256"),
    ]
    if not all(_is_sha256(value) for value in native_hashes + baseline_hashes):
        raise BenchmarkError("verification SHA-256 evidence malformed")
    if len(set(native_hashes)) != 1 or len(set(baseline_hashes)) != 1:
        raise BenchmarkError("repeat output SHA-256 mismatch")
    cross_exact = verification.get("cross_bitwise_exact")
    mismatch_count = verification.get("mismatch_count")
    elements = verification["elements"]
    if type(cross_exact) is not bool:
        raise BenchmarkError("cross bitwise evidence malformed")
    if (
        type(mismatch_count) is not int
        or mismatch_count < 0
        or mismatch_count > elements
    ):
        raise BenchmarkError("cross mismatch count malformed")
    if cross_exact != (mismatch_count == 0):
        raise BenchmarkError("cross bitwise flag/count inconsistent")
    if cross_exact:
        if float(verification["max_abs"]) != 0.0:
            raise BenchmarkError("cross bitwise exact but max_abs nonzero")
        if native_hashes[0] != baseline_hashes[0]:
            raise BenchmarkError("cross bitwise exact but hashes differ")
    elif native_hashes[0] == baseline_hashes[0]:
        raise BenchmarkError("cross mismatch reported but hashes match")


def _validate_config(config: BenchmarkConfig) -> None:
    if config.tokens != (1, 2):
        raise ValueError("shared-expert campaign requires tokens=(1, 2)")
    if config.warmup <= 0:
        raise ValueError("warmup must be positive")
    if config.iterations < 2 or config.iterations % 2:
        raise ValueError("iterations must be even and at least two")
    if config.expected_cc != (12, 1):
        raise ValueError("shared-expert campaign requires GB10 cc 12.1")
    if config.expected_warps not in (1, 4, 8):
        raise ValueError("expected_warps must be 1, 4, or 8")


def _validate_model_metadata(model: dict[str, Any]) -> None:
    if model.get("role_order") != list(ROLES):
        raise BenchmarkError("model role order mismatch")
    if model.get("projection_count_per_token") != len(ROLES) * MODEL_LAYERS:
        raise BenchmarkError("model projection coverage mismatch")
    digest = model.get("content_digest_contract")
    if not isinstance(digest, dict):
        raise BenchmarkError("checkpoint content digest contract missing")
    if (
        digest.get("algorithm") != "sha256"
        or digest.get("complete") is not True
        or digest.get("file_count") != 2 * len(ROLES)
        or not _is_sha256(digest.get("manifest_sha256"))
    ):
        raise BenchmarkError("checkpoint content digest contract incomplete")


def _validate_provider(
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
        "native_symbol": _native_symbol(config.expected_warps),
        "provider_mode": "fail-closed-native-only",
        "fallback_calls": 0,
    }
    expected.update(
        expected_provider_counters(
            tokens=config.tokens,
            warmup=config.warmup,
            iterations=config.iterations,
        )
    )
    for field, value in expected.items():
        if provider.get(field) != value:
            raise BenchmarkError(
                f"provider {field} mismatch: expected {value!r}, "
                f"got {provider.get(field)!r}"
            )
    library = provider.get("native_library")
    if not isinstance(library, dict):
        raise BenchmarkError("native library evidence missing")
    if (
        not isinstance(library.get("path"), str)
        or type(library.get("size_bytes")) is not int
        or library["size_bytes"] <= 0
        or not _is_sha256(library.get("sha256"))
    ):
        raise BenchmarkError("native library evidence malformed")
    self_test = provider.get("native_self_test")
    required_self_test = {
        "device": config.device,
        "symbol": _native_symbol(config.expected_warps),
        "variant": f"warp{config.expected_warps}",
        "warps": config.expected_warps,
        "repeat_exact": True,
        "analytical_exact": True,
        "max_abs": 0.0,
        "tokens": 2,
    }
    if not isinstance(self_test, dict) or any(
        self_test.get(field) != value
        for field, value in required_self_test.items()
    ):
        raise BenchmarkError("native provider self-test mismatch")


def validate_cgroup_contract(cgroup: dict[str, Any]) -> dict[str, Any]:
    """Require external user-systemd 96G memory and zero-swap guard."""
    if cgroup.get("memory_swap_max_enforcement") != "external":
        raise BenchmarkError("cgroup enforcement metadata mismatch")
    path = cgroup.get("cgroup_v2_path")
    if not isinstance(path, str) or not path.startswith("/"):
        raise BenchmarkError("cgroup v2 path missing")
    for field in (
        "memory_current",
        "memory_peak",
        "memory_max",
        "memory_swap_current",
        "memory_swap_peak",
        "memory_swap_max",
    ):
        value = cgroup.get(field)
        if type(value) is not int or value < 0:
            raise BenchmarkError(f"cgroup {field} invalid")
    if cgroup["memory_max"] != REQUIRED_MEMORY_MAX_BYTES:
        raise BenchmarkError("cgroup memory.max must equal 96G")
    for field in ("memory_swap_current", "memory_swap_peak", "memory_swap_max"):
        if cgroup[field] != 0:
            raise BenchmarkError(f"cgroup {field} must be zero")
    if cgroup["memory_current"] > cgroup["memory_max"]:
        raise BenchmarkError("cgroup memory.current exceeds memory.max")
    if cgroup["memory_peak"] > cgroup["memory_max"]:
        raise BenchmarkError("cgroup memory.peak exceeds memory.max")
    return {
        "verified": True,
        "memory_max_bytes": REQUIRED_MEMORY_MAX_BYTES,
        "memory_swap_max_bytes": 0,
        "memory_swap_current_bytes": 0,
        "memory_swap_peak_bytes": 0,
        "cgroup_v2_path": path,
    }


def library_metadata(path: Path) -> dict[str, Any]:
    metadata = _file_metadata(path, digest_content=True)
    return {
        "path": metadata["resolved_path"],
        "size_bytes": metadata["size_bytes"],
        "mtime_ns": metadata["mtime_ns"],
        "sha256": metadata["sha256"],
    }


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
    """Report external cgroup memory guard; never mutate it."""
    result: dict[str, Any] = {"memory_swap_max_enforcement": "external"}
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


class CudaSharedExpertRuntime:
    """Real CUDA runtime; construction and import remain CPU-only."""

    def __init__(self, config: BenchmarkConfig) -> None:
        self.config = config
        self.torch = None
        self.cuda_moe = None
        self.device = None
        self.model: dict[str, Any] | None = None
        self.qweights: dict[str, Any] = {}
        self.scales: dict[str, Any] = {}
        self.hidden: dict[str, Any] = {}
        self._hidden_sha256: dict[str, str] = {}
        self._stats_before: dict[str, Any] | None = None
        self._allocated_before = 0
        self._reserved_before = 0
        self._previous_allow_tf32: bool | None = None
        self._previous_matmul_precision: str | None = None

    @staticmethod
    def _require_file_unchanged(metadata: dict[str, Any]) -> None:
        path = Path(metadata["resolved_path"])
        stat = path.stat()
        actual = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        expected = (
            metadata["device_id"],
            metadata["inode"],
            metadata["size_bytes"],
            metadata["mtime_ns"],
        )
        if actual != expected:
            raise BenchmarkError(f"content-digested file changed: {path}")

    def prepare(self) -> None:
        # Enforce resource guard before any CUDA allocation.
        validate_cgroup_contract(cgroup_memory_metadata())
        self.model = inspect_model_files(
            self.config.repo_root, digest_contents=True
        )
        requested_warps = str(self.config.expected_warps)
        loaded = sys.modules.get("cuda_moe")
        if loaded is not None:
            actual = getattr(loaded, "INT8_GEMV_WARPS", None)
            if actual != self.config.expected_warps:
                raise BenchmarkError(
                    "cuda_moe already imported with INT8_GEMV_WARPS="
                    f"{actual!r}; requested {self.config.expected_warps}"
                )
        else:
            os.environ["K3_CUDA_INT8_GEMV_WARPS"] = requested_warps

        # Lazy imports preserve CPU-only tests and --help.
        import torch
        import cuda_moe

        self.torch = torch
        self.cuda_moe = cuda_moe
        if not torch.cuda.is_available():
            raise BenchmarkError("PyTorch reports no available CUDA device")
        if self.config.device >= torch.cuda.device_count():
            raise BenchmarkError(f"cuda:{self.config.device} unavailable")
        self.device = torch.device("cuda", self.config.device)
        torch.cuda.set_device(self.device)
        capability = tuple(torch.cuda.get_device_capability(self.device))
        if capability != self.config.expected_cc:
            raise BenchmarkError(
                f"CUDA capability {capability} != {self.config.expected_cc}"
            )

        self._previous_allow_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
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
        initial = cuda_moe.stats(self.device)
        if initial.get("int8_gemv_warps") != self.config.expected_warps:
            raise BenchmarkError("native packed-int8 warp mismatch")
        self_test = initial.get("int8_gemv_self_test")
        expected_self_test = {
            "device": self.config.device,
            "symbol": _native_symbol(self.config.expected_warps),
            "variant": f"warp{self.config.expected_warps}",
            "warps": self.config.expected_warps,
            "repeat_exact": True,
            "analytical_exact": True,
            "max_abs": 0.0,
            "tokens": 2,
        }
        if not isinstance(self_test, dict) or any(
            self_test.get(field) != value
            for field, value in expected_self_test.items()
        ):
            raise BenchmarkError("native packed-int8 self-test mismatch")
        self._stats_before = initial

        torch.cuda.reset_peak_memory_stats(self.device)
        self._allocated_before = int(torch.cuda.memory_allocated(self.device))
        self._reserved_before = int(torch.cuda.memory_reserved(self.device))

        assert self.model is not None
        for projection in self.model["projections"]:
            role = projection["role"]
            rows, cols = ROLE_SHAPES[role]
            qmeta = projection["qweight_file"]
            smeta = projection["scale_file"]
            self._require_file_unchanged(qmeta)
            q_cpu = torch.from_file(
                qmeta["resolved_path"],
                shared=False,
                size=rows * cols,
                dtype=torch.int8,
            ).reshape(rows, cols)
            self.qweights[role] = q_cpu.to(self.device)
            del q_cpu
            self._require_file_unchanged(qmeta)
            self._require_file_unchanged(smeta)
            scale_cpu = torch.from_file(
                smeta["resolved_path"],
                shared=False,
                size=rows,
                dtype=torch.float16,
            )
            self.scales[role] = scale_cpu.to(
                device=self.device, dtype=torch.float32
            )
            del scale_cpu
            self._require_file_unchanged(smeta)

            generator = torch.Generator(device="cpu")
            generator.manual_seed(self.config.seed + ROLES.index(role))
            hidden_cpu = torch.randn(
                (max(self.config.tokens), cols),
                dtype=torch.float32,
                generator=generator,
                device="cpu",
            )
            self._hidden_sha256[role] = hashlib.sha256(
                hidden_cpu.contiguous().numpy().tobytes()
            ).hexdigest()
            self.hidden[role] = hidden_cpu.to(self.device)
            del hidden_cpu
        torch.cuda.synchronize(self.device)

    def model_metadata(self) -> dict[str, Any]:
        if self.model is None or set(self.hidden) != set(ROLES):
            raise BenchmarkError("runtime is not prepared")
        return {
            **self.model,
            "hidden": {
                role: {
                    "shape": [max(self.config.tokens), ROLE_SHAPES[role][1]],
                    "dtype": "float32",
                    "seed": self.config.seed + ROLES.index(role),
                    "sha256": self._hidden_sha256[role],
                }
                for role in ROLES
            },
        }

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
            "baseline": "dequant-int8-to-fp32 plus torch linear",
            "candidate": "native packed-int8 direct with fp32 accumulation",
            "exactness_gate": (
                "repeat bitwise here; final token-ID/text oracle required"
            ),
        }

    def _hidden(self, role: str, tokens: int):
        try:
            return self.hidden[role][:tokens]
        except KeyError as exc:
            raise BenchmarkError("runtime is not prepared") from exc

    def _native(self, role: str, tokens: int):
        if self.cuda_moe is None:
            raise BenchmarkError("runtime is not prepared")
        return self.cuda_moe.int8_gemv(
            self._hidden(role, tokens),
            self.qweights[role],
            self.scales[role],
        )

    def _baseline(self, role: str, tokens: int):
        torch = self.torch
        if torch is None:
            raise BenchmarkError("runtime is not prepared")
        dense = self.qweights[role].to(torch.float32)
        dense.mul_(self.scales[role].view(-1, 1))
        output = torch.nn.functional.linear(self._hidden(role, tokens), dense)
        del dense
        return output

    @staticmethod
    def _tensor_sha256(tensor) -> str:
        cpu = tensor.detach().contiguous().cpu()
        return hashlib.sha256(cpu.numpy().tobytes()).hexdigest()

    def verify(self, role: str, tokens: int) -> dict[str, Any]:
        torch = self.torch
        if torch is None or self.device is None:
            raise BenchmarkError("runtime is not prepared")
        native = self._native(role, tokens)
        native_repeat = self._native(role, tokens)
        baseline = self._baseline(role, tokens)
        baseline_repeat = self._baseline(role, tokens)
        torch.cuda.synchronize(self.device)

        native_diff = native.contiguous().view(torch.int32) != (
            native_repeat.contiguous().view(torch.int32)
        )
        baseline_diff = baseline.contiguous().view(torch.int32) != (
            baseline_repeat.contiguous().view(torch.int32)
        )
        cross_diff = native.contiguous().view(torch.int32) != (
            baseline.contiguous().view(torch.int32)
        )
        delta = native - baseline
        result = {
            "role": role,
            "tokens": tokens,
            "all_finite": bool(
                torch.isfinite(native).all().item()
                and torch.isfinite(native_repeat).all().item()
                and torch.isfinite(baseline).all().item()
                and torch.isfinite(baseline_repeat).all().item()
            ),
            "native_repeat_bitwise_exact": int(native_diff.sum().item()) == 0,
            "baseline_repeat_bitwise_exact": (
                int(baseline_diff.sum().item()) == 0
            ),
            "cross_bitwise_exact": int(cross_diff.sum().item()) == 0,
            "mismatch_count": int(cross_diff.sum().item()),
            "elements": int(native.numel()),
            "max_abs": float(delta.abs().max().item()),
            "mean_abs": float(delta.abs().mean().item()),
            "native_output_sha256": self._tensor_sha256(native),
            "native_repeat_sha256": self._tensor_sha256(native_repeat),
            "baseline_output_sha256": self._tensor_sha256(baseline),
            "baseline_repeat_sha256": self._tensor_sha256(baseline_repeat),
        }
        del native, native_repeat, baseline, baseline_repeat, delta
        return result

    def warmup(self, role: str, tokens: int, count: int) -> None:
        torch = self.torch
        if torch is None or self.device is None:
            raise BenchmarkError("runtime is not prepared")
        for repetition in range(count):
            if repetition % 2 == 0:
                baseline = self._baseline(role, tokens)
                native = self._native(role, tokens)
            else:
                native = self._native(role, tokens)
                baseline = self._baseline(role, tokens)
            del baseline, native
        torch.cuda.synchronize(self.device)

    def _time_mode(self, role: str, tokens: int, mode: str) -> float:
        torch = self.torch
        if torch is None or self.device is None:
            raise BenchmarkError("runtime is not prepared")
        stream = torch.cuda.current_stream(self.device)
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        started.record(stream)
        if mode == "A":
            output = self._baseline(role, tokens)
        elif mode == "B":
            output = self._native(role, tokens)
        else:
            raise ValueError(f"unknown mode {mode!r}")
        finished.record(stream)
        finished.synchronize()
        elapsed_us = float(started.elapsed_time(finished)) * 1000.0
        del output
        return elapsed_us

    def measure_pairs(
        self, role: str, tokens: int, count: int
    ) -> Iterable[dict[str, Any]]:
        result = []
        for repetition in range(count):
            order = "AB" if repetition % 2 == 0 else "BA"
            timings = {}
            for mode in order:
                timings[mode] = self._time_mode(role, tokens, mode)
            result.append(
                {
                    "repetition": repetition,
                    "order": order,
                    "dequant_dense_us": timings["A"],
                    "native_packed_us": timings["B"],
                }
            )
        return result

    def provider_metadata(self) -> dict[str, Any]:
        cuda_moe = self.cuda_moe
        if cuda_moe is None or self.device is None or self._stats_before is None:
            raise BenchmarkError("runtime is not prepared")
        after = cuda_moe.stats(self.device)

        def delta(field: str) -> int:
            return int(after.get(field, 0)) - int(
                self._stats_before.get(field, 0)
            )

        return {
            "module": "cuda_moe",
            "operator": "int8_gemv",
            "schema": getattr(cuda_moe.int8_gemv, "_packed_q8_schema", None),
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
            "provider_mode": "fail-closed-native-only",
            # cuda_moe.int8_gemv raises when native is unavailable or fails.
            "fallback_calls": 0,
        }

    def allocator_metadata(self) -> dict[str, Any]:
        torch = self.torch
        if torch is None or self.device is None:
            raise BenchmarkError("runtime is not prepared")
        free_bytes, total_bytes = torch.cuda.mem_get_info(self.device)
        return {
            "allocated_before_bytes": self._allocated_before,
            "reserved_before_bytes": self._reserved_before,
            "allocated_after_bytes": int(torch.cuda.memory_allocated(self.device)),
            "reserved_after_bytes": int(torch.cuda.memory_reserved(self.device)),
            "peak_allocated_bytes": int(
                torch.cuda.max_memory_allocated(self.device)
            ),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(self.device)),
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
        self.hidden.clear()
        self.scales.clear()
        self.qweights.clear()
        if torch is not None:
            if self._previous_allow_tf32 is not None:
                torch.backends.cuda.matmul.allow_tf32 = self._previous_allow_tf32
            if (
                self._previous_matmul_precision is not None
                and hasattr(torch, "set_float32_matmul_precision")
            ):
                torch.set_float32_matmul_precision(
                    self._previous_matmul_precision
                )


def run_campaign(
    config: BenchmarkConfig, runtime: BenchmarkRuntime
) -> dict[str, Any]:
    """Run six deterministic real-shape T=1/T=2 paired cases."""
    _validate_config(config)
    try:
        runtime.prepare()
        model = runtime.model_metadata()
        _validate_model_metadata(model)
        device = runtime.device_metadata()
        if device.get("capability") != list(config.expected_cc):
            raise BenchmarkError("CUDA compute capability mismatch")
        precision = runtime.precision_metadata()
        required_precision = {
            "qweight": "int8",
            "row_scale_runtime": "float32",
            "activation": "float32",
            "output": "float32",
            "accumulation": "float32",
            "allow_tf32": False,
        }
        if any(precision.get(key) != value for key, value in required_precision.items()):
            raise BenchmarkError("FP32 precision contract mismatch")

        cases = []
        for role in ROLES:
            for tokens in config.tokens:
                verification = runtime.verify(role, tokens)
                _validate_verification(verification, role, tokens)
                runtime.warmup(role, tokens, config.warmup)
                pairs = list(
                    runtime.measure_pairs(role, tokens, config.iterations)
                )
                if len(pairs) != config.iterations:
                    raise BenchmarkError("runtime returned wrong pair count")
                cases.append(
                    {
                        "role": role,
                        "tokens": tokens,
                        "shape": list(ROLE_SHAPES[role]),
                        "verification": verification,
                        "timing": summarize_pairs(pairs),
                    }
                )
        provider = runtime.provider_metadata()
        _validate_provider(provider, config)
        allocator = runtime.allocator_metadata()
        cgroup = allocator.get("cgroup")
        if not isinstance(cgroup, dict):
            raise BenchmarkError("allocator cgroup evidence missing")
        resource_contract = validate_cgroup_contract(cgroup)
        return {
            "schema": SCHEMA,
            "created_at": dt.datetime.now(dt.UTC).isoformat(),
            "measurement_contract": {
                "includes": [
                    "CUDA-event dequant-int8-to-fp32 plus torch linear",
                    "CUDA-event native packed-int8 provider call",
                ],
                "excludes": [
                    "checkpoint hashing and weight loading",
                    "full-model I/O, routing, activation and orchestration",
                    "end-to-end token sampling and text generation",
                ],
                "performance_claim_scope": "local microbenchmark only",
                "exactness": (
                    "repeat bitwise and FP32 semantic evidence here; final "
                    "promotion requires token-ID/text exact full-model A/B"
                ),
            },
            "config": {
                "repo_root": str(config.repo_root.resolve(strict=False)),
                "device": config.device,
                "tokens": list(config.tokens),
                "warmup": config.warmup,
                "iterations": config.iterations,
                "seed": config.seed,
                "expected_cc": list(config.expected_cc),
                "expected_warps": config.expected_warps,
            },
            "model": model,
            "device": device,
            "precision": precision,
            "cases": cases,
            "provider": provider,
            "allocator": allocator,
            "resource_contract": resource_contract,
        }
    finally:
        runtime.close()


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
        raise argparse.ArgumentTypeError("capability must be non-negative")
    return capability  # type: ignore[return-value]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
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
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-csv", type=Path)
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


def write_samples_csv_new(path: Path, result: dict[str, Any]) -> None:
    output = path.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        "role",
        "tokens",
        "repetition",
        "order",
        "dequant_dense_us",
        "native_packed_us",
        "paired_speedup",
    )
    with output.open("x", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fieldnames)
        writer.writeheader()
        for case in result.get("cases", []):
            role = case["role"]
            tokens = case["tokens"]
            for pair in case["timing"]["raw_pairs"]:
                baseline = float(pair["dequant_dense_us"])
                native = float(pair["native_packed_us"])
                writer.writerow(
                    {
                        "role": role,
                        "tokens": tokens,
                        "repetition": pair["repetition"],
                        "order": pair["order"],
                        "dequant_dense_us": baseline,
                        "native_packed_us": native,
                        "paired_speedup": baseline / native,
                    }
                )
        destination.flush()
        os.fsync(destination.fileno())


def run(config: BenchmarkConfig) -> dict[str, Any]:
    return run_campaign(config, CudaSharedExpertRuntime(config))


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = run(config_from_args(args))
        if args.output_json is not None:
            write_json_new(args.output_json, result)
        if args.output_csv is not None:
            write_samples_csv_new(args.output_csv, result)
    except (BenchmarkError, ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
