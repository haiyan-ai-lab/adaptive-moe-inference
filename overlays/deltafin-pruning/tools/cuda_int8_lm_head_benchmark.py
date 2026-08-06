#!/usr/bin/env python3
"""Independent packed INT8 LM-head CUDA microbenchmark.

Loads Kimi K3's real row-wise INT8 LM-head tensor and FP16 scale file, builds
a chunked dense FP32 verification oracle, then times only
``cuda_moe.int8_gemv`` with CUDA events.  Importing this module is CPU-only;
PyTorch and the native CUDA provider are loaded only when a benchmark runs.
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
from typing import Any, Iterable, Protocol, Sequence


SCHEMA = "deltafin.cuda_int8_lm_head_benchmark.v1"
LM_HEAD_TENSOR = "language_model.lm_head.weight"
LM_HEAD_ROWS = 163_840
LM_HEAD_COLS = 7_168
LM_HEAD_QWEIGHT_BYTES = LM_HEAD_ROWS * LM_HEAD_COLS
LM_HEAD_SCALE_DISK_BYTES = LM_HEAD_ROWS * 2
MAX_DENSE_CHUNK_ROWS = 4_096
MAX_REFERENCE_ABS_ERROR = 1e-4


class BenchmarkError(RuntimeError):
    """Input, exactness, provider, or runtime benchmark contract failed."""


@dataclass(frozen=True)
class BenchmarkConfig:
    repo_root: Path
    device: int = 0
    warmup: int = 5
    iterations: int = 20
    dense_chunk_rows: int = 1_024
    seed: int = 20_260_802


class BenchmarkRuntime(Protocol):
    def prepare(self) -> None: ...
    def model_metadata(self) -> dict[str, Any]: ...
    def device_metadata(self) -> dict[str, Any]: ...
    def precision_metadata(self) -> dict[str, Any]: ...
    def verify(self) -> dict[str, Any]: ...
    def warmup(self, count: int) -> None: ...
    def measure(self, count: int) -> Iterable[float]: ...
    def provider_metadata(self) -> dict[str, Any]: ...
    def allocator_metadata(self) -> dict[str, Any]: ...
    def close(self) -> None: ...


def _percentile(values: list[float], fraction: float) -> float:
    """Linearly interpolated inclusive percentile for sorted finite values."""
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
    """Summarize non-negative CUDA-event samples expressed in microseconds."""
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


def validate_model_layout(
    inventory_entry: dict[str, Any], qweight_bytes: int, scale_bytes: int
) -> dict[str, Any]:
    """Validate fixed K3 LM-head inventory and packed row-INT8 file sizes."""
    expected_shape = [LM_HEAD_ROWS, LM_HEAD_COLS]
    if inventory_entry.get("dtype") != "BF16":
        raise BenchmarkError(
            "LM-head inventory dtype mismatch: expected BF16, "
            f"got {inventory_entry.get('dtype')!r}"
        )
    if inventory_entry.get("shape") != expected_shape:
        raise BenchmarkError(
            "LM-head inventory shape mismatch: "
            f"expected {expected_shape}, got {inventory_entry.get('shape')!r}"
        )
    if qweight_bytes != LM_HEAD_QWEIGHT_BYTES:
        raise BenchmarkError(
            f"INT8 weight size mismatch: expected {LM_HEAD_QWEIGHT_BYTES}, "
            f"got {qweight_bytes}"
        )
    if scale_bytes != LM_HEAD_SCALE_DISK_BYTES:
        raise BenchmarkError(
            f"FP16 scale size mismatch: expected {LM_HEAD_SCALE_DISK_BYTES}, "
            f"got {scale_bytes}"
        )

    dense_fp32_bytes = LM_HEAD_ROWS * LM_HEAD_COLS * 4
    scale_runtime_bytes = LM_HEAD_ROWS * 4
    packed_runtime_bytes = LM_HEAD_QWEIGHT_BYTES + scale_runtime_bytes
    return {
        "tensor": LM_HEAD_TENSOR,
        "inventory_dtype": "BF16",
        "shape": expected_shape,
        "packed_dtype": "int8",
        "scale_disk_dtype": "float16",
        "scale_runtime_dtype": "float32",
        "qweight_bytes": qweight_bytes,
        "scale_disk_bytes": scale_bytes,
        "scale_runtime_bytes": scale_runtime_bytes,
        "dense_fp32_bytes": dense_fp32_bytes,
        "packed_runtime_bytes": packed_runtime_bytes,
        "dense_fp32_bytes_saved": dense_fp32_bytes - packed_runtime_bytes,
    }


def _config_json(config: BenchmarkConfig) -> dict[str, int | str]:
    return {
        "repo_root": str(config.repo_root.expanduser().resolve(strict=False)),
        "device": config.device,
        "warmup": config.warmup,
        "iterations": config.iterations,
        "dense_chunk_rows": config.dense_chunk_rows,
        "seed": config.seed,
    }


def _require_exact_verification(verification: dict[str, Any]) -> None:
    for field in ("all_finite", "repeat_exact", "argmax_match"):
        if verification.get(field) is not True:
            raise BenchmarkError(f"verification {field} failed")
    max_abs = verification.get("max_abs")
    if (
        isinstance(max_abs, bool)
        or not isinstance(max_abs, (int, float))
        or not math.isfinite(float(max_abs))
        or float(max_abs) < 0
    ):
        raise BenchmarkError("verification max_abs must be finite and non-negative")
    if float(max_abs) > MAX_REFERENCE_ABS_ERROR:
        raise BenchmarkError(
            f"verification max_abs={float(max_abs):.6g} exceeds "
            f"{MAX_REFERENCE_ABS_ERROR:.6g}"
        )


def _require_native_provider(
    provider: dict[str, Any], expected_min_calls: int
) -> None:
    expected = {
        "module": "cuda_moe",
        "operator": "int8_gemv",
        "schema": "deltafin::k3_cuda_int8_gemv",
    }
    for field, value in expected.items():
        if provider.get(field) != value:
            raise BenchmarkError(
                f"provider {field} mismatch: expected {value!r}, "
                f"got {provider.get(field)!r}"
            )
    if provider.get("native_enabled") is not True:
        raise BenchmarkError(
            "provider native_enabled is not true: "
            f"{provider.get('native_enabled')!r}"
        )
    warps = provider.get("native_warps")
    if type(warps) is not int or warps not in {1, 4, 8}:
        raise BenchmarkError(
            "provider native_warps must be one of 1, 4, or 8"
        )
    expected_variant = f"warp{warps}"
    if provider.get("native_variant") != expected_variant:
        raise BenchmarkError(
            "provider native_variant mismatch: expected "
            f"{expected_variant!r}, got {provider.get('native_variant')!r}"
        )
    expected_symbol = {
        1: "k3_cuda_int8_gemv",
        4: "k3_cuda_int8_gemv_warp4",
        8: "k3_cuda_int8_gemv_warp8",
    }[warps]
    if provider.get("native_symbol") != expected_symbol:
        raise BenchmarkError(
            "provider native_symbol mismatch: expected "
            f"{expected_symbol!r}, got {provider.get('native_symbol')!r}"
        )
    for field in ("native_call_delta", "native_token_delta"):
        actual = provider.get(field)
        if isinstance(actual, bool) or not isinstance(actual, int):
            raise BenchmarkError(f"provider {field} must be an integer")
        if actual < expected_min_calls:
            raise BenchmarkError(
                f"provider {field}={actual} below required {expected_min_calls}"
            )
    weight_bytes = provider.get("native_weight_bytes_delta")
    if isinstance(weight_bytes, bool) or not isinstance(weight_bytes, int):
        raise BenchmarkError("provider native_weight_bytes_delta must be an integer")
    expected_weight_bytes = expected_min_calls * LM_HEAD_QWEIGHT_BYTES
    if weight_bytes < expected_weight_bytes:
        raise BenchmarkError(
            f"provider native_weight_bytes_delta={weight_bytes} below required "
            f"{expected_weight_bytes}"
        )


def run_campaign(
    config: BenchmarkConfig, runtime: BenchmarkRuntime
) -> dict[str, Any]:
    """Run one correctness-gated campaign using an injectable runtime boundary."""
    if config.device < 0 or config.seed < 0:
        raise ValueError("device and seed must be non-negative")
    if config.warmup <= 0 or config.iterations <= 0:
        raise ValueError("warmup and iterations must be positive")
    if not 0 < config.dense_chunk_rows <= MAX_DENSE_CHUNK_ROWS:
        raise ValueError(
            "dense_chunk_rows must be between 1 and "
            f"{MAX_DENSE_CHUNK_ROWS}"
        )

    try:
        runtime.prepare()
        model = runtime.model_metadata()
        device = runtime.device_metadata()
        precision = runtime.precision_metadata()
        verification = runtime.verify()
        _require_exact_verification(verification)
        runtime.warmup(config.warmup)
        samples = list(runtime.measure(config.iterations))
        if len(samples) != config.iterations:
            raise BenchmarkError(
                f"runtime returned {len(samples)} timing samples; "
                f"expected {config.iterations}"
            )
        provider = runtime.provider_metadata()
        _require_native_provider(
            provider, expected_min_calls=2 + config.warmup + config.iterations
        )
        allocator = runtime.allocator_metadata()
        return {
            "schema": SCHEMA,
            "created_at": dt.datetime.now(dt.UTC).isoformat(),
            "config": _config_json(config),
            "model": model,
            "device": device,
            "precision": precision,
            "verification": verification,
            "timing": {
                "unit": "microseconds",
                "samples_us": samples,
                "cuda_event_us": summarize_us(samples),
            },
            "provider": provider,
            "allocator": allocator,
        }
    finally:
        runtime.close()


def _file_metadata(path: Path) -> dict[str, Any]:
    logical = path.expanduser()
    resolved = logical.resolve(strict=True)
    stat = resolved.stat()
    return {
        "path": str(logical.resolve(strict=False)),
        "resolved_path": str(resolved),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def inspect_model_files(repo_root: Path) -> dict[str, Any]:
    """Read and validate K3 inventory plus the two packed LM-head files."""
    root = repo_root.expanduser().resolve(strict=True)
    inventory_path = root / "k3-meta" / "tensor_inventory_offsets.json"
    qweight_path = (
        root
        / "k3-resident-int8"
        / "tensors"
        / f"{LM_HEAD_TENSOR}.i8"
    )
    scale_path = qweight_path.with_suffix(".sc")

    with inventory_path.open("r", encoding="utf-8") as source:
        inventory = json.load(source)
    if not isinstance(inventory, dict):
        raise BenchmarkError("tensor inventory root must be an object")
    entry = inventory.get(LM_HEAD_TENSOR)
    if not isinstance(entry, dict):
        raise BenchmarkError(f"tensor inventory missing {LM_HEAD_TENSOR}")

    qweight = _file_metadata(qweight_path)
    scale = _file_metadata(scale_path)
    layout = validate_model_layout(
        entry,
        qweight_bytes=int(qweight["size_bytes"]),
        scale_bytes=int(scale["size_bytes"]),
    )
    return {
        **layout,
        "repo_root": str(root),
        "inventory": {
            **_file_metadata(inventory_path),
            "entry": entry,
        },
        "qweight_file": qweight,
        "scale_file": scale,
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
    """Report externally configured cgroup memory/swap guard; never mutate it."""
    result: dict[str, Any] = {
        "memory_swap_max_enforcement": "external",
    }
    try:
        lines = Path("/proc/self/cgroup").read_text(encoding="utf-8").splitlines()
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


def _tensor_sha256(tensor) -> str:
    cpu = tensor.detach().contiguous().cpu()
    return hashlib.sha256(cpu.numpy().tobytes()).hexdigest()


class CudaLmHeadRuntime:
    """Actual CUDA boundary; construction remains side-effect free."""

    def __init__(self, config: BenchmarkConfig) -> None:
        self.config = config
        self.torch = None
        self.cuda_moe = None
        self.device = None
        self.model: dict[str, Any] | None = None
        self.qweight = None
        self.scale = None
        self.hidden = None
        self.reference = None
        self._stats_before: dict[str, Any] | None = None
        self._allocated_before = 0
        self._reserved_before = 0
        self._previous_allow_tf32: bool | None = None
        self._previous_matmul_precision: str | None = None
        self._hidden_sha256: str | None = None
        self._verification: dict[str, Any] | None = None

    def prepare(self) -> None:
        self.model = inspect_model_files(self.config.repo_root)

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
        self._stats_before = cuda_moe.stats(self.device)

        torch.cuda.reset_peak_memory_stats(self.device)
        self._allocated_before = int(torch.cuda.memory_allocated(self.device))
        self._reserved_before = int(torch.cuda.memory_reserved(self.device))

        qweight_path = Path(self.model["qweight_file"]["resolved_path"])
        scale_path = Path(self.model["scale_file"]["resolved_path"])
        qweight_cpu = torch.from_file(
            str(qweight_path),
            shared=False,
            size=LM_HEAD_QWEIGHT_BYTES,
            dtype=torch.int8,
        ).reshape(LM_HEAD_ROWS, LM_HEAD_COLS)
        self.qweight = qweight_cpu.to(self.device)
        del qweight_cpu

        scale_cpu = torch.from_file(
            str(scale_path),
            shared=False,
            size=LM_HEAD_ROWS,
            dtype=torch.float16,
        )
        self.scale = scale_cpu.to(device=self.device, dtype=torch.float32)
        del scale_cpu

        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.config.seed)
        hidden_cpu = torch.randn(
            (1, LM_HEAD_COLS),
            generator=generator,
            dtype=torch.float32,
            device="cpu",
        )
        self._hidden_sha256 = hashlib.sha256(
            hidden_cpu.numpy().tobytes()
        ).hexdigest()
        self.hidden = hidden_cpu.to(self.device)
        del hidden_cpu
        torch.cuda.synchronize(self.device)

    def model_metadata(self) -> dict[str, Any]:
        if self.model is None or self._hidden_sha256 is None:
            raise BenchmarkError("runtime is not prepared")
        return {
            **self.model,
            "hidden": {
                "shape": [1, LM_HEAD_COLS],
                "dtype": "float32",
                "generator": "torch.Generator(cpu)",
                "seed": self.config.seed,
                "sha256": self._hidden_sha256,
            },
            "reference": {
                "dtype": "float32",
                "accumulation": "float32",
                "resident_dense_materialized": False,
                "chunk_rows": self.config.dense_chunk_rows,
                "max_dense_chunk_bytes": min(
                    self.config.dense_chunk_rows, LM_HEAD_ROWS
                )
                * LM_HEAD_COLS
                * 4,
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
            "hidden": "float32",
            "output": "float32",
            "accumulation": "float32",
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "float32_matmul_precision": (
                torch.get_float32_matmul_precision()
                if hasattr(torch, "get_float32_matmul_precision")
                else None
            ),
            "quality_class": "exact-safe weight semantics",
            "verification_max_abs_limit": MAX_REFERENCE_ABS_ERROR,
        }

    def _build_reference(self) -> float:
        torch = self.torch
        if (
            torch is None
            or self.device is None
            or self.qweight is None
            or self.scale is None
            or self.hidden is None
        ):
            raise BenchmarkError("runtime is not prepared")
        self.reference = torch.empty(
            (1, LM_HEAD_ROWS), dtype=torch.float32, device=self.device
        )
        stream = torch.cuda.current_stream(self.device)
        started = torch.cuda.Event(enable_timing=True)
        finished = torch.cuda.Event(enable_timing=True)
        started.record(stream)
        for start in range(0, LM_HEAD_ROWS, self.config.dense_chunk_rows):
            end = min(start + self.config.dense_chunk_rows, LM_HEAD_ROWS)
            dense = self.qweight[start:end].to(dtype=torch.float32)
            dense.mul_(self.scale[start:end].reshape(-1, 1))
            chunk = torch.mv(dense, self.hidden[0])
            self.reference[0, start:end].copy_(chunk)
        finished.record(stream)
        finished.synchronize()
        return float(started.elapsed_time(finished)) * 1000.0

    def verify(self) -> dict[str, Any]:
        torch = self.torch
        cuda_moe = self.cuda_moe
        if (
            torch is None
            or cuda_moe is None
            or self.device is None
            or self.qweight is None
            or self.scale is None
            or self.hidden is None
        ):
            raise BenchmarkError("runtime is not prepared")
        reference_us = self._build_reference()
        first = cuda_moe.int8_gemv(self.hidden, self.qweight, self.scale)
        second = cuda_moe.int8_gemv(self.hidden, self.qweight, self.scale)
        torch.cuda.synchronize(self.device)
        assert self.reference is not None
        direct_argmax = int(first.argmax(dim=-1).item())
        reference_argmax = int(self.reference.argmax(dim=-1).item())
        direct_top2 = torch.topk(first[0], k=2).values
        reference_top2 = torch.topk(self.reference[0], k=2).values
        direct_margin = float((direct_top2[0] - direct_top2[1]).item())
        reference_margin = float(
            (reference_top2[0] - reference_top2[1]).item()
        )
        max_abs = float((first - self.reference).abs().max().item())
        verification = {
            "all_finite": bool(
                torch.isfinite(first).all().item()
                and torch.isfinite(second).all().item()
                and torch.isfinite(self.reference).all().item()
            ),
            "repeat_exact": bool(torch.equal(first, second)),
            "repeat_max_abs": float((first - second).abs().max().item()),
            "argmax_match": direct_argmax == reference_argmax,
            "direct_argmax": direct_argmax,
            "reference_argmax": reference_argmax,
            "direct_top1": float(direct_top2[0].item()),
            "direct_top2": float(direct_top2[1].item()),
            "direct_top1_margin": direct_margin,
            "reference_top1": float(reference_top2[0].item()),
            "reference_top2": float(reference_top2[1].item()),
            "reference_top1_margin": reference_margin,
            "max_abs": max_abs,
            "max_abs_to_reference_top1_margin": (
                max_abs / reference_margin
                if reference_margin > 0 else None
            ),
            "mean_abs": float((first - self.reference).abs().mean().item()),
            "direct_output_sha256": _tensor_sha256(first),
            "repeat_output_sha256": _tensor_sha256(second),
            "reference_output_sha256": _tensor_sha256(self.reference),
            "chunked_dense_cuda_event_us": reference_us,
        }
        self._verification = verification
        return dict(verification)

    def warmup(self, count: int) -> None:
        torch = self.torch
        cuda_moe = self.cuda_moe
        if torch is None or cuda_moe is None or self.device is None:
            raise BenchmarkError("runtime is not prepared")
        for _ in range(count):
            cuda_moe.int8_gemv(self.hidden, self.qweight, self.scale)
        torch.cuda.synchronize(self.device)

    def measure(self, count: int) -> Iterable[float]:
        torch = self.torch
        cuda_moe = self.cuda_moe
        if torch is None or cuda_moe is None or self.device is None:
            raise BenchmarkError("runtime is not prepared")
        stream = torch.cuda.current_stream(self.device)
        samples: list[float] = []
        for _ in range(count):
            started = torch.cuda.Event(enable_timing=True)
            finished = torch.cuda.Event(enable_timing=True)
            started.record(stream)
            output = cuda_moe.int8_gemv(
                self.hidden, self.qweight, self.scale
            )
            finished.record(stream)
            finished.synchronize()
            samples.append(float(started.elapsed_time(finished)) * 1000.0)
            # Keep output alive through event completion.
            del output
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

        return {
            "module": "cuda_moe",
            "operator": "int8_gemv",
            "schema": getattr(
                cuda_moe.int8_gemv, "_packed_q8_schema", None
            ),
            "abi_version": getattr(cuda_moe, "ABI_VERSION", None),
            "native_library": str(
                Path(getattr(cuda_moe, "_LIBRARY_PATH", "")).resolve(
                    strict=False
                )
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
                field: self._stats_before.get(field)
                for field in (
                    "int8_gemv_calls",
                    "int8_gemv_tokens",
                    "int8_gemv_weight_bytes",
                    "int8_gemv_enabled",
                    "int8_gemv_reason",
                    "int8_gemv_warps",
                    "int8_gemv_variant",
                    "int8_gemv_symbol",
                )
            },
            "stats_after": {
                field: after.get(field)
                for field in (
                    "int8_gemv_calls",
                    "int8_gemv_tokens",
                    "int8_gemv_weight_bytes",
                    "int8_gemv_enabled",
                    "int8_gemv_reason",
                    "int8_gemv_warps",
                    "int8_gemv_variant",
                    "int8_gemv_symbol",
                )
            },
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
        self.reference = None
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Deltafin root containing k3-meta and k3-resident-int8",
    )
    parser.add_argument("--device", type=nonnegative_int, default=0)
    parser.add_argument("--warmup", type=positive_int, default=5)
    parser.add_argument("--iterations", type=positive_int, default=20)
    parser.add_argument(
        "--dense-chunk-rows",
        type=positive_int,
        default=1_024,
        help="row count materialized as FP32 for each oracle chunk",
    )
    parser.add_argument("--seed", type=nonnegative_int, default=20_260_802)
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
        warmup=args.warmup,
        iterations=args.iterations,
        dense_chunk_rows=args.dense_chunk_rows,
        seed=args.seed,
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
    return run_campaign(config, CudaLmHeadRuntime(config))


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
