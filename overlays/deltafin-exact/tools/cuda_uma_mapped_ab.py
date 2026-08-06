#!/usr/bin/env python3
"""Exact microbenchmark for CUDA host-mapped K3 expert weights.

This tool never imports or launches Kimi K3.  It compares four paths using
complete 17,547,264-byte expert files and Deltafin's existing FP32-FMA CUDA
MoE kernel:

``device_kernel``
    already-resident CUDA expert span -> kernel

``mapped_kernel``
    already-resident cudaHostAllocMapped span -> same kernel

``current_upload``
    six CPU ``np.copyto`` segments -> pinned stage -> H2D -> kernel

``mapped_upload``
    six CPU ``np.copyto`` segments -> mapped span -> same kernel

By default each sample runs one expert, preserving the original benchmark.
``--experts-per-sample 16`` runs a complete top-16-sized route in original
slot order and combines expert outputs with fixed FP32 router weights using
the runtime's ordered ``addcmul_`` sequence.

Every mapped launch group is synchronized by a CUDA event before any slot can
be rewritten or freed.  Device/mapped gate, up, per-expert output, and final
route combination must be bitwise equal.  The mapped arm performs no H2D call;
no fallback exists.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import resource
import statistics
import sys
import time
from typing import Iterable, Sequence


HERE = Path(__file__).resolve().parent
SCHEMA = "deltafin.cuda_uma_mapped_ab.v1"
HOSTMAP_ABI = 1
EXPERT_SPAN = 17_547_264
HIDDEN = 3_584
INTERMEDIATE = 3_072
PACKED_BYTES = 5_505_024
SCALE_BYTES = 344_064
MIB = 1 << 20
GIB = 1 << 30
CUDA_MEMORY_TYPE_HOST = 1
CUDA_DEVICE_MAP_HOST = 0x08
HOSTMAP_WRITE_COMBINED = 0x01
ABBA = ("a", "b", "b", "a")
LAYOUT = (
    ("w1_p", 0, PACKED_BYTES),
    ("w1_s", PACKED_BYTES, SCALE_BYTES),
    ("w2_p", PACKED_BYTES + SCALE_BYTES, PACKED_BYTES),
    ("w2_s", 2 * PACKED_BYTES + SCALE_BYTES, SCALE_BYTES),
    ("w3_p", 2 * (PACKED_BYTES + SCALE_BYTES), PACKED_BYTES),
    ("w3_s", 3 * PACKED_BYTES + 2 * SCALE_BYTES, SCALE_BYTES),
)


class BenchmarkError(RuntimeError):
    """Capability, exactness, resource, or native-call failure."""


def integer_at_least(value: str, minimum: int, label: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{label} must be an integer") from exc
    if parsed < minimum:
        raise argparse.ArgumentTypeError(
            f"{label} must be at least {minimum}"
        )
    return parsed


def positive_int(value: str) -> int:
    return integer_at_least(value, 1, "value")


def nonnegative_int(value: str) -> int:
    return integer_at_least(value, 0, "value")


def validate_layout(
    layout: Sequence[tuple[str, int, int]] = LAYOUT,
    span: int = EXPERT_SPAN,
) -> None:
    cursor = 0
    names: set[str] = set()
    for name, offset, nbytes in layout:
        if name in names or offset != cursor or nbytes <= 0:
            raise ValueError(f"invalid contiguous expert layout at {name}")
        names.add(name)
        cursor += nbytes
    if cursor != span:
        raise ValueError(f"layout covers {cursor} bytes, expected {span}")


def validate_experts_per_sample(slots: int, experts_per_sample: int) -> None:
    if slots <= 0:
        raise ValueError("slots must be positive")
    if experts_per_sample <= 0:
        raise ValueError("experts_per_sample must be positive")
    if experts_per_sample > slots:
        raise ValueError("experts_per_sample cannot exceed slots")


def sample_slot_indices(
    sample_index: int,
    slots: int,
    experts_per_sample: int,
) -> tuple[int, ...]:
    validate_experts_per_sample(slots, experts_per_sample)
    if sample_index < 0:
        raise ValueError("sample_index must be non-negative")
    start = (int(sample_index) * int(experts_per_sample)) % int(slots)
    return tuple(
        (start + offset) % int(slots)
        for offset in range(int(experts_per_sample))
    )


def fixed_router_weights(experts_per_sample: int) -> tuple[float, ...]:
    """Return deterministic FP32 weights in route-slot order."""
    if experts_per_sample <= 0:
        raise ValueError("experts_per_sample must be positive")
    if experts_per_sample == 1:
        return (1.0,)
    denominator = experts_per_sample * (experts_per_sample + 1) // 2
    return tuple(
        ctypes.c_float((slot + 1) / denominator).value
        for slot in range(experts_per_sample)
    )


def projected_memory_bytes(
    slots: int,
    experts_per_sample: int = 1,
) -> dict[str, int]:
    if slots <= 0:
        raise ValueError("slots must be positive")
    validate_experts_per_sample(slots, experts_per_sample)
    components = {
        "mapped_slots": slots * EXPERT_SPAN,
        "device_slots": slots * EXPERT_SPAN,
        "pinned_stage": experts_per_sample * EXPERT_SPAN,
        "activation_and_outputs":
            experts_per_sample * (2 * HIDDEN + 4 * INTERMEDIATE) * 4,
        "roundtrip_gate": EXPERT_SPAN,
    }
    components["projected_combined_peak"] = sum(components.values())
    return components


def summarize_us(values: Iterable[float]) -> dict[str, float | int]:
    samples = [float(value) for value in values]
    if not samples or any(
        not math.isfinite(value) or value < 0 for value in samples
    ):
        raise ValueError("timings must be finite and non-negative")
    median = statistics.median(samples)
    return {
        "samples": len(samples),
        "median_us": median,
        "min_us": min(samples),
        "max_us": max(samples),
        "mean_us": statistics.fmean(samples),
        "mad_us": statistics.median(abs(value - median) for value in samples),
    }


def paired_ratios(
    samples: Sequence[dict[str, object]],
    arm_a: str,
    arm_b: str,
    field: str,
) -> dict[str, object]:
    grouped: dict[int, dict[str, list[float]]] = {}
    for sample in samples:
        arm = str(sample["arm"])
        if arm not in {arm_a, arm_b}:
            continue
        grouped.setdefault(int(sample["round"]), {}).setdefault(arm, []).append(
            float(sample[field])
        )
    pairs = []
    for round_index in sorted(grouped):
        arms = grouped[round_index]
        if arm_a not in arms or arm_b not in arms:
            raise ValueError(f"round {round_index} lacks a paired arm")
        left = statistics.median(arms[arm_a])
        right = statistics.median(arms[arm_b])
        if left <= 0 or right <= 0:
            raise ValueError("paired medians must be positive")
        pairs.append({
            "round": round_index,
            "a_median_us": left,
            "b_median_us": right,
            "b_speedup_vs_a": left / right,
            "b_latency_change_percent": (right / left - 1.0) * 100.0,
        })
    ratios = [float(pair["b_speedup_vs_a"]) for pair in pairs]
    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "field": field,
        "pairs": pairs,
        "ratio": {
            "samples": len(ratios),
            "median": statistics.median(ratios),
            "min": min(ratios),
            "max": max(ratios),
        },
    }


def proc_status_snapshot() -> dict[str, int | None]:
    wanted = {"VmRSS": None, "VmHWM": None, "VmLck": None, "VmSwap": None}
    try:
        with open("/proc/self/status", "r", encoding="ascii") as handle:
            for line in handle:
                name, separator, rest = line.partition(":")
                if separator and name in wanted:
                    wanted[name] = int(rest.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return {
        "vm_rss_bytes": wanted["VmRSS"],
        "vm_hwm_bytes": wanted["VmHWM"],
        "vm_lck_bytes": wanted["VmLck"],
        "vm_swap_bytes": wanted["VmSwap"],
    }


def proc_io_snapshot() -> dict[str, int | None]:
    wanted = {"rchar": None, "read_bytes": None}
    try:
        with open("/proc/self/io", "r", encoding="ascii") as handle:
            for line in handle:
                name, separator, rest = line.partition(":")
                if separator and name in wanted:
                    wanted[name] = int(rest.strip())
    except (OSError, ValueError):
        pass
    return wanted


def _delta(after: dict[str, int | None], before: dict[str, int | None]):
    result: dict[str, int | None] = {}
    for key in before:
        left, right = before[key], after.get(key)
        result[key] = None if left is None or right is None else right - left
    return result


class HostMapLibrary:
    """Strict ctypes binding for the isolated host-map PoC ABI."""

    def __init__(self, path: Path) -> None:
        self.path = path.expanduser().resolve(strict=True)
        self.lib = ctypes.CDLL(str(self.path), mode=ctypes.RTLD_LOCAL)
        self._bind()
        abi = int(self.lib.k3_cuda_hostmap_abi_version())
        if abi != HOSTMAP_ABI:
            raise BenchmarkError(
                f"host-map ABI {abi}, expected {HOSTMAP_ABI}"
            )

    def _bind(self) -> None:
        required = (
            "k3_cuda_hostmap_abi_version",
            "k3_cuda_hostmap_capabilities",
            "k3_cuda_hostmap_alloc",
            "k3_cuda_hostmap_free",
            "k3_cuda_hostmap_pointer_attributes",
            "k3_cuda_hostmap_last_error",
        )
        missing = [name for name in required if not hasattr(self.lib, name)]
        if missing:
            raise BenchmarkError("host-map library missing " + ", ".join(missing))
        self.lib.k3_cuda_hostmap_abi_version.argtypes = []
        self.lib.k3_cuda_hostmap_abi_version.restype = ctypes.c_uint32
        self.lib.k3_cuda_hostmap_capabilities.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint),
        ]
        self.lib.k3_cuda_hostmap_capabilities.restype = ctypes.c_int
        self.lib.k3_cuda_hostmap_alloc.argtypes = [
            ctypes.c_int, ctypes.c_int64, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ]
        self.lib.k3_cuda_hostmap_alloc.restype = ctypes.c_int
        self.lib.k3_cuda_hostmap_free.argtypes = [ctypes.c_void_p]
        self.lib.k3_cuda_hostmap_free.restype = ctypes.c_int
        self.lib.k3_cuda_hostmap_pointer_attributes.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.lib.k3_cuda_hostmap_pointer_attributes.restype = ctypes.c_int
        self.lib.k3_cuda_hostmap_last_error.argtypes = []
        self.lib.k3_cuda_hostmap_last_error.restype = ctypes.c_char_p

    def last_error(self) -> str:
        value = self.lib.k3_cuda_hostmap_last_error()
        return value.decode("utf-8", errors="replace") if value else "unknown"

    def capabilities(self, device: int) -> dict[str, int]:
        values = [ctypes.c_int() for _ in range(5)]
        flags = ctypes.c_uint()
        status = int(self.lib.k3_cuda_hostmap_capabilities(
            device, *[ctypes.byref(value) for value in values],
            ctypes.byref(flags),
        ))
        if status != 0:
            raise BenchmarkError(self.last_error())
        result = {
            "can_map": values[0].value,
            "host_register_supported": values[1].value,
            "can_use_host_pointer": values[2].value,
            "pageable_uses_host_page_tables": values[3].value,
            "integrated": values[4].value,
            "device_flags": flags.value,
        }
        if result["can_map"] != 1:
            raise BenchmarkError("CUDA device cannot map host memory")
        if (result["device_flags"] & CUDA_DEVICE_MAP_HOST) == 0:
            raise BenchmarkError("CUDA context lacks cudaDeviceMapHost")
        return result


class MappedSlots:
    def __init__(self, hostmap: HostMapLibrary, np_module, device: int,
                 slots: int, write_combined: bool) -> None:
        self.hostmap = hostmap
        self.device = int(device)
        self.slots = int(slots)
        self.nbytes = self.slots * EXPERT_SPAN
        self.host = ctypes.c_void_p()
        self.device_pointer = ctypes.c_void_p()
        flags = HOSTMAP_WRITE_COMBINED if write_combined else 0
        status = int(hostmap.lib.k3_cuda_hostmap_alloc(
            self.device, self.nbytes, flags,
            ctypes.byref(self.host), ctypes.byref(self.device_pointer),
        ))
        if status != 0:
            if self.host.value:
                hostmap.lib.k3_cuda_hostmap_free(self.host)
            raise BenchmarkError(hostmap.last_error())
        if not self.host.value or not self.device_pointer.value:
            self.close()
            raise BenchmarkError("host-map alloc returned null pointer")

        c_array = (ctypes.c_uint8 * self.nbytes).from_address(self.host.value)
        self._c_array = c_array
        self.array = np_module.ctypeslib.as_array(c_array)
        self.attributes = self._attributes()
        if self.attributes["memory_type"] != CUDA_MEMORY_TYPE_HOST:
            self.close()
            raise BenchmarkError(f"mapped pointer type {self.attributes}")
        if self.attributes["managed"] != 0:
            self.close()
            raise BenchmarkError("mapped host allocation unexpectedly managed")
        if not self.attributes["host_matches"] or not self.attributes["device_matches"]:
            self.close()
            raise BenchmarkError(f"mapped pointer provenance mismatch {self.attributes}")

    def _attributes(self) -> dict[str, object]:
        memory_type = ctypes.c_int()
        device = ctypes.c_int()
        managed = ctypes.c_int()
        host_alias = ctypes.c_void_p()
        device_alias = ctypes.c_void_p()
        status = int(self.hostmap.lib.k3_cuda_hostmap_pointer_attributes(
            self.host, ctypes.byref(memory_type), ctypes.byref(device),
            ctypes.byref(managed), ctypes.byref(host_alias),
            ctypes.byref(device_alias),
        ))
        if status != 0:
            raise BenchmarkError(self.hostmap.last_error())
        return {
            "memory_type": memory_type.value,
            "device": device.value,
            "managed": managed.value,
            "host_matches": host_alias.value == self.host.value,
            "device_matches": device_alias.value == self.device_pointer.value,
            "same_virtual_address": self.host.value == self.device_pointer.value,
        }

    def host_slot(self, index: int):
        start = int(index) * EXPERT_SPAN
        return self.array[start:start + EXPERT_SPAN]

    def device_slot_pointer(self, index: int) -> int:
        return int(self.device_pointer.value) + int(index) * EXPERT_SPAN

    def close(self) -> None:
        if getattr(self, "host", None) is not None and self.host.value:
            status = int(self.hostmap.lib.k3_cuda_hostmap_free(self.host))
            if status != 0:
                raise BenchmarkError(self.hostmap.last_error())
            self.host = ctypes.c_void_p()
            self.device_pointer = ctypes.c_void_p()
        self.array = None
        self._c_array = None


class NativeMoe:
    def __init__(self, path: Path, device: int) -> None:
        self.path = path.expanduser().resolve(strict=True)
        self.lib = ctypes.CDLL(str(self.path), mode=ctypes.RTLD_LOCAL)
        self.lib.k3_cuda_moe_available.argtypes = [ctypes.c_int]
        self.lib.k3_cuda_moe_available.restype = ctypes.c_int
        self.lib.k3_cuda_moe_shapes.argtypes = [
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_uint32),
        ]
        self.lib.k3_cuda_moe_shapes.restype = None
        self.lib.k3_cuda_moe_launch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self.lib.k3_cuda_moe_launch.restype = ctypes.c_int
        self.lib.k3_cuda_last_error.argtypes = []
        self.lib.k3_cuda_last_error.restype = ctypes.c_char_p
        hidden, intermediate = ctypes.c_int(), ctypes.c_int()
        span, layout = ctypes.c_int64(), ctypes.c_uint32()
        self.lib.k3_cuda_moe_shapes(
            ctypes.byref(hidden), ctypes.byref(intermediate),
            ctypes.byref(span), ctypes.byref(layout),
        )
        actual = (hidden.value, intermediate.value, span.value, layout.value)
        expected = (HIDDEN, INTERMEDIATE, EXPERT_SPAN, 1)
        if actual != expected:
            raise BenchmarkError(f"CUDA MoE shape mismatch {actual} != {expected}")
        if int(self.lib.k3_cuda_moe_available(int(device))) != 1:
            raise BenchmarkError(self.last_error())

    def last_error(self) -> str:
        value = self.lib.k3_cuda_last_error()
        return value.decode("utf-8", errors="replace") if value else "unknown"

    def launch(self, expert_pointer: int, x, outputs, stream) -> None:
        gate, up, expert_output = outputs
        status = int(self.lib.k3_cuda_moe_launch(
            ctypes.c_void_p(int(expert_pointer)),
            ctypes.c_void_p(int(x.data_ptr())), 1,
            ctypes.c_void_p(int(gate.data_ptr())),
            ctypes.c_void_p(int(up.data_ptr())),
            ctypes.c_void_p(int(expert_output.data_ptr())),
            ctypes.c_void_p(int(stream.cuda_stream)),
        ))
        if status != 0:
            raise BenchmarkError(self.last_error())


def pack_segments(destination, source) -> None:
    import numpy as np

    if destination.dtype != np.uint8 or source.dtype != np.uint8:
        raise ValueError("expert source/destination must be uint8")
    if destination.size != EXPERT_SPAN or source.size != EXPERT_SPAN:
        raise ValueError("expert source/destination span mismatch")
    for _name, offset, nbytes in LAYOUT:
        np.copyto(
            destination[offset:offset + nbytes],
            source[offset:offset + nbytes], casting="no",
        )


def _outputs(torch, device):
    return (
        torch.empty((1, INTERMEDIATE), dtype=torch.float32, device=device),
        torch.empty((1, INTERMEDIATE), dtype=torch.float32, device=device),
        torch.empty((1, HIDDEN), dtype=torch.float32, device=device),
    )


def _bitwise(torch, left, right) -> dict[str, object]:
    names = ("gate", "up", "expert_output")
    fields = {}
    for name, a_value, b_value in zip(names, left, right):
        different = a_value.contiguous().view(torch.int32) != b_value.contiguous().view(torch.int32)
        fields[name] = {
            "equal": not bool(different.any().item()),
            "mismatch_count": int(different.sum().item()),
            "finite": bool(torch.isfinite(a_value).all().item()) and
                      bool(torch.isfinite(b_value).all().item()),
        }
    fields["all_equal"] = all(
        value["equal"] and value["finite"]
        for key, value in fields.items() if key != "all_equal"
    )
    return fields


def _tensor_bitwise(torch, left, right) -> dict[str, object]:
    different = (
        left.contiguous().view(torch.int32)
        != right.contiguous().view(torch.int32)
    )
    return {
        "equal": not bool(different.any().item()),
        "mismatch_count": int(different.sum().item()),
        "finite": bool(torch.isfinite(left).all().item()) and
                  bool(torch.isfinite(right).all().item()),
    }


def ordered_route_combine(torch, expert_outputs, route_weights):
    """Match cuda_moe.py's deterministic route-slot FP32 accumulation."""
    if len(expert_outputs) != int(route_weights.numel()):
        raise ValueError("expert output and router weight counts differ")
    if not expert_outputs:
        raise ValueError("at least one expert output is required")
    if len(expert_outputs) == 1:
        # Weight is exactly 1.0 for the default one-expert benchmark. Returning
        # the expert tensor keeps its original allocation and timing unchanged.
        if float(route_weights[0].item()) != 1.0:
            raise ValueError("single expert router weight must equal 1.0")
        return expert_outputs[0]
    output = torch.zeros_like(expert_outputs[0])
    for slot, expert_output in enumerate(expert_outputs):
        output.addcmul_(expert_output, route_weights[slot].reshape(1, 1))
    return output


def _group_bitwise(
    torch,
    left,
    right,
    left_combined,
    right_combined,
) -> dict[str, object]:
    if len(left) != len(right):
        raise ValueError("expert output group widths differ")
    per_expert = []
    for index, (left_outputs, right_outputs) in enumerate(zip(left, right)):
        comparison = _bitwise(torch, left_outputs, right_outputs)
        per_expert.append({"expert_slot": index, **comparison})
    combined = _tensor_bitwise(torch, left_combined, right_combined)
    return {
        "experts": per_expert,
        "combined": combined,
        "all_equal": all(
            comparison["all_equal"] is True
            for comparison in per_expert
        ) and combined["equal"] is True and combined["finite"] is True,
    }


def _sample(torch, np_module, moe: NativeMoe, arm: str, round_index: int,
            slot_indices: Sequence[int], sources, mapped: MappedSlots,
            pinned_stages, device_slots, x, outputs, combined_outputs,
            route_weights, stream) -> dict[str, object]:
    if len(slot_indices) != len(sources):
        raise ValueError("sample slot/source counts differ")
    if len(slot_indices) != len(outputs[arm]):
        raise ValueError("sample expert/output counts differ")
    host_started = time.perf_counter_ns()
    pack_started = host_started
    if arm == "current_upload":
        for local_index, source in enumerate(sources):
            pack_segments(pinned_stages[local_index].numpy(), source)
    elif arm == "mapped_upload":
        for slot_index, source in zip(slot_indices, sources):
            pack_segments(mapped.host_slot(slot_index), source)
    pack_finished = time.perf_counter_ns()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record(stream)
    h2d_bytes = 0
    for local_index, slot_index in enumerate(slot_indices):
        if arm == "current_upload":
            device_slots[slot_index].copy_(
                pinned_stages[local_index], non_blocking=True
            )
            h2d_bytes += EXPERT_SPAN
            pointer = int(device_slots[slot_index].data_ptr())
        elif arm == "device_kernel":
            pointer = int(device_slots[slot_index].data_ptr())
        elif arm in {"mapped_kernel", "mapped_upload"}:
            pointer = mapped.device_slot_pointer(slot_index)
        else:
            raise ValueError(f"unknown arm {arm}")
        moe.launch(pointer, x, outputs[arm][local_index], stream)
    if len(slot_indices) > 1:
        combined_outputs[arm] = ordered_route_combine(
            torch,
            [expert_output[2] for expert_output in outputs[arm]],
            route_weights,
        )
    end.record(stream)
    end.synchronize()
    finished = time.perf_counter_ns()
    if len(slot_indices) == 1:
        # Preserve original one-expert CUDA and wall timing: its fixed 1.0
        # route weight makes final combination an alias, with no CUDA work.
        combined_outputs[arm] = outputs[arm][0][2]
    mapped_arm = arm.startswith("mapped_")
    return {
        "round": int(round_index),
        "slot": int(slot_indices[0]),
        "slots": [int(slot) for slot in slot_indices],
        "arm": arm,
        "pack_us": (pack_finished - pack_started) / 1000.0,
        "cuda_us": float(start.elapsed_time(end)) * 1000.0,
        "wall_us": (finished - host_started) / 1000.0,
        "expert_h2d_bytes": h2d_bytes,
        "expert_launches": len(slot_indices),
        "mapped_launch": mapped_arm,
        "fence_recorded": mapped_arm,
        "fence_waited": mapped_arm,
        "fence_records": int(mapped_arm),
        "fence_waits": int(mapped_arm),
    }


def run(args) -> dict[str, object]:
    validate_layout()
    validate_experts_per_sample(args.slots, args.experts_per_sample)
    sys.path.insert(0, str(HERE))
    import cuda_pinned_pread_ab as support

    protection_before = support.protection_snapshot()
    support.require_clear_protection(protection_before)
    memory_before = support.proc_memory_snapshot()
    minimum = int(args.min_mem_available_gib * GIB)
    if (memory_before["mem_available_bytes"] or 0) < minimum:
        raise BenchmarkError(
            f"MemAvailable below {args.min_mem_available_gib} GiB"
        )
    projection = projected_memory_bytes(
        args.slots, args.experts_per_sample
    )
    if projection["projected_combined_peak"] >= args.memory_limit_gib * GIB:
        raise BenchmarkError(
            f"projected {projection['projected_combined_peak']} bytes exceeds "
            f"{args.memory_limit_gib} GiB limit"
        )

    import numpy as np
    import torch

    if not torch.cuda.is_available():
        raise BenchmarkError("PyTorch reports CUDA unavailable")
    if args.device >= torch.cuda.device_count():
        raise BenchmarkError(f"cuda:{args.device} is not visible")
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    stream = torch.cuda.current_stream(device)

    hostmap = HostMapLibrary(args.hostmap_library)
    capabilities = hostmap.capabilities(args.device)
    moe = NativeMoe(args.moe_library, args.device)
    expert_paths = support.select_expert_files(args.expert_dir, args.slots)
    sources = [
        np.memmap(path, dtype=np.uint8, mode="r", shape=(EXPERT_SPAN,))
        for path in expert_paths
    ]
    io_before = proc_io_snapshot()
    status_before = proc_status_snapshot()
    torch.cuda.reset_peak_memory_stats(device)

    mapped = None
    samples: list[dict[str, object]] = []
    exact_results: list[dict[str, object]] = []
    exact_checks = 0
    try:
        mapped = MappedSlots(
            hostmap, np, args.device, args.slots, args.write_combined
        )
        pinned_stages = torch.empty(
            (args.experts_per_sample, EXPERT_SPAN),
            dtype=torch.uint8,
            pin_memory=True,
        )
        if not pinned_stages.is_pinned():
            raise BenchmarkError("baseline stages are not pinned")
        device_slots = torch.empty(
            (args.slots, EXPERT_SPAN), dtype=torch.uint8, device=device
        )
        roundtrip = torch.empty(EXPERT_SPAN, dtype=torch.uint8)

        # Populate both residency modes before timing.  The pinned stage is
        # synchronized before reuse so no H2D observes rewritten bytes.
        for index, source in enumerate(sources):
            pack_segments(mapped.host_slot(index), source)
            stage = pinned_stages[index % args.experts_per_sample]
            pack_segments(stage.numpy(), source)
            device_slots[index].copy_(stage, non_blocking=True)
            stream.synchronize()

        if not bool(np.array_equal(mapped.host_slot(0), sources[0])):
            raise BenchmarkError("mapped slot bytes differ from expert file")
        roundtrip.copy_(device_slots[0], non_blocking=False)
        if not bool(np.array_equal(roundtrip.numpy(), sources[0])):
            raise BenchmarkError("device slot bytes differ from expert file")

        x = torch.linspace(
            -0.75, 0.75, HIDDEN, dtype=torch.float32, device=device
        ).reshape(1, HIDDEN)
        outputs = {
            arm: [
                _outputs(torch, device)
                for _ in range(args.experts_per_sample)
            ]
            for arm in (
                "device_kernel", "mapped_kernel",
                "current_upload", "mapped_upload",
            )
        }
        combined_outputs = {}
        router_weights_fp32 = fixed_router_weights(args.experts_per_sample)
        route_weights = torch.tensor(
            router_weights_fp32, dtype=torch.float32, device=device
        )
        precheck_slots = sample_slot_indices(
            0, args.slots, args.experts_per_sample
        )
        for local_index, slot in enumerate(precheck_slots):
            moe.launch(
                device_slots[slot].data_ptr(), x,
                outputs["device_kernel"][local_index], stream,
            )
            moe.launch(
                mapped.device_slot_pointer(slot), x,
                outputs["mapped_kernel"][local_index], stream,
            )
        combined_outputs["device_kernel"] = ordered_route_combine(
            torch,
            [values[2] for values in outputs["device_kernel"]],
            route_weights,
        )
        combined_outputs["mapped_kernel"] = ordered_route_combine(
            torch,
            [values[2] for values in outputs["mapped_kernel"]],
            route_weights,
        )
        stream.synchronize()
        precheck = _bitwise(
            torch,
            outputs["device_kernel"][0],
            outputs["mapped_kernel"][0],
        )
        precheck_group = _group_bitwise(
            torch,
            outputs["device_kernel"],
            outputs["mapped_kernel"],
            combined_outputs["device_kernel"],
            combined_outputs["mapped_kernel"],
        )
        if precheck_group["all_equal"] is not True:
            raise BenchmarkError(
                f"precheck output mismatch: {precheck_group}"
            )

        for warmup_index in range(args.warmup):
            slots = sample_slot_indices(
                warmup_index, args.slots, args.experts_per_sample
            )
            sample_sources = [sources[slot] for slot in slots]
            for arm in (
                "device_kernel", "mapped_kernel",
                "current_upload", "mapped_upload",
            ):
                _sample(
                    torch, np, moe, arm, -1, slots, sample_sources, mapped,
                    pinned_stages, device_slots, x, outputs,
                    combined_outputs, route_weights, stream,
                )

        schedules = (
            ("device_kernel", "mapped_kernel"),
            ("current_upload", "mapped_upload"),
        )
        for round_index in range(args.rounds):
            slots = sample_slot_indices(
                round_index, args.slots, args.experts_per_sample
            )
            sample_sources = [sources[slot] for slot in slots]
            for arm_a, arm_b in schedules:
                for token in ABBA:
                    arm = arm_a if token == "a" else arm_b
                    samples.append(_sample(
                        torch, np, moe, arm, round_index, slots,
                        sample_sources, mapped, pinned_stages, device_slots,
                        x, outputs, combined_outputs, route_weights, stream,
                    ))
                comparison = _group_bitwise(
                    torch,
                    outputs[arm_a],
                    outputs[arm_b],
                    combined_outputs[arm_a],
                    combined_outputs[arm_b],
                )
                exact_checks += 1
                exact_results.append({
                    "round": round_index,
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    **comparison,
                })
                if comparison["all_equal"] is not True:
                    raise BenchmarkError(
                        f"round {round_index} {arm_a}/{arm_b} mismatch: "
                        f"{comparison}"
                    )

        stream.synchronize()
        protection_after = support.protection_snapshot()
        support.require_clear_protection(protection_after)
        memory_after = support.proc_memory_snapshot()
        status_after = proc_status_snapshot()
        io_after = proc_io_snapshot()
        if (status_after["vm_swap_bytes"] or 0) != 0:
            raise BenchmarkError(f"benchmark process swapped: {status_after}")

        arms: dict[str, object] = {}
        for arm in outputs:
            selected = [sample for sample in samples if sample["arm"] == arm]
            arms[arm] = {
                "pack": summarize_us(sample["pack_us"] for sample in selected),
                "cuda": summarize_us(sample["cuda_us"] for sample in selected),
                "wall": summarize_us(sample["wall_us"] for sample in selected),
            }

        mapped_samples = [
            sample for sample in samples if sample["mapped_launch"]
        ]
        mapped_h2d = sum(
            int(sample["expert_h2d_bytes"]) for sample in mapped_samples
        )
        if mapped_h2d != 0:
            raise BenchmarkError(f"mapped path recorded {mapped_h2d} H2D bytes")
        result = {
            "schema": SCHEMA,
            "valid": True,
            "device": str(device),
            "slots": args.slots,
            "experts_per_sample": args.experts_per_sample,
            "rounds": args.rounds,
            "warmup": args.warmup,
            "write_combined": bool(args.write_combined),
            "expert_span_bytes": EXPERT_SPAN,
            "experts": [str(path) for path in expert_paths],
            "capabilities": capabilities,
            "mapped_pointer_attributes": dict(mapped.attributes),
            "precheck": precheck,
            "precheck_group": precheck_group,
            "router_weights_fp32": list(router_weights_fp32),
            "exact_checks": exact_checks,
            "exact_tensor_checks": exact_checks * (
                args.experts_per_sample * 3 + 1
            ),
            "exact_results": exact_results,
            "samples": samples,
            "arms": arms,
            "paired": {
                "kernel_cuda": paired_ratios(
                    samples, "device_kernel", "mapped_kernel", "cuda_us"
                ),
                "upload_wall": paired_ratios(
                    samples, "current_upload", "mapped_upload", "wall_us"
                ),
                "upload_cuda": paired_ratios(
                    samples, "current_upload", "mapped_upload", "cuda_us"
                ),
            },
            "telemetry": {
                "sample_groups": len(samples),
                "expert_launches": sum(
                    int(sample["expert_launches"])
                    for sample in samples
                ),
                "current_upload_launches": sum(
                    int(sample["expert_launches"])
                    for sample in samples
                    if sample["arm"] == "current_upload"
                ),
                "mapped_launches": sum(
                    int(sample["expert_launches"])
                    for sample in mapped_samples
                ),
                "mapped_routes": sum(
                    int(sample["expert_launches"])
                    for sample in mapped_samples
                ),
                "mapped_sample_groups": len(mapped_samples),
                "mapped_fallbacks": 0,
                "mapped_fence_records": sum(
                    int(sample["fence_records"])
                    for sample in mapped_samples
                ),
                "mapped_fence_waits": sum(
                    int(sample["fence_waits"])
                    for sample in mapped_samples
                ),
                "mapped_expert_h2d_bytes": mapped_h2d,
                "unexpected_h2d_bytes": 0,
                "current_expert_h2d_bytes": sum(
                    int(sample["expert_h2d_bytes"]) for sample in samples
                ),
                "expert_h2d_avoided_bytes":
                    sum(
                        int(sample["expert_launches"]) * EXPERT_SPAN
                        for sample in samples
                        if sample["arm"] == "mapped_upload"
                    ),
            },
            "resources": {
                "projected": projection,
                "system_before": memory_before,
                "system_after": memory_after,
                "process_before": status_before,
                "process_after": status_after,
                "process_io_delta": _delta(io_after, io_before),
                "torch_max_memory_allocated": int(
                    torch.cuda.max_memory_allocated(device)
                ),
                "torch_max_memory_reserved": int(
                    torch.cuda.max_memory_reserved(device)
                ),
                "ru_maxrss_kib": int(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                ),
            },
            "protection_before": protection_before,
            "protection_after": protection_after,
        }
        return result
    finally:
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize(device)
        finally:
            if mapped is not None:
                mapped.close()
            for source in sources:
                mmap_object = getattr(source, "_mmap", None)
                if mmap_object is not None:
                    mmap_object.close()


def parse_args(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hostmap-library", type=Path, required=True)
    parser.add_argument(
        "--moe-library", type=Path, default=HERE / "libcudamoe.so"
    )
    parser.add_argument("--expert-dir", type=Path, required=True)
    parser.add_argument("--device", type=nonnegative_int, default=0)
    parser.add_argument("--slots", type=positive_int, required=True)
    parser.add_argument(
        "--experts-per-sample", type=positive_int, default=1,
        help=(
            "experts launched and combined in original route-slot order "
            "per sample (use 16 for a top-16-sized route)"
        ),
    )
    parser.add_argument("--rounds", type=positive_int, default=8)
    parser.add_argument("--warmup", type=nonnegative_int, default=2)
    parser.add_argument("--write-combined", action="store_true")
    parser.add_argument("--min-mem-available-gib", type=positive_int, default=48)
    parser.add_argument("--memory-limit-gib", type=positive_int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        validate_experts_per_sample(args.slots, args.experts_per_sample)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run(args)
    except (BenchmarkError, OSError, ValueError) as exc:
        print(f"cuda_uma_mapped_ab: {exc}", file=sys.stderr)
        return 2
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        sys.stdout.write(payload)
    else:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + f".tmp-{os.getpid()}")
        temporary.write_text(payload, encoding="utf-8")
        os.replace(temporary, output)
        print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
