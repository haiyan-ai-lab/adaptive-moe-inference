#!/usr/bin/env python3
"""Isolated A/B benchmark for direct pinned expert pread on CUDA.

This tool never imports or launches Kimi K3.  It reads existing, complete
``L*-E*.bin`` expert spans read-only and compares two upload pipelines:

``a_current``
    anonymous page-aligned slot -> six ``np.copyto`` calls into one pinned
    stage -> one H2D copy

``b_direct``
    ``os.preadv`` directly into a Torch pinned CPU tensor -> one H2D copy

Every timed H2D is complete before its source can be overwritten.  File,
host-source, and device-roundtrip SHA-256 checks gate timing.  The benchmark
refuses to overlap the Deltafin verifier, K3 inference, or protected workload
generation.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import re
import resource
import stat
import statistics
import subprocess
import sys
import time
from typing import Iterable, Sequence


SCHEMA = "deltafin.cuda_pinned_pread_ab.v1"
EXPERT_SPAN = 17_547_264
PACKED_BYTES = 5_505_024
SCALE_BYTES = 344_064
MIB = 1 << 20
ABBA = ("a_current", "b_direct", "b_direct", "a_current")
EXPERT_NAME = re.compile(r"^L(\d+)-E(\d+)\.bin$")
PROTECTED_SERVICE = "deltafin-verify-tune.service"
PROTECTED_MARKERS = (
    "kimi_run.py",
    *tuple(filter(None, os.environ.get("DELTAFIN_PROTECTED_PROCESS_MARKERS", "").split(","))),
)

# Contiguous on-disk order.  Keeping six explicit entries makes the baseline
# perform exactly the six np.copyto operations used by cuda_moe._upload_expert.
LAYOUT = (
    ("w1_p", 0, PACKED_BYTES),
    ("w1_s", PACKED_BYTES, SCALE_BYTES),
    ("w2_p", PACKED_BYTES + SCALE_BYTES, PACKED_BYTES),
    ("w2_s", 2 * PACKED_BYTES + SCALE_BYTES, SCALE_BYTES),
    ("w3_p", 2 * (PACKED_BYTES + SCALE_BYTES), PACKED_BYTES),
    ("w3_s", 3 * PACKED_BYTES + 2 * SCALE_BYTES, SCALE_BYTES),
)


class BenchmarkError(RuntimeError):
    """Protection, capacity, byte-gate, or CUDA benchmark failure."""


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
    names = set()
    for name, offset, nbytes in layout:
        if name in names:
            raise ValueError(f"duplicate layout segment {name}")
        if offset != cursor or nbytes <= 0:
            raise ValueError(
                f"layout is not a positive contiguous partition at {name}"
            )
        names.add(name)
        cursor += nbytes
    if cursor != span:
        raise ValueError(f"layout covers {cursor} bytes, expected {span}")


def projected_memory_bytes(span: int = EXPERT_SPAN) -> dict[str, int]:
    if span <= 0:
        raise ValueError("span must be positive")
    components = {
        "a_anonymous_slot": span,
        "a_pinned_stage": span,
        "b_pinned_slot": span,
        "shared_device_target": span,
        "shared_cpu_roundtrip": span,
    }
    components["projected_combined_peak"] = sum(components.values())
    return components


def enforce_memory_budget(limit_bytes: int, span: int = EXPERT_SPAN) -> dict[str, int]:
    if limit_bytes <= 0:
        raise ValueError("memory limit must be positive")
    projection = projected_memory_bytes(span)
    if projection["projected_combined_peak"] >= limit_bytes:
        raise ValueError(
            f"projected allocation "
            f"{projection['projected_combined_peak'] / MIB:.1f} MiB is not "
            f"below limit {limit_bytes / MIB:.1f} MiB"
        )
    return projection


def _read_cmdline(path: Path) -> str:
    try:
        payload = path.read_bytes()
    except (FileNotFoundError, PermissionError, ProcessLookupError, OSError):
        return ""
    return payload.replace(b"\0", b" ").decode("utf-8", errors="replace")


def scan_protected_processes(
    proc_root: Path = Path("/proc"),
    *,
    own_pid: int | None = None,
    markers: Sequence[str] = PROTECTED_MARKERS,
) -> list[dict[str, object]]:
    """Return protected process matches without invoking pgrep."""
    own = os.getpid() if own_pid is None else int(own_pid)
    matches = []
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return matches
    for entry in entries:
        if not entry.name.isdigit() or int(entry.name) == own:
            continue
        command = _read_cmdline(entry / "cmdline")
        if not command:
            continue
        found = next((marker for marker in markers if marker in command), None)
        if found is not None:
            matches.append({
                "pid": int(entry.name),
                "marker": found,
                "command": command[:500],
            })
    return sorted(matches, key=lambda item: int(item["pid"]))


def user_service_active(
    service: str = PROTECTED_SERVICE,
    *,
    timeout_s: float = 3.0,
) -> bool:
    try:
        result = subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", service],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return False
    return result.returncode == 0


def protection_snapshot() -> dict[str, object]:
    processes = scan_protected_processes()
    service_active = user_service_active()
    return {
        "service": PROTECTED_SERVICE,
        "service_active": service_active,
        "process_matches": processes,
        "clear": not service_active and not processes,
    }


def require_clear_protection(snapshot: dict[str, object]) -> None:
    if snapshot.get("clear") is True:
        return
    reasons = []
    if snapshot.get("service_active"):
        reasons.append(f"active {snapshot.get('service')}")
    for match in snapshot.get("process_matches", []):
        reasons.append(
            f"pid {match.get('pid')} matched {match.get('marker')!r}"
        )
    raise BenchmarkError(
        "refusing to overlap protected workload: " + "; ".join(reasons)
    )


def expert_sort_key(path: Path) -> tuple[int, int, str]:
    match = EXPERT_NAME.fullmatch(path.name)
    if match is None:
        raise ValueError(f"not an expert filename: {path.name}")
    return int(match.group(1)), int(match.group(2)), path.name


def select_expert_files(directory: Path, count: int) -> list[Path]:
    if count <= 0:
        raise ValueError("expert count must be positive")
    root = directory.expanduser().resolve(strict=True)
    candidates = []
    for entry in root.iterdir():
        if EXPERT_NAME.fullmatch(entry.name) is None:
            continue
        try:
            info = entry.lstat()
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode) and info.st_size == EXPERT_SPAN:
            candidates.append(entry)
    candidates.sort(key=expert_sort_key)
    if len(candidates) < count:
        raise BenchmarkError(
            f"need {count} complete local expert files in {root}, found "
            f"{len(candidates)}"
        )
    return candidates[:count]


def preadv_exact(
    path: Path,
    destination: memoryview,
    nbytes: int,
    *,
    nocache: bool = False,
) -> None:
    """Fill one writable byte view with positional reads and no temp bytes."""
    if nbytes <= 0 or destination.readonly or destination.nbytes < nbytes:
        raise ValueError("destination must be writable and at least nbytes long")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(path, flags)
    try:
        offset = 0
        while offset < nbytes:
            try:
                count = os.preadv(fd, [destination[offset:nbytes]], offset)
            except InterruptedError:
                continue
            if count <= 0:
                raise IOError(f"short read {offset}/{nbytes} from {path}")
            offset += count
        if nocache and sys_platform_linux():
            advise = getattr(os, "posix_fadvise", None)
            dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
            if advise is not None and dontneed is not None:
                try:
                    advise(fd, 0, 0, dontneed)
                except OSError:
                    pass
    finally:
        os.close(fd)


def sys_platform_linux() -> bool:
    return sys.platform.startswith("linux")


def pack_segments(
    destination,
    source,
    layout: Sequence[tuple[str, int, int]] = LAYOUT,
) -> None:
    """Copy the six exact K3 segments; caller supplies uint8 flat arrays."""
    import numpy as np

    validate_layout(layout, int(source.size))
    if destination.dtype != np.uint8 or source.dtype != np.uint8:
        raise ValueError("source and destination must be uint8")
    if not destination.flags.c_contiguous or not source.flags.c_contiguous:
        raise ValueError("source and destination must be contiguous")
    if destination.size != source.size:
        raise ValueError("source and destination sizes differ")
    for _name, offset, nbytes in layout:
        np.copyto(
            destination[offset:offset + nbytes],
            source[offset:offset + nbytes],
            casting="no",
        )


def sha256_buffer(value) -> str:
    view = memoryview(value)
    try:
        if not view.contiguous:
            raise ValueError("hash input must be contiguous")
        return hashlib.sha256(view.cast("B")).hexdigest()
    finally:
        view.release()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as source:
        while block := source.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def summarize_us(samples: Iterable[float]) -> dict[str, float | int]:
    values = [float(value) for value in samples]
    if not values or any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("samples must be finite and non-negative")
    median = statistics.median(values)
    return {
        "samples": len(values),
        "median_us": median,
        "min_us": min(values),
        "max_us": max(values),
        "mean_us": statistics.fmean(values),
        "mad_us": statistics.median(abs(value - median) for value in values),
    }


def compare_stats(
    current: dict[str, float | int], direct: dict[str, float | int]
) -> dict[str, float | str | None]:
    left = float(current["median_us"])
    right = float(direct["median_us"])
    if left <= 0 or right <= 0:
        return {
            "direct_speedup_vs_current": None,
            "direct_change_percent_vs_current": None,
            "winner": "unavailable",
        }
    ratio = left / right
    return {
        "direct_speedup_vs_current": ratio,
        "direct_change_percent_vs_current": (ratio - 1.0) * 100.0,
        "winner": "direct" if ratio > 1 else "current" if ratio < 1 else "tie",
    }


def paired_round_comparison(
    samples: Sequence[dict[str, object]], field: str
) -> dict[str, object]:
    """Compare per-round arm medians so ABBA remains a paired experiment."""
    grouped: dict[int, dict[str, list[float]]] = {}
    for sample in samples:
        round_index = int(sample["round"])
        arm = str(sample["arm"])
        grouped.setdefault(round_index, {}).setdefault(arm, []).append(
            float(sample[field])
        )
    pairs = []
    for round_index in sorted(grouped):
        arms = grouped[round_index]
        if set(arms) != set(ABBA[:2]):
            raise ValueError(f"round {round_index} lacks both ABBA arms")
        current = statistics.median(arms["a_current"])
        direct = statistics.median(arms["b_direct"])
        if current <= 0 or direct <= 0:
            raise ValueError("paired timing medians must be positive")
        pairs.append({
            "round": round_index,
            "current_median_us": current,
            "direct_median_us": direct,
            "direct_speedup_vs_current": current / direct,
            "direct_latency_reduction_percent": (1.0 - direct / current) * 100.0,
            "direct_saved_us": current - direct,
        })

    def summary(key: str) -> dict[str, float | int]:
        values = [float(pair[key]) for pair in pairs]
        median = statistics.median(values)
        return {
            "samples": len(values),
            "median": median,
            "min": min(values),
            "max": max(values),
            "mean": statistics.fmean(values),
            "mad": statistics.median(abs(value - median) for value in values),
        }

    return {
        "rounds": pairs,
        "direct_speedup_vs_current": summary("direct_speedup_vs_current"),
        "direct_latency_reduction_percent": summary(
            "direct_latency_reduction_percent"
        ),
        "direct_saved_us": summary("direct_saved_us"),
    }


def abba_schedule(rounds: int, paths: Sequence[Path]):
    if rounds <= 0 or not paths:
        raise ValueError("rounds and paths must be non-empty")
    for round_index in range(rounds):
        path = paths[round_index % len(paths)]
        for arm in ABBA:
            yield round_index, arm, path


def proc_memory_snapshot() -> dict[str, int | None]:
    fields = {"MemAvailable": None, "Mlocked": None, "Unevictable": None}
    try:
        with open("/proc/meminfo", "r", encoding="ascii") as handle:
            for line in handle:
                name, separator, rest = line.partition(":")
                if separator and name in fields:
                    fields[name] = int(rest.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return {
        "mem_available_bytes": fields["MemAvailable"],
        "mlocked_bytes": fields["Mlocked"],
        "unevictable_bytes": fields["Unevictable"],
    }


class _AnonymousSlot:
    def __init__(self, np_module) -> None:
        self.mapping = mmap.mmap(-1, EXPERT_SPAN)
        self.view = memoryview(self.mapping)
        self.array = np_module.ndarray(
            (EXPERT_SPAN,), dtype=np_module.uint8, buffer=self.mapping
        )

    def close(self) -> None:
        self.array = None
        self.view.release()
        self.mapping.close()


def _allocate_buffers(torch, np_module, device):
    ordinary = _AnonymousSlot(np_module)
    pinned_stage = torch.empty(
        EXPERT_SPAN, dtype=torch.uint8, pin_memory=True
    )
    pinned_direct = torch.empty(
        EXPERT_SPAN, dtype=torch.uint8, pin_memory=True
    )
    for name, tensor in (
        ("current stage", pinned_stage),
        ("direct slot", pinned_direct),
    ):
        if not tensor.is_pinned() or tensor.device.type != "cpu":
            ordinary.close()
            raise BenchmarkError(f"{name} is not pinned CPU storage")
        if tensor.numel() != EXPERT_SPAN or not tensor.is_contiguous():
            ordinary.close()
            raise BenchmarkError(f"{name} has an invalid span layout")
    device_target = torch.empty(
        EXPERT_SPAN, dtype=torch.uint8, device=device
    )
    roundtrip = torch.empty(EXPERT_SPAN, dtype=torch.uint8)
    return {
        "ordinary": ordinary,
        "pinned_stage": pinned_stage,
        "stage_array": pinned_stage.numpy(),
        "pinned_direct": pinned_direct,
        "direct_array": pinned_direct.numpy(),
        "direct_view": memoryview(pinned_direct.numpy()),
        "device_target": device_target,
        "roundtrip": roundtrip,
        "events": {
            arm: (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            for arm in ABBA[:2]
        },
    }


def _close_buffers(buffers) -> None:
    buffers["direct_view"].release()
    buffers["ordinary"].close()


def _sample_arm(torch, path: Path, arm: str, buffers, stream, nocache: bool):
    started = time.perf_counter_ns()
    read_started = started
    if arm == "a_current":
        preadv_exact(
            path, buffers["ordinary"].view, EXPERT_SPAN, nocache=nocache
        )
        h2d_source = buffers["pinned_stage"]
    elif arm == "b_direct":
        preadv_exact(
            path, buffers["direct_view"], EXPERT_SPAN, nocache=nocache
        )
        h2d_source = buffers["pinned_direct"]
    else:
        raise ValueError(f"unknown arm {arm}")
    read_finished = time.perf_counter_ns()

    pack_started = read_finished
    if arm == "a_current":
        pack_segments(buffers["stage_array"], buffers["ordinary"].array)
    pack_finished = time.perf_counter_ns()

    event_start, event_end = buffers["events"][arm]
    event_start.record(stream)
    buffers["device_target"].copy_(h2d_source, non_blocking=True)
    event_end.record(stream)
    event_end.synchronize()
    finished = time.perf_counter_ns()
    return {
        "arm": arm,
        "path": str(path),
        "read_us": (read_finished - read_started) / 1000.0,
        "pack_us": (pack_finished - pack_started) / 1000.0,
        "h2d_us": float(event_start.elapsed_time(event_end)) * 1000.0,
        "e2e_us": (finished - started) / 1000.0,
    }


def _correctness_gate(
    torch,
    path: Path,
    arm: str,
    expected_sha256: str,
    buffers,
    stream,
    nocache: bool,
) -> dict[str, object]:
    _sample_arm(torch, path, arm, buffers, stream, nocache)
    source = (
        buffers["stage_array"]
        if arm == "a_current"
        else buffers["direct_array"]
    )
    source_sha = sha256_buffer(source)
    buffers["roundtrip"].copy_(buffers["device_target"])
    stream.synchronize()
    roundtrip_array = buffers["roundtrip"].numpy()
    roundtrip_sha = sha256_buffer(roundtrip_array)
    source_equal = bool(torch.equal(
        torch.from_numpy(source), buffers["roundtrip"]
    ))
    passed = (
        source_sha == expected_sha256
        and roundtrip_sha == expected_sha256
        and source_equal
    )
    result = {
        "arm": arm,
        "path": str(path),
        "expected_sha256": expected_sha256,
        "host_source_sha256": source_sha,
        "device_roundtrip_sha256": roundtrip_sha,
        "device_roundtrip_bitwise_equal": source_equal,
        "passed": passed,
    }
    if not passed:
        raise BenchmarkError(
            f"byte gate failed for {arm} and {path.name}: {result}"
        )
    return result


def _summarize_samples(samples: Sequence[dict[str, object]]):
    output = {}
    for arm in ABBA[:2]:
        arm_samples = [sample for sample in samples if sample["arm"] == arm]
        output[arm] = {
            "samples": arm_samples,
            "stats": {
                field: summarize_us(sample[field] for sample in arm_samples)
                for field in ("read_us", "pack_us", "h2d_us", "e2e_us")
            },
        }
    comparisons = {
        field: compare_stats(
            output["a_current"]["stats"][field],
            output["b_direct"]["stats"][field],
        )
        for field in ("read_us", "h2d_us", "e2e_us")
    }
    comparisons["current_pack_median_us_eliminated"] = output[
        "a_current"
    ]["stats"]["pack_us"]["median_us"]
    paired = {
        field: paired_round_comparison(samples, field)
        for field in ("read_us", "h2d_us", "e2e_us")
    }
    return output, comparisons, paired


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experts-dir", type=Path, default=root / "k3-experts",
        help="directory containing complete L*-E*.bin spans",
    )
    parser.add_argument("--expert-count", type=positive_int, default=1)
    parser.add_argument("--device", type=nonnegative_int, default=0)
    parser.add_argument("--warmup-rounds", type=nonnegative_int, default=2)
    parser.add_argument("--rounds", type=positive_int, default=10)
    parser.add_argument(
        "--memory-limit-mib", type=positive_int, default=256,
        help="reject projected live storage above this bound",
    )
    parser.add_argument(
        "--nocache", action="store_true",
        help="request Linux POSIX_FADV_DONTNEED after every completed pread",
    )
    parser.add_argument(
        "--output", type=Path,
        help="optional new JSON file; existing files are never overwritten",
    )
    return parser


def validate_arguments(args) -> dict[str, int]:
    validate_layout()
    return enforce_memory_budget(args.memory_limit_mib * MIB)


def run(args) -> dict[str, object]:
    # Protection precedes model-path scans, Torch import, CUDA initialization,
    # pinned allocation, and every expert read.
    protection = protection_snapshot()
    require_clear_protection(protection)
    projection = validate_arguments(args)
    paths = select_expert_files(args.experts_dir, args.expert_count)
    file_records = [
        {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in paths
    ]
    expected = {Path(item["path"]): item["sha256"] for item in file_records}

    # Runtime dependencies stay below the protection gate so a refused run
    # cannot initialize CUDA or reserve pinned memory.
    protection_recheck = protection_snapshot()
    require_clear_protection(protection_recheck)
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        raise BenchmarkError("PyTorch reports no available CUDA device")
    if args.device >= torch.cuda.device_count():
        raise BenchmarkError(
            f"cuda:{args.device} unavailable; visible={torch.cuda.device_count()}"
        )
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    stream = torch.cuda.current_stream(device)
    memory_before = proc_memory_snapshot()
    available = memory_before.get("mem_available_bytes")
    if isinstance(available, int) and available <= projection["projected_combined_peak"]:
        raise BenchmarkError(
            "MemAvailable is not above projected benchmark storage"
        )
    free_device_before, total_device = torch.cuda.mem_get_info(args.device)
    if free_device_before <= EXPERT_SPAN + (64 * MIB):
        raise BenchmarkError("CUDA free memory leaves no safe benchmark margin")

    torch.cuda.reset_peak_memory_stats(device)
    buffers = _allocate_buffers(torch, np, device)
    try:
        precheck = [
            _correctness_gate(
                torch, path, arm, expected[path], buffers, stream, args.nocache
            )
            for path in paths
            for arm in ABBA[:2]
        ]

        if args.warmup_rounds:
            for _round, arm, path in abba_schedule(args.warmup_rounds, paths):
                _sample_arm(torch, path, arm, buffers, stream, args.nocache)

        samples = [
            {
                "round": round_index,
                **_sample_arm(
                    torch, path, arm, buffers, stream, args.nocache
                ),
            }
            for round_index, arm, path in abba_schedule(args.rounds, paths)
        ]

        postcheck = [
            _correctness_gate(
                torch, path, arm, expected[path], buffers, stream, args.nocache
            )
            for path in reversed(paths)
            for arm in reversed(ABBA[:2])
        ]
        arms, comparisons, paired = _summarize_samples(samples)
        properties = torch.cuda.get_device_properties(device)
        free_device_after, _ = torch.cuda.mem_get_info(args.device)
        memory_after = proc_memory_snapshot()
        return {
            "schema": SCHEMA,
            "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "pid": os.getpid(),
            "protection": {
                "initial": protection,
                "before_cuda": protection_recheck,
            },
            "arguments": {
                "experts_dir": str(args.experts_dir.expanduser()),
                "expert_count": args.expert_count,
                "device": args.device,
                "warmup_rounds": args.warmup_rounds,
                "rounds": args.rounds,
                "order": list(ABBA),
                "nocache": args.nocache,
                "read_regime": (
                    "posix_fadvise_dontneed_requested"
                    if args.nocache
                    else "buffered_hot_after_byte_gate"
                ),
                "memory_limit_bytes": args.memory_limit_mib * MIB,
            },
            "layout": {
                "expert_span": EXPERT_SPAN,
                "segments": [
                    {"name": name, "offset": offset, "nbytes": nbytes}
                    for name, offset, nbytes in LAYOUT
                ],
            },
            "files": file_records,
            "device": {
                "index": args.device,
                "name": torch.cuda.get_device_name(device),
                "capability": list(torch.cuda.get_device_capability(device)),
                "total_memory_bytes": int(properties.total_memory),
                "torch_version": torch.__version__,
                "torch_cuda_version": torch.version.cuda,
            },
            "memory": {
                "projection": projection,
                "proc_before": memory_before,
                "proc_after": memory_after,
                "cuda_free_before_bytes": int(free_device_before),
                "cuda_free_after_bytes": int(free_device_after),
                "cuda_total_bytes": int(total_device),
                "cuda_peak_allocated_bytes": int(
                    torch.cuda.max_memory_allocated(device)
                ),
                "cuda_peak_reserved_bytes": int(
                    torch.cuda.max_memory_reserved(device)
                ),
                "process_max_rss_kib": int(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                ),
            },
            "correctness": {
                "precheck": precheck,
                "postcheck": postcheck,
                "all_passed": all(
                    item["passed"] for item in precheck + postcheck
                ),
            },
            "arms": arms,
            "comparison": comparisons,
            "paired_comparison": paired,
            "summary": {
                "samples_per_arm": 2 * args.rounds,
                "direct_e2e_speedup_vs_current": comparisons["e2e_us"][
                    "direct_speedup_vs_current"
                ],
                "direct_h2d_speedup_vs_current": comparisons["h2d_us"][
                    "direct_speedup_vs_current"
                ],
                "current_pack_median_us_eliminated": comparisons[
                    "current_pack_median_us_eliminated"
                ],
                "paired_median_direct_e2e_speedup": paired["e2e_us"][
                    "direct_speedup_vs_current"
                ]["median"],
                "paired_median_direct_e2e_latency_reduction_percent": paired[
                    "e2e_us"
                ]["direct_latency_reduction_percent"]["median"],
                "all_byte_gates_passed": True,
            },
        }
    finally:
        stream.synchronize()
        _close_buffers(buffers)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        result = run(args)
    except (BenchmarkError, OSError, ValueError) as exc:
        parser.error(str(exc))
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        output = args.output.expanduser()
        with output.open("x", encoding="utf-8") as destination:
            destination.write(encoded)
            destination.flush()
            os.fsync(destination.fileno())
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
