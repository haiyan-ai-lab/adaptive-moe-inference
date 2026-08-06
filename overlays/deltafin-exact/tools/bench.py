#!/usr/bin/env python3
"""Auditable, interleaved end-to-end benchmark for Deltafin.

Every invocation creates a new result directory containing:

  campaign.json              immutable inputs and machine/repository state
  runs.jsonl                 one self-contained record per attempted run
  summary.json               aggregate statistics and correctness verdict
  run-NNN-<config>/
      stdout.log             complete child stdout
      stderr.log             complete child stderr
      events.jsonl           nanosecond events emitted by kimi_run.py
      result.json             parsed result, command, environment, and verdict

The first successful run of the first config is the exact-output oracle unless
--expect-token-ids and/or --expect-text is supplied. Configs are interleaved
(A B A B ...) so drift affects them similarly. A non-zero child exit, timeout,
missing structured result, or output mismatch makes the campaign exit non-zero.

Examples:

    python tools/bench.py
    python tools/bench.py --configs "" "K3_PILOT=0" --names default no-pilot
    python tools/bench.py --reps 5 --tokens 6 --output-dir bench-results/pilot
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import functools
import json
import math
import os
import pathlib
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping

import apple_silicon
import runtime_io_telemetry


ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_PYTHON = ROOT / "venv/bin/python"
DEFAULT_RUNNER = ROOT / "tools/kimi_run.py"
SCHEMA = "deltafin.benchmark.v1"
EVENT_SCHEMA = "deltafin.run_event.v1"
CUDA_MOE_EXPERT_SPAN = 17_547_264
KIMI_K3_LM_HEAD_SHAPE = (163_840, 7_168)
CUDA_MOE_COUNTER_FIELDS = (
    "hits",
    "misses",
    "uploads",
    "evictions",
    "admission_rejections",
    "calls",
    "routes",
    "t1_fast_calls",
    "generic_calls",
    "direct_uploads",
    "direct_upload_bytes",
    "direct_fallbacks",
    "direct_releases",
    "direct_release_failures",
    "direct_errors",
)
CUDA_MOE_OPTIONAL_COUNTER_FIELDS = (
    "t1_record_once_calls",
    "t1_scratch_calls",
    "grouped_calls",
    "grouped_hits",
    "grouped_misses",
    "grouped_groups",
    "grouped_experts",
    "grouped_hits_first",
    "grouped_failclosed",
    "grouped_plan_mismatches",
    "grouped_slot_mismatches",
)
PERF_ENV_PREFIXES = (
    "K3_",
    "PYTORCH_",
    "OMP_",
    "MKL_",
    "VECLIB_",
    "METAL_",
    "MLX_",
)
DARWIN_SYSCTL_KEYS = (
    "hw.model",
    "hw.memsize",
    "hw.ncpu",
    "hw.physicalcpu",
    "hw.physicalcpu_max",
    "hw.logicalcpu",
    "hw.logicalcpu_max",
    "hw.packages",
    "hw.cpufamily",
    "hw.cputype",
    "hw.cpusubtype",
    "hw.cachelinesize",
    "hw.l1icachesize",
    "hw.l1dcachesize",
    "hw.l2cachesize",
    "hw.l3cachesize",
    "hw.perflevel0.name",
    "hw.perflevel0.physicalcpu",
    "hw.perflevel0.logicalcpu",
    "hw.perflevel0.l1icachesize",
    "hw.perflevel0.l1dcachesize",
    "hw.perflevel0.l2cachesize",
    "hw.perflevel1.name",
    "hw.perflevel1.physicalcpu",
    "hw.perflevel1.logicalcpu",
    "hw.perflevel1.l1icachesize",
    "hw.perflevel1.l1dcachesize",
    "hw.perflevel1.l2cachesize",
    "hw.optional.arm64",
    "hw.optional.neon",
    "hw.optional.armv8_1_atomics",
    "hw.optional.armv8_2_fhm",
    "hw.optional.arm.FEAT_DotProd",
    "hw.optional.arm.FEAT_FP16",
    "hw.optional.arm.FEAT_BF16",
    "hw.optional.arm.FEAT_I8MM",
    "hw.optional.arm.FEAT_SME",
    "hw.optional.arm.FEAT_SME2",
)
TORCH_PROBE_CODE = r"""
import importlib.metadata
import json
import sys

out = {"probe_python": sys.executable}
try:
    out["installed_version"] = importlib.metadata.version("torch")
except importlib.metadata.PackageNotFoundError:
    out["installed"] = False
else:
    out["installed"] = True

try:
    import torch
except Exception as exc:
    out["import_error"] = f"{type(exc).__name__}: {exc}"
else:
    out["version"] = torch.__version__
    out["debug_build"] = bool(getattr(torch.version, "debug", False))
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    mps_state = {
        "backend_present": mps is not None,
        "is_built": bool(mps.is_built()) if mps is not None else False,
        "is_available": bool(mps.is_available()) if mps is not None else False,
    }
    dispatch_probe = getattr(
        getattr(torch, "_C", None),
        "_dispatch_has_kernel_for_dispatch_key",
        None,
    )
    if dispatch_probe is not None:
        try:
            mps_state["weight_int8pack_mm_has_mps_kernel"] = bool(
                dispatch_probe("aten::_weight_int8pack_mm", "MPS")
            )
        except Exception:
            pass
    out["mps"] = mps_state

print(json.dumps(out, sort_keys=True))
"""

DISPLAY_PROFILE_FIELDS = (
    "_name",
    "sppci_model",
    "sppci_device_type",
    "sppci_bus",
    "sppci_cores",
    "spdisplays_metal",
    "spdisplays_vram",
    "spdisplays_vram_shared",
)
NVME_CONTROLLER_FIELDS = (
    "_name",
    "spnvme_link_speed",
    "spnvme_link_width",
)
NVME_DEVICE_FIELDS = (
    "_name",
    "device_model",
    "device_revision",
    "detachable_drive",
    "spnvme_link_speed",
    "spnvme_link_width",
    "spnvme_trim_support",
)
STORAGE_PROFILE_FIELDS = (
    "_name",
    "bsd_name",
    "file_system",
    "free_space_in_bytes",
    "mount_point",
    "size_in_bytes",
    "writable",
)
PHYSICAL_DRIVE_FIELDS = (
    "device_name",
    "is_internal_disk",
    "medium_type",
    "partition_map_type",
    "protocol",
    "smart_status",
)

# Compatibility parser for old logs and alternate runners. The in-tree runner
# emits events.jsonl, which is authoritative whenever it is present.
LEGACY_TOKEN_RE = re.compile(
    r"\[token\s+(\d+):\s+([0-9]+(?:\.[0-9]+)?)s(?:[^\]]*)\]"
)
LEGACY_PREFILL_RE = re.compile(
    r"\[prefill done in\s+([0-9]+(?:\.[0-9]+)?)s\]"
)
LEGACY_TOTAL_RE = re.compile(r"\btotal\s+([0-9]+(?:\.[0-9]+)?)s\s+\|")
LEGACY_IDS_RE = re.compile(r"^token ids:\s*(\[.*\])\s*$", re.MULTILINE)
LEGACY_COMPLETION_RE = re.compile(r"^completion:\s?(.*)$", re.MULTILINE)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="microseconds")


def write_json(path: pathlib.Path, value: Any) -> None:
    """Write deterministic, human-readable JSON and fsync it."""
    text = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    with path.open("x", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


def _linux_meminfo_bytes() -> dict[str, int]:
    """Return page-cache-relevant Linux counters without importing Torch."""
    wanted = {"MemFree", "MemAvailable", "Cached", "SReclaimable", "Shmem"}
    values: dict[str, int] = {}
    if platform.system() != "Linux":
        return values
    try:
        lines = pathlib.Path("/proc/meminfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        return values
    for line in lines:
        key, _, rest = line.partition(":")
        if key not in wanted:
            continue
        fields = rest.split()
        if fields:
            values[key] = int(fields[0]) * 1024
    return values


def evict_flat_file_cache(directory: pathlib.Path) -> dict[str, Any]:
    """Evict clean cached pages for direct child files using POSIX fadvise.

    No recursion and no content changes: this isolates benchmark cells without
    using the global drop_caches interface.
    """
    advise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if platform.system() != "Linux" or advise is None or dontneed is None:
        raise RuntimeError("flat file-cache eviction requires Linux posix_fadvise")
    root = directory.expanduser()
    if not root.is_absolute():
        root = ROOT / root
    root = root.resolve(strict=True)
    forbidden = {pathlib.Path("/"), pathlib.Path.home().resolve(), ROOT.resolve()}
    if root in forbidden or not root.is_dir():
        raise ValueError(f"unsafe flat file-cache eviction directory: {root}")

    before = _linux_meminfo_bytes()
    started_ns = time.perf_counter_ns()
    files = bytes_declared = errors = 0
    first_error = None
    for entry in os.scandir(root):
        try:
            if not entry.is_file(follow_symlinks=False):
                continue
            size = entry.stat(follow_symlinks=False).st_size
            fd = os.open(entry.path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
            try:
                advise(fd, 0, 0, dontneed)
            finally:
                os.close(fd)
            files += 1
            bytes_declared += int(size)
        except OSError as exc:
            errors += 1
            if first_error is None:
                first_error = f"{type(exc).__name__}: {exc}"
    ended_ns = time.perf_counter_ns()
    after = _linux_meminfo_bytes()
    report = {
        "schema": "deltafin.file_cache_eviction.v1",
        "directory": str(root),
        "files": files,
        "bytes_declared": bytes_declared,
        "errors": errors,
        "first_error": first_error,
        "elapsed_ns": ended_ns - started_ns,
        "meminfo_before": before,
        "meminfo_after": after,
        "meminfo_delta": {
            key: after[key] - before[key]
            for key in before.keys() & after.keys()
        },
    }
    if errors:
        raise RuntimeError(
            f"file-cache eviction failed for {errors} files under {root}: "
            f"{first_error}"
        )
    return report


def append_jsonl(path: pathlib.Path, value: Any) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def command_output(argv: list[str], timeout: float = 3.0) -> str | None:
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return None
    if proc.returncode != 0:
        return None
    text = proc.stdout.strip()
    return text if text else None


def command_json(argv: list[str], timeout: float = 3.0) -> Any | None:
    text = command_output(argv, timeout=timeout)
    if text is None:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # A dependency may print a warning before its single-line JSON result.
        for line in reversed(text.splitlines()):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


def selected_fields(value: Any, fields: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    return {key: value[key] for key in fields if key in value}


@functools.lru_cache(maxsize=1)
def macos_version_state() -> dict[str, str]:
    out = {}
    for field, flag in (
        ("product_name", "-productName"),
        ("product_version", "-productVersion"),
        ("build_version", "-buildVersion"),
    ):
        value = command_output(["sw_vers", flag])
        if value is not None:
            out[field] = value
    return out


@functools.lru_cache(maxsize=1)
def darwin_sysctl_state() -> dict[str, str]:
    """Read the allowlisted sysctls in one bounded process."""
    try:
        proc = subprocess.run(
            ["sysctl", *DARWIN_SYSCTL_KEYS],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=3.0,
            check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return {}
    allowed = set(DARWIN_SYSCTL_KEYS)
    out = {}
    for line in proc.stdout.splitlines():
        key, separator, value = line.partition(": ")
        if separator and key in allowed and value:
            out[key] = value
    return out


@functools.lru_cache(maxsize=1)
def system_profiler_state() -> dict[str, Any]:
    """Return bounded hardware facts, excluding serial numbers and raw profiles."""
    raw = command_json(
        [
            "system_profiler",
            "SPDisplaysDataType",
            "SPNVMeDataType",
            "SPStorageDataType",
            "-json",
            "-detailLevel",
            "mini",
        ],
        timeout=8.0,
    )
    if not isinstance(raw, dict):
        return {}

    out: dict[str, Any] = {}
    displays = raw.get("SPDisplaysDataType")
    if isinstance(displays, list):
        out["displays"] = [
            selected_fields(item, DISPLAY_PROFILE_FIELDS)
            for item in displays
            if isinstance(item, dict)
        ]

    controllers = raw.get("SPNVMeDataType")
    if isinstance(controllers, list):
        nvme = []
        for controller in controllers:
            if not isinstance(controller, dict):
                continue
            item = selected_fields(controller, NVME_CONTROLLER_FIELDS)
            devices = controller.get("_items")
            if isinstance(devices, list):
                item["devices"] = [
                    selected_fields(device, NVME_DEVICE_FIELDS)
                    for device in devices
                    if isinstance(device, dict)
                ]
            nvme.append(item)
        out["nvme_controllers"] = nvme

    volumes = raw.get("SPStorageDataType")
    if isinstance(volumes, list):
        storage = []
        for volume in volumes:
            if not isinstance(volume, dict):
                continue
            item = selected_fields(volume, STORAGE_PROFILE_FIELDS)
            physical = selected_fields(
                volume.get("physical_drive"), PHYSICAL_DRIVE_FIELDS
            )
            if physical:
                item["physical_drive"] = physical
            storage.append(item)
        out["storage"] = storage
    return out


@functools.lru_cache(maxsize=4)
def torch_state(python_executable: str) -> dict[str, Any]:
    """Probe Torch out of process so the benchmark parent never initializes MPS."""
    value = command_json(
        [python_executable, "-B", "-c", TORCH_PROBE_CODE],
        timeout=15.0,
    )
    return value if isinstance(value, dict) else {}


def git_state() -> dict[str, Any]:
    state: dict[str, Any] = {}
    rev = command_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    if rev:
        state["commit"] = rev.splitlines()[0]
    branch = command_output(
        ["git", "-C", str(ROOT), "branch", "--show-current"]
    )
    if branch is not None:
        state["branch"] = branch
    status = command_output(
        ["git", "-C", str(ROOT), "status", "--short", "--untracked-files=normal"],
        timeout=10.0,
    )
    state["dirty"] = bool(status)
    if status:
        state["status_short"] = status.splitlines()
    return state


def lightweight_state(path: pathlib.Path = ROOT) -> dict[str, Any]:
    disk = shutil.disk_usage(path)
    out: dict[str, Any] = {
        "captured_at_utc": utc_now(),
        "time_ns": time.time_ns(),
        "cpu_count_logical": os.cpu_count(),
        "disk": {
            "path": str(path),
            "total_bytes": disk.total,
            "used_bytes": disk.used,
            "free_bytes": disk.free,
        },
    }
    try:
        out["load_average_1m_5m_15m"] = list(os.getloadavg())
    except OSError:
        pass
    # Per-run VM counters are cheap enough to sample around every child and
    # make memory experiments auditable.  In particular, a faster cache arm
    # must not be allowed to hide compressor or swap traffic between the
    # campaign-wide snapshots.
    if platform.system() == "Darwin":
        vm = command_output(["vm_stat"])
        if vm:
            out["vm_stat"] = vm
    elif platform.system() == "Linux":
        linux = runtime_io_telemetry.snapshot()
        out["linux_process_memory"] = linux.get("process_memory")
        out["linux_system_memory"] = linux.get("system_memory")
    return out


def system_state(
    torch_python: pathlib.Path | str | None = None,
) -> dict[str, Any]:
    state = lightweight_state()
    probe_python = str(torch_python) if torch_python is not None else sys.executable
    state.update(
        {
            "platform": platform.platform(),
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python": {
                "executable": sys.executable,
                "version": platform.python_version(),
            },
            "repository": git_state(),
            "apple_silicon": apple_silicon.snapshot().to_dict(),
        }
    )
    torch = torch_state(probe_python)
    if torch:
        state["torch"] = torch
    if platform.system() == "Darwin":
        state["sysctl"] = darwin_sysctl_state()
        macos = macos_version_state()
        if macos:
            state["macos"] = macos
        profiler = system_profiler_state()
        if profiler:
            state["system_profiler"] = profiler
        pmset = command_output(["pmset", "-g", "custom"])
        if pmset:
            state["pmset_custom"] = pmset
        vm = command_output(["vm_stat"])
        if vm:
            state["vm_stat"] = vm
    return state


def parse_env_delta(spec: str) -> dict[str, str]:
    """Parse shell-like KEY=VALUE words without invoking a shell."""
    delta: dict[str, str] = {}
    for word in shlex.split(spec):
        if "=" not in word:
            raise ValueError(
                f"invalid config word {word!r}; every word must be KEY=VALUE"
            )
        key, value = word.split("=", 1)
        if not key or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f"invalid environment variable name {key!r}")
        delta[key] = value
    return delta


def relevant_env(env: dict[str, str]) -> dict[str, str]:
    """Record performance controls, never the process's unrelated secrets."""
    return {
        key: value
        for key, value in sorted(env.items())
        if key.startswith(PERF_ENV_PREFIXES)
    }


def slug(text: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-")
    return (value or "config")[:64]


def normalize_timeout_output(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def read_events(path: pathlib.Path) -> tuple[list[dict[str, Any]], list[str]]:
    events: list[dict[str, Any]] = []
    errors: list[str] = []
    if not path.exists():
        return events, ["events.jsonl was not created"]
    with path.open(encoding="utf-8", errors="replace") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"events.jsonl:{line_number}: {exc}")
                continue
            if not isinstance(event, dict):
                errors.append(
                    f"events.jsonl:{line_number}: event is not a JSON object"
                )
                continue
            if event.get("schema") != EVENT_SCHEMA:
                errors.append(
                    f"events.jsonl:{line_number}: unexpected schema "
                    f"{event.get('schema')!r}"
                )
            events.append(event)
    return events, errors


def parse_structured_events(
    events: list[dict[str, Any]], warmup_steps: int
) -> dict[str, Any]:
    starts = [e for e in events if e.get("event") == "run_start"]
    prefills = [e for e in events if e.get("event") == "prefill_done"]
    steps = [e for e in events if e.get("event") == "decode_step"]
    ends = [e for e in events if e.get("event") == "run_end"]
    errors: list[str] = []
    if len(starts) != 1:
        errors.append(f"expected one run_start event, found {len(starts)}")
    if len(prefills) != 1:
        errors.append(f"expected one prefill_done event, found {len(prefills)}")
    if len(ends) != 1:
        errors.append(f"expected one run_end event, found {len(ends)}")

    for i, step in enumerate(steps, 1):
        if not isinstance(step.get("duration_ns"), int) or step["duration_ns"] < 0:
            errors.append(f"decode_step {i} has invalid duration_ns")
        if not isinstance(step.get("emitted_token_ids"), list):
            errors.append(f"decode_step {i} has no emitted_token_ids list")

    end = ends[-1] if ends else {}
    prefill = prefills[-1] if prefills else {}
    all_decode_ns = sum(
        e.get("duration_ns", 0)
        for e in steps
        if isinstance(e.get("duration_ns"), int)
    )
    all_decode_tokens = sum(
        len(e.get("emitted_token_ids", []))
        for e in steps
        if isinstance(e.get("emitted_token_ids"), list)
    )
    steady = steps[warmup_steps:]
    steady_ns = sum(
        e.get("duration_ns", 0)
        for e in steady
        if isinstance(e.get("duration_ns"), int)
    )
    steady_tokens = sum(
        len(e.get("emitted_token_ids", []))
        for e in steady
        if isinstance(e.get("emitted_token_ids"), list)
    )
    prefill_cuda_moe = prefill.get("cuda_moe")
    decode_end_cuda_moe = steps[-1].get("cuda_moe") if steps else None
    if warmup_steps > 0 and steps:
        warmup_end_index = min(warmup_steps, len(steps)) - 1
        steady_start_cuda_moe = steps[warmup_end_index].get("cuda_moe")
    else:
        steady_start_cuda_moe = prefill_cuda_moe
    cuda_moe_decode_delta = cuda_moe_counter_delta(
        prefill_cuda_moe, decode_end_cuda_moe
    )
    cuda_moe_steady_delta = cuda_moe_counter_delta(
        steady_start_cuda_moe, decode_end_cuda_moe
    )
    steady_uploads = (
        cuda_moe_steady_delta.get("uploads")
        if isinstance(cuda_moe_steady_delta, dict) else None
    )
    start_runtime_io = starts[-1].get("runtime_io") if starts else None
    prefill_runtime_io = prefill.get("runtime_io")
    decode_end_runtime_io = (
        steps[-1].get("runtime_io") if steps else prefill_runtime_io
    )
    run_end_runtime_io = end.get("runtime_io")
    if warmup_steps > 0 and steps:
        steady_start_runtime_io = steps[
            min(warmup_steps, len(steps)) - 1
        ].get("runtime_io")
    else:
        steady_start_runtime_io = prefill_runtime_io
    runtime_io_run_delta = runtime_io_delta(
        start_runtime_io, run_end_runtime_io
    )
    runtime_io_prefill_delta = runtime_io_delta(
        start_runtime_io, prefill_runtime_io
    )
    runtime_io_decode_delta = runtime_io_delta(
        prefill_runtime_io, decode_end_runtime_io
    )
    runtime_io_steady_delta = runtime_io_delta(
        steady_start_runtime_io, decode_end_runtime_io
    )
    steady_read_bytes = runtime_io_counter(
        runtime_io_steady_delta, "read_bytes"
    )
    steady_rchar = runtime_io_counter(runtime_io_steady_delta, "rchar")
    decode_end_process_memory = (
        decode_end_runtime_io.get("process_memory", {}).get("values", {})
        if isinstance(decode_end_runtime_io, dict) else {}
    )
    decode_end_system_memory = (
        decode_end_runtime_io.get("system_memory", {}).get("values", {})
        if isinstance(decode_end_runtime_io, dict) else {}
    )
    runtime_io_snapshots = [
        value for value in (
            start_runtime_io,
            prefill_runtime_io,
            *(step.get("runtime_io") for step in steps),
            run_end_runtime_io,
        ) if isinstance(value, dict)
    ]
    observed_process_swap = [
        value.get("process_memory", {}).get("values", {}).get(
            "vm_swap_bytes"
        )
        for value in runtime_io_snapshots
    ]
    observed_process_swap = [
        value for value in observed_process_swap if type(value) is int
    ]
    observed_system_mem_available = [
        value.get("system_memory", {}).get("values", {}).get(
            "mem_available_bytes"
        )
        for value in runtime_io_snapshots
    ]
    observed_system_mem_available = [
        value for value in observed_system_mem_available
        if type(value) is int
    ]
    observed_system_swap_free = [
        value.get("system_memory", {}).get("values", {}).get(
            "swap_free_bytes"
        )
        for value in runtime_io_snapshots
    ]
    observed_system_swap_free = [
        value for value in observed_system_swap_free if type(value) is int
    ]

    return {
        "source": "structured_events",
        "parse_errors": errors,
        "runner_config": starts[-1].get("config") if starts else None,
        "runner_runtime": end.get("runtime"),
        "phase_seconds": end.get("phase_seconds"),
        "input_token_ids": starts[-1].get("input_token_ids") if starts else None,
        "prefill_ns": prefill.get("duration_ns"),
        "prefill_s": ns_to_s(prefill.get("duration_ns")),
        "decode_steps": steps,
        "decode_step_count": len(steps),
        "decode_ns": all_decode_ns,
        "decode_emitted_tokens": all_decode_tokens,
        "decode_tps": rate(all_decode_tokens, all_decode_ns),
        "steady_warmup_steps_dropped": min(warmup_steps, len(steps)),
        "steady_decode_ns": steady_ns,
        "steady_decode_tokens": steady_tokens,
        "steady_tps": rate(steady_tokens, steady_ns),
        "steady_s_per_token": reciprocal(rate(steady_tokens, steady_ns)),
        "cuda_moe_prefill": prefill_cuda_moe,
        "cuda_moe_decode_end": decode_end_cuda_moe,
        "cuda_moe_decode_delta": cuda_moe_decode_delta,
        "cuda_moe_steady_delta": cuda_moe_steady_delta,
        "cuda_moe_steady_hit_rate": cuda_moe_hit_rate(
            cuda_moe_steady_delta
        ),
        "cuda_moe_steady_upload_bytes": (
            steady_uploads * CUDA_MOE_EXPERT_SPAN
            if type(steady_uploads) is int else None
        ),
        "runtime_io_start": start_runtime_io,
        "runtime_io_prefill_end": prefill_runtime_io,
        "runtime_io_decode_end": decode_end_runtime_io,
        "runtime_io_run_end": run_end_runtime_io,
        "runtime_io_process_lifetime_delta": (
            end.get("runtime_io_deltas", {}).get("process_lifetime")
            if isinstance(end.get("runtime_io_deltas"), dict) else None
        ),
        "runtime_io_run_delta": runtime_io_run_delta,
        "runtime_io_prefill_delta": runtime_io_prefill_delta,
        "runtime_io_decode_delta": runtime_io_decode_delta,
        "runtime_io_steady_delta": runtime_io_steady_delta,
        "steady_physical_read_bytes_approx": steady_read_bytes,
        "steady_physical_read_bytes_approx_per_token": per_token(
            steady_read_bytes, steady_tokens
        ),
        "steady_logical_rchar": steady_rchar,
        "steady_logical_rchar_per_token": per_token(
            steady_rchar, steady_tokens
        ),
        "process_vm_hwm_bytes": decode_end_process_memory.get(
            "vm_hwm_bytes"
        ),
        "process_vm_rss_bytes": decode_end_process_memory.get(
            "vm_rss_bytes"
        ),
        "process_vm_swap_bytes": decode_end_process_memory.get(
            "vm_swap_bytes"
        ),
        "process_vm_swap_peak_observed_bytes": (
            max(observed_process_swap) if observed_process_swap else None
        ),
        "system_mem_available_bytes": decode_end_system_memory.get(
            "mem_available_bytes"
        ),
        "system_mem_available_min_observed_bytes": (
            min(observed_system_mem_available)
            if observed_system_mem_available else None
        ),
        "system_swap_free_bytes": decode_end_system_memory.get(
            "swap_free_bytes"
        ),
        "system_swap_free_min_observed_bytes": (
            min(observed_system_swap_free)
            if observed_system_swap_free else None
        ),
        "emitted_token_ids": end.get("emitted_token_ids"),
        "completion_token_ids": end.get("completion_token_ids"),
        "completion_text": end.get("completion_text"),
        "runner_status": end.get("status"),
        "inference_ns": end.get("duration_ns"),
        "inference_s": ns_to_s(end.get("duration_ns")),
    }


def parse_legacy_stdout(stdout: str, warmup_steps: int) -> dict[str, Any]:
    """Best-effort parser for logs produced before structured events existed."""
    token_seconds = [float(m.group(2)) for m in LEGACY_TOKEN_RE.finditer(stdout)]
    steady = token_seconds[warmup_steps:]
    prefill_match = LEGACY_PREFILL_RE.search(stdout)
    total_match = LEGACY_TOTAL_RE.search(stdout)
    ids_match = LEGACY_IDS_RE.search(stdout)
    completion_match = LEGACY_COMPLETION_RE.search(stdout)
    ids = None
    errors = ["structured event stream unavailable; parsed legacy stdout"]
    if ids_match:
        try:
            candidate = ast.literal_eval(ids_match.group(1))
            if isinstance(candidate, list) and all(
                isinstance(x, int) for x in candidate
            ):
                ids = candidate
            else:
                errors.append("legacy token ids were not a list of integers")
        except (SyntaxError, ValueError):
            errors.append("could not parse legacy token ids")
    else:
        errors.append("legacy stdout had no token ids")
    steady_s = sum(steady)
    return {
        "source": "legacy_stdout",
        "parse_errors": errors,
        "runner_config": None,
        "input_token_ids": None,
        "prefill_ns": seconds_to_ns(
            float(prefill_match.group(1)) if prefill_match else None
        ),
        "prefill_s": (
            float(prefill_match.group(1)) if prefill_match else None
        ),
        "decode_steps": [
            {"step": i + 1, "duration_ns": seconds_to_ns(seconds)}
            for i, seconds in enumerate(token_seconds)
        ],
        "decode_step_count": len(token_seconds),
        "decode_ns": seconds_to_ns(sum(token_seconds)),
        "decode_emitted_tokens": len(token_seconds),
        "decode_tps": (
            len(token_seconds) / sum(token_seconds)
            if token_seconds and sum(token_seconds) > 0
            else None
        ),
        "steady_warmup_steps_dropped": min(warmup_steps, len(token_seconds)),
        "steady_decode_ns": seconds_to_ns(steady_s),
        "steady_decode_tokens": len(steady),
        "steady_tps": len(steady) / steady_s if steady_s > 0 else None,
        "steady_s_per_token": (
            steady_s / len(steady) if steady and steady_s > 0 else None
        ),
        "emitted_token_ids": ids,
        "completion_token_ids": ids,
        "completion_text": completion_match.group(1) if completion_match else None,
        "runner_status": None,
        "inference_ns": seconds_to_ns(
            float(total_match.group(1)) if total_match else None
        ),
        "inference_s": float(total_match.group(1)) if total_match else None,
    }


def seconds_to_ns(value: float | None) -> int | None:
    return round(value * 1_000_000_000) if value is not None else None


def ns_to_s(value: Any) -> float | None:
    return value / 1_000_000_000 if isinstance(value, int) else None


def rate(count: int, duration_ns: int) -> float | None:
    if count <= 0 or duration_ns <= 0:
        return None
    return count * 1_000_000_000 / duration_ns


def reciprocal(value: float | None) -> float | None:
    return 1.0 / value if value is not None and value > 0 else None


def cuda_moe_counter_delta(
    start: Any, end: Any
) -> dict[str, int] | None:
    """Subtract two monotonic CUDA MoE status snapshots."""
    if not isinstance(start, dict) or not isinstance(end, dict):
        return None
    result: dict[str, int] = {}
    for field in CUDA_MOE_COUNTER_FIELDS:
        before = start.get(field)
        after = end.get(field)
        if type(before) is not int or type(after) is not int or after < before:
            return None
        result[field] = after - before
    # New counters remain optional so historical structured evidence stays
    # parseable. Fresh candidate runs expose both endpoints and therefore get
    # exact deltas for these fields too.
    for field in CUDA_MOE_OPTIONAL_COUNTER_FIELDS:
        before = start.get(field)
        after = end.get(field)
        if type(before) is int and type(after) is int and after >= before:
            result[field] = after - before
    return result


def cuda_moe_hit_rate(delta: Any) -> float | None:
    if not isinstance(delta, dict):
        return None
    hits = delta.get("hits")
    misses = delta.get("misses")
    if type(hits) is not int or type(misses) is not int:
        return None
    accesses = hits + misses
    return hits / accesses if accesses > 0 else None


def runtime_io_delta(start: Any, end: Any) -> dict[str, Any] | None:
    """Subtract two runner snapshots without fabricating missing counters."""
    if not isinstance(start, dict) or not isinstance(end, dict):
        return None
    result = runtime_io_telemetry.delta(start, end)
    return result if result.get("available") is True else None


def runtime_io_counter(delta: Any, field: str) -> int | None:
    """Return one process counter delta; rchar/read_bytes stay distinct."""
    if not isinstance(delta, dict):
        return None
    counter = (
        delta.get("process_io", {}).get("counters", {}).get(field)
    )
    if not isinstance(counter, dict) or counter.get("available") is not True:
        return None
    value = counter.get("delta")
    return value if type(value) is int else None


def per_token(value: int | float | None, tokens: int) -> float | None:
    if value is None or tokens <= 0:
        return None
    return float(value) / tokens


def numeric_stats(values: Iterable[float | int | None]) -> dict[str, Any] | None:
    xs = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    if not xs:
        return None
    med = statistics.median(xs)
    out: dict[str, Any] = {
        "count": len(xs),
        "median": med,
        "min": min(xs),
        "max": max(xs),
        "mean": statistics.fmean(xs),
        "mad": statistics.median(abs(x - med) for x in xs),
    }
    if len(xs) > 1:
        out["stdev"] = statistics.stdev(xs)
    return out


def parse_expected_ids(value: str | None) -> list[int] | None:
    if value is None:
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        parsed = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not isinstance(parsed, list) or not all(isinstance(x, int) for x in parsed):
        raise ValueError("--expect-token-ids must be JSON [1,2] or comma-separated")
    return parsed


def int8_head_oracle_error(
    deltas: list[dict[str, str]],
    expected_ids: list[int] | None,
    expected_text: str | None,
    *,
    base_environment: dict[str, str] | None = None,
) -> str | None:
    """Prevent an accelerated LM-head candidate from becoming its own oracle."""
    if expected_ids is not None or expected_text is not None:
        return None
    base = os.environ if base_environment is None else base_environment
    truthy = {"1", "true", "yes", "on", "enabled"}
    falsey = {"0", "false", "no", "off"}

    def effective(delta: dict[str, str]) -> str:
        return str(
            delta.get("K3_INT8_LM_HEAD", base.get("K3_INT8_LM_HEAD", "auto"))
        ).strip().lower()

    if not any(effective(delta) in truthy for delta in deltas):
        return None
    first_declared = str(
        deltas[0].get("K3_INT8_LM_HEAD", "")
    ).strip().lower()
    if first_declared not in falsey:
        return (
            "packed-int8 LM-head campaigns without --expect-token-ids or "
            "--expect-text require the first reference config to set "
            "K3_INT8_LM_HEAD=0 explicitly"
        )
    return None


def compare_output(
    parsed: dict[str, Any],
    expected_ids: list[int] | None,
    expected_text: str | None,
) -> tuple[bool | None, list[str]]:
    reasons: list[str] = []
    checks = 0
    if expected_ids is not None:
        checks += 1
        if parsed.get("completion_token_ids") != expected_ids:
            reasons.append(
                "completion token IDs differ: "
                f"expected {expected_ids!r}, got "
                f"{parsed.get('completion_token_ids')!r}"
            )
    if expected_text is not None:
        checks += 1
        if parsed.get("completion_text") != expected_text:
            reasons.append(
                "completion text differs: "
                f"expected {expected_text!r}, got "
                f"{parsed.get('completion_text')!r}"
            )
    return ((not reasons) if checks else None), reasons


def performance_contract_errors(
    environment_delta: dict[str, str],
    parsed: dict[str, Any],
) -> list[str]:
    """Reject requested accelerators that silently executed their fallback.

    Exact output alone is insufficient for an optimization benchmark: a safe
    fallback can emit the right sequence while measuring two copies of the
    control. Keep this validation beside the generic runner parser so every
    future accelerator campaign fails closed. The historical KDA environment
    name is retained for compatibility, but the optimized KDA unit now includes
    every eligible same-input first-stage projection, not only Q/K/V.
    """
    errors: list[str] = []
    runtime = parsed.get("runner_runtime")
    config = parsed.get("runner_config")
    cuda_status = None

    spec_mode = environment_delta.get("K3_SPEC")
    if spec_mode is not None:
        selected_spec_mode = spec_mode.strip().lower()
        enabled_spec_modes = {"1", "true", "yes", "on", "enabled"}
        disabled_spec_modes = {"0", "false", "no", "off", "disabled"}
        if selected_spec_mode not in enabled_spec_modes | disabled_spec_modes:
            errors.append("K3_SPEC must be an explicit boolean mode")
        elif selected_spec_mode in enabled_spec_modes:
            spec_status = (
                runtime.get("spec") if isinstance(runtime, dict) else None
            )
            if not isinstance(spec_status, dict):
                errors.append(
                    "K3_SPEC was explicitly requested but no runtime spec "
                    "status was captured"
                )
            else:
                audit_spec = environment_delta.get("K3_SPEC_AUDIT")
                if audit_spec is not None:
                    selected_audit = audit_spec.strip().lower()
                    if selected_audit not in (
                        enabled_spec_modes | disabled_spec_modes
                    ):
                        errors.append("K3_SPEC_AUDIT must be an explicit boolean mode")
                    elif spec_status.get("audit") is not (
                        selected_audit in enabled_spec_modes
                    ):
                        errors.append(
                            "spec runtime audit did not match K3_SPEC_AUDIT"
                        )

                depth_spec = environment_delta.get("K3_SPEC_DEPTH")
                if depth_spec is not None:
                    try:
                        expected_depth = int(depth_spec)
                    except ValueError:
                        errors.append("K3_SPEC_DEPTH must be a positive integer")
                    else:
                        if expected_depth <= 0:
                            errors.append(
                                "K3_SPEC_DEPTH must be a positive integer"
                            )
                        elif spec_status.get("depth") != expected_depth:
                            errors.append(
                                "spec runtime depth was "
                                f"{spec_status.get('depth')!r}, expected "
                                f"{expected_depth!r}"
                            )

                rollback_spec = environment_delta.get("K3_SPEC_ROLLBACK")
                if rollback_spec is not None and spec_status.get(
                    "rollback"
                ) != rollback_spec:
                    errors.append(
                        "spec runtime rollback was "
                        f"{spec_status.get('rollback')!r}, expected "
                        f"{rollback_spec!r}"
                    )

                stats = spec_status.get("stats")
                for contract_key, stats_key in (
                    ("K3_REQUIRE_SPEC_PASSES", "passes"),
                    ("K3_REQUIRE_SPEC_DRAFTED", "drafted"),
                    ("K3_REQUIRE_SPEC_ACCEPTED", "accepted"),
                    ("K3_REQUIRE_SPEC_FULL_ACCEPTS", "full_accepts"),
                ):
                    minimum_spec = environment_delta.get(contract_key)
                    if minimum_spec is None:
                        continue
                    try:
                        minimum = int(minimum_spec)
                    except ValueError:
                        errors.append(f"{contract_key} must be a positive integer")
                        continue
                    if minimum <= 0:
                        errors.append(f"{contract_key} must be a positive integer")
                        continue
                    actual = (
                        stats.get(stats_key)
                        if isinstance(stats, dict)
                        else None
                    )
                    if type(actual) is not int:
                        errors.append(
                            f"spec runtime stats.{stats_key} is unavailable"
                        )
                    elif actual < minimum:
                        errors.append(
                            f"spec runtime stats.{stats_key}={actual}, "
                            f"required >= {minimum}"
                        )

    full_moe_mode = environment_delta.get("K3_REQUIRE_EXACT_FULL_MOE")
    if full_moe_mode is not None:
        selected_full_moe_mode = full_moe_mode.strip()
        if selected_full_moe_mode not in {"0", "1"}:
            errors.append("K3_REQUIRE_EXACT_FULL_MOE must be 0 or 1")
        elif selected_full_moe_mode == "1":
            expected = {
                "base_moe_top_k": 16,
                "moe_top_k": 16,
                "num_routed_experts": 896,
                "num_shared_experts": 2,
                "approx": False,
            }
            for field, value in expected.items():
                actual = config.get(field) if isinstance(config, dict) else None
                if actual != value:
                    errors.append(
                        f"exact full-MoE runner config {field}={actual!r}, "
                        f"expected {value!r}"
                    )

    spine_stream_mode = environment_delta.get("K3_SPINE_STREAM_NOCACHE")
    spine_resident_spec = environment_delta.get("K3_SPINE_RESIDENT_GB")
    if spine_stream_mode is not None or spine_resident_spec is not None:
        if not isinstance(config, dict):
            errors.append("spine resident runner config is unavailable")
        else:
            if spine_stream_mode is not None:
                selected_stream_mode = spine_stream_mode.strip()
                if selected_stream_mode not in {"0", "1"}:
                    errors.append(
                        "K3_SPINE_STREAM_NOCACHE must be 0 or 1 in benchmark"
                    )
                elif config.get("spine_stream_nocache") != (
                    selected_stream_mode == "1"
                ):
                    errors.append(
                        "spine stream-nocache runtime did not match request"
                    )
            if spine_resident_spec is not None:
                try:
                    expected_resident_bytes = int(
                        float(spine_resident_spec) * 1e9
                    )
                except ValueError:
                    errors.append(
                        "K3_SPINE_RESIDENT_GB must be a non-negative number"
                    )
                else:
                    if expected_resident_bytes < 0:
                        errors.append(
                            "K3_SPINE_RESIDENT_GB must be non-negative"
                        )
                    requested = config.get("spine_resident_requested_bytes")
                    actual = config.get("spine_resident_bytes")
                    layers = config.get("spine_resident_layers")
                    if requested != expected_resident_bytes:
                        errors.append(
                            "spine resident requested bytes "
                            f"{requested!r}, expected {expected_resident_bytes}"
                        )
                    if type(actual) is not int or type(layers) is not int:
                        errors.append(
                            "spine resident bytes/layers telemetry unavailable"
                        )
                    elif expected_resident_bytes == 0:
                        if actual != 0 or layers != 0:
                            errors.append(
                                "zero spine resident request retained pages"
                            )
                    elif actual <= 0 or layers <= 0:
                        errors.append(
                            "positive spine resident request retained no layers"
                        )
                    elif actual > expected_resident_bytes:
                        errors.append(
                            "spine resident bytes exceeded requested budget"
                        )
            for contract_key, config_key, label in (
                (
                    "K3_REQUIRE_SPINE_RESIDENT_LAYERS",
                    "spine_resident_layers",
                    "layers",
                ),
                (
                    "K3_REQUIRE_SPINE_RESIDENT_BYTES",
                    "spine_resident_bytes",
                    "bytes",
                ),
            ):
                expected_spec = environment_delta.get(contract_key)
                if expected_spec is None:
                    continue
                try:
                    expected_value = int(expected_spec)
                except ValueError:
                    errors.append(f"{contract_key} must be an integer")
                    continue
                if expected_value < 0:
                    errors.append(f"{contract_key} must be non-negative")
                    continue
                actual_value = config.get(config_key)
                if actual_value != expected_value:
                    errors.append(
                        f"spine resident {label} {actual_value!r}, "
                        f"expected exact plan {expected_value!r}"
                    )
            if config.get("spine_anonymous_cache_requested") not in (
                None, ""
            ):
                errors.append(
                    "spine resident benchmark also enabled K3_SPINE_CACHE_GB"
                )

    preload_depth_spec = environment_delta.get(
        "K3_SPINE_PRELOAD_DEPTH"
    )
    if preload_depth_spec is not None:
        try:
            expected_preload_depth = int(preload_depth_spec)
        except ValueError:
            errors.append(
                "K3_SPINE_PRELOAD_DEPTH must be an integer from 1 through 4"
            )
        else:
            if not 1 <= expected_preload_depth <= 4:
                errors.append(
                    "K3_SPINE_PRELOAD_DEPTH must be an integer from 1 through 4"
                )
            else:
                if not isinstance(config, dict):
                    errors.append("spine preload runner config is unavailable")
                else:
                    if config.get("spine_preload") is not True:
                        errors.append("resident-spine preloader was not enabled")
                    if config.get("spine_preload_depth") != expected_preload_depth:
                        errors.append(
                            "resident-spine preload config depth was "
                            f"{config.get('spine_preload_depth')!r}, expected "
                            f"{expected_preload_depth}"
                        )
                preload_status = (
                    runtime.get("spine_preload")
                    if isinstance(runtime, dict) else None
                )
                if not isinstance(preload_status, dict):
                    errors.append(
                        "resident-spine preload runtime telemetry is unavailable"
                    )
                else:
                    if preload_status.get("enabled") is not True:
                        errors.append("resident-spine preload runtime was disabled")
                    if preload_status.get("depth") != expected_preload_depth:
                        errors.append(
                            "resident-spine preload runtime depth was "
                            f"{preload_status.get('depth')!r}, expected "
                            f"{expected_preload_depth}"
                        )
                    passes = preload_status.get("passes")
                    submitted = preload_status.get("submitted")
                    completed = preload_status.get("completed")
                    canceled = preload_status.get("canceled")
                    max_pending = preload_status.get("max_pending")
                    if type(passes) is not int or passes <= 0:
                        errors.append(
                            "resident-spine preloader completed no passes"
                        )
                    if type(submitted) is not int or submitted <= 0:
                        errors.append(
                            "resident-spine preloader submitted no layer reads"
                        )
                    if completed != submitted:
                        errors.append(
                            "resident-spine preload submitted/completed differed: "
                            f"{submitted!r}/{completed!r}"
                        )
                    if canceled != 0:
                        errors.append(
                            "resident-spine preloader canceled layer reads: "
                            f"{canceled!r}"
                        )
                    if (
                        type(max_pending) is not int
                        or max_pending <= 0
                        or max_pending > expected_preload_depth
                    ):
                        errors.append(
                            "resident-spine preload max_pending was "
                            f"{max_pending!r}, expected 1.."
                            f"{expected_preload_depth}"
                        )

    cuda_moe_requested = (
        environment_delta.get("K3_MOE", "").strip().lower() == "cuda"
    )
    if cuda_moe_requested:
        configured_device = (
            str(config.get("device", ""))
            if isinstance(config, dict) else ""
        )
        configured_backend = (
            str(config.get("moe_backend", ""))
            if isinstance(config, dict) else ""
        )
        if not configured_device.startswith("cuda"):
            errors.append(
                "K3_MOE=cuda was requested but runner device is "
                f"{configured_device!r}"
            )
        if configured_backend != "cuda":
            errors.append(
                "K3_MOE=cuda was requested but configured backend is "
                f"{configured_backend!r}"
            )

        cuda_status = (
            runtime.get("cuda_moe")
            if isinstance(runtime, dict) else None
        )
        if not isinstance(cuda_status, dict):
            errors.append(
                "K3_MOE=cuda was requested but no runtime status was captured"
            )
        else:
            if cuda_status.get("active") is not True:
                errors.append("CUDA MoE was not active at run end")
            selected_backend = cuda_status.get("selected_backend")
            if selected_backend != "cuda":
                errors.append(
                    "CUDA MoE selected backend at run end is "
                    f"{selected_backend!r}, expected 'cuda'"
                )
            if cuda_status.get("enabled") is not True:
                errors.append("CUDA MoE was disabled at run end")
            reason = cuda_status.get("reason")
            if reason not in (None, ""):
                errors.append(
                    "CUDA MoE reported a failure reason: " + str(reason)
                )
            for field in ("telemetry_error", "allocator_telemetry_error"):
                detail = cuda_status.get(field)
                if detail not in (None, ""):
                    errors.append(
                        f"CUDA MoE reported {field}: {detail}"
                    )
            if cuda_status.get("budget_ready") is not True:
                errors.append("CUDA MoE cache budget was not initialized")
            for field in ("calls", "routes"):
                value = cuda_status.get(field)
                if type(value) is not int or value <= 0:
                    errors.append(
                        f"CUDA MoE executed no valid {field}"
                    )

            stage_slots_spec = environment_delta.get(
                "K3_CUDA_STAGE_SLOTS"
            )
            if stage_slots_spec is not None:
                selected_stage_slots = stage_slots_spec.strip()
                if selected_stage_slots not in {"1", "2"}:
                    errors.append(
                        "K3_CUDA_STAGE_SLOTS must be 1 or 2 in benchmark"
                    )
                elif cuda_status.get("stage_slots") != int(
                    selected_stage_slots
                ):
                    errors.append(
                        "CUDA staging slot count did not match request"
                    )

            upload_stream_spec = environment_delta.get(
                "K3_CUDA_UPLOAD_STREAM"
            )
            uma_direct_spec = environment_delta.get(
                "K3_CUDA_UMA_DIRECT_VIEW"
            )
            expected_uma_direct = (
                uma_direct_spec is not None
                and uma_direct_spec.strip() == "1"
            )
            if upload_stream_spec is not None:
                selected_upload_stream = upload_stream_spec.strip()
                if selected_upload_stream not in {"0", "1"}:
                    errors.append(
                        "K3_CUDA_UPLOAD_STREAM must be 0 or 1 in benchmark"
                    )
                else:
                    expected_upload_stream = selected_upload_stream == "1"
                    if cuda_status.get("upload_stream_enabled") is not (
                        expected_upload_stream
                    ):
                        errors.append(
                            "CUDA upload-stream mode did not match request"
                        )
                    if cuda_status.get("sync_fallbacks") != 0:
                        errors.append(
                            "CUDA upload path reported nonzero "
                            f"sync_fallbacks: "
                            f"{cuda_status.get('sync_fallbacks')!r}"
                        )
                    if expected_upload_stream and not expected_uma_direct:
                        if cuda_status.get("upload_stream_created") is not True:
                            errors.append(
                                "CUDA upload stream was requested but not "
                                "created"
                            )
                        for field in ("upload_events", "upload_waits"):
                            value = cuda_status.get(field)
                            if type(value) is not int or value <= 0:
                                errors.append(
                                    "CUDA upload stream executed no valid "
                                    f"{field}"
                                )
                    elif not expected_upload_stream:
                        if cuda_status.get("upload_stream_created") is not False:
                            errors.append(
                                "disabled CUDA upload stream was created"
                            )
                        for field in ("upload_events", "upload_waits"):
                            if cuda_status.get(field) != 0:
                                errors.append(
                                    "disabled CUDA upload stream reported "
                                    f"nonzero {field}: "
                                    f"{cuda_status.get(field)!r}"
                                )

            if uma_direct_spec is not None:
                selected_uma_direct = uma_direct_spec.strip()
                if selected_uma_direct not in {"0", "1"}:
                    errors.append(
                        "K3_CUDA_UMA_DIRECT_VIEW must be 0 or 1 in benchmark"
                    )
                elif cuda_status.get("uma_direct_view_enabled") is not (
                    selected_uma_direct == "1"
                ):
                    errors.append(
                        "CUDA UMA direct-view mode did not match request"
                    )
                elif selected_uma_direct == "1":
                    calls = cuda_status.get("uma_direct_calls")
                    launches = cuda_status.get("uma_direct_launches")
                    mapped_bytes = cuda_status.get("uma_direct_bytes")
                    if type(calls) is not int or calls <= 0:
                        errors.append("CUDA UMA direct-view executed no calls")
                    if type(launches) is not int or launches != calls:
                        errors.append(
                            "CUDA UMA direct-view launch count did not match calls"
                        )
                    if (
                        type(mapped_bytes) is not int
                        or type(calls) is not int
                        or mapped_bytes != calls * 17_547_264
                    ):
                        errors.append(
                            "CUDA UMA direct-view byte count did not match calls"
                        )
                    for field in (
                        "uma_direct_h2d_bytes",
                        "uma_direct_fallbacks",
                        "uma_direct_failures",
                    ):
                        if cuda_status.get(field) != 0:
                            errors.append(
                                "CUDA UMA direct-view reported nonzero "
                                f"{field}: {cuda_status.get(field)!r}"
                            )
                    capabilities = cuda_status.get("uma_direct_capabilities")
                    if (
                        not isinstance(capabilities, Mapping)
                        or capabilities.get("integrated") != 1
                        or capabilities.get("can_map") != 1
                    ):
                        errors.append(
                            "CUDA UMA direct-view capability telemetry invalid"
                        )
                    requested_slots = environment_delta.get(
                        "K3_CUDA_UMA_SLOTS"
                    )
                    if requested_slots is not None:
                        try:
                            requested_slots_value = int(requested_slots)
                        except ValueError:
                            requested_slots_value = -1
                        if requested_slots_value not in range(1, 33):
                            errors.append(
                                "K3_CUDA_UMA_SLOTS must be between 1 and 32"
                            )
                        elif cuda_status.get(
                            "uma_direct_slots_requested"
                        ) != requested_slots_value:
                            errors.append(
                                "CUDA UMA direct-view slot request mismatch"
                            )
                    allocated_slots = cuda_status.get(
                        "uma_direct_slots_allocated"
                    )
                    if (
                        type(allocated_slots) is not int
                        or allocated_slots <= 0
                        or allocated_slots > cuda_status.get(
                            "uma_direct_slots_requested", 0
                        )
                    ):
                        errors.append(
                            "CUDA UMA direct-view allocated slot count invalid"
                        )

            grouped_size_spec = environment_delta.get(
                "K3_CUDA_GROUP_SIZE"
            )
            if grouped_size_spec is not None:
                selected_grouped_size = grouped_size_spec.strip().lower()
                if selected_grouped_size in {"off", "false", "none", ""}:
                    expected_grouped_size = 0
                else:
                    try:
                        expected_grouped_size = int(selected_grouped_size)
                    except ValueError:
                        expected_grouped_size = -1
                if expected_grouped_size not in {0, 1, 2, 4, 8}:
                    errors.append(
                        "K3_CUDA_GROUP_SIZE must be 0/off or one of 1,2,4,8"
                    )
                else:
                    if cuda_status.get("group_size_requested") != (
                        expected_grouped_size
                    ):
                        errors.append(
                            "CUDA grouped size did not match request"
                        )
                    expected_grouped_active = expected_grouped_size > 0
                    if cuda_status.get("grouped_active") is not (
                        expected_grouped_active
                    ):
                        errors.append(
                            "CUDA grouped runtime activation did not match "
                            "request"
                        )
                    for field in (
                        "grouped_failclosed",
                        "grouped_plan_mismatches",
                        "grouped_slot_mismatches",
                    ):
                        if cuda_status.get(field) != 0:
                            errors.append(
                                "CUDA grouped path reported nonzero "
                                f"{field}: {cuda_status.get(field)!r}"
                            )
                    if expected_grouped_active:
                        for field in (
                            "grouped_calls",
                            "grouped_misses",
                            "grouped_groups",
                            "grouped_experts",
                        ):
                            value = cuda_status.get(field)
                            if type(value) is not int or value <= 0:
                                errors.append(
                                    "CUDA grouped path executed no valid "
                                    f"{field}"
                                )
                        # A cold run or zero-capacity cache legitimately has
                        # no initial hits. Keep these counters typed and
                        # non-negative, then use equality below to prove every
                        # hit launched before the first miss wait.
                        for field in (
                            "grouped_hits",
                            "grouped_hits_first",
                        ):
                            value = cuda_status.get(field)
                            if type(value) is not int or value < 0:
                                errors.append(
                                    "CUDA grouped path reported invalid "
                                    f"{field}: {value!r}"
                                )
                        if cuda_status.get("grouped_hits_first") != (
                            cuda_status.get("grouped_hits")
                        ):
                            errors.append(
                                "CUDA grouped path did not launch every "
                                "initial cache hit before misses"
                            )
                        digest = cuda_status.get("cache_lru_digest")
                        if (
                            not isinstance(digest, str)
                            or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                        ):
                            errors.append(
                                "CUDA grouped path did not report a valid "
                                "cache LRU digest"
                            )
                    else:
                        for field in (
                            "grouped_calls",
                            "grouped_hits",
                            "grouped_misses",
                            "grouped_groups",
                            "grouped_experts",
                            "grouped_hits_first",
                        ):
                            if cuda_status.get(field) != 0:
                                errors.append(
                                    "disabled CUDA grouped path reported "
                                    f"nonzero {field}: "
                                    f"{cuda_status.get(field)!r}"
                                )

            t1_mode = environment_delta.get("K3_CUDA_T1_FAST")
            if t1_mode is not None:
                selected_t1_mode = t1_mode.strip()
                if selected_t1_mode not in {"0", "1"}:
                    errors.append("K3_CUDA_T1_FAST must be 0 or 1")
                elif selected_t1_mode == "1":
                    if cuda_status.get("t1_fast_enabled") is not True:
                        errors.append("CUDA MoE T=1 fast path was not enabled")
                    direct_calls = cuda_status.get("t1_fast_calls")
                    if type(direct_calls) is not int or direct_calls <= 0:
                        errors.append("CUDA MoE T=1 fast path executed no direct calls")
                else:
                    if cuda_status.get("t1_fast_enabled") is not False:
                        errors.append("CUDA MoE T=1 fast path was not disabled")
                    direct_calls = cuda_status.get("t1_fast_calls")
                    if direct_calls != 0:
                        errors.append(
                            "CUDA MoE T=1 generic control unexpectedly "
                            "executed direct calls"
                        )
                    generic_calls = cuda_status.get("generic_calls")
                    if type(generic_calls) is not int or generic_calls <= 0:
                        errors.append(
                            "CUDA MoE T=1 generic control executed no "
                            "generic calls"
                        )

            record_once_mode = environment_delta.get(
                "K3_CUDA_T1_RECORD_ONCE"
            )
            if record_once_mode is not None:
                selected_record_once_mode = record_once_mode.strip()
                if selected_record_once_mode not in {"0", "1"}:
                    errors.append(
                        "K3_CUDA_T1_RECORD_ONCE must be 0 or 1"
                    )
                elif selected_record_once_mode == "1":
                    if environment_delta.get("K3_CUDA_T1_FAST") != "1":
                        errors.append(
                            "K3_CUDA_T1_RECORD_ONCE=1 requires "
                            "K3_CUDA_T1_FAST=1"
                        )
                    if cuda_status.get("t1_record_once_enabled") is not True:
                        errors.append(
                            "CUDA MoE T=1 record-once was not enabled"
                        )
                    calls = cuda_status.get("t1_record_once_calls")
                    if type(calls) is not int or calls <= 0:
                        errors.append(
                            "CUDA MoE T=1 record-once executed no calls"
                        )
                else:
                    if cuda_status.get("t1_record_once_enabled") is not False:
                        errors.append(
                            "CUDA MoE T=1 record-once control was not disabled"
                        )
                    if cuda_status.get("t1_record_once_calls") != 0:
                        errors.append(
                            "CUDA MoE disabled T=1 record-once control "
                            "unexpectedly executed calls"
                        )

            scratch_mode = environment_delta.get("K3_CUDA_T1_SCRATCH")
            if scratch_mode is not None:
                selected_scratch_mode = scratch_mode.strip()
                if selected_scratch_mode not in {"0", "1"}:
                    errors.append("K3_CUDA_T1_SCRATCH must be 0 or 1")
                elif selected_scratch_mode == "1":
                    if environment_delta.get("K3_CUDA_T1_FAST") != "1":
                        errors.append(
                            "K3_CUDA_T1_SCRATCH=1 requires "
                            "K3_CUDA_T1_FAST=1"
                        )
                    if cuda_status.get("t1_scratch_enabled") is not True:
                        errors.append(
                            "CUDA MoE T=1 scratch reuse was not enabled"
                        )
                    scratch_calls = cuda_status.get("t1_scratch_calls")
                    if type(scratch_calls) is not int or scratch_calls <= 0:
                        errors.append(
                            "CUDA MoE T=1 scratch reuse executed no calls"
                        )
                else:
                    if cuda_status.get("t1_scratch_enabled") is not False:
                        errors.append(
                            "CUDA MoE T=1 scratch control was not disabled"
                        )
                    if cuda_status.get("t1_scratch_calls") != 0:
                        errors.append(
                            "CUDA MoE disabled T=1 scratch control "
                            "unexpectedly executed calls"
                        )

            trim_mode = environment_delta.get("K3_CUDA_CACHE_TRIM")
            if trim_mode is not None:
                selected_trim_mode = trim_mode.strip()
                if selected_trim_mode not in {"0", "1"}:
                    errors.append("K3_CUDA_CACHE_TRIM must be 0 or 1")
                elif selected_trim_mode == "0":
                    if cuda_status.get("cache_trim_requested") is not False:
                        errors.append(
                            "CUDA MoE cache trim control was not disabled"
                        )
                    if cuda_status.get("cache_trim_status") != "disabled":
                        errors.append(
                            "CUDA MoE disabled cache trim reported status "
                            f"{cuda_status.get('cache_trim_status')!r}"
                        )
                else:
                    if cuda_status.get("cache_trim_requested") is not True:
                        errors.append(
                            "CUDA MoE cache trim was requested but not enabled"
                        )
                    trim_status = cuda_status.get("cache_trim_status")
                    if trim_status not in {"not_needed", "released", "no_release"}:
                        errors.append(
                            "CUDA MoE cache trim reported invalid status "
                            f"{trim_status!r}"
                        )
                    trim_error = cuda_status.get("cache_trim_error")
                    if trim_error not in (None, ""):
                        errors.append(
                            "CUDA MoE cache trim reported an error: "
                            + str(trim_error)
                        )

                    cache_text = environment_delta.get(
                        "K3_CUDA_EXPERT_CACHE", "auto"
                    ).strip().lower()
                    if cache_text not in ("", "auto"):
                        try:
                            trim_requested_capacity = int(cache_text)
                        except ValueError:
                            pass
                        else:
                            before_trim = cuda_status.get(
                                "capacity_before_trim"
                            )
                            if type(before_trim) is not int:
                                errors.append(
                                    "CUDA MoE cache trim did not report "
                                    "capacity_before_trim"
                                )
                            elif before_trim < trim_requested_capacity:
                                elapsed = cuda_status.get(
                                    "cache_trim_elapsed_ns"
                                )
                                if trim_status not in {"released", "no_release"}:
                                    errors.append(
                                        "CUDA MoE cache shortfall did not "
                                        "execute allocator trim"
                                    )
                                if type(elapsed) is not int or elapsed <= 0:
                                    errors.append(
                                        "CUDA MoE executed cache trim without "
                                        "positive elapsed telemetry"
                                    )

            requested_capacity = environment_delta.get(
                "K3_CUDA_EXPERT_CACHE"
            )
            if requested_capacity is not None:
                cache_text = requested_capacity.strip().lower()
                if cache_text not in ("", "auto"):
                    try:
                        expected_capacity = int(cache_text)
                    except ValueError:
                        errors.append(
                            "K3_CUDA_EXPERT_CACHE must be auto or a "
                            "non-negative integer"
                        )
                    else:
                        actual_capacity = cuda_status.get("capacity")
                        if actual_capacity != expected_capacity:
                            errors.append(
                                f"CUDA MoE cache capacity {actual_capacity}, "
                                f"requested {expected_capacity}"
                            )
                        requested_layers = environment_delta.get(
                            "K3_CUDA_EXPERT_CACHE_LAYERS"
                        )
                        if requested_layers is not None:
                            try:
                                layer_count = int(requested_layers)
                            except ValueError:
                                errors.append(
                                    "K3_CUDA_EXPERT_CACHE_LAYERS must be a "
                                    "positive integer"
                                )
                            else:
                                if layer_count <= 0:
                                    errors.append(
                                        "K3_CUDA_EXPERT_CACHE_LAYERS must be "
                                        "a positive integer"
                                    )
                                elif expected_capacity == 0:
                                    if cuda_status.get("layer_counts") not in (
                                        {}, None
                                    ):
                                        errors.append(
                                            "zero CUDA cache reported layer "
                                            "entries"
                                        )
                                elif expected_capacity % layer_count != 0:
                                    errors.append(
                                        "CUDA cache capacity is not evenly "
                                        "divisible across requested layers"
                                    )
                                else:
                                    raw_counts = cuda_status.get(
                                        "layer_counts"
                                    )
                                    try:
                                        counts = {
                                            int(key): value
                                            for key, value in raw_counts.items()
                                        }
                                    except (AttributeError, TypeError, ValueError):
                                        counts = None
                                    per_layer = expected_capacity // layer_count
                                    if counts is None:
                                        errors.append(
                                            "CUDA cache layer_counts telemetry "
                                            "unavailable"
                                        )
                                    elif set(counts) != set(range(layer_count)):
                                        errors.append(
                                            "CUDA cache did not populate all "
                                            f"{layer_count} layer strata"
                                        )
                                    elif any(
                                        value != per_layer
                                        for value in counts.values()
                                    ):
                                        errors.append(
                                            "CUDA cache layer quotas did not "
                                            f"equal {per_layer} entries/layer"
                                        )

    direct_mode = environment_delta.get("K3_CUDA_DIRECT_PREAD")
    if direct_mode is not None:
        selected_direct_mode = direct_mode.strip()
        if selected_direct_mode not in {"0", "1"}:
            errors.append("K3_CUDA_DIRECT_PREAD must be 0 or 1")
        elif selected_direct_mode == "1":
            if not cuda_moe_requested:
                errors.append(
                    "K3_CUDA_DIRECT_PREAD=1 requires K3_MOE=cuda"
                )
            if not isinstance(cuda_status, dict):
                errors.append(
                    "CUDA direct pread was requested but CUDA MoE runtime "
                    "status is unavailable"
                )
            else:
                if cuda_status.get("active") is not True:
                    errors.append(
                        "CUDA direct pread was requested but CUDA MoE was "
                        "not active"
                    )
                direct_status = cuda_status.get("cuda_direct_pread")
                if not isinstance(direct_status, dict):
                    errors.append(
                        "CUDA direct pread runtime status was not captured"
                    )
                elif direct_status.get("enabled") is not True:
                    errors.append(
                        "CUDA direct pread runtime did not report enabled=true"
                    )
                uploads = cuda_status.get("direct_uploads")
                upload_bytes = cuda_status.get("direct_upload_bytes")
                releases = cuda_status.get("direct_releases")
                if type(uploads) is not int or uploads <= 0:
                    errors.append("CUDA direct pread completed no uploads")
                else:
                    expected_bytes = uploads * CUDA_MOE_EXPERT_SPAN
                    if upload_bytes != expected_bytes:
                        errors.append(
                            "CUDA direct pread upload bytes "
                            f"{upload_bytes!r}, expected {expected_bytes}"
                        )
                    if releases != uploads:
                        errors.append(
                            "CUDA direct pread releases "
                            f"{releases!r}, expected {uploads}"
                        )
                for field in (
                    "direct_fallbacks",
                    "direct_release_failures",
                    "direct_errors",
                ):
                    if cuda_status.get(field) != 0:
                        errors.append(
                            f"CUDA direct pread reported nonzero {field}: "
                            f"{cuda_status.get(field)!r}"
                        )
                for field in (
                    "direct_last_fallback_reason", "direct_last_error",
                    "cuda_direct_pread_status_error",
                ):
                    detail = cuda_status.get(field)
                    if detail not in (None, ""):
                        errors.append(
                            f"CUDA direct pread reported {field}: {detail}"
                        )

    runtime_io_mode = environment_delta.get("K3_REQUIRE_RUNTIME_IO")
    if runtime_io_mode is not None:
        selected_runtime_io_mode = runtime_io_mode.strip()
        if selected_runtime_io_mode not in {"0", "1"}:
            errors.append("K3_REQUIRE_RUNTIME_IO must be 0 or 1")
        elif selected_runtime_io_mode == "1":
            if not isinstance(config, dict) or config.get(
                "runtime_io_evidence"
            ) is not True:
                errors.append(
                    "runtime I/O evidence was required but runner did not "
                    "capture /proc process I/O"
                )
            steady_io = parsed.get("runtime_io_steady_delta")
            for field, label in (
                ("read_bytes", "physical-read approximation"),
                ("rchar", "logical-read activity"),
            ):
                counter = (
                    steady_io.get("process_io", {})
                    .get("counters", {}).get(field)
                    if isinstance(steady_io, dict) else None
                )
                if not isinstance(counter, dict) or counter.get(
                    "available"
                ) is not True:
                    errors.append(
                        f"runtime I/O steady {label} counter is unavailable"
                    )
                elif counter.get("reset_detected") is True:
                    errors.append(
                        f"runtime I/O steady {field} counter reset"
                    )
            process_swap = parsed.get(
                "process_vm_swap_peak_observed_bytes"
            )
            if process_swap != 0:
                errors.append(
                    "runner process observed VmSwap was not zero: "
                    f"{process_swap!r}"
                )
            minimum_mem_spec = environment_delta.get(
                "K3_REQUIRE_MIN_MEM_AVAILABLE_GIB"
            )
            if minimum_mem_spec is not None:
                try:
                    minimum_mem_bytes = int(
                        float(minimum_mem_spec) * (1024 ** 3)
                    )
                except ValueError:
                    errors.append(
                        "K3_REQUIRE_MIN_MEM_AVAILABLE_GIB must be a number"
                    )
                else:
                    observed_minimum = parsed.get(
                        "system_mem_available_min_observed_bytes"
                    )
                    if minimum_mem_bytes < 0:
                        errors.append(
                            "K3_REQUIRE_MIN_MEM_AVAILABLE_GIB must be "
                            "non-negative"
                        )
                    elif type(observed_minimum) is not int:
                        errors.append(
                            "runtime minimum MemAvailable telemetry is "
                            "unavailable"
                        )
                    elif observed_minimum < minimum_mem_bytes:
                        errors.append(
                            "runtime minimum MemAvailable "
                            f"{observed_minimum} below required "
                            f"{minimum_mem_bytes} bytes"
                        )
            no_system_swap_growth = environment_delta.get(
                "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH"
            )
            if no_system_swap_growth is not None:
                if no_system_swap_growth not in {"0", "1"}:
                    errors.append(
                        "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH must be 0 or 1"
                    )
                elif no_system_swap_growth == "1":
                    swap_change = (
                        (parsed.get("runtime_io_run_delta") or {})
                        .get("system_memory", {})
                        .get("swap_free_bytes", {})
                        .get("change")
                    )
                    if type(swap_change) is not int:
                        errors.append(
                            "system SwapFree change telemetry is unavailable"
                        )
                    elif swap_change < 0:
                        errors.append(
                            "system SwapFree decreased during run: "
                            f"{swap_change} bytes"
                        )

    # Match kimi_run._mode_enabled/apple_silicon.TRUE_MODES exactly for
    # explicit truthy values. ``force`` is not a valid runner mode.
    enabled_values = {"1", "true", "yes", "on", "enabled"}
    disabled_values = {"0", "false", "no", "off", "disabled"}
    cuda_dequant_spec = environment_delta.get("K3_CUDA_INT8_DEQUANT")
    cuda_dequant_mode = (
        cuda_dequant_spec.strip().lower()
        if cuda_dequant_spec is not None else None
    )
    cuda_dequant_requested = cuda_dequant_mode in enabled_values
    if cuda_dequant_mode is not None and cuda_dequant_mode not in (
        enabled_values | disabled_values | {"auto"}
    ):
        errors.append(
            "K3_CUDA_INT8_DEQUANT must be an explicit boolean or auto"
        )
    if cuda_dequant_mode in disabled_values:
        dequant_status = (
            runtime.get("cuda_int8_dequant")
            if isinstance(runtime, dict) else None
        )
        if not isinstance(dequant_status, dict):
            errors.append(
                "disabled K3_CUDA_INT8_DEQUANT has no runtime status"
            )
        else:
            if dequant_status.get("requested") is not False:
                errors.append(
                    "disabled CUDA int8 dequant recorded requested=true"
                )
            if dequant_status.get("active_at_end") is not False:
                errors.append(
                    "disabled CUDA int8 dequant was active at run end"
                )
            for field in ("attempts", "calls", "fallback_calls", "failures"):
                value = dequant_status.get(field)
                if value != 0:
                    errors.append(
                        "disabled CUDA int8 dequant reported nonzero "
                        f"{field}: {value!r}"
                    )
    if cuda_dequant_requested:
        dequant_status = (
            runtime.get("cuda_int8_dequant")
            if isinstance(runtime, dict) else None
        )
        if not isinstance(dequant_status, dict):
            errors.append(
                "K3_CUDA_INT8_DEQUANT was explicitly requested but no "
                "runtime status was captured"
            )
        else:
            for field in ("requested", "explicit", "fail_closed", "pack"):
                if dequant_status.get(field) is not True:
                    errors.append(
                        "CUDA int8 dequant runtime did not record "
                        f"{field}=true"
                    )
            if dequant_status.get("effective_backend") != "cuda":
                errors.append(
                    "CUDA int8 dequant effective backend was "
                    f"{dequant_status.get('effective_backend')!r}, expected "
                    "'cuda'"
                )
            if dequant_status.get("active_at_end") is not True:
                errors.append("CUDA int8 dequant was not active at run end")
            for field in (
                "attempts",
                "calls",
                "elements",
                "quantized_bytes",
                "scale_bytes",
                "output_bytes",
            ):
                value = dequant_status.get(field)
                if type(value) is not int or value <= 0:
                    errors.append(
                        f"CUDA int8 dequant executed no valid {field}"
                    )
            attempts = dequant_status.get("attempts")
            calls = dequant_status.get("calls")
            if type(attempts) is int and type(calls) is int and attempts != calls:
                errors.append(
                    "CUDA int8 dequant attempts/calls differed: "
                    f"{attempts!r}/{calls!r}"
                )
            for field in (
                "layout_rejections",
                "fallback_calls",
                "failures",
            ):
                value = dequant_status.get(field)
                if value != 0:
                    errors.append(
                        "CUDA int8 dequant reported nonzero "
                        f"{field}: {value!r}"
                    )
            for field in ("error", "last_error"):
                value = dequant_status.get(field)
                if value not in (None, ""):
                    errors.append(
                        f"CUDA int8 dequant reported {field}: {value}"
                    )

    int8_lm_head_requested = (
        environment_delta.get("K3_INT8_LM_HEAD", "").strip().lower()
        in enabled_values
    )
    if int8_lm_head_requested:
        head_status = (
            runtime.get("int8_lm_head")
            if isinstance(runtime, dict) else None
        )
        if not isinstance(head_status, dict):
            errors.append(
                "K3_INT8_LM_HEAD was explicitly requested but no runtime "
                "status was captured"
            )
        else:
            if head_status.get("requested") is not True:
                errors.append(
                    "native int8 LM head runtime did not record requested=true"
                )
            if head_status.get("eligible") is not True:
                errors.append("native int8 LM head runtime was not eligible")
            active_at_end = head_status.get(
                "active_at_end", head_status.get("active")
            )
            if active_at_end is not True:
                errors.append(
                    "native int8 LM head was not active at run end"
                )
            provider = head_status.get("provider")
            runner_device = (
                str(config.get("device", ""))
                if isinstance(config, dict) else ""
            )
            expected_provider = (
                "deltafin_native_cuda"
                if runner_device.startswith("cuda")
                else "torch_private"
                if runner_device in {"cpu", "mps"}
                else None
            )
            if expected_provider is None:
                errors.append(
                    "native int8 LM head runner device is unavailable or "
                    f"unsupported: {runner_device!r}"
                )
            elif provider != expected_provider:
                errors.append(
                    "native int8 LM head provider was "
                    f"{provider!r}, expected {expected_provider!r}"
                )
            if expected_provider == "deltafin_native_cuda":
                warps_spec = environment_delta.get(
                    "K3_CUDA_INT8_GEMV_WARPS", "1"
                ).strip()
                if warps_spec not in {"1", "4", "8"}:
                    errors.append(
                        "K3_CUDA_INT8_GEMV_WARPS must be 1, 4, or 8"
                    )
                else:
                    expected_warps = int(warps_spec)
                    expected_variant = f"warp{expected_warps}"
                    expected_symbol = {
                        1: "k3_cuda_int8_gemv",
                        4: "k3_cuda_int8_gemv_warp4",
                        8: "k3_cuda_int8_gemv_warp8",
                    }[expected_warps]
                    for field, value in (
                        ("native_warps", expected_warps),
                        ("native_variant", expected_variant),
                        ("native_symbol", expected_symbol),
                    ):
                        if head_status.get(field) != value:
                            errors.append(
                                "native int8 LM head "
                                f"{field} was {head_status.get(field)!r}, "
                                f"expected {value!r}"
                            )
                    if head_status.get("native_telemetry_error") not in (
                        None,
                        "",
                    ):
                        errors.append(
                            "native int8 LM head kernel telemetry failed: "
                            f"{head_status.get('native_telemetry_error')!r}"
                        )
            shape = head_status.get("shape")
            if shape != list(KIMI_K3_LM_HEAD_SHAPE):
                errors.append(
                    "native int8 LM head shape was "
                    f"{shape!r}, expected real head shape "
                    f"{list(KIMI_K3_LM_HEAD_SHAPE)!r}"
                )
            for field in ("native_calls", "native_tokens"):
                value = head_status.get(field)
                if type(value) is not int or value <= 0:
                    errors.append(
                        "native int8 LM head executed no valid " + field
                    )
            for field in (
                "dense_calls",
                "fallback_calls",
                "runtime_failures",
                "dense_crossovers",
            ):
                value = head_status.get(field)
                if value != 0:
                    errors.append(
                        "native int8 LM head reported nonzero "
                        f"{field}: {value!r}"
                    )
            if head_status.get("dense_resident") is not False:
                errors.append(
                    "native int8 LM head retained dense resident weights"
                )

    requested = (
        environment_delta.get("K3_INT8_KDA_QKV", "").strip().lower()
        in enabled_values
    )
    if not requested:
        return errors
    status = (
        runtime.get("int8_kda_qkv")
        if isinstance(runtime, dict) else None
    )
    if not isinstance(status, dict):
        errors.append(
            "K3_INT8_KDA_QKV was requested but no runtime status was captured"
        )
        return errors
    if status.get("requested") is not True:
        errors.append("packed KDA bundle runtime did not record requested=true")
    if status.get("eligible") is not True:
        errors.append("packed KDA bundle runtime was not eligible")
    if type(status.get("controllers_installed")) is not int or (
        status["controllers_installed"] < 1
    ):
        errors.append("packed KDA bundle installed no controller")
    if status.get("enabled_at_end") is not True:
        errors.append(
            "packed KDA bundle was disabled or fell back before run end"
        )
    calls = status.get("packed_project_calls")
    if type(calls) is not int or calls <= 0:
        errors.append("packed KDA bundle executed no packed projection calls")
    controllers = status.get("controllers")
    if not isinstance(controllers, list) or not controllers:
        errors.append("packed KDA bundle reported no controller telemetry")
    else:
        required_roles = {"q", "k", "v", "f_a", "b"}
        for index, controller in enumerate(controllers):
            roles = (
                controller.get("packed_roles")
                if isinstance(controller, dict) else None
            )
            role_set = set(roles) if isinstance(roles, list) else set()
            missing = required_roles - role_set
            gate_count = len(role_set & {"g", "g_a"})
            if missing or gate_count != 1:
                details = []
                if missing:
                    details.append("missing " + ",".join(sorted(missing)))
                if gate_count != 1:
                    details.append("requires exactly one of g/g_a")
                errors.append(
                    f"packed KDA controller {index} is not the complete "
                    "same-input bundle (" + "; ".join(details) + ")"
                )
    if status.get("disable_reason") not in (None, ""):
        errors.append(
            "packed KDA bundle reported a disable reason: "
            f"{status.get('disable_reason')}"
        )
    runtime_failures = status.get("runtime_failures")
    if runtime_failures not in (None, 0):
        errors.append(
            "packed KDA bundle reported nonzero runtime_failures: "
            f"{runtime_failures!r}"
        )
    configured_device = (
        str(config.get("device", ""))
        if isinstance(config, dict) else ""
    )
    if configured_device.startswith("cuda"):
        expected_provider = "deltafin_native_cuda"
        expected_operator = "k3_cuda_int8_gemv"
        for label, backend in (
            ("first-stage", status.get("backend")),
            ("o_proj", status.get("o_backend")),
        ):
            if not isinstance(backend, dict):
                errors.append(
                    f"CUDA packed KDA {label} backend telemetry is missing"
                )
                continue
            if backend.get("available") is not True:
                errors.append(
                    f"CUDA packed KDA {label} backend was unavailable"
                )
            if backend.get("provider") != expected_provider:
                errors.append(
                    f"CUDA packed KDA {label} provider was "
                    f"{backend.get('provider')!r}, expected "
                    f"{expected_provider!r}"
                )
            if backend.get("operator_name") != expected_operator:
                errors.append(
                    f"CUDA packed KDA {label} operator was "
                    f"{backend.get('operator_name')!r}, expected "
                    f"{expected_operator!r}"
                )
            if backend.get("require_dispatch") is not False:
                errors.append(
                    f"CUDA packed KDA {label} unexpectedly used private "
                    "dispatcher discovery"
                )
        for index, controller in enumerate(
            controllers if isinstance(controllers, list) else []
        ):
            if not isinstance(controller, dict):
                continue
            roles = controller.get("packed_roles")
            if not isinstance(roles, list) or "o" not in roles:
                errors.append(
                    f"CUDA packed KDA controller {index} did not pack o_proj"
                )
            if controller.get("runtime_failures") not in (None, 0):
                errors.append(
                    f"CUDA packed KDA controller {index} reported runtime "
                    "failure"
                )
    storage_mode = environment_delta.get(
        "K3_INT8_KDA_STORAGE", "arena"
    ).strip().lower()
    stage_sync_mode = environment_delta.get(
        "K3_INT8_KDA_STAGE_SYNC", "event"
    ).strip().lower().replace("-", "_")
    if storage_mode == "stage":
        if status.get("storage_mode") != "stage":
            errors.append(
                "packed KDA stage run did not report storage_mode=stage"
            )
        if status.get("persistent_weight_bytes") != 0:
            errors.append(
                "packed KDA stage run retained a persistent int8 weight arena"
            )
        stage_bind_count = status.get("stage_bind_count")
        if type(stage_bind_count) is not int or stage_bind_count <= 0:
            errors.append("packed KDA stage run bound no upload-buffer generation")
        if status.get("stage_weight_copy_bytes") != 0:
            errors.append("packed KDA stage run copied int8 weights after upload")
        for field, description in (
            ("stage_bind_failures", "stage bind failures"),
            ("stage_stale_rejections", "stale stage generations"),
            ("stage_fence_failures", "stage fence failures"),
            ("stage_fence_sync_fallbacks", "blocking fence fallbacks"),
        ):
            if status.get(field) != 0:
                errors.append(
                    f"packed KDA stage run reported {description}"
                )
        probes = status.get("stage_full_shape_probes")
        passes = status.get("stage_full_shape_passes")
        if type(probes) is not int or probes <= 0 or passes != probes:
            errors.append(
                "packed KDA stage full-shape capability probe did not pass"
            )
        config = parsed.get("runner_config")
        device = (
            str(config.get("device", ""))
            if isinstance(config, dict) else ""
        )
        mps_fifo = (
            device == "mps" and stage_sync_mode == "mps_fifo"
        )
        for index, controller in enumerate(
            controllers if isinstance(controllers, list) else []
        ):
            if not isinstance(controller, dict):
                continue
            if controller.get("storage_mode") != "stage":
                errors.append(
                    f"packed KDA controller {index} did not use stage storage"
                )
            if controller.get("persistent_weight_bytes") != 0:
                errors.append(
                    f"packed KDA controller {index} retained int8 weights"
                )
            if controller.get("stage_bound") is not False:
                errors.append(
                    f"packed KDA controller {index} leaked a live stage binding"
                )
            expected_contract = (
                "mps_fifo"
                if (
                    stage_sync_mode == "mps_fifo"
                    and device == "mps"
                )
                else "event"
            )
            contract = controller.get("stage_sync_contract")
            if (
                (mps_fifo and contract != expected_contract)
                or (
                    not mps_fifo
                    and contract is not None
                    and contract != expected_contract
                )
            ):
                errors.append(
                    f"packed KDA controller {index} used "
                    f"stage_sync_contract={contract}, expected "
                    f"{expected_contract}"
                )
        if mps_fifo:
            if status.get("stage_sync_mode") != "mps_fifo":
                errors.append(
                    "packed KDA MPS FIFO run did not report "
                    "stage_sync_mode=mps_fifo"
                )
            records = status.get("stage_fifo_records")
            reuses = status.get("stage_fifo_reuses")
            if type(records) is not int or records <= 0:
                errors.append(
                    "packed KDA MPS FIFO run recorded no stream lease"
                )
            if type(reuses) is not int or reuses <= 0:
                errors.append(
                    "packed KDA MPS FIFO run reused no stream lease"
                )
            if status.get("stage_fence_records") != 0:
                errors.append(
                    "packed KDA MPS FIFO run unexpectedly recorded events"
                )
            if status.get("stage_fence_waits") != 0:
                errors.append(
                    "packed KDA MPS FIFO run unexpectedly waited on events"
                )
        elif device == "mps" or device.startswith("cuda"):
            records = status.get("stage_fence_records")
            waits = status.get("stage_fence_waits")
            if type(records) is not int or records <= 0:
                errors.append(
                    "packed KDA stage GPU run recorded no reuse fence"
                )
            if type(waits) is not int or waits <= 0:
                errors.append(
                    "packed KDA stage GPU run waited on no reuse fence"
                )
    return errors


def run_once(
    *,
    run_number: int,
    rep: int,
    name: str,
    env_spec: str,
    args: argparse.Namespace,
    output_dir: pathlib.Path,
    expected_ids: list[int] | None,
    expected_text: str | None,
) -> dict[str, Any]:
    run_dir = output_dir / f"run-{run_number:03d}-{slug(name)}"
    run_dir.mkdir()
    stdout_path = run_dir / "stdout.log"
    stderr_path = run_dir / "stderr.log"
    events_path = run_dir / "events.jsonl"
    result_path = run_dir / "result.json"

    delta = parse_env_delta(env_spec)
    env = dict(os.environ)
    env.update(delta)
    command = [
        str(args.python),
        str(args.runner),
        "--prompt",
        args.prompt,
        "--max-new",
        str(args.tokens),
        "--events-jsonl",
        str(events_path),
    ]
    if args.chat:
        command.append("--chat")
    if args.chat_no_thinking:
        command.append("--chat-no-thinking")

    started_utc = utc_now()
    state_before = lightweight_state()
    started_ns = time.perf_counter_ns()
    timeout = False
    try:
        proc = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=args.timeout,
            check=False,
        )
        stdout = proc.stdout
        stderr = proc.stderr
        returncode: int | None = proc.returncode
    except subprocess.TimeoutExpired as exc:
        timeout = True
        stdout = normalize_timeout_output(exc.stdout)
        stderr = normalize_timeout_output(exc.stderr)
        returncode = None
    wall_ns = time.perf_counter_ns() - started_ns
    state_after = lightweight_state()

    with stdout_path.open("x", encoding="utf-8") as f:
        f.write(stdout)
    with stderr_path.open("x", encoding="utf-8") as f:
        f.write(stderr)

    events, event_file_errors = read_events(events_path)
    if events:
        parsed = parse_structured_events(events, args.warmup_steps)
        parsed["parse_errors"] = event_file_errors + parsed["parse_errors"]
    else:
        parsed = parse_legacy_stdout(stdout, args.warmup_steps)
        parsed["parse_errors"] = event_file_errors + parsed["parse_errors"]

    output_match, mismatch_reasons = compare_output(
        parsed, expected_ids, expected_text
    )
    hard_errors: list[str] = []
    if timeout:
        hard_errors.append(f"runner timed out after {args.timeout:g}s")
    elif returncode != 0:
        hard_errors.append(f"runner exited with status {returncode}")
    if parsed["source"] != "structured_events":
        hard_errors.append("runner did not produce a structured event stream")
    if parsed.get("runner_status") not in (None, "ok"):
        hard_errors.append(f"runner status is {parsed.get('runner_status')!r}")
    if parsed.get("completion_token_ids") is None:
        hard_errors.append("no exact completion token IDs were captured")
    if parsed.get("completion_text") is None:
        hard_errors.append("no exact completion text was captured")
    if parsed.get("prefill_ns") is None:
        hard_errors.append("no prefill timing was captured")
    hard_errors.extend(parsed.get("parse_errors", []))
    if output_match is False:
        hard_errors.extend(mismatch_reasons)
    # The child inherits the parent's environment before applying this
    # config's delta. Contracts must audit that effective environment; using
    # only ``delta`` lets an exported accelerator request evade fail-closed
    # validation.
    hard_errors.extend(performance_contract_errors(env, parsed))

    record = {
        "schema": SCHEMA,
        "record_type": "run",
        "run_number": run_number,
        "repetition": rep,
        "config_name": name,
        "config_spec": env_spec,
        "environment_delta": delta,
        "effective_performance_environment": relevant_env(env),
        "command": command,
        "cwd": str(ROOT),
        "started_at_utc": started_utc,
        "finished_at_utc": utc_now(),
        "wall_ns": wall_ns,
        "wall_s": wall_ns / 1_000_000_000,
        "returncode": returncode,
        "timed_out": timeout,
        "state_before": state_before,
        "state_after": state_after,
        "artifacts": {
            "run_dir": str(run_dir),
            "stdout": str(stdout_path),
            "stderr": str(stderr_path),
            "events": str(events_path),
            "result": str(result_path),
        },
        "parsed": parsed,
        "expected_completion_token_ids": expected_ids,
        "expected_completion_text": expected_text,
        "output_match": output_match,
        "valid": not hard_errors,
        "errors": hard_errors,
        "stderr_tail": stderr[-2000:] if stderr else "",
    }
    return record


def summarize(
    records: list[dict[str, Any]], names: list[str]
) -> dict[str, Any]:
    configs: dict[str, Any] = {}
    baseline_tps = None
    for name in names:
        runs = [r for r in records if r["config_name"] == name]
        valid = [r for r in runs if r["valid"]]
        metrics = {
            "wall_s": numeric_stats(r["wall_s"] for r in valid),
            "prefill_s": numeric_stats(
                r["parsed"].get("prefill_s") for r in valid
            ),
            "inference_s": numeric_stats(
                r["parsed"].get("inference_s") for r in valid
            ),
            "decode_tps": numeric_stats(
                r["parsed"].get("decode_tps") for r in valid
            ),
            "steady_tps": numeric_stats(
                r["parsed"].get("steady_tps") for r in valid
            ),
            "steady_s_per_token": numeric_stats(
                r["parsed"].get("steady_s_per_token") for r in valid
            ),
            "steady_physical_read_bytes_approx": numeric_stats(
                r["parsed"].get("steady_physical_read_bytes_approx")
                for r in valid
            ),
            "steady_physical_read_bytes_approx_per_token": numeric_stats(
                r["parsed"].get(
                    "steady_physical_read_bytes_approx_per_token"
                ) for r in valid
            ),
            "steady_logical_rchar": numeric_stats(
                r["parsed"].get("steady_logical_rchar") for r in valid
            ),
            "steady_logical_rchar_per_token": numeric_stats(
                r["parsed"].get("steady_logical_rchar_per_token")
                for r in valid
            ),
            "process_vm_hwm_bytes": numeric_stats(
                r["parsed"].get("process_vm_hwm_bytes") for r in valid
            ),
            "process_vm_swap_bytes": numeric_stats(
                r["parsed"].get("process_vm_swap_bytes") for r in valid
            ),
            "process_vm_swap_peak_observed_bytes": numeric_stats(
                r["parsed"].get("process_vm_swap_peak_observed_bytes")
                for r in valid
            ),
            "system_mem_available_bytes": numeric_stats(
                r["parsed"].get("system_mem_available_bytes")
                for r in valid
            ),
            "system_mem_available_min_observed_bytes": numeric_stats(
                r["parsed"].get(
                    "system_mem_available_min_observed_bytes"
                ) for r in valid
            ),
            "system_swap_free_min_observed_bytes": numeric_stats(
                r["parsed"].get("system_swap_free_min_observed_bytes")
                for r in valid
            ),
            "resident_io_s": numeric_stats(
                (r["parsed"].get("phase_seconds") or {}).get(
                    "resident_io"
                ) for r in valid
            ),
            "expert_fetch_s": numeric_stats(
                (r["parsed"].get("phase_seconds") or {}).get(
                    "expert_fetch"
                ) for r in valid
            ),
            "preload_wait_s": numeric_stats(
                (r["parsed"].get("phase_seconds") or {}).get(
                    "preload_wait"
                ) for r in valid
            ),
            "cuda_moe_steady_hit_rate": numeric_stats(
                r["parsed"].get("cuda_moe_steady_hit_rate") for r in valid
            ),
            "cuda_moe_steady_upload_bytes": numeric_stats(
                r["parsed"].get("cuda_moe_steady_upload_bytes") for r in valid
            ),
            "cuda_moe_steady_evictions": numeric_stats(
                (
                    r["parsed"].get("cuda_moe_steady_delta") or {}
                ).get("evictions")
                for r in valid
            ),
            "cuda_moe_steady_admission_rejections": numeric_stats(
                (
                    r["parsed"].get("cuda_moe_steady_delta") or {}
                ).get("admission_rejections")
                for r in valid
            ),
        }
        med_tps = (
            metrics["steady_tps"]["median"] if metrics["steady_tps"] else None
        )
        if baseline_tps is None and med_tps is not None:
            baseline_tps = med_tps
        configs[name] = {
            "attempted_runs": len(runs),
            "valid_runs": len(valid),
            "invalid_runs": len(runs) - len(valid),
            "all_exact_output_match": bool(runs)
            and all(r["output_match"] is True for r in runs),
            "metrics": metrics,
            "relative_to_first_config": (
                med_tps / baseline_tps
                if med_tps is not None and baseline_tps
                else None
            ),
            "run_numbers": [r["run_number"] for r in runs],
        }

    # Conservative noise warning: min-max steady-TPS intervals overlap.
    if len(names) > 1:
        base_stats = configs[names[0]]["metrics"]["steady_tps"]
        for name in names[1:]:
            stats = configs[name]["metrics"]["steady_tps"]
            if base_stats and stats:
                configs[name]["steady_tps_range_overlaps_baseline"] = not (
                    stats["min"] > base_stats["max"]
                    or stats["max"] < base_stats["min"]
                )

    errors = [
        {
            "run_number": r["run_number"],
            "config_name": r["config_name"],
            "errors": r["errors"],
        }
        for r in records
        if not r["valid"]
    ]
    return {
        "schema": SCHEMA,
        "record_type": "summary",
        "generated_at_utc": utc_now(),
        "attempted_runs": len(records),
        "valid_runs": sum(r["valid"] for r in records),
        "all_runs_valid": bool(records) and all(r["valid"] for r in records),
        "all_outputs_exact": bool(records)
        and all(r["output_match"] is True for r in records),
        "configs": configs,
        "errors": errors,
    }


def print_run(record: dict[str, Any]) -> None:
    parsed = record["parsed"]
    prefill = parsed.get("prefill_s")
    tps = parsed.get("steady_tps")
    status = "ok" if record["valid"] else "INVALID"
    prefill_text = f"{prefill:.6f}s" if prefill is not None else "-"
    tps_text = f"{tps:.6f} tok/s" if tps is not None else "-"
    print(
        f"  rep{record['repetition']} {record['config_name']:<28} "
        f"prefill {prefill_text:>14} steady {tps_text:>18}  {status}",
        flush=True,
    )
    for error in record["errors"]:
        print(f"    ERROR: {error}", flush=True)
    if record["stderr_tail"] and not record["valid"]:
        tail = record["stderr_tail"].replace("\n", "\n      ")
        print(f"    stderr tail:\n      {tail}", flush=True)


def print_summary(summary: dict[str, Any], names: list[str]) -> None:
    print("\n" + "=" * 92)
    print(
        f"{'config':28} {'valid':>7} {'prefill s':>14} "
        f"{'steady tok/s':>16} {'range':>19} {'relative':>10}"
    )
    print("=" * 92)
    for name in names:
        cfg = summary["configs"][name]
        p = cfg["metrics"]["prefill_s"]
        t = cfg["metrics"]["steady_tps"]
        prefill = f"{p['median']:.6f}" if p else "-"
        tps = f"{t['median']:.6f}" if t else "-"
        spread = f"{t['min']:.6f}-{t['max']:.6f}" if t else "-"
        rel = cfg["relative_to_first_config"]
        relative = f"{rel:.4f}x" if rel is not None else "-"
        valid = f"{cfg['valid_runs']}/{cfg['attempted_runs']}"
        print(
            f"{name:28} {valid:>7} {prefill:>14} {tps:>16} "
            f"{spread:>19} {relative:>10}"
        )
    print("=" * 92)
    if summary["all_runs_valid"] and summary["all_outputs_exact"]:
        print("Every run succeeded and matched the exact token-ID/text oracle.")
    else:
        print("INVALID CAMPAIGN: failed runs or exact-output mismatches are present.")


def make_output_dir(requested: str | None) -> pathlib.Path:
    if requested:
        path = pathlib.Path(requested).expanduser()
        if not path.is_absolute():
            path = ROOT / path
    else:
        stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        path = ROOT / "bench-results" / f"{stamp}-{os.getpid()}"
    path.mkdir(parents=True, exist_ok=False)
    return path.resolve()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--configs",
        nargs="+",
        default=[""],
        help='environment deltas, e.g. "" "K3_PILOT=0 K3_MOE=cpu"',
    )
    ap.add_argument("--names", nargs="+", default=None)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument(
        "--order",
        choices=("fixed", "rotate"),
        default="fixed",
        help=(
            "configuration order within each repetition; rotate moves the "
            "first configuration to the end each repetition"
        ),
    )
    ap.add_argument("--tokens", type=int, default=4)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument(
        "--chat-no-thinking",
        action="store_true",
        help="pass supported K3 chat-template thinking=False mode to runner",
    )
    ap.add_argument(
        "--warmup-steps",
        type=int,
        default=1,
        help="decode passes omitted from steady-state TPS (default: 1)",
    )
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument(
        "--evict-flat-file-cache-dir",
        action="append",
        type=pathlib.Path,
        default=[],
        help=(
            "before every child, POSIX_FADV_DONTNEED all direct files in this "
            "directory; repeatable and recorded in each result"
        ),
    )
    ap.add_argument(
        "--output-dir",
        help="new directory for evidence; default: bench-results/<UTC>-<pid>",
    )
    ap.add_argument(
        "--expect-token-ids",
        help='exact completion oracle as JSON ("[1,2]") or "1,2"',
    )
    ap.add_argument("--expect-text", help="exact completion text oracle")
    ap.add_argument(
        "--keep-going",
        action="store_true",
        help="attempt later runs after a child process/capture failure",
    )
    ap.add_argument(
        "--runner",
        type=pathlib.Path,
        default=DEFAULT_RUNNER,
        help=argparse.SUPPRESS,
    )
    ap.add_argument(
        "--python",
        type=pathlib.Path,
        default=DEFAULT_PYTHON,
        help=argparse.SUPPRESS,
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.reps < 1:
        ap.error("--reps must be at least 1")
    if args.chat_no_thinking and not args.chat:
        ap.error("--chat-no-thinking requires --chat")
    if args.tokens < 1:
        ap.error("--tokens must be at least 1")
    if args.warmup_steps < 0:
        ap.error("--warmup-steps cannot be negative")
    if args.timeout <= 0:
        ap.error("--timeout must be positive")
    names = args.names or [c or "defaults" for c in args.configs]
    if len(names) != len(args.configs):
        ap.error("--names must have exactly one entry per --configs entry")
    if len(set(names)) != len(names):
        ap.error("--names must be unique")
    try:
        deltas = [parse_env_delta(spec) for spec in args.configs]
        expected_ids = parse_expected_ids(args.expect_token_ids)
        oracle_error = int8_head_oracle_error(
            deltas, expected_ids, args.expect_text
        )
        if oracle_error is not None:
            raise ValueError(oracle_error)
        output_dir = make_output_dir(args.output_dir)
    except (ValueError, FileExistsError) as exc:
        ap.error(str(exc))
    if not args.python.exists():
        ap.error(f"Python executable does not exist: {args.python}")
    if not args.runner.exists():
        ap.error(f"runner does not exist: {args.runner}")

    campaign = {
        "schema": SCHEMA,
        "record_type": "campaign",
        "created_at_utc": utc_now(),
        "output_dir": str(output_dir),
        "root": str(ROOT),
        "arguments": {
            "configs": args.configs,
            "names": names,
            "parsed_environment_deltas": deltas,
            "repetitions": args.reps,
            "order": args.order,
            "max_new_tokens": args.tokens,
            "prompt": args.prompt,
            "chat": args.chat,
            "chat_no_thinking": args.chat_no_thinking,
            "warmup_steps": args.warmup_steps,
            "timeout_s": args.timeout,
            "expected_completion_token_ids": expected_ids,
            "expected_completion_text": args.expect_text,
            "keep_going": args.keep_going,
            "evict_flat_file_cache_dirs": [
                str(path.expanduser()) for path in args.evict_flat_file_cache_dir
            ],
            "runner": str(args.runner),
            "python": str(args.python),
        },
        "base_performance_environment": relevant_env(dict(os.environ)),
        "system_at_start": system_state(args.python),
    }
    write_json(output_dir / "campaign.json", campaign)
    print(f"evidence: {output_dir}", flush=True)

    records: list[dict[str, Any]] = []
    oracle_ids = expected_ids
    oracle_text = args.expect_text
    stopped_early = False
    run_number = 0
    for rep in range(1, args.reps + 1):
        ordered_configs = list(zip(names, args.configs))
        if args.order == "rotate":
            offset = (rep - 1) % len(ordered_configs)
            ordered_configs = (
                ordered_configs[offset:] + ordered_configs[:offset]
            )
        for name, spec in ordered_configs:
            run_number += 1
            eviction_reports = [
                evict_flat_file_cache(path)
                for path in args.evict_flat_file_cache_dir
            ]
            for report in eviction_reports:
                print(
                    "  cache-isolation "
                    f"files={report['files']} "
                    f"elapsed={report['elapsed_ns']/1e9:.3f}s "
                    f"cached_delta={report['meminfo_delta'].get('Cached', 0)/1e9:+.3f}GB",
                    flush=True,
                )
            record = run_once(
                run_number=run_number,
                rep=rep,
                name=name,
                env_spec=spec,
                args=args,
                output_dir=output_dir,
                expected_ids=oracle_ids,
                expected_text=oracle_text,
            )
            record["file_cache_eviction_before"] = eviction_reports

            # The first valid reference-config run becomes the exact oracle.
            # Validate it against itself, then persist the amended result.
            if (
                oracle_ids is None
                and oracle_text is None
                and name == names[0]
                and record["valid"]
            ):
                oracle_ids = record["parsed"]["completion_token_ids"]
                oracle_text = record["parsed"]["completion_text"]
                record["expected_completion_token_ids"] = oracle_ids
                record["expected_completion_text"] = oracle_text
                record["output_match"] = True
            elif (
                oracle_ids is None
                and oracle_text is None
                and record["valid"]
            ):
                record["valid"] = False
                record["errors"].append(
                    "no exact-output oracle is available; a successful run of "
                    f"reference config {names[0]!r} must come first"
                )

            write_json(pathlib.Path(record["artifacts"]["result"]), record)
            records.append(record)
            append_jsonl(output_dir / "runs.jsonl", record)
            print_run(record)
            if not record["valid"] and not args.keep_going:
                stopped_early = True
                break
        if stopped_early:
            break

    summary = summarize(records, names)
    summary["stopped_early"] = stopped_early
    summary["exact_oracle"] = {
        "completion_token_ids": oracle_ids,
        "completion_text": oracle_text,
        "source": (
            "command_line"
            if expected_ids is not None or args.expect_text is not None
            else "first_valid_reference_run"
        ),
    }
    summary["system_at_end"] = system_state(args.python)
    write_json(output_dir / "summary.json", summary)
    print_summary(summary, names)
    print(f"raw evidence and summary: {output_dir}", flush=True)
    return 0 if summary["all_runs_valid"] and summary["all_outputs_exact"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
