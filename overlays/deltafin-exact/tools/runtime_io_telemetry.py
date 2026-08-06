#!/usr/bin/env python3
"""Fail-open Linux runtime I/O and memory evidence.

``rchar`` is reported as logical read activity. ``read_bytes`` is reported
separately as a physical-read approximation; it is never derived from or
substituted with ``rchar``. All public results contain JSON-native values only.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping


SCHEMA = "deltafin.runtime_io_telemetry.v1"
DELTA_SCHEMA = "deltafin.runtime_io_telemetry.delta.v1"
KIB = 1024

PROC_IO_FIELDS = (
    "rchar",
    "wchar",
    "syscr",
    "syscw",
    "read_bytes",
    "write_bytes",
    "cancelled_write_bytes",
)
MONOTONIC_PROC_IO_FIELDS = (
    "rchar",
    "wchar",
    "syscr",
    "syscw",
    "read_bytes",
    "write_bytes",
)
PROCESS_MEMORY_FIELDS = {
    "VmHWM": "vm_hwm_bytes",
    "VmRSS": "vm_rss_bytes",
    "VmSwap": "vm_swap_bytes",
}
SYSTEM_MEMORY_FIELDS = {
    "MemAvailable": "mem_available_bytes",
    "SwapTotal": "swap_total_bytes",
    "SwapFree": "swap_free_bytes",
}
CGROUP_IO_FIELDS = (
    "rbytes",
    "wbytes",
    "rios",
    "wios",
    "dbytes",
    "dios",
)
CGROUP_MEMORY_GAUGE_FILES = {
    "current_bytes": "memory.current",
    "peak_bytes": "memory.peak",
    "swap_current_bytes": "memory.swap.current",
}
CGROUP_MEMORY_STAT_FIELDS = (
    "anon",
    "file",
    "workingset_refault_file",
    "workingset_activate_file",
)
CGROUP_MEMORY_STAT_COUNTERS = (
    "workingset_refault_file",
    "workingset_activate_file",
)
IO_SEMANTICS = {
    "rchar": {
        "classification": "logical_read_activity",
        "is_physical_io": False,
        "description": (
            "Characters returned by read-like syscalls, including cache hits; "
            "not physical storage traffic."
        ),
    },
    "read_bytes": {
        "classification": "physical_read_bytes_approximation",
        "is_physical_io": True,
        "is_approximation": True,
        "description": (
            "Kernel-accounted bytes fetched from the storage layer; use as a "
            "physical I/O approximation, not an exact device-byte measure."
        ),
    },
}


def _error_text(exc: BaseException) -> str:
    message = str(exc).strip()
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


def _read_text(path: Path) -> tuple[str | None, str | None]:
    try:
        return path.read_text(encoding="utf-8", errors="replace"), None
    except Exception as exc:
        return None, _error_text(exc)


def _integer(value: str) -> int | None:
    try:
        parsed = int(value, 10)
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None


def parse_proc_io(text: str) -> dict[str, int | None]:
    """Parse ``/proc/<pid>/io``; malformed or absent fields become ``None``."""
    values: dict[str, int | None] = {field: None for field in PROC_IO_FIELDS}
    if not isinstance(text, str):
        return values
    for line in text.splitlines():
        key, separator, raw = line.partition(":")
        key = key.strip()
        if not separator or key not in values:
            continue
        values[key] = (
            _integer(raw.strip().split(maxsplit=1)[0])
            if raw.strip()
            else None
        )
    return values


def _scaled_bytes(raw: str) -> int | None:
    parts = raw.strip().split()
    if not parts:
        return None
    value = _integer(parts[0])
    if value is None:
        return None
    if len(parts) == 1:
        return value
    unit = parts[1].lower()
    factors = {
        "b": 1,
        "kb": KIB,
        "kib": KIB,
        "mb": KIB**2,
        "mib": KIB**2,
        "gb": KIB**3,
        "gib": KIB**3,
    }
    factor = factors.get(unit)
    return value * factor if factor is not None else None


def _parse_memory_fields(
    text: str, fields: Mapping[str, str]
) -> dict[str, int | None]:
    result = {output: None for output in fields.values()}
    if not isinstance(text, str):
        return result
    for line in text.splitlines():
        key, separator, raw = line.partition(":")
        source = key.strip()
        if separator and source in fields:
            result[fields[source]] = _scaled_bytes(raw)
    return result


def parse_proc_status(text: str) -> dict[str, int | None]:
    """Parse VmHWM, VmRSS, and VmSwap into bytes."""
    return _parse_memory_fields(text, PROCESS_MEMORY_FIELDS)


def parse_meminfo(text: str) -> dict[str, int | None]:
    """Parse MemAvailable, SwapTotal, and SwapFree into bytes."""
    return _parse_memory_fields(text, SYSTEM_MEMORY_FIELDS)


def parse_cgroup_io_stat(text: str) -> dict[str, Any]:
    """Parse cgroup v2 ``io.stat`` and sum counters across all devices."""
    devices: dict[str, dict[str, int]] = {}
    if isinstance(text, str):
        for line in text.splitlines():
            parts = line.split()
            if not parts or ":" not in parts[0]:
                continue
            device = parts[0]
            counters = devices.setdefault(device, {})
            for token in parts[1:]:
                key, separator, raw = token.partition("=")
                value = _integer(raw) if separator else None
                if value is None:
                    continue
                counters[key] = counters.get(key, 0) + value
    discovered = sorted(
        {key for counters in devices.values() for key in counters}
        | set(CGROUP_IO_FIELDS)
    )
    totals = {
        key: sum(counters.get(key, 0) for counters in devices.values())
        for key in discovered
    }
    return {
        "devices": devices,
        "totals": totals,
        "device_count": len(devices),
    }


def parse_cgroup_key_values(text: str) -> dict[str, int]:
    """Parse cgroup ``key value`` files, ignoring malformed counters."""
    values: dict[str, int] = {}
    if not isinstance(text, str):
        return values
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        value = _integer(parts[1])
        if value is not None:
            values[parts[0]] = value
    return values


def parse_cgroup_v2_path(text: str) -> str | None:
    """Return unified-hierarchy path from ``/proc/<pid>/cgroup``."""
    if not isinstance(text, str):
        return None
    for line in text.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
            path = parts[2].strip()
            return path if path.startswith("/") else None
    return None


def _section(source: Path, parser) -> dict[str, Any]:
    text, error = _read_text(source)
    if text is None:
        return {
            "available": False,
            "source": str(source),
            "error": error,
            "values": {},
        }
    try:
        values = parser(text)
    except Exception as exc:
        return {
            "available": False,
            "source": str(source),
            "error": _error_text(exc),
            "values": {},
        }
    missing = [key for key, value in values.items() if value is None]
    return {
        "available": True,
        "source": str(source),
        "error": None,
        "values": values,
        "missing_fields": missing,
    }


def _cgroup_section(pid_root: Path, cgroup_root: Path) -> dict[str, Any]:
    membership_path = pid_root / "cgroup"
    text, error = _read_text(membership_path)
    if text is None:
        return {
            "available": False,
            "membership_source": str(membership_path),
            "io_stat_source": None,
            "cgroup_path": None,
            "error": error,
            "devices": {},
            "totals": {},
            "device_count": 0,
        }
    relative = parse_cgroup_v2_path(text)
    if relative is None:
        return {
            "available": False,
            "membership_source": str(membership_path),
            "io_stat_source": None,
            "cgroup_path": None,
            "error": "cgroup v2 unified-hierarchy entry unavailable",
            "devices": {},
            "totals": {},
            "device_count": 0,
        }
    io_stat = cgroup_root / relative.lstrip("/") / "io.stat"
    stat_text, stat_error = _read_text(io_stat)
    if stat_text is None:
        return {
            "available": False,
            "membership_source": str(membership_path),
            "io_stat_source": str(io_stat),
            "cgroup_path": relative,
            "error": stat_error,
            "devices": {},
            "totals": {},
            "device_count": 0,
        }
    parsed = parse_cgroup_io_stat(stat_text)
    return {
        "available": True,
        "membership_source": str(membership_path),
        "io_stat_source": str(io_stat),
        "cgroup_path": relative,
        "error": None,
        **parsed,
        "semantics": {
            "rbytes": "cgroup v2 storage read-byte counter across devices",
            "totals": "sum of each counter across listed devices",
        },
    }


def _cgroup_scalar_section(source: Path) -> dict[str, Any]:
    text, error = _read_text(source)
    if text is None:
        return {
            "available": False,
            "source": str(source),
            "error": error,
            "value": None,
        }
    parts = text.split()
    value = _integer(parts[0]) if parts else None
    if value is None:
        return {
            "available": False,
            "source": str(source),
            "error": "invalid non-negative integer",
            "value": None,
        }
    return {
        "available": True,
        "source": str(source),
        "error": None,
        "value": value,
    }


def _cgroup_mapping_section(
    source: Path, *, required_fields: tuple[str, ...] = ()
) -> dict[str, Any]:
    text, error = _read_text(source)
    if text is None:
        return {
            "available": False,
            "source": str(source),
            "error": error,
            "values": {},
            "fields": {
                field: {
                    "available": False,
                    "value": None,
                    "error": error,
                }
                for field in required_fields
            },
            "missing_fields": list(required_fields),
        }
    try:
        values = parse_cgroup_key_values(text)
    except Exception as exc:
        parse_error = _error_text(exc)
        return {
            "available": False,
            "source": str(source),
            "error": parse_error,
            "values": {},
            "fields": {
                field: {
                    "available": False,
                    "value": None,
                    "error": parse_error,
                }
                for field in required_fields
            },
            "missing_fields": list(required_fields),
        }
    names = sorted(set(values) | set(required_fields))
    fields = {
        field: {
            "available": field in values,
            "value": values.get(field),
            "error": None if field in values else "field unavailable",
        }
        for field in names
    }
    return {
        "available": True,
        "source": str(source),
        "error": None,
        "values": values,
        "fields": fields,
        "missing_fields": [
            field for field in required_fields if field not in values
        ],
    }


def _unavailable_cgroup_memory(
    membership_path: Path, error: str
) -> dict[str, Any]:
    gauges = {
        name: {
            "available": False,
            "source": None,
            "error": error,
            "value": None,
        }
        for name in CGROUP_MEMORY_GAUGE_FILES
    }
    mapping = {
        "available": False,
        "source": None,
        "error": error,
        "values": {},
        "fields": {},
        "missing_fields": [],
    }
    return {
        "available": False,
        "membership_source": str(membership_path),
        "cgroup_path": None,
        "error": error,
        "values": {name: None for name in CGROUP_MEMORY_GAUGE_FILES},
        "gauges": gauges,
        "events": dict(mapping),
        "stat": {
            **mapping,
            "fields": {
                field: {
                    "available": False,
                    "value": None,
                    "error": error,
                }
                for field in CGROUP_MEMORY_STAT_FIELDS
            },
            "missing_fields": list(CGROUP_MEMORY_STAT_FIELDS),
        },
    }


def _cgroup_memory_section(
    pid_root: Path, cgroup_root: Path
) -> dict[str, Any]:
    membership_path = pid_root / "cgroup"
    text, error = _read_text(membership_path)
    if text is None:
        return _unavailable_cgroup_memory(membership_path, error or "unavailable")
    relative = parse_cgroup_v2_path(text)
    if relative is None:
        return _unavailable_cgroup_memory(
            membership_path,
            "cgroup v2 unified-hierarchy entry unavailable",
        )
    group_root = cgroup_root / relative.lstrip("/")
    gauges = {
        name: _cgroup_scalar_section(group_root / filename)
        for name, filename in CGROUP_MEMORY_GAUGE_FILES.items()
    }
    events = _cgroup_mapping_section(group_root / "memory.events")
    stat = _cgroup_mapping_section(
        group_root / "memory.stat",
        required_fields=CGROUP_MEMORY_STAT_FIELDS,
    )
    sections = (*gauges.values(), events, stat)
    available = any(section["available"] for section in sections)
    return {
        "available": available,
        "membership_source": str(membership_path),
        "cgroup_path": relative,
        "error": None if available else "all cgroup v2 memory sources unavailable",
        "values": {
            name: section["value"] for name, section in gauges.items()
        },
        "gauges": gauges,
        "events": events,
        "stat": stat,
        "semantics": {
            "current_bytes": "current cgroup memory usage",
            "peak_bytes": "peak cgroup memory usage since counter reset",
            "swap_current_bytes": "current cgroup swap usage",
            "events": "cgroup memory event counters",
            "stat": "cgroup memory accounting and workingset counters",
        },
    }


def _failed_snapshot(pid: int | None, error: str) -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "captured_at_unix_ns": time.time_ns(),
        "platform": sys.platform,
        "pid": pid,
        "available": False,
        "error": error,
        "process_io": {
            "available": False,
            "error": error,
            "values": {},
            "semantics": IO_SEMANTICS,
            "physical_read_approximation_counter": "read_bytes",
            "logical_read_activity_counter": "rchar",
        },
        "process_memory": {"available": False, "error": error, "values": {}},
        "system_memory": {"available": False, "error": error, "values": {}},
        "cgroup_v2_io": {
            "available": False,
            "error": error,
            "devices": {},
            "totals": {},
        },
        "cgroup_v2_memory": _unavailable_cgroup_memory(
            Path("/proc") / str(pid) / "cgroup", error
        ),
    }


def snapshot(
    pid: int | None = None,
    *,
    proc_root: str | os.PathLike[str] = "/proc",
    cgroup_root: str | os.PathLike[str] = "/sys/fs/cgroup",
) -> dict[str, Any]:
    """Capture fail-open JSON-safe process, host, and cgroup evidence."""
    try:
        selected_pid = os.getpid() if pid is None else int(pid)
        if selected_pid <= 0:
            raise ValueError("pid must be positive")
        proc = Path(proc_root)
        cgroup = Path(cgroup_root)
        pid_root = proc / str(selected_pid)
        process_io = _section(pid_root / "io", parse_proc_io)
        process_io["semantics"] = IO_SEMANTICS
        process_io["physical_read_approximation_counter"] = "read_bytes"
        process_io["logical_read_activity_counter"] = "rchar"
        process_memory = _section(pid_root / "status", parse_proc_status)
        system_memory = _section(proc / "meminfo", parse_meminfo)
        cgroup_io = _cgroup_section(pid_root, cgroup)
        cgroup_memory = _cgroup_memory_section(pid_root, cgroup)
        available = any(
            section.get("available") is True
            for section in (
                process_io,
                process_memory,
                system_memory,
                cgroup_io,
                cgroup_memory,
            )
        )
        return {
            "schema": SCHEMA,
            "captured_at_unix_ns": time.time_ns(),
            "platform": sys.platform,
            "pid": selected_pid,
            "available": available,
            "error": None if available else "all telemetry sources unavailable",
            "process_io": process_io,
            "process_memory": process_memory,
            "system_memory": system_memory,
            "cgroup_v2_io": cgroup_io,
            "cgroup_v2_memory": cgroup_memory,
        }
    except Exception as exc:
        safe_pid = pid if isinstance(pid, int) else None
        return _failed_snapshot(safe_pid, _error_text(exc))


def _nested(mapping: Any, *keys: str) -> Any:
    current = mapping
    for key in keys:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


def _monotonic_delta(before: Any, after: Any) -> dict[str, Any]:
    if type(before) is not int or type(after) is not int:
        return {
            "available": False,
            "before": before if type(before) is int else None,
            "after": after if type(after) is int else None,
            "delta": None,
            "reset_detected": False,
            "error": "counter unavailable at one or both endpoints",
        }
    reset = after < before
    return {
        "available": True,
        "before": before,
        "after": after,
        "delta": 0 if reset else after - before,
        "reset_detected": reset,
        "error": "counter decreased; delta clamped to zero" if reset else None,
    }


def _gauge_delta(before: Any, after: Any) -> dict[str, Any]:
    if type(before) is not int or type(after) is not int:
        return {
            "available": False,
            "before": before if type(before) is int else None,
            "after": after if type(after) is int else None,
            "change": None,
        }
    return {
        "available": True,
        "before": before,
        "after": after,
        "change": after - before,
    }


def delta(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """Return fail-open deltas without conflating logical and physical reads."""
    try:
        if not isinstance(before, Mapping) or not isinstance(after, Mapping):
            raise TypeError("before and after must be snapshot mappings")
        process_counters = {}
        for field in MONOTONIC_PROC_IO_FIELDS:
            result = _monotonic_delta(
                _nested(before, "process_io", "values", field),
                _nested(after, "process_io", "values", field),
            )
            if field in IO_SEMANTICS:
                result["semantics"] = IO_SEMANTICS[field]
            process_counters[field] = result

        cgroup_keys = sorted(
            set((_nested(before, "cgroup_v2_io", "totals") or {}).keys())
            | set((_nested(after, "cgroup_v2_io", "totals") or {}).keys())
            | set(CGROUP_IO_FIELDS)
        )
        cgroup_totals = {
            field: _monotonic_delta(
                _nested(before, "cgroup_v2_io", "totals", field),
                _nested(after, "cgroup_v2_io", "totals", field),
            )
            for field in cgroup_keys
        }

        process_memory = {
            output: _gauge_delta(
                _nested(before, "process_memory", "values", output),
                _nested(after, "process_memory", "values", output),
            )
            for output in PROCESS_MEMORY_FIELDS.values()
        }
        system_memory = {
            output: _gauge_delta(
                _nested(before, "system_memory", "values", output),
                _nested(after, "system_memory", "values", output),
            )
            for output in SYSTEM_MEMORY_FIELDS.values()
        }
        cgroup_memory_gauges = {
            output: _gauge_delta(
                _nested(before, "cgroup_v2_memory", "values", output),
                _nested(after, "cgroup_v2_memory", "values", output),
            )
            for output in CGROUP_MEMORY_GAUGE_FILES
        }
        before_events = _nested(before, "cgroup_v2_memory", "events", "values")
        after_events = _nested(after, "cgroup_v2_memory", "events", "values")
        event_keys = sorted(
            set(before_events.keys() if isinstance(before_events, Mapping) else ())
            | set(after_events.keys() if isinstance(after_events, Mapping) else ())
        )
        cgroup_memory_events = {
            field: _monotonic_delta(
                _nested(before, "cgroup_v2_memory", "events", "values", field),
                _nested(after, "cgroup_v2_memory", "events", "values", field),
            )
            for field in event_keys
        }
        cgroup_memory_stat = {
            field: (
                _monotonic_delta
                if field in CGROUP_MEMORY_STAT_COUNTERS
                else _gauge_delta
            )(
                _nested(before, "cgroup_v2_memory", "stat", "values", field),
                _nested(after, "cgroup_v2_memory", "stat", "values", field),
            )
            for field in CGROUP_MEMORY_STAT_FIELDS
        }
        return {
            "schema": DELTA_SCHEMA,
            "available": any(
                result["available"] for result in process_counters.values()
            )
            or any(result["available"] for result in cgroup_totals.values())
            or any(
                result["available"] for result in cgroup_memory_gauges.values()
            )
            or any(
                result["available"] for result in cgroup_memory_events.values()
            )
            or any(
                result["available"] for result in cgroup_memory_stat.values()
            ),
            "error": None,
            "pid_before": before.get("pid"),
            "pid_after": after.get("pid"),
            "process_io": {
                "counters": process_counters,
                "physical_read_approximation_counter": "read_bytes",
                "logical_read_activity_counter": "rchar",
            },
            "process_memory": process_memory,
            "system_memory": system_memory,
            "cgroup_v2_io": {"totals": cgroup_totals},
            "cgroup_v2_memory": {
                "gauges": cgroup_memory_gauges,
                "events": cgroup_memory_events,
                "stat": cgroup_memory_stat,
            },
        }
    except Exception as exc:
        return {
            "schema": DELTA_SCHEMA,
            "available": False,
            "error": _error_text(exc),
            "process_io": {"counters": {}},
            "process_memory": {},
            "system_memory": {},
            "cgroup_v2_io": {"totals": {}},
            "cgroup_v2_memory": {
                "gauges": {},
                "events": {},
                "stat": {},
            },
        }


__all__ = [
    "delta",
    "parse_cgroup_io_stat",
    "parse_cgroup_key_values",
    "parse_cgroup_v2_path",
    "parse_meminfo",
    "parse_proc_io",
    "parse_proc_status",
    "snapshot",
]
