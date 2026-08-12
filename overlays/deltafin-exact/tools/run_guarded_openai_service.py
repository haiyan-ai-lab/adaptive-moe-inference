#!/usr/bin/env python3
"""Fail-closed pre-exec guard for long-lived OpenAI cache benchmarks."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_guarded_model as model_guard


GUARD_SCHEMA = "deltafin.guarded-openai-service-preexec.v2"
TARGET = Path(__file__).with_name("long_service_cache_benchmark.py").resolve()
SERVICE_BASENAMES = frozenset(
    ("serve_openai.py", "long_service_cache_benchmark.py")
)


def _check_no_concurrent_service(proc_root):
    pids = []
    for pid, argv in model_guard._process_argvs(proc_root):
        if any(Path(arg).name in SERVICE_BASENAMES for arg in argv):
            pids.append(pid)
    if pids:
        raise model_guard.GuardFailure(
            "refusing to overlap another OpenAI/Kimi service; pids="
            + ",".join(pids),
            3,
        )
    return pids


def _build_guard_evidence(*, events_path, resources, process_scans):
    scans = list(process_scans)
    if len(scans) != 2 or not all(
        isinstance(scan, dict)
        and scan.get("clear") is True
        and scan.get("concurrent_openai_service_pids") == []
        for scan in scans
    ):
        raise model_guard.GuardFailure(
            "two clear OpenAI-aware process scans are required", 8
        )
    return {
        "schema": GUARD_SCHEMA,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
        "cgroup_path": resources["cgroup_path"],
        "memory_max_bytes": resources["memory_max_bytes"],
        "memory_swap_max_bytes": resources["memory_swap_max_bytes"],
        "mem_available_bytes": resources["mem_available_bytes"],
        "minimum_mem_available_bytes": model_guard.MINIMUM_MEM_AVAILABLE_BYTES,
        "guarded_runner_path": str(Path(__file__).resolve()),
        "resolved_service_runner_path": str(TARGET),
        "events_jsonl_path": str(Path(events_path).resolve()),
        "k3_environment_keys": sorted(
            key for key in os.environ if key.startswith("K3_")
        ),
        "process_scans": scans,
        "checks": {
            "protected_workload_clear": True,
            "concurrent_kimi_clear": True,
            "concurrent_openai_service_clear": True,
            "unrelated_same_uid_nvidia_uvm_clients_clear": True,
            "two_process_scans_clear": True,
            "lock_held": True,
        },
    }


def main(
    argv=None,
    *,
    proc_root=model_guard.PRODUCTION_PROC_ROOT,
    cgroup_root=model_guard.PRODUCTION_CGROUP_ROOT,
    lock_path=None,
):
    forbidden_overrides = sorted(
        model_guard.GUARD_PATH_OVERRIDE_ENV.intersection(os.environ)
    )
    if forbidden_overrides:
        sys.stderr.write(
            "guard path override is forbidden: "
            + ",".join(forbidden_overrides)
            + "\n"
        )
        return 2
    args = list(sys.argv[1:] if argv is None else argv)
    check_only = args == ["--check-only"]
    if "--check-only" in args and not check_only:
        sys.stderr.write("--check-only cannot be combined with service arguments\n")
        return 2
    if not check_only:
        try:
            events_path = model_guard._events_jsonl_path(args)
        except model_guard.GuardFailure as exc:
            sys.stderr.write(str(exc) + "\n")
            return exc.returncode
    else:
        events_path = None
    if not TARGET.is_file():
        sys.stderr.write(f"service benchmark runner is missing: {TARGET}\n")
        return 2

    lock_fd = None
    try:
        lock_fd = model_guard._acquire_lock(
            model_guard._production_lock_path()
            if lock_path is None
            else Path(lock_path)
        )
        proc_root = Path(proc_root)
        cgroup_root = Path(cgroup_root)
        first_process_scan = model_guard._check_processes(proc_root)
        first_process_scan = {
            **first_process_scan,
            "concurrent_openai_service_pids": (
                _check_no_concurrent_service(proc_root) or []
            ),
        }
        resources = model_guard._check_resources(proc_root, cgroup_root)
        second_process_scan = model_guard._check_processes(proc_root)
        second_process_scan = {
            **second_process_scan,
            "concurrent_openai_service_pids": (
                _check_no_concurrent_service(proc_root) or []
            ),
        }
    except model_guard.GuardFailure as exc:
        sys.stderr.write(str(exc) + "\n")
        if lock_fd is not None:
            os.close(lock_fd)
        return exc.returncode
    if check_only:
        sys.stderr.write("OpenAI service resource guard passed\n")
        os.close(lock_fd)
        return 0

    evidence = _build_guard_evidence(
        events_path=events_path,
        resources=resources,
        process_scans=(first_process_scan, second_process_scan),
    )
    try:
        model_guard._write_guard_evidence(
            events_path.with_name("guard.json"), evidence
        )
    except model_guard.GuardFailure as exc:
        sys.stderr.write(str(exc) + "\n")
        os.close(lock_fd)
        return exc.returncode
    os.execv(sys.executable, [sys.executable, str(TARGET), *args])
    raise AssertionError("os.execv unexpectedly returned")


if __name__ == "__main__":
    raise SystemExit(main())
