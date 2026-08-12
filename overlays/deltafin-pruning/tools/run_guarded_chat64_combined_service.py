#!/usr/bin/env python3
"""Fail-closed pre-exec guard for chat64 combined-service discovery."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_guarded_model as model_guard


SCHEMA = "deltafin.guarded-chat64-combined-service-preexec.v1"
TARGET = Path(__file__).with_name("chat64_combined_service_benchmark.py").resolve()
SERVICE_BASENAMES = frozenset(("serve_openai.py", TARGET.name))


def _check_no_service(proc_root):
    pids = []
    for pid, argv in model_guard._process_argvs(proc_root):
        if any(Path(arg).name in SERVICE_BASENAMES for arg in argv):
            pids.append(pid)
    if pids:
        raise model_guard.GuardFailure(
            "refusing to overlap another OpenAI/Kimi service; pids=" + ",".join(pids), 3
        )
    return pids


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        events_path = model_guard._events_jsonl_path(args)
        lock_fd = model_guard._acquire_lock(model_guard._production_lock_path())
        first = model_guard._check_processes(model_guard.PRODUCTION_PROC_ROOT)
        first = {**first, "concurrent_service_pids": _check_no_service(model_guard.PRODUCTION_PROC_ROOT)}
        resources = model_guard._check_resources(
            model_guard.PRODUCTION_PROC_ROOT, model_guard.PRODUCTION_CGROUP_ROOT
        )
        second = model_guard._check_processes(model_guard.PRODUCTION_PROC_ROOT)
        second = {**second, "concurrent_service_pids": _check_no_service(model_guard.PRODUCTION_PROC_ROOT)}
    except model_guard.GuardFailure as exc:
        sys.stderr.write(str(exc) + "\n")
        if "lock_fd" in locals():
            os.close(lock_fd)
        return exc.returncode
    evidence = {
        "schema": SCHEMA,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
        "cgroup_path": resources["cgroup_path"],
        "memory_max_bytes": resources["memory_max_bytes"],
        "memory_swap_max_bytes": resources["memory_swap_max_bytes"],
        "mem_available_bytes": resources["mem_available_bytes"],
        "guarded_runner_path": str(Path(__file__).resolve()),
        "resolved_service_runner_path": str(TARGET),
        "events_jsonl_path": str(Path(events_path).resolve()),
        "process_scans": [first, second],
        "checks": {
            "protected_workload_clear": True,
            "concurrent_kimi_clear": True,
            "concurrent_service_clear": True,
            "unrelated_same_uid_nvidia_uvm_clients_clear": True,
            "lock_held": True,
        },
    }
    try:
        model_guard._write_guard_evidence(events_path.with_name("guard.json"), evidence)
    except model_guard.GuardFailure as exc:
        sys.stderr.write(str(exc) + "\n")
        os.close(lock_fd)
        return exc.returncode
    os.execv(sys.executable, [sys.executable, str(TARGET), *args])
    raise AssertionError("os.execv unexpectedly returned")


if __name__ == "__main__":
    raise SystemExit(main())
