#!/usr/bin/env python3
"""Per-child process guard, then exec the real Deltafin model runner."""

from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile


GUARD_SCHEMA = "deltafin.guarded-model-preexec.v2"
MEMORY_MAX_BYTES = 96 * 1024**3
ALLOWED_MEMORY_MAX_GIB = frozenset((96, 100))
MINIMUM_MEM_AVAILABLE_BYTES = 64 * 1024**3
PRODUCTION_PROC_ROOT = Path("/proc")
PRODUCTION_CGROUP_ROOT = Path("/sys/fs/cgroup")
FUSER_PATH = Path("/usr/bin/fuser")
NVIDIA_UVM_TARGETS = frozenset(("/dev/nvidia-uvm", "/dev/nvidia-uvm-tools"))
GUARD_PATH_OVERRIDE_ENV = frozenset(
    (
        "DELTAFIN_GUARD_PROC_ROOT",
        "DELTAFIN_GUARD_CGROUP_ROOT",
        "DELTAFIN_MODEL_GUARD_LOCK",
    )
)
NVIDIA_UI_EXECUTABLES = frozenset(
    (
        "/usr/bin/Xorg",
        "/usr/bin/Xwayland",
        "/usr/bin/gnome-shell",
        "/usr/libexec/gnome-remote-desktop-daemon",
        "/usr/libexec/xdg-desktop-portal",
        "/usr/libexec/xdg-desktop-portal-gnome",
    )
)
MODEL_RUNNER_NAMES = frozenset(("kimi_run.py", "fixed_batch_decode.py"))


class GuardFailure(RuntimeError):
    def __init__(self, message, returncode):
        super().__init__(message)
        self.returncode = int(returncode)


def _parse_fuser_result(returncode, stdout, stderr):
    fields = stdout.split()
    if any(not field.isdigit() for field in fields):
        raise GuardFailure("fuser returned malformed NVIDIA UVM holder PIDs", 9)
    pids = tuple(sorted({int(field) for field in fields}))
    diagnostic = stderr.lower()
    fatal_markers = (
        "cannot ",
        "permission denied",
        "no such file",
        "invalid option",
        "usage:",
    )
    if any(marker in diagnostic for marker in fatal_markers):
        raise GuardFailure(
            "fuser NVIDIA UVM discovery failed: " + stderr.strip(),
            9,
        )
    if int(returncode) == 0 and not pids:
        raise GuardFailure("fuser reported access without holder PIDs", 9)
    if int(returncode) == 1 and not pids:
        return ()
    if int(returncode) != 0:
        detail = stderr.strip() or f"exit {returncode}"
        raise GuardFailure(f"fuser NVIDIA UVM discovery failed: {detail}", 9)
    return pids


def _production_lock_path():
    return Path(f"/tmp/deltafin-run-guarded-model-{os.getuid()}.lock")


def _acquire_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags, 0o600)
    except OSError as exc:
        raise GuardFailure(f"refusing unsafe model guard lock: {path}: {exc}", 3) from exc
    lock_stat = os.fstat(fd)
    if (
        not stat.S_ISREG(lock_stat.st_mode)
        or lock_stat.st_uid != os.getuid()
        or lock_stat.st_mode & 0o077
        or lock_stat.st_nlink != 1
    ):
        os.close(fd)
        raise GuardFailure(f"refusing unsafe model guard lock: {path}", 3)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise GuardFailure("refusing: model guard lock is held", 3) from exc
    os.set_inheritable(fd, True)
    return fd


def _process_argvs(root):
    unreadable = []
    try:
        entries = tuple(root.iterdir())
    except OSError as exc:
        raise GuardFailure(f"cannot enumerate process table: {root}: {exc}", 6) from exc
    for entry in entries:
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            raw = (entry / "cmdline").read_bytes()
        except FileNotFoundError:
            continue
        except PermissionError:
            unreadable.append(entry.name)
            continue
        if not raw:
            continue
        argv = [
            item.decode("utf-8", errors="replace")
            for item in raw.rstrip(b"\0").split(b"\0")
        ]
        yield entry.name, argv
    if unreadable:
        raise GuardFailure(
            "cannot inspect process table for pids: " + ",".join(unreadable),
            6,
        )


def _holds_nvidia_uvm(root, pid):
    process_root = root / str(pid)
    try:
        if process_root.stat().st_uid != os.getuid():
            return False
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise GuardFailure(
            f"cannot inspect NVIDIA UVM process owner for pid {pid}: {exc}",
            9,
        ) from exc
    fd_root = process_root / "fd"
    try:
        descriptors = tuple(fd_root.iterdir())
    except FileNotFoundError:
        return False
    except PermissionError as exc:
        raise GuardFailure(
            f"cannot inspect NVIDIA UVM descriptors for pid {pid}",
            9,
        ) from exc
    for descriptor in descriptors:
        try:
            target = os.readlink(descriptor)
        except FileNotFoundError:
            continue
        except PermissionError as exc:
            raise GuardFailure(
                f"cannot inspect NVIDIA UVM descriptor {descriptor}",
                9,
            ) from exc
        if target.removesuffix(" (deleted)") in NVIDIA_UVM_TARGETS:
            return True
    return False


def _fuser_visible_uvm_holder_pids():
    try:
        binary = FUSER_PATH.resolve(strict=True)
        binary_stat = binary.stat()
    except OSError as exc:
        raise GuardFailure(f"cannot validate fuser: {exc}", 9) from exc
    if (
        not stat.S_ISREG(binary_stat.st_mode)
        or binary_stat.st_uid != 0
        or binary_stat.st_mode & 0o022
    ):
        raise GuardFailure("fuser binary ownership or mode is unsafe", 9)
    for target in sorted(NVIDIA_UVM_TARGETS):
        try:
            target_stat = Path(target).stat()
        except OSError as exc:
            raise GuardFailure(f"cannot validate NVIDIA UVM device {target}: {exc}", 9) from exc
        if not stat.S_ISCHR(target_stat.st_mode):
            raise GuardFailure(f"NVIDIA UVM target is not a character device: {target}", 9)
    try:
        completed = subprocess.run(
            [str(binary), *sorted(NVIDIA_UVM_TARGETS)],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
            env={"LC_ALL": "C"},
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GuardFailure(f"fuser NVIDIA UVM discovery failed: {exc}", 9) from exc
    return _parse_fuser_result(
        completed.returncode,
        completed.stdout,
        completed.stderr,
    )


def _discover_uvm_holder_pids(root, process_pids):
    if Path(root).resolve() == PRODUCTION_PROC_ROOT:
        return {
            "pids": _fuser_visible_uvm_holder_pids(),
            "source": "fuser_visible_pids",
            "cross_uid_complete": os.geteuid() == 0,
        }
    holders = tuple(
        sorted(int(pid) for pid in process_pids if _holds_nvidia_uvm(root, pid))
    )
    return {
        "pids": holders,
        "source": "injected_proc_fd_scan",
        "cross_uid_complete": False,
    }


def _process_executable(root, pid):
    path = root / str(pid) / "exe"
    try:
        target = os.readlink(path)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise GuardFailure(
            f"cannot inspect process executable for pid {pid}: {exc}",
            9,
        ) from exc
    target = target.removesuffix(" (deleted)")
    if not target.startswith("/"):
        return None
    return str(Path(target).resolve())


def _process_starttime(root, pid):
    path = root / str(pid) / "stat"
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise GuardFailure(
            f"cannot inspect process starttime for pid {pid}: {exc}",
            9,
        ) from exc
    closing = raw.rfind(")")
    fields = raw[closing + 1 :].split() if closing >= 0 else []
    if len(fields) < 20 or not fields[19].isdigit():
        raise GuardFailure(f"malformed process stat for pid {pid}", 9)
    return int(fields[19])


def _process_identity(root, pid):
    first_starttime = _process_starttime(root, pid)
    if first_starttime is None:
        return None
    process_root = root / str(pid)
    try:
        owner_uid = process_root.stat().st_uid
        cgroup = (process_root / "cgroup").read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise GuardFailure(
            f"cannot inspect NVIDIA UVM process identity for pid {pid}: {exc}",
            9,
        ) from exc
    executable = _process_executable(root, pid)
    executable_dev = None
    executable_inode = None
    executable_mode = None
    executable_uid = None
    if executable is not None:
        try:
            executable_stat = Path(executable).stat()
        except OSError as exc:
            raise GuardFailure(
                f"cannot stat NVIDIA UVM executable for pid {pid}: {exc}",
                9,
            ) from exc
        executable_dev = executable_stat.st_dev
        executable_inode = executable_stat.st_ino
        executable_mode = executable_stat.st_mode
        executable_uid = executable_stat.st_uid
    second_starttime = _process_starttime(root, pid)
    if second_starttime is None:
        return None
    if second_starttime != first_starttime:
        raise GuardFailure(f"process identity changed during scan for pid {pid}", 9)
    return {
        "pid": int(pid),
        "starttime_ticks": first_starttime,
        "uid": owner_uid,
        "executable": executable,
        "executable_dev": executable_dev,
        "executable_inode": executable_inode,
        "executable_mode": executable_mode,
        "executable_uid": executable_uid,
        "cgroup": cgroup,
    }


def _is_allowed_ui_identity(identity):
    return (
        identity["uid"] == os.getuid()
        and identity["executable"] in NVIDIA_UI_EXECUTABLES
        and identity["executable_uid"] == 0
        and identity["executable_mode"] is not None
        and not identity["executable_mode"] & 0o022
    )


def _check_processes(root):
    protected_workload_pids = []
    model_pids = []
    uvm_clients = []
    allowed_uvm_clients = []
    foreign_uid_processes = 0
    visible_processes = 0
    protected_workload_markers = (
        *tuple(filter(None, os.environ.get("DELTAFIN_PROTECTED_PROCESS_MARKERS", "").split(","))),
    )
    processes = list(_process_argvs(root))
    for pid, argv in processes:
        visible_processes += 1
        try:
            if (root / str(pid)).stat().st_uid != os.getuid():
                foreign_uid_processes += 1
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise GuardFailure(
                f"cannot inspect process owner for pid {pid}: {exc}",
                6,
            ) from exc
        text = " ".join(argv).lower()
        if any(marker in text for marker in protected_workload_markers):
            protected_workload_pids.append(pid)
        if any(Path(arg).name in MODEL_RUNNER_NAMES for arg in argv):
            model_pids.append(pid)
    discovery = _discover_uvm_holder_pids(
        root,
        (pid for pid, _argv in processes),
    )
    for pid in discovery["pids"]:
        identity = _process_identity(root, pid)
        if identity is None:
            uvm_clients.append((str(pid), "identity-unavailable"))
            continue
        if _is_allowed_ui_identity(identity):
            allowed_uvm_clients.append(identity)
        else:
            uvm_clients.append(
                (str(pid), identity["executable"] or "unknown")
            )
    if protected_workload_pids:
        raise GuardFailure(
            "refusing to overlap protected workload; pids="
            + ",".join(protected_workload_pids),
            4,
        )
    if model_pids:
        raise GuardFailure(
            "refusing to overlap another kimi_run.py; pids="
            + ",".join(model_pids),
            3,
        )
    if uvm_clients:
        details = ",".join(f"{pid}:{name}" for pid, name in uvm_clients)
        raise GuardFailure(
            "refusing to overlap unrelated NVIDIA UVM client; pids=" + details,
            9,
        )
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "clear": True,
        "visible_process_count": visible_processes,
        "protected_workload_pids": [],
        "concurrent_kimi_pids": [],
        "blocked_uvm_clients": [],
        "allowed_ui_uvm_clients": allowed_uvm_clients,
        "uvm_visibility": {
            "scope": discovery["source"],
            "effective_uid": os.getuid(),
            "cross_uid_complete": discovery["cross_uid_complete"],
            "visible_holder_pids": list(discovery["pids"]),
            "foreign_uid_processes_not_fd_scanned": foreign_uid_processes,
        },
    }


def _read_text(path, label, returncode):
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise GuardFailure(f"cannot read {label}: {path}: {exc}", returncode) from exc


def _parse_mem_available(proc_root):
    text = _read_text(proc_root / "meminfo", "MemAvailable", 5)
    for line in text.splitlines():
        if not line.startswith("MemAvailable:"):
            continue
        fields = line.split()
        if len(fields) != 3 or fields[2].lower() != "kb" or not fields[1].isdigit():
            break
        return int(fields[1]) * 1024
    raise GuardFailure("MemAvailable is missing or malformed", 5)


def _parse_cgroup_path(proc_root):
    text = _read_text(proc_root / "self" / "cgroup", "cgroup v2 membership", 6)
    relative = None
    for line in text.splitlines():
        fields = line.split(":", 2)
        if len(fields) == 3 and fields[0] == "0" and fields[1] == "":
            relative = fields[2]
            break
    parts = Path(relative or "").parts
    if (
        not relative
        or not relative.startswith("/")
        or ".." in parts
        or relative == "/"
    ):
        raise GuardFailure("cgroup v2 membership path is missing or unsafe", 6)
    return relative


def _parse_cgroup_limit(path, label):
    text = _read_text(path, label, 6)
    if not text.isdigit():
        raise GuardFailure(f"{label} must be a finite integer: {text!r}", 6)
    return int(text)


def _configured_memory_max_bytes():
    raw = os.environ.get("K3_MEMORY_MAX_GIB", "96").strip()
    try:
        gib = int(raw)
    except ValueError as exc:
        raise GuardFailure("K3_MEMORY_MAX_GIB must be 96 or 100", 6) from exc
    if gib not in ALLOWED_MEMORY_MAX_GIB:
        raise GuardFailure("K3_MEMORY_MAX_GIB must be 96 or 100", 6)
    return gib * 1024**3


def _check_resources(proc_root, cgroup_root):
    mem_available = _parse_mem_available(proc_root)
    if mem_available < MINIMUM_MEM_AVAILABLE_BYTES:
        raise GuardFailure(
            f"MemAvailable below 64 GiB: {mem_available} bytes",
            5,
        )
    relative = _parse_cgroup_path(proc_root)
    group_root = cgroup_root / relative.lstrip("/")
    memory_max = _parse_cgroup_limit(group_root / "memory.max", "memory.max")
    swap_max = _parse_cgroup_limit(
        group_root / "memory.swap.max", "memory.swap.max"
    )
    expected_memory_max = _configured_memory_max_bytes()
    if memory_max != expected_memory_max:
        raise GuardFailure(
            "refusing without cgroup MemoryMax="
            f"{expected_memory_max // 1024**3}G: got {memory_max}",
            6,
        )
    if swap_max != 0:
        raise GuardFailure(
            f"refusing without cgroup memory.swap.max=0: got {swap_max}",
            6,
        )
    return {
        "cgroup_path": relative,
        "memory_max_bytes": memory_max,
        "memory_swap_max_bytes": swap_max,
        "mem_available_bytes": mem_available,
    }


def _events_jsonl_path(args):
    values = []
    for index, arg in enumerate(args):
        if arg == "--events-jsonl":
            if index + 1 >= len(args):
                raise GuardFailure("--events-jsonl requires a path", 2)
            values.append(args[index + 1])
        elif arg.startswith("--events-jsonl="):
            values.append(arg.split("=", 1)[1])
    if len(values) != 1 or not values[0]:
        raise GuardFailure(
            "exactly one --events-jsonl path is required for guard evidence",
            2,
        )
    return Path(values[0]).resolve()


def _build_guard_evidence(*, events_path, resources, target, process_scans):
    scans = list(process_scans)
    if len(scans) != 2 or not all(scan.get("clear") is True for scan in scans):
        raise GuardFailure("two clear process scans are required", 8)
    return {
        "schema": GUARD_SCHEMA,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
        "cgroup_path": resources["cgroup_path"],
        "memory_max_bytes": resources["memory_max_bytes"],
        "memory_swap_max_bytes": resources["memory_swap_max_bytes"],
        "mem_available_bytes": resources["mem_available_bytes"],
        "minimum_mem_available_bytes": MINIMUM_MEM_AVAILABLE_BYTES,
        "guarded_runner_path": str(Path(__file__).resolve()),
        "resolved_model_runner_path": str(Path(target).resolve()),
        "events_jsonl_path": str(Path(events_path).resolve()),
        "k3_environment_keys": sorted(
            key for key in os.environ if key.startswith("K3_")
        ),
        "process_scans": scans,
        "checks": {
            "protected_workload_clear": True,
            "concurrent_kimi_clear": True,
            "unrelated_same_uid_nvidia_uvm_clients_clear": True,
            "two_process_scans_clear": True,
            "lock_held": True,
        },
    }


def _write_guard_evidence(path, evidence):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        fd, temporary_text = tempfile.mkstemp(
            prefix=f".{path.name}.tmp.", dir=path.parent
        )
        temporary = Path(temporary_text)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(evidence, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise GuardFailure(f"refusing to overwrite guard evidence: {path}", 8) from exc
        directory_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except GuardFailure:
        raise
    except OSError as exc:
        raise GuardFailure(f"cannot persist guard evidence {path}: {exc}", 8) from exc
    finally:
        if temporary is not None:
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass


def main(
    argv=None,
    *,
    proc_root=PRODUCTION_PROC_ROOT,
    cgroup_root=PRODUCTION_CGROUP_ROOT,
    lock_path=None,
    process_check=None,
    target=None,
):
    forbidden_overrides = sorted(GUARD_PATH_OVERRIDE_ENV.intersection(os.environ))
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
        sys.stderr.write("--check-only cannot be combined with model arguments\n")
        return 2
    if not check_only:
        try:
            events_path = _events_jsonl_path(args)
        except GuardFailure as exc:
            sys.stderr.write(str(exc) + "\n")
            return exc.returncode
    else:
        events_path = None
    target = (
        Path(__file__).with_name("kimi_run.py").resolve()
        if target is None else Path(target).resolve()
    )
    if not check_only and not target.is_file():
        sys.stderr.write(f"model runner is missing: {target}\n")
        return 2
    lock_fd = None
    try:
        lock_fd = _acquire_lock(
            _production_lock_path() if lock_path is None else Path(lock_path)
        )
        proc_root = Path(proc_root)
        cgroup_root = Path(cgroup_root)
        check_processes = _check_processes if process_check is None else process_check
        first_process_scan = check_processes(proc_root)
        resources = _check_resources(proc_root, cgroup_root)
        second_process_scan = check_processes(proc_root)
    except GuardFailure as exc:
        sys.stderr.write(str(exc) + "\n")
        if lock_fd is not None:
            os.close(lock_fd)
        return exc.returncode
    if check_only:
        sys.stderr.write("resource guard passed\n")
        os.close(lock_fd)
        return 0
    evidence = _build_guard_evidence(
        events_path=events_path,
        resources=resources,
        target=target,
        process_scans=(first_process_scan, second_process_scan),
    )
    try:
        _write_guard_evidence(events_path.with_name("guard.json"), evidence)
    except GuardFailure as exc:
        sys.stderr.write(str(exc) + "\n")
        os.close(lock_fd)
        return exc.returncode
    # Inheritable lock remains held by the exact same process across exec.
    os.execv(sys.executable, [sys.executable, str(target), *args])
    raise AssertionError("os.execv unexpectedly returned")


if __name__ == "__main__":
    raise SystemExit(main())
