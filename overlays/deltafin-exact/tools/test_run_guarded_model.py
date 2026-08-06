#!/usr/bin/env python3
"""GPU-free process-gate tests for guarded model child runner."""

from contextlib import redirect_stderr
import fcntl
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


RUNNER = Path(__file__).with_name("run_guarded_model.py")
sys.path.insert(0, str(RUNNER.parent))
import run_guarded_model as guard  # noqa: E402

MEMORY_MAX_BYTES = 96 * 1024**3
MINIMUM_MEM_AVAILABLE_BYTES = 64 * 1024**3


def _write_cmdline(proc_root, pid, *argv):
    path = proc_root / str(pid)
    path.mkdir()
    (path / "cmdline").write_bytes(b"\0".join(arg.encode() for arg in argv) + b"\0")


def _mark_nvidia_uvm_client(proc_root, pid, fd=7):
    fd_root = proc_root / str(pid) / "fd"
    fd_root.mkdir()
    (fd_root / str(fd)).symlink_to("/dev/nvidia-uvm")


def _mark_process_executable(proc_root, pid, executable):
    (proc_root / str(pid) / "exe").symlink_to(Path(executable).resolve())


def _write_process_identity_files(proc_root, pid, *, starttime=12345):
    process_root = proc_root / str(pid)
    stat_fields = ["S", *("0" for _ in range(18)), str(starttime)]
    (process_root / "stat").write_text(
        f"{pid} (test process) " + " ".join(stat_fields) + "\n",
        encoding="utf-8",
    )
    (process_root / "cgroup").write_text(
        f"0::/user.slice/user-{os.getuid()}.slice/test.service\n",
        encoding="utf-8",
    )


def _write_resources(
    root,
    *,
    available_bytes=MINIMUM_MEM_AVAILABLE_BYTES,
    memory_max=MEMORY_MAX_BYTES,
    swap_max=0,
    cgroup_path="/user.slice/deltafin.service",
):
    proc_root = root / "proc"
    proc_root.mkdir()
    (proc_root / "meminfo").write_text(
        f"MemAvailable: {available_bytes // 1024} kB\n",
        encoding="utf-8",
    )
    self_dir = proc_root / "self"
    self_dir.mkdir()
    (self_dir / "cgroup").write_text(
        f"0::{cgroup_path}\n",
        encoding="utf-8",
    )
    cgroup_root = root / "cgroup"
    group_dir = cgroup_root / cgroup_path.lstrip("/")
    group_dir.mkdir(parents=True)
    (group_dir / "memory.max").write_text(f"{memory_max}\n", encoding="utf-8")
    (group_dir / "memory.swap.max").write_text(f"{swap_max}\n", encoding="utf-8")
    return proc_root, cgroup_root


class GuardedModelRunnerTests(unittest.TestCase):
    def run_check(self, proc_root, cgroup_root, lock_path):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            returncode = guard.main(
                ["--check-only"],
                proc_root=proc_root,
                cgroup_root=cgroup_root,
                lock_path=lock_path,
            )
        return subprocess.CompletedProcess(
            args=[str(RUNNER), "--check-only"],
            returncode=returncode,
            stdout="",
            stderr=stderr.getvalue(),
        )

    def test_clean_fake_process_table_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_root, cgroup_root = _write_resources(root)
            result = self.run_check(proc_root, cgroup_root, root / "guard.lock")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("resource guard passed", result.stderr)

    def test_full93_memory_max_override_is_honored(self):
        full93_memory_max_bytes = 100 * 1024**3
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_root, cgroup_root = _write_resources(
                root,
                memory_max=full93_memory_max_bytes,
            )
            with (
                mock.patch.object(guard, "MEMORY_MAX_GIB", 100),
                mock.patch.object(
                    guard,
                    "MEMORY_MAX_BYTES",
                    full93_memory_max_bytes,
                ),
            ):
                result = self.run_check(
                    proc_root,
                    cgroup_root,
                    root / "guard.lock",
                )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_memory_max_override_is_loaded_from_environment(self):
        env = dict(os.environ)
        env["DELTAFIN_MEMORY_MAX_GIB"] = "100"
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import run_guarded_model as guard; "
                    "print(guard.MEMORY_MAX_GIB, guard.MEMORY_MAX_BYTES)"
                ),
            ],
            check=False,
            capture_output=True,
            text=True,
            cwd=RUNNER.parent,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), f"100 {100 * 1024**3}")

    def test_memory_max_override_rejects_values_outside_release_contract(self):
        for value in ("0", "95", "101", "-1"):
            with self.subTest(value=value):
                env = dict(os.environ)
                env["DELTAFIN_MEMORY_MAX_GIB"] = value
                result = subprocess.run(
                    [sys.executable, "-c", "import run_guarded_model"],
                    check=False,
                    capture_output=True,
                    text=True,
                    cwd=RUNNER.parent,
                    env=env,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(
                    "DELTAFIN_MEMORY_MAX_GIB must be 96 or 100",
                    result.stderr,
                )

    def test_missing_process_table_fails_closed_without_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _proc_root, cgroup_root = _write_resources(root)
            missing_proc_root = root / "missing-proc"
            result = self.run_check(
                missing_proc_root,
                cgroup_root,
                root / "guard.lock",
            )
        self.assertEqual(result.returncode, 6)
        self.assertIn("cannot enumerate process table", result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_production_cli_rejects_guard_path_environment_overrides(self):
        override_names = (
            "DELTAFIN_GUARD_PROC_ROOT",
            "DELTAFIN_GUARD_CGROUP_ROOT",
            "DELTAFIN_MODEL_GUARD_LOCK",
        )
        for name in override_names:
            with self.subTest(name=name):
                env = dict(os.environ)
                env[name] = "/tmp/attacker-controlled"
                result = subprocess.run(
                    [sys.executable, str(RUNNER), "--check-only"],
                    check=False,
                    capture_output=True,
                    text=True,
                    env=env,
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("guard path override is forbidden", result.stderr)
                self.assertIn(name, result.stderr)

    def test_protected_audio_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_root, cgroup_root = _write_resources(root)
            _write_cmdline(proc_root, 101, "python3", "/protected/workload/protected-job")
            with mock.patch.dict(
                os.environ,
                {"DELTAFIN_PROTECTED_PROCESS_MARKERS": "protected-job"},
            ):
                result = self.run_check(proc_root, cgroup_root, root / "guard.lock")
        self.assertEqual(result.returncode, 4)
        self.assertIn("protected audio generation", result.stderr)

    def test_existing_model_runner_fails_closed_without_self_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_root, cgroup_root = _write_resources(root)
            _write_cmdline(proc_root, 102, "python3", "/repo/tools/kimi_run.py")
            result = self.run_check(proc_root, cgroup_root, root / "guard.lock")
            self.assertEqual(result.returncode, 3)
            self.assertIn("another kimi_run.py", result.stderr)

            (proc_root / "102" / "cmdline").write_bytes(
                b"python3\0/repo/tools/run_guarded_model.py\0--check-only\0"
            )
            clean = self.run_check(proc_root, cgroup_root, root / "guard.lock")
        self.assertEqual(clean.returncode, 0, clean.stderr)

    def test_unrelated_nvidia_uvm_compute_client_fails_before_model_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_root, cgroup_root = _write_resources(root)
            _write_cmdline(
                proc_root,
                104,
                "python3",
                "launch.py",
                "--api",
            )
            _mark_nvidia_uvm_client(proc_root, 104)
            result = self.run_check(proc_root, cgroup_root, root / "guard.lock")
        self.assertEqual(result.returncode, 9)
        self.assertIn("unrelated NVIDIA UVM client", result.stderr)
        self.assertIn("104", result.stderr)

    def test_known_desktop_uvm_client_does_not_block_model_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_root, cgroup_root = _write_resources(root)
            desktop_executable = str(Path("/bin/sh").resolve())
            _write_cmdline(
                proc_root,
                105,
                desktop_executable,
            )
            _mark_process_executable(
                proc_root,
                105,
                desktop_executable,
            )
            _write_process_identity_files(proc_root, 105)
            _mark_nvidia_uvm_client(proc_root, 105)
            with mock.patch.object(
                guard,
                "NVIDIA_UI_EXECUTABLES",
                frozenset((desktop_executable,)),
            ):
                result = self.run_check(proc_root, cgroup_root, root / "guard.lock")
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_clear_process_snapshot_binds_allowed_client_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_root, _cgroup_root = _write_resources(root)
            desktop_executable = str(Path("/bin/sh").resolve())
            _write_cmdline(
                proc_root,
                108,
                desktop_executable,
            )
            _mark_process_executable(
                proc_root,
                108,
                desktop_executable,
            )
            _write_process_identity_files(proc_root, 108, starttime=67890)
            _mark_nvidia_uvm_client(proc_root, 108)
            with mock.patch.object(
                guard,
                "NVIDIA_UI_EXECUTABLES",
                frozenset((desktop_executable,)),
            ):
                snapshot = guard._check_processes(proc_root)
        client = snapshot["allowed_ui_uvm_clients"][0]
        self.assertEqual(client["pid"], 108)
        self.assertEqual(client["starttime_ticks"], 67890)
        self.assertEqual(client["uid"], os.getuid())
        self.assertEqual(
            client["executable"],
            desktop_executable,
        )
        self.assertIsInstance(client["executable_inode"], int)
        self.assertIn("test.service", client["cgroup"])

    def test_desktop_argv_zero_spoof_does_not_bypass_uvm_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_root, cgroup_root = _write_resources(root)
            _write_cmdline(
                proc_root,
                106,
                "/usr/libexec/gnome-remote-desktop-daemon",
            )
            _mark_process_executable(proc_root, 106, sys.executable)
            _mark_nvidia_uvm_client(proc_root, 106)
            result = self.run_check(proc_root, cgroup_root, root / "guard.lock")
        self.assertEqual(result.returncode, 9)
        self.assertIn("unrelated NVIDIA UVM client", result.stderr)
        self.assertIn("106", result.stderr)

    def test_second_process_scan_blocks_client_created_after_resource_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_root, cgroup_root = _write_resources(root)
            calls = []

            def process_check(path):
                calls.append(len(calls) + 1)
                if len(calls) == 2:
                    _write_cmdline(path, 107, "python3", "late-gpu-client.py")
                    _mark_process_executable(path, 107, sys.executable)
                    _mark_nvidia_uvm_client(path, 107)
                return guard._check_processes(path)

            stderr = io.StringIO()
            with redirect_stderr(stderr):
                returncode = guard.main(
                    ["--check-only"],
                    proc_root=proc_root,
                    cgroup_root=cgroup_root,
                    lock_path=root / "guard.lock",
                    process_check=process_check,
                )
        self.assertEqual(calls, [1, 2])
        self.assertEqual(returncode, 9)
        self.assertIn("107", stderr.getvalue())

    def test_fuser_success_requires_numeric_holder_pids(self):
        self.assertEqual(
            guard._parse_fuser_result(0, " 5045 5292\n", "/dev/nvidia-uvm: mm\n"),
            (5045, 5292),
        )
        with self.assertRaises(guard.GuardFailure):
            guard._parse_fuser_result(0, "", "/dev/nvidia-uvm:\n")

    def test_fuser_no_holder_result_rejects_fatal_diagnostics(self):
        self.assertEqual(
            guard._parse_fuser_result(
                1,
                "",
                "/dev/nvidia-uvm:\n/dev/nvidia-uvm-tools:\n",
            ),
            (),
        )
        with self.assertRaises(guard.GuardFailure):
            guard._parse_fuser_result(
                1,
                "",
                "Cannot stat /dev/nvidia-uvm: Permission denied\n",
            )

    def test_guard_lock_rejects_second_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_root, cgroup_root = _write_resources(root)
            lock_path = root / "guard.lock"
            lock_path.touch(mode=0o600)
            with lock_path.open("a+b") as held:
                fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                result = self.run_check(proc_root, cgroup_root, lock_path)
        self.assertEqual(result.returncode, 3)
        self.assertIn("model guard lock is held", result.stderr)

    def test_guard_lock_rejects_symbolic_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_root, cgroup_root = _write_resources(root)
            target = root / "lock-target"
            target.write_text("do not follow\n", encoding="utf-8")
            lock_path = root / "guard.lock"
            lock_path.symlink_to(target)
            result = self.run_check(proc_root, cgroup_root, lock_path)
        self.assertEqual(result.returncode, 3)
        self.assertIn("unsafe model guard lock", result.stderr)

    def test_production_path_execs_real_runner_and_keeps_lock_inheritable(self):
        source = RUNNER.read_text(encoding="utf-8")
        self.assertIn('Path(__file__).with_name("kimi_run.py")', source)
        self.assertIn("os.set_inheritable", source)
        self.assertIn("os.execv", source)
        self.assertIn("subprocess.run", source)

    def test_immediate_resource_contract_failures_close_child(self):
        cases = (
            (MINIMUM_MEM_AVAILABLE_BYTES - 1024, MEMORY_MAX_BYTES, 0, 5,
             "MemAvailable below 64 GiB"),
            (MINIMUM_MEM_AVAILABLE_BYTES, MEMORY_MAX_BYTES - 1, 0, 6,
             "MemoryMax=96G"),
            (MINIMUM_MEM_AVAILABLE_BYTES, MEMORY_MAX_BYTES, 4096, 6,
             "memory.swap.max=0"),
        )
        for available, memory_max, swap_max, code, marker in cases:
            with self.subTest(marker=marker), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                proc_root, cgroup_root = _write_resources(
                    root,
                    available_bytes=available,
                    memory_max=memory_max,
                    swap_max=swap_max,
                )
                result = self.run_check(proc_root, cgroup_root, root / "guard.lock")
                self.assertEqual(result.returncode, code)
                self.assertIn(marker, result.stderr)

    def test_guard_evidence_schema_is_complete_and_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc_root, cgroup_root = _write_resources(root)
            resources = guard._check_resources(proc_root, cgroup_root)

            events = root / "run-001" / "events.jsonl"
            events.parent.mkdir()
            target = RUNNER.with_name("kimi_run.py").resolve()
            process_scans = [
                guard._check_processes(proc_root),
                guard._check_processes(proc_root),
            ]
            evidence = guard._build_guard_evidence(
                events_path=events,
                resources=resources,
                target=target,
                process_scans=process_scans,
            )
            guard_path = events.with_name("guard.json")
            guard._write_guard_evidence(guard_path, evidence)
            payload = json.loads(guard_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema"], "deltafin.guarded-model-preexec.v2")
            self.assertEqual(payload["cgroup_path"], "/user.slice/deltafin.service")
            self.assertEqual(payload["memory_max_bytes"], MEMORY_MAX_BYTES)
            self.assertEqual(payload["memory_swap_max_bytes"], 0)
            self.assertGreaterEqual(
                payload["mem_available_bytes"], MINIMUM_MEM_AVAILABLE_BYTES
            )
            self.assertEqual(payload["events_jsonl_path"], str(events.resolve()))
            self.assertEqual(payload["guarded_runner_path"], str(RUNNER.resolve()))
            self.assertEqual(payload["resolved_model_runner_path"], str(target))
            self.assertEqual(
                payload["k3_environment_keys"],
                sorted(key for key in os.environ if key.startswith("K3_")),
            )
            self.assertTrue(payload["checks"]["two_process_scans_clear"])
            self.assertTrue(
                payload["checks"]["unrelated_same_uid_nvidia_uvm_clients_clear"]
            )
            self.assertEqual(len(payload["process_scans"]), 2)
            for scan in payload["process_scans"]:
                self.assertTrue(scan["clear"])
                self.assertEqual(
                    scan["uvm_visibility"]["scope"],
                    "injected_proc_fd_scan",
                )
                self.assertFalse(
                    scan["uvm_visibility"]["cross_uid_complete"]
                )
            with self.assertRaises(guard.GuardFailure):
                guard._write_guard_evidence(guard_path, {"schema": "corrupt"})
            self.assertEqual(
                json.loads(guard_path.read_text(encoding="utf-8")), payload
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
