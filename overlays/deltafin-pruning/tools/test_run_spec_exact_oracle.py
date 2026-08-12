#!/usr/bin/env python3
"""CPU-only behavior tests for exact-spec campaign planning."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("run_spec_exact_oracle.sh")
TOOLS = SCRIPT.parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import spec_exact_oracle as oracle  # noqa: E402
import spec_exact_result as exact_result  # noqa: E402
from test_spec_exact_result import (  # noqa: E402
    _events as exact_case_events,
    _reference as exact_reference,
    _reference_events as exact_reference_events,
)


class SpecExactRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.root = Path(self.tempdir.name)
        self.output = self.root / "campaign"
        self.proc_root = self.root / "proc"
        self.proc_root.mkdir()
        self.meminfo = self.root / "meminfo"
        self.meminfo.write_text(
            "MemTotal: 131072000 kB\nMemAvailable: 67108864 kB\n",
            encoding="utf-8",
        )
        self.swap_max = self.root / "memory.swap.max"
        self.swap_max.write_text("0\n", encoding="utf-8")
        self.fake_df = self.root / "df"
        self.fake_df.write_text(
            "#!/usr/bin/env bash\n"
            "printf 'Filesystem 1024-blocks Used Available Capacity Mounted on\\n'\n"
            "printf 'fake 209715200 1 209715199 1%% /\\n'\n",
            encoding="utf-8",
        )
        self.fake_df.chmod(0o755)

    def run_script(self, *extra):
        env = dict(os.environ)
        env.update(
            {
                "DELTAFIN_PYTHON": sys.executable,
                "SPEC_EXACT_PROC_ROOT": str(self.proc_root),
                "SPEC_EXACT_MEMINFO_PATH": str(self.meminfo),
                "SPEC_EXACT_SWAP_MAX_PATH": str(self.swap_max),
                "SPEC_EXACT_DF_BIN": str(self.fake_df),
                "DELTAFIN_PROTECTED_PROCESS_PATTERN": "protected-job",
            }
        )
        return subprocess.run(
            [
                "bash",
                str(SCRIPT),
                "--dry-run",
                "--output-dir",
                str(self.output),
                "--prompt",
                "The capital of France is",
                *extra,
            ],
            check=False,
            capture_output=True,
            text=True,
            env=env,
        )

    def test_shell_syntax(self):
        result = subprocess.run(
            ["bash", "-n", str(SCRIPT)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_non_dry_run_is_disabled_before_any_python_execution(self):
        marker = self.root / "python-was-called"
        sentinel = self.root / "python-sentinel"
        sentinel.write_text(
            "#!/usr/bin/env bash\n" f"touch {marker!s}\n",
            encoding="utf-8",
        )
        sentinel.chmod(0o755)
        env = dict(os.environ)
        env["DELTAFIN_PYTHON"] = str(sentinel)

        result = subprocess.run(
            [
                "bash",
                str(SCRIPT),
                "--output-dir",
                str(self.output),
                "--prompt",
                "do not execute",
            ],
            check=False,
            capture_output=True,
            text=True,
            env=env,
        )

        self.assertEqual(result.returncode, 2)
        self.assertIn("model execution disabled", result.stderr)
        self.assertFalse(marker.exists())
        self.assertFalse(self.output.exists())

    def add_process(self, pid, command):
        process = self.proc_root / str(pid)
        process.mkdir()
        process.joinpath("cmdline").write_bytes(
            b"\0".join(part.encode("utf-8") for part in command) + b"\0"
        )

    def write_reference_manifest(self, token_count=19):
        reference_path = self.root / "reference.json"
        manifest_path = self.root / "manifest.json"
        reference = exact_reference()
        reference["token_ids"] = list(range(100, 100 + token_count))
        reference_path.write_text(json.dumps(reference), encoding="utf-8")
        manifest = oracle.build_manifest(reference)
        manifest_path.write_text(
            json.dumps(manifest),
            encoding="utf-8",
        )
        return reference_path, manifest_path

    def test_dry_run_generates_ordered_independent_exact_run_plan(self):
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)

        plan = json.loads((self.output / "plan.json").read_text(encoding="utf-8"))
        expected_cases = [
            f"t{verify_t}-{outcome}"
            for verify_t in (2, 4, 8)
            for outcome in ("full", "miss0", "mid", "last")
        ]
        self.assertEqual(
            [run["run_id"] for run in plan["runs"]],
            ["seq-t1-reference"]
            + [f"{case_id}-replay" for case_id in expected_cases]
            + [f"{case_id}-rerun" for case_id in expected_cases],
        )
        fixed = plan["fixed_environment"]
        self.assertEqual(fixed["K3_DEV"], "cuda")
        self.assertEqual(fixed["K3_CUDA_EXPERT_CACHE"], "368")
        self.assertEqual(fixed["K3_CUDA_GROUP_SIZE"], "0")
        self.assertEqual(fixed["K3_SPINE_STREAM_NOCACHE"], "1")
        self.assertEqual(fixed["K3_CUDA_STAGE_SLOTS"], "1")
        self.assertEqual(fixed["K3_CUDA_UPLOAD_STREAM"], "0")
        self.assertEqual(plan["outer_systemd"]["required_property"], "MemorySwapMax=0")
        self.assertFalse(plan["execution_supported"])
        contract = plan["safe_executor_design"]
        self.assertTrue(contract["design_only"])
        self.assertFalse(contract["runtime_guarantees_provided"])
        self.assertTrue(contract["require_env_is_not_preflight"])
        self.assertEqual(contract["scheduling"], "serialized-one-run-at-a-time")
        self.assertIn("--wait", contract["systemd_argv_prefix"])
        self.assertIn("--user", contract["systemd_argv_prefix"])
        self.assertEqual(
            contract["preflight_each_attempt"],
            [
                "protected-workload-idle",
                "no-kimi-runner",
                "MemAvailable>=48GiB",
                "output-disk>=20GiB",
                "memory.swap.max=0",
            ],
        )
        self.assertTrue(contract["aggregate"]["reaggregate_events_before_skip"])
        self.assertTrue(contract["aggregate"]["merge_by_rollback"])

        events = {run["artifacts"]["events"] for run in plan["runs"]}
        stdouts = {run["artifacts"]["stdout"] for run in plan["runs"]}
        self.assertEqual(len(events), 25)
        self.assertEqual(len(stdouts), 25)
        self.assertTrue(
            all(Path(run["artifacts"]["config"]).is_file() for run in plan["runs"])
        )
        self.assertTrue(
            all(not Path(run["artifacts"]["events"]).exists() for run in plan["runs"])
        )
        self.assertTrue(all(not run["execution_supported"] for run in plan["runs"]))
        self.assertTrue(all("command" not in run for run in plan["runs"]))
        self.assertTrue(
            all("cgroup_before" in run["artifacts"] for run in plan["runs"])
        )
        self.assertTrue(
            all("cgroup_after" in run["artifacts"] for run in plan["runs"])
        )
        self.assertTrue(plan["dry_run"])

    def test_preflight_rejects_protected_workload_before_writing_output(self):
        self.add_process(123, ["python3", "/protected/workload/protected-job"])

        result = self.run_script()

        self.assertEqual(result.returncode, 4)
        self.assertIn("protected workload", result.stderr)
        self.assertFalse(self.output.exists())

    def test_preflight_rejects_existing_kimi_runner(self):
        self.add_process(456, ["python3", "tools/kimi_run.py", "--max-new", "17"])

        result = self.run_script()

        self.assertEqual(result.returncode, 3)
        self.assertIn("another kimi_run.py", result.stderr)
        self.assertFalse(self.output.exists())

    def test_preflight_requires_48_gib_memavailable(self):
        self.meminfo.write_text(
            f"MemAvailable: {48 * 1024 * 1024 - 1} kB\n",
            encoding="utf-8",
        )

        result = self.run_script()

        self.assertEqual(result.returncode, 5)
        self.assertIn("MemAvailable below 48 GiB", result.stderr)
        self.assertFalse(self.output.exists())

    def test_preflight_requires_disk_headroom_on_output_volume(self):
        available_kib = 20 * 1024 * 1024 - 1
        self.fake_df.write_text(
            "#!/usr/bin/env bash\n"
            "printf 'Filesystem 1024-blocks Used Available Capacity Mounted on\\n'\n"
            f"printf 'fake 209715200 1 {available_kib} 1%% /\\n'\n",
            encoding="utf-8",
        )

        result = self.run_script()

        self.assertEqual(result.returncode, 6)
        self.assertIn("disk available below 20 GiB", result.stderr)
        self.assertFalse(self.output.exists())

    def test_preflight_requires_outer_systemd_memory_swap_max_zero(self):
        self.swap_max.write_text("max\n", encoding="utf-8")

        result = self.run_script()

        self.assertEqual(result.returncode, 7)
        self.assertIn("MemorySwapMax=0", result.stderr)
        self.assertFalse(self.output.exists())

    def test_fabricated_valid_marker_never_skips_case(self):
        reference_path, manifest_path = self.write_reference_manifest()
        input_args = (
            "--phase",
            "replay",
            "--reference",
            str(reference_path),
            "--manifest",
            str(manifest_path),
        )
        first = self.run_script(*input_args)
        self.assertEqual(first.returncode, 0, first.stderr)
        plan = json.loads((self.output / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual(len(plan["runs"]), 12)
        self.assertTrue(
            all(run["rollback"] == "replay" for run in plan["runs"])
        )

        first_run = plan["runs"][0]
        result_path = Path(first_run["artifacts"]["result"])
        result_path.write_text(
            json.dumps(
                {
                    "schema": "deltafin.spec-exact-run-result.v1",
                    "valid": True,
                    "run_id": first_run["run_id"],
                    "case_id": first_run["case_id"],
                    "rollback_mode": first_run["rollback"],
                    "manifest_id": plan["manifest_id"],
                }
            ),
            encoding="utf-8",
        )
        wrong_run = plan["runs"][1]
        Path(wrong_run["artifacts"]["result"]).write_text(
            json.dumps(
                {
                    "valid": True,
                    "run_id": wrong_run["run_id"],
                    "case_id": "different-case",
                    "rollback_mode": "replay",
                }
            ),
            encoding="utf-8",
        )

        resumed = self.run_script(*input_args)
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        plan = json.loads((self.output / "plan.json").read_text(encoding="utf-8"))
        statuses = {run["run_id"]: run["status"] for run in plan["runs"]}
        self.assertEqual(statuses[first_run["run_id"]], "planned")
        self.assertEqual(statuses[wrong_run["run_id"]], "planned")

    def test_case_skips_only_after_real_events_aggregate_to_stored_result(self):
        reference_path, manifest_path = self.write_reference_manifest()
        args = (
            "--phase",
            "replay",
            "--reference",
            str(reference_path),
            "--manifest",
            str(manifest_path),
        )
        first = self.run_script(*args)
        self.assertEqual(first.returncode, 0, first.stderr)
        plan = json.loads((self.output / "plan.json").read_text(encoding="utf-8"))
        run = plan["runs"][0]
        manifest = oracle.read_json(manifest_path)
        events = exact_case_events(
            manifest,
            case_id=run["case_id"],
            rollback=run["rollback"],
        )
        events_path = Path(run["artifacts"]["events"])
        events_path.write_text(
            "".join(json.dumps(event) + "\n" for event in events),
            encoding="utf-8",
        )
        stored = exact_result.aggregate_case(manifest, events)
        Path(run["artifacts"]["result"]).write_text(
            json.dumps(stored), encoding="utf-8"
        )

        resumed = self.run_script(*args)

        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        plan = json.loads((self.output / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual(plan["runs"][0]["status"], "skip-valid")

    def test_stale_events_allocate_new_attempt_without_overwriting_evidence(self):
        reference_path, manifest_path = self.write_reference_manifest()
        args = (
            "--phase",
            "replay",
            "--reference",
            str(reference_path),
            "--manifest",
            str(manifest_path),
        )
        first = self.run_script(*args)
        self.assertEqual(first.returncode, 0, first.stderr)
        plan = json.loads((self.output / "plan.json").read_text(encoding="utf-8"))
        old_events = Path(plan["runs"][0]["artifacts"]["events"])
        old_events.write_text("stale-not-json\n", encoding="utf-8")

        resumed = self.run_script(*args)

        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        plan = json.loads((self.output / "plan.json").read_text(encoding="utf-8"))
        run = plan["runs"][0]
        new_events = Path(run["artifacts"]["events"])
        self.assertNotEqual(new_events, old_events)
        self.assertEqual(old_events.read_text(encoding="utf-8"), "stale-not-json\n")
        self.assertEqual(old_events.parent.name, "attempt-0001")
        self.assertEqual(new_events.parent.name, "attempt-0002")
        self.assertFalse(new_events.exists())
        self.assertEqual(run["status"], "planned")

    def test_reference_and_manifest_bind_case_budget_and_config(self):
        reference_path, manifest_path = self.write_reference_manifest(token_count=19)

        result = self.run_script(
            "--phase",
            "rerun",
            "--reference",
            str(reference_path),
            "--manifest",
            str(manifest_path),
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads((self.output / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual(
            plan["manifest_id"],
            json.loads(manifest_path.read_text(encoding="utf-8"))["manifest_id"],
        )
        self.assertEqual(plan["reference_tokens"], 19)
        self.assertEqual(len(plan["runs"]), 12)
        for run in plan["runs"]:
            self.assertEqual(run["runner_inputs"]["max_new"], 19)
            self.assertEqual(
                run["environment"]["K3_SPEC_ORACLE_MANIFEST"],
                str(manifest_path.resolve()),
            )

    def test_resume_does_not_skip_result_from_different_manifest(self):
        reference_path, manifest_path = self.write_reference_manifest()
        args = (
            "--phase",
            "replay",
            "--reference",
            str(reference_path),
            "--manifest",
            str(manifest_path),
        )
        first = self.run_script(*args)
        self.assertEqual(first.returncode, 0, first.stderr)
        plan = json.loads((self.output / "plan.json").read_text(encoding="utf-8"))
        run = plan["runs"][0]
        Path(run["artifacts"]["result"]).write_text(
            json.dumps(
                {
                    "schema": "deltafin.spec-exact-run-result.v1",
                    "valid": True,
                    "run_id": run["run_id"],
                    "case_id": run["case_id"],
                    "rollback_mode": run["rollback"],
                    "manifest_id": "sha256:different",
                }
            ),
            encoding="utf-8",
        )

        resumed = self.run_script(*args)

        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        plan = json.loads((self.output / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual(plan["runs"][0]["status"], "planned")

    def test_reference_resume_requires_real_aggregated_events_and_promoted_output(self):
        first = self.run_script("--phase", "reference")
        self.assertEqual(first.returncode, 0, first.stderr)
        plan = json.loads((self.output / "plan.json").read_text(encoding="utf-8"))
        run = plan["runs"][0]
        events = exact_reference_events()
        events[0]["prompt"] = "The capital of France is"
        Path(run["artifacts"]["events"]).write_text(
            "".join(json.dumps(event) + "\n" for event in events),
            encoding="utf-8",
        )
        canonical = exact_result.extract_reference(events)
        result_path = Path(run["artifacts"]["result"])
        result_path.write_text(json.dumps(canonical), encoding="utf-8")
        Path(plan["reference"]).write_text(json.dumps(canonical), encoding="utf-8")

        exact = self.run_script("--phase", "reference")

        self.assertEqual(exact.returncode, 0, exact.stderr)
        plan = json.loads((self.output / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual(plan["runs"][0]["status"], "skip-valid")

        events[0]["prompt"] = "different prompt"
        Path(run["artifacts"]["events"]).write_text(
            "".join(json.dumps(event) + "\n" for event in events),
            encoding="utf-8",
        )
        wrong = self.run_script("--phase", "reference")

        self.assertEqual(wrong.returncode, 0, wrong.stderr)
        plan = json.loads((self.output / "plan.json").read_text(encoding="utf-8"))
        self.assertEqual(plan["runs"][0]["status"], "planned")


if __name__ == "__main__":
    unittest.main(verbosity=2)
