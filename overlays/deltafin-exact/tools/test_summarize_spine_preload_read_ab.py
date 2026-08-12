#!/usr/bin/env python3
"""CPU-only integration tests for spine preload physical-read A/B report."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("summarize_spine_preload_read_ab.py")
MEMORY_MAX_BYTES = 96 * 1024**3
MINIMUM_MEM_AVAILABLE_BYTES = 64 * 1024**3
IDS = [
    17374, 13, 646, 606, 142957, 37092, 387, 7081, 306,
    17374, 13, 646, 14715, 91527, 16575, 387, 1280,
]
TEXT = " Paris. The Eiffel Tower is located in Paris. The Louvre Museum is also"


def _io_snapshot(run_dir, read_bytes, rchar, *, swap_free=10_000):
    return {
        "process_io": {
            "available": True,
            "source": f"/proc/123/io",
            "values": {"read_bytes": read_bytes, "rchar": rchar},
        },
        "process_memory": {
            "available": True,
            "values": {"vm_swap_bytes": 0},
        },
        "system_memory": {
            "available": True,
            "values": {
                "mem_available_bytes": MINIMUM_MEM_AVAILABLE_BYTES,
                "swap_free_bytes": swap_free,
            },
        },
        "cgroup_v2_io": {
            "available": False,
            "io_stat_source": f"{run_dir}/io.stat",
            "error": "FileNotFoundError: per-run io.stat is not delegated",
            "totals": {},
        },
        "cgroup_v2_memory": {
            "available": True,
            "values": {"swap_current_bytes": 0},
            "stat": {
                "file": {"available": True, "value": 20_000},
                "workingset_refault_file": {"available": True, "value": 30},
            },
        },
    }


def _counter(before, after):
    return {
        "available": True,
        "before": before,
        "after": after,
        "delta": after - before,
        "error": None,
        "reset_detected": False,
    }


def _write_fixture(root, *, corrupt_io=False, invalid_run=None):
    names = ["read-ab-depth1", "read-ab-depth2"]
    common = {
        "K3_DEV": "cuda", "K3_SPINE": "int8", "K3_DTYPE": "fp32",
        "K3_APPROX": "0", "K3_MOE_TOP_K": "16",
        "K3_REQUIRE_EXACT_FULL_MOE": "1", "K3_REQUIRE_RUNTIME_IO": "1",
        "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH": "1", "K3_SPEC": "1",
        "K3_SPEC_DEPTH": "1", "K3_REQUIRE_SPEC_PASSES": "1",
        "K3_REQUIRE_SPEC_DRAFTED": "1", "K3_REQUIRE_SPEC_ACCEPTED": "1",
        "K3_REQUIRE_SPEC_FULL_ACCEPTS": "1", "K3_CUDA_INT8_DEQUANT": "on",
        "K3_MOE": "cuda", "K3_CUDA_EXPERT_CACHE": "368",
        "K3_INT8_LM_HEAD": "1", "K3_NATIVE_INT8": "on",
        "K3_PREAD_NOCACHE": "0", "K3_PREAD_WORKERS": "8",
        "K3_PREAD_MAX_FREE": "40", "K3_PREAD_DEPTH": "2",
        "K3_PREAD_RING": "0", "K3_SPINE_STREAM_NOCACHE": "1",
        "K3_SPINE_RESIDENT_GB": "0",
    }
    envs = []
    for depth in (1, 2):
        env = dict(common)
        env["K3_SPINE_PRELOAD_DEPTH"] = str(depth)
        envs.append(env)
    campaign = {
        "arguments": {
            "names": names,
            "parsed_environment_deltas": envs,
            "repetitions": 3,
            "order": "rotate",
            "max_new_tokens": 17,
            "warmup_steps": 2,
            "expected_completion_token_ids": IDS,
            "expected_completion_text": TEXT,
            "keep_going": True,
            "runner": str(Path(__file__).with_name("run_guarded_model.py").resolve()),
        }
    }
    (root / "campaign.json").write_text(json.dumps(campaign), encoding="utf-8")

    run_number = 0
    for repetition in (1, 2, 3):
        for depth in ((1, 2) if repetition != 2 else (2, 1)):
            run_number += 1
            name = names[depth - 1]
            run_dir = root / f"run-{run_number:03d}-{name}"
            run_dir.mkdir()
            physical = 1_000 - depth * 100 + repetition
            logical = 2_000 + repetition
            start = _io_snapshot(run_dir, 10, 20, swap_free=10_000)
            end = _io_snapshot(
                run_dir, 10 + physical, 20 + logical, swap_free=10_000
            )
            if corrupt_io and run_number == 1:
                end["process_io"]["values"]["read_bytes"] = None
            delta = {
                "process_io": {
                    "counters": {
                        "read_bytes": _counter(10, 10 + physical),
                        "rchar": _counter(20, 20 + logical),
                    }
                },
                "system_memory": {
                    "swap_free_bytes": {
                        "available": True, "before": 10_000, "after": 10_000,
                        "change": 0,
                    }
                },
                "cgroup_v2_memory": {
                    "gauges": {
                        "swap_current_bytes": {
                            "available": True, "before": 0, "after": 0,
                            "change": 0,
                        }
                    },
                    "stat": {
                        "file": {
                            "available": True, "before": 20_000,
                            "after": 19_000, "change": -1_000,
                        },
                        "workingset_refault_file": _counter(30, 40),
                    },
                },
                "cgroup_v2_io": {
                    "totals": {
                        "rbytes": {
                            "available": False, "before": None, "after": None,
                            "delta": None,
                            "error": "counter unavailable at one or both endpoints",
                            "reset_detected": False,
                        }
                    }
                },
            }
            valid = run_number != invalid_run
            result = {
                "run_number": run_number,
                "config_name": name,
                "repetition": repetition,
                "environment_delta": envs[depth - 1],
                "valid": valid,
                "output_match": valid,
                "errors": [] if valid else ["SwapFree decreased"],
                "parsed": {
                    "steady_tps": 0.05 + depth * 0.01 + repetition / 10_000,
                    "phase_seconds": {
                        "compute": 160 - depth + repetition / 10,
                        "expert_fetch": 91 - depth + repetition / 10,
                        "moe_kernel": 33 - depth / 2 + repetition / 100,
                        "preload_wait": (174 if depth == 1 else 63) + repetition / 10,
                        "resident_io": (22 if depth == 1 else 33) + repetition / 10,
                    },
                    "steady_physical_read_bytes_approx": physical,
                    "steady_physical_read_bytes_approx_per_token": physical / 15,
                    "steady_logical_rchar": logical,
                    "steady_logical_rchar_per_token": logical / 15,
                    "process_vm_swap_peak_observed_bytes": 0,
                    "runtime_io_start": start,
                    "runtime_io_run_end": end,
                    "runtime_io_run_delta": delta,
                    "runner_config": {
                        "device": "cuda", "moe_backend": "cuda", "approx": False,
                        "base_moe_top_k": 16, "moe_top_k": 16,
                        "num_routed_experts": 896, "num_shared_experts": 2,
                        "spine_preload_depth": depth,
                        "spine_stream_nocache": True,
                    },
                    "runner_runtime": {
                        "cuda_moe": {
                            "active": True, "capacity": 368, "calls": 1472,
                            "routes": 30912, "fallback_calls": 0,
                        },
                        "spec": {
                            "passes": 16, "drafted": 16, "accepted": 16,
                            "full_accepts": 16,
                        },
                    },
                },
            }
            (run_dir / "result.json").write_text(
                json.dumps(result), encoding="utf-8"
            )
            guard = {
                "schema": "deltafin.guarded-model-preexec.v2",
                "memory_max_bytes": MEMORY_MAX_BYTES,
                "memory_swap_max_bytes": 0,
                "mem_available_bytes": MINIMUM_MEM_AVAILABLE_BYTES,
                "minimum_mem_available_bytes": MINIMUM_MEM_AVAILABLE_BYTES,
                "checks": {
                    "protected_workload_clear": True,
                    "concurrent_kimi_clear": True,
                    "unrelated_same_uid_nvidia_uvm_clients_clear": True,
                    "two_process_scans_clear": True,
                    "lock_held": True,
                },
                "process_scans": [
                    {
                        "captured_at_utc": "2026-08-02T00:00:00+00:00",
                        "clear": True,
                        "protected_workload_pids": [],
                        "concurrent_kimi_pids": [],
                        "blocked_uvm_clients": [],
                        "uvm_visibility": {
                            "scope": "fuser_visible_pids",
                            "cross_uid_complete": False,
                        },
                    },
                    {
                        "captured_at_utc": "2026-08-02T00:00:01+00:00",
                        "clear": True,
                        "protected_workload_pids": [],
                        "concurrent_kimi_pids": [],
                        "blocked_uvm_clients": [],
                        "uvm_visibility": {
                            "scope": "fuser_visible_pids",
                            "cross_uid_complete": False,
                        },
                    },
                ],
            }
            (run_dir / "guard.json").write_text(json.dumps(guard), encoding="utf-8")


class SpinePreloadReadABSummaryTests(unittest.TestCase):
    def run_summary(self, root):
        json_output = root / "evidence.json"
        markdown_output = root / "ROUND_SUMMARY.md"
        result = subprocess.run(
            [
                sys.executable, str(SCRIPT), str(root),
                "--json-output", str(json_output),
                "--markdown-output", str(markdown_output),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        payload = (
            json.loads(json_output.read_text(encoding="utf-8"))
            if json_output.exists() else None
        )
        markdown = (
            markdown_output.read_text(encoding="utf-8")
            if markdown_output.exists() else None
        )
        return result, payload, markdown

    def test_valid_campaign_reports_proc_io_page_cache_and_unavailable_cgroup_io(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root)
            result, payload, markdown = self.run_summary(root)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(payload["schema"], "deltafin.spine-preload-read-ab.v1")
        self.assertEqual(payload["campaign_status"], "valid")
        self.assertEqual(len(payload["runs"]), 6)
        self.assertEqual(
            payload["methodology"]["physical_read_counter"],
            "/proc/<pid>/io read_bytes",
        )
        self.assertEqual(
            payload["methodology"]["logical_read_counter"],
            "/proc/<pid>/io rchar",
        )
        self.assertFalse(payload["methodology"]["cgroup_io_stat"]["used"])
        self.assertIn(
            "not delegated", payload["methodology"]["cgroup_io_stat"]["reason"]
        )
        self.assertFalse(payload["methodology"]["page_cache"]["cache_drop_performed"])
        self.assertEqual(
            payload["methodology"]["page_cache"]["expert_policy"],
            "linux_page_cache_allowed",
        )
        self.assertTrue(payload["comparison"]["three_paired_tps_improvements"])
        self.assertTrue(payload["comparison"]["three_paired_read_reductions"])
        self.assertTrue(payload["promotion_gate"]["passed"])
        self.assertEqual(
            payload["runs"][0]["page_cache_signals"][
                "cgroup_file_bytes_end"
            ],
            19_000,
        )
        self.assertIn("read_bytes", markdown)
        self.assertIn("Warm/uncontrolled", markdown)
        self.assertIn("AMPLIFICATION", markdown)

    def test_high_tps_gain_triggers_amplification_even_when_read_gate_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root)
            result_path = root / "run-003-read-ab-depth2" / "result.json"
            run = json.loads(result_path.read_text(encoding="utf-8"))
            run["parsed"]["steady_physical_read_bytes_approx"] = 950
            run["parsed"]["steady_physical_read_bytes_approx_per_token"] = 950 / 15
            run["parsed"]["runtime_io_run_delta"]["process_io"]["counters"][
                "read_bytes"
            ] = _counter(10, 960)
            run["parsed"]["runtime_io_run_end"]["process_io"]["values"][
                "read_bytes"
            ] = 960
            result_path.write_text(json.dumps(run), encoding="utf-8")

            result, payload, markdown = self.run_summary(root)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(payload["promotion_gate"]["passed"])
        self.assertFalse(payload["comparison"]["three_paired_read_reductions"])
        self.assertTrue(payload["amplification"]["triggered"])
        self.assertIn("end_to_end_tps_gain_at_least_5_percent", payload["amplification"]["triggers"])
        self.assertIn("High-gain trigger: **active**", markdown)
        self.assertIn("does not establish a physical-read reduction", markdown)
        self.assertIn(
            "component_preload_wait_reduction_at_least_10_percent",
            payload["amplification"]["triggers"],
        )
        phase = payload["amplification"]["phase_analysis"]
        self.assertLess(phase["depth2_over_depth1"]["preload_wait"], 0.4)
        self.assertGreater(phase["depth2_over_depth1"]["resident_io"], 1.4)
        self.assertGreater(
            phase["single_stage_amdahl"]["baseline_theoretical_max_speedup"],
            payload["comparison"]["median_depth2_over_depth1_tps"],
        )
        self.assertIn("Amdahl", markdown)
        self.assertIn("resident_io", markdown)

    def test_invalid_child_is_reported_after_keep_going_and_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root, invalid_run=2)
            result, payload, markdown = self.run_summary(root)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(payload["campaign_status"], "invalid")
        self.assertFalse(payload["promotion_gate"]["passed"])
        self.assertIn("run 2", " ".join(payload["errors"]))
        self.assertIn("INVALID", markdown)

    def test_missing_proc_read_counter_is_explicit_evidence_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root, corrupt_io=True)
            result, payload, _markdown = self.run_summary(root)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(payload["campaign_status"], "invalid")
        self.assertTrue(any("read_bytes" in error for error in payload["errors"]))

    def test_missing_uvm_client_guard_evidence_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root)
            guard_path = root / "run-001-read-ab-depth1" / "guard.json"
            guard = json.loads(guard_path.read_text(encoding="utf-8"))
            guard["checks"].pop("unrelated_same_uid_nvidia_uvm_clients_clear")
            guard_path.write_text(json.dumps(guard), encoding="utf-8")
            result, payload, _markdown = self.run_summary(root)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(payload["campaign_status"], "invalid")
        self.assertTrue(
            any("unrelated_same_uid_nvidia_uvm_clients_clear" in error
                for error in payload["errors"])
        )

    def test_process_scan_contract_fails_closed_but_false_cross_uid_is_valid(self):
        mutations = {
            "exactly two process scans": lambda guard: guard["process_scans"].pop(),
            "clear is not true": lambda guard: guard["process_scans"][0].__setitem__(
                "clear", False
            ),
            "protected_workload_pids": lambda guard: guard["process_scans"][0][
                "protected_workload_pids"
            ].append(42),
            "concurrent_kimi_pids": lambda guard: guard["process_scans"][0][
                "concurrent_kimi_pids"
            ].append(43),
            "blocked_uvm_clients": lambda guard: guard["process_scans"][0][
                "blocked_uvm_clients"
            ].append({"pid": 44}),
            "uvm_visibility": lambda guard: guard["process_scans"][0].pop(
                "uvm_visibility"
            ),
            "fuser_visible_pids": lambda guard: guard["process_scans"][0][
                "uvm_visibility"
            ].__setitem__("scope", "injected_proc_fd_scan"),
            "cross_uid_complete": lambda guard: guard["process_scans"][0][
                "uvm_visibility"
            ].__setitem__("cross_uid_complete", 0),
            "chronological": lambda guard: guard["process_scans"][1].__setitem__(
                "captured_at_utc", "2026-08-01T23:59:59+00:00"
            ),
        }
        for marker, mutation in mutations.items():
            with self.subTest(marker=marker), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _write_fixture(root)
                guard_path = root / "run-001-read-ab-depth1" / "guard.json"
                guard = json.loads(guard_path.read_text(encoding="utf-8"))
                mutation(guard)
                guard_path.write_text(json.dumps(guard), encoding="utf-8")
                result, payload, _markdown = self.run_summary(root)
                self.assertEqual(result.returncode, 1)
                self.assertEqual(payload["campaign_status"], "invalid")
                self.assertIn(marker, " ".join(payload["errors"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
