#!/usr/bin/env python3
"""GPU-free CLI tests for expert execution-bundle evidence verification."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


VERIFIER = Path(__file__).with_name("verify_expert_pipeline_campaign.py")
MATRIX = {
    "pipeline-a-g0-r0": (0, False),
    "pipeline-b-g4-r0": (4, False),
    "pipeline-c-g8-r0": (8, False),
    "pipeline-d-g0-r1": (0, True),
    "pipeline-e-g4-r1": (4, True),
    "pipeline-f-g8-r1": (8, True),
}
TOKEN_IDS = [
    17374, 13, 646, 606, 142957, 37092, 387, 7081, 306,
    17374, 13, 646, 14715, 91527, 16575, 387, 1280,
]
TEXT = " Paris. The Eiffel Tower is located in Paris. The Louvre Museum is also"
MEMORY_MAX_BYTES = 96 * 1024**3
CGROUP_PATH = "/user.slice/deltafin-expert-pipeline.service"
GUARDED_RUNNER = "/repo/tools/run_guarded_model.py"
MODEL_RUNNER = "/repo/tools/kimi_run.py"
COMMON_ENV = {
    "K3_DEV": "cuda", "K3_SPINE": "int8", "K3_DTYPE": "fp32",
    "K3_APPROX": "0", "K3_MOE_TOP_K": "16",
    "K3_REQUIRE_EXACT_FULL_MOE": "1", "K3_REQUIRE_RUNTIME_IO": "1",
    "K3_REQUIRE_MIN_MEM_AVAILABLE_GIB": "64",
    "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH": "1", "K3_FAST_MOE": "1",
    "K3_FETCH": "v2", "K3_EXPERT_READ": "pread", "K3_PREAD_NOCACHE": "0",
    "K3_PREAD_WORKERS": "8", "K3_PREAD_MAX_FREE": "40", "K3_PREAD_DEPTH": "2",
    "K3_PRELOAD": "1", "K3_PREFETCH": "1", "K3_EXPERT_PREFETCH": "0",
    "K3_PILOT": "0", "K3_SPEC": "1", "K3_SPEC_DEPTH": "1",
    "K3_SPEC_ROLLBACK": "replay", "K3_SPEC_AUDIT": "1",
    "K3_REQUIRE_SPEC_PASSES": "1", "K3_REQUIRE_SPEC_DRAFTED": "1",
    "K3_REQUIRE_SPEC_ACCEPTED": "1", "K3_REQUIRE_SPEC_FULL_ACCEPTS": "1",
    "K3_UAG_DRAFT": "off", "K3_TEMPLATES": "1", "K3_TRACE": "off",
    "K3_PROFILE": "0", "K3_INT8_KDA_QKV": "0", "K3_MLA_QUERY_ALIAS": "0",
    "K3_CUDA_INT8_DEQUANT": "on", "K3_MOE": "cuda",
    "K3_CUDA_EXPERT_CACHE_LAYERS": "92",
    "K3_CUDA_EXPERT_CACHE_RESERVE": "2GiB", "K3_CUDA_EXPERT_CACHE": "0",
    "K3_CUDA_CACHE_TRIM": "1", "K3_CUDA_T1_FAST": "1",
    "K3_CUDA_T1_RECORD_ONCE": "0", "K3_CUDA_T1_SCRATCH": "0",
    "K3_CUDA_DIRECT_PREAD": "0", "K3_CUDA_UPLOAD_PROFILE": "0",
    "K3_CUDA_STAGE_SLOTS": "1", "K3_CUDA_UPLOAD_STREAM": "0",
    "K3_COMPILE": "0", "K3_SHORTCONV": "auto",
    "K3_SHORTCONV_AUTO_MAX_T": "1", "K3_INT8_LM_HEAD": "1",
    "K3_NATIVE_INT8": "on", "K3_INT8_LM_HEAD_MAX_T": "1",
    "K3_CUDA_INT8_GEMV_WARPS": "1", "K3_SPINE_STREAM_NOCACHE": "1",
    "K3_SPINE_RESIDENT_GB": "0", "K3_REQUIRE_SPINE_RESIDENT_LAYERS": "0",
    "K3_REQUIRE_SPINE_RESIDENT_BYTES": "0", "K3_SPINE_PRELOAD_DEPTH": "2",
}


def _phase(
    peak=40 * 1024**3,
    *,
    swap=0,
    event_field=None,
    event_value=0,
    cgroup_path=CGROUP_PATH,
):
    events = {"max": 0, "oom": 0, "oom_kill": 0, "oom_group_kill": 0}
    if event_field is not None:
        events[event_field] = event_value
    return {
        "available": True,
        "process_memory": {"available": True, "values": {"vm_swap_bytes": swap}},
        "system_memory": {"available": True, "values": {"swap_free_bytes": 60_000}},
        "cgroup_v2_memory": {
            "available": True,
            "cgroup_path": cgroup_path,
            "values": {
                "current_bytes": 30 * 1024**3,
                "peak_bytes": peak,
                "swap_current_bytes": swap,
            },
            "events": {"available": True, "values": events},
        },
    }


def _result(name, repetition, group_size, ring, run_dir):
    grouped = group_size > 0
    tps_factor = {
        (0, False): 1.00,
        (4, False): 1.02,
        (8, False): 1.01,
        (0, True): 1.06,
        (4, True): 1.12,
        (8, True): 1.10,
    }[(group_size, ring)]
    repetition_factor = 1.0 + (repetition - 2) * 0.001
    steady_tps = 0.05 * tps_factor * repetition_factor
    read_ratio = {
        (0, False): 1.00,
        (4, False): 0.99,
        (8, False): 0.985,
        (0, True): 0.94,
        (4, True): 0.91,
        (8, True): 0.90,
    }[(group_size, ring)]
    steady_read_per_token = int(70_000_000_000 * read_ratio)
    steady_rchar_per_token = int(78_000_000_000 * (0.98 if ring else 1.0))
    phase_scale = 1.0 / tps_factor
    grouped_calls = 828 if grouped else 0
    grouped_experts = 16 * grouped_calls
    # c0 is intentional in this campaign: grouped execution has no cache hits.
    grouped_hits = 0
    grouped_misses = grouped_experts - grouped_hits if grouped else 0
    grouped_groups = 3297 if grouped else 0
    prefill_ring_batches = 92 if ring else 0
    prefill_ring_jobs = 5681 if ring else 0
    final_ring_batches = 1012 if ring else 0
    final_ring_jobs = 19_000 if ring else 0
    fetch = {
        "expert_http": 0,
        "npz_experts": 0,
        "grouped_calls": grouped_calls,
        "grouped_yields": grouped_groups,
        "grouped_fallbacks": 0,
        "grouped_eager_batches": grouped_calls,
        "grouped_eager_submitted": grouped_misses,
        "grouped_eager_wait_ns": 31_000_000_000 if grouped else 0,
        "grouped_eager_first_ready_ns": 23_000_000_000 if grouped else 0,
        "grouped_eager_canceled": 0,
        "grouped_eager_drained": 0,
        "grouped_eager_retired": grouped_misses,
        "grouped_eager_failures": 0,
        "grouped_eager_max_inflight": 16 if grouped else 0,
        "pread_ring_batches": final_ring_batches,
        "pread_ring_jobs": final_ring_jobs,
        "pread_ring_canceled": 0,
        "pread_ring_failures": 0,
        "pread_retries": 0,
        "pread_local_failures": 0,
    }
    prefill_fetch = {
        key: 0 for key in fetch
    }
    prefill_fetch.update({
        "expert_http": 0,
        "npz_experts": 0,
        "pread_ring_batches": prefill_ring_batches,
        "pread_ring_jobs": prefill_ring_jobs,
    })
    environment = dict(COMMON_ENV)
    environment.update({
        "K3_CUDA_GROUP_SIZE": str(group_size),
        "K3_PREAD_RING": "1" if ring else "0",
    })
    events_path = run_dir / "events.jsonl"
    cuda = {
        "active": True, "selected_backend": "cuda", "enabled": True,
        "reason": None, "budget_ready": True, "capacity": 0,
        "requested_capacity": 0, "calls": 920, "routes": 20_608,
        "hits": 0, "misses": 20_608, "uploads": 20_608,
        "evictions": 0, "entries": 0, "admission_rejections": 20_608,
        "expert_cache_capacity_bytes": 0,
        "max_memory_allocated": 22_240_842_240,
        "max_memory_reserved": 27_539_800_064,
        "layer_counts": {},
        "stage_slots": 1, "upload_stream_enabled": False,
        "upload_stream_created": False, "upload_events": 0, "upload_waits": 0,
        "sync_fallbacks": 0, "t1_fast_calls": 828,
        "group_size_requested": group_size, "grouped_active": grouped,
        "grouped_calls": grouped_calls, "grouped_hits": grouped_hits,
        "grouped_misses": grouped_misses, "grouped_groups": grouped_groups,
        "grouped_experts": grouped_experts, "grouped_hits_first": grouped_hits,
        "grouped_failclosed": 0, "grouped_plan_mismatches": 0,
        "grouped_slot_mismatches": 0, "cache_lru_digest": "a" * 64,
        "telemetry_error": None, "allocator_telemetry_error": None,
        "fetch_v2_status_error": None, "fetch_v2": fetch,
    }
    phases = {
        key: _phase() for key in (
            "runtime_io_start", "runtime_io_prefill_end",
            "runtime_io_decode_end", "runtime_io_run_end",
        )
    }
    return {
        "valid": True, "returncode": 0, "timed_out": False,
        "output_match": True, "errors": [], "config_name": name,
        "repetition": repetition, "environment_delta": environment,
        "effective_performance_environment": dict(environment),
        "config_spec": " ".join(f"{key}={value}" for key, value in environment.items()),
        "command": [
            "/venv/bin/python", GUARDED_RUNNER,
            "--prompt", "The capital of France is", "--max-new", "17",
            "--events-jsonl", str(events_path),
        ],
        "artifacts": {
            "run_dir": str(run_dir),
            "events": str(events_path),
            "result": str(run_dir / "result.json"),
        },
        "expected_completion_token_ids": TOKEN_IDS,
        "expected_completion_text": TEXT,
        "state_before": {"linux_system_memory": {"values": {"swap_free_bytes": 60_000}}},
        "state_after": {"linux_system_memory": {"values": {"swap_free_bytes": 60_000}}},
        "parsed": {
            "runner_status": "ok", "parse_errors": [],
            "completion_token_ids": TOKEN_IDS, "completion_text": TEXT,
            "process_vm_swap_peak_observed_bytes": 0,
            "system_swap_free_min_observed_bytes": 60_000,
            "steady_tps": steady_tps,
            "steady_s_per_token": 1.0 / steady_tps,
            "prefill_s": 44.0 * phase_scale,
            "inference_s": 330.0 * phase_scale,
            "steady_physical_read_bytes_approx": steady_read_per_token * 14,
            "steady_physical_read_bytes_approx_per_token": steady_read_per_token,
            "steady_logical_rchar": steady_rchar_per_token * 14,
            "steady_logical_rchar_per_token": steady_rchar_per_token,
            "phase_seconds": {
                "compute": 180.0 * phase_scale,
                "expert_fetch": 70.0 * phase_scale,
                "moe_kernel": 22.0 * phase_scale,
                "preload_wait": 60.0 * phase_scale,
                "resident_io": 35.0 * phase_scale,
            },
            "cuda_moe_prefill": {"calls": 92, "routes": 7360, "fetch_v2": prefill_fetch},
            "runner_config": {
                "device": "cuda", "moe_backend": "cuda",
                "dtype": "torch.float32", "approx": False,
                "moe_top_k": 16, "base_moe_top_k": 16,
                "num_routed_experts": 896, "num_shared_experts": 2,
                "cuda_group_size": group_size, "cuda_grouped_active": grouped,
            },
            "runner_runtime": {
                "cuda_moe": cuda,
                "spec": {"stats": {
                    "passes": 1, "drafted": 1, "accepted": 1, "full_accepts": 1,
                }},
            },
            **phases,
        },
    }


def write_valid_campaign(root):
    names = list(MATRIX)
    deltas = []
    specs = []
    for name in names:
        group_size, ring = MATRIX[name]
        env = dict(COMMON_ENV)
        env.update({
            "K3_CUDA_GROUP_SIZE": str(group_size),
            "K3_PREAD_RING": "1" if ring else "0",
        })
        deltas.append(env)
        specs.append(" ".join(f"{key}={value}" for key, value in env.items()))
    campaign = {
        "arguments": {
            "configs": specs, "names": names,
            "parsed_environment_deltas": deltas,
            "repetitions": 3, "order": "rotate", "max_new_tokens": 17,
            "prompt": "The capital of France is", "chat": False,
            "warmup_steps": 2, "timeout_s": 1800.0,
            "expected_completion_token_ids": TOKEN_IDS,
            "expected_completion_text": TEXT, "keep_going": False,
            "runner": GUARDED_RUNNER,
            "python": "/venv/bin/python",
        },
        "base_performance_environment": {},
    }
    (root / "campaign.json").write_text(json.dumps(campaign), encoding="utf-8")
    summary = {
        "all_runs_valid": True, "all_outputs_exact": True,
        "stopped_early": False, "attempted_runs": 18, "valid_runs": 18,
        "configs": {
            name: {"attempted_runs": 3, "valid_runs": 3, "invalid_runs": 0,
                   "all_exact_output_match": True}
            for name in MATRIX
        },
    }
    (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    number = 0
    for repetition in range(1, 4):
        for name, (group_size, ring) in MATRIX.items():
            number += 1
            run_dir = root / f"run-{number:03d}-{name}"
            run_dir.mkdir()
            result = _result(name, repetition, group_size, ring, run_dir)
            (run_dir / "result.json").write_text(json.dumps(result), encoding="utf-8")
            environment = result["environment_delta"]
            guard = {
                "schema": "deltafin.guarded-model-preexec.v2",
                "captured_at_utc": "2026-08-02T00:00:00+00:00",
                "pid": 12345,
                "cgroup_path": CGROUP_PATH,
                "memory_max_bytes": MEMORY_MAX_BYTES,
                "memory_swap_max_bytes": 0,
                "mem_available_bytes": 70 * 1024**3,
                "minimum_mem_available_bytes": 64 * 1024**3,
                "guarded_runner_path": GUARDED_RUNNER,
                "resolved_model_runner_path": MODEL_RUNNER,
                "events_jsonl_path": str(run_dir / "events.jsonl"),
                "k3_environment_keys": sorted(environment),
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


def mutate_one(root, name, mutation):
    path = next(root.glob(f"run-*-{name}/result.json"))
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutation(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


def mutate_guard_one(root, name, mutation):
    path = next(root.glob(f"run-*-{name}/guard.json"))
    payload = json.loads(path.read_text(encoding="utf-8"))
    mutation(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


def run_verifier(root, report=None):
    command = [sys.executable, str(VERIFIER), str(root)]
    if report is not None:
        command.extend(["--output", str(report)])
    return subprocess.run(command, check=False, capture_output=True, text=True)


class VerifyExpertPipelineCampaignTests(unittest.TestCase):
    def test_valid_complete_factorial_campaign_is_accepted_without_overlap_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_valid_campaign(root)
            report = root / "verification.json"
            result = run_verifier(root, report)
            self.assertEqual(result.returncode, 0, result.stderr)
            payload = json.loads(report.read_text(encoding="utf-8"))
            self.assertTrue(payload["valid"])
            self.assertEqual(payload["validated_runs"], 18)
            self.assertFalse(payload["overlap_timeline"]["proven"])
            self.assertIn("timestamps", payload["overlap_timeline"]["reason"])
            self.assertIn(
                "full read-H2D-compute overlap",
                payload["overlap_timeline"]["reason"],
            )
            self.assertEqual(payload["max_memory_peak_bytes"], 40 * 1024**3)
            grouped = [run for run in payload["runs"] if run["group_size"] == 4]
            self.assertTrue(all(run["grouped_t1_coverage"] >= 0.95 for run in grouped))

    def test_ring_uses_phase_delta_and_does_not_require_wrong_cumulative_equality(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_valid_campaign(root)
            result = run_verifier(root)
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_ring_request_without_prefill_and_decode_execution_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_valid_campaign(root)
            def corrupt(payload):
                fetch = payload["parsed"]["runner_runtime"]["cuda_moe"]["fetch_v2"]
                fetch["pread_ring_batches"] = 0
                fetch["pread_ring_jobs"] = 0
            mutate_one(root, "pipeline-d-g0-r1", corrupt)
            result = run_verifier(root)
        self.assertEqual(result.returncode, 1)
        self.assertIn("ring requested but did not execute", result.stdout)

    def test_grouped_conservation_and_coverage_mutations_fail_closed(self):
        mutations = {
            "experts conservation": lambda p: p["parsed"]["runner_runtime"]["cuda_moe"].__setitem__("grouped_experts", 1),
            "c0 requires grouped_hits": lambda p: p["parsed"]["runner_runtime"]["cuda_moe"].__setitem__("grouped_hits", 1),
            "hits_first": lambda p: p["parsed"]["runner_runtime"]["cuda_moe"].__setitem__("grouped_hits_first", 1),
            "hits+misses": lambda p: p["parsed"]["runner_runtime"]["cuda_moe"].__setitem__("grouped_misses", 1),
            "experts<=decode routes": lambda p: p["parsed"]["runner_runtime"]["cuda_moe"].__setitem__("routes", 7361),
            "fetch grouped_calls": lambda p: p["parsed"]["runner_runtime"]["cuda_moe"]["fetch_v2"].__setitem__("grouped_calls", 1),
            "eager_batches": lambda p: p["parsed"]["runner_runtime"]["cuda_moe"]["fetch_v2"].__setitem__("grouped_eager_batches", 1),
            "yields=groups": lambda p: p["parsed"]["runner_runtime"]["cuda_moe"]["fetch_v2"].__setitem__("grouped_yields", 1),
            "submitted=retired=misses": lambda p: p["parsed"]["runner_runtime"]["cuda_moe"]["fetch_v2"].__setitem__("grouped_eager_retired", 1),
            "coverage": lambda p: p["parsed"]["runner_runtime"]["cuda_moe"].__setitem__("t1_fast_calls", 2000),
        }
        for marker, mutation in mutations.items():
            with self.subTest(marker=marker), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                write_valid_campaign(root)
                mutate_one(root, "pipeline-b-g4-r0", mutation)
                result = run_verifier(root)
                self.assertEqual(result.returncode, 1)
                self.assertIn(marker, result.stdout)

    def test_remote_or_fallback_expert_source_rejected(self):
        fields = ("expert_http", "npz_experts", "grouped_fallbacks")
        for field in fields:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                write_valid_campaign(root)
                mutate_one(
                    root, "pipeline-e-g4-r1",
                    lambda p, field=field: p["parsed"]["runner_runtime"]["cuda_moe"]["fetch_v2"].__setitem__(field, 1),
                )
                result = run_verifier(root)
                self.assertEqual(result.returncode, 1)
                self.assertIn(field, result.stdout)

    def test_phase_swap_memory_events_and_peak_fail_closed(self):
        mutations = {
            "cgroup swap": lambda p: p["parsed"]["runtime_io_prefill_end"]["cgroup_v2_memory"]["values"].__setitem__("swap_current_bytes", 4096),
            "process phase swap": lambda p: p["parsed"]["runtime_io_decode_end"]["process_memory"]["values"].__setitem__("vm_swap_bytes", 4096),
            "memory.events.oom": lambda p: p["parsed"]["runtime_io_run_end"]["cgroup_v2_memory"]["events"]["values"].__setitem__("oom", 1),
            "MemoryPeak exceeds 96GiB": lambda p: p["parsed"]["runtime_io_run_end"]["cgroup_v2_memory"]["values"].__setitem__("peak_bytes", 97 * 1024**3),
        }
        for marker, mutation in mutations.items():
            with self.subTest(marker=marker), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                write_valid_campaign(root)
                mutate_one(root, "pipeline-a-g0-r0", mutation)
                result = run_verifier(root)
                self.assertEqual(result.returncode, 1)
                self.assertIn(marker, result.stdout)

    def test_quota_environment_and_campaign_contract_corruption_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_valid_campaign(root)
            mutate_one(
                root, "pipeline-a-g0-r0",
                lambda p: p["parsed"]["runner_runtime"]["cuda_moe"]["layer_counts"].__setitem__("91", 3),
            )
            result = run_verifier(root)
            self.assertEqual(result.returncode, 1)
            self.assertIn("cache quota mismatch", result.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_valid_campaign(root)
            campaign_path = root / "campaign.json"
            campaign = json.loads(campaign_path.read_text(encoding="utf-8"))
            campaign["arguments"]["runner"] = "/repo/tools/kimi_run.py"
            campaign_path.write_text(json.dumps(campaign), encoding="utf-8")
            result = run_verifier(root)
            self.assertEqual(result.returncode, 1)
            self.assertIn("guarded runner", result.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_valid_campaign(root)
            mutate_one(
                root, "pipeline-a-g0-r0",
                lambda p: p["environment_delta"].__setitem__("K3_CUDA_STAGE_SLOTS", "2"),
            )
            result = run_verifier(root)
            self.assertEqual(result.returncode, 1)
            self.assertIn("complete environment contract", result.stdout)

    def test_unexpected_k3_environment_is_rejected_at_all_evidence_layers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_valid_campaign(root)
            campaign_path = root / "campaign.json"
            campaign = json.loads(campaign_path.read_text(encoding="utf-8"))
            campaign["base_performance_environment"]["K3_UNEXPECTED"] = "1"
            campaign_path.write_text(json.dumps(campaign), encoding="utf-8")
            result = run_verifier(root)
            self.assertEqual(result.returncode, 1)
            self.assertIn("base_performance_environment unexpected K3", result.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_valid_campaign(root)
            mutate_one(
                root,
                "pipeline-a-g0-r0",
                lambda p: p["effective_performance_environment"].__setitem__(
                    "K3_UNEXPECTED", "1"
                ),
            )
            result = run_verifier(root)
            self.assertEqual(result.returncode, 1)
            self.assertIn("effective_performance_environment unexpected K3", result.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_valid_campaign(root)
            mutate_guard_one(
                root,
                "pipeline-a-g0-r0",
                lambda p: p["k3_environment_keys"].append("K3_UNEXPECTED"),
            )
            result = run_verifier(root)
            self.assertEqual(result.returncode, 1)
            self.assertIn("guard K3 environment keys", result.stdout)

    def test_guard_schema_resource_path_and_runner_mutations_fail_closed(self):
        mutations = {
            "guard schema": lambda p: p.__setitem__("schema", "corrupt"),
            "guard cgroup_path": lambda p: p.__setitem__("cgroup_path", ""),
            "guard memory.max": lambda p: p.__setitem__("memory_max_bytes", 1),
            "guard memory.swap.max": lambda p: p.__setitem__("memory_swap_max_bytes", 1),
            "guard MemAvailable": lambda p: p.__setitem__(
                "mem_available_bytes", 63 * 1024**3
            ),
            "guarded runner path": lambda p: p.__setitem__(
                "guarded_runner_path", "/wrong/run_guarded_model.py"
            ),
            "model runner path": lambda p: p.__setitem__(
                "resolved_model_runner_path", "/wrong/kimi_run.py"
            ),
            "guard events path": lambda p: p.__setitem__(
                "events_jsonl_path", "/wrong/events.jsonl"
            ),
        }
        for marker, mutation in mutations.items():
            with self.subTest(marker=marker), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                write_valid_campaign(root)
                mutate_guard_one(root, "pipeline-b-g4-r0", mutation)
                result = run_verifier(root)
                self.assertEqual(result.returncode, 1)
                self.assertIn(marker, result.stdout)

    def test_guard_v2_process_scan_contract_fails_closed(self):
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
            ].__setitem__("cross_uid_complete", "false"),
            "chronological": lambda guard: guard["process_scans"][1].__setitem__(
                "captured_at_utc", "2026-08-01T23:59:59+00:00"
            ),
        }
        for marker, mutation in mutations.items():
            with self.subTest(marker=marker), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                write_valid_campaign(root)
                mutate_guard_one(root, "pipeline-b-g4-r0", mutation)
                result = run_verifier(root)
                self.assertEqual(result.returncode, 1)
                self.assertIn(marker, result.stdout)

    def test_phase_cgroup_and_result_command_must_match_preexec_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_valid_campaign(root)
            mutate_one(
                root,
                "pipeline-a-g0-r0",
                lambda p: p["parsed"]["runtime_io_decode_end"][
                    "cgroup_v2_memory"
                ].__setitem__("cgroup_path", "/different.service"),
            )
            result = run_verifier(root)
            self.assertEqual(result.returncode, 1)
            self.assertIn("phase cgroup_path", result.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_valid_campaign(root)
            mutate_one(
                root,
                "pipeline-a-g0-r0",
                lambda p: p["command"].__setitem__(
                    1, "/repo/tools/kimi_run.py"
                ),
            )
            result = run_verifier(root)
            self.assertEqual(result.returncode, 1)
            self.assertIn("resolved command runner", result.stdout)

    def test_missing_guard_evidence_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_valid_campaign(root)
            path = next(root.glob("run-*-pipeline-a-g0-r0/guard.json"))
            path.unlink()
            result = run_verifier(root)
            self.assertEqual(result.returncode, 1)
            self.assertIn("guard.json is missing", result.stdout)

    def test_output_backend_swap_and_missing_cell_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_valid_campaign(root)
            def corrupt(payload):
                payload["output_match"] = False
                payload["parsed"]["completion_token_ids"] = [0]
                payload["parsed"]["runner_runtime"]["cuda_moe"]["active"] = False
                payload["parsed"]["runner_runtime"]["cuda_moe"]["selected_backend"] = "cpu"
                payload["parsed"]["system_swap_free_min_observed_bytes"] = 59_000
            mutate_one(root, "pipeline-a-g0-r0", corrupt)
            result = run_verifier(root)
            self.assertEqual(result.returncode, 1)
            for marker in ("output_match", "token oracle", "selected_backend", "global SwapFree"):
                self.assertIn(marker, result.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_valid_campaign(root)
            path = next(root.glob("run-*-pipeline-f-g8-r1/result.json"))
            path.unlink()
            (path.parent / "guard.json").unlink()
            path.parent.rmdir()
            result = run_verifier(root)
            self.assertEqual(result.returncode, 1)
            self.assertIn("expected 18 result files, got 17", result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
