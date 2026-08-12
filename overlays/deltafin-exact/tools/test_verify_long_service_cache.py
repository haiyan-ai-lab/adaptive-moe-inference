#!/usr/bin/env python3
"""GPU-free fail-closed tests for long-service cache evidence verifier."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import long_service_cache_contract as contract
import verify_long_service_cache as verifier


def manifest():
    return {
        "schema": contract.MANIFEST_SCHEMA,
        "name": "repeat5",
        "repetitions": 5,
        "request": {
            "endpoint": "/v1/completions",
            "body": {
                "prompt": "The capital of France is",
                "max_tokens": 17,
                "stream": True,
                "temperature": 0,
            },
        },
        "oracle": {
            "input_token_ids": [1008, 10484, 318, 15383, 387],
            "completion_token_ids": [
                17374, 13, 646, 606, 142957, 37092, 387, 7081, 306,
                17374, 13, 646, 14715, 91527, 16575, 387, 1280,
            ],
            "completion_text": (
                " Paris. The Eiffel Tower is located in Paris. "
                "The Louvre Museum is also"
            ),
            "finish_reason": "length",
        },
    }


def snapshot(*, read_bytes, rchar, swap_free=100_000, peak=10_000):
    return {
        "schema": "deltafin.runtime_io_telemetry.v1",
        "pid": 123,
        "process_io": {
            "available": True,
            "values": {"read_bytes": read_bytes, "rchar": rchar},
        },
        "process_memory": {
            "available": True,
            "values": {
                "vm_swap_bytes": 0,
                "vm_hwm_bytes": peak,
                "vm_rss_bytes": peak - 100,
            },
        },
        "system_memory": {
            "available": True,
            "values": {
                "swap_free_bytes": swap_free,
                "mem_available_bytes": 80 * 1024**3,
            },
        },
        "cgroup_v2_memory": {
            "available": True,
            "values": {"swap_current_bytes": 0, "peak_bytes": peak},
            "events": {
                "values": {"oom": 0, "oom_kill": 0, "oom_group_kill": 0}
            },
        },
    }


def io_delta(before, after):
    def counter(name):
        old = before["process_io"]["values"][name]
        new = after["process_io"]["values"][name]
        return {
            "available": True,
            "before": old,
            "after": new,
            "delta": new - old,
            "reset_detected": False,
        }

    return {
        "schema": "deltafin.runtime_io_telemetry.delta.v1",
        "available": True,
        "process_io": {"counters": {"read_bytes": counter("read_bytes"), "rchar": counter("rchar")}},
    }


def cuda_state(index):
    return {
        "active": True,
        "enabled": True,
        "reason": None,
        "telemetry_error": None,
        "selected_backend": "cuda",
        "requested_backend": "cuda",
        "budget_ready": True,
        "capacity": verifier.CUDA_EXPERT_CACHE_CAPACITY,
        "requested_capacity": verifier.CUDA_EXPERT_CACHE_CAPACITY,
        "entries": verifier.CUDA_EXPERT_CACHE_CAPACITY,
        "cache_lru_digest": f"digest-{index}",
        "hits": 0,
        "misses": index * 20,
        "uploads": index * 20,
        "evictions": 0,
        "calls": index * 184,
        "routes": index * 32 * 92,
        "sync_fallbacks": 0,
        "grouped_failclosed": 0,
        "grouped_plan_or_slot_mismatches": 0,
        "direct_errors": 0,
        "direct_release_failures": 0,
        "allocator_telemetry_error": None,
    }


def spec_state(index):
    return {
        "depth": 1,
        "audit": True,
        "stats": {
            "passes": index,
            "drafted": index,
            "accepted": index,
            "full_accepts": index,
            "emitted": index * 2,
            "nodraft": 0,
            "replays": 0,
            "reruns": 0,
        },
    }


def resident_backends(index):
    return {
        "cuda_int8_dequant": {
            "requested": True,
            "explicit": True,
            "fail_closed": True,
            "effective_backend": "cuda",
            "active_at_end": index > 0,
            "calls": index * 20_016,
            "failures": 0,
            "layout_rejections": 0,
            "fallback_calls": 0,
            "error": None,
        },
        "int8_lm_head": {
            "requested": True,
            "explicit": True,
            "eligible": True,
            "active_at_end": index > 0,
            "active": index > 0,
            "provider": "deltafin_native_cuda",
            "operator_name": "k3_cuda_int8_gemv",
            "native_warps": 1,
            "native_variant": "warp1",
            "native_symbol": "k3_cuda_int8_gemv",
            "native_telemetry_error": None,
            "packed_resident": True,
            "dense_resident": False,
            "native_calls": index * 17,
            "dense_calls": 0,
            "dense_crossovers": 0,
            "runtime_failures": 0,
            "fallback_calls": 0,
            "disable_reason": None,
        },
    }


def write_fixture(root):
    root = Path(root)
    m = manifest()
    (root / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    guard = {
        "schema": "deltafin.guarded-openai-service-preexec.v2",
        "memory_max_bytes": 96 * 1024**3,
        "memory_swap_max_bytes": 0,
        "mem_available_bytes": 80 * 1024**3,
        "minimum_mem_available_bytes": 64 * 1024**3,
        "guarded_runner_path": str(verifier.EXPECTED_GUARD),
        "resolved_service_runner_path": str(verifier.EXPECTED_RUNNER),
        "events_jsonl_path": str((root / "events.jsonl").resolve()),
        "process_scans": [
            {
                "captured_at_utc": f"2026-08-02T00:00:0{i}+00:00",
                "clear": True,
                "visible_process_count": 1,
                "protected_workload_pids": [],
                "concurrent_kimi_pids": [],
                "blocked_uvm_clients": [],
                "allowed_ui_uvm_clients": [],
                "concurrent_openai_service_pids": [],
                "uvm_visibility": {
                    "scope": "fuser_visible_pids",
                    "effective_uid": os.getuid(),
                    "cross_uid_complete": False,
                    "visible_holder_pids": [],
                    "foreign_uid_processes_not_fd_scanned": 0,
                },
            }
            for i in range(2)
        ],
        "checks": {
            "protected_workload_clear": True,
            "concurrent_kimi_clear": True,
            "concurrent_openai_service_clear": True,
            "unrelated_same_uid_nvidia_uvm_clients_clear": True,
            "two_process_scans_clear": True,
            "lock_held": True,
        },
    }
    (root / "guard.json").write_text(json.dumps(guard), encoding="utf-8")
    start = snapshot(read_bytes=0, rchar=0)
    events = [
        {
            "schema": contract.SERVICE_EVENT_SCHEMA,
            "event": "service_start",
            "manifest": m,
            "manifest_sha256": verifier.canonical_sha256(m),
            "runtime_io": start,
            "pid": 123,
        },
        {
            "schema": contract.SERVICE_EVENT_SCHEMA,
            "event": "service_ready",
            "response_memo_entries": 0,
            "model_id": "deltafin-kimi-k3",
            "config": {
                "device": "cuda",
                "spine": "int8",
                "dtype": "torch.float32",
                "approx": False,
                "moe_backend": "cuda",
                "moe_top_k": 16,
                "num_routed_experts": 896,
                "num_shared_experts": 2,
                "performance_environment": dict(verifier.REQUIRED_ENV),
                "spec_exactness_config": {
                    "schema": "deltafin.spec-exactness-config.v1",
                    "approx": False,
                    "device_type": "cuda",
                    "dtype": "torch.float32",
                    "spine": "int8",
                    "moe_backend": "cuda",
                    "moe_top_k": 16,
                    "num_routed_experts": 896,
                    "num_shared_experts": 2,
                    "cuda_moe_active": True,
                    "int8_lm_head": True,
                    "int8_lm_head_requested": True,
                    "int8_kda_qkv": False,
                    "int8_kda_qkv_requested": False,
                },
            },
            "cuda_moe": cuda_state(0),
            "resident_backends": resident_backends(0),
            "runtime_io": start,
        },
    ]
    previous_cuda = cuda_state(0)
    previous_spec = spec_state(0)
    previous_io = start
    phases = contract.request_phases(m["repetitions"])
    for index, phase in enumerate(phases, start=1):
        after = snapshot(
            read_bytes=index * 1000,
            rchar=index * 1200,
            peak=10_000 + index,
        )
        after_cuda = cuda_state(index)
        events.extend(
            [
                {
                    "schema": contract.SERVICE_EVENT_SCHEMA,
                    "event": "request_server_end",
                    "request_index": index,
                    "phase": phase,
                    "input_token_ids": m["oracle"]["input_token_ids"],
                    "max_new": 17,
                    "completion_token_ids": m["oracle"]["completion_token_ids"],
                    "completion_text": m["oracle"]["completion_text"],
                    "finish_reason": "length",
                    "server_ttft_ns": 10_000_000_000,
                    "server_total_ns": 20_000_000_000,
                    "runtime_io_before": previous_io,
                    "runtime_io_after": after,
                    "runtime_io_delta": io_delta(previous_io, after),
                    "cuda_moe_before": previous_cuda,
                    "cuda_moe_after": after_cuda,
                    "cuda_moe_delta": {field: after_cuda[field] - previous_cuda[field] for field in verifier.CACHE_COUNTERS},
                    "phase_time_delta_s": {
                        "resident_io": 2.0,
                        "expert_fetch": 8.0,
                        "compute": 10.0,
                        "moe_kernel": 1.0,
                        "preload_wait": 3.0,
                    },
                    "spec_before": previous_spec,
                    "spec_after": spec_state(index),
                    "spec_stats_delta": {
                        field: spec_state(index)["stats"][field] - previous_spec["stats"][field]
                        for field in verifier.SPEC_COUNTERS
                    },
                    "resident_backends_before": resident_backends(index - 1),
                    "resident_backends_after": resident_backends(index),
                },
                {
                    "schema": contract.SERVICE_EVENT_SCHEMA,
                    "event": "request_client_end",
                    "request_index": index,
                    "phase": phase,
                    "endpoint": "/v1/completions",
                    "response_text": m["oracle"]["completion_text"],
                    "finish_reason": "length",
                    "client_ttft_ns": 10_100_000_000,
                    "client_total_ns": 20_100_000_000,
                },
            ]
        )
        previous_cuda = after_cuda
        previous_spec = spec_state(index)
        previous_io = after
    events.append(
        {
            "schema": contract.SERVICE_EVENT_SCHEMA,
            "event": "service_end",
            "runtime_io": previous_io,
            "runtime_io_delta": io_delta(start, previous_io),
            "cuda_moe": previous_cuda,
            "resident_backends": resident_backends(m["repetitions"]),
        }
    )
    with (root / "events.jsonl").open("w", encoding="utf-8") as stream:
        for event in events:
            stream.write(json.dumps(event) + "\n")
    return events


class VerificationTests(unittest.TestCase):
    def test_complete_exact_cross_request_campaign_is_valid_and_summarized(self):
        with tempfile.TemporaryDirectory() as directory:
            write_fixture(directory)
            report = verifier.verify_campaign(directory)
        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(report["request_count"], 5)
        self.assertEqual(report["metrics"]["cold"]["samples"], 1)
        self.assertEqual(report["metrics"]["second"]["samples"], 1)
        self.assertEqual(report["metrics"]["steady"]["samples"], 3)
        self.assertEqual(report["metrics"]["cold"]["physical_read_bytes_approx"]["median"], 1000)
        self.assertGreater(report["metrics"]["steady"]["steady_tps"]["median"], 0)
        self.assertEqual(
            report["metrics"]["steady"]["client_ttft_s"]["median"], 10.1
        )
        self.assertEqual(report["metrics"]["steady"]["expert_fetch_s"]["median"], 8.0)
        self.assertAlmostEqual(
            report["amplification"]["cold_expert_fetch_zero_time_upper_bound"],
            1 / 0.6,
        )
        summary = verifier.render_round_summary(report)
        self.assertIn("# ROUND_SUMMARY", summary)
        self.assertIn("## Amdahl", summary)
        self.assertIn("## AMPLIFICATION", summary)
        self.assertIn("steady", summary)
        self.assertIn("read_bytes", summary)

    def test_oracle_memo_capacity_and_swap_mutations_fail_closed(self):
        mutations = {
            "token oracle": lambda events: events[2].__setitem__("completion_token_ids", [1, 2]),
            "response memo": lambda events: events[1].__setitem__("response_memo_entries", 32),
            "capacity": lambda events: events[2]["cuda_moe_after"].__setitem__("capacity", 1),
            "process swap": lambda events: events[2]["runtime_io_after"]["process_memory"]["values"].__setitem__("vm_swap_bytes", 1),
            "spec passes": lambda events: events[2]["spec_stats_delta"].__setitem__("passes", 0),
            "resident fallback": lambda events: events[2]["resident_backends_after"]["cuda_int8_dequant"].__setitem__("fallback_calls", 1),
            "cache continuity": lambda events: events[4].__setitem__(
                "cuda_moe_before",
                {**events[4]["cuda_moe_before"], "cache_lru_digest": "different"},
            ),
        }
        for label, mutate in mutations.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                events = write_fixture(directory)
                mutate(events)
                with (Path(directory) / "events.jsonl").open("w", encoding="utf-8") as stream:
                    for event in events:
                        stream.write(json.dumps(event) + "\n")
                report = verifier.verify_campaign(directory)
                self.assertFalse(report["valid"])
                self.assertTrue(any(label.split()[0] in error.lower() for error in report["errors"]), report["errors"])

    def test_missing_client_or_server_event_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            events = write_fixture(directory)
            events = [event for event in events if not (event["event"] == "request_client_end" and event["request_index"] == 3)]
            with (Path(directory) / "events.jsonl").open("w", encoding="utf-8") as stream:
                for event in events:
                    stream.write(json.dumps(event) + "\n")
            report = verifier.verify_campaign(directory)
        self.assertFalse(report["valid"])
        self.assertTrue(any("request 3 client" in error for error in report["errors"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
