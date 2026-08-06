#!/usr/bin/env python3
"""Runtime I/O evidence and exact CUDA benchmark contract tests."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest


TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import bench  # noqa: E402


def snapshot(
    *, rchar: int, read_bytes: int, hwm: int = 100,
    rss: int = 80, swap: int = 0, mem_available: int = 1_000,
    swap_free: int = 500,
):
    return {
        "pid": 77,
        "process_io": {
            "available": True,
            "values": {
                "rchar": rchar,
                "read_bytes": read_bytes,
                "wchar": 0,
                "syscr": 0,
                "syscw": 0,
                "write_bytes": 0,
            },
        },
        "process_memory": {
            "available": True,
            "values": {
                "vm_hwm_bytes": hwm,
                "vm_rss_bytes": rss,
                "vm_swap_bytes": swap,
            },
        },
        "system_memory": {
            "available": True,
            "values": {
                "mem_available_bytes": mem_available,
                "swap_total_bytes": 1_000,
                "swap_free_bytes": swap_free,
            },
        },
        "cgroup_v2_io": {"available": False, "totals": {}},
    }


class TestStructuredRuntimeIO(unittest.TestCase):
    def events(self):
        start = snapshot(rchar=100, read_bytes=1_000)
        prefill = snapshot(rchar=200, read_bytes=1_100, hwm=150)
        first = snapshot(rchar=320, read_bytes=1_240, hwm=220)
        second = snapshot(
            rchar=470, read_bytes=1_360, hwm=300, rss=240,
            mem_available=900,
        )
        end = snapshot(
            rchar=500, read_bytes=1_360, hwm=310, rss=220,
            mem_available=910,
        )
        return [
            {
                "event": "run_start",
                "config": {"runtime_io_evidence": True},
                "input_token_ids": [1],
                "runtime_io": start,
            },
            {
                "event": "prefill_done",
                "duration_ns": 10,
                "runtime_io": prefill,
                "cuda_moe": None,
            },
            {
                "event": "decode_step",
                "duration_ns": 100,
                "emitted_token_ids": [2],
                "runtime_io": first,
                "cuda_moe": None,
            },
            {
                "event": "decode_step",
                "duration_ns": 200,
                "emitted_token_ids": [3],
                "runtime_io": second,
                "cuda_moe": None,
            },
            {
                "event": "run_end",
                "status": "ok",
                "duration_ns": 400,
                "completion_token_ids": [1, 2, 3],
                "completion_text": "abc",
                "runtime": {},
                "phase_seconds": {
                    "resident_io": 7.0,
                    "expert_fetch": 11.0,
                    "preload_wait": 2.0,
                },
                "runtime_io": end,
            },
        ]

    def test_parser_keeps_physical_and_logical_reads_distinct(self):
        parsed = bench.parse_structured_events(self.events(), warmup_steps=1)
        self.assertEqual(parsed["runtime_io_prefill_delta"]["process_io"]
                         ["counters"]["read_bytes"]["delta"], 100)
        self.assertEqual(parsed["runtime_io_decode_delta"]["process_io"]
                         ["counters"]["read_bytes"]["delta"], 260)
        self.assertEqual(parsed["steady_physical_read_bytes_approx"], 120)
        self.assertEqual(
            parsed["steady_physical_read_bytes_approx_per_token"], 120.0
        )
        self.assertEqual(parsed["steady_logical_rchar"], 150)
        self.assertEqual(parsed["steady_logical_rchar_per_token"], 150.0)
        self.assertEqual(parsed["process_vm_hwm_bytes"], 300)
        self.assertEqual(parsed["process_vm_swap_bytes"], 0)
        self.assertEqual(parsed["process_vm_swap_peak_observed_bytes"], 0)
        self.assertEqual(parsed["system_mem_available_bytes"], 900)
        self.assertEqual(
            parsed["system_mem_available_min_observed_bytes"], 900
        )
        self.assertEqual(parsed["system_swap_free_min_observed_bytes"], 500)
        self.assertEqual(parsed["phase_seconds"]["expert_fetch"], 11.0)

    def test_old_event_stream_remains_parseable_without_io(self):
        events = self.events()
        for event in events:
            event.pop("runtime_io", None)
        parsed = bench.parse_structured_events(events, warmup_steps=1)
        self.assertIsNone(parsed["runtime_io_steady_delta"])
        self.assertIsNone(parsed["steady_physical_read_bytes_approx"])
        self.assertIsNone(parsed["steady_logical_rchar"])


class TestRuntimeIOContract(unittest.TestCase):
    def parsed(self):
        return bench.parse_structured_events(
            TestStructuredRuntimeIO().events(), warmup_steps=1
        )

    def test_required_clean_evidence_passes(self):
        self.assertEqual(
            bench.performance_contract_errors(
                {"K3_REQUIRE_RUNTIME_IO": "1"}, self.parsed()
            ),
            [],
        )

    def test_required_evidence_rejects_swap_and_counter_reset(self):
        parsed = self.parsed()
        parsed["process_vm_swap_peak_observed_bytes"] = 4096
        parsed["runtime_io_steady_delta"]["process_io"]["counters"][
            "read_bytes"
        ]["reset_detected"] = True
        errors = bench.performance_contract_errors(
            {"K3_REQUIRE_RUNTIME_IO": "1"}, parsed
        )
        self.assertTrue(any("VmSwap" in error for error in errors))
        self.assertTrue(any("read_bytes counter reset" in error
                            for error in errors))

    def test_system_swap_change_is_reported_but_not_attributed_to_child(self):
        parsed = self.parsed()
        parsed["runtime_io_run_delta"]["system_memory"][
            "swap_free_bytes"
        ]["change"] = -4096
        self.assertEqual(
            bench.performance_contract_errors(
                {"K3_REQUIRE_RUNTIME_IO": "1"}, parsed
            ),
            [],
        )

    def test_explicit_memory_floor_and_no_system_swap_growth_contracts(self):
        parsed = self.parsed()
        parsed["system_mem_available_min_observed_bytes"] = 20 * 1024 ** 3
        environment = {
            "K3_REQUIRE_RUNTIME_IO": "1",
            "K3_REQUIRE_MIN_MEM_AVAILABLE_GIB": "16",
            "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH": "1",
        }
        self.assertEqual(
            bench.performance_contract_errors(environment, parsed), []
        )
        parsed["system_mem_available_min_observed_bytes"] = 15 * 1024 ** 3
        parsed["runtime_io_run_delta"]["system_memory"][
            "swap_free_bytes"
        ]["change"] = -4096
        errors = bench.performance_contract_errors(environment, parsed)
        self.assertTrue(any("minimum MemAvailable" in error for error in errors))
        self.assertTrue(any("SwapFree decreased" in error for error in errors))

    def test_missing_run_delta_reports_error_instead_of_crashing(self):
        parsed = self.parsed()
        parsed["runtime_io_run_delta"] = None
        errors = bench.performance_contract_errors(
            {
                "K3_REQUIRE_RUNTIME_IO": "1",
                "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH": "1",
            },
            parsed,
        )
        self.assertTrue(
            any("SwapFree change telemetry is unavailable" in error
                for error in errors)
        )


class TestRecordOnceContract(unittest.TestCase):
    @staticmethod
    def parsed(status):
        return {
            "runner_config": {"device": "cuda:0", "moe_backend": "cuda"},
            "runner_runtime": {"cuda_moe": status},
        }

    def test_record_once_requires_executed_cuda_path(self):
        status = {
            "active": True,
            "selected_backend": "cuda",
            "enabled": True,
            "reason": None,
            "budget_ready": True,
            "capacity": 368,
            "calls": 2,
            "routes": 32,
            "t1_fast_enabled": True,
            "t1_fast_calls": 2,
            "t1_record_once_enabled": True,
            "t1_record_once_calls": 2,
        }
        environment = {
            "K3_MOE": "cuda",
            "K3_CUDA_EXPERT_CACHE": "368",
            "K3_CUDA_T1_FAST": "1",
            "K3_CUDA_T1_RECORD_ONCE": "1",
        }
        self.assertEqual(
            bench.performance_contract_errors(
                environment, self.parsed(status)
            ),
            [],
        )
        status["t1_record_once_calls"] = 0
        errors = bench.performance_contract_errors(
            environment, self.parsed(status)
        )
        self.assertTrue(any("record-once executed no calls" in error
                            for error in errors))


class TestExactSpineAndCacheContracts(unittest.TestCase):
    def test_full_moe_config_is_explicit(self):
        config = {
            "base_moe_top_k": 16,
            "moe_top_k": 16,
            "num_routed_experts": 896,
            "num_shared_experts": 2,
            "approx": False,
        }
        parsed = {"runner_config": config, "runner_runtime": {}}
        environment = {"K3_REQUIRE_EXACT_FULL_MOE": "1"}
        self.assertEqual(
            bench.performance_contract_errors(environment, parsed), []
        )
        config["num_shared_experts"] = 1
        errors = bench.performance_contract_errors(environment, parsed)
        self.assertTrue(any("num_shared_experts" in error for error in errors))

    def test_spine_resident_request_matches_runtime_telemetry(self):
        config = {
            "spine_stream_nocache": True,
            "spine_resident_requested_bytes": 24_000_000_000,
            "spine_resident_bytes": 23_500_000_000,
            "spine_resident_layers": 41,
            "spine_anonymous_cache_requested": None,
        }
        parsed = {"runner_config": config, "runner_runtime": {}}
        environment = {
            "K3_SPINE_STREAM_NOCACHE": "1",
            "K3_SPINE_RESIDENT_GB": "24",
            "K3_REQUIRE_SPINE_RESIDENT_LAYERS": "41",
            "K3_REQUIRE_SPINE_RESIDENT_BYTES": "23500000000",
        }
        self.assertEqual(
            bench.performance_contract_errors(environment, parsed), []
        )
        config["spine_resident_bytes"] = 24_000_000_001
        errors = bench.performance_contract_errors(environment, parsed)
        self.assertTrue(any("exceeded requested budget" in error
                            for error in errors))
        config["spine_resident_bytes"] = 23_500_000_000
        config["spine_resident_layers"] = 40
        errors = bench.performance_contract_errors(environment, parsed)
        self.assertTrue(any("expected exact plan" in error
                            for error in errors))

    def test_cuda_cache_requires_complete_even_layer_quota(self):
        status = {
            "active": True,
            "selected_backend": "cuda",
            "enabled": True,
            "reason": None,
            "budget_ready": True,
            "capacity": 368,
            "calls": 92,
            "routes": 1472,
            "layer_counts": {str(layer): 4 for layer in range(92)},
        }
        parsed = {
            "runner_config": {"device": "cuda:0", "moe_backend": "cuda"},
            "runner_runtime": {"cuda_moe": status},
        }
        environment = {
            "K3_MOE": "cuda",
            "K3_CUDA_EXPERT_CACHE": "368",
            "K3_CUDA_EXPERT_CACHE_LAYERS": "92",
        }
        self.assertEqual(
            bench.performance_contract_errors(environment, parsed), []
        )
        status["layer_counts"].pop("91")
        errors = bench.performance_contract_errors(environment, parsed)
        self.assertTrue(any("all 92 layer strata" in error
                            for error in errors))


if __name__ == "__main__":
    unittest.main(verbosity=2)
