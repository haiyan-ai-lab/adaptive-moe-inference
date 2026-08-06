import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze_prune_topk_run import summarize


class AnalyzePruneTopKRunTests(unittest.TestCase):
    def test_extracts_short_chat_metrics_and_gates(self):
        io = {"process_lifetime": {"process_io": {"counters": {"read_bytes": {"delta": 800}, "rchar": {"delta": 900}}}, "process_memory": {"vm_swap_bytes": {"after": 0}}, "cgroup_v2_memory": {"gauges": {"swap_current_bytes": {"after": 0}}}, "system_memory": {"swap_free_bytes": {"change": 0}}}}
        events = [
            {"event": "run_start", "config": {"moe_top_k": 12, "base_moe_top_k": 16, "num_routed_experts": 896, "num_shared_experts": 2, "device": "cuda", "approx": False}, "runtime_io": {"process_io": {"values": {"read_bytes": 100, "rchar": 200}}}}, {"event": "prefill_done", "duration_ns": 2_000_000_000, "emitted_token_ids": [1], "runtime_io": {"process_io": {"values": {"read_bytes": 300, "rchar": 500}}}},
            {"event": "decode_step", "duration_ns": 1_000_000_000, "emitted_token_ids": [2]},
            {"event": "run_end", "status": "ok", "duration_ns": 3_000_000_000, "emitted_token_ids": [1, 2], "completion_token_ids": [1, 2], "completion_text": "Paris.", "runtime": {"cuda_moe": {"active": True, "calls": 2, "routes": 24, "sync_fallbacks": 0}}, "runtime_io_deltas": io},
        ]
        result = summarize(events, 12)
        self.assertTrue(result["valid_resource_and_cuda_gates"])
        self.assertEqual(result["physical_read_bytes_per_token"], 400)
        self.assertEqual(result["decode_tps"], 1.0)
        self.assertEqual(result["prefill_physical_read_bytes"], 200)
        self.assertEqual(result["decode_physical_read_bytes"], 600)
        self.assertTrue(result["performance_comparable"])

    def test_adaptive_contract_requires_runtime_k_telemetry(self):
        io = {"process_lifetime": {"process_io": {"counters": {"read_bytes": {"delta": 800}, "rchar": {"delta": 900}}}, "process_memory": {"vm_swap_bytes": {"after": 0}}, "cgroup_v2_memory": {"gauges": {"swap_current_bytes": {"after": 0}}}, "system_memory": {"swap_free_bytes": {"change": 0}}}}
        events = [
            {"event": "run_start", "config": {"moe_top_k": 16, "base_moe_top_k": 16, "num_routed_experts": 896, "num_shared_experts": 2, "device": "cuda", "approx": False, "prune_mode": "adaptive", "adaptive_pruning": {"min_k": 2, "mass": 0.9, "max_k": 16}}},
            {"event": "prefill_done", "duration_ns": 2_000_000_000, "emitted_token_ids": [1]},
            {"event": "decode_step", "duration_ns": 1_000_000_000, "emitted_token_ids": [2]},
            {"event": "run_end", "status": "ok", "duration_ns": 3_000_000_000, "emitted_token_ids": [1, 2], "completion_token_ids": [1, 2], "completion_text": "Paris.", "runtime": {"cuda_moe": {"active": True, "calls": 2, "routes": 24, "sync_fallbacks": 0}, "adaptive_routing": {"calls": 4, "selected_k_sum": 20, "selected_k_min": 4, "selected_k_max": 8}}, "runtime_io_deltas": io},
        ]
        self.assertTrue(summarize(events, 16, adaptive=True)["valid_resource_and_cuda_gates"])

    def test_one_token_completion_is_not_a_per_token_performance_result(self):
        io = {"process_lifetime": {"process_io": {"counters": {"read_bytes": {"delta": 800}, "rchar": {"delta": 900}}}, "process_memory": {"vm_swap_bytes": {"after": 0}}, "cgroup_v2_memory": {"gauges": {"swap_current_bytes": {"after": 0}}}, "system_memory": {"swap_free_bytes": {"change": 0}}}}
        events = [
            {"event": "run_start", "config": {"moe_top_k": 16, "base_moe_top_k": 16, "num_routed_experts": 896, "num_shared_experts": 2, "device": "cuda", "approx": False}},
            {"event": "prefill_done", "duration_ns": 2_000_000_000, "emitted_token_ids": [1]},
            {"event": "run_end", "status": "ok", "duration_ns": 2_000_000_000, "emitted_token_ids": [1], "completion_token_ids": [1], "completion_text": "。", "runtime": {"cuda_moe": {"active": True, "calls": 1, "routes": 16, "sync_fallbacks": 0}}, "runtime_io_deltas": io},
        ]
        result = summarize(events, 16)
        self.assertFalse(result["performance_comparable"])
        self.assertIsNone(result["decode_tps"])
        self.assertIsNone(result["physical_read_bytes_per_token"])
        self.assertEqual(result["total_physical_read_bytes"], 800)

    def test_structural_contract_requires_plan_and_runtime_telemetry(self):
        io = {"process_lifetime": {"process_io": {"counters": {"read_bytes": {"delta": 800}, "rchar": {"delta": 900}}}, "process_memory": {"vm_swap_bytes": {"after": 0}}, "cgroup_v2_memory": {"gauges": {"swap_current_bytes": {"after": 0}}}, "system_memory": {"swap_free_bytes": {"change": 0}}}}
        plan = {"active": True, "total_layers": 93, "active_layers": list(range(84)), "skipped_layers": list(range(84, 93)), "bypass_moe_layers": [], "shared_experts_kept": 2}
        events = [
            {"event": "run_start", "config": {"moe_top_k": 16, "base_moe_top_k": 16, "num_routed_experts": 896, "num_shared_experts": 2, "device": "cuda", "approx": False, "prune_mode": "structural", "structural_pruning": plan}},
            {"event": "prefill_done", "duration_ns": 2_000_000_000, "emitted_token_ids": [1]},
            {"event": "decode_step", "duration_ns": 1_000_000_000, "emitted_token_ids": [2]},
            {"event": "run_end", "status": "ok", "duration_ns": 3_000_000_000, "emitted_token_ids": [1, 2], "completion_token_ids": [1, 2], "completion_text": "Paris.", "runtime": {"cuda_moe": {"active": True, "calls": 2, "routes": 24, "sync_fallbacks": 0}, "structural_pruning": {"active": True, "skipped_layers": plan["skipped_layers"], "layer_skip_calls": 8, "active_layer_calls": 84, "streamed_spine_read_layers": list(range(84))}}, "runtime_io_deltas": io},
        ]
        result = summarize(events, 16, structural=True)
        self.assertTrue(result["valid_resource_and_cuda_gates"])
        self.assertTrue(result["structural_pruning"]["active"])

        events[-1]["status"] = "interrupted"
        self.assertFalse(summarize(events, 16, structural=True)["valid_resource_and_cuda_gates"])
        early = summarize(
            events, 16, structural=True, allow_quality_early_stop=True
        )
        self.assertTrue(early["valid_resource_and_cuda_gates"])
        self.assertTrue(early["quality_early_stop_accepted"])
        events[-1]["status"] = "ok"

        events[0]["config"]["prune_mode"] = "structural_layer_topk"
        events[0]["config"]["layer_aware_topk"] = {
            "active": True,
            "default_k": 8,
            "critical_layers": [12, 24],
            "max_k": 16,
            "calls_by_layer": {},
            "routes_by_k": {},
        }
        events[-1]["runtime"]["layer_aware_topk"] = {
            "active": True,
            "default_k": 8,
            "critical_layers": [12, 24],
            "max_k": 16,
            "calls_by_layer": {"12": 1, "13": 1},
            "routes_by_k": {"16": 1, "8": 1},
        }
        layer_aware = summarize(events, 16, structural=True, layer_aware=True)
        self.assertTrue(layer_aware["valid_resource_and_cuda_gates"])
        self.assertEqual(layer_aware["layer_aware_topk"]["default_k"], 8)

    def test_opt_in_layer_io_requires_all_active_layers(self):
        io = {"process_lifetime": {"process_io": {"counters": {"read_bytes": {"delta": 800}, "rchar": {"delta": 900}}}, "process_memory": {"vm_swap_bytes": {"after": 0}}, "cgroup_v2_memory": {"gauges": {"swap_current_bytes": {"after": 0}}}, "system_memory": {"swap_free_bytes": {"change": 0}}}}
        plan = {"active": True, "total_layers": 93, "active_layers": [0, 1], "skipped_layers": list(range(2, 93)), "bypass_moe_layers": [], "shared_experts_kept": 2}
        layer_records = {"0": {"calls": 1}, "1": {"calls": 1}}
        expert_records = {"1": {"calls": 1}}
        events = [
            {"event": "run_start", "config": {"moe_top_k": 16, "base_moe_top_k": 16, "num_routed_experts": 896, "num_shared_experts": 2, "device": "cuda", "approx": True, "prune_mode": "structural", "structural_pruning": plan, "layer_io_telemetry": True}},
            {"event": "prefill_done", "duration_ns": 2_000_000_000, "emitted_token_ids": [1]},
            {"event": "decode_step", "duration_ns": 1_000_000_000, "emitted_token_ids": [2]},
            {"event": "run_end", "status": "ok", "duration_ns": 3_000_000_000, "emitted_token_ids": [1, 2], "completion_token_ids": [1, 2], "completion_text": "ok", "runtime": {"cuda_moe": {"active": True, "calls": 2, "routes": 32, "sync_fallbacks": 0}, "structural_pruning": {"active": True, "active_layers": [0, 1], "skipped_layers": plan["skipped_layers"], "layer_skip_calls": 91, "active_layer_calls": 2, "streamed_spine_read_layers": [0, 1]}, "spine_layer_io": {"enabled": True, "by_layer": dict(layer_records)}, "expert_layer_io": {"enabled": True, "by_layer": dict(expert_records)}, "layer_phase": {"enabled": True, "by_layer": dict(layer_records)}}, "runtime_io_deltas": io},
        ]
        result = summarize(events, 16, structural=True)
        self.assertTrue(result["valid_resource_and_cuda_gates"], result["gate_errors"])
        self.assertEqual(len(result["spine_layer_io"]["by_layer"]), 2)
        self.assertEqual(len(result["expert_layer_io"]["by_layer"]), 1)
        events[-1]["runtime"]["expert_layer_io"]["by_layer"].pop("1")
        failed = summarize(events, 16, structural=True)
        self.assertIn(
            "expert per-layer telemetry count 0 differs from expected layer count 1",
            failed["gate_errors"],
        )

    def test_shared_resident_requirement_fails_closed(self):
        io = {"process_lifetime": {"process_io": {"counters": {"read_bytes": {"delta": 800}, "rchar": {"delta": 900}}}, "process_memory": {"vm_swap_bytes": {"after": 0}}, "cgroup_v2_memory": {"gauges": {"swap_current_bytes": {"after": 0}}}, "system_memory": {"swap_free_bytes": {"change": 0}}}}
        plan = {"active": True, "total_layers": 93, "active_layers": [0, 1], "skipped_layers": list(range(2, 93)), "bypass_moe_layers": [], "shared_experts_kept": 2}
        events = [
            {"event": "run_start", "config": {"moe_top_k": 16, "base_moe_top_k": 16, "num_routed_experts": 896, "num_shared_experts": 2, "device": "cuda", "approx": True, "prune_mode": "structural", "structural_pruning": plan, "required_shared_resident_bytes": 100}},
            {"event": "prefill_done", "duration_ns": 2_000_000_000, "emitted_token_ids": [1]},
            {"event": "decode_step", "duration_ns": 1_000_000_000, "emitted_token_ids": [2]},
            {"event": "run_end", "status": "ok", "duration_ns": 3_000_000_000, "emitted_token_ids": [1, 2], "completion_token_ids": [1, 2], "completion_text": "ok", "runtime": {"cuda_moe": {"active": True, "calls": 2, "routes": 32, "sync_fallbacks": 0}, "structural_pruning": {"active": True, "active_layers": [0, 1], "skipped_layers": plan["skipped_layers"], "layer_skip_calls": 91, "active_layer_calls": 2, "streamed_spine_read_layers": [0, 1]}, "shared_resident": {"enabled": True, "resident_bytes": 100, "layers": 1, "capacity_rejections": 0}}, "runtime_io_deltas": io},
        ]
        result = summarize(events, 16, structural=True)
        self.assertTrue(result["valid_resource_and_cuda_gates"], result["gate_errors"])
        events[-1]["runtime"]["shared_resident"]["resident_bytes"] = 99
        failed = summarize(events, 16, structural=True)
        self.assertIn("shared resident bytes differ from requirement", failed["gate_errors"])


if __name__ == "__main__":
    unittest.main()
