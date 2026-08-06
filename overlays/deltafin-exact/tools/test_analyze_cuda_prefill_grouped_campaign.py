import json
from pathlib import Path
import tempfile
import unittest

from analyze_cuda_prefill_grouped_campaign import analyze, BASELINE, CANDIDATE


def _result(name: str, repetition: int, prefill: float) -> dict:
    candidate = name == CANDIDATE
    runtime = {
        "active": True,
        "selected_backend": "cuda",
        "sync_fallbacks": 0,
        "prefill_grouped_active": candidate,
        "prefill_group_size": 4 if candidate else 0,
        "prefill_slots": 2 if candidate else 0,
        "prefill_grouped_failclosed": 0,
        "prefill_grouped_calls": 92 if candidate else 0,
        "prefill_grouped_tokens": 3128 if candidate else 0,
        "prefill_grouped_unique_experts": 18162 if candidate else 0,
        "prefill_grouped_groups": 4577 if candidate else 0,
        "fetch_v2": {
            "grouped_window_batches": 92 if candidate else 0,
            "grouped_window_failures": 0,
            "grouped_window_slot_high_water": 8 if candidate else 0,
        },
    }
    return {
        "valid": True,
        "output_match": True,
        "errors": [],
        "config_name": name,
        "repetition": repetition,
        "run_number": repetition * 2 - (0 if candidate else 1),
        "parsed": {
            "prefill_s": prefill,
            "inference_s": prefill + 0.1,
            "phase_seconds": {"expert_fetch": prefill * 0.7, "preload_wait": 1.0, "resident_io": 4.0},
            "process_vm_hwm_bytes": 6e9 if candidate else 19e9,
            "process_vm_swap_bytes": 0,
            "process_vm_swap_peak_observed_bytes": 0,
            "runner_config": {"approx": False, "moe_top_k": 16, "num_routed_experts": 896, "num_shared_experts": 2},
            "runner_runtime": {"cuda_moe": runtime},
            "runtime_io_prefill_delta": {"process_io": {"counters": {
                "read_bytes": {"delta": 373e9 if candidate else 374e9},
                "rchar": {"delta": 373e9}, "syscr": {"delta": 22000},
            }}},
            "runtime_io_run_delta": {
                "cgroup_v2_memory": {"gauges": {"swap_current_bytes": {"change": 0}}},
                "system_memory": {"swap_free_bytes": {"change": 0}},
            },
        },
    }


class AnalyzePrefillGroupedCampaignTests(unittest.TestCase):
    def test_three_exact_pairs_promote(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for repetition in (1, 2, 3):
                for name, seconds in ((BASELINE, 160.0), (CANDIDATE, 92.0)):
                    directory = root / f"run-{repetition}-{name}"
                    directory.mkdir()
                    (directory / "result.json").write_text(
                        json.dumps(_result(name, repetition, seconds))
                    )
            result = analyze(root)
        self.assertTrue(result["promotion"]["passed"])
        self.assertEqual(
            result["aggregate"]["prefill_s"]["paired_ratio_median"], 0.575
        )

    def test_swap_growth_rejects(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for repetition in (1, 2, 3):
                for name, seconds in ((BASELINE, 160.0), (CANDIDATE, 92.0)):
                    document = _result(name, repetition, seconds)
                    if repetition == 2 and name == CANDIDATE:
                        document["parsed"]["runtime_io_run_delta"]["system_memory"]["swap_free_bytes"]["change"] = -4096
                    directory = root / f"run-{repetition}-{name}"
                    directory.mkdir()
                    (directory / "result.json").write_text(json.dumps(document))
            result = analyze(root)
        self.assertFalse(result["promotion"]["passed"])
        self.assertTrue(
            any(
                "SwapFree" in error
                for audit in result["audits"]
                for error in audit["gate_errors"]
            )
        )


if __name__ == "__main__":
    unittest.main()
