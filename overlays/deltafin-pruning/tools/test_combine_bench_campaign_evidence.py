#!/usr/bin/env python3
"""GPU-free integration tests for cross-campaign evidence selection."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from tools import combine_bench_campaign_evidence as combiner


SCRIPT = Path(__file__).with_name("combine_bench_campaign_evidence.py")
DEPTH_BY_CONFIG = {
    "packed-t2-spine-preload-depth1": 1,
    "packed-t2-spine-preload-depth2": 2,
    "packed-t2-spine-preload-depth4": 4,
}
CONFIGS = tuple(DEPTH_BY_CONFIG)
BASELINE_CONFIG = CONFIGS[0]
ORACLE_IDS = [10, 11, 12]
ORACLE_TEXT = " exact"
COMMON_ENV = {
    "K3_APPROX": "0",
    "K3_DEV": "cuda",
    "K3_DTYPE": "fp32",
    "K3_CUDA_EXPERT_CACHE": "368",
    "K3_CUDA_EXPERT_CACHE_LAYERS": "92",
    "K3_CUDA_INT8_DEQUANT": "on",
    "K3_CUDA_INT8_GEMV_WARPS": "1",
    "K3_INT8_LM_HEAD": "1",
    "K3_MOE": "cuda",
    "K3_MOE_TOP_K": "16",
    "K3_NATIVE_INT8": "on",
    "K3_PRELOAD": "1",
    "K3_REQUIRE_EXACT_FULL_MOE": "1",
    "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH": "1",
    "K3_REQUIRE_RUNTIME_IO": "1",
    "K3_REQUIRE_SPEC_ACCEPTED": "1",
    "K3_REQUIRE_SPEC_DRAFTED": "1",
    "K3_REQUIRE_SPEC_FULL_ACCEPTS": "1",
    "K3_REQUIRE_SPEC_PASSES": "1",
    "K3_SPEC": "1",
    "K3_SPEC_AUDIT": "1",
    "K3_SPEC_DEPTH": "1",
    "K3_SPEC_ROLLBACK": "replay",
    "K3_SPINE": "int8",
}
PER_CONFIG_ENV = {
    config: {"K3_SPINE_PRELOAD_DEPTH": str(depth)}
    for config, depth in DEPTH_BY_CONFIG.items()
}


def _runner_config(depth: int) -> dict:
    return {
        "approx": False,
        "base_moe_top_k": 16,
        "cuda_int8_dequant": {
            "active_at_end": False,
            "attempts": 0,
            "calls": 0,
            "effective_backend": "cuda",
            "error": None,
            "explicit": True,
            "fail_closed": True,
            "failures": 0,
            "fallback_calls": 0,
            "last_error": None,
            "layout_rejections": 0,
            "mode": "on",
            "pack": True,
            "requested": True,
        },
        "device": "cuda",
        "dtype": "torch.float32",
        "int8_lm_head_requested": True,
        "moe_backend": "cuda",
        "moe_top_k": 16,
        "num_routed_experts": 896,
        "num_shared_experts": 2,
        "packed_q8_head_backend": {
            "available": True,
            "canary": {"analytical_exact": True, "max_abs": 0.0},
            "device": "cuda",
            "dtype": "torch.float32",
            "operator": "k3_cuda_int8_gemv",
            "provider": "deltafin_native_cuda",
            "symbol_present": True,
        },
        "preload": True,
        "runtime_io_evidence": True,
        "spec": {
            "audit": True,
            "depth": 1,
            "rollback": "replay",
            "stats": {
                "accepted": 0,
                "drafted": 0,
                "emitted": 0,
                "full_accepts": 0,
                "nodraft": 0,
                "passes": 0,
                "replays": 0,
                "reruns": 0,
            },
            "verifier_events": [],
        },
        "spine_preload": True,
        "spine_preload_depth": depth,
    }


def _runner_runtime(depth: int) -> dict:
    return {
        "cuda_int8_dequant": {
            "active_at_end": True,
            "attempts": 20016,
            "calls": 20016,
            "effective_backend": "cuda",
            "elements": 870069043200,
            "error": None,
            "explicit": True,
            "fail_closed": True,
            "failures": 0,
            "fallback_calls": 0,
            "last_error": None,
            "layout_rejections": 0,
            "mode": "on",
            "output_bytes": 3480276172800,
            "pack": True,
            "quantized_bytes": 870069043200,
            "requested": True,
            "scale_bytes": 295537664,
        },
        "cuda_moe": {
            "active": True,
            "budget_ready": True,
            "calls": 1472,
            "capacity": 368,
            "enabled": True,
            "layer_counts": {str(layer): 4 for layer in range(92)},
            "reason": None,
            "requested_backend": "cuda",
            "requested_capacity": 368,
            "routes": 30912,
            "selected_backend": "cuda",
            "sync_fallbacks": 0,
            "telemetry_error": None,
            "allocator_telemetry_error": None,
        },
        "int8_lm_head": {
            "active": True,
            "active_at_end": True,
            "dense_calls": 0,
            "dense_crossovers": 0,
            "dense_resident": False,
            "eligible": True,
            "explicit": True,
            "fallback_calls": 0,
            "native_calls": 17,
            "native_symbol": "k3_cuda_int8_gemv",
            "native_telemetry_error": None,
            "native_tokens": 17,
            "native_variant": "warp1",
            "native_warps": 1,
            "packed_calls": 17,
            "provider": "deltafin_native_cuda",
            "requested": True,
            "runtime_failures": 0,
        },
        "spec": {
            "audit": True,
            "depth": 1,
            "rollback": "replay",
            "stats": {
                "accepted": 1,
                "drafted": 1,
                "emitted": 2,
                "full_accepts": 1,
                "nodraft": 0,
                "passes": 1,
                "replays": 0,
                "reruns": 0,
            },
            "verifier_events": [
                {
                    "actual_d": 1,
                    "actual_verify_t": 2,
                    "audit_enabled": True,
                    "capture_required": True,
                    "requested_d": 1,
                    "source": "spec",
                }
            ],
        },
        "spine_preload": {
            "canceled": 0,
            "completed": 1488,
            "depth": depth,
            "enabled": True,
            "max_pending": depth,
            "passes": 16,
            "submitted": 1488,
        },
    }


def _result(config: str, source_repetition: int, run_number: int) -> dict:
    depth = DEPTH_BY_CONFIG[config]
    environment = {**COMMON_ENV, **PER_CONFIG_ENV[config]}
    swap_free = 64 * 1024**3
    cgroup = {
        "available": True,
        "events": {
            "values": {
                "oom": 0,
                "oom_kill": 0,
                "oom_group_kill": 0,
            }
        },
        "gauges": {"swap_current_bytes": {"value": 0}},
    }
    return {
        "schema": "deltafin.benchmark.v1",
        "record_type": "run",
        "run_number": run_number,
        "repetition": source_repetition,
        "config_name": config,
        "returncode": 0,
        "timed_out": False,
        "valid": True,
        "errors": [],
        "output_match": True,
        "expected_completion_token_ids": ORACLE_IDS,
        "expected_completion_text": ORACLE_TEXT,
        "effective_performance_environment": environment,
        "environment_delta": environment,
        "state_before": {
            "linux_system_memory": {"values": {"swap_free_bytes": swap_free}}
        },
        "state_after": {
            "linux_system_memory": {
                "values": {"swap_free_bytes": swap_free + 4096}
            }
        },
        "parsed": {
            "completion_token_ids": ORACLE_IDS,
            "completion_text": ORACLE_TEXT,
            "runner_config": _runner_config(depth),
            "runner_runtime": _runner_runtime(depth),
            "runner_status": "ok",
            "steady_tps": {
                CONFIGS[0]: 0.050,
                CONFIGS[1]: 0.060,
                CONFIGS[2]: 0.049,
            }[config]
            + source_repetition / 10000,
            "steady_physical_read_bytes_approx_per_token": {
                CONFIGS[0]: 1000,
                CONFIGS[1]: 900,
                CONFIGS[2]: 1100,
            }[config]
            + source_repetition,
            "steady_logical_rchar_per_token": 2000 + source_repetition,
            "process_vm_swap_bytes": 0,
            "process_vm_swap_peak_observed_bytes": 0,
            "system_swap_free_min_observed_bytes": swap_free,
            "runtime_io_start": {"cgroup_v2_memory": cgroup},
            "runtime_io_run_end": {"cgroup_v2_memory": cgroup},
            "runtime_io_run_delta": {
                "cgroup_v2_memory": {
                    "events": {
                        "oom": {"delta": 0},
                        "oom_kill": {"delta": 0},
                        "oom_group_kill": {"delta": 0},
                    },
                    "gauges": {"swap_current_bytes": {"after": 0}},
                },
                "system_memory": {
                    "swap_free_bytes": {"change": 4096}
                },
            },
            "runtime_io_steady_delta": {
                "process_io": {
                    "counters": {
                        "rchar": {
                            "available": True,
                            "delta": 2000,
                            "reset_detected": False,
                        },
                        "read_bytes": {
                            "available": True,
                            "delta": 1000,
                            "reset_detected": False,
                        },
                    }
                }
            },
        },
    }


class CombineBenchCampaignEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.sources = self.root / "sources"
        self.sources.mkdir()
        self.selections = []
        base_mtime_ns = 1_700_000_000_000_000_000
        run_number = 0
        for repetition in (1, 2, 3):
            for config in CONFIGS:
                run_number += 1
                run_dir = self.sources / f"run-{run_number:03d}-{config}"
                run_dir.mkdir()
                path = run_dir / "result.json"
                path.write_text(
                    json.dumps(
                        _result(config, repetition, run_number), sort_keys=True
                    ),
                    encoding="utf-8",
                )
                mtime_ns = base_mtime_ns + run_number
                os.utime(path, ns=(mtime_ns, mtime_ns))
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                self.selections.append(
                    {
                        "result": str(path.relative_to(self.root)),
                        "sha256": digest,
                        "source_mtime_ns": mtime_ns,
                        "source_repetition": repetition,
                        "source_rotate_block": f"sources#rep={repetition}",
                        "source_run_number": run_number,
                        "target_config": config,
                        "target_repetition": repetition,
                    }
                )

        run_number += 1
        excluded_dir = self.sources / f"run-{run_number:03d}-{CONFIGS[2]}-retry"
        excluded_dir.mkdir()
        excluded_path = excluded_dir / "result.json"
        excluded_document = _result(CONFIGS[2], 4, run_number)
        excluded_document["valid"] = False
        excluded_document["errors"] = ["depth4 retry failed resource contract"]
        excluded_path.write_text(
            json.dumps(excluded_document, sort_keys=True), encoding="utf-8"
        )
        excluded_mtime_ns = base_mtime_ns + run_number
        os.utime(excluded_path, ns=(excluded_mtime_ns, excluded_mtime_ns))
        self.excluded_evidence = [
            {
                "exclusion_class": "invalid",
                "exclusion_reason": "raw run valid=false: resource contract failed",
                "result": str(excluded_path.relative_to(self.root)),
                "sha256": hashlib.sha256(excluded_path.read_bytes()).hexdigest(),
                "source_mtime_ns": excluded_mtime_ns,
                "source_repetition": 4,
                "source_rotate_block": "sources#rep=4",
                "source_run_number": run_number,
            }
        ]
        self.manifest = {
            "schema": "deltafin.bench_campaign_selection.v1",
            "name": "spine-preload-combined-test",
            "baseline_config": BASELINE_CONFIG,
            "expected_configs": list(CONFIGS),
            "expected_repetitions": [1, 2, 3],
            "oracle": {
                "completion_token_ids": ORACLE_IDS,
                "completion_text": ORACLE_TEXT,
            },
            "environment_contract": {
                "common": COMMON_ENV,
                "per_config": PER_CONFIG_ENV,
            },
            "candidate_campaigns": ["sources"],
            "excluded_evidence": self.excluded_evidence,
            "selection_policy": {
                "chronology": [
                    "source_mtime_ns",
                    "source_run_number",
                    "source_result",
                ],
                "invalid_handling": "record-exclusion-reason",
                "name": "earliest-three-valid-per-config",
                "promotion": {
                    "all_cross_product_tps_ratios_strictly_gt": 1.05,
                    "candidate_min_gt_baseline_max": True,
                },
                "target_repetition_semantics": "ordinal-display-only",
                "valid_per_config": 3,
                "surplus_valid_handling": (
                    "record-reason-and-prove-after-earliest-three"
                ),
            },
            "selections": self.selections,
        }
        self.manifest_path = self.root / "selection.json"
        self.write_manifest()
        self.output = self.root / "combined"

    def tearDown(self):
        self.tempdir.cleanup()

    def write_manifest(self):
        self.manifest_path.write_text(
            json.dumps(self.manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def mutate_source(self, selection_index, mutate):
        selection = self.selections[selection_index]
        path = self.root / selection["result"]
        stat = path.stat()
        document = json.loads(path.read_text(encoding="utf-8"))
        mutate(document)
        path.write_text(json.dumps(document, sort_keys=True), encoding="utf-8")
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        selection["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.write_manifest()

    def run_tool(self, *extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--manifest",
                str(self.manifest_path),
                "--output-dir",
                str(self.output),
                *extra,
            ],
            check=False,
            capture_output=True,
            text=True,
        )

    def test_dry_run_validates_complete_selection_without_writing(self):
        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(completed.stdout)
        self.assertEqual(report["status"], "valid")
        self.assertEqual(report["selected_runs"], 9)
        self.assertEqual(report["repetitions"], [1, 2, 3])
        self.assertIsNone(report["all_resource_gates_pass"])
        self.assertIsNone(report["service_memory_limits_verified"])
        self.assertIn("content-addressed service sidecars", report["service_memory_limits_reason"])
        self.assertFalse(self.output.exists())

    def test_dry_run_final_recheck_rejects_source_mtime_race(self):
        original_mapping = combiner._validate_selection_mapping

        def validate_then_touch_source(runs, excluded, configs):
            original_mapping(runs, excluded, configs)
            source = self.root / self.selections[0]["result"]
            stat = source.stat()
            os.utime(
                source,
                ns=(stat.st_atime_ns, stat.st_mtime_ns + 1),
            )

        with mock.patch.object(
            combiner,
            "_validate_selection_mapping",
            side_effect=validate_then_touch_source,
        ):
            with self.assertRaisesRegex(
                combiner.EvidenceError, "source changed at end of validation"
            ):
                combiner.validate_selection(self.manifest_path)

    def test_dry_run_final_recheck_rejects_candidate_inventory_race(self):
        original_mapping = combiner._validate_selection_mapping

        def validate_then_add_candidate(runs, excluded, configs):
            original_mapping(runs, excluded, configs)
            new_run = self.sources / "run-999-late"
            new_run.mkdir()
            (new_run / "result.json").write_text("{}\n", encoding="utf-8")

        with mock.patch.object(
            combiner,
            "_validate_selection_mapping",
            side_effect=validate_then_add_candidate,
        ):
            with self.assertRaisesRegex(
                combiner.EvidenceError,
                "candidate inventory changed at end of validation",
            ):
                combiner.validate_selection(self.manifest_path)

    def test_matrix_must_be_exact_three_spine_preload_configs(self):
        reduced = list(CONFIGS[:2])
        self.manifest["expected_configs"] = reduced
        self.manifest["environment_contract"]["per_config"] = {
            config: PER_CONFIG_ENV[config] for config in reduced
        }
        self.manifest["selections"] = [
            selection
            for selection in self.selections
            if selection["target_config"] in reduced
        ]
        self.write_manifest()

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("exact spine preload config matrix", completed.stderr)

    def test_manifest_must_declare_fixed_selection_policy(self):
        self.manifest["selection_policy"]["name"] = "manual-pick"
        self.write_manifest()

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("selection_policy must equal", completed.stderr)
        self.assertIn("earliest-three-valid-per-config", completed.stderr)

    def test_candidate_inventory_requires_invalid_exclusion_evidence(self):
        self.manifest["excluded_evidence"] = []
        self.write_manifest()

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("candidate inventory mismatch", completed.stderr)
        self.assertIn("retry/result.json", completed.stderr)

    def test_excluded_evidence_must_have_invalid_raw_verdict(self):
        entry = self.excluded_evidence[0]
        path = self.root / entry["result"]
        stat = path.stat()
        document = json.loads(path.read_text(encoding="utf-8"))
        document["valid"] = True
        document["errors"] = []
        path.write_text(json.dumps(document, sort_keys=True), encoding="utf-8")
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.write_manifest()

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("excluded evidence must be invalid", completed.stderr)

    def test_later_valid_surplus_is_allowed_after_earliest_three(self):
        entry = self.excluded_evidence[0]
        path = self.root / entry["result"]
        stat = path.stat()
        document = json.loads(path.read_text(encoding="utf-8"))
        document["valid"] = True
        document["errors"] = []
        path.write_text(json.dumps(document, sort_keys=True), encoding="utf-8")
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        entry["exclusion_class"] = "later-valid-surplus"
        entry["exclusion_reason"] = "fourth valid result after earliest three"
        self.write_manifest()

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_later_valid_surplus_cannot_precede_selected_three(self):
        entry = self.excluded_evidence[0]
        path = self.root / entry["result"]
        document = json.loads(path.read_text(encoding="utf-8"))
        document["valid"] = True
        document["errors"] = []
        path.write_text(json.dumps(document, sort_keys=True), encoding="utf-8")
        earlier_mtime_ns = self.selections[2]["source_mtime_ns"] - 1
        os.utime(path, ns=(earlier_mtime_ns, earlier_mtime_ns))
        entry.update(
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            source_mtime_ns=earlier_mtime_ns,
            exclusion_class="later-valid-surplus",
            exclusion_reason="claimed surplus but chronologically early",
        )
        self.write_manifest()

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("earliest three valid", completed.stderr)

    def test_full_exact_runner_config_is_independently_revalidated(self):
        self.mutate_source(
            0,
            lambda document: document["parsed"]["runner_config"].update(
                num_routed_experts=895
            ),
        )

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("full exact runner contract failed", completed.stderr)
        self.assertIn("num_routed_experts", completed.stderr)

    def test_cuda_moe_capacity_is_independently_revalidated(self):
        self.mutate_source(
            0,
            lambda document: document["parsed"]["runner_runtime"]["cuda_moe"].update(
                requested_capacity=367
            ),
        )

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("CUDA MoE contract failed", completed.stderr)
        self.assertIn("requested_capacity", completed.stderr)

    def test_cuda_moe_layer_count_keys_must_be_exact(self):
        def alias_layer_zero(document):
            counts = document["parsed"]["runner_runtime"]["cuda_moe"][
                "layer_counts"
            ]
            counts["00"] = counts.pop("0")

        self.mutate_source(0, alias_layer_zero)

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("layer_counts must be exact string keys", completed.stderr)

    def test_spine_preload_must_reach_requested_depth(self):
        self.mutate_source(
            2,
            lambda document: document["parsed"]["runner_runtime"][
                "spine_preload"
            ].update(max_pending=3),
        )

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("spine preload contract failed", completed.stderr)
        self.assertIn("max_pending", completed.stderr)

    def test_runtime_io_steady_evidence_is_required(self):
        self.mutate_source(
            0,
            lambda document: document["parsed"].pop("runtime_io_steady_delta"),
        )

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("runtime I/O contract failed", completed.stderr)
        self.assertIn("runtime_io_steady_delta", completed.stderr)

    def test_packed_lm_head_fallback_is_rejected(self):
        self.mutate_source(
            0,
            lambda document: document["parsed"]["runner_runtime"][
                "int8_lm_head"
            ].update(fallback_calls=1),
        )

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("packed LM-head contract failed", completed.stderr)
        self.assertIn("fallback_calls", completed.stderr)

    def test_cuda_int8_dequant_failure_is_rejected(self):
        self.mutate_source(
            0,
            lambda document: document["parsed"]["runner_runtime"][
                "cuda_int8_dequant"
            ].update(failures=1),
        )

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("CUDA INT8 dequant contract failed", completed.stderr)
        self.assertIn("failures", completed.stderr)

    def test_exact_t2_verifier_telemetry_is_required(self):
        self.mutate_source(
            0,
            lambda document: document["parsed"]["runner_runtime"]["spec"][
                "verifier_events"
            ][0].update(actual_verify_t=1),
        )

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("exact T2 contract failed", completed.stderr)
        self.assertIn("actual_verify_t", completed.stderr)

    def test_materialization_writes_reference_outputs_without_copying_raw_results(self):
        source_paths = sorted(self.sources.glob("*/result.json"))
        before = {path: path.read_bytes() for path in source_paths}

        completed = self.run_tool()

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(
            {path.name for path in self.output.iterdir()},
            {
                "combined-index.json",
                "excluded-runs.csv",
                "paired-ratios.csv",
                "runs.csv",
                "summary.json",
                "SUMMARY.md",
            },
        )
        self.assertFalse(list(self.output.rglob("result.json")))
        for path, raw in before.items():
            self.assertEqual(path.read_bytes(), raw)
        index = json.loads(
            (self.output / "combined-index.json").read_text(encoding="utf-8")
        )
        self.assertEqual(index["selected_runs"], 9)
        self.assertEqual(index["candidate_campaigns"], ["sources"])
        self.assertEqual(len(index["excluded_evidence"]), 1)
        self.assertIn("retry/result.json", index["excluded_evidence"][0]["source_result"])
        self.assertTrue(all("parsed" not in run for run in index["runs"]))
        with (self.output / "runs.csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 9)
        self.assertEqual(
            {row["logical_rchar_per_token"] for row in rows},
            {"2001.0", "2002.0", "2003.0"},
        )
        self.assertIn("physical_read_bytes_approx_per_token", rows[0])
        self.assertEqual(
            {(row["target_config"], int(row["target_repetition"])) for row in rows},
            {(config, repetition) for config in CONFIGS for repetition in (1, 2, 3)},
        )
        with (self.output / "excluded-runs.csv").open(
            newline="", encoding="utf-8"
        ) as f:
            excluded_rows = list(csv.DictReader(f))
        self.assertEqual(len(excluded_rows), 1)
        self.assertIn("retry/result.json", excluded_rows[0]["source_result"])
        self.assertIn("resource contract failed", excluded_rows[0]["exclusion_reason"])
        with (self.output / "paired-ratios.csv").open(
            newline="", encoding="utf-8"
        ) as f:
            ratio_rows = list(csv.DictReader(f))
        self.assertEqual(len(ratio_rows), 6)
        self.assertIn("paired_tps_ratio_min", ratio_rows[0])
        self.assertIn("three_tps_pairs_same_direction", ratio_rows[0])
        self.assertIn("formal_promotion_pass", ratio_rows[0])
        self.assertEqual(
            {
                (row["candidate_config"], int(row["target_repetition"]))
                for row in ratio_rows
            },
            {(config, repetition) for config in CONFIGS[1:] for repetition in (1, 2, 3)},
        )
        summary = json.loads(
            (self.output / "summary.json").read_text(encoding="utf-8")
        )
        self.assertEqual(
            summary["validation"],
            {
                "all_environments_match_contract": True,
                "all_oracles_and_outputs_match": True,
                "all_resource_gates_pass": None,
                "all_runs_valid": True,
                "all_source_hashes_match": True,
                "raw_results_copied": False,
                "result_json_resource_gates_pass": True,
                "service_memory_limits_reason": (
                    "selected result.json files lack content-addressed service "
                    "sidecars proving MemoryMax=96G and MemorySwapMax=0"
                ),
                "service_memory_limits_verified": None,
            },
        )
        self.assertIn(
            "MemoryMax=96G / MemorySwapMax=0: UNVERIFIED",
            (self.output / "SUMMARY.md").read_text(encoding="utf-8"),
        )
        analysis = summary["paired_analysis"]
        self.assertEqual(analysis["baseline_config"], BASELINE_CONFIG)
        comparison = analysis["comparisons"][CONFIGS[1]]
        self.assertEqual(len(comparison["pairs"]), 3)
        self.assertEqual(
            [pair["target_repetition"] for pair in comparison["pairs"]],
            [1, 2, 3],
        )
        self.assertAlmostEqual(
            comparison["tps_ratio"]["median"], 0.0602 / 0.0502
        )
        self.assertAlmostEqual(
            comparison["physical_read_ratio"]["median"], 902 / 1002
        )
        self.assertTrue(comparison["three_tps_pairs_same_direction"])
        self.assertTrue(comparison["all_tps_pairs_gain_ge_5_percent"])
        self.assertTrue(comparison["paired_median_tps_gain_ge_5_percent"])
        promotion = comparison["formal_promotion"]
        self.assertEqual(promotion["cross_product_tps_ratio"]["count"], 9)
        self.assertAlmostEqual(
            promotion["cross_product_tps_ratio"]["min"], 0.0601 / 0.0503
        )
        self.assertAlmostEqual(
            promotion["cross_product_tps_ratio"]["max"], 0.0603 / 0.0501
        )
        self.assertTrue(promotion["candidate_min_gt_baseline_max"])
        self.assertTrue(
            promotion["all_cross_product_tps_ratios_strictly_gt_1_05"]
        )
        self.assertTrue(promotion["pass"])
        self.assertFalse(
            analysis["comparisons"][CONFIGS[2]]["formal_promotion"]["pass"]
        )
        markdown = (self.output / "SUMMARY.md").read_text(encoding="utf-8")
        self.assertIn("Selection policy", markdown)
        self.assertIn("Excluded evidence", markdown)
        self.assertIn("Formal promotion", markdown)
        self.assertIn("0.0601", markdown)

    def test_materialization_is_atomic_and_cleans_temp_on_publish_failure(self):
        index = combiner.validate_selection(self.manifest_path)

        with mock.patch.object(
            combiner.os, "rename", side_effect=OSError("synthetic publish failure")
        ):
            with self.assertRaisesRegex(OSError, "synthetic publish failure"):
                combiner.materialize(index, self.output)

        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.glob(".combined.tmp-*")))

    def test_materialization_rechecks_sources_after_render_before_publish(self):
        index = combiner.validate_selection(self.manifest_path)
        original_render = combiner._materialized_files

        def render_then_mutate_source(value):
            files = original_render(value)
            source = Path(value["runs"][0]["source_result_resolved"])
            source.write_bytes(source.read_bytes() + b"\n")
            return files

        with mock.patch.object(
            combiner, "_materialized_files", side_effect=render_then_mutate_source
        ):
            with self.assertRaisesRegex(
                combiner.EvidenceError, "source changed before atomic publish"
            ):
                combiner.materialize(index, self.output)

        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.glob(".combined.tmp-*")))

    def test_materialization_rechecks_manifest_after_render_before_publish(self):
        index = combiner.validate_selection(self.manifest_path)
        original_render = combiner._materialized_files

        def render_then_mutate_manifest(value):
            files = original_render(value)
            self.manifest_path.write_bytes(self.manifest_path.read_bytes() + b"\n")
            return files

        with mock.patch.object(
            combiner, "_materialized_files", side_effect=render_then_mutate_manifest
        ):
            with self.assertRaisesRegex(
                combiner.EvidenceError, "manifest changed before atomic publish"
            ):
                combiner.materialize(index, self.output)

        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.glob(".combined.tmp-*")))

    def test_materialization_rechecks_candidate_inventory_before_publish(self):
        index = combiner.validate_selection(self.manifest_path)
        original_render = combiner._materialized_files

        def render_then_add_candidate(value):
            files = original_render(value)
            new_run = self.sources / "run-999-late"
            new_run.mkdir()
            (new_run / "result.json").write_text("{}\n", encoding="utf-8")
            return files

        with mock.patch.object(
            combiner, "_materialized_files", side_effect=render_then_add_candidate
        ):
            with self.assertRaisesRegex(
                combiner.EvidenceError,
                "candidate inventory changed before atomic publish",
            ):
                combiner.materialize(index, self.output)

        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.glob(".combined.tmp-*")))

    def test_missing_config_repetition_is_rejected(self):
        self.manifest["selections"] = self.selections[:-1]
        self.write_manifest()

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("selection matrix incomplete", completed.stderr)
        self.assertIn(f"('{CONFIGS[2]}', 3)", completed.stderr)
        self.assertFalse(self.output.exists())

    def test_duplicate_target_cell_and_source_are_rejected(self):
        self.manifest["selections"] = [*self.selections, dict(self.selections[0])]
        self.write_manifest()

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("duplicate target cell", completed.stderr)
        self.assertIn(f"('{CONFIGS[0]}', 1)", completed.stderr)
        self.assertFalse(self.output.exists())

    def test_invalid_raw_run_is_rejected_even_when_hash_matches(self):
        def invalidate(document):
            document["valid"] = False
            document["errors"] = ["resource contract failed"]

        self.mutate_source(0, invalidate)

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("valid must be true", completed.stderr)
        self.assertFalse(self.output.exists())

    def test_different_source_oracle_is_rejected(self):
        def change_oracle(document):
            document["expected_completion_token_ids"] = [99]
            document["expected_completion_text"] = " different"
            document["parsed"]["completion_token_ids"] = [99]
            document["parsed"]["completion_text"] = " different"

        self.mutate_source(0, change_oracle)

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("oracle mismatch", completed.stderr)
        self.assertIn("expected_completion_token_ids", completed.stderr)
        self.assertFalse(self.output.exists())

    def test_undeclared_environment_drift_is_rejected(self):
        def drift(document):
            document["effective_performance_environment"]["K3_UNEXPECTED"] = "1"

        self.mutate_source(0, drift)

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("environment drift outside per-config keys", completed.stderr)
        self.assertIn("K3_UNEXPECTED", completed.stderr)
        self.assertFalse(self.output.exists())

    def test_process_swap_resource_gate_is_fail_closed(self):
        def add_swap(document):
            document["parsed"]["process_vm_swap_peak_observed_bytes"] = 4096

        self.mutate_source(0, add_swap)

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("resource gate failed", completed.stderr)
        self.assertIn("process_vm_swap_peak_observed_bytes", completed.stderr)
        self.assertFalse(self.output.exists())

    def test_source_hash_mismatch_is_rejected(self):
        self.selections[0]["sha256"] = "0" * 64
        self.write_manifest()

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("sha256 mismatch", completed.stderr)
        self.assertFalse(self.output.exists())

    def test_consistent_but_undeclared_environment_key_is_rejected(self):
        for index in range(len(self.selections)):
            self.mutate_source(
                index,
                lambda document: document["effective_performance_environment"].update(
                    {"K3_HIDDEN": "1"}
                ),
            )

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("outside declared common contract", completed.stderr)
        self.assertIn("K3_HIDDEN", completed.stderr)

    def test_same_source_cannot_be_mapped_to_two_target_cells(self):
        self.selections[1]["result"] = self.selections[0]["result"]
        self.selections[1]["sha256"] = self.selections[0]["sha256"]
        self.write_manifest()

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("duplicate source result path", completed.stderr)

    def test_duplicate_source_sha_is_rejected_across_distinct_paths(self):
        first = self.root / self.selections[0]["result"]
        second = self.root / self.selections[1]["result"]
        second_stat = second.stat()
        second.write_bytes(first.read_bytes())
        os.utime(second, ns=(second_stat.st_atime_ns, second_stat.st_mtime_ns))
        self.selections[1]["sha256"] = hashlib.sha256(second.read_bytes()).hexdigest()
        self.write_manifest()

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("duplicate source sha256", completed.stderr)

    def test_source_run_metadata_must_match_raw_result(self):
        self.selections[0]["source_run_number"] = 999
        self.write_manifest()

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("source metadata mismatch", completed.stderr)
        self.assertIn("source_run_number", completed.stderr)

    def test_source_run_number_is_unique_within_campaign(self):
        self.mutate_source(
            1, lambda document: document.update(run_number=1)
        )
        self.selections[1]["source_run_number"] = 1
        self.write_manifest()

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("duplicate source run_number within campaign", completed.stderr)

    def test_target_ordinals_must_follow_source_chronology(self):
        for index in (0, 1, 2):
            self.selections[index]["target_repetition"] = 2
        for index in (3, 4, 5):
            self.selections[index]["target_repetition"] = 1
        self.write_manifest()

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("selection chronology violation", completed.stderr)
        self.assertIn(CONFIGS[0], completed.stderr)

    def test_source_repetitions_can_map_to_distinct_target_repetitions(self):
        # Move target reps 2/3 into a distinct recovery campaign whose own
        # source reps 1/2 map to display ordinals 2/3.
        recovery = self.root / "recovery"
        recovery.mkdir()
        for index, source_repetition in (
            *((index, 1) for index in (3, 4, 5)),
            *((index, 2) for index in (6, 7, 8)),
        ):
            selection = self.selections[index]
            old_result = self.root / selection["result"]
            new_run_dir = recovery / old_result.parent.name
            old_result.parent.rename(new_run_dir)
            new_result = new_run_dir / "result.json"
            stat = new_result.stat()
            document = json.loads(new_result.read_text(encoding="utf-8"))
            document["repetition"] = source_repetition
            new_result.write_text(json.dumps(document, sort_keys=True), encoding="utf-8")
            os.utime(new_result, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            selection.update(
                result=str(new_result.relative_to(self.root)),
                sha256=hashlib.sha256(new_result.read_bytes()).hexdigest(),
                source_repetition=source_repetition,
                source_rotate_block=f"recovery#rep={source_repetition}",
            )
        self.manifest["candidate_campaigns"] = ["sources", "recovery"]
        self.write_manifest()

        completed = self.run_tool()

        self.assertEqual(completed.returncode, 0, completed.stderr)
        with (self.output / "runs.csv").open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        mapped = {
            (row["target_config"], int(row["target_repetition"])): int(
                row["source_repetition"]
            )
            for row in rows
        }
        self.assertEqual(mapped[(CONFIGS[0], 1)], 1)
        self.assertEqual(mapped[(CONFIGS[0], 2)], 1)
        self.assertEqual(mapped[(CONFIGS[0], 3)], 2)

    def test_global_swapfree_decline_is_rejected(self):
        def decline(document):
            before = document["state_before"]["linux_system_memory"]["values"][
                "swap_free_bytes"
            ]
            document["state_after"]["linux_system_memory"]["values"][
                "swap_free_bytes"
            ] = before - 4096
            document["parsed"]["system_swap_free_min_observed_bytes"] = before - 4096
            document["parsed"]["runtime_io_run_delta"]["system_memory"][
                "swap_free_bytes"
            ]["change"] = -4096

        self.mutate_source(0, decline)

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("global SwapFree declined", completed.stderr)

    def test_cgroup_oom_event_is_rejected(self):
        def add_oom(document):
            document["parsed"]["runtime_io_run_end"]["cgroup_v2_memory"][
                "events"
            ]["values"]["oom_kill"] = 1

        self.mutate_source(0, add_oom)

        completed = self.run_tool("--dry-run")

        self.assertEqual(completed.returncode, 2)
        self.assertIn("cgroup event oom_kill", completed.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
