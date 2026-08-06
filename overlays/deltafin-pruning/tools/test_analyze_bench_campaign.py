#!/usr/bin/env python3
"""GPU-free tests for analyze_bench_campaign.py."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from . import analyze_bench_campaign as analyzer
else:
    import analyze_bench_campaign as analyzer


SCRIPT = Path(__file__).with_name("analyze_bench_campaign.py")


def result_document(
    config: str,
    repetition: int,
    run_number: int,
    *,
    valid: bool = True,
    tps: float = 2.0,
    prefill: float = 4.0,
    read_per_token: float = 100.0,
    rchar_per_token: float = 120.0,
    swap: int = 0,
    capacity: int = 368,
) -> dict:
    return {
        "config_name": config,
        "repetition": repetition,
        "run_number": run_number,
        "valid": valid,
        "errors": [] if valid else ["oracle mismatch"],
        "parsed": {
            "steady_tps": tps,
            "steady_s_per_token": 1.0 / tps,
            "prefill_s": prefill,
            "inference_s": prefill + 8.0,
            "steady_physical_read_bytes_approx_per_token": read_per_token,
            "steady_logical_rchar_per_token": rchar_per_token,
            "process_vm_swap_bytes": swap,
            "process_vm_swap_peak_observed_bytes": swap,
            "system_mem_available_bytes": 50_000 - swap,
            "system_swap_free_bytes": 10_000 - swap,
            "runtime_io_run_delta": {
                "system_memory": {"swap_free_bytes": {"change": -swap}}
            },
            "phase_seconds": {
                "compute": 3.0,
                "expert_fetch": 1.0,
            },
            "cuda_moe_decode_end": {
                "active": True,
                "requested_backend": "cuda",
                "selected_backend": "cuda",
                "reason": None,
                "capacity": capacity,
                "expert_cache_capacity_bytes": capacity * 17_547_264,
                "calls": 92,
                "routes": 1472,
                "hits": 10,
                "misses": 90,
                "uploads": 90,
                "evictions": 80,
                "max_memory_allocated": 22_000,
                "max_memory_reserved": 25_000,
                "direct_fallbacks": 0,
                "direct_last_fallback_reason": None,
            },
        },
    }


class CampaignFixture(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def add(self, name: str, document: dict) -> None:
        directory = self.root / name
        directory.mkdir()
        (directory / "result.json").write_text(
            json.dumps(document), encoding="utf-8"
        )


class DistributionTests(unittest.TestCase):
    def test_median_mad_min_max_and_population_cv(self):
        stats = analyzer.distribution([1, 2, 3])
        self.assertEqual(stats["count"], 3)
        self.assertEqual(stats["median"], 2)
        self.assertEqual(stats["mad"], 1)
        self.assertEqual(stats["min"], 1)
        self.assertEqual(stats["max"], 3)
        self.assertAlmostEqual(stats["cv"], (2 / 3) ** 0.5 / 2)

    def test_empty_and_all_zero(self):
        self.assertIsNone(analyzer.distribution([])["median"])
        self.assertEqual(analyzer.distribution([0, 0])["cv"], 0)


class AnalysisTests(CampaignFixture):
    def test_invalid_runs_are_retained_but_excluded_from_statistics(self):
        self.add("run-001-base", result_document("base", 1, 1, tps=1.0))
        self.add(
            "run-002-base",
            result_document("base", 2, 2, valid=False, tps=999.0, swap=4096),
        )
        summary = analyzer.analyze_campaign(self.root, "base")
        config = summary["configs"]["base"]
        self.assertEqual((config["valid_count"], config["invalid_count"]), (1, 1))
        self.assertEqual(config["metrics"]["steady_tps"]["count"], 1)
        self.assertEqual(config["metrics"]["steady_tps"]["median"], 1.0)
        self.assertEqual(config["invalid_runs"][0]["reasons"], ["oracle mismatch"])

    def test_metrics_and_cuda_backend_fallback_are_separate(self):
        document = result_document("candidate", 1, 1)
        document["parsed"]["cuda_moe_decode_end"].update(
            {"active": False, "selected_backend": "cpu", "reason": "OOM"}
        )
        self.add("run-001-candidate", document)
        summary = analyzer.analyze_campaign(self.root)
        run = summary["runs"][0]
        self.assertEqual(run["metrics"]["physical_read_bytes_approx_per_token"], 100)
        self.assertEqual(run["metrics"]["logical_rchar_per_token"], 120)
        self.assertEqual(run["metrics"]["ttft_s"], 4)
        self.assertEqual(run["metrics"]["total_inference_s"], 12)
        self.assertEqual(run["metrics"]["cuda_hits"], 10)
        self.assertEqual(run["metrics"]["cuda_max_memory_reserved_bytes"], 25_000)
        self.assertTrue(run["cuda"]["backend_fallback"])
        self.assertEqual(run["cuda"]["backend_fallback_reason"], "OOM")
        self.assertEqual(
            summary["configs"]["candidate"]["metrics"]["cuda_capacity"]["median"],
            368,
        )
        self.assertEqual(
            summary["configs"]["candidate"]["phase_seconds"]["compute"]["median"],
            3.0,
        )
        self.assertEqual(run["metrics"]["system_swap_free_change_bytes"], 0)

    def test_disabled_direct_counts_are_not_strict_fallbacks(self):
        disabled = result_document("disabled", 1, 1)
        disabled["environment_delta"] = {"K3_CUDA_DIRECT_PREAD": "0"}
        disabled["parsed"]["cuda_moe_decode_end"]["direct_fallbacks"] = 920
        enabled = result_document("enabled", 1, 2)
        enabled["environment_delta"] = {"K3_CUDA_DIRECT_PREAD": "1"}
        enabled["parsed"]["cuda_moe_decode_end"]["direct_fallbacks"] = 92
        self.add("run-001-disabled", disabled)
        self.add("run-002-enabled", enabled)
        summary = analyzer.analyze_campaign(self.root)
        by_name = {run["config_name"]: run for run in summary["runs"]}
        self.assertFalse(by_name["disabled"]["cuda"]["strict_direct_fallback"])
        self.assertTrue(by_name["enabled"]["cuda"]["strict_direct_fallback"])
        self.assertEqual(
            summary["configs"]["disabled"]["metrics"]
            ["cuda_strict_direct_fallback"]["count"],
            0,
        )
        self.assertEqual(
            summary["configs"]["enabled"]["metrics"]
            ["cuda_strict_direct_fallback"]["median"],
            1,
        )

    def test_paired_ratios_match_repetition_and_exclude_invalid_pair(self):
        self.add(
            "run-001-base",
            result_document("base", 1, 1, tps=2, read_per_token=100),
        )
        self.add(
            "run-002-cand",
            result_document("cand", 1, 2, tps=3, read_per_token=80),
        )
        self.add("run-003-cand", result_document("cand", 2, 3, valid=False))
        self.add("run-004-base", result_document("base", 2, 4))
        comparison = analyzer.analyze_campaign(
            self.root, "base"
        )["paired_comparisons"]["cand"]
        self.assertEqual(comparison["pair_count"], 1)
        self.assertEqual(comparison["pairs"][0]["tps_ratio"], 1.5)
        self.assertEqual(comparison["pairs"][0]["physical_read_ratio"], 0.8)
        self.assertEqual(comparison["excluded"][0]["reason"], "invalid run")

    def test_paired_phase_ratios_and_cuda_memory_deltas_are_aggregated(self):
        baseline = result_document("base", 1, 1)
        baseline["parsed"]["phase_seconds"].update(
            {
                "compute": 4.0,
                "expert_fetch": 2.0,
                "moe_kernel": 8.0,
                "preload_wait": 5.0,
                "resident_io": 10.0,
            }
        )
        candidate = result_document("cand", 1, 2)
        candidate["parsed"]["phase_seconds"].update(
            {
                "compute": 2.0,
                "expert_fetch": 1.0,
                "moe_kernel": 12.0,
                "preload_wait": 10.0,
                "resident_io": 5.0,
            }
        )
        candidate["parsed"]["cuda_moe_decode_end"].update(
            {
                "max_memory_allocated": 23_500,
                "max_memory_reserved": 24_000,
            }
        )
        self.add("run-001-base", baseline)
        self.add("run-002-cand", candidate)

        comparison = analyzer.analyze_campaign(
            self.root, "base"
        )["paired_comparisons"]["cand"]
        pair = comparison["pairs"][0]
        self.assertEqual(
            pair["phase_ratios"],
            {
                "compute": 0.5,
                "expert_fetch": 0.5,
                "moe_kernel": 1.5,
                "preload_wait": 2.0,
                "resident_io": 0.5,
            },
        )
        self.assertEqual(pair["cuda_max_memory_allocated_delta_bytes"], 1_500)
        self.assertEqual(pair["cuda_max_memory_reserved_delta_bytes"], -1_000)
        self.assertEqual(comparison["phase_ratios"]["compute"]["median"], 0.5)
        self.assertEqual(
            comparison["cuda_max_memory_allocated_delta_bytes"]["median"],
            1_500,
        )
        self.assertEqual(
            comparison["cuda_max_memory_reserved_delta_bytes"]["median"],
            -1_000,
        )

    def test_amplification_inputs_use_only_valid_candidate_raw_spec_totals(self):
        def add_evidence(document, *, accepted, passes):
            document.update(
                {
                    "output_match": True,
                    "config_spec": "K3_REQUIRE_RUNTIME_IO=1",
                    "effective_performance_environment": {
                        "K3_REQUIRE_RUNTIME_IO": "1"
                    },
                    "expected_completion_token_ids": [10, 11],
                    "expected_completion_text": "ok",
                }
            )
            document["parsed"].update(
                {
                    "runner_config": {
                        "spec_exactness_config": {
                            "schema": "deltafin.spec-exactness-config.v1",
                            "model_revision": "revision-1",
                            "model_inventory_sha256": "sha256:model",
                            "approx": False,
                            "moe_top_k": 16,
                        }
                    },
                    "runner_runtime": {
                        "spec": {
                            "stats": {
                                "accepted": accepted,
                                "passes": passes,
                            }
                        }
                    },
                }
            )
            return document

        self.add(
            "run-001-base",
            add_evidence(
                result_document("base", 1, 1), accepted=0, passes=0
            ),
        )
        self.add(
            "run-002-cand",
            add_evidence(
                result_document("cand", 1, 2, tps=3.0), accepted=2, passes=3
            ),
        )
        self.add(
            "run-003-base",
            add_evidence(
                result_document("base", 2, 3), accepted=0, passes=0
            ),
        )
        self.add(
            "run-004-cand",
            add_evidence(
                result_document("cand", 2, 4, tps=4.0), accepted=4, passes=5
            ),
        )
        self.add(
            "run-005-base",
            add_evidence(
                result_document("base", 3, 5), accepted=0, passes=0
            ),
        )
        invalid = add_evidence(
            result_document("cand", 3, 6, valid=False, tps=999.0),
            accepted=999,
            passes=999,
        )
        invalid["errors"] = ["runtime I/O evidence gate failed"]
        self.add("run-006-cand", invalid)

        inputs = analyzer.analyze_campaign(
            self.root, "base"
        )["amplification_inputs"]["cand"]
        self.assertEqual(inputs["valid_pair_count"], 2)
        self.assertTrue(inputs["all_tps_pairs_beneficial"])
        self.assertIsNone(inputs["all_tps_pairs_beneficial_reason"])
        self.assertTrue(inputs["exact_oracle_all_match"])
        self.assertIsNone(inputs["exact_oracle_all_match_reason"])
        self.assertEqual(inputs["spec_totals"]["valid_candidate_raw_run_count"], 2)
        self.assertEqual(inputs["spec_totals"]["accepted_total"], 6)
        self.assertEqual(inputs["spec_totals"]["passes_total"], 8)
        self.assertEqual(len(inputs["resource_gate_failures"]), 1)
        self.assertEqual(
            inputs["resource_gate_failures"][0]["run_id"], "run-006-cand"
        )
        self.assertEqual(
            inputs["end_to_end_tps"]["paired_ratio"]["median"], 1.75
        )
        self.assertEqual(
            inputs["physical_read_bytes_approx_per_token"]["paired_ratio"][
                "median"
            ],
            1.0,
        )
        self.assertNotIn("logical_rchar_per_token", inputs)
        self.assertIsNone(inputs["generalization_claim"])
        self.assertIn("campaign", inputs["generalization_claim_reason"])

    def test_amplification_inputs_mark_incomplete_evidence_null_with_reason(self):
        baseline = result_document("base", 1, 1)
        candidate = result_document("cand", 1, 2)
        candidate["parsed"]["phase_seconds"].pop("expert_fetch")
        candidate["parsed"]["cuda_moe_decode_end"].pop(
            "max_memory_allocated"
        )
        candidate["stderr_tail"] = "accepted=77 passes=88"
        self.add("run-001-base", baseline)
        self.add("run-002-cand", candidate)

        inputs = analyzer.analyze_campaign(
            self.root, "base"
        )["amplification_inputs"]["cand"]

        self.assertIsNone(inputs["spec_totals"]["accepted_total"])
        self.assertIn(
            "run-002-cand", inputs["spec_totals"]["accepted_total_reason"]
        )
        self.assertIsNone(inputs["spec_totals"]["passes_total"])
        self.assertIsNone(inputs["exact_oracle_all_match"])
        self.assertIn(
            "output_match", inputs["exact_oracle_all_match_reason"]
        )
        self.assertIsNone(inputs["phase_ratios"]["expert_fetch"])
        self.assertIn(
            "0/1", inputs["phase_ratio_reasons"]["expert_fetch"]
        )
        self.assertIsNone(
            inputs["cuda_memory_delta_bytes"]["max_allocated"]
        )
        self.assertIn(
            "0/1", inputs["cuda_memory_delta_reasons"]["max_allocated"]
        )
        for summary_name in (
            "config_summary",
            "exact_config_summary",
            "oracle_summary",
            "resource_gate_summary",
        ):
            with self.subTest(summary=summary_name):
                self.assertIsNone(inputs[summary_name]["value"])
                self.assertTrue(inputs[summary_name]["reason"])

    def test_unreadable_json_becomes_invalid_run(self):
        directory = self.root / "run-001-bad"
        directory.mkdir()
        (directory / "result.json").write_text("{bad", encoding="utf-8")
        summary = analyzer.analyze_campaign(self.root)
        self.assertEqual(summary["invalid_count"], 1)
        self.assertIn(
            "cannot read result.json",
            summary["runs"][0]["invalid_reasons"][0],
        )

    def test_cli_writes_summary_and_prints_table(self):
        self.add("run-001-base", result_document("base", 1, 1))
        output = self.root / "report" / "summary.json"
        completed = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                str(self.root),
                "--baseline",
                "base",
                "--output",
                str(output),
                "--table",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertTrue(output.is_file())
        self.assertIn("TPS median", completed.stdout)
        self.assertEqual(json.loads(output.read_text())["schema"], analyzer.SCHEMA)

    def test_cli_csv_output_has_one_row_per_pair_and_fixed_columns(self):
        self.add(
            "run-001-base",
            result_document("base", 1, 1, tps=2.0, read_per_token=100.0),
        )
        self.add(
            "run-002-cand",
            result_document("cand", 1, 2, tps=3.0, read_per_token=80.0),
        )
        json_output = self.root / "report" / "summary.json"
        csv_output = self.root / "report" / "pairs.csv"

        completed = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                str(self.root),
                "--baseline",
                "base",
                "--output",
                str(json_output),
                "--csv-output",
                str(csv_output),
            ],
            capture_output=True,
            text=True,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        with csv_output.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
        self.assertEqual(
            reader.fieldnames,
            [
                "baseline",
                "candidate",
                "repetition",
                "baseline_run_id",
                "candidate_run_id",
                "tps_ratio",
                "physical_read_ratio",
                "compute_ratio",
                "expert_fetch_ratio",
                "moe_kernel_ratio",
                "preload_wait_ratio",
                "resident_io_ratio",
                "cuda_allocated_delta_bytes",
                "cuda_reserved_delta_bytes",
            ],
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["baseline"], "base")
        self.assertEqual(rows[0]["candidate"], "cand")
        self.assertEqual(rows[0]["repetition"], "1")
        self.assertEqual(rows[0]["baseline_run_id"], "run-001-base")
        self.assertEqual(rows[0]["candidate_run_id"], "run-002-cand")
        self.assertEqual(float(rows[0]["tps_ratio"]), 1.5)
        self.assertEqual(float(rows[0]["physical_read_ratio"]), 0.8)
        self.assertEqual(float(rows[0]["compute_ratio"]), 1.0)
        self.assertEqual(float(rows[0]["expert_fetch_ratio"]), 1.0)
        self.assertEqual(rows[0]["moe_kernel_ratio"], "")
        self.assertEqual(rows[0]["cuda_allocated_delta_bytes"], "0")
        self.assertEqual(rows[0]["cuda_reserved_delta_bytes"], "0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
