#!/usr/bin/env python3
import json
from pathlib import Path
import unittest


TOOLS = Path(__file__).resolve().parent


class MaxThroughput68B4BaselineTests(unittest.TestCase):
    def test_legacy_manifest_remains_discovery_only(self):
        manifest = json.loads(
            (TOOLS / "baselines/max-throughput-68-b4.json").read_text()
        )
        self.assertEqual(
            manifest["classification"],
            "approximate_performance_discovery",
        )
        self.assertFalse(manifest["baseline_eligible"])
        self.assertEqual(manifest["runtime"]["active_blocks"], 68)
        self.assertEqual(manifest["runtime"]["batch_size"], 4)
        self.assertEqual(manifest["runtime"]["top_k"], 16)
        self.assertEqual(manifest["runtime"]["shared_experts"], 2)
        self.assertFalse(manifest["quality_boundary"]["exact_within_structural68"])
        self.assertFalse(manifest["quality_boundary"]["six_domain_quality_complete"])
        self.assertIn("exact", manifest["rollback"]["exact_bulk"])

    def test_legacy_runner_enables_only_explicit_audit_discovery(self):
        runner = (TOOLS / "run_max_throughput_68_b4.sh").read_text()
        self.assertIn("K3_B4_ORACLE_MODE=audit", runner)
        self.assertIn(
            "K3_B4_CLASSIFICATION=approximate_bulk_throughput_discovery",
            runner,
        )
        self.assertIn("K3_MEMORY_MAX_GIB=96", runner)
        self.assertIn("run_prune_68_b4_discovery.sh", runner)

    def test_discovery_passes_shared_resident_contract_fail_closed(self):
        runner = (TOOLS / "run_prune_68_b4_discovery.sh").read_text()
        self.assertIn('shared_resident_gib=${K3_SHARED_RESIDENT_GB:-0}', runner)
        self.assertIn('K3_SHARED_RESIDENT_GB="$shared_resident_gib"', runner)
        self.assertIn(
            'K3_REQUIRE_SHARED_RESIDENT_BYTES="$require_shared_resident_bytes"',
            runner,
        )
        self.assertIn('K3_B4_PREWARM_SHARED="$prewarm_shared"', runner)

        fixed = (TOOLS / "fixed_batch_decode.py").read_text()
        self.assertIn("shared-resident byte contract failed", fixed)
        self.assertIn('"shared_resident_end": shared_end', fixed)

    def test_discovery_has_explicit_66_layer_audit_profile(self):
        runner = (TOOLS / "run_prune_68_b4_discovery.sh").read_text()
        self.assertIn('active_layers=${K3_B4_ACTIVE_LAYERS:-68}', runner)
        self.assertIn('K3_B4_ACTIVE_LAYERS must be 68 or 66', runner)
        self.assertIn('structural66 B4 requires K3_B4_ORACLE_MODE=audit', runner)
        self.assertIn('K3_FIXED_BATCH_APPROX_PROFILE="$profile"', runner)

        fixed = (TOOLS / "fixed_batch_decode.py").read_text()
        self.assertIn('(\"structural68\", \"structural66\")', fixed)
        self.assertIn('"structural68_reference_audit"', fixed)

    def test_oracle_remains_independent_single_stream_evidence(self):
        oracle = json.loads(
            (TOOLS / "oracles/prune68_b4_chat.json").read_text()
        )
        self.assertEqual(len(oracle["prompts"]), 4)
        self.assertTrue(all(len(row["input_token_ids"]) == 35 for row in oracle["prompts"]))
        self.assertTrue(all(len(row["completion_token_ids"]) >= 8 for row in oracle["prompts"]))

    def test_row_exact_runner_contract_is_public_and_fail_closed(self):
        runner = (TOOLS / "run_prune_68_b4_discovery.sh").read_text()
        self.assertIn('row_exact_batched=${K3_B4_ROW_EXACT_BATCHED:-0}', runner)
        self.assertIn(
            'K3_FIXED_BATCH_ROW_EXACT_BATCHED="$row_exact_batched"',
            runner,
        )
        self.assertIn(
            "row-exact B4 requires structural68 with strict oracle mode",
            runner,
        )
        self.assertIn('memory_max_gib=${K3_MEMORY_MAX_GIB:-100}', runner)
        self.assertIn('K3_MEMORY_MAX_GIB="$memory_max_gib"', runner)
        self.assertIn("K3_MAX_SYSTEM_SWAP_GROWTH_MIB", runner)
        self.assertIn("swapfree_tolerance_kib", runner)
        for mode in (
            "duplicate-encryption",
            "rotate-0",
            "rotate-1",
            "rotate-2",
            "rotate-3",
            "single-encryption",
            "quality-duplicate",
        ):
            self.assertIn(mode, runner)

    def test_row_exact_b1_and_b4_frozen_metadata_is_consistent(self):
        b1 = json.loads(
            (TOOLS / "baselines/structural68-b1-rowexact-baseline.json").read_text()
        )
        b4 = json.loads(
            (TOOLS / "baselines/structural68-b4-rowexact-baseline.json").read_text()
        )
        for baseline, batch in ((b1, 1), (b4, 4)):
            self.assertTrue(baseline["baseline_eligible"])
            self.assertEqual(baseline["runtime"]["active_blocks"], 68)
            self.assertEqual(baseline["runtime"]["batch_size"], batch)
            self.assertEqual(baseline["runtime"]["top_k"], 16)
            self.assertEqual(baseline["runtime"]["shared_experts"], 2)
            self.assertTrue(
                baseline["confirmation"]["exact_output_match_all_runs"]
            )
            self.assertEqual(
                baseline["confirmation"]["process_swap_bytes"],
                0,
            )
            self.assertEqual(
                baseline["confirmation"]["cgroup_swap_bytes"],
                0,
            )
        self.assertTrue(b4["runtime"]["row_exact_batched"])
        self.assertFalse(b4["runtime"]["ragged"])
        self.assertGreater(b4["comparison_to_b1"]["aggregate_tps_ratio"], 2.0)


if __name__ == "__main__":
    unittest.main()
