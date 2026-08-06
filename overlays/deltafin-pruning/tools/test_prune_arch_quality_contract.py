import json
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).parent
sys.path.insert(0, str(TOOLS))
from extract_quality_checkpoints import extract
from validate_prune_arch_profile import mask_sha256, validate


class PruneArchQualityContractTests(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(
            (TOOLS / "oracles/prune_arch_quality_manifest.json").read_text()
        )

    def test_prompt_and_architecture_masks(self):
        prompt = (TOOLS / "oracles/prune_arch_quality.prompt.txt").read_text().rstrip("\n")
        self.assertEqual(prompt, self.manifest["prompt"])
        self.assertEqual(self.manifest["max_new"], 64)
        self.assertEqual(self.manifest["checkpoints"], [16, 32, 50, 64])
        profiles = self.manifest["profiles"]
        mla = set(self.manifest["architecture"]["gated_mla_layers"])
        starts = set(self.manifest["architecture"]["attnres_block_starts"])
        ends = set(self.manifest["architecture"]["attnres_block_ends"])
        self.assertEqual(len(profiles["full93"]["active_layers"]), 93)
        self.assertEqual(len(profiles["structural68"]["active_layers"]), 68)
        self.assertEqual(
            self.manifest["accepted_final_profiles"],
            ["full93", "structural68", "mla64_v1", "chat64_v1", "mla64_earlyguard_v2"],
        )
        self.assertEqual(self.manifest["paused_profiles"], ["mla56_v1"])
        self.assertEqual(len(profiles["mla64_v1"]["active_layers"]), 64)
        self.assertEqual(len(profiles["chat64_v1"]["active_layers"]), 64)
        self.assertEqual(len(profiles["mla64_earlyguard_v2"]["active_layers"]), 64)
        self.assertEqual(len(profiles["mla56_v1"]["active_layers"]), 56)
        active64 = set(profiles["mla64_v1"]["active_layers"])
        active56 = set(profiles["mla56_v1"]["active_layers"])
        self.assertEqual(active64 & mla, mla)
        self.assertEqual(active56 & mla, mla)
        self.assertTrue(starts | ends <= active64)
        self.assertTrue(starts | ends <= active56)
        self.assertTrue(active56 < active64)
        self.assertEqual(active64 - active56, {8, 17, 18, 20, 21, 66, 70, 77})
        active_chat = set(profiles["chat64_v1"]["active_layers"])
        active_early = set(profiles["mla64_earlyguard_v2"]["active_layers"])
        active68 = set(profiles["structural68"]["active_layers"])
        self.assertEqual(active68 - active_chat, {33, 53, 69, 80})
        self.assertEqual(len(active_chat & mla), 18)
        self.assertEqual(len(active_chat - mla), 46)
        self.assertEqual(len(active_early & mla), 24)
        self.assertEqual(len(active_early - mla), 40)
        self.assertTrue(set(range(12)) <= active_early)
        self.assertTrue(starts | ends <= active_chat)
        self.assertTrue(starts | ends <= active_early)
        priority = self.manifest["evaluation_priority"]
        self.assertLess(priority.index("useful_information_gain"), priority.index("avoidable_token_cost"))
        self.assertIn("Do not reward brevity alone", self.manifest["acceptance"]["information_efficiency"])
        self.assertIn("penalize only avoidable repetition", self.manifest["acceptance"]["information_efficiency"])

    def test_checkpoint_extraction(self):
        events = [
            {"event": "run_start", "input_token_ids": [1, 2]},
            {"event": "decode_step", "cumulative_token_ids": list(range(16)), "cumulative_text": "sixteen"},
            {"event": "decode_step", "cumulative_token_ids": list(range(17)), "cumulative_text": "seventeen"},
            {"event": "run_end", "status": "ok", "completion_token_ids": list(range(17)), "completion_text": "done"},
        ]
        result = extract(events, [16, 32, 50, 64])
        self.assertTrue(result["checkpoints"][0]["reached"])
        self.assertFalse(result["checkpoints"][1]["reached"])
        self.assertEqual(result["final"]["token_count"], 17)

    def test_runner_is_guarded_and_records_checkpoints(self):
        runner = (TOOLS / "run_prune_arch_quality_case.sh").read_text()
        discovery_runner = (TOOLS / "run_prune_structural_discovery.sh").read_text()
        self.assertIn("INVOCATION_ID", runner)
        self.assertIn("K3_MEMORY_MAX_GIB=100", runner)
        self.assertIn("K3_DISCOVERY_MAX_NEW=64", runner)
        self.assertIn('50|64', discovery_runner)
        self.assertIn("K3_QUALITY_EARLY_STOP=0", runner)
        self.assertIn("--checkpoints 16,32,50,64", runner)
        self.assertIn("extract_quality_checkpoints.py", runner)
        self.assertIn("validate_prune_arch_profile.py", runner)
        self.assertIn("mask_sha256", runner)
        self.assertNotIn("full93|structural68|mla64|mla56)", runner)
        self.assertIn("chat64_v1", runner)
        self.assertIn("mla64_earlyguard_v2", runner)
        self.assertNotIn("mla56_v1)", runner)
        self.assertNotIn("uniform64", runner)
        self.assertNotIn("legacy64", runner)

    def test_v1_preflight_and_runtime_contract(self):
        expected_counts = {
            "mla64_v1": (24, 40),
            "chat64_v1": (18, 46),
            "mla64_earlyguard_v2": (24, 40),
        }
        for profile, (mla_count, kda_count) in expected_counts.items():
            expected = self.manifest["profiles"][profile]
            digest = mask_sha256(expected["active_layers"])
            contract = {
                "profile": profile,
                "mask_sha256": digest,
                "selected_profile": expected,
            }
            summary = {
                "structural_pruning": {
                    "active": True,
                    "active_layers": expected["active_layers"],
                    "skipped_layers": expected["skipped_layers"],
                    "streamed_spine_read_layers": expected["active_layers"],
                }
            }
            result = validate(self.manifest, profile, contract=contract, summary=summary)
            self.assertTrue(result["valid"], result["errors"])
            self.assertEqual(result["mla_count"], mla_count)
            self.assertEqual(result["kda_count"], kda_count)

    def test_paused_mla56_is_fail_closed(self):
        result = validate(self.manifest, "mla56_v1")
        self.assertFalse(result["valid"])
        self.assertIn("not accepted for final comparison", " ".join(result["errors"]))

    def test_runtime_contract_rejects_layer_drift(self):
        profile = "mla64_v1"
        expected = self.manifest["profiles"][profile]
        summary = {
            "structural_pruning": {
                "active": True,
                "active_layers": expected["active_layers"][:-1],
                "skipped_layers": expected["skipped_layers"],
                "streamed_spine_read_layers": expected["active_layers"],
            }
        }
        result = validate(self.manifest, profile, summary=summary)
        self.assertFalse(result["valid"])
        self.assertIn("runtime active_layers differ", " ".join(result["errors"]))


if __name__ == "__main__":
    unittest.main()
