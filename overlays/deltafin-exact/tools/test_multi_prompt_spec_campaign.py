#!/usr/bin/env python3
"""CPU-only public-contract tests for multi-prompt exact-spec planning."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest


TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import multi_prompt_spec_campaign as campaign  # noqa: E402


TOKEN_IDS = [
    17374, 13, 646, 606, 142957, 37092, 387, 7081, 306,
    17374, 13, 646, 14715, 91527, 16575, 387, 1280,
]
TEXT = " Paris. The Eiffel Tower is located in Paris. The Louvre Museum is also"


def _sha256(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest(root, *, missing=True):
    source = root / "source.json"
    source.write_text(
        json.dumps({
            "valid": True,
            "output_match": True,
            "command": [
                "python", "kimi_run.py", "--prompt", "English prompt",
                "--max-new", "17",
            ],
            "parsed": {
                "input_token_ids": [41, 42],
                "completion_token_ids": TOKEN_IDS,
                "completion_text": TEXT,
                "runner_config": {
                    "device": "cuda",
                    "dtype": "torch.float32",
                    "approx": False,
                    "moe_top_k": 16,
                    "num_routed_experts": 896,
                    "num_shared_experts": 2,
                },
            },
        }),
        encoding="utf-8",
    )
    categories = ("zh_daily", "en_daily", "code", "math", "research")
    prompts = []
    for index, category in enumerate(categories):
        collected = not missing or category == "en_daily"
        oracle = (
            {
                "status": "collected",
                "input_token_ids": [41, 42],
                "completion_token_ids": TOKEN_IDS,
                "completion_text": TEXT,
                "source": {"path": "source.json", "sha256": _sha256(source)},
            }
            if collected else {
                "status": "missing",
                "input_token_ids": None,
                "completion_token_ids": None,
                "completion_text": None,
                "source": None,
            }
        )
        prompts.append({
            "prompt_id": category.replace("_", "-"),
            "category": category,
            "prompt": "English prompt" if collected else f"prompt {index}",
            "chat": False,
            "oracle": oracle,
        })
    value = {
        "schema": campaign.MANIFEST_SCHEMA,
        "campaign_id": "fixture",
        "max_new": 17,
        "warmup_steps": 2,
        "repetitions": 3,
        "prompts": prompts,
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


class MultiPromptSpecCampaignTests(unittest.TestCase):
    def test_manifest_intake_marks_missing_oracles_and_never_invents_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _manifest(Path(tmp), missing=True)
            manifest = campaign.load_manifest(path)
            status = campaign.manifest_status(manifest)

        self.assertFalse(status["launch_ready"])
        self.assertEqual(
            status["missing_oracle_prompt_ids"],
            ["zh-daily", "code", "math", "research"],
        )
        self.assertEqual(status["collected_oracle_prompt_ids"], ["en-daily"])
        self.assertEqual(manifest["prompts"][0]["oracle"]["status"], "missing")
        self.assertIsNone(
            manifest["prompts"][0]["oracle"]["completion_token_ids"]
        )

    def test_each_depth_cell_is_an_independent_single_variable_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _manifest(Path(tmp), missing=False)
            manifest = campaign.load_manifest(path)
            plan = campaign.build_plan(manifest, matrix="all")

        self.assertTrue(plan["launch_ready"])
        self.assertEqual(
            [cell["cell_id"] for cell in plan["cells"]],
            ["t2-ab", "depth2", "depth4", "depth8"],
        )
        self.assertEqual(len(plan["units"]), 20)
        for cell in plan["cells"]:
            baseline, candidate = cell["configs"]
            changed = {
                key
                for key in set(baseline["environment"]) | set(candidate["environment"])
                if baseline["environment"].get(key)
                != candidate["environment"].get(key)
            }
            if cell["cell_id"] == "t2-ab":
                self.assertEqual(
                    changed,
                    {
                        "K3_SPEC",
                        "K3_REQUIRE_SPEC_PASSES",
                        "K3_REQUIRE_SPEC_DRAFTED",
                        "K3_REQUIRE_SPEC_ACCEPTED",
                        "K3_REQUIRE_SPEC_FULL_ACCEPTS",
                    },
                )
                for key in (
                    "K3_REQUIRE_SPEC_PASSES",
                    "K3_REQUIRE_SPEC_DRAFTED",
                    "K3_REQUIRE_SPEC_ACCEPTED",
                    "K3_REQUIRE_SPEC_FULL_ACCEPTS",
                ):
                    self.assertNotIn(key, baseline["environment"])
                    self.assertEqual(candidate["environment"][key], "1")
            else:
                self.assertEqual(changed, {"K3_SPEC_DEPTH"})
                for config in (baseline, candidate):
                    for key in (
                        "K3_REQUIRE_SPEC_PASSES",
                        "K3_REQUIRE_SPEC_DRAFTED",
                        "K3_REQUIRE_SPEC_ACCEPTED",
                        "K3_REQUIRE_SPEC_FULL_ACCEPTS",
                    ):
                        self.assertEqual(config["environment"][key], "1")
        self.assertEqual(plan["execution_contract"]["memory_max_bytes"], 96 * 1024**3)
        self.assertEqual(plan["execution_contract"]["memory_swap_max_bytes"], 0)
        self.assertTrue(plan["execution_contract"]["guarded_runner_uvm_gate"])
        self.assertEqual(plan["model_contract"]["num_routed_experts"], 896)
        self.assertEqual(plan["model_contract"]["num_shared_experts"], 2)
        self.assertEqual(plan["model_contract"]["top_k"], 16)
        self.assertEqual(plan["model_contract"]["accumulation"], "fp32")
        self.assertEqual(
            plan["cells"][0]["configs"][0]["environment"]
            ["K3_REQUIRE_MIN_MEM_AVAILABLE_GIB"],
            "56",
        )

    def test_collected_oracle_is_bound_to_chat_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _manifest(root, missing=True)
            source = root / "source.json"
            source_doc = json.loads(source.read_text(encoding="utf-8"))
            source_doc["command"].append("--chat")
            source.write_text(json.dumps(source_doc), encoding="utf-8")
            manifest_doc = json.loads(path.read_text(encoding="utf-8"))
            en_prompt = next(
                item for item in manifest_doc["prompts"]
                if item["prompt_id"] == "en-daily"
            )
            en_prompt["oracle"]["source"]["sha256"] = _sha256(source)
            path.write_text(json.dumps(manifest_doc), encoding="utf-8")

            with self.assertRaisesRegex(
                campaign.CampaignContractError, "chat mode exact mismatch"
            ):
                campaign.load_manifest(path)

    def test_single_prompt_preflight_allows_one_rep_without_unrelated_oracles(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _manifest(Path(tmp), missing=True)
            manifest = campaign.load_manifest(path)
            plan = campaign.build_plan(
                manifest,
                matrix="t2-ab",
                prompt_ids=("en-daily",),
                repetitions=1,
            )

        self.assertTrue(plan["launch_ready"])
        self.assertEqual(plan["repetitions"], 1)
        self.assertEqual(plan["selected_prompt_ids"], ["en-daily"])
        self.assertEqual([unit["unit_id"] for unit in plan["units"]], ["en-daily--t2-ab"])

    def test_zero_cache_is_a_valid_exact_safe_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _manifest(Path(tmp), missing=False)
            manifest_doc = json.loads(path.read_text(encoding="utf-8"))
            manifest_doc["exact_environment"] = {"K3_CUDA_EXPERT_CACHE": 0}
            path.write_text(json.dumps(manifest_doc), encoding="utf-8")
            manifest = campaign.load_manifest(path)
            plan = campaign.build_plan(manifest, matrix="t2-ab")

        self.assertEqual(
            [item["environment"]["K3_CUDA_EXPERT_CACHE"]
             for item in plan["cells"][0]["configs"]],
            ["0", "0"],
        )

    def test_approximate_source_cannot_be_promoted_as_exact_oracle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _manifest(root, missing=True)
            source = root / "source.json"
            source_doc = json.loads(source.read_text(encoding="utf-8"))
            source_doc["parsed"]["runner_config"]["approx"] = True
            source.write_text(json.dumps(source_doc), encoding="utf-8")
            manifest_doc = json.loads(path.read_text(encoding="utf-8"))
            en_prompt = next(
                item for item in manifest_doc["prompts"]
                if item["prompt_id"] == "en-daily"
            )
            en_prompt["oracle"]["source"]["sha256"] = _sha256(source)
            path.write_text(json.dumps(manifest_doc), encoding="utf-8")

            with self.assertRaisesRegex(
                campaign.CampaignContractError, "runner config approx exact mismatch"
            ):
                campaign.load_manifest(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
