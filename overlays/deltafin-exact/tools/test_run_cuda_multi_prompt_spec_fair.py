#!/usr/bin/env python3
"""CPU-only CLI tests for multi-prompt exact-spec harness."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


TOOLS = Path(__file__).resolve().parent
RUNNER = TOOLS / "run_cuda_multi_prompt_spec_fair.py"
sys.path.insert(0, str(TOOLS))
import multi_prompt_spec_campaign as campaign  # noqa: E402


TOKENS = list(range(100, 117))


def _write_manifest(root, *, exact_environment=None):
    source = root / "source.json"
    source.write_text(
        json.dumps({
            "valid": True,
            "output_match": True,
            "command": [
                "python", "kimi_run.py", "--prompt", "known",
                "--max-new", "17",
            ],
            "parsed": {
                "input_token_ids": [41, 42],
                "completion_token_ids": TOKENS,
                "completion_text": "known output",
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
    digest = "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest()
    prompts = []
    for category in ("zh_daily", "en_daily", "code", "math", "research"):
        known = category == "en_daily"
        prompts.append({
            "prompt_id": category.replace("_", "-"),
            "category": category,
            "prompt": "known" if known else category,
            "chat": False,
            "oracle": ({
                "status": "collected",
                "input_token_ids": [41, 42],
                "completion_token_ids": TOKENS,
                "completion_text": "known output",
                "source": {"path": "source.json", "sha256": digest},
            } if known else {
                "status": "missing",
                "input_token_ids": None,
                "completion_token_ids": None,
                "completion_text": None,
                "source": None,
            }),
        })
    manifest = root / "manifest.json"
    document = {
        "schema": campaign.MANIFEST_SCHEMA,
        "campaign_id": "cli-fixture",
        "max_new": 17,
        "warmup_steps": 2,
        "repetitions": 3,
        "prompts": prompts,
    }
    if exact_environment is not None:
        document["exact_environment"] = exact_environment
    manifest.write_text(json.dumps(document), encoding="utf-8")
    return manifest


class RunMultiPromptSpecFairTests(unittest.TestCase):
    def run_cli(self, manifest, output, *extra):
        env = dict(os.environ)
        env["DELTAFIN_MULTI_SPEC_FORBID_EXEC"] = "1"
        return subprocess.run(
            [
                sys.executable,
                str(RUNNER),
                "--manifest", str(manifest),
                "--output-dir", str(output),
                *extra,
            ],
            check=False,
            capture_output=True,
            text=True,
            env=env,
        )

    def test_plan_only_persists_missing_oracle_blocker_without_exec(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _write_manifest(root)
            output = root / "plan"
            completed = self.run_cli(
                manifest, output, "--matrix", "all", "--plan-only"
            )
            plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))
            summary = (output / "ROUND_SUMMARY.md").read_text(encoding="utf-8")

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertFalse(plan["launch_ready"])
        self.assertEqual(len(plan["units"]), 20)
        self.assertIn("BLOCKED_MISSING_ORACLES", summary)
        self.assertIn("AMPLIFICATION", summary)
        self.assertIn("未采集", summary)

    def test_real_launch_fails_before_guard_or_model_when_oracle_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _write_manifest(root)
            output = root / "launch"
            completed = self.run_cli(manifest, output, "--matrix", "t2-ab")

        self.assertEqual(completed.returncode, 8)
        self.assertIn("missing exact oracles", completed.stderr)
        self.assertNotIn("resource guard passed", completed.stderr)

    def test_single_collected_prompt_preflight_plan_is_launch_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _write_manifest(root)
            output = root / "plan"
            completed = self.run_cli(
                manifest,
                output,
                "--matrix", "t2-ab",
                "--prompt-id", "en-daily",
                "--repetitions", "1",
                "--plan-only",
            )
            plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertTrue(plan["launch_ready"])
        self.assertEqual(plan["repetitions"], 1)
        self.assertEqual(plan["selected_prompt_ids"], ["en-daily"])

    def test_cache_override_is_limited_to_single_rep_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _write_manifest(root)
            output = root / "plan"
            completed = self.run_cli(
                manifest,
                output,
                "--matrix", "t2-ab",
                "--prompt-id", "en-daily",
                "--repetitions", "1",
                "--expert-cache-capacity", "92",
                "--plan-only",
            )
            plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(
            plan["preflight_overrides"], {"K3_CUDA_EXPERT_CACHE": "92"}
        )
        self.assertEqual(
            [item["environment"]["K3_CUDA_EXPERT_CACHE"]
             for item in plan["cells"][0]["configs"]],
            ["92", "92"],
        )

    def test_manifest_cache_baseline_applies_to_fair_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _write_manifest(
                root, exact_environment={"K3_CUDA_EXPERT_CACHE": 92}
            )
            output = root / "plan"
            completed = self.run_cli(
                manifest,
                output,
                "--matrix", "t2-ab",
                "--prompt-id", "en-daily",
                "--repetitions", "3",
                "--plan-only",
            )
            plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(plan["repetitions"], 3)
        self.assertEqual(
            [item["environment"]["K3_CUDA_EXPERT_CACHE"]
             for item in plan["cells"][0]["configs"]],
            ["92", "92"],
        )

    def test_cache_override_rejects_fair_repetitions_and_nonuniform_capacity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _write_manifest(root)
            output = root / "plan"
            completed = self.run_cli(
                manifest,
                output,
                "--matrix", "t2-ab",
                "--prompt-id", "en-daily",
                "--expert-cache-capacity", "160",
                "--plan-only",
            )

        self.assertEqual(completed.returncode, 2)
        self.assertIn("requires --repetitions 1", completed.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = _write_manifest(root)
            output = root / "nonuniform"
            completed = self.run_cli(
                manifest,
                output,
                "--matrix", "t2-ab",
                "--prompt-id", "en-daily",
                "--repetitions", "1",
                "--expert-cache-capacity", "160",
                "--plan-only",
            )

        self.assertEqual(completed.returncode, 2)
        self.assertIn("must be divisible", completed.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
