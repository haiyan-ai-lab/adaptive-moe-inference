#!/usr/bin/env python3
"""CPU-only end-to-end verifier tests for multi-prompt spec evidence."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest


TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import multi_prompt_spec_campaign as campaign  # noqa: E402
import verify_multi_prompt_spec_campaign as verifier  # noqa: E402


TOKENS = list(range(100, 117))
TEXT = "fixture exact output"


def _sha(path):
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _complete_manifest(root):
    categories = ("zh_daily", "en_daily", "code", "math", "research")
    prompts = []
    for category in categories:
        prompt_text = f"fixture prompt {category}"
        source = root / f"{category}.source.json"
        source.write_text(json.dumps({
            "valid": True,
            "output_match": True,
            "command": [
                "python", "kimi_run.py", "--prompt", prompt_text,
                "--max-new", "17",
            ],
            "parsed": {
                "input_token_ids": [41, 42],
                "completion_token_ids": TOKENS,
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
        }), encoding="utf-8")
        prompts.append({
            "prompt_id": category.replace("_", "-"),
            "category": category,
            "prompt": prompt_text,
            "chat": False,
            "oracle": {
                "status": "collected",
                "input_token_ids": [41, 42],
                "completion_token_ids": TOKENS,
                "completion_text": TEXT,
                "source": {"path": source.name, "sha256": _sha(source)},
            },
        })
    path = root / "manifest.json"
    path.write_text(json.dumps({
        "schema": campaign.MANIFEST_SCHEMA,
        "campaign_id": "verify-fixture",
        "max_new": 17,
        "warmup_steps": 2,
        "repetitions": 3,
        "prompts": prompts,
    }), encoding="utf-8")
    return path


def _runtime_io(swap=0):
    return {
        "cgroup_v2_memory": {"values": {"swap_current_bytes": swap}},
        "system_memory": {"values": {"swap_free_bytes": 10_000_000_000}},
    }


def _result(config, repetition, run_number, oracle, *, candidate):
    env = config["environment"]
    depth = int(env["K3_SPEC_DEPTH"])
    spec_enabled = env["K3_SPEC"] == "1"
    packed_head = env["K3_INT8_LM_HEAD"] == "1"
    passes = 4 if spec_enabled else 0
    accepted = 3 if spec_enabled else 0
    return {
        "schema": "deltafin.benchmark.v1",
        "run_number": run_number,
        "repetition": repetition,
        "config_name": config["name"],
        "effective_performance_environment": env,
        "wall_s": 20.0 if candidate else 22.0,
        "valid": True,
        "output_match": True,
        "errors": [],
        "parsed": {
            "runner_config": {
                "device": "cuda",
                "spine": "int8",
                "dtype": "torch.float32",
                "approx": False,
                "moe_top_k": 16,
                "num_routed_experts": 896,
                "num_shared_experts": 2,
                "moe_backend": "cuda",
            },
            "runner_runtime": {
                "cuda_moe": {
                    "active": True,
                    "capacity": int(env["K3_CUDA_EXPERT_CACHE"]),
                    "requested_capacity": int(env["K3_CUDA_EXPERT_CACHE"]),
                    "calls": 1380,
                    "routes": 28_980,
                    "sync_fallbacks": 0,
                },
                "spec": {
                    "depth": depth,
                    "rollback": "replay",
                    "audit": True,
                    "stats": {
                        "passes": passes,
                        "drafted": passes,
                        "accepted": accepted,
                        "emitted": accepted + passes,
                        "full_accepts": 2 if spec_enabled else 0,
                        "replays": 1 if spec_enabled else 0,
                        "reruns": 0,
                        "nodraft": 0,
                    },
                },
                "int8_lm_head": {
                    "requested": packed_head,
                    "eligible": packed_head,
                    "native_calls": 17 if packed_head else 0,
                    "fallback_calls": 0,
                    "runtime_failures": 0,
                },
                "cuda_int8_dequant": {
                    "requested": True,
                    "effective_backend": "cuda",
                    "active_at_end": True,
                    "calls": 20_016,
                    "fallback_calls": 0,
                    "failures": 0,
                },
            },
            "completion_token_ids": oracle["completion_token_ids"],
            "completion_text": oracle["completion_text"],
            "input_token_ids": oracle["input_token_ids"],
            "steady_tps": 0.055 if candidate else 0.050,
            "prefill_s": 8.0,
            "decode_step_count": 15,
            "steady_decode_tokens": 15,
            "steady_physical_read_bytes_approx_per_token": 70_000_000_000,
            "steady_logical_rchar_per_token": 73_000_000_000,
            "cuda_moe_steady_upload_bytes": 300_000_000_000,
            "process_vm_swap_peak_observed_bytes": 0,
            "system_swap_free_min_observed_bytes": 10_000_000_000,
            "runtime_io_start": _runtime_io(),
            "runtime_io_run_end": _runtime_io(),
        },
    }


def _campaign(root):
    manifest = campaign.load_manifest(_complete_manifest(root))
    plan = campaign.build_plan(manifest, matrix="t2-ab")
    evidence = root / "evidence"
    evidence.mkdir()
    (evidence / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    for unit in plan["units"]:
        cell = next(item for item in plan["cells"] if item["cell_id"] == unit["cell_id"])
        unit_dir = evidence / unit["output_subdir"]
        run_number = 0
        for repetition in range(1, 4):
            for config_index, config in enumerate(cell["configs"]):
                run_number += 1
                run_dir = unit_dir / f"run-{run_number:03d}-{config['name']}"
                run_dir.mkdir(parents=True)
                result = _result(
                    config,
                    repetition,
                    run_number,
                    unit["oracle"],
                    candidate=config_index == 1,
                )
                (run_dir / "result.json").write_text(
                    json.dumps(result), encoding="utf-8"
                )
                (run_dir / "stdout.log").write_text(
                    "[experts] decode: 19.5 unique/layer over T=1.25 positions "
                    "= 1.22x a single-token (top-16) read\n",
                    encoding="utf-8",
                )
                (run_dir / "guard.json").write_text(json.dumps({
                    "schema": "deltafin.guarded-model-preexec.v2",
                    "cgroup_path": "/user.slice/user-1000.slice/deltafin.service",
                    "memory_max_bytes": 96 * 1024**3,
                    "memory_swap_max_bytes": 0,
                    "mem_available_bytes": 72 * 1024**3,
                    "minimum_mem_available_bytes": 64 * 1024**3,
                    "checks": {
                        "protected_workload_clear": True,
                        "concurrent_kimi_clear": True,
                        "unrelated_same_uid_nvidia_uvm_clients_clear": True,
                        "two_process_scans_clear": True,
                        "lock_held": True,
                    },
                    "process_scans": [
                        {
                            "captured_at_utc": "2026-08-02T00:00:00+00:00",
                            "clear": True,
                            "protected_workload_pids": [],
                            "concurrent_kimi_pids": [],
                            "blocked_uvm_clients": [],
                            "uvm_visibility": {
                                "scope": "fuser_visible_pids",
                                "cross_uid_complete": False,
                            },
                        },
                        {
                            "captured_at_utc": "2026-08-02T00:00:01+00:00",
                            "clear": True,
                            "protected_workload_pids": [],
                            "concurrent_kimi_pids": [],
                            "blocked_uvm_clients": [],
                            "uvm_visibility": {
                                "scope": "fuser_visible_pids",
                                "cross_uid_complete": False,
                            },
                        },
                    ],
                }), encoding="utf-8")
    return evidence


class VerifyMultiPromptSpecCampaignTests(unittest.TestCase):
    def test_valid_campaign_records_spec_union_io_and_amplification(self):
        with tempfile.TemporaryDirectory() as tmp:
            evidence = _campaign(Path(tmp))
            report = verifier.verify_campaign(evidence)
            summary = verifier.render_summary(report)

        self.assertTrue(report["valid"], report["errors"])
        self.assertEqual(len(report["runs"]), 30)
        first = report["runs"][0]
        self.assertEqual(first["expert_union_unique_per_layer"], 19.5)
        self.assertGreater(first["spine_bytes_per_emitted_token"], 0)
        self.assertGreater(first["expert_union_bytes_per_emitted_token"], 0)
        self.assertEqual(first["process_swap_peak_bytes"], 0)
        self.assertEqual(report["comparison"]["paired_ratio_count"], 15)
        self.assertAlmostEqual(report["comparison"]["tps_ratio_median"], 1.1)
        self.assertIn("AMPLIFICATION", summary)
        self.assertIn("Amdahl", summary)

    def test_any_cgroup_swap_fails_whole_campaign(self):
        with tempfile.TemporaryDirectory() as tmp:
            evidence = _campaign(Path(tmp))
            result_path = next(evidence.rglob("result.json"))
            result = json.loads(result_path.read_text(encoding="utf-8"))
            result["parsed"]["runtime_io_run_end"]["cgroup_v2_memory"]["values"][
                "swap_current_bytes"
            ] = 4096
            result_path.write_text(json.dumps(result), encoding="utf-8")
            report = verifier.verify_campaign(evidence)

        self.assertFalse(report["valid"])
        self.assertTrue(any("cgroup swap" in error for error in report["errors"]))

    def test_guard_v2_process_scan_contract_fails_closed(self):
        mutations = {
            "exactly two process scans": lambda guard: guard["process_scans"].pop(),
            "clear is not true": lambda guard: guard["process_scans"][0].__setitem__(
                "clear", False
            ),
            "protected_workload_pids": lambda guard: guard["process_scans"][0][
                "protected_workload_pids"
            ].append(42),
            "concurrent_kimi_pids": lambda guard: guard["process_scans"][0][
                "concurrent_kimi_pids"
            ].append(43),
            "blocked_uvm_clients": lambda guard: guard["process_scans"][0][
                "blocked_uvm_clients"
            ].append({"pid": 44}),
            "uvm_visibility": lambda guard: guard["process_scans"][0].pop(
                "uvm_visibility"
            ),
            "fuser_visible_pids": lambda guard: guard["process_scans"][0][
                "uvm_visibility"
            ].__setitem__("scope", "injected_proc_fd_scan"),
            "cross_uid_complete": lambda guard: guard["process_scans"][0][
                "uvm_visibility"
            ].__setitem__("cross_uid_complete", None),
            "chronological": lambda guard: guard["process_scans"][1].__setitem__(
                "captured_at_utc", "2026-08-01T23:59:59+00:00"
            ),
        }
        for marker, mutation in mutations.items():
            with self.subTest(marker=marker), tempfile.TemporaryDirectory() as tmp:
                evidence = _campaign(Path(tmp))
                guard_path = next(evidence.rglob("guard.json"))
                guard = json.loads(guard_path.read_text(encoding="utf-8"))
                mutation(guard)
                guard_path.write_text(json.dumps(guard), encoding="utf-8")
                report = verifier.verify_campaign(evidence)
                self.assertFalse(report["valid"])
                self.assertIn(marker, " ".join(report["errors"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
