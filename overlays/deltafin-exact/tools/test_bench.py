#!/usr/bin/env python3
"""Lightweight tests for tools/bench.py; no model weights are loaded."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import pathlib
import sys
import tempfile
import textwrap
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench  # noqa: E402


FAKE_RUNNER = r"""
import argparse
import json
import os
import sys
import time

SCHEMA = "deltafin.run_event.v1"
ap = argparse.ArgumentParser()
ap.add_argument("--prompt")
ap.add_argument("--max-new", type=int)
ap.add_argument("--events-jsonl", required=True)
ap.add_argument("--chat", action="store_true")
ap.add_argument("--chat-no-thinking", action="store_true")
args = ap.parse_args()

def event(kind, **fields):
    record = {
        "schema": SCHEMA,
        "event": kind,
        "wall_time_ns": time.time_ns(),
        "monotonic_ns": time.perf_counter_ns(),
        **fields,
    }
    with open(args.events_jsonl, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
        f.flush()

event("run_start", input_token_ids=[7, 8], config={"fake": True},
      chat=args.chat, chat_no_thinking=args.chat_no_thinking)
if os.environ.get("K3_FAKE_FAIL") == "1":
    print("intentional failure", file=sys.stderr)
    raise SystemExit(7)
event("prefill_done", duration_ns=1_250_000_000, emitted_token_ids=[10])
event("decode_step", step=1, duration_ns=2_000_000_000,
      emitted_token_ids=[11])
event("decode_step", step=2, duration_ns=500_000_000,
      emitted_token_ids=[12, 13])
event("run_end", status="ok", duration_ns=3_750_000_000,
      emitted_token_ids=[10, 11, 12, 13],
      completion_token_ids=[10, 11, 12, 13],
      completion_text="fake completion")
print("completion: fake completion")
print("token ids: [10, 11, 12, 13]")
"""


class BenchUnitTests(unittest.TestCase):
    @unittest.skipUnless(
        hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"),
        "requires POSIX fadvise",
    )
    def test_flat_file_cache_eviction_is_scoped_and_audited(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp) / "experts"
            root.mkdir()
            (root / "a.bin").write_bytes(b"a" * 4096)
            (root / "b.bin").write_bytes(b"b" * 8192)
            nested = root / "nested"
            nested.mkdir()
            (nested / "ignored.bin").write_bytes(b"c" * 1024)
            report = bench.evict_flat_file_cache(root)
        self.assertEqual(report["files"], 2)
        self.assertEqual(report["bytes_declared"], 12_288)
        self.assertEqual(report["errors"], 0)
        self.assertEqual(report["schema"], "deltafin.file_cache_eviction.v1")

    def test_spine_preload_depth_contract_is_fail_closed(self):
        environment = {
            "K3_PRELOAD": "1",
            "K3_SPINE_PRELOAD_DEPTH": "2",
        }
        parsed = {
            "runner_config": {
                "spine_preload": True,
                "spine_preload_depth": 2,
            },
            "runner_runtime": {
                "spine_preload": {
                    "enabled": True,
                    "depth": 2,
                    "passes": 16,
                    "submitted": 1488,
                    "completed": 1488,
                    "canceled": 0,
                    "max_pending": 2,
                },
            },
        }
        self.assertEqual(
            bench.performance_contract_errors(environment, parsed), []
        )

        for field, value in (
            ("depth", 1),
            ("completed", 1487),
            ("canceled", 1),
            ("max_pending", 3),
        ):
            with self.subTest(field=field):
                broken = copy.deepcopy(parsed)
                broken["runner_runtime"]["spine_preload"][field] = value
                self.assertTrue(
                    bench.performance_contract_errors(environment, broken)
                )

    def test_env_delta_is_shell_like_but_not_executed(self):
        self.assertEqual(
            bench.parse_env_delta('K3_A=1 K3_LABEL="two words" K3_EMPTY='),
            {"K3_A": "1", "K3_LABEL": "two words", "K3_EMPTY": ""},
        )
        with self.assertRaises(ValueError):
            bench.parse_env_delta("K3_OK=1 bare-word")

    def test_structured_metrics_count_emitted_tokens(self):
        events = [
            {
                "schema": bench.EVENT_SCHEMA,
                "event": "run_start",
                "input_token_ids": [1, 2],
                "config": {"device": "fake"},
            },
            {
                "schema": bench.EVENT_SCHEMA,
                "event": "prefill_done",
                "duration_ns": 1_250_000_000,
                "emitted_token_ids": [10],
                "cuda_moe": {
                    "hits": 1,
                    "misses": 10,
                    "uploads": 10,
                    "evictions": 0,
                    "admission_rejections": 0,
                    "calls": 1,
                    "routes": 16,
                    "t1_fast_calls": 0,
                    "generic_calls": 1,
                    "direct_uploads": 10,
                    "direct_upload_bytes": 10 * bench.CUDA_MOE_EXPERT_SPAN,
                    "direct_fallbacks": 0,
                    "direct_releases": 10,
                    "direct_release_failures": 0,
                    "direct_errors": 0,
                },
            },
            {
                "schema": bench.EVENT_SCHEMA,
                "event": "decode_step",
                "step": 1,
                "duration_ns": 2_000_000_000,
                "emitted_token_ids": [11],
                "cuda_moe": {
                    "hits": 3,
                    "misses": 20,
                    "uploads": 20,
                    "evictions": 1,
                    "admission_rejections": 0,
                    "calls": 2,
                    "routes": 32,
                    "t1_fast_calls": 1,
                    "generic_calls": 1,
                    "direct_uploads": 20,
                    "direct_upload_bytes": 20 * bench.CUDA_MOE_EXPERT_SPAN,
                    "direct_fallbacks": 0,
                    "direct_releases": 20,
                    "direct_release_failures": 0,
                    "direct_errors": 0,
                },
            },
            {
                "schema": bench.EVENT_SCHEMA,
                "event": "decode_step",
                "step": 2,
                "duration_ns": 500_000_000,
                "emitted_token_ids": [12, 13],
                "cuda_moe": {
                    "hits": 8,
                    "misses": 24,
                    "uploads": 24,
                    "evictions": 2,
                    "admission_rejections": 1,
                    "calls": 3,
                    "routes": 48,
                    "t1_fast_calls": 2,
                    "generic_calls": 1,
                    "direct_uploads": 24,
                    "direct_upload_bytes": 24 * bench.CUDA_MOE_EXPERT_SPAN,
                    "direct_fallbacks": 0,
                    "direct_releases": 24,
                    "direct_release_failures": 0,
                    "direct_errors": 0,
                },
            },
            {
                "schema": bench.EVENT_SCHEMA,
                "event": "run_end",
                "status": "ok",
                "duration_ns": 3_750_000_000,
                "emitted_token_ids": [10, 11, 12, 13],
                "completion_token_ids": [10, 11, 12, 13],
                "completion_text": "fake completion",
                "runtime": {
                    "int8_kda_qkv": {
                        "requested": True,
                        "eligible": True,
                        "controllers_installed": 2,
                        "enabled_at_end": True,
                        "packed_project_calls": 6,
                        "controllers": [
                            {
                                "packed_roles": [
                                    "q", "k", "v", "g", "f_a", "b"
                                ],
                            },
                            {
                                "packed_roles": [
                                    "q", "k", "v", "g", "f_a", "b"
                                ],
                            },
                        ],
                        "disable_reason": None,
                    },
                },
            },
        ]
        parsed = bench.parse_structured_events(events, warmup_steps=1)
        self.assertEqual(parsed["parse_errors"], [])
        self.assertEqual(parsed["prefill_s"], 1.25)
        self.assertEqual(parsed["steady_decode_tokens"], 2)
        self.assertEqual(parsed["steady_decode_ns"], 500_000_000)
        self.assertEqual(parsed["steady_tps"], 4.0)
        self.assertEqual(parsed["cuda_moe_decode_delta"]["uploads"], 14)
        self.assertEqual(
            parsed["cuda_moe_decode_delta"]["direct_uploads"], 14
        )
        self.assertEqual(
            parsed["cuda_moe_steady_delta"]["direct_upload_bytes"],
            4 * bench.CUDA_MOE_EXPERT_SPAN,
        )
        self.assertEqual(parsed["cuda_moe_steady_delta"]["hits"], 5)
        self.assertEqual(parsed["cuda_moe_steady_delta"]["misses"], 4)
        self.assertEqual(parsed["cuda_moe_steady_delta"]["t1_fast_calls"], 1)
        self.assertAlmostEqual(parsed["cuda_moe_steady_hit_rate"], 5 / 9)
        self.assertEqual(
            parsed["cuda_moe_steady_upload_bytes"],
            4 * bench.CUDA_MOE_EXPERT_SPAN,
        )
        self.assertEqual(parsed["completion_token_ids"], [10, 11, 12, 13])
        self.assertEqual(
            parsed["runner_runtime"]["int8_kda_qkv"]["packed_project_calls"],
            6,
        )

    def test_requested_accelerator_must_have_executed(self):
        parsed = {
            "runner_runtime": {
                "int8_kda_qkv": {
                    "requested": True,
                    "eligible": True,
                    "controllers_installed": 0,
                    "enabled_at_end": False,
                    "packed_project_calls": 0,
                    "controllers": [],
                    "disable_reason": "ValueError: synthetic fallback",
                },
            },
        }
        errors = bench.performance_contract_errors(
            {"K3_INT8_KDA_QKV": "1"},
            parsed,
        )
        self.assertTrue(any("installed no controller" in x for x in errors))
        self.assertTrue(any("executed no packed" in x for x in errors))
        self.assertTrue(any("disable reason" in x for x in errors))

    def test_explicit_cuda_int8_dequant_runtime_passes(self):
        status = {
            "requested": True,
            "explicit": True,
            "fail_closed": True,
            "effective_backend": "cuda",
            "pack": True,
            "active_at_end": True,
            "attempts": 48,
            "calls": 48,
            "elements": 1_000_000,
            "quantized_bytes": 1_000_000,
            "scale_bytes": 4_096,
            "output_bytes": 4_000_000,
            "layout_rejections": 0,
            "fallback_calls": 0,
            "failures": 0,
            "error": None,
            "last_error": None,
        }
        parsed = {
            "runner_runtime": {"cuda_int8_dequant": status},
            "runner_config": {"device": "cuda:0"},
        }
        self.assertEqual(
            bench.performance_contract_errors(
                {"K3_CUDA_INT8_DEQUANT": "on"}, parsed
            ),
            [],
        )

    def test_explicit_cuda_int8_dequant_rejects_fallback(self):
        status = {
            "requested": True,
            "explicit": True,
            "fail_closed": True,
            "effective_backend": "cuda",
            "pack": True,
            "active_at_end": False,
            "attempts": 48,
            "calls": 47,
            "elements": 1_000_000,
            "quantized_bytes": 1_000_000,
            "scale_bytes": 4_096,
            "output_bytes": 4_000_000,
            "layout_rejections": 1,
            "fallback_calls": 1,
            "failures": 0,
            "error": "synthetic layout rejection",
            "last_error": "synthetic layout rejection",
        }
        errors = bench.performance_contract_errors(
            {"K3_CUDA_INT8_DEQUANT": "1"},
            {
                "runner_runtime": {"cuda_int8_dequant": status},
                "runner_config": {"device": "cuda:0"},
            },
        )
        self.assertTrue(any("not active" in error for error in errors))
        self.assertTrue(any("attempts/calls" in error for error in errors))
        self.assertTrue(any("layout_rejections" in error for error in errors))
        self.assertTrue(any("fallback_calls" in error for error in errors))
        self.assertTrue(any("reported error" in error for error in errors))

    def test_disabled_cuda_int8_dequant_requires_zero_calls(self):
        status = {
            "requested": False,
            "active_at_end": False,
            "attempts": 0,
            "calls": 0,
            "fallback_calls": 0,
            "failures": 0,
        }
        parsed = {
            "runner_runtime": {"cuda_int8_dequant": status},
            "runner_config": {"device": "cuda:0"},
        }
        self.assertEqual(
            bench.performance_contract_errors(
                {"K3_CUDA_INT8_DEQUANT": "off"}, parsed
            ),
            [],
        )
        status["calls"] = 1
        status["active_at_end"] = True
        errors = bench.performance_contract_errors(
            {"K3_CUDA_INT8_DEQUANT": "0"}, parsed
        )
        self.assertTrue(any("was active" in error for error in errors))
        self.assertTrue(any("nonzero calls" in error for error in errors))

    def test_explicit_native_int8_lm_head_active_runtime_passes(self):
        status = {
            "requested": True,
            "eligible": True,
            "active_at_end": True,
            "active": True,
            "provider": "deltafin_native_cuda",
            "native_warps": 1,
            "native_variant": "warp1",
            "native_symbol": "k3_cuda_int8_gemv",
            "native_telemetry_error": None,
            "shape": list(bench.KIMI_K3_LM_HEAD_SHAPE),
            "native_calls": 17,
            "native_tokens": 19,
            "dense_calls": 0,
            "fallback_calls": 0,
            "runtime_failures": 0,
            "dense_crossovers": 0,
            "dense_resident": False,
        }
        parsed = {
            "runner_runtime": {"int8_lm_head": status},
            "runner_config": {"device": "cuda:0"},
        }

        self.assertEqual(
            bench.performance_contract_errors(
                {"K3_INT8_LM_HEAD": "on"}, parsed
            ),
            [],
        )

        self.assertEqual(
            bench.performance_contract_errors(
                {"K3_INT8_LM_HEAD": "enabled"}, parsed
            ),
            [],
        )

        warp8_status = dict(
            status,
            native_warps=8,
            native_variant="warp8",
            native_symbol="k3_cuda_int8_gemv_warp8",
        )
        self.assertEqual(
            bench.performance_contract_errors(
                {
                    "K3_INT8_LM_HEAD": "1",
                    "K3_CUDA_INT8_GEMV_WARPS": "8",
                },
                {
                    "runner_runtime": {"int8_lm_head": warp8_status},
                    "runner_config": {"device": "cuda:0"},
                },
            ),
            [],
        )

        errors = bench.performance_contract_errors(
            {
                "K3_INT8_LM_HEAD": "1",
                "K3_CUDA_INT8_GEMV_WARPS": "8",
            },
            parsed,
        )
        self.assertTrue(any("native_warps" in error for error in errors))
        self.assertTrue(any("native_variant" in error for error in errors))
        self.assertTrue(any("native_symbol" in error for error in errors))

    def test_explicit_non_cuda_int8_head_accepts_native_platform_provider(self):
        status = {
            "requested": True,
            "eligible": True,
            "active_at_end": True,
            "provider": "torch_private",
            "shape": list(bench.KIMI_K3_LM_HEAD_SHAPE),
            "native_calls": 4,
            "native_tokens": 4,
            "dense_calls": 0,
            "fallback_calls": 0,
            "runtime_failures": 0,
            "dense_crossovers": 0,
            "dense_resident": False,
        }
        for device in ("cpu", "mps"):
            with self.subTest(device=device):
                self.assertEqual(
                    bench.performance_contract_errors(
                        {"K3_INT8_LM_HEAD": "1"},
                        {
                            "runner_runtime": {"int8_lm_head": status},
                            "runner_config": {"device": device},
                        },
                    ),
                    [],
                )

        bad = dict(status, provider=None)
        errors = bench.performance_contract_errors(
            {"K3_INT8_LM_HEAD": "1"},
            {
                "runner_runtime": {"int8_lm_head": bad},
                "runner_config": {"device": "mps"},
            },
        )
        self.assertTrue(any("expected 'torch_private'" in x for x in errors))

    def test_int8_head_candidate_cannot_become_its_own_oracle(self):
        candidate = [{"K3_INT8_LM_HEAD": "1"}]
        self.assertIn(
            "first reference config",
            bench.int8_head_oracle_error(
                candidate, None, None, base_environment={}
            ),
        )
        self.assertIsNone(
            bench.int8_head_oracle_error(
                [
                    {"K3_INT8_LM_HEAD": "0"},
                    {"K3_INT8_LM_HEAD": "enabled"},
                ],
                None,
                None,
                base_environment={},
            )
        )
        self.assertIsNone(
            bench.int8_head_oracle_error(
                candidate, [1, 2], "ok", base_environment={}
            )
        )

    def test_explicit_native_int8_lm_head_fails_closed(self):
        status = {
            "requested": False,
            "eligible": False,
            "active_at_end": False,
            "active": False,
            "provider": "aten",
            "shape": [12_288, 7_168],
            "native_calls": 0,
            "native_tokens": 0,
            "dense_calls": 1,
            "fallback_calls": 1,
            "runtime_failures": 1,
            "dense_crossovers": 1,
            "dense_resident": True,
        }
        errors = bench.performance_contract_errors(
            {"K3_INT8_LM_HEAD": "1"},
            {
                "runner_runtime": {"int8_lm_head": status},
                "runner_config": {"device": "cuda:0"},
            },
        )
        for expected in (
            "requested=true",
            "not eligible",
            "not active",
            "provider",
            "real head shape",
            "native_calls",
            "native_tokens",
            "nonzero dense_calls",
            "nonzero fallback_calls",
            "nonzero runtime_failures",
            "nonzero dense_crossovers",
            "retained dense resident weights",
        ):
            self.assertTrue(
                any(expected in error for error in errors),
                (expected, errors),
            )

    def test_explicit_native_int8_lm_head_missing_runtime_fails_closed(self):
        self.assertEqual(
            bench.performance_contract_errors(
                {"K3_INT8_LM_HEAD": "true"},
                {"runner_runtime": None},
            ),
            [
                "K3_INT8_LM_HEAD was explicitly requested but no runtime "
                "status was captured"
            ],
        )

    def test_native_int8_lm_head_unrequested_and_auto_stay_compatible(self):
        parsed = {
            "runner_runtime": {
                "int8_lm_head": {
                    "requested": True,
                    "eligible": False,
                    "active": False,
                }
            }
        }
        for mode in (None, "auto", "0", "false", "off", "no"):
            environment = (
                {} if mode is None else {"K3_INT8_LM_HEAD": mode}
            )
            with self.subTest(mode=mode):
                self.assertEqual(
                    bench.performance_contract_errors(environment, parsed),
                    [],
                )

    def test_requested_accelerator_missing_runtime_fails_closed(self):
        self.assertEqual(
            bench.performance_contract_errors(
                {"K3_INT8_KDA_QKV": "true"},
                {"runner_runtime": None},
            ),
            [
                "K3_INT8_KDA_QKV was requested but no runtime status "
                "was captured"
            ],
        )

    def test_requested_accelerator_active_runtime_passes(self):
        self.assertEqual(
            bench.performance_contract_errors(
                {"K3_INT8_KDA_QKV": "on"},
                {
                    "runner_runtime": {
                        "int8_kda_qkv": {
                            "requested": True,
                            "eligible": True,
                            "controllers_installed": 1,
                            "enabled_at_end": True,
                            "packed_project_calls": 204,
                            "controllers": [
                                {
                                    "packed_roles": [
                                        "q", "k", "v", "g", "f_a", "b"
                                    ],
                                },
                            ],
                            "disable_reason": None,
                        },
                    },
                },
            ),
            [],
        )

    def test_requested_accelerator_rejects_legacy_three_role_path(self):
        errors = bench.performance_contract_errors(
            {"K3_INT8_KDA_QKV": "1"},
            {
                "runner_runtime": {
                    "int8_kda_qkv": {
                        "requested": True,
                        "eligible": True,
                        "controllers_installed": 1,
                        "enabled_at_end": True,
                        "packed_project_calls": 102,
                        "controllers": [
                            {"packed_roles": ["q", "k", "v"]},
                        ],
                        "disable_reason": None,
                    },
                },
            },
        )
        self.assertTrue(
            any("not the complete same-input bundle" in error
                for error in errors)
        )

    def test_requested_cuda_kda_requires_project_owned_provider_and_o_proj(self):
        backend = {
            "available": True,
            "provider": "deltafin_native_cuda",
            "operator_name": "k3_cuda_int8_gemv",
            "require_dispatch": False,
        }
        status = {
            "requested": True,
            "eligible": True,
            "controllers_installed": 1,
            "enabled_at_end": True,
            "packed_project_calls": 204,
            "runtime_failures": 0,
            "backend": backend,
            "o_backend": backend,
            "controllers": [{
                "packed_roles": ["q", "k", "v", "g", "f_a", "b", "o"],
                "runtime_failures": 0,
            }],
            "disable_reason": None,
        }
        parsed = {
            "runner_config": {"device": "cuda:0"},
            "runner_runtime": {"int8_kda_qkv": status},
        }
        self.assertEqual(
            bench.performance_contract_errors(
                {"K3_INT8_KDA_QKV": "1"}, parsed
            ),
            [],
        )

        broken = copy.deepcopy(parsed)
        broken_status = broken["runner_runtime"]["int8_kda_qkv"]
        broken_status["backend"]["provider"] = "torch_private"
        broken_status["controllers"][0]["packed_roles"].remove("o")
        broken_status["runtime_failures"] = 1
        errors = bench.performance_contract_errors(
            {"K3_INT8_KDA_QKV": "1"}, broken
        )
        for expected in (
            "nonzero runtime_failures",
            "expected 'deltafin_native_cuda'",
            "did not pack o_proj",
        ):
            self.assertTrue(
                any(expected in error for error in errors),
                (expected, errors),
            )

    def test_requested_stage_accelerator_active_runtime_passes(self):
        status = {
            "requested": True,
            "eligible": True,
            "storage_mode": "stage",
            "controllers_installed": 1,
            "enabled_at_end": True,
            "packed_project_calls": 204,
            "persistent_weight_bytes": 0,
            "stage_bind_count": 34,
            "stage_bind_failures": 0,
            "stage_stale_rejections": 0,
            "stage_weight_copy_bytes": 0,
            "stage_fence_records": 0,
            "stage_fence_waits": 0,
            "stage_fence_sync_fallbacks": 0,
            "stage_fence_failures": 0,
            "stage_full_shape_probes": 1,
            "stage_full_shape_passes": 1,
            "controllers": [
                {
                    "storage_mode": "stage",
                    "persistent_weight_bytes": 0,
                    "stage_bound": False,
                    "packed_roles": [
                        "q", "k", "v", "g", "f_a", "b"
                    ],
                },
            ],
            "disable_reason": None,
        }
        self.assertEqual(
            bench.performance_contract_errors(
                {
                    "K3_INT8_KDA_QKV": "1",
                    "K3_INT8_KDA_STORAGE": "stage",
                },
                {
                    "runner_config": {"device": "cpu"},
                    "runner_runtime": {"int8_kda_qkv": status},
                },
            ),
            [],
        )

    def test_requested_mps_fifo_stage_runtime_passes(self):
        status = {
            "requested": True,
            "eligible": True,
            "storage_mode": "stage",
            "stage_sync_mode": "mps_fifo",
            "controllers_installed": 1,
            "enabled_at_end": True,
            "packed_project_calls": 816,
            "persistent_weight_bytes": 0,
            "stage_bind_count": 136,
            "stage_bind_failures": 0,
            "stage_stale_rejections": 0,
            "stage_weight_copy_bytes": 0,
            "stage_fence_records": 0,
            "stage_fence_waits": 0,
            "stage_fence_sync_fallbacks": 0,
            "stage_fence_failures": 0,
            "stage_fifo_records": 136,
            "stage_fifo_reuses": 135,
            "stage_full_shape_probes": 1,
            "stage_full_shape_passes": 1,
            "controllers": [
                {
                    "storage_mode": "stage",
                    "stage_sync_contract": "mps_fifo",
                    "persistent_weight_bytes": 0,
                    "stage_bound": False,
                    "packed_roles": [
                        "q", "k", "v", "g", "f_a", "b"
                    ],
                },
            ],
            "disable_reason": None,
        }
        self.assertEqual(
            bench.performance_contract_errors(
                {
                    "K3_INT8_KDA_QKV": "1",
                    "K3_INT8_KDA_STORAGE": "stage",
                    "K3_INT8_KDA_STAGE_SYNC": "mps_fifo",
                },
                {
                    "runner_config": {"device": "mps"},
                    "runner_runtime": {"int8_kda_qkv": status},
                },
            ),
            [],
        )

    def test_requested_mps_fifo_rejects_hidden_event_fallback(self):
        status = {
            "requested": True,
            "eligible": True,
            "storage_mode": "stage",
            "stage_sync_mode": "mps_fifo",
            "controllers_installed": 1,
            "enabled_at_end": True,
            "packed_project_calls": 816,
            "persistent_weight_bytes": 0,
            "stage_bind_count": 136,
            "stage_bind_failures": 0,
            "stage_stale_rejections": 0,
            "stage_weight_copy_bytes": 0,
            "stage_fence_records": 136,
            "stage_fence_waits": 135,
            "stage_fence_sync_fallbacks": 0,
            "stage_fence_failures": 0,
            "stage_fifo_records": 0,
            "stage_fifo_reuses": 0,
            "stage_full_shape_probes": 1,
            "stage_full_shape_passes": 1,
            "controllers": [
                {
                    "storage_mode": "stage",
                    "stage_sync_contract": "event",
                    "persistent_weight_bytes": 0,
                    "stage_bound": False,
                    "packed_roles": [
                        "q", "k", "v", "g", "f_a", "b"
                    ],
                },
            ],
            "disable_reason": None,
        }
        errors = bench.performance_contract_errors(
            {
                "K3_INT8_KDA_QKV": "1",
                "K3_INT8_KDA_STORAGE": "stage",
                "K3_INT8_KDA_STAGE_SYNC": "mps_fifo",
            },
            {
                "runner_config": {"device": "mps"},
                "runner_runtime": {"int8_kda_qkv": status},
            },
        )
        for expected in (
            "expected mps_fifo",
            "recorded no stream lease",
            "reused no stream lease",
            "unexpectedly recorded events",
            "unexpectedly waited on events",
        ):
            self.assertTrue(
                any(expected in error for error in errors),
                (expected, errors),
            )

    def test_requested_stage_accelerator_rejects_copy_or_lifetime_fallback(self):
        status = {
            "requested": True,
            "eligible": True,
            "storage_mode": "stage",
            "controllers_installed": 1,
            "enabled_at_end": True,
            "packed_project_calls": 6,
            "persistent_weight_bytes": 4096,
            "stage_bind_count": 1,
            "stage_bind_failures": 1,
            "stage_stale_rejections": 1,
            "stage_weight_copy_bytes": 4096,
            "stage_fence_records": 1,
            "stage_fence_waits": 0,
            "stage_fence_sync_fallbacks": 1,
            "stage_fence_failures": 1,
            "stage_full_shape_probes": 1,
            "stage_full_shape_passes": 0,
            "controllers": [
                {
                    "storage_mode": "arena",
                    "persistent_weight_bytes": 4096,
                    "stage_bound": True,
                    "packed_roles": [
                        "q", "k", "v", "g", "f_a", "b"
                    ],
                },
            ],
            "disable_reason": None,
        }
        errors = bench.performance_contract_errors(
            {
                "K3_INT8_KDA_QKV": "1",
                "K3_INT8_KDA_STORAGE": "stage",
            },
            {
                "runner_config": {"device": "cuda:0"},
                "runner_runtime": {"int8_kda_qkv": status},
            },
        )
        for expected in (
            "retained a persistent int8 weight arena",
            "copied int8 weights after upload",
            "stale stage generations",
            "blocking fence fallbacks",
            "full-shape capability probe did not pass",
            "waited on no reuse fence",
        ):
            self.assertTrue(
                any(expected in error for error in errors),
                (expected, errors),
            )

    def test_unrequested_accelerator_has_no_contract(self):
        self.assertEqual(
            bench.performance_contract_errors(
                {"K3_INT8_KDA_QKV": "0"},
                {"runner_runtime": None},
            ),
            [],
        )

    def test_requested_cuda_moe_active_runtime_passes(self):
        self.assertEqual(
            bench.performance_contract_errors(
                {"K3_MOE": "cuda", "K3_CUDA_EXPERT_CACHE": "1472"},
                {
                    "runner_config": {
                        "device": "cuda:0",
                        "moe_backend": "cuda",
                    },
                    "runner_runtime": {
                        "cuda_moe": {
                            "active": True,
                            "selected_backend": "cuda",
                            "enabled": True,
                            "reason": None,
                            "budget_ready": True,
                            "capacity": 1472,
                            "calls": 736,
                            "routes": 11776,
                        },
                    },
                },
            ),
            [],
        )

    def test_requested_cuda_direct_pread_requires_executed_clean_path(self):
        status = {
            "active": True,
            "selected_backend": "cuda",
            "enabled": True,
            "reason": None,
            "budget_ready": True,
            "capacity": 32,
            "calls": 2,
            "routes": 32,
            "direct_uploads": 4,
            "direct_upload_bytes": 4 * bench.CUDA_MOE_EXPERT_SPAN,
            "direct_fallbacks": 0,
            "direct_releases": 4,
            "direct_release_failures": 0,
            "direct_errors": 0,
            "direct_last_fallback_reason": None,
            "direct_last_error": None,
            "cuda_direct_pread": {"enabled": True, "pool": {"slots": 4}},
        }
        parsed = {
            "runner_config": {"device": "cuda:0", "moe_backend": "cuda"},
            "runner_runtime": {"cuda_moe": status},
        }
        environment = {
            "K3_MOE": "cuda",
            "K3_CUDA_DIRECT_PREAD": "1",
        }
        self.assertEqual(
            bench.performance_contract_errors(environment, parsed), []
        )

        status.update({
            "direct_uploads": 0,
            "direct_upload_bytes": 1,
            "direct_releases": 0,
            "direct_fallbacks": 1,
            "direct_release_failures": 1,
            "direct_errors": 1,
            "direct_last_fallback_reason": "missing_or_invalid_bin:7",
            "direct_last_error": "synthetic release failure",
        })
        errors = bench.performance_contract_errors(environment, parsed)
        for expected in (
            "completed no uploads",
            "nonzero direct_fallbacks",
            "nonzero direct_release_failures",
            "nonzero direct_errors",
            "direct_last_fallback_reason",
            "direct_last_error",
        ):
            self.assertTrue(
                any(expected in error for error in errors),
                (expected, errors),
            )

    def test_requested_cuda_direct_pread_requires_cuda_backend(self):
        errors = bench.performance_contract_errors(
            {"K3_CUDA_DIRECT_PREAD": "1"},
            {"runner_config": {"device": "cpu", "moe_backend": "cpu"}},
        )
        self.assertTrue(
            any("requires K3_MOE=cuda" in error for error in errors)
        )

    def test_requested_cuda_upload_pipeline_must_execute_clean_path(self):
        status = {
            "active": True,
            "selected_backend": "cuda",
            "enabled": True,
            "reason": None,
            "budget_ready": True,
            "capacity": 368,
            "calls": 736,
            "routes": 11776,
            "stage_slots": 2,
            "upload_stream_enabled": True,
            "upload_stream_created": True,
            "upload_events": 100,
            "upload_waits": 100,
            "sync_fallbacks": 0,
        }
        parsed = {
            "runner_config": {"device": "cuda:0", "moe_backend": "cuda"},
            "runner_runtime": {"cuda_moe": status},
        }
        environment = {
            "K3_MOE": "cuda",
            "K3_CUDA_STAGE_SLOTS": "2",
            "K3_CUDA_UPLOAD_STREAM": "1",
        }
        self.assertEqual(
            bench.performance_contract_errors(environment, parsed), []
        )

        status.update({
            "stage_slots": 1,
            "upload_stream_created": False,
            "upload_events": 0,
            "upload_waits": 0,
            "sync_fallbacks": 1,
        })
        errors = bench.performance_contract_errors(environment, parsed)
        for expected in (
            "staging slot count",
            "nonzero sync_fallbacks",
            "not created",
            "no valid upload_events",
            "no valid upload_waits",
        ):
            self.assertTrue(
                any(expected in error for error in errors),
                (expected, errors),
            )

    def test_disabled_cuda_upload_pipeline_stays_inactive(self):
        status = {
            "active": True,
            "selected_backend": "cuda",
            "enabled": True,
            "reason": None,
            "budget_ready": True,
            "capacity": 368,
            "calls": 736,
            "routes": 11776,
            "stage_slots": 1,
            "upload_stream_enabled": False,
            "upload_stream_created": False,
            "upload_events": 0,
            "upload_waits": 0,
            "sync_fallbacks": 0,
        }
        parsed = {
            "runner_config": {"device": "cuda:0", "moe_backend": "cuda"},
            "runner_runtime": {"cuda_moe": status},
        }
        environment = {
            "K3_MOE": "cuda",
            "K3_CUDA_STAGE_SLOTS": "1",
            "K3_CUDA_UPLOAD_STREAM": "0",
        }
        self.assertEqual(
            bench.performance_contract_errors(environment, parsed), []
        )

        status.update({"upload_stream_created": True, "upload_events": 1})
        errors = bench.performance_contract_errors(environment, parsed)
        self.assertTrue(
            any("disabled CUDA upload stream" in error for error in errors),
            errors,
        )

    def test_uma_direct_view_replaces_required_h2d_upload_activity(self):
        calls = 18162
        status = {
            "active": True,
            "selected_backend": "cuda",
            "enabled": True,
            "reason": None,
            "budget_ready": True,
            "capacity": 0,
            "calls": 92,
            "routes": 50048,
            "stage_slots": 2,
            "upload_stream_enabled": True,
            "upload_stream_created": False,
            "upload_events": 0,
            "upload_waits": 0,
            "sync_fallbacks": 0,
            "uma_direct_view_enabled": True,
            "uma_direct_slots_requested": 16,
            "uma_direct_slots_allocated": 16,
            "uma_direct_calls": calls,
            "uma_direct_launches": calls,
            "uma_direct_bytes": calls * 17_547_264,
            "uma_direct_h2d_bytes": 0,
            "uma_direct_fallbacks": 0,
            "uma_direct_failures": 0,
            "uma_direct_capabilities": {"integrated": 1, "can_map": 1},
        }
        parsed = {
            "runner_config": {"device": "cuda:0", "moe_backend": "cuda"},
            "runner_runtime": {"cuda_moe": status},
        }
        environment = {
            "K3_MOE": "cuda",
            "K3_CUDA_STAGE_SLOTS": "2",
            "K3_CUDA_UPLOAD_STREAM": "1",
            "K3_CUDA_UMA_DIRECT_VIEW": "1",
            "K3_CUDA_UMA_SLOTS": "16",
        }
        self.assertEqual(
            bench.performance_contract_errors(environment, parsed), []
        )
        status["uma_direct_h2d_bytes"] = 17_547_264
        errors = bench.performance_contract_errors(environment, parsed)
        self.assertTrue(
            any("nonzero uma_direct_h2d_bytes" in error for error in errors),
            errors,
        )

    def test_requested_cuda_grouped_pipeline_must_execute_clean_path(self):
        status = {
            "active": True,
            "selected_backend": "cuda",
            "enabled": True,
            "reason": None,
            "budget_ready": True,
            "capacity": 368,
            "calls": 736,
            "routes": 11776,
            "group_size_requested": 4,
            "grouped_active": True,
            "grouped_calls": 644,
            "grouped_hits": 900,
            "grouped_misses": 9404,
            "grouped_groups": 2576,
            "grouped_experts": 10304,
            "grouped_hits_first": 900,
            "grouped_failclosed": 0,
            "grouped_plan_mismatches": 0,
            "grouped_slot_mismatches": 0,
            "cache_lru_digest": "a" * 64,
        }
        parsed = {
            "runner_config": {"device": "cuda:0", "moe_backend": "cuda"},
            "runner_runtime": {"cuda_moe": status},
        }
        environment = {
            "K3_MOE": "cuda",
            "K3_CUDA_GROUP_SIZE": "4",
        }
        self.assertEqual(
            bench.performance_contract_errors(environment, parsed), []
        )

        status.update({
            "group_size_requested": 2,
            "grouped_active": False,
            "grouped_calls": 0,
            "grouped_hits_first": 899,
            "grouped_failclosed": 1,
            "grouped_plan_mismatches": 1,
            "grouped_slot_mismatches": 1,
            "cache_lru_digest": "bad",
        })
        errors = bench.performance_contract_errors(environment, parsed)
        for expected in (
            "size did not match",
            "activation did not match",
            "nonzero grouped_failclosed",
            "nonzero grouped_plan_mismatches",
            "nonzero grouped_slot_mismatches",
            "no valid grouped_calls",
            "every initial cache hit",
            "valid cache LRU digest",
        ):
            self.assertTrue(
                any(expected in error for error in errors),
                (expected, errors),
            )

    def test_requested_cuda_grouped_pipeline_allows_zero_initial_hits(self):
        status = {
            "active": True,
            "selected_backend": "cuda",
            "enabled": True,
            "reason": None,
            "budget_ready": True,
            "capacity": 0,
            "calls": 1,
            "routes": 16,
            "group_size_requested": 4,
            "grouped_active": True,
            "grouped_calls": 1,
            "grouped_hits": 0,
            "grouped_misses": 16,
            "grouped_groups": 4,
            "grouped_experts": 16,
            "grouped_hits_first": 0,
            "grouped_failclosed": 0,
            "grouped_plan_mismatches": 0,
            "grouped_slot_mismatches": 0,
            "cache_lru_digest": "b" * 64,
        }
        parsed = {
            "runner_config": {"device": "cuda:0", "moe_backend": "cuda"},
            "runner_runtime": {"cuda_moe": status},
        }
        environment = {
            "K3_MOE": "cuda",
            "K3_CUDA_GROUP_SIZE": "4",
        }
        self.assertEqual(
            bench.performance_contract_errors(environment, parsed), []
        )

    def test_disabled_cuda_grouped_pipeline_stays_inactive(self):
        status = {
            "active": True,
            "selected_backend": "cuda",
            "enabled": True,
            "reason": None,
            "budget_ready": True,
            "capacity": 368,
            "calls": 736,
            "routes": 11776,
            "group_size_requested": 0,
            "grouped_active": False,
            "grouped_calls": 0,
            "grouped_hits": 0,
            "grouped_misses": 0,
            "grouped_groups": 0,
            "grouped_experts": 0,
            "grouped_hits_first": 0,
            "grouped_failclosed": 0,
            "grouped_plan_mismatches": 0,
            "grouped_slot_mismatches": 0,
        }
        parsed = {
            "runner_config": {"device": "cuda:0", "moe_backend": "cuda"},
            "runner_runtime": {"cuda_moe": status},
        }
        environment = {
            "K3_MOE": "cuda",
            "K3_CUDA_GROUP_SIZE": "0",
        }
        self.assertEqual(
            bench.performance_contract_errors(environment, parsed), []
        )
        status["grouped_calls"] = 1
        errors = bench.performance_contract_errors(environment, parsed)
        self.assertTrue(
            any("disabled CUDA grouped path" in error for error in errors),
            errors,
        )

    def test_requested_cuda_moe_fallback_fails_closed(self):
        errors = bench.performance_contract_errors(
            {"K3_MOE": "cuda", "K3_CUDA_EXPERT_CACHE": "1472"},
            {
                "runner_config": {
                    "device": "cuda:0",
                    "moe_backend": "cuda",
                },
                "runner_runtime": {
                    "cuda_moe": {
                        "active": False,
                        "selected_backend": "cpu",
                        "enabled": False,
                        "reason": "CudaMoeError: synthetic fallback",
                        "budget_ready": True,
                        "capacity": 736,
                        "calls": 1,
                        "routes": 16,
                    },
                },
            },
        )
        for expected in (
            "not active at run end",
            "selected backend at run end is 'cpu'",
            "disabled at run end",
            "reported a failure reason",
            "capacity 736, requested 1472",
        ):
            self.assertTrue(
                any(expected in error for error in errors),
                (expected, errors),
            )

    def test_requested_cuda_moe_missing_runtime_fails_closed(self):
        errors = bench.performance_contract_errors(
            {"K3_MOE": "cuda"},
            {"runner_config": {"device": "cuda", "moe_backend": "cuda"}},
        )
        self.assertTrue(
            any("no runtime status was captured" in error for error in errors)
        )

    def test_requested_cuda_t1_fast_must_execute_selected_path(self):
        base = {
            "active": True,
            "selected_backend": "cuda",
            "enabled": True,
            "reason": None,
            "budget_ready": True,
            "capacity": 0,
            "calls": 92,
            "routes": 1472,
            "t1_fast_enabled": True,
            "t1_fast_calls": 92,
            "generic_calls": 1,
        }
        parsed = {
            "runner_config": {"device": "cuda:0", "moe_backend": "cuda"},
            "runner_runtime": {"cuda_moe": dict(base)},
        }
        self.assertEqual(
            bench.performance_contract_errors(
                {"K3_MOE": "cuda", "K3_CUDA_T1_FAST": "1"}, parsed
            ),
            [],
        )
        parsed["runner_runtime"]["cuda_moe"].update({
            "t1_fast_enabled": False,
            "t1_fast_calls": 0,
        })
        errors = bench.performance_contract_errors(
            {"K3_MOE": "cuda", "K3_CUDA_T1_FAST": "1"}, parsed
        )
        self.assertTrue(any("T=1 fast path was not enabled" in x for x in errors))
        self.assertTrue(any("executed no direct calls" in x for x in errors))

    def test_requested_cuda_t1_generic_control_rejects_fast_calls(self):
        status = {
            "active": True,
            "selected_backend": "cuda",
            "enabled": True,
            "reason": None,
            "budget_ready": True,
            "capacity": 0,
            "calls": 92,
            "routes": 1472,
            "t1_fast_enabled": False,
            "t1_fast_calls": 0,
            "generic_calls": 92,
        }
        parsed = {
            "runner_config": {"device": "cuda", "moe_backend": "cuda"},
            "runner_runtime": {"cuda_moe": status},
        }
        self.assertEqual(
            bench.performance_contract_errors(
                {"K3_MOE": "cuda", "K3_CUDA_T1_FAST": "0"}, parsed
            ),
            [],
        )
        status["t1_fast_calls"] = 1
        errors = bench.performance_contract_errors(
            {"K3_MOE": "cuda", "K3_CUDA_T1_FAST": "0"}, parsed
        )
        self.assertTrue(any("unexpectedly executed direct calls" in x for x in errors))

    def test_requested_cuda_t1_scratch_must_execute_selected_path(self):
        status = {
            "active": True,
            "selected_backend": "cuda",
            "enabled": True,
            "reason": None,
            "budget_ready": True,
            "capacity": 0,
            "calls": 92,
            "routes": 1472,
            "t1_fast_enabled": True,
            "t1_fast_calls": 92,
            "generic_calls": 0,
            "t1_scratch_enabled": True,
            "t1_scratch_calls": 92,
        }
        parsed = {
            "runner_config": {"device": "cuda", "moe_backend": "cuda"},
            "runner_runtime": {"cuda_moe": status},
        }
        env = {
            "K3_MOE": "cuda",
            "K3_CUDA_T1_FAST": "1",
            "K3_CUDA_T1_SCRATCH": "1",
        }
        self.assertEqual(bench.performance_contract_errors(env, parsed), [])
        status["t1_scratch_calls"] = 0
        errors = bench.performance_contract_errors(env, parsed)
        self.assertTrue(any("scratch reuse executed no calls" in x for x in errors))
        status["t1_scratch_calls"] = 92
        errors = bench.performance_contract_errors(
            {**env, "K3_CUDA_T1_FAST": "0"}, parsed
        )
        self.assertTrue(any("requires K3_CUDA_T1_FAST=1" in x for x in errors))

    def test_requested_cuda_cache_trim_requires_executed_telemetry(self):
        status = {
            "active": True,
            "selected_backend": "cuda",
            "enabled": True,
            "reason": None,
            "budget_ready": True,
            "capacity": 1104,
            "calls": 92,
            "routes": 1472,
            "cache_trim_requested": True,
            "cache_trim_status": "released",
            "cache_trim_error": None,
            "capacity_before_trim": 982,
            "cache_trim_elapsed_ns": 1234,
        }
        parsed = {
            "runner_config": {"device": "cuda", "moe_backend": "cuda"},
            "runner_runtime": {"cuda_moe": status},
        }
        environment = {
            "K3_MOE": "cuda",
            "K3_CUDA_EXPERT_CACHE": "1104",
            "K3_CUDA_CACHE_TRIM": "1",
        }
        self.assertEqual(
            bench.performance_contract_errors(environment, parsed), []
        )

        status["cache_trim_status"] = "error"
        status["cache_trim_error"] = "RuntimeError: synthetic"
        status["cache_trim_elapsed_ns"] = 0
        errors = bench.performance_contract_errors(environment, parsed)
        for expected in (
            "invalid status 'error'",
            "reported an error",
            "shortfall did not execute allocator trim",
            "without positive elapsed telemetry",
        ):
            self.assertTrue(
                any(expected in error for error in errors),
                (expected, errors),
            )

    def test_requested_cuda_cache_trim_off_requires_disabled_runtime(self):
        status = {
            "active": True,
            "selected_backend": "cuda",
            "enabled": True,
            "reason": None,
            "budget_ready": True,
            "capacity": 0,
            "calls": 92,
            "routes": 1472,
            "cache_trim_requested": False,
            "cache_trim_status": "disabled",
        }
        parsed = {
            "runner_config": {"device": "cuda", "moe_backend": "cuda"},
            "runner_runtime": {"cuda_moe": status},
        }
        environment = {
            "K3_MOE": "cuda",
            "K3_CUDA_EXPERT_CACHE": "0",
            "K3_CUDA_CACHE_TRIM": "0",
        }
        self.assertEqual(
            bench.performance_contract_errors(environment, parsed), []
        )
        status["cache_trim_requested"] = True
        status["cache_trim_status"] = "released"
        errors = bench.performance_contract_errors(environment, parsed)
        self.assertTrue(any("was not disabled" in error for error in errors))
        self.assertTrue(any("reported status 'released'" in error for error in errors))

    def test_requested_spec_requires_matching_runtime_and_minimum_work(self):
        environment = {
            "K3_SPEC": "1",
            "K3_SPEC_DEPTH": "1",
            "K3_SPEC_ROLLBACK": "replay",
            "K3_SPEC_AUDIT": "1",
            "K3_REQUIRE_SPEC_PASSES": "1",
            "K3_REQUIRE_SPEC_DRAFTED": "1",
            "K3_REQUIRE_SPEC_ACCEPTED": "1",
            "K3_REQUIRE_SPEC_FULL_ACCEPTS": "1",
        }
        spec = {
            "audit": True,
            "depth": 1,
            "rollback": "replay",
            "stats": {
                "passes": 1,
                "drafted": 1,
                "accepted": 1,
                "full_accepts": 1,
            },
        }
        parsed = {
            "runner_config": {},
            "runner_runtime": {"spec": spec},
        }
        self.assertEqual(
            bench.performance_contract_errors(environment, parsed), []
        )

        for field in ("passes", "drafted", "accepted", "full_accepts"):
            broken = copy.deepcopy(parsed)
            broken["runner_runtime"]["spec"]["stats"][field] = 0
            errors = bench.performance_contract_errors(environment, broken)
            self.assertTrue(
                any(f"stats.{field}=0" in error for error in errors),
                (field, errors),
            )

        broken = copy.deepcopy(parsed)
        broken["runner_runtime"]["spec"]["audit"] = False
        errors = bench.performance_contract_errors(environment, broken)
        self.assertTrue(any("audit did not match" in error for error in errors))

        broken = copy.deepcopy(parsed)
        broken["runner_runtime"] = {}
        errors = bench.performance_contract_errors(environment, broken)
        self.assertTrue(any("no runtime spec status" in error for error in errors))

    def test_disabled_spec_does_not_require_runtime_status(self):
        self.assertEqual(
            bench.performance_contract_errors(
                {"K3_SPEC": "0"},
                {"runner_config": {}, "runner_runtime": {}},
            ),
            [],
        )


class BenchIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temp.name)
        self.runner = self.root / "fake_runner.py"
        self.runner.write_text(textwrap.dedent(FAKE_RUNNER), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def run_bench(self, *extra):
        output = self.root / ("evidence-" + str(len(list(self.root.glob("evidence-*")))))
        argv = [
            "--runner",
            str(self.runner),
            "--python",
            sys.executable,
            "--output-dir",
            str(output),
            "--tokens",
            "4",
            *extra,
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            return bench.main(argv), output

    def test_campaign_persists_raw_and_aggregate_evidence(self):
        code, output = self.run_bench(
            "--configs",
            "",
            "K3_FAKE_VARIANT=same",
            "--names",
            "reference",
            "candidate",
            "--reps",
            "2",
        )
        self.assertEqual(code, 0)
        summary = json.loads((output / "summary.json").read_text())
        self.assertTrue(summary["all_runs_valid"])
        self.assertTrue(summary["all_outputs_exact"])
        self.assertEqual(summary["attempted_runs"], 4)
        self.assertEqual(
            summary["exact_oracle"]["completion_token_ids"], [10, 11, 12, 13]
        )
        self.assertEqual(
            summary["configs"]["candidate"]["metrics"]["steady_tps"]["median"],
            4.0,
        )
        self.assertEqual(len((output / "runs.jsonl").read_text().splitlines()), 4)
        for run_number in range(1, 5):
            matches = list(output.glob(f"run-{run_number:03d}-*"))
            self.assertEqual(len(matches), 1)
            self.assertTrue((matches[0] / "stdout.log").exists())
            self.assertTrue((matches[0] / "stderr.log").exists())
            self.assertTrue((matches[0] / "events.jsonl").exists())
            self.assertTrue((matches[0] / "result.json").exists())

    def test_rotate_order_balances_run_positions_and_keeps_oracle(self):
        code, output = self.run_bench(
            "--configs",
            "",
            "K3_FAKE_VARIANT=same",
            "K3_FAKE_VARIANT=same K3_FAKE_SLOT=2",
            "--names",
            "reference",
            "candidate-a",
            "candidate-b",
            "--reps",
            "3",
            "--order",
            "rotate",
        )
        self.assertEqual(code, 0)
        records = [
            json.loads(line)
            for line in (output / "runs.jsonl").read_text().splitlines()
        ]
        self.assertEqual(
            [record["config_name"] for record in records],
            [
                "reference", "candidate-a", "candidate-b",
                "candidate-a", "candidate-b", "reference",
                "candidate-b", "reference", "candidate-a",
            ],
        )
        self.assertTrue(all(record["valid"] for record in records))
        self.assertTrue(all(record["output_match"] for record in records))
        campaign = json.loads((output / "campaign.json").read_text())
        self.assertEqual(campaign["arguments"]["order"], "rotate")

    @unittest.skipUnless(
        hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"),
        "requires POSIX fadvise",
    )
    def test_file_cache_isolation_runs_before_every_child_and_is_persisted(self):
        cache_dir = self.root / "expert-cache-files"
        cache_dir.mkdir()
        (cache_dir / "expert.bin").write_bytes(b"x" * 4096)
        code, output = self.run_bench(
            "--configs", "", "K3_FAKE_VARIANT=same",
            "--names", "reference", "candidate",
            "--reps", "1",
            "--evict-flat-file-cache-dir", str(cache_dir),
        )
        self.assertEqual(code, 0)
        campaign = json.loads((output / "campaign.json").read_text())
        self.assertEqual(
            campaign["arguments"]["evict_flat_file_cache_dirs"],
            [str(cache_dir)],
        )
        records = [
            json.loads(line)
            for line in (output / "runs.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len(records), 2)
        for record in records:
            reports = record["file_cache_eviction_before"]
            self.assertEqual(len(reports), 1)
            self.assertEqual(reports[0]["files"], 1)
            self.assertEqual(reports[0]["errors"], 0)

    def test_nonzero_runner_is_invalid_and_nonzero(self):
        code, output = self.run_bench(
            "--configs", "K3_FAKE_FAIL=1", "--names", "broken", "--reps", "2"
        )
        self.assertEqual(code, 2)
        summary = json.loads((output / "summary.json").read_text())
        self.assertFalse(summary["all_runs_valid"])
        self.assertTrue(summary["stopped_early"])
        self.assertEqual(summary["attempted_runs"], 1)
        result = json.loads(
            next(output.glob("run-001-*")).joinpath("result.json").read_text()
        )
        self.assertEqual(result["returncode"], 7)
        self.assertIn("runner exited with status 7", result["errors"])
        self.assertIn("intentional failure", result["stderr_tail"])

    def test_chat_no_thinking_is_recorded_and_forwarded(self):
        code, output = self.run_bench(
            "--configs", "", "--names", "chat", "--reps", "1",
            "--chat", "--chat-no-thinking",
        )
        self.assertEqual(code, 0)
        campaign = json.loads((output / "campaign.json").read_text())
        self.assertTrue(campaign["arguments"]["chat"])
        self.assertTrue(campaign["arguments"]["chat_no_thinking"])
        event = json.loads(
            next(output.glob("run-001-*/events.jsonl")).read_text().splitlines()[0]
        )
        self.assertTrue(event["chat"])
        self.assertTrue(event["chat_no_thinking"])

    def test_chat_no_thinking_requires_chat(self):
        with self.assertRaises(SystemExit):
            self.run_bench("--configs", "", "--chat-no-thinking")


if __name__ == "__main__":
    unittest.main()
