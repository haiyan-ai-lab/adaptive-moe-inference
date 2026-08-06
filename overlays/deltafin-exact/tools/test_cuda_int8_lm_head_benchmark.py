#!/usr/bin/env python3
"""CPU-only tests for the packed INT8 LM-head CUDA benchmark."""

from __future__ import annotations

import math
import os
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest


TOOLS = os.path.dirname(os.path.abspath(__file__))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import cuda_int8_lm_head_benchmark as benchmark  # noqa: E402


class TestStatistics(unittest.TestCase):
    def test_summary_reports_median_p95_and_mad_in_microseconds(self):
        result = benchmark.summarize_us([10, 20, 30, 40, 50])
        self.assertEqual(result["samples"], 5)
        self.assertEqual(result["median_us"], 30)
        self.assertEqual(result["p95_us"], 48)
        self.assertEqual(result["mad_us"], 10)
        self.assertEqual(result["min_us"], 10)
        self.assertEqual(result["max_us"], 50)
        self.assertEqual(result["mean_us"], 30)

    def test_invalid_samples_fail_closed(self):
        for samples in ([], [-1], [math.nan], [math.inf]):
            with self.subTest(samples=samples):
                with self.assertRaises(ValueError):
                    benchmark.summarize_us(samples)


class TestModelLayout(unittest.TestCase):
    def test_real_k3_layout_contract(self):
        result = benchmark.validate_model_layout(
            {"dtype": "BF16", "shape": [163_840, 7_168]},
            qweight_bytes=1_174_405_120,
            scale_bytes=327_680,
        )
        self.assertEqual(result["shape"], [163_840, 7_168])
        self.assertEqual(result["packed_dtype"], "int8")
        self.assertEqual(result["scale_disk_dtype"], "float16")
        self.assertEqual(result["dense_fp32_bytes"], 4_697_620_480)
        self.assertEqual(result["packed_runtime_bytes"], 1_175_060_480)
        self.assertEqual(result["dense_fp32_bytes_saved"], 3_522_560_000)

    def test_wrong_inventory_or_file_sizes_fail_closed(self):
        valid = {"dtype": "BF16", "shape": [163_840, 7_168]}
        cases = (
            ({**valid, "dtype": "F16"}, 1_174_405_120, 327_680),
            ({**valid, "shape": [1, 7_168]}, 1_174_405_120, 327_680),
            (valid, 1_174_405_119, 327_680),
            (valid, 1_174_405_120, 327_679),
        )
        for entry, qweight_bytes, scale_bytes in cases:
            with self.subTest(entry=entry, qweight_bytes=qweight_bytes):
                with self.assertRaises(benchmark.BenchmarkError):
                    benchmark.validate_model_layout(
                        entry,
                        qweight_bytes=qweight_bytes,
                        scale_bytes=scale_bytes,
                    )


class FakeRuntime:
    def __init__(self, verification=None, provider=None):
        self.actions = []
        self._verification = verification or {
            "all_finite": True,
            "repeat_exact": True,
            "argmax_match": True,
            "direct_argmax": 7,
            "reference_argmax": 7,
            "max_abs": 0.00003,
            "chunked_dense_cuda_event_us": 1200.0,
        }
        self._provider = provider or {
            "module": "cuda_moe",
            "operator": "int8_gemv",
            "schema": "deltafin::k3_cuda_int8_gemv",
            "native_enabled": True,
            "native_warps": 4,
            "native_variant": "warp4",
            "native_symbol": "k3_cuda_int8_gemv_warp4",
            "native_call_delta": 10,
            "native_token_delta": 10,
            "native_weight_bytes_delta": (
                10 * benchmark.LM_HEAD_QWEIGHT_BYTES
            ),
        }

    def prepare(self):
        self.actions.append("prepare")

    def model_metadata(self):
        self.actions.append("model_metadata")
        return {"tensor": benchmark.LM_HEAD_TENSOR, "shape": [10, 4]}

    def device_metadata(self):
        self.actions.append("device_metadata")
        return {"name": "mock-gb10", "index": 0}

    def precision_metadata(self):
        self.actions.append("precision_metadata")
        return {"accumulation": "float32", "allow_tf32": False}

    def verify(self):
        self.actions.append("verify")
        return dict(self._verification)

    def warmup(self, count):
        self.actions.append(("warmup", count))

    def measure(self, count):
        self.actions.append(("measure", count))
        return [100.0 + index for index in range(count)]

    def provider_metadata(self):
        self.actions.append("provider_metadata")
        return dict(self._provider)

    def allocator_metadata(self):
        self.actions.append("allocator_metadata")
        return {"peak_allocated_bytes": 1234, "peak_reserved_bytes": 2345}

    def close(self):
        self.actions.append("close")


class TestCampaignContract(unittest.TestCase):
    def config(self):
        return benchmark.BenchmarkConfig(
            repo_root=Path("/tmp/mock-deltafin"),
            device=0,
            warmup=3,
            iterations=5,
            dense_chunk_rows=2,
            seed=17,
        )

    def test_cpu_mock_exercises_reproducible_campaign_contract(self):
        runtime = FakeRuntime()
        result = benchmark.run_campaign(self.config(), runtime)

        self.assertEqual(result["schema"], benchmark.SCHEMA)
        self.assertEqual(result["config"]["warmup"], 3)
        self.assertEqual(result["config"]["iterations"], 5)
        self.assertEqual(result["model"]["tensor"], benchmark.LM_HEAD_TENSOR)
        self.assertTrue(result["verification"]["repeat_exact"])
        self.assertEqual(result["timing"]["cuda_event_us"]["samples"], 5)
        self.assertEqual(result["provider"]["native_call_delta"], 10)
        self.assertEqual(result["provider"]["native_warps"], 4)
        self.assertEqual(result["provider"]["native_variant"], "warp4")
        self.assertEqual(
            result["provider"]["native_symbol"],
            "k3_cuda_int8_gemv_warp4",
        )
        self.assertEqual(result["allocator"]["peak_allocated_bytes"], 1234)
        self.assertEqual(
            runtime.actions,
            [
                "prepare",
                "model_metadata",
                "device_metadata",
                "precision_metadata",
                "verify",
                ("warmup", 3),
                ("measure", 5),
                "provider_metadata",
                "allocator_metadata",
                "close",
            ],
        )

    def test_correctness_failures_stop_before_warmup_and_always_close(self):
        cases = {
            "all_finite": {"all_finite": False},
            "repeat_exact": {"repeat_exact": False},
            "argmax_match": {"argmax_match": False},
            "max_abs": {"max_abs": math.nan},
            "max_abs_limit": {
                "max_abs": benchmark.MAX_REFERENCE_ABS_ERROR * 2
            },
        }
        baseline = FakeRuntime()._verification
        for name, update in cases.items():
            with self.subTest(name=name):
                runtime = FakeRuntime(verification={**baseline, **update})
                with self.assertRaises(benchmark.BenchmarkError):
                    benchmark.run_campaign(self.config(), runtime)
                self.assertEqual(runtime.actions[-1], "close")
                self.assertNotIn(("warmup", 3), runtime.actions)

    def test_dense_reference_chunk_is_bounded(self):
        config = self.config()
        oversized = benchmark.BenchmarkConfig(
            **{
                **config.__dict__,
                "dense_chunk_rows": benchmark.MAX_DENSE_CHUNK_ROWS + 1,
            }
        )
        runtime = FakeRuntime()
        with self.assertRaisesRegex(ValueError, "between 1"):
            benchmark.run_campaign(oversized, runtime)
        self.assertEqual(runtime.actions, [])

    def test_wrong_or_silent_native_provider_fails_closed(self):
        providers = (
            {**FakeRuntime()._provider, "schema": "fallback"},
            {**FakeRuntime()._provider, "native_enabled": False},
            {**FakeRuntime()._provider, "native_call_delta": 0},
            {**FakeRuntime()._provider, "native_weight_bytes_delta": 1},
            {**FakeRuntime()._provider, "native_warps": None},
            {**FakeRuntime()._provider, "native_variant": "warp8"},
            {
                **FakeRuntime()._provider,
                "native_symbol": "k3_cuda_int8_gemv",
            },
        )
        for provider in providers:
            with self.subTest(provider=provider):
                runtime = FakeRuntime(provider=provider)
                with self.assertRaises(benchmark.BenchmarkError):
                    benchmark.run_campaign(self.config(), runtime)
                self.assertEqual(runtime.actions[-1], "close")

    def test_real_provider_metadata_maps_selected_kernel_stats(self):
        config = self.config()
        runtime = benchmark.CudaLmHeadRuntime(config)

        def int8_gemv(*_args):
            return None

        int8_gemv._packed_q8_schema = "deltafin::k3_cuda_int8_gemv"
        after = {
            "int8_gemv_calls": 10,
            "int8_gemv_tokens": 10,
            "int8_gemv_weight_bytes": (
                10 * benchmark.LM_HEAD_QWEIGHT_BYTES
            ),
            "int8_gemv_enabled": True,
            "int8_gemv_reason": None,
            "int8_gemv_self_test": {"exact": True},
            "int8_gemv_warps": 8,
            "int8_gemv_variant": "warp8",
            "int8_gemv_symbol": "k3_cuda_int8_gemv_warp8",
        }
        runtime.cuda_moe = SimpleNamespace(
            stats=lambda _device: dict(after),
            int8_gemv=int8_gemv,
            ABI_VERSION=2,
            _LIBRARY_PATH="/tmp/libcudamoe.so",
        )
        runtime.device = "cuda:0"
        runtime._stats_before = {
            **after,
            "int8_gemv_calls": 0,
            "int8_gemv_tokens": 0,
            "int8_gemv_weight_bytes": 0,
        }

        provider = runtime.provider_metadata()

        self.assertEqual(provider["native_warps"], 8)
        self.assertEqual(provider["native_variant"], "warp8")
        self.assertEqual(
            provider["native_symbol"], "k3_cuda_int8_gemv_warp8"
        )
        self.assertEqual(provider["stats_after"]["int8_gemv_warps"], 8)


class TestCliAndEvidence(unittest.TestCase):
    def test_parser_builds_cpu_only_config(self):
        args = benchmark.build_parser().parse_args(
            [
                "--root",
                "/tmp/deltafin",
                "--device",
                "1",
                "--warmup",
                "2",
                "--iterations",
                "7",
                "--dense-chunk-rows",
                "256",
                "--seed",
                "9",
            ]
        )
        config = benchmark.config_from_args(args)
        self.assertEqual(config.repo_root, Path("/tmp/deltafin"))
        self.assertEqual(config.device, 1)
        self.assertEqual(config.warmup, 2)
        self.assertEqual(config.iterations, 7)
        self.assertEqual(config.dense_chunk_rows, 256)
        self.assertEqual(config.seed, 9)

    def test_json_evidence_is_newline_terminated_and_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            benchmark.write_json_new(path, {"schema": benchmark.SCHEMA})
            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8"))["schema"],
                benchmark.SCHEMA,
            )
            self.assertTrue(path.read_bytes().endswith(b"\n"))
            with self.assertRaises(FileExistsError):
                benchmark.write_json_new(path, {"schema": "replacement"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
