#!/usr/bin/env python3
"""CPU-only contracts for shared-expert packed INT8 CUDA benchmark."""

from __future__ import annotations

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

import cuda_int8_shared_expert_benchmark as benchmark  # noqa: E402


class TestSharedExpertLayout(unittest.TestCase):
    def test_real_k3_shared_expert_shapes_and_bytes(self):
        entries = {
            "gate_proj": {"dtype": "BF16", "shape": [6_144, 7_168]},
            "up_proj": {"dtype": "BF16", "shape": [6_144, 7_168]},
            "down_proj": {"dtype": "BF16", "shape": [7_168, 6_144]},
        }
        qweight_bytes = {
            role: rows * cols
            for role, (rows, cols) in benchmark.ROLE_SHAPES.items()
        }
        scale_bytes = {
            role: rows * 2
            for role, (rows, _cols) in benchmark.ROLE_SHAPES.items()
        }

        result = benchmark.validate_model_layout(
            entries, qweight_bytes, scale_bytes
        )

        self.assertEqual(result["role_order"], list(benchmark.ROLES))
        self.assertEqual(result["projection_count_per_layer"], 3)
        self.assertEqual(result["projection_count_per_token"], 276)
        self.assertEqual(result["packed_qweight_bytes_per_layer"], 132_120_576)
        self.assertEqual(result["packed_runtime_bytes_per_layer"], 132_198_400)
        self.assertEqual(result["packed_runtime_bytes_per_token"], 12_162_252_800)
        self.assertEqual(result["dense_fp32_bytes_per_token"], 48_620_371_968)

    def test_inspect_model_files_uses_real_shared_expert_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tensor_dir = root / "k3-resident-int8" / "tensors"
            tensor_dir.mkdir(parents=True)
            inventory = {}
            for role, (rows, cols) in benchmark.ROLE_SHAPES.items():
                tensor = f"{benchmark.PREFIX}.{role}.weight"
                inventory[tensor] = {
                    "dtype": "BF16",
                    "shape": [rows, cols],
                }
                with (tensor_dir / f"{tensor}.i8").open("wb") as target:
                    target.truncate(rows * cols)
                with (tensor_dir / f"{tensor}.sc").open("wb") as target:
                    target.truncate(rows * 2)
            meta = root / "k3-meta"
            meta.mkdir()
            (meta / "tensor_inventory_offsets.json").write_text(
                json.dumps(inventory), encoding="utf-8"
            )

            result = benchmark.inspect_model_files(root)

        self.assertEqual(len(result["projections"]), 3)
        self.assertEqual(result["projections"][2]["role"], "down_proj")
        self.assertEqual(
            result["projections"][2]["shape"], [7_168, 6_144]
        )
        self.assertEqual(
            result["projections"][2]["qweight_file"]["size_bytes"],
            44_040_192,
        )


class FakeRuntime:
    def __init__(self):
        self.actions = []

    def prepare(self):
        self.actions.append("prepare")

    def model_metadata(self):
        self.actions.append("model_metadata")
        return {
            "role_order": list(benchmark.ROLES),
            "projection_count_per_token": 276,
            "content_digest_contract": {
                "algorithm": "sha256",
                "complete": True,
                "file_count": 6,
                "manifest_sha256": "b" * 64,
            },
        }

    def device_metadata(self):
        self.actions.append("device_metadata")
        return {"capability": [12, 1], "name": "NVIDIA GB10"}

    def precision_metadata(self):
        self.actions.append("precision_metadata")
        return {
            "qweight": "int8",
            "row_scale_runtime": "float32",
            "activation": "float32",
            "output": "float32",
            "accumulation": "float32",
            "allow_tf32": False,
        }

    def verify(self, role, tokens):
        self.actions.append(("verify", role, tokens))
        direct = f"{tokens:x}" * 64
        baseline = "f" * 64
        return {
            "role": role,
            "tokens": tokens,
            "all_finite": True,
            "native_repeat_bitwise_exact": True,
            "baseline_repeat_bitwise_exact": True,
            "cross_bitwise_exact": False,
            "mismatch_count": 1,
            "elements": tokens * benchmark.ROLE_SHAPES[role][0],
            "max_abs": 0.25,
            "mean_abs": 0.01,
            "native_output_sha256": direct,
            "native_repeat_sha256": direct,
            "baseline_output_sha256": baseline,
            "baseline_repeat_sha256": baseline,
        }

    def warmup(self, role, tokens, count):
        self.actions.append(("warmup", role, tokens, count))

    def measure_pairs(self, role, tokens, count):
        self.actions.append(("measure_pairs", role, tokens, count))
        return [
            {
                "repetition": repetition,
                "order": "AB" if repetition % 2 == 0 else "BA",
                "dequant_dense_us": 100.0 + 10.0 * repetition,
                "native_packed_us": 10.0 + repetition,
            }
            for repetition in range(count)
        ]

    def provider_metadata(self):
        self.actions.append("provider_metadata")
        return benchmark.expected_provider_counters(
            tokens=(1, 2), warmup=2, iterations=4
        ) | {
            "module": "cuda_moe",
            "operator": "int8_gemv",
            "schema": "deltafin::k3_cuda_int8_gemv",
            "abi_version": 2,
            "native_enabled": True,
            "native_warps": 1,
            "native_variant": "warp1",
            "native_symbol": "k3_cuda_int8_gemv",
            "native_library": {
                "path": "/tmp/libcudamoe.so",
                "size_bytes": 123,
                "sha256": "a" * 64,
            },
            "native_self_test": {
                "device": 0,
                "symbol": "k3_cuda_int8_gemv",
                "variant": "warp1",
                "warps": 1,
                "repeat_exact": True,
                "analytical_exact": True,
                "max_abs": 0.0,
                "tokens": 2,
            },
            "provider_mode": "fail-closed-native-only",
            "fallback_calls": 0,
        }

    def allocator_metadata(self):
        self.actions.append("allocator_metadata")
        return {
            "peak_allocated_bytes": 123,
            "peak_reserved_bytes": 456,
            "cgroup": {
                "memory_swap_max_enforcement": "external",
                "cgroup_v2_path": "/user.slice/mock.service",
                "memory_current": 1,
                "memory_peak": 2,
                "memory_max": 96 * (1 << 30),
                "memory_swap_current": 0,
                "memory_swap_peak": 0,
                "memory_swap_max": 0,
            },
        }

    def close(self):
        self.actions.append("close")


class TestCampaignContract(unittest.TestCase):
    def test_cpu_fake_runs_six_real_shape_ab_ba_cases(self):
        config = benchmark.BenchmarkConfig(
            repo_root=Path("/tmp/deltafin"),
            tokens=(1, 2),
            warmup=2,
            iterations=4,
        )
        runtime = FakeRuntime()

        result = benchmark.run_campaign(config, runtime)

        self.assertEqual(result["schema"], benchmark.SCHEMA)
        self.assertEqual(len(result["cases"]), 6)
        self.assertEqual(result["cases"][0]["role"], "gate_proj")
        self.assertEqual(result["cases"][0]["tokens"], 1)
        self.assertEqual(
            result["cases"][0]["timing"]["paired_speedup"]["median"],
            100.0 / 10.0,
        )
        self.assertFalse(
            result["cases"][0]["verification"]["cross_bitwise_exact"]
        )
        self.assertEqual(
            result["measurement_contract"]["performance_claim_scope"],
            "local microbenchmark only",
        )
        self.assertIn(
            "full-model I/O, routing, activation and orchestration",
            result["measurement_contract"]["excludes"],
        )
        self.assertEqual(runtime.actions[-1], "close")

    def test_incomplete_checkpoint_digest_contract_fails_before_measurement(self):
        config = benchmark.BenchmarkConfig(
            repo_root=Path("/tmp/deltafin"), warmup=2, iterations=4
        )

        class IncompleteDigest(FakeRuntime):
            def model_metadata(self):
                model = super().model_metadata()
                model["content_digest_contract"]["complete"] = False
                return model

        runtime = IncompleteDigest()
        with self.assertRaises(benchmark.BenchmarkError):
            benchmark.run_campaign(config, runtime)
        self.assertEqual(runtime.actions[-1], "close")
        self.assertNotIn(("verify", "gate_proj", 1), runtime.actions)

    def test_cross_bitwise_evidence_must_be_internally_consistent(self):
        config = benchmark.BenchmarkConfig(
            repo_root=Path("/tmp/deltafin"), warmup=2, iterations=4
        )

        class InconsistentCrossEvidence(FakeRuntime):
            def verify(self, role, tokens):
                verification = super().verify(role, tokens)
                verification["cross_bitwise_exact"] = True
                return verification

        runtime = InconsistentCrossEvidence()
        with self.assertRaises(benchmark.BenchmarkError):
            benchmark.run_campaign(config, runtime)
        self.assertEqual(runtime.actions[-1], "close")


class TestCliAndEvidence(unittest.TestCase):
    def test_cpu_only_parser_and_new_json_csv_outputs(self):
        args = benchmark.build_parser().parse_args(
            [
                "--root", "/tmp/deltafin",
                "--tokens", "1", "2",
                "--warmup", "2",
                "--iterations", "4",
                "--warps", "1",
            ]
        )
        config = benchmark.config_from_args(args)
        self.assertEqual(config.repo_root, Path("/tmp/deltafin"))
        self.assertEqual(config.tokens, (1, 2))
        self.assertEqual(config.expected_cc, (12, 1))

        result = benchmark.run_campaign(config, FakeRuntime())
        with tempfile.TemporaryDirectory() as directory:
            json_path = Path(directory) / "result.json"
            csv_path = Path(directory) / "samples.csv"
            benchmark.write_json_new(json_path, result)
            benchmark.write_samples_csv_new(csv_path, result)
            self.assertEqual(
                json.loads(json_path.read_text(encoding="utf-8"))["schema"],
                benchmark.SCHEMA,
            )
            rows = csv_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(rows), 1 + 6 * 4)
            self.assertIn("dequant_dense_us", rows[0])
            with self.assertRaises(FileExistsError):
                benchmark.write_json_new(json_path, result)
            with self.assertRaises(FileExistsError):
                benchmark.write_samples_csv_new(csv_path, result)

    def test_wrong_native_provider_or_swap_fails_closed(self):
        config = benchmark.BenchmarkConfig(
            repo_root=Path("/tmp/deltafin"), warmup=2, iterations=4
        )

        class BadProvider(FakeRuntime):
            def provider_metadata(self):
                return {**super().provider_metadata(), "fallback_calls": 1}

        with self.assertRaises(benchmark.BenchmarkError):
            benchmark.run_campaign(config, BadProvider())

        class BadSwap(FakeRuntime):
            def allocator_metadata(self):
                value = super().allocator_metadata()
                value["cgroup"]["memory_swap_peak"] = 1
                return value

        runtime = BadSwap()
        with self.assertRaises(benchmark.BenchmarkError):
            benchmark.run_campaign(config, runtime)
        self.assertEqual(runtime.actions[-1], "close")

    def test_real_runtime_provider_metadata_is_native_fail_closed(self):
        config = benchmark.BenchmarkConfig(
            repo_root=Path("/tmp/deltafin"), warmup=2, iterations=4
        )
        expected = benchmark.expected_provider_counters(
            tokens=config.tokens,
            warmup=config.warmup,
            iterations=config.iterations,
        )
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "libcudamoe.so"
            library.write_bytes(b"native")
            after = {
                "int8_gemv_calls": expected["native_call_delta"],
                "int8_gemv_tokens": expected["native_token_delta"],
                "int8_gemv_weight_bytes": expected[
                    "native_weight_bytes_delta"
                ],
                "int8_gemv_enabled": True,
                "int8_gemv_reason": None,
                "int8_gemv_warps": 1,
                "int8_gemv_variant": "warp1",
                "int8_gemv_symbol": "k3_cuda_int8_gemv",
                "int8_gemv_self_test": FakeRuntime().provider_metadata()[
                    "native_self_test"
                ],
            }

            def int8_gemv(*_args):
                return None

            int8_gemv._packed_q8_schema = "deltafin::k3_cuda_int8_gemv"
            runtime = benchmark.CudaSharedExpertRuntime(config)
            runtime.cuda_moe = SimpleNamespace(
                stats=lambda _device: dict(after),
                int8_gemv=int8_gemv,
                ABI_VERSION=2,
                _LIBRARY_PATH=str(library),
            )
            runtime.device = "cuda:0"
            runtime._stats_before = {
                **after,
                "int8_gemv_calls": 0,
                "int8_gemv_tokens": 0,
                "int8_gemv_weight_bytes": 0,
            }

            provider = runtime.provider_metadata()

        self.assertEqual(provider["native_call_delta"], 48)
        self.assertEqual(provider["native_token_delta"], 72)
        self.assertEqual(provider["fallback_calls"], 0)
        self.assertEqual(provider["provider_mode"], "fail-closed-native-only")
        self.assertTrue(benchmark._is_sha256(provider["native_library"]["sha256"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
