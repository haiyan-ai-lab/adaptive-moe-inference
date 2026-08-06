#!/usr/bin/env python3
"""CPU-only tests for QKV row-stacked packed INT8 CUDA benchmark."""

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

import cuda_int8_qkv_grouped_benchmark as benchmark  # noqa: E402


class TestStatistics(unittest.TestCase):
    def test_summary_and_paired_ratio_report_required_statistics(self):
        summary = benchmark.summarize_us([10, 20, 30, 40, 50])
        self.assertEqual(summary["samples"], 5)
        self.assertEqual(summary["median_us"], 30)
        self.assertEqual(summary["p95_us"], 48)
        self.assertEqual(summary["mad_us"], 10)

        paired = benchmark.summarize_pairs(
            [
                {
                    "repetition": 0,
                    "order": "AB",
                    "three_single_us": 30,
                    "row_stacked_grouped_us": 10,
                },
                {
                    "repetition": 1,
                    "order": "BA",
                    "three_single_us": 40,
                    "row_stacked_grouped_us": 20,
                },
            ]
        )
        self.assertEqual(paired["orders"], {"AB": 1, "BA": 1})
        self.assertEqual(
            paired["paired_ratio"]["meaning"],
            "three_single_us / row_stacked_grouped_us",
        )
        self.assertEqual(paired["paired_ratio"]["median"], 2.5)
        self.assertEqual(paired["ratio_of_medians"], 35 / 15)

    def test_statistics_fail_closed(self):
        for samples in ([], [-1], [math.nan], [math.inf]):
            with self.subTest(samples=samples):
                with self.assertRaises(ValueError):
                    benchmark.summarize_us(samples)

        with self.assertRaisesRegex(ValueError, "order mismatch"):
            benchmark.summarize_pairs(
                [{
                    "repetition": 0,
                    "order": "BA",
                    "three_single_us": 10,
                    "row_stacked_grouped_us": 9,
                }]
            )


class TestModelLayout(unittest.TestCase):
    def valid_entries(self):
        return {
            role: {"dtype": "BF16", "shape": [12_288, 7_168]}
            for role in benchmark.QKV_ROLES
        }

    def valid_sizes(self):
        return {
            role: benchmark.QWEIGHT_BYTES for role in benchmark.QKV_ROLES
        }, {
            role: benchmark.SCALE_DISK_BYTES for role in benchmark.QKV_ROLES
        }

    def test_real_k3_qkv_row_stack_contract_and_bytes(self):
        qweight, scales = self.valid_sizes()
        result = benchmark.validate_model_layout(
            self.valid_entries(), qweight, scales
        )
        self.assertEqual(result["projection_shape"], [12_288, 7_168])
        self.assertEqual(result["row_stacked_shape"], [36_864, 7_168])
        self.assertEqual(result["row_stacked_qweight_bytes"], 264_241_152)
        self.assertEqual(result["row_stacked_scale_disk_bytes"], 73_728)
        self.assertEqual(result["row_stacked_scale_runtime_bytes"], 147_456)
        self.assertEqual(result["packed_runtime_bytes"], 264_388_608)
        self.assertEqual(result["dense_fp32_weight_bytes"], 1_056_964_608)
        self.assertEqual(result["single_call_count"], 3)
        self.assertEqual(result["grouped_call_count"], 1)

    def test_layout_mismatch_fails_closed(self):
        qweight, scales = self.valid_sizes()
        bad_entries = self.valid_entries()
        bad_entries["k_proj"] = {"dtype": "BF16", "shape": [1, 7_168]}
        with self.assertRaises(benchmark.BenchmarkError):
            benchmark.validate_model_layout(bad_entries, qweight, scales)

        bad_qweight = dict(qweight)
        bad_qweight["v_proj"] -= 1
        with self.assertRaises(benchmark.BenchmarkError):
            benchmark.validate_model_layout(
                self.valid_entries(), bad_qweight, scales
            )


class FakeRuntime:
    def __init__(self, verification_update=None, provider_update=None,
                 device_update=None, model_update=None):
        self.actions = []
        self.verification_update = verification_update or {}
        expected = benchmark.expected_provider_counters(
            tokens=(1, 2), warmup=2, iterations=4
        )
        self.provider = {
            "module": "cuda_moe",
            "operator": "int8_gemv",
            "schema": "deltafin::k3_cuda_int8_gemv",
            "abi_version": 2,
            "native_enabled": True,
            "native_warps": 1,
            "native_variant": "warp1",
            "native_symbol": "k3_cuda_int8_gemv",
            "native_call_delta": expected["native_call_delta"],
            "native_token_delta": expected["native_token_delta"],
            "native_weight_bytes_delta": expected[
                "native_weight_bytes_delta"
            ],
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
        }
        if provider_update:
            self.provider.update(provider_update)
        self.device = {
            "index": 0,
            "name": "NVIDIA GB10",
            "capability": [12, 1],
            "torch_version": "mock",
            "torch_cuda_version": "mock",
        }
        if device_update:
            self.device.update(device_update)
        projections = []
        for index, role in enumerate(benchmark.QKV_ROLES):
            projections.append({
                "role": role,
                "qweight_file": {
                    "size_bytes": benchmark.QWEIGHT_BYTES,
                    "sha256": f"{index + 1:x}" * 64,
                },
                "scale_file": {
                    "size_bytes": benchmark.SCALE_DISK_BYTES,
                    "sha256": f"{index + 4:x}" * 64,
                },
            })
        self.model = {
            "projection_shape": [12_288, 7_168],
            "row_stacked_shape": [36_864, 7_168],
            "packed_runtime_bytes": 264_388_608,
            "storage_contract": benchmark.expected_qkv_storage_contract(),
            "projections": projections,
            "content_digest_contract": (
                benchmark.build_content_digest_contract(projections)
            ),
        }
        if model_update:
            self.model.update(model_update)

    def prepare(self):
        self.actions.append("prepare")

    def model_metadata(self):
        self.actions.append("model_metadata")
        return dict(self.model)

    def device_metadata(self):
        self.actions.append("device_metadata")
        return dict(self.device)

    def precision_metadata(self):
        self.actions.append("precision_metadata")
        return {
            "qweight": "int8",
            "row_scale_runtime": "float32",
            "activation": "float32",
            "accumulation": "float32",
            "allow_tf32": False,
        }

    def verify(self, tokens):
        self.actions.append(("verify", tokens))
        digest = f"{tokens:x}" * 64
        return {
            "tokens": tokens,
            "all_finite": True,
            "single_repeat_exact": True,
            "grouped_repeat_exact": True,
            "cross_bitwise_exact": True,
            "mismatch_count": 0,
            "elements": tokens * benchmark.STACKED_ROWS,
            "max_abs": 0.0,
            "single_output_sha256": digest,
            "single_repeat_sha256": digest,
            "grouped_output_sha256": digest,
            "grouped_repeat_sha256": digest,
            "grouped_output_views": (
                benchmark.expected_grouped_output_view_contract(tokens)
            ),
            "downstream_role_consumer": {
                "scope": "local-correctness-only",
                "operation": "role-dispatch identity",
                "bitwise_exact": True,
                "roles": [
                    {"role": role, "bitwise_exact": True}
                    for role in benchmark.QKV_ROLES
                ],
            },
            **self.verification_update,
        }

    def warmup(self, tokens, count):
        self.actions.append(("warmup", tokens, count))

    def measure_pairs(self, tokens, count):
        self.actions.append(("measure_pairs", tokens, count))
        return [
            {
                "repetition": repetition,
                "order": "AB" if repetition % 2 == 0 else "BA",
                "three_single_us": 30.0 + tokens + repetition,
                "row_stacked_grouped_us": 20.0 + tokens + repetition,
            }
            for repetition in range(count)
        ]

    def provider_metadata(self):
        self.actions.append("provider_metadata")
        return dict(self.provider)

    def allocator_metadata(self):
        self.actions.append("allocator_metadata")
        return {
            "peak_allocated_bytes": 10,
            "peak_reserved_bytes": 20,
            "cgroup": {
                "memory_swap_max_enforcement": "external",
                "cgroup_v2_path": "/user.slice/mock.service",
                "memory_current": 1_000,
                "memory_peak": 2_000,
                "memory_max": benchmark.REQUIRED_MEMORY_MAX_BYTES,
                "memory_swap_current": 0,
                "memory_swap_peak": 0,
                "memory_swap_max": 0,
            },
        }

    def close(self):
        self.actions.append("close")


class TestCampaignContract(unittest.TestCase):
    def config(self):
        return benchmark.BenchmarkConfig(
            repo_root=Path("/tmp/mock-deltafin"),
            device=0,
            tokens=(1, 2),
            warmup=2,
            iterations=4,
            seed=17,
            expected_cc=(12, 1),
            expected_warps=1,
        )

    def test_cpu_mock_exercises_full_qkv_campaign_contract(self):
        runtime = FakeRuntime()
        result = benchmark.run_campaign(self.config(), runtime)

        self.assertEqual(result["schema"], benchmark.SCHEMA)
        self.assertEqual(result["config"]["tokens"], [1, 2])
        self.assertEqual(
            result["measurement_scope"], "provider-call/kernel-only"
        )
        self.assertEqual(result["device"]["capability"], [12, 1])
        self.assertEqual(result["provider"]["native_warps"], 1)
        self.assertTrue(
            result["provider"]["native_self_test"]["analytical_exact"]
        )
        self.assertEqual(result["provider"]["native_library"]["sha256"], "a" * 64)
        self.assertEqual(len(result["cases"]), 2)
        self.assertTrue(result["resource_contract"]["verified"])
        self.assertEqual(
            result["resource_contract"]["memory_max_bytes"],
            96 * (1 << 30),
        )
        self.assertTrue(result["cases"][0]["verification"]["cross_bitwise_exact"])
        self.assertEqual(result["cases"][0]["timing"]["orders"], {"AB": 2, "BA": 2})
        self.assertEqual(
            result["cases"][0]["timing"]["measurement_scope"],
            "provider-call/kernel-only",
        )
        t2_views = result["cases"][1]["verification"][
            "grouped_output_views"
        ]
        self.assertEqual(t2_views["base_stride"], [36_864, 1])
        self.assertEqual(t2_views["views"][1]["storage_offset"], 12_288)
        self.assertFalse(t2_views["views"][1]["contiguous"])
        self.assertTrue(
            result["cases"][1]["verification"]
            ["downstream_role_consumer"]["bitwise_exact"]
        )
        self.assertEqual(
            runtime.actions,
            [
                "prepare",
                "model_metadata",
                "device_metadata",
                "precision_metadata",
                ("verify", 1),
                ("verify", 2),
                ("warmup", 1, 2),
                ("measure_pairs", 1, 4),
                ("warmup", 2, 2),
                ("measure_pairs", 2, 4),
                "provider_metadata",
                "allocator_metadata",
                "close",
            ],
        )

    def test_oracle_failure_stops_before_warmup_and_always_closes(self):
        runtime = FakeRuntime(
            verification_update={"cross_bitwise_exact": False,
                                 "mismatch_count": 1}
        )
        with self.assertRaises(benchmark.BenchmarkError):
            benchmark.run_campaign(self.config(), runtime)
        self.assertEqual(runtime.actions[-1], "close")
        self.assertFalse(any(
            isinstance(action, tuple) and action[0] == "warmup"
            for action in runtime.actions
        ))

        runtime = FakeRuntime(
            verification_update={"grouped_output_sha256": "f" * 64}
        )
        with self.assertRaisesRegex(
            benchmark.BenchmarkError, "SHA-256 values differ"
        ):
            benchmark.run_campaign(self.config(), runtime)
        self.assertEqual(runtime.actions[-1], "close")

    def test_grouped_output_view_contract_rejects_role_or_stride_drift(self):
        valid = benchmark.expected_grouped_output_view_contract(2)
        benchmark.validate_grouped_output_view_contract(valid, 2)

        bad_role = json.loads(json.dumps(valid))
        bad_role["views"][1]["role"] = "v_proj"
        with self.assertRaises(benchmark.BenchmarkError):
            benchmark.validate_grouped_output_view_contract(bad_role, 2)

        bad_stride = json.loads(json.dumps(valid))
        bad_stride["views"][0]["stride"] = [12_288, 1]
        with self.assertRaises(benchmark.BenchmarkError):
            benchmark.validate_grouped_output_view_contract(bad_stride, 2)

    def test_qkv_storage_identity_contract_is_fail_closed(self):
        valid = benchmark.expected_qkv_storage_contract(
            qweight_storage_data_ptr=101,
            scale_storage_data_ptr=202,
        )
        benchmark.validate_qkv_storage_contract(valid)
        self.assertEqual(valid["role_order"], list(benchmark.QKV_ROLES))
        self.assertEqual(
            valid["views"][2]["qweight_storage_offset"],
            2 * benchmark.QWEIGHT_BYTES,
        )
        self.assertEqual(
            valid["views"][2]["scale_storage_offset"],
            2 * benchmark.PROJECTION_ROWS,
        )

        corruptions = []
        for field, value in (
            ("role", "q_proj"),
            ("qweight_storage_offset", 1),
            ("qweight_stride", [1, benchmark.HIDDEN_COLS]),
            ("qweight_contiguous", False),
            ("qweight_storage_data_ptr", 999),
            ("qweight_shares_base_storage", False),
            ("scale_storage_offset", 1),
            ("scale_storage_data_ptr", 999),
            ("scale_shares_base_storage", False),
        ):
            corrupted = json.loads(json.dumps(valid))
            corrupted["views"][1][field] = value
            corruptions.append(corrupted)
        bad_order = json.loads(json.dumps(valid))
        bad_order["role_order"] = list(reversed(bad_order["role_order"]))
        corruptions.append(bad_order)

        for corrupted in corruptions:
            with self.subTest(corrupted=corrupted):
                with self.assertRaises(benchmark.BenchmarkError):
                    benchmark.validate_qkv_storage_contract(corrupted)

    def test_content_digest_manifest_is_complete_and_fail_closed(self):
        runtime = FakeRuntime()
        contract = runtime.model["content_digest_contract"]
        self.assertEqual(contract["algorithm"], "sha256")
        self.assertEqual(contract["file_count"], 6)
        self.assertTrue(contract["complete"])
        self.assertTrue(benchmark._is_sha256(contract["manifest_sha256"]))

        bad_projections = json.loads(json.dumps(runtime.model["projections"]))
        bad_projections[1]["scale_file"]["sha256"] = "bad"
        bad_runtime = FakeRuntime(model_update={
            "projections": bad_projections,
            "content_digest_contract": contract,
        })
        with self.assertRaises(benchmark.BenchmarkError):
            benchmark.run_campaign(self.config(), bad_runtime)
        self.assertEqual(bad_runtime.actions[-1], "close")
        self.assertNotIn(("verify", 1), bad_runtime.actions)

    def test_cgroup_contract_requires_96g_and_zero_swap(self):
        valid = FakeRuntime().allocator_metadata()["cgroup"]
        result = benchmark.validate_cgroup_contract(valid)
        self.assertTrue(result["verified"])
        self.assertEqual(result["memory_swap_max_bytes"], 0)

        corruptions = (
            {**valid, "memory_max": 95 * (1 << 30)},
            {**valid, "memory_swap_max": "max"},
            {**valid, "memory_swap_current": 1},
            {**valid, "memory_swap_peak": 1},
            {**valid, "memory_current": -1},
            {**valid, "memory_peak": True},
            {**valid, "cgroup_v2_path": None},
        )
        for corrupted in corruptions:
            with self.subTest(corrupted=corrupted):
                with self.assertRaises(benchmark.BenchmarkError):
                    benchmark.validate_cgroup_contract(corrupted)

    def test_wrong_cc_or_native_provider_fails_closed(self):
        valid_self_test = FakeRuntime().provider["native_self_test"]
        cases = (
            FakeRuntime(device_update={"capability": [9, 0]}),
            FakeRuntime(provider_update={"native_enabled": False}),
            FakeRuntime(provider_update={"native_call_delta": 0}),
            FakeRuntime(provider_update={"native_warps": 4}),
            FakeRuntime(provider_update={"native_library": {
                "path": "/tmp/lib.so", "size_bytes": 1, "sha256": "bad"
            }}),
            FakeRuntime(provider_update={"abi_version": 1}),
            FakeRuntime(provider_update={"native_self_test": {
                **valid_self_test, "repeat_exact": False
            }}),
            FakeRuntime(provider_update={"native_self_test": {
                **valid_self_test, "analytical_exact": False
            }}),
            FakeRuntime(provider_update={"native_self_test": {
                **valid_self_test, "max_abs": math.nan
            }}),
            FakeRuntime(provider_update={"native_self_test": {
                **valid_self_test, "symbol": "wrong"
            }}),
            FakeRuntime(provider_update={"native_self_test": {
                **valid_self_test, "variant": "warp4"
            }}),
            FakeRuntime(provider_update={"native_self_test": {
                **valid_self_test, "warps": 4
            }}),
        )
        for runtime in cases:
            with self.subTest(runtime=runtime):
                with self.assertRaises(benchmark.BenchmarkError):
                    benchmark.run_campaign(self.config(), runtime)
                self.assertEqual(runtime.actions[-1], "close")

    def test_config_requires_t1_t2_and_balanced_ab_ba(self):
        base = self.config()
        invalid = (
            {**base.__dict__, "tokens": (1,)},
            {**base.__dict__, "iterations": 3},
            {**base.__dict__, "warmup": 0},
            {**base.__dict__, "expected_warps": 2},
        )
        for values in invalid:
            runtime = FakeRuntime()
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    benchmark.run_campaign(
                        benchmark.BenchmarkConfig(**values), runtime
                    )
                self.assertEqual(runtime.actions, [])

    def test_exact_native_counter_formula(self):
        self.assertEqual(
            benchmark.expected_provider_counters(
                tokens=(1, 2), warmup=2, iterations=4
            ),
            {
                "native_call_delta": 64,
                "native_token_delta": 96,
                "native_weight_bytes_delta": 8_455_716_864,
            },
        )

    def test_real_runtime_provider_metadata_maps_stats_and_library_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "libcudamoe.so"
            library.write_bytes(b"provider")
            config = self.config()
            expected = benchmark.expected_provider_counters(
                tokens=config.tokens,
                warmup=config.warmup,
                iterations=config.iterations,
            )
            after = {
                "int8_gemv_calls": expected["native_call_delta"],
                "int8_gemv_tokens": expected["native_token_delta"],
                "int8_gemv_weight_bytes": expected[
                    "native_weight_bytes_delta"
                ],
                "int8_gemv_enabled": True,
                "int8_gemv_reason": None,
                "int8_gemv_self_test": {"exact": True},
                "int8_gemv_warps": 1,
                "int8_gemv_variant": "warp1",
                "int8_gemv_symbol": "k3_cuda_int8_gemv",
            }

            def int8_gemv(*_args):
                return None

            int8_gemv._packed_q8_schema = (
                "deltafin::k3_cuda_int8_gemv"
            )
            runtime = benchmark.CudaQkvGroupedRuntime(config)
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

            self.assertEqual(provider["native_call_delta"], 64)
            self.assertEqual(provider["native_token_delta"], 96)
            self.assertEqual(
                provider["native_weight_bytes_delta"], 8_455_716_864
            )
            self.assertEqual(provider["native_warps"], 1)
            self.assertTrue(
                benchmark._is_sha256(
                    provider["native_library"]["sha256"]
                )
            )


class TestCliAndEvidence(unittest.TestCase):
    def test_inspect_model_files_validates_real_names_and_sparse_sizes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tensor_dir = root / "k3-resident-int8" / "tensors"
            tensor_dir.mkdir(parents=True)
            entries = {}
            for role in benchmark.QKV_ROLES:
                tensor = f"{benchmark.PREFIX}.{role}.weight"
                entries[tensor] = {
                    "dtype": "BF16",
                    "shape": [benchmark.PROJECTION_ROWS,
                              benchmark.HIDDEN_COLS],
                }
                with (tensor_dir / f"{tensor}.i8").open("wb") as target:
                    target.truncate(benchmark.QWEIGHT_BYTES)
                with (tensor_dir / f"{tensor}.sc").open("wb") as target:
                    target.truncate(benchmark.SCALE_DISK_BYTES)
            meta = root / "k3-meta"
            meta.mkdir()
            (meta / "tensor_inventory_offsets.json").write_text(
                json.dumps(entries), encoding="utf-8"
            )

            result = benchmark.inspect_model_files(root)

            self.assertEqual(result["row_stacked_shape"], [36_864, 7_168])
            self.assertEqual(len(result["projections"]), 3)
            self.assertEqual(
                result["projections"][0]["qweight_file"]["size_bytes"],
                benchmark.QWEIGHT_BYTES,
            )

    def test_native_library_metadata_contains_content_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory) / "libcudamoe.so"
            library.write_bytes(b"native-provider")
            result = benchmark.library_metadata(library)
            self.assertEqual(result["size_bytes"], len(b"native-provider"))
            self.assertEqual(
                result["sha256"],
                "28506deed1de17471f681d6b3986d2eaa6a373536150e08b2fd7c7e819c4e35e",
            )

    def test_parser_builds_cpu_only_config(self):
        args = benchmark.build_parser().parse_args(
            [
                "--root", "/tmp/deltafin",
                "--device", "1",
                "--tokens", "1", "2",
                "--warmup", "2",
                "--iterations", "6",
                "--seed", "9",
                "--require-cc", "12.1",
                "--warps", "4",
            ]
        )
        config = benchmark.config_from_args(args)
        self.assertEqual(config.repo_root, Path("/tmp/deltafin"))
        self.assertEqual(config.tokens, (1, 2))
        self.assertEqual(config.expected_cc, (12, 1))
        self.assertEqual(config.expected_warps, 4)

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
