#!/usr/bin/env python3
"""Tests for tools/cuda_moe.py and Deltafin's stateless CUDA source.

The portable cases do not compile, load, or execute native code. A Linux host
with a locally built Deltafin CUDA artifact additionally runs generated,
weight-free end-to-end bridge cases; no downloaded model or third-party native
submission is involved.
"""
from __future__ import annotations

import ctypes
import contextlib
import inspect
import math
import os
import sys
import unittest
from unittest import mock

import numpy as np
import torch

TOOLS = os.path.dirname(os.path.abspath(__file__))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import cuda_moe  # noqa: E402


VISIBLE_CUDA = sys.platform.startswith("linux") and torch.cuda.is_available()
REAL_CUDA = VISIBLE_CUDA and os.path.isfile(cuda_moe._LIBRARY_PATH)


def key(model, device, layer, expert):
    return cuda_moe._cache_key(model, device, layer, expert)


class TestLayerStratifiedCache(unittest.TestCase):
    def test_complete_identity_prevents_cross_layer_model_device_alias(self):
        cache = cuda_moe._LayerStratifiedCache(32, layer_strata=2)
        identities = (
            key("model-a", 0, 0, 7),
            key("model-a", 0, 1, 7),
            key("model-b", 0, 0, 7),
            key("model-a", 1, 0, 7),
        )
        for index, identity in enumerate(identities):
            admitted, evicted = cache.put(identity, f"value-{index}")
            self.assertTrue(admitted)
            self.assertIsNone(evicted)
        for index, identity in enumerate(identities):
            self.assertEqual(cache.peek(identity), f"value-{index}")

    def test_eviction_is_confined_to_the_same_layer_stratum(self):
        cache = cuda_moe._LayerStratifiedCache(4, layer_strata=2)
        layer_one = key("m", 0, 1, 9)
        cache.put(layer_one, "keep")
        cache.put(key("m", 0, 0, 1), "old")
        cache.put(key("m", 0, 0, 2), "new")
        admitted, evicted = cache.put(key("m", 0, 0, 3), "newest")
        self.assertTrue(admitted)
        self.assertEqual(evicted, "old")
        self.assertEqual(cache.peek(layer_one), "keep")
        self.assertIsNone(cache.peek(key("m", 0, 0, 1)))

    def test_sub_layer_count_capacity_admits_stable_subset(self):
        cache = cuda_moe._LayerStratifiedCache(3, layer_strata=8)
        admitted_layers = [
            layer for layer in range(8) if cache.quota(layer) == 1
        ]
        self.assertEqual(admitted_layers, [0, 1, 2])
        for layer in range(8):
            cache.put(key("m", 0, layer, 1), f"L{layer}")
        self.assertEqual(len(cache), 3)
        before = dict(cache.layer_counts())
        for _ in range(4):
            for layer in range(3, 8):
                admitted, _ = cache.put(
                    key("m", 0, layer, 2), f"later-L{layer}"
                )
                self.assertFalse(admitted)
        self.assertEqual(cache.layer_counts(), before)
        for layer in admitted_layers:
            self.assertEqual(cache.peek(key("m", 0, layer, 1)), f"L{layer}")

    def test_default_remainder_is_spread_and_exact(self):
        cache = cuda_moe._LayerStratifiedCache(17)
        admitted = [
            layer
            for layer in range(cuda_moe.DEFAULT_LAYER_STRATA)
            if cache.quota(layer)
        ]
        self.assertEqual(len(admitted), 17)
        self.assertGreater(max(admitted) - min(admitted), 50)
        self.assertEqual(
            sum(
                cache.quota(layer)
                for layer in range(cuda_moe.DEFAULT_LAYER_STRATA)
            ),
            17,
        )

    def test_zero_capacity_is_valid(self):
        cache = cuda_moe._LayerStratifiedCache(0)
        admitted, evicted = cache.put(key("m", 0, 3, 4), object())
        self.assertFalse(admitted)
        self.assertIsNone(evicted)
        self.assertEqual(len(cache), 0)

    def test_layer_tinylfu_rejects_cold_candidate_for_hot_victim(self):
        cache = cuda_moe._LayerStratifiedCache(
            1, layer_strata=1, policy="layer_tinylfu"
        )
        hot = key("m", 0, 0, 7)
        cold = key("m", 0, 0, 8)
        self.assertIsNone(cache.get(hot))
        cache.put(hot, "hot")
        for _ in range(3):
            self.assertEqual(cache.get(hot), "hot")
        self.assertIsNone(cache.get(cold))
        admitted, evicted = cache.put(cold, "cold")
        self.assertFalse(admitted)
        self.assertIsNone(evicted)
        self.assertEqual(cache.peek(hot), "hot")
        self.assertIsNone(cache.peek(cold))
        self.assertEqual(cache.rejections, 1)

    def test_layer_tinylfu_admits_candidate_after_higher_frequency(self):
        cache = cuda_moe._LayerStratifiedCache(
            1, layer_strata=1, policy="layer_tinylfu"
        )
        old = key("m", 0, 0, 7)
        candidate = key("m", 0, 0, 8)
        cache.get(old)
        cache.put(old, "old")
        cache.get(candidate)
        cache.get(candidate)
        admitted, evicted = cache.put(candidate, "candidate")
        self.assertTrue(admitted)
        self.assertEqual(evicted, "old")
        self.assertEqual(cache.peek(candidate), "candidate")


class TestBudgetAndValidation(unittest.TestCase):
    def test_cache_policy_is_strict_and_defaults_to_layer_lru(self):
        self.assertEqual(cuda_moe._parse_cache_policy(None), "layer_lru")
        self.assertEqual(
            cuda_moe._parse_cache_policy("layer_tinylfu"),
            "layer_tinylfu",
        )
        with self.assertRaisesRegex(ValueError, "K3_CUDA_CACHE_POLICY"):
            cuda_moe._parse_cache_policy("global_tinylfu")

    def test_t1_fast_mode_is_strict_and_defaults_on(self):
        self.assertTrue(cuda_moe._parse_t1_fast(None))
        self.assertTrue(cuda_moe._parse_t1_fast("1"))
        self.assertFalse(cuda_moe._parse_t1_fast("0"))
        for value in ("", "true", "on", "2"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError, "K3_CUDA_T1_FAST must be 0 or 1"
                ):
                    cuda_moe._parse_t1_fast(value)

    def test_t1_scratch_mode_is_strict_and_defaults_off(self):
        self.assertFalse(cuda_moe._parse_t1_scratch(None))
        self.assertFalse(cuda_moe._parse_t1_scratch("0"))
        self.assertTrue(cuda_moe._parse_t1_scratch("1"))
        for value in ("", "true", "on", "2"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError, "K3_CUDA_T1_SCRATCH must be 0 or 1"
                ):
                    cuda_moe._parse_t1_scratch(value)

    def test_t1_record_once_mode_is_strict_and_defaults_off(self):
        self.assertFalse(cuda_moe._parse_t1_record_once(None))
        self.assertFalse(cuda_moe._parse_t1_record_once("0"))
        self.assertTrue(cuda_moe._parse_t1_record_once("1"))
        for value in ("", "true", "on", "2"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError, "K3_CUDA_T1_RECORD_ONCE must be 0 or 1"
                ):
                    cuda_moe._parse_t1_record_once(value)

    def test_t1_record_once_stats_expose_flag_and_success_counter(self):
        state = cuda_moe._DeviceState(0, layer_strata=2)
        state.t1_record_once_calls = 7
        with (
            mock.patch.object(
                cuda_moe,
                "_canonical_cuda_device",
                return_value=("cuda:0", 0),
            ),
            mock.patch.object(cuda_moe, "_state_for", return_value=state),
            mock.patch.object(cuda_moe, "T1_RECORD_ONCE", True),
        ):
            result = cuda_moe.stats("cuda:0")
        self.assertIs(result["t1_record_once_enabled"], True)
        self.assertEqual(result["t1_record_once_calls"], 7)

    def test_cache_trim_mode_is_strict_and_defaults_off(self):
        self.assertFalse(cuda_moe._parse_cache_trim(None))
        self.assertFalse(cuda_moe._parse_cache_trim("0"))
        self.assertTrue(cuda_moe._parse_cache_trim("1"))
        for value in ("", "true", "on", "2"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError, "K3_CUDA_CACHE_TRIM must be 0 or 1"
                ):
                    cuda_moe._parse_cache_trim(value)

    def test_upload_profile_mode_is_strict_and_defaults_off(self):
        self.assertFalse(cuda_moe._parse_upload_profile(None))
        self.assertFalse(cuda_moe._parse_upload_profile("0"))
        self.assertTrue(cuda_moe._parse_upload_profile("1"))
        for value in ("", "true", "on", "2"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError, "K3_CUDA_UPLOAD_PROFILE must be 0 or 1"
                ):
                    cuda_moe._parse_upload_profile(value)

    def test_stage_slots_are_strict_and_default_to_one(self):
        self.assertEqual(cuda_moe._parse_stage_slots(None), 1)
        self.assertEqual(cuda_moe._parse_stage_slots("1"), 1)
        self.assertEqual(cuda_moe._parse_stage_slots("2"), 2)
        for value in ("", "0", "3", "auto"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError, "K3_CUDA_STAGE_SLOTS must be 1 or 2"
                ):
                    cuda_moe._parse_stage_slots(value)

    def test_upload_stream_mode_is_strict_and_defaults_off(self):
        self.assertFalse(cuda_moe._parse_upload_stream(None))
        self.assertFalse(cuda_moe._parse_upload_stream("0"))
        self.assertTrue(cuda_moe._parse_upload_stream("1"))
        for value in ("", "false", "on", "2"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError, "K3_CUDA_UPLOAD_STREAM must be 0 or 1"
                ):
                    cuda_moe._parse_upload_stream(value)

    def test_uma_direct_view_and_slot_contract_are_strict(self):
        self.assertFalse(cuda_moe._parse_uma_direct_view(None))
        self.assertFalse(cuda_moe._parse_uma_direct_view("0"))
        self.assertTrue(cuda_moe._parse_uma_direct_view("1"))
        for value in ("", "true", "on", "2"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError, "K3_CUDA_UMA_DIRECT_VIEW must be 0 or 1"
                ):
                    cuda_moe._parse_uma_direct_view(value)
        self.assertEqual(cuda_moe._parse_uma_slots(None), 16)
        self.assertEqual(cuda_moe._parse_uma_slots("1"), 1)
        self.assertEqual(cuda_moe._parse_uma_slots("32"), 32)
        for value in ("", "0", "33", "auto"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError, "K3_CUDA_UMA_SLOTS must"
                ):
                    cuda_moe._parse_uma_slots(value)

    def test_uma_mapped_upload_is_transient_and_records_no_h2d(self):
        class Stage:
            pointer = object()

            def __init__(self):
                self.parts = []

            def prepare(self, parts):
                self.parts.append(parts)
                return self.pointer

        state = cuda_moe._DeviceState(0, layer_strata=2)
        stage = Stage()
        parts = [(0, 1, object())]
        with (
            mock.patch.object(
                cuda_moe, "_validated_raw_parts", return_value=parts
            ),
            mock.patch.object(
                cuda_moe, "_next_uma_stage", return_value=stage
            ),
        ):
            resident, selected = cuda_moe._upload_uma_mapped_expert(
                state, object()
            )
        self.assertIs(selected, stage)
        self.assertIs(resident.tensor, stage.pointer)
        self.assertIsNone(resident.ready_event)
        self.assertEqual(stage.parts, [parts])
        self.assertEqual(state.uma_direct_calls, 1)
        self.assertEqual(state.uma_direct_bytes, cuda_moe.EXPERT_SPAN)
        self.assertEqual(state.uma_direct_h2d_bytes, 0)

    def test_int8_gemv_warps_are_strict_and_default_to_reference(self):
        self.assertEqual(cuda_moe._parse_int8_gemv_warps(None), 1)
        for value, expected in (("1", 1), ("4", 4), ("8", 8)):
            with self.subTest(value=value):
                self.assertEqual(
                    cuda_moe._parse_int8_gemv_warps(value), expected
                )
        for value in ("", "0", "2", "16", "auto", "true"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError,
                    "K3_CUDA_INT8_GEMV_WARPS must be 1, 4, or 8",
                ):
                    cuda_moe._parse_int8_gemv_warps(value)

    def test_stage_pool_rotates_without_reordering_slots(self):
        with mock.patch.object(cuda_moe, "STAGE_SLOTS", 2):
            state = cuda_moe._DeviceState(0, layer_strata=2)
        self.assertEqual(len(state.stages), 2)
        first = cuda_moe._next_stage(state)
        second = cuda_moe._next_stage(state)
        third = cuda_moe._next_stage(state)
        self.assertIs(first, state.stages[0])
        self.assertIs(second, state.stages[1])
        self.assertIs(third, state.stages[0])

    def test_stage_reuse_wait_is_fenced_and_measured(self):
        class Pending:
            def __init__(self):
                self.synchronize_calls = 0

            def synchronize(self):
                self.synchronize_calls += 1

        stage = cuda_moe._PinnedStage()
        stage.tensor = object()
        stage.numpy = object()
        pending = Pending()
        stage.pending = pending
        tensor, array = stage.prepare()
        self.assertIs(tensor, stage.tensor)
        self.assertIs(array, stage.numpy)
        self.assertEqual(stage.reuse_waits, 1)
        self.assertGreaterEqual(stage.reuse_wait_ns, 0)
        self.assertEqual(pending.synchronize_calls, 1)
        self.assertIsNone(stage.pending)

    def test_upload_stream_is_lazy_and_default_path_is_unchanged(self):
        state = cuda_moe._DeviceState(0, layer_strata=2)
        compute = object()
        with (
            mock.patch.object(cuda_moe, "UPLOAD_STREAM", False),
            mock.patch.object(
                cuda_moe.torch.cuda,
                "Stream",
                side_effect=AssertionError("must not create upload stream"),
            ),
        ):
            selected, independent = cuda_moe._upload_copy_stream(
                state, "cuda:0", compute
            )
        self.assertIs(selected, compute)
        self.assertFalse(independent)

        upload = object()
        with (
            mock.patch.object(cuda_moe, "UPLOAD_STREAM", True),
            mock.patch.object(
                cuda_moe.torch.cuda, "Stream", return_value=upload
            ) as create,
        ):
            first = cuda_moe._upload_copy_stream(state, "cuda:0", compute)
            second = cuda_moe._upload_copy_stream(state, "cuda:0", compute)
        self.assertEqual(first, (upload, True))
        self.assertEqual(second, (upload, True))
        create.assert_called_once_with(device="cuda:0")

    def test_two_stage_independent_upload_lifecycle_is_event_backed(self):
        class Stage:
            def __init__(self, name):
                self.name = name
                self.prepare_calls = 0
                self.begin_streams = []
                self.copy_streams = []

            def prepare(self):
                self.prepare_calls += 1
                return f"source-{self.name}", object()

            def begin_copy_timing(self, stream):
                self.begin_streams.append(stream)
                return None

            def copied_on(self, stream, *, timing_start=None):
                self.copy_streams.append((stream, timing_start))
                return f"event-{self.name}"

        with mock.patch.object(cuda_moe, "STAGE_SLOTS", 2):
            state = cuda_moe._DeviceState(0, layer_strata=2)
        stages = [Stage("a"), Stage("b")]
        state.stages = stages
        upload_stream = object()
        compute_stream = object()
        device_spans = [object(), object()]
        copied = []
        with (
            mock.patch.object(
                cuda_moe, "_validated_direct_lease", return_value=None
            ),
            mock.patch.object(cuda_moe, "_validated_raw_parts", return_value=[]),
            mock.patch.object(
                cuda_moe,
                "_upload_copy_stream",
                return_value=(upload_stream, True),
            ),
            mock.patch.object(
                cuda_moe,
                "_allocate_expert_span",
                side_effect=device_spans,
            ),
            mock.patch.object(
                cuda_moe,
                "_copy_expert_span",
                side_effect=lambda *args: copied.append(args),
            ),
            mock.patch.object(cuda_moe, "_record") as record,
            mock.patch.object(cuda_moe, "UPLOAD_PROFILE", False),
        ):
            first = cuda_moe._upload_expert(
                state, "cuda:0", object(), compute_stream
            )
            second = cuda_moe._upload_expert(
                state, "cuda:0", object(), compute_stream
            )

        self.assertEqual([stage.prepare_calls for stage in stages], [1, 1])
        self.assertEqual(
            [stage.begin_streams for stage in stages],
            [[upload_stream], [upload_stream]],
        )
        self.assertEqual(first.ready_event, "event-a")
        self.assertEqual(second.ready_event, "event-b")
        self.assertTrue(first.upload_stream_event)
        self.assertTrue(second.upload_stream_event)
        self.assertEqual(len(copied), 2)
        self.assertEqual(copied[0][1:], ("source-a", upload_stream, True))
        self.assertEqual(copied[1][1:], ("source-b", upload_stream, True))
        self.assertEqual(record.call_args_list, [
            mock.call(upload_stream, device_spans[0]),
            mock.call(upload_stream, device_spans[1]),
        ])
        self.assertEqual(state.uploads, 2)
        self.assertEqual(state.upload_events, 2)
        self.assertEqual(state.sync_fallbacks, 0)

    def test_independent_alloc_and_copy_run_in_upload_stream_context(self):
        upload_stream = object()
        source = object()
        span = _FakeUploadTensor()
        with (
            mock.patch.object(
                cuda_moe.torch.cuda,
                "stream",
                return_value=contextlib.nullcontext(),
            ) as stream_context,
            mock.patch.object(cuda_moe.torch, "empty", return_value=span),
        ):
            allocated = cuda_moe._allocate_expert_span(
                "cuda:0", upload_stream, True
            )
            copied = cuda_moe._copy_expert_span(
                allocated, source, upload_stream, True
            )
        self.assertIs(allocated, span)
        self.assertIs(copied, span)
        self.assertEqual(span.copy_calls, [(source, True)])
        self.assertEqual(stream_context.call_args_list, [
            mock.call(upload_stream), mock.call(upload_stream)
        ])

    def test_default_alloc_and_copy_never_switch_stream_context(self):
        compute_stream = object()
        source = object()
        span = _FakeUploadTensor()
        with (
            mock.patch.object(
                cuda_moe.torch.cuda,
                "stream",
                side_effect=AssertionError("default must not switch streams"),
            ),
            mock.patch.object(cuda_moe.torch, "empty", return_value=span),
        ):
            allocated = cuda_moe._allocate_expert_span(
                "cuda:0", compute_stream, False
            )
            copied = cuda_moe._copy_expert_span(
                allocated, source, compute_stream, False
            )
        self.assertIs(allocated, span)
        self.assertIs(copied, span)
        self.assertEqual(span.copy_calls, [(source, True)])

    def test_staged_upload_error_synchronizes_and_fails_closed(self):
        state = cuda_moe._DeviceState(0, layer_strata=2)
        stream = _FakeUploadStream()
        with self.assertRaisesRegex(
            cuda_moe.CudaMoeError, "staged expert H2D failed closed"
        ):
            cuda_moe._staged_upload_fail_closed(
                state, stream, RuntimeError("copy failed")
            )
        self.assertEqual(stream.synchronize_calls, 1)
        self.assertEqual(state.sync_fallbacks, 1)

    def test_upload_pipeline_telemetry_is_exposed(self):
        with mock.patch.object(cuda_moe, "STAGE_SLOTS", 2):
            state = cuda_moe._DeviceState(0, layer_strata=2)
        state.stages[0].reuse_waits = 3
        state.stages[0].reuse_wait_ns = 30
        state.stages[1].reuse_waits = 4
        state.stages[1].reuse_wait_ns = 40
        state.upload_stream = object()
        state.upload_events = 5
        state.upload_waits = 6
        state.sync_fallbacks = 7
        with (
            mock.patch.object(
                cuda_moe,
                "_canonical_cuda_device",
                return_value=("cuda:0", 0),
            ),
            mock.patch.object(cuda_moe, "_state_for", return_value=state),
            mock.patch.object(cuda_moe, "UPLOAD_STREAM", True),
        ):
            result = cuda_moe.stats("cuda:0")
        self.assertEqual(result["stage_slots"], 2)
        self.assertEqual(result["stage_reuse_waits"], 7)
        self.assertEqual(result["stage_reuse_wait_ns"], 70)
        self.assertTrue(result["upload_stream_enabled"])
        self.assertTrue(result["upload_stream_created"])
        self.assertEqual(result["upload_events"], 5)
        self.assertEqual(result["upload_waits"], 6)
        self.assertEqual(result["sync_fallbacks"], 7)

    def test_t1_direct_requires_one_unique_route_row(self):
        with mock.patch.object(cuda_moe, "T1_FAST", True):
            self.assertTrue(
                cuda_moe._t1_direct_eligible(1, [[7, 4]], [7, 4])
            )
            self.assertFalse(
                cuda_moe._t1_direct_eligible(1, [[7, 7]], [7])
            )
            self.assertFalse(
                cuda_moe._t1_direct_eligible(
                    2, [[7, 4], [3, 9]], [7, 4, 3, 9]
                )
            )
        with mock.patch.object(cuda_moe, "T1_FAST", False):
            self.assertFalse(
                cuda_moe._t1_direct_eligible(1, [[7, 4]], [7, 4])
            )

    def test_auto_budget_uses_current_free_not_total_vram(self):
        free = 10 << 30
        total = 80 << 30
        capacity, reserve = cuda_moe._cache_budget(
            free, total, cache_value="auto", reserve_value="2GiB"
        )
        self.assertEqual(reserve, 2 << 30)
        self.assertEqual(capacity, (free - reserve) // cuda_moe.EXPERT_SPAN)
        self.assertLess(
            capacity, (total - reserve) // cuda_moe.EXPERT_SPAN
        )

    def test_explicit_capacity_is_clamped_and_zero_is_valid(self):
        free = 3 << 30
        maximum = (free - (1 << 30)) // cuda_moe.EXPERT_SPAN
        capacity, _ = cuda_moe._cache_budget(
            free, 99 << 30, cache_value="999999", reserve_value="1GiB"
        )
        self.assertEqual(capacity, maximum)
        zero, _ = cuda_moe._cache_budget(
            free, 99 << 30, cache_value="0", reserve_value="1GiB"
        )
        self.assertEqual(zero, 0)

    def test_invalid_budget_values_fail_closed(self):
        for value in ("-1", "many", "1.5"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    cuda_moe._cache_budget(
                        4 << 30,
                        4 << 30,
                        cache_value=value,
                        reserve_value="0B",
                    )
        with self.assertRaises(ValueError):
            cuda_moe._cache_budget(
                4 << 30,
                4 << 30,
                cache_value="auto",
                reserve_value="101%",
            )

    def test_cache_budget_is_finalized_on_first_use_only(self):
        state = cuda_moe._DeviceState(0, layer_strata=2)
        self.assertFalse(state.budget_ready)
        with (
            mock.patch.object(
                torch.cuda, "device", return_value=contextlib.nullcontext()
            ),
            mock.patch.object(
                torch.cuda, "mem_get_info", return_value=(9 << 30, 12 << 30)
            ) as memory,
            mock.patch.object(
                cuda_moe, "_cache_budget", return_value=(7, 2 << 30)
            ) as budget,
            mock.patch.object(cuda_moe, "CACHE_TRIM", False),
        ):
            cuda_moe._ensure_cache_budget(state, "cuda:0")
            cuda_moe._ensure_cache_budget(state, "cuda:0")
        self.assertTrue(state.budget_ready)
        self.assertEqual(state.capacity, 7)
        self.assertEqual(state.cache.capacity, 7)
        memory.assert_called_once()
        budget.assert_called_once()

    def test_cache_trim_releases_idle_allocator_blocks_and_rebudgets_once(self):
        state = cuda_moe._DeviceState(0, layer_strata=2)
        before = 3 * cuda_moe.EXPERT_SPAN
        after = 9 * cuda_moe.EXPERT_SPAN
        total = 32 << 30
        with (
            mock.patch.dict(
                os.environ,
                {
                    "K3_CUDA_EXPERT_CACHE": "7",
                    "K3_CUDA_EXPERT_CACHE_RESERVE": "0B",
                },
            ),
            mock.patch.object(cuda_moe, "CACHE_TRIM", True),
            mock.patch.object(
                torch.cuda, "device", return_value=contextlib.nullcontext()
            ),
            mock.patch.object(
                torch.cuda,
                "mem_get_info",
                side_effect=[(before, total), (after, total)],
            ) as memory,
            mock.patch.object(torch.cuda, "empty_cache") as empty_cache,
            mock.patch.object(
                torch.cuda,
                "synchronize",
                side_effect=AssertionError("must not synchronize"),
            ) as synchronize,
            mock.patch.object(
                cuda_moe,
                "_allocator_snapshot",
                side_effect=[(2 << 30, 8 << 30), (2 << 30, 2 << 30)],
            ) as snapshot,
        ):
            cuda_moe._ensure_cache_budget(state, "cuda:0")
            cuda_moe._ensure_cache_budget(state, "cuda:0")
        self.assertTrue(state.budget_ready)
        self.assertEqual(state.requested_capacity, 7)
        self.assertEqual(state.capacity_before_trim, 3)
        self.assertEqual(state.capacity, 7)
        self.assertEqual(state.cache.capacity, 7)
        self.assertEqual(state.cache_trim_status, "released")
        self.assertEqual(state.free_bytes_before_trim, before)
        self.assertEqual(state.free_bytes_after_trim, after)
        self.assertGreater(state.cache_trim_elapsed_ns, 0)
        self.assertEqual(memory.call_count, 2)
        self.assertEqual(snapshot.call_count, 2)
        empty_cache.assert_called_once_with()
        synchronize.assert_not_called()

    def test_cache_trim_skips_auto_and_satisfied_explicit_capacity(self):
        total = 32 << 30
        free = 8 * cuda_moe.EXPERT_SPAN
        for requested, expected in (("auto", "auto_requires_explicit"), ("4", "not_needed")):
            with self.subTest(requested=requested):
                state = cuda_moe._DeviceState(0, layer_strata=2)
                with (
                    mock.patch.dict(
                        os.environ,
                        {
                            "K3_CUDA_EXPERT_CACHE": requested,
                            "K3_CUDA_EXPERT_CACHE_RESERVE": "0B",
                        },
                    ),
                    mock.patch.object(cuda_moe, "CACHE_TRIM", True),
                    mock.patch.object(
                        torch.cuda,
                        "device",
                        return_value=contextlib.nullcontext(),
                    ),
                    mock.patch.object(
                        torch.cuda,
                        "mem_get_info",
                        return_value=(free, total),
                    ) as memory,
                    mock.patch.object(
                        torch.cuda,
                        "empty_cache",
                        side_effect=AssertionError("must not trim"),
                    ) as empty_cache,
                ):
                    cuda_moe._ensure_cache_budget(state, "cuda:0")
                self.assertEqual(state.cache_trim_status, expected)
                self.assertEqual(memory.call_count, 1)
                empty_cache.assert_not_called()

    def test_cache_trim_error_falls_back_to_pretrim_budget(self):
        state = cuda_moe._DeviceState(0, layer_strata=2)
        free = 3 * cuda_moe.EXPERT_SPAN
        with (
            mock.patch.dict(
                os.environ,
                {
                    "K3_CUDA_EXPERT_CACHE": "7",
                    "K3_CUDA_EXPERT_CACHE_RESERVE": "0B",
                },
            ),
            mock.patch.object(cuda_moe, "CACHE_TRIM", True),
            mock.patch.object(
                torch.cuda, "device", return_value=contextlib.nullcontext()
            ),
            mock.patch.object(
                torch.cuda, "mem_get_info", return_value=(free, 32 << 30)
            ) as memory,
            mock.patch.object(
                torch.cuda,
                "empty_cache",
                side_effect=RuntimeError("allocator busy"),
            ),
            mock.patch.object(
                cuda_moe,
                "_allocator_snapshot",
                return_value=(2 << 30, 8 << 30),
            ),
        ):
            cuda_moe._ensure_cache_budget(state, "cuda:0")
        self.assertTrue(state.budget_ready)
        self.assertEqual(state.capacity_before_trim, 3)
        self.assertEqual(state.capacity, 3)
        self.assertEqual(state.free_bytes, free)
        self.assertEqual(state.cache_trim_status, "error")
        self.assertIn("allocator busy", state.cache_trim_error)
        self.assertEqual(memory.call_count, 1)

    def test_cache_trim_uses_lower_posttrim_free_if_memory_raced(self):
        state = cuda_moe._DeviceState(0, layer_strata=2)
        before = 3 * cuda_moe.EXPERT_SPAN
        after = 2 * cuda_moe.EXPERT_SPAN
        with (
            mock.patch.dict(
                os.environ,
                {
                    "K3_CUDA_EXPERT_CACHE": "7",
                    "K3_CUDA_EXPERT_CACHE_RESERVE": "0B",
                },
            ),
            mock.patch.object(cuda_moe, "CACHE_TRIM", True),
            mock.patch.object(
                torch.cuda, "device", return_value=contextlib.nullcontext()
            ),
            mock.patch.object(
                torch.cuda,
                "mem_get_info",
                side_effect=[(before, 32 << 30), (after, 32 << 30)],
            ),
            mock.patch.object(torch.cuda, "empty_cache"),
            mock.patch.object(
                cuda_moe,
                "_allocator_snapshot",
                side_effect=[(2 << 30, 8 << 30), (2 << 30, 8 << 30)],
            ),
        ):
            cuda_moe._ensure_cache_budget(state, "cuda:0")
        self.assertEqual(state.capacity_before_trim, 3)
        self.assertEqual(state.capacity, 2)
        self.assertEqual(state.free_bytes, after)
        self.assertEqual(state.cache_trim_status, "no_release")

    def test_rocm_is_rejected_before_cuda_runtime_probe(self):
        with (
            mock.patch.object(torch.version, "hip", "6.0"),
            mock.patch.object(
                torch.cuda,
                "is_available",
                side_effect=AssertionError("must not probe CUDA"),
            ),
        ):
            with self.assertRaisesRegex(cuda_moe.CudaMoeError, "ROCm/HIP"):
                cuda_moe._canonical_cuda_device("cuda:0")

    def test_route_validation_accepts_record_and_preserves_order(self):
        record = {
            "ids": [[7, 2, 7], [3, 9, 1]],
            "weights": [[0.5, 0.25, 0.125], [1, -0.5, 0]],
        }
        ids, weights = cuda_moe._validate_routes(
            2, None, None, record
        )
        self.assertEqual(ids, record["ids"])
        self.assertEqual(weights[0], [0.5, 0.25, 0.125])

    def test_route_length_and_values_are_rejected_before_native(self):
        bad = (
            (2, [[1]], [[1.0]], None),
            (1, [[1, 2]], [[1.0]], None),
            (1, [[-1]], [[1.0]], None),
            (1, [[1]], [[float("nan")]], None),
        )
        for token_count, ids, weights, record in bad:
            with self.subTest(ids=ids, weights=weights):
                with self.assertRaises((TypeError, ValueError)):
                    cuda_moe._validate_routes(
                        token_count, ids, weights, record
                    )

    def test_raw_expert_validation_rejects_wrong_layout(self):
        tiny = np.zeros((1, 1), dtype=np.uint8)
        raw = {name: (tiny, tiny) for name in ("w1", "w2", "w3")}
        with self.assertRaises(ValueError):
            cuda_moe._validated_raw_parts(raw)

    def test_direct_lease_validation_is_strict_and_mapping_is_ordinary(self):
        self.assertIsNone(cuda_moe._validated_direct_lease({}))
        lease = type("Lease", (), {
            "tensor": torch.empty(cuda_moe.EXPERT_SPAN, dtype=torch.uint8),
            "release_after": lambda self, *_events: True,
        })()
        with self.assertRaisesRegex(ValueError, "must be pinned"):
            cuda_moe._validated_direct_lease(lease)
        lease.tensor = torch.empty(7, dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, "flat EXPERT_SPAN"):
            cuda_moe._validated_direct_lease(lease)

    def test_cpu_input_fails_before_capability_or_ctypes(self):
        x = torch.zeros(1, cuda_moe.HIDDEN, dtype=torch.float32)
        with mock.patch.object(
            cuda_moe, "available", side_effect=AssertionError("must not probe")
        ):
            with self.assertRaisesRegex(ValueError, "reside on CUDA"):
                cuda_moe.moe_infer(
                    x,
                    [[1]],
                    [[1.0]],
                    {},
                    layer_index=1,
                )

    def test_dequant_false_is_layout_only_and_does_not_probe(self):
        dst = torch.empty((2, 3), dtype=torch.float32)
        q = torch.empty((2, 3), dtype=torch.int8)
        sc = torch.ones(2, dtype=torch.float16)
        with mock.patch.object(
            cuda_moe, "available", side_effect=AssertionError("must not probe")
        ):
            self.assertFalse(cuda_moe.dequant_int8_into(dst, q, sc))

    def test_dequant_storage_overlap_helper(self):
        storage = torch.empty(32, dtype=torch.uint8)
        self.assertTrue(
            cuda_moe._storage_overlaps(storage[:20], storage[12:])
        )
        self.assertFalse(
            cuda_moe._storage_overlaps(storage[:8], storage[8:16])
        )

    def test_int8_gemv_rejects_cpu_before_capability_probe(self):
        hidden = torch.zeros((1, 32), dtype=torch.float32)
        qweight = torch.zeros((3, 32), dtype=torch.int8)
        scale = torch.ones(3, dtype=torch.float32)
        with mock.patch.object(
            cuda_moe,
            "int8_gemv_available",
            side_effect=AssertionError("must not probe"),
        ):
            with self.assertRaisesRegex(ValueError, "requires CUDA tensors"):
                cuda_moe.int8_gemv(hidden, qweight, scale)


class _FakeUploadStream:
    def __init__(self):
        self.synchronize_calls = 0

    def synchronize(self):
        self.synchronize_calls += 1


class _FakeUploadTensor:
    def __init__(self, copy_error=None):
        self.copy_error = copy_error
        self.copy_calls = []

    def copy_(self, source, non_blocking=False):
        self.copy_calls.append((source, non_blocking))
        if self.copy_error is not None:
            raise self.copy_error
        return self


class _FakeUploadEvent:
    def __init__(self, record_error=None):
        self.record_error = record_error
        self.record_calls = []

    def record(self, stream):
        self.record_calls.append(stream)
        if self.record_error is not None:
            raise self.record_error


class _FakeUploadLease:
    def __init__(self, *, release_result=True, release_error=None):
        self.release_result = release_result
        self.release_error = release_error
        self.events = []

    def release_after(self, *events):
        self.events.extend(events)
        if self.release_error is not None:
            raise self.release_error
        return self.release_result


class TestDirectUploadLifecycle(unittest.TestCase):
    def state(self):
        return cuda_moe._DeviceState(0, layer_strata=2)

    def run_upload(
        self,
        *,
        copy_error=None,
        event_create_error=None,
        event_record_error=None,
        release_result=True,
        release_error=None,
    ):
        state = self.state()
        stream = _FakeUploadStream()
        device_tensor = _FakeUploadTensor(copy_error=copy_error)
        event = _FakeUploadEvent(record_error=event_record_error)
        lease = _FakeUploadLease(
            release_result=release_result,
            release_error=release_error,
        )

        def make_event(**_kwargs):
            if event_create_error is not None:
                raise event_create_error
            return event

        with (
            mock.patch.object(cuda_moe.torch, "empty", return_value=device_tensor),
            mock.patch.object(cuda_moe.torch.cuda, "Event", side_effect=make_event),
            mock.patch.object(cuda_moe, "_record"),
            mock.patch.object(cuda_moe, "UPLOAD_PROFILE", False),
            mock.patch.object(cuda_moe, "UPLOAD_STREAM", False),
        ):
            result = cuda_moe._upload_direct_expert(
                state,
                "cuda:0",
                lease,
                object(),
                stream,
                upload_started=0,
                phase_started=0,
            )
        return state, stream, device_tensor, event, lease, result

    def test_success_is_one_nonblocking_copy_one_event_one_release(self):
        state, stream, tensor, event, lease, result = self.run_upload()
        self.assertEqual(len(tensor.copy_calls), 1)
        self.assertTrue(tensor.copy_calls[0][1])
        self.assertEqual(event.record_calls, [stream])
        self.assertEqual(lease.events, [event])
        self.assertIs(result.tensor, tensor)
        self.assertIs(result.ready_event, event)
        self.assertEqual(stream.synchronize_calls, 0)
        self.assertEqual(state.uploads, 1)
        self.assertEqual(state.direct_uploads, 1)
        self.assertEqual(state.direct_upload_bytes, cuda_moe.EXPERT_SPAN)
        self.assertEqual(state.direct_releases, 1)

    def test_every_post_enqueue_error_window_synchronizes_and_fails_closed(self):
        windows = (
            {"copy_error": RuntimeError("copy")},
            {"event_create_error": RuntimeError("event create")},
            {"event_record_error": RuntimeError("event record")},
            {"release_error": RuntimeError("release")},
            {"release_result": False},
        )
        for selected in windows:
            with self.subTest(selected=selected):
                with self.assertRaisesRegex(
                    cuda_moe.CudaMoeError, "failed closed"
                ) as caught:
                    self.run_upload(**selected)
                # Recover objects from the chained failure's helper state is
                # awkward, so rerun through an explicit fixture for assertions.
                state = self.state()
                stream = _FakeUploadStream()
                tensor = _FakeUploadTensor(selected.get("copy_error"))
                event = _FakeUploadEvent(selected.get("event_record_error"))
                lease = _FakeUploadLease(
                    release_result=selected.get("release_result", True),
                    release_error=selected.get("release_error"),
                )

                def make_event(**_kwargs):
                    error = selected.get("event_create_error")
                    if error is not None:
                        raise error
                    return event

                with (
                    mock.patch.object(
                        cuda_moe.torch, "empty", return_value=tensor
                    ),
                    mock.patch.object(
                        cuda_moe.torch.cuda, "Event", side_effect=make_event
                    ),
                    mock.patch.object(cuda_moe, "_record"),
                    mock.patch.object(cuda_moe, "UPLOAD_PROFILE", False),
                    mock.patch.object(cuda_moe, "UPLOAD_STREAM", False),
                ):
                    with self.assertRaises(cuda_moe.CudaMoeError):
                        cuda_moe._upload_direct_expert(
                            state, "cuda:0", lease, object(), stream,
                            upload_started=0, phase_started=0,
                        )
                self.assertEqual(stream.synchronize_calls, 1)
                self.assertEqual(state.direct_release_failures, 1)
                self.assertEqual(state.direct_uploads, 0)
                self.assertIn("failed closed", str(caught.exception))

    def test_independent_stream_success_records_and_releases_on_upload_stream(self):
        state = self.state()
        compute_stream = _FakeUploadStream()
        upload_stream = _FakeUploadStream()
        tensor = _FakeUploadTensor()
        event = _FakeUploadEvent()
        lease = _FakeUploadLease()
        with (
            mock.patch.object(cuda_moe, "UPLOAD_STREAM", True),
            mock.patch.object(
                cuda_moe.torch.cuda, "Stream", return_value=upload_stream
            ) as create_stream,
            mock.patch.object(
                cuda_moe.torch.cuda,
                "stream",
                return_value=contextlib.nullcontext(),
            ),
            mock.patch.object(cuda_moe.torch, "empty", return_value=tensor),
            mock.patch.object(cuda_moe.torch.cuda, "Event", return_value=event),
            mock.patch.object(cuda_moe, "_record") as record,
            mock.patch.object(cuda_moe, "UPLOAD_PROFILE", False),
        ):
            result = cuda_moe._upload_direct_expert(
                state, "cuda:0", lease, object(), compute_stream,
                upload_started=0, phase_started=0,
            )
        create_stream.assert_called_once_with(device="cuda:0")
        self.assertEqual(event.record_calls, [upload_stream])
        self.assertEqual(lease.events, [event])
        record.assert_called_once_with(upload_stream, tensor)
        self.assertTrue(result.upload_stream_event)
        self.assertEqual(state.upload_events, 1)
        self.assertEqual(state.direct_uploads, 1)
        self.assertEqual(compute_stream.synchronize_calls, 0)
        self.assertEqual(upload_stream.synchronize_calls, 0)

    def test_independent_stream_errors_sync_upload_not_compute(self):
        windows = (
            {"copy_error": RuntimeError("copy")},
            {"event_create_error": RuntimeError("event create")},
            {"event_record_error": RuntimeError("event record")},
            {"release_error": RuntimeError("release")},
            {"release_result": False},
        )
        for selected in windows:
            with self.subTest(selected=selected):
                state = self.state()
                compute_stream = _FakeUploadStream()
                upload_stream = _FakeUploadStream()
                tensor = _FakeUploadTensor(selected.get("copy_error"))
                event = _FakeUploadEvent(selected.get("event_record_error"))
                lease = _FakeUploadLease(
                    release_result=selected.get("release_result", True),
                    release_error=selected.get("release_error"),
                )

                def make_event(**_kwargs):
                    error = selected.get("event_create_error")
                    if error is not None:
                        raise error
                    return event

                with (
                    mock.patch.object(cuda_moe, "UPLOAD_STREAM", True),
                    mock.patch.object(
                        cuda_moe.torch.cuda,
                        "Stream",
                        return_value=upload_stream,
                    ),
                    mock.patch.object(
                        cuda_moe.torch.cuda,
                        "stream",
                        return_value=contextlib.nullcontext(),
                    ),
                    mock.patch.object(
                        cuda_moe.torch, "empty", return_value=tensor
                    ),
                    mock.patch.object(
                        cuda_moe.torch.cuda, "Event", side_effect=make_event
                    ),
                    mock.patch.object(cuda_moe, "_record"),
                    mock.patch.object(cuda_moe, "UPLOAD_PROFILE", False),
                ):
                    with self.assertRaisesRegex(
                        cuda_moe.CudaMoeError, "failed closed"
                    ):
                        cuda_moe._upload_direct_expert(
                            state, "cuda:0", lease, object(), compute_stream,
                            upload_started=0, phase_started=0,
                        )
                self.assertEqual(upload_stream.synchronize_calls, 1)
                self.assertEqual(compute_stream.synchronize_calls, 0)
                self.assertEqual(state.sync_fallbacks, 1)
                self.assertEqual(state.direct_release_failures, 1)
                self.assertEqual(state.direct_uploads, 0)

    def test_driver_fallback_telemetry_is_monotonic(self):
        state = self.state()
        with (
            mock.patch.object(
                cuda_moe, "_canonical_cuda_device",
                return_value=("cuda:0", 0),
            ),
            mock.patch.object(cuda_moe, "_state_for", return_value=state),
        ):
            cuda_moe.note_direct_pread_fallback(
                "cuda:0", "missing_or_invalid_bin:7"
            )
            cuda_moe.note_direct_pread_fallback("cuda:0", "disabled")
        self.assertEqual(state.direct_fallbacks, 2)
        self.assertEqual(state.direct_last_fallback_reason, "disabled")


class _FakeFunction:
    def __init__(self, implementation=lambda *args: 0):
        self.implementation = implementation
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self.implementation(*args)


class _FakeLibrary:
    def __init__(self, shapes=(3584, 3072, 17_547_264, 1), abi=2):
        self.k3_cuda_moe_abi_version = _FakeFunction(lambda: abi)

        def write_shapes(hidden, intermediate, span, layout):
            hidden._obj.value = shapes[0]
            intermediate._obj.value = shapes[1]
            span._obj.value = shapes[2]
            layout._obj.value = shapes[3]

        self.k3_cuda_moe_shapes = _FakeFunction(write_shapes)
        self.k3_cuda_moe_available = _FakeFunction(lambda device: 1)
        self.k3_cuda_moe_launch = _FakeFunction()
        self.k3_cuda_mxfp4_gemv = _FakeFunction()
        self.k3_cuda_int8_dequant = _FakeFunction()
        self.k3_cuda_int8_gemv = _FakeFunction()
        self.k3_cuda_int8_gemv_warp4 = _FakeFunction()
        self.k3_cuda_int8_gemv_warp8 = _FakeFunction()
        self.k3_cuda_last_error = _FakeFunction(lambda: b"fake")


class TestABIAndPublicContract(unittest.TestCase):
    def test_handshake_accepts_only_exact_contract(self):
        cuda_moe._bind_and_handshake(_FakeLibrary())
        for library in (
            _FakeLibrary(abi=1),
            _FakeLibrary(shapes=(3585, 3072, 17_547_264, 1)),
            _FakeLibrary(shapes=(3584, 3072, 17_547_264, 2)),
        ):
            with self.assertRaises(cuda_moe.CudaMoeError):
                cuda_moe._bind_and_handshake(library)

    def test_missing_symbol_is_rejected(self):
        library = _FakeLibrary()
        del library.k3_cuda_moe_launch
        with self.assertRaisesRegex(cuda_moe.CudaMoeError, "missing"):
            cuda_moe._bind_and_handshake(library)

    def test_missing_optional_int8_gemv_does_not_reject_moe(self):
        library = _FakeLibrary()
        del library.k3_cuda_int8_gemv
        cuda_moe._bind_and_handshake(library)

    def test_all_present_int8_gemv_variants_are_bound(self):
        library = _FakeLibrary()
        cuda_moe._bind_and_handshake(library)
        for symbol in cuda_moe._INT8_GEMV_SYMBOLS.values():
            with self.subTest(symbol=symbol):
                function = getattr(library, symbol)
                self.assertEqual(len(function.argtypes), 8)
                self.assertIs(function.restype, ctypes.c_int)

    def test_int8_gemv_failure_does_not_disable_moe(self):
        state = cuda_moe._DeviceState(0, layer_strata=2)
        state.checked = True
        state.enabled = True
        library = _FakeLibrary()
        del library.k3_cuda_int8_gemv
        with (
            mock.patch.object(
                cuda_moe,
                "_canonical_cuda_device",
                return_value=(torch.device("cuda:0"), 0),
            ),
            mock.patch.object(cuda_moe, "_state_for", return_value=state),
            mock.patch.object(cuda_moe, "_load", return_value=library),
        ):
            self.assertFalse(cuda_moe.int8_gemv_available("cuda:0"))
        self.assertTrue(state.enabled)
        self.assertFalse(state.int8_gemv_enabled)
        self.assertIn("missing symbol", state.int8_gemv_reason)

    def test_int8_gemv_provider_schema_is_project_owned(self):
        self.assertEqual(
            cuda_moe.int8_gemv._packed_q8_schema,
            "deltafin::k3_cuda_int8_gemv",
        )

    def test_requested_missing_variant_disables_only_int8_head(self):
        state = cuda_moe._DeviceState(0, layer_strata=2)
        state.checked = True
        state.enabled = True
        library = _FakeLibrary()
        del library.k3_cuda_int8_gemv_warp4
        with (
            mock.patch.object(
                cuda_moe,
                "_canonical_cuda_device",
                return_value=(torch.device("cuda:0"), 0),
            ),
            mock.patch.object(cuda_moe, "_state_for", return_value=state),
            mock.patch.object(cuda_moe, "_load", return_value=library),
            mock.patch.object(
                cuda_moe,
                "_INT8_GEMV_SYMBOL",
                "k3_cuda_int8_gemv_warp4",
            ),
            mock.patch.object(cuda_moe, "INT8_GEMV_WARPS", 4),
        ):
            self.assertFalse(cuda_moe.int8_gemv_available("cuda:0"))
        self.assertTrue(state.enabled)
        self.assertFalse(state.int8_gemv_enabled)
        self.assertIn("k3_cuda_int8_gemv_warp4", state.int8_gemv_reason)

    def test_stats_report_selected_int8_gemv_variant(self):
        state = cuda_moe._DeviceState(0, layer_strata=2)
        with (
            mock.patch.object(
                cuda_moe,
                "_canonical_cuda_device",
                return_value=("cuda:0", 0),
            ),
            mock.patch.object(cuda_moe, "_state_for", return_value=state),
            mock.patch.object(cuda_moe, "INT8_GEMV_WARPS", 8),
            mock.patch.object(
                cuda_moe,
                "_INT8_GEMV_SYMBOL",
                "k3_cuda_int8_gemv_warp8",
            ),
        ):
            result = cuda_moe.stats("cuda:0")
        self.assertEqual(result["int8_gemv_warps"], 8)
        self.assertEqual(result["int8_gemv_variant"], "warp8")
        self.assertEqual(
            result["int8_gemv_symbol"], "k3_cuda_int8_gemv_warp8"
        )

    def test_public_signatures(self):
        self.assertEqual(
            list(inspect.signature(cuda_moe.missing_experts).parameters),
            ["layer_index", "eids", "device", "model_key"],
        )
        signature = inspect.signature(cuda_moe.moe_infer)
        self.assertEqual(
            list(signature.parameters),
            [
                "x",
                "topk_ids",
                "topk_weight",
                "raw_experts",
                "routing_record",
                "layer_index",
                "model_key",
            ],
        )
        self.assertEqual(
            signature.parameters["layer_index"].kind,
            inspect.Parameter.KEYWORD_ONLY,
        )
        self.assertIn(
            "k3_cuda_moe_launch(", inspect.getsource(cuda_moe._self_test)
        )

    def test_missing_experts_is_read_only_and_ordered(self):
        cache = cuda_moe._LayerStratifiedCache(184)
        model, index, layer = "checkpoint-a", 2, 11
        cache.put(key(model, index, layer, 7), object())

        class State:
            def __init__(self):
                self.cache = cache
                self.lock = __import__("threading").RLock()

        with (
            mock.patch.object(
                cuda_moe,
                "_canonical_cuda_device",
                return_value=("cuda:2", index),
            ),
            mock.patch.object(cuda_moe, "_state_for", return_value=State()),
            mock.patch.object(cuda_moe, "_ensure_cache_budget"),
        ):
            result = cuda_moe.missing_experts(
                layer, [7, 4, 4, 9], "cuda:2", model_key=model
            )
        self.assertEqual(result, [4, 9])
        self.assertEqual(cache.hits, 0)
        self.assertEqual(cache.misses, 0)

    @unittest.skipUnless(
        REAL_CUDA,
        "requires a built Deltafin CUDA library and visible CUDA device",
    )
    def test_real_available_runs_on_device_known_answer_suite(self):
        device = torch.device("cuda", 0)
        self.assertTrue(cuda_moe.available(device), cuda_moe.describe(device))
        result = cuda_moe.stats(device)["self_test"]
        self.assertTrue(result["gemv_repeat_exact"])
        self.assertTrue(result["int8_repeat_exact"])
        self.assertTrue(result["moe_repeat_exact"])


@unittest.skipUnless(VISIBLE_CUDA, "requires a visible CUDA device")
class TestRealDirectPinnedUpload(unittest.TestCase):
    def test_pinned_span_h2d_is_bitwise_and_event_released(self):
        device = torch.device("cuda", 0)
        state = cuda_moe._DeviceState(0, layer_strata=2)
        source = torch.empty(
            cuda_moe.EXPERT_SPAN, dtype=torch.uint8, pin_memory=True
        )
        source.numpy().fill(np.uint8(0x5A))
        source[0] = 0x13
        source[-1] = 0xE7
        lease = _FakeUploadLease()
        lease.tensor = source
        stream = torch.cuda.current_stream(device)

        resident = cuda_moe._upload_expert(
            state, device, lease, stream
        )
        resident.ready_event.synchronize()
        self.assertTrue(torch.equal(resident.tensor.cpu(), source))
        self.assertEqual(lease.events, [resident.ready_event])
        self.assertEqual(state.direct_uploads, 1)
        self.assertEqual(state.direct_upload_bytes, cuda_moe.EXPERT_SPAN)
        self.assertEqual(state.direct_releases, 1)
        self.assertEqual(state.direct_release_failures, 0)
        self.assertEqual(state.direct_errors, 0)


@unittest.skipUnless(
    REAL_CUDA,
    "requires a built Deltafin CUDA library and visible CUDA device",
)
class TestRealCudaBridge(unittest.TestCase):
    """Generated sparse experts exercise the Python/native lifetime boundary."""

    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda", 0)
        if not cuda_moe.available(cls.device):
            raise AssertionError(cuda_moe.describe(cls.device))
        cls.state = cuda_moe._state_for(0)

    def setUp(self):
        torch.cuda.synchronize(self.device)

    def _reset_cache(self, capacity):
        with self.state.lock:
            self.state.cache = cuda_moe._LayerStratifiedCache(
                capacity, cuda_moe.DEFAULT_LAYER_STRATA
            )
            self.state.capacity = capacity
            self.state.budget_ready = True
            self.state.enabled = True
            self.state.reason = None

    @staticmethod
    def _raw_expert(*, gate=2, up=4, down=2):
        def matrix(packed_shape, scale_shape, code):
            packed = np.zeros(packed_shape, dtype=np.uint8)
            scale = np.zeros(scale_shape, dtype=np.uint8)
            packed[0, 0] = np.uint8(code)
            scale[0, 0] = np.uint8(127)
            return packed, scale

        return {
            "w1": matrix((3072, 1792), (3072, 112), gate),
            "w2": matrix((3584, 1536), (3584, 96), down),
            "w3": matrix((3072, 1792), (3072, 112), up),
        }

    @staticmethod
    def _analytical(values, *, gate=1.0, up=2.0, down=1.0):
        expected = torch.zeros(
            (len(values), cuda_moe.HIDDEN), dtype=torch.float32
        )
        for row, value in enumerate(values):
            g = gate * value
            u = up * value
            expected[row, 0] = down * (
                4.0 * math.tanh(g / 4.0) / (1.0 + math.exp(-g))
                * (25.0 * math.tanh(u / 25.0))
            )
        return expected

    def _x(self, values):
        x = torch.zeros(
            (len(values), cuda_moe.HIDDEN),
            dtype=torch.float32,
            device=self.device,
        )
        x[:, 0] = torch.tensor(values, device=self.device)
        return x

    def test_public_int8_dequant_is_exact_and_rejects_overlap(self):
        q = torch.tensor(
            [
                [-128, -31, -1, 0, 1, 17, 63, 127],
                [7, -9, 11, -13, 15, -17, 19, -21],
                [3, 5, 8, 13, 21, 34, 55, 89],
            ],
            dtype=torch.int8,
            device=self.device,
        )
        scales = torch.tensor(
            [0.5, -1.25, 0.03125],
            dtype=torch.float16,
            device=self.device,
        )
        dst = torch.empty_like(q, dtype=torch.float32)
        expected = q.float() * scales.float().unsqueeze(1)
        self.assertTrue(cuda_moe.dequant_int8_into(dst, q, scales))
        torch.cuda.synchronize(self.device)
        self.assertTrue(torch.equal(dst, expected))

        byte_count = q.numel()
        shared = torch.empty(
            byte_count * dst.element_size(),
            dtype=torch.uint8,
            device=self.device,
        )
        overlapping_dst = shared.view(torch.float32).view_as(dst)
        overlapping_q = shared[:byte_count].view(torch.int8).view_as(q)
        self.assertFalse(
            cuda_moe.dequant_int8_into(
                overlapping_dst, overlapping_q, scales
            )
        )

    def test_all_e2m1_codes_and_scales_match_float32_reference(self):
        """Cover every MXFP4 nibble and E8M0 scale, including sentinel NaNs."""
        # One row represents one (scale, code) pair.  Only column zero carries
        # the selected code and x is one-hot, so infinity never meets a zero
        # multiplicand from another non-zero weight inside the GEMV.
        scale_bytes = np.repeat(np.arange(256, dtype=np.uint8), 16)
        codes = np.tile(np.arange(16, dtype=np.uint8), 256)
        packed_np = np.zeros((scale_bytes.size, 16), dtype=np.uint8)
        packed_np[:, 0] = codes
        scales_np = scale_bytes.reshape(-1, 1)

        values = np.array(
            [
                0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
            ],
            dtype=np.float32,
        )
        expected_np = np.empty(scale_bytes.size, dtype=np.float32)
        ordinary = scale_bytes != 255
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            expected_np[ordinary] = np.ldexp(
                values[codes[ordinary]],
                scale_bytes[ordinary].astype(np.int32) - 127,
            ).astype(np.float32)
        expected_np[~ordinary] = np.nan
        # GEMV starts from +0 and its ordered FMA/reduction canonicalizes the
        # E2M1 negative-zero code to +0.  Match that established output rule.
        expected_np[expected_np == 0.0] = 0.0

        packed = torch.from_numpy(packed_np).to(self.device)
        scales = torch.from_numpy(scales_np).to(self.device)
        x = torch.zeros((1, 32), dtype=torch.float32, device=self.device)
        x[0, 0] = 1.0
        output = torch.empty(
            (1, scale_bytes.size), dtype=torch.float32, device=self.device
        )
        stream = torch.cuda.current_stream(self.device)
        lib = cuda_moe._load()
        status = lib.k3_cuda_mxfp4_gemv(
            cuda_moe._ptr(packed),
            cuda_moe._ptr(scales),
            cuda_moe._ptr(x),
            cuda_moe._ptr(output),
            scale_bytes.size,
            32,
            1,
            cuda_moe._stream_ptr(stream),
        )
        cuda_moe._native_check(
            lib, status, "exhaustive CUDA MXFP4 code/scale test"
        )
        cuda_moe._record(stream, packed, scales, x, output)
        torch.cuda.synchronize(self.device)

        actual = output.cpu().reshape(-1)
        expected = torch.from_numpy(expected_np)
        finite = torch.isfinite(expected)
        infinite = torch.isinf(expected)
        nan = torch.isnan(expected)
        # Compare finite bit patterns, not only tolerance.  This also protects
        # subnormal scale behavior at the low end of E8M0.
        self.assertTrue(
            torch.equal(actual[finite].view(torch.int32),
                        expected[finite].view(torch.int32))
        )
        self.assertTrue(torch.equal(torch.isinf(actual), infinite))
        self.assertTrue(
            torch.equal(torch.signbit(actual[infinite]),
                        torch.signbit(expected[infinite]))
        )
        self.assertTrue(torch.equal(torch.isnan(actual), nan))

    def test_n1_cache_hit_and_output_non_alias(self):
        self._reset_cache(184)
        x = self._x([1.0])
        ids = torch.tensor([[7]], dtype=torch.long, device=self.device)
        weights = torch.ones((1, 1), device=self.device)
        raw = self._raw_expert()
        model = "real-cuda-n1"
        self.assertEqual(
            cuda_moe.missing_experts(11, [7], self.device, model), [7]
        )
        first = cuda_moe.moe_infer(
            x, ids, weights, {7: raw},
            layer_index=11, model_key=model,
        )
        self.assertEqual(
            cuda_moe.missing_experts(11, [7], self.device, model), []
        )
        second = cuda_moe.moe_infer(
            x, ids, weights, {},
            layer_index=11, model_key=model,
        )
        torch.cuda.synchronize(self.device)
        self.assertNotEqual(first.data_ptr(), second.data_ptr())
        torch.testing.assert_close(
            first.cpu(), self._analytical([1.0]), atol=2e-5, rtol=2e-5
        )
        self.assertTrue(torch.equal(first, second))

    def test_upload_profile_measures_pack_enqueue_and_completed_h2d(self):
        self._reset_cache(0)
        with self.state.lock:
            self.state.stages = [
                cuda_moe._PinnedStage()
                for _ in range(cuda_moe.STAGE_SLOTS)
            ]
            self.state.stage_cursor = 0
        x = self._x([1.0])
        ids = torch.tensor([[7]], dtype=torch.long, device=self.device)
        weights = torch.ones((1, 1), device=self.device)
        raw = self._raw_expert()
        before = cuda_moe.stats(self.device)
        upload_count = cuda_moe.STAGE_SLOTS + 1
        with mock.patch.object(cuda_moe, "UPLOAD_PROFILE", True):
            outputs = [
                cuda_moe.moe_infer(
                    x, ids, weights, {7: raw},
                    layer_index=19,
                    model_key=f"real-cuda-upload-profile-{index}",
                )
                for index in range(upload_count)
            ]
            measured = cuda_moe.stats(self.device)
        torch.cuda.synchronize(self.device)
        for output in outputs[1:]:
            self.assertTrue(torch.equal(outputs[0], output))
        self.assertEqual(
            measured["upload_profile_calls"]
            - before["upload_profile_calls"],
            upload_count,
        )
        for field in (
            "upload_validate_ns",
            "upload_stage_prepare_ns",
            "upload_pack_ns",
            "upload_device_alloc_ns",
            "upload_h2d_enqueue_ns",
            "upload_host_total_ns",
        ):
            with self.subTest(field=field):
                self.assertGreater(measured[field] - before[field], 0)
        self.assertEqual(measured["upload_h2d_device_samples"], 1)
        self.assertGreater(measured["upload_h2d_device_ns"], 0)
        self.assertEqual(measured["upload_h2d_timing_errors"], 0)
        self.assertEqual(
            measured["upload_h2d_pending_samples"], cuda_moe.STAGE_SLOTS
        )

    def test_t1_direct_matches_generic_bitwise_and_counts_paths(self):
        self._reset_cache(0)
        x = self._x([1.25])
        ids = torch.tensor(
            [[3, 4]], dtype=torch.long, device=self.device
        )
        weights = torch.tensor(
            [[0.375, 0.625]], dtype=torch.float32, device=self.device
        )
        raw = {
            3: self._raw_expert(down=2),
            4: self._raw_expert(down=4),
        }
        before_fast = self.state.t1_fast_calls
        before_generic = self.state.generic_calls
        with mock.patch.object(cuda_moe, "T1_FAST", False):
            generic = cuda_moe.moe_infer(
                x,
                ids,
                weights,
                raw,
                layer_index=16,
                model_key="real-cuda-t1-generic",
            )
        with mock.patch.object(cuda_moe, "T1_FAST", True):
            direct = cuda_moe.moe_infer(
                x,
                ids,
                weights,
                raw,
                layer_index=16,
                model_key="real-cuda-t1-direct",
            )
        torch.cuda.synchronize(self.device)
        self.assertTrue(torch.equal(generic, direct))
        self.assertNotEqual(generic.data_ptr(), direct.data_ptr())
        self.assertNotEqual(direct.data_ptr(), x.data_ptr())
        self.assertEqual(self.state.t1_fast_calls, before_fast + 1)
        self.assertEqual(self.state.generic_calls, before_generic + 1)

    def test_grouped_t1_top16_mixed_cache_matches_ordinary_bitwise(self):
        if torch.cuda.get_device_capability(self.device) != (12, 1):
            self.skipTest("requires native sm_121 execution")
        self.assertIsNotNone(cuda_moe._load())
        self.assertTrue(cuda_moe.available(self.device))

        capacity = 16 * cuda_moe.DEFAULT_LAYER_STRATA
        layer = 24
        model = "real-cuda-grouped-top16"
        route = [
            3, 11, 27, 42, 58, 73, 89, 104,
            137, 211, 305, 377, 443, 509, 701, 887,
        ]
        hit_slots = (1, 7, 14)
        hits = [route[slot] for slot in hit_slots]
        misses = [expert for expert in route if expert not in hits]
        x = self._x([1.25])
        ids = torch.tensor([route], dtype=torch.long, device=self.device)
        weights = torch.arange(
            1, 17, dtype=torch.float32, device=self.device
        ).reshape(1, 16) / 136.0
        raw = {
            expert: self._raw_expert(
                gate=1 + slot % 7,
                up=1 + (3 * slot) % 7,
                down=1 + (5 * slot) % 7,
            )
            for slot, expert in enumerate(route)
        }

        class EagerBatch:
            def __init__(self, eids, raw_by_eid):
                self.eids = list(eids)
                self.raw_by_eid = raw_by_eid

            def iter(self):
                cursor = 0
                for width in (4, 5, 4):
                    group = self.eids[cursor:cursor + width]
                    cursor += width
                    yield group, {
                        expert: self.raw_by_eid[expert]
                        for expert in group
                    }

        hit_ids = torch.tensor(
            [hits], dtype=torch.long, device=self.device
        )
        hit_weights = torch.tensor(
            [[0.2, 0.3, 0.5]], dtype=torch.float32, device=self.device
        )

        def prime_hits():
            cuda_moe.moe_infer(
                x,
                hit_ids,
                hit_weights,
                {expert: raw[expert] for expert in hits},
                layer_index=layer,
                model_key=model,
            )
            torch.cuda.synchronize(self.device)

        with mock.patch.object(cuda_moe, "T1_FAST", True):
            self._reset_cache(capacity)
            prime_hits()
            ordinary_pre = cuda_moe.stats(self.device)
            ordinary = cuda_moe.moe_infer(
                x,
                ids,
                weights,
                {expert: raw[expert] for expert in misses},
                layer_index=layer,
                model_key=model,
            )
            torch.cuda.synchronize(self.device)
            ordinary_post = cuda_moe.stats(self.device)

            self._reset_cache(capacity)
            prime_hits()
            grouped_pre = cuda_moe.stats(self.device)
            grouped = cuda_moe.moe_infer_grouped(
                x,
                ids,
                weights,
                EagerBatch(misses, raw),
                layer_index=layer,
                model_key=model,
            )
            torch.cuda.synchronize(self.device)
            grouped_post = cuda_moe.stats(self.device)

        self.assertTrue(torch.equal(ordinary, grouped))
        self.assertTrue(
            torch.equal(ordinary.view(torch.int32), grouped.view(torch.int32))
        )
        self.assertEqual(
            ordinary_pre["cache_lru_digest"],
            grouped_pre["cache_lru_digest"],
        )
        self.assertEqual(
            ordinary_post["cache_lru_digest"],
            grouped_post["cache_lru_digest"],
        )
        self.assertNotEqual(
            grouped_pre["cache_lru_digest"],
            grouped_post["cache_lru_digest"],
        )
        self.assertEqual(len(grouped_post["cache_lru_digest"]), 64)
        self.assertEqual(grouped_post["capacity"], capacity)
        self.assertEqual(grouped_post["entries"], 16)
        self.assertEqual(grouped_post["layer_counts"], {layer: 16})
        self.assertEqual(grouped_post["evictions"], 0)
        self.assertEqual(grouped_post["admission_rejections"], 0)
        for field, expected in {
            "hits": len(hits),
            "misses": len(misses),
            "uploads": len(misses),
        }.items():
            with self.subTest(ordinary_mixed_cache=field):
                self.assertEqual(
                    ordinary_post[field] - ordinary_pre[field], expected
                )

        expected_deltas = {
            "calls": 1,
            "routes": 16,
            "t1_fast_calls": 1,
            "uploads": len(misses),
            "hits": len(hits),
            "misses": len(misses),
            "grouped_calls": 1,
            "grouped_hits": len(hits),
            "grouped_misses": len(misses),
            "grouped_groups": 3,
            "grouped_experts": 16,
            "grouped_hits_first": len(hits),
        }
        for field, expected in expected_deltas.items():
            with self.subTest(field=field):
                self.assertEqual(
                    grouped_post[field] - grouped_pre[field], expected
                )
        for field in (
            "generic_calls",
            "sync_fallbacks",
            "direct_fallbacks",
            "direct_release_failures",
            "direct_errors",
            "grouped_failclosed",
            "grouped_plan_or_slot_mismatches",
        ):
            with self.subTest(no_fallback=field):
                self.assertEqual(grouped_post[field], grouped_pre[field])
        self.assertTrue(grouped_post["enabled"])
        self.assertIsNone(grouped_post["reason"])

    def test_grouped_prefill_t2_matches_ordinary_bitwise(self):
        if torch.cuda.get_device_capability(self.device) != (12, 1):
            self.skipTest("requires native sm_121 execution")
        layer = 25
        model = "real-cuda-grouped-prefill-t2"
        first = list(range(16))
        second = first[8:] + first[:8]
        rows = [first, second]
        x = self._x([1.25, -0.5])
        ids = torch.tensor(rows, dtype=torch.long, device=self.device)
        weights = torch.arange(
            1, 33, dtype=torch.float32, device=self.device
        ).reshape(2, 16)
        weights /= weights.sum(dim=1, keepdim=True)
        raw = {
            expert: self._raw_expert(
                gate=1 + expert % 7,
                up=1 + (3 * expert) % 7,
                down=1 + (5 * expert) % 7,
            )
            for expert in first
        }

        class EagerBatch:
            eids = first

            @staticmethod
            def iter():
                for start in range(0, len(first), 4):
                    group = first[start:start + 4]
                    yield group, {expert: raw[expert] for expert in group}

        self._reset_cache(0)
        ordinary = cuda_moe.moe_infer(
            x,
            ids,
            weights,
            raw,
            layer_index=layer,
            model_key=model + "-ordinary",
        )
        torch.cuda.synchronize(self.device)
        self._reset_cache(0)
        before = cuda_moe.stats(self.device)
        grouped = cuda_moe.moe_infer_prefill_grouped(
            x,
            ids,
            weights,
            EagerBatch(),
            layer_index=layer,
            model_key=model + "-grouped",
        )
        torch.cuda.synchronize(self.device)
        after = cuda_moe.stats(self.device)

        self.assertTrue(torch.equal(ordinary, grouped))
        self.assertTrue(
            torch.equal(ordinary.view(torch.int32), grouped.view(torch.int32))
        )
        self.assertEqual(
            after["prefill_grouped_calls"]
            - before["prefill_grouped_calls"],
            1,
        )
        self.assertEqual(
            after["prefill_grouped_tokens"]
            - before["prefill_grouped_tokens"],
            2,
        )
        self.assertEqual(
            after["prefill_grouped_unique_experts"]
            - before["prefill_grouped_unique_experts"],
            16,
        )
        self.assertEqual(
            after["prefill_grouped_groups"]
            - before["prefill_grouped_groups"],
            4,
        )
        self.assertEqual(
            after["prefill_grouped_experts"]
            - before["prefill_grouped_experts"],
            16,
        )
        self.assertEqual(
            after["prefill_grouped_failclosed"],
            before["prefill_grouped_failclosed"],
        )
        self.assertTrue(after["enabled"])

    @unittest.skipUnless(
        os.environ.get("K3_RUN_UMA_KAT") == "1"
        and os.path.isfile(os.environ.get("K3_CUDA_HOSTMAP_LIB", "")),
        "requires explicit host-map KAT opt-in and library",
    )
    def test_grouped_prefill_uma_direct_view_matches_device_bitwise(self):
        """Exercise runtime bridge: mapped miss, native T>1, ordered combine."""
        layer = 26
        model = "real-cuda-grouped-prefill-uma"
        rows = [
            [0, 1] * 8,
            [1, 0] * 8,
        ]
        x = self._x([1.25, -0.5])
        ids = torch.tensor(rows, dtype=torch.long, device=self.device)
        weights = torch.arange(
            1, 33, dtype=torch.float32, device=self.device
        ).reshape(2, 16)
        weights /= weights.sum(dim=1, keepdim=True)
        raw = {
            0: self._raw_expert(gate=2, up=4, down=2),
            1: self._raw_expert(gate=3, up=5, down=3),
        }

        class EagerBatch:
            eids = (0, 1)
            group_size = 2

            @staticmethod
            def iter():
                yield [0, 1], raw

        self._reset_cache(0)
        with mock.patch.object(cuda_moe, "UMA_DIRECT_VIEW", False):
            baseline = cuda_moe.moe_infer_prefill_grouped(
                x, ids, weights, EagerBatch(),
                layer_index=layer, model_key=model + "-device",
            )
        torch.cuda.synchronize(self.device)

        self._reset_cache(0)
        with self.state.lock:
            for stage in self.state.uma_stages:
                stage.close()
            self.state.uma_stages = []
            self.state.uma_hostmap = None
            self.state.uma_stage_cursor = 0
        before = cuda_moe.stats(self.device)
        try:
            with (
                mock.patch.object(cuda_moe, "UMA_DIRECT_VIEW", True),
                mock.patch.object(cuda_moe, "UMA_SLOTS", 2),
                mock.patch.object(
                    cuda_moe,
                    "UMA_HOSTMAP_LIB",
                    os.environ["K3_CUDA_HOSTMAP_LIB"],
                ),
            ):
                mapped = cuda_moe.moe_infer_prefill_grouped(
                    x, ids, weights, EagerBatch(),
                    layer_index=layer, model_key=model + "-mapped",
                )
            torch.cuda.synchronize(self.device)
            after = cuda_moe.stats(self.device)
            self.assertTrue(torch.equal(baseline, mapped))
            self.assertTrue(torch.equal(
                baseline.view(torch.int32), mapped.view(torch.int32)
            ))
            self.assertEqual(
                after["uma_direct_calls"] - before["uma_direct_calls"], 2
            )
            self.assertEqual(
                after["uma_direct_launches"]
                - before["uma_direct_launches"],
                2,
            )
            self.assertEqual(after["uma_direct_h2d_bytes"], 0)
            self.assertEqual(after["uma_direct_fallbacks"], 0)
            self.assertEqual(after["uma_direct_failures"], 0)
            self.assertEqual(after["uma_direct_fence_records"], 2)
            self.assertEqual(after["uma_direct_capabilities"]["integrated"], 1)
        finally:
            torch.cuda.synchronize(self.device)
            with self.state.lock:
                for stage in self.state.uma_stages:
                    stage.close()
                self.state.uma_stages = []
                self.state.uma_hostmap = None
                self.state.uma_stage_cursor = 0

    def test_t1_scratch_matches_nonreuse_bitwise_and_counts_success(self):
        self._reset_cache(0)
        x = self._x([1.25])
        ids = torch.tensor(
            [[3, 4]], dtype=torch.long, device=self.device
        )
        weights = torch.tensor(
            [[0.375, 0.625]], dtype=torch.float32, device=self.device
        )
        raw = {
            3: self._raw_expert(down=2),
            4: self._raw_expert(down=4),
        }
        before = self.state.t1_scratch_calls
        with (
            mock.patch.object(cuda_moe, "T1_FAST", True),
            mock.patch.object(cuda_moe, "T1_SCRATCH", False),
        ):
            ordinary = cuda_moe.moe_infer(
                x, ids, weights, raw,
                layer_index=20, model_key="real-cuda-scratch-off",
            )
        with (
            mock.patch.object(cuda_moe, "T1_FAST", True),
            mock.patch.object(cuda_moe, "T1_SCRATCH", True),
        ):
            reused = cuda_moe.moe_infer(
                x, ids, weights, raw,
                layer_index=20, model_key="real-cuda-scratch-on",
            )
        torch.cuda.synchronize(self.device)
        self.assertTrue(torch.equal(ordinary, reused))
        self.assertNotEqual(ordinary.data_ptr(), reused.data_ptr())
        self.assertEqual(self.state.t1_scratch_calls, before + 1)

    def test_t1_record_once_matches_original_bitwise_and_counts_success(self):
        self._reset_cache(184)
        x = self._x([1.25])
        ids = torch.tensor(
            [[3, 4]], dtype=torch.long, device=self.device
        )
        weights = torch.tensor(
            [[0.375, 0.625]], dtype=torch.float32, device=self.device
        )
        raw = {
            3: self._raw_expert(down=2),
            4: self._raw_expert(down=4),
        }
        model = "real-cuda-record-once"
        with (
            mock.patch.object(cuda_moe, "T1_FAST", True),
            mock.patch.object(cuda_moe, "T1_SCRATCH", False),
            mock.patch.object(cuda_moe, "T1_RECORD_ONCE", False),
        ):
            original = cuda_moe.moe_infer(
                x, ids, weights, raw,
                layer_index=21, model_key=model,
            )
        before = self.state.t1_record_once_calls
        with (
            mock.patch.object(cuda_moe, "T1_FAST", True),
            mock.patch.object(cuda_moe, "T1_SCRATCH", False),
            mock.patch.object(cuda_moe, "T1_RECORD_ONCE", True),
            mock.patch.object(
                cuda_moe, "_record", wraps=cuda_moe._record
            ) as record,
        ):
            deduplicated = cuda_moe.moe_infer(
                x, ids, weights, {},
                layer_index=21, model_key=model,
            )
        torch.cuda.synchronize(self.device)
        self.assertTrue(torch.equal(original, deduplicated))
        self.assertNotEqual(original.data_ptr(), deduplicated.data_ptr())
        self.assertNotEqual(deduplicated.data_ptr(), x.data_ptr())
        self.assertEqual(self.state.t1_record_once_calls, before + 1)
        # One call-wide record, one per expert, then one final combine record.
        self.assertEqual(record.call_count, 4)
        self.assertEqual(len(record.call_args_list[0].args), 4)
        self.assertEqual(len(record.call_args_list[1].args), 4)
        self.assertEqual(len(record.call_args_list[2].args), 4)
        self.assertEqual(len(record.call_args_list[3].args), 3)

    def test_t1_record_once_records_before_launch_and_survives_late_error(self):
        self._reset_cache(184)
        x = self._x([1.25])
        ids = torch.tensor(
            [[3, 4]], dtype=torch.long, device=self.device
        )
        weights = torch.tensor(
            [[0.375, 0.625]], dtype=torch.float32, device=self.device
        )
        raw = {
            3: self._raw_expert(down=2),
            4: self._raw_expert(down=4),
        }
        model = "real-cuda-record-once-error"
        cuda_moe.moe_infer(
            x, ids, weights, raw,
            layer_index=22, model_key=model,
        )
        torch.cuda.synchronize(self.device)

        real_lib = cuda_moe._load()
        real_record = cuda_moe._record
        events = []
        launch_count = 0

        def tracking_record(*args):
            events.append(("record", len(args)))
            return real_record(*args)

        def failing_launch(*args):
            nonlocal launch_count
            launch_count += 1
            events.append(("launch", launch_count))
            if launch_count == 2:
                raise RuntimeError("synthetic second-launch failure")
            return real_lib.k3_cuda_moe_launch(*args)

        class FailingLibrary:
            k3_cuda_moe_launch = staticmethod(failing_launch)

        before = self.state.t1_record_once_calls
        with (
            mock.patch.object(cuda_moe, "T1_FAST", True),
            mock.patch.object(cuda_moe, "T1_SCRATCH", False),
            mock.patch.object(cuda_moe, "T1_RECORD_ONCE", True),
            mock.patch.object(cuda_moe, "_record", side_effect=tracking_record),
            mock.patch.object(cuda_moe, "_load", return_value=FailingLibrary()),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "synthetic second-launch failure"
            ):
                cuda_moe.moe_infer(
                    x, ids, weights, {},
                    layer_index=22, model_key=model,
                )
        torch.cuda.synchronize(self.device)
        self.assertEqual(
            events,
            [
                ("record", 4),
                ("record", 4),
                ("launch", 1),
                ("record", 4),
                ("launch", 2),
            ],
        )
        self.assertEqual(self.state.t1_record_once_calls, before)
        self.assertTrue(self.state.enabled)

    def test_t1_record_once_with_scratch_records_arena_once(self):
        self._reset_cache(184)
        x = self._x([1.25])
        ids = torch.tensor(
            [[3, 4]], dtype=torch.long, device=self.device
        )
        weights = torch.tensor(
            [[0.375, 0.625]], dtype=torch.float32, device=self.device
        )
        raw = {
            3: self._raw_expert(down=2),
            4: self._raw_expert(down=4),
        }
        model = "real-cuda-record-once-scratch"
        with (
            mock.patch.object(cuda_moe, "T1_FAST", True),
            mock.patch.object(cuda_moe, "T1_SCRATCH", False),
            mock.patch.object(cuda_moe, "T1_RECORD_ONCE", False),
        ):
            original = cuda_moe.moe_infer(
                x, ids, weights, raw,
                layer_index=23, model_key=model,
            )
        before_scratch = self.state.t1_scratch_calls
        before_record_once = self.state.t1_record_once_calls
        with (
            mock.patch.object(cuda_moe, "T1_FAST", True),
            mock.patch.object(cuda_moe, "T1_SCRATCH", True),
            mock.patch.object(cuda_moe, "T1_RECORD_ONCE", True),
            mock.patch.object(
                cuda_moe, "_record", wraps=cuda_moe._record
            ) as record,
        ):
            reused = cuda_moe.moe_infer(
                x, ids, weights, {},
                layer_index=23, model_key=model,
            )
        torch.cuda.synchronize(self.device)
        self.assertTrue(torch.equal(original, reused))
        self.assertEqual(self.state.t1_scratch_calls, before_scratch + 1)
        self.assertEqual(
            self.state.t1_record_once_calls, before_record_once + 1
        )
        self.assertEqual(record.call_count, 4)
        self.assertEqual(len(record.call_args_list[0].args), 4)
        self.assertIsNotNone(record.call_args_list[0].args[-1])
        self.assertEqual(len(record.call_args_list[1].args), 2)
        self.assertEqual(len(record.call_args_list[2].args), 2)
        self.assertEqual(len(record.call_args_list[3].args), 3)

    def test_duplicate_t1_and_unique_t2_use_generic_path(self):
        self._reset_cache(0)
        raw = {7: self._raw_expert()}
        before_fast = self.state.t1_fast_calls
        before_generic = self.state.generic_calls
        duplicate = cuda_moe.moe_infer(
            self._x([1.0]),
            torch.tensor([[7, 7]], dtype=torch.long, device=self.device),
            torch.tensor(
                [[0.25, 0.75]], dtype=torch.float32, device=self.device
            ),
            raw,
            layer_index=17,
            model_key="real-cuda-t1-duplicate",
        )
        unique_t2 = cuda_moe.moe_infer(
            self._x([1.0, -0.5]),
            torch.tensor([[7], [7]], dtype=torch.long, device=self.device),
            torch.ones((2, 1), dtype=torch.float32, device=self.device),
            raw,
            layer_index=18,
            model_key="real-cuda-t2-unique",
        )
        torch.cuda.synchronize(self.device)
        self.assertEqual(tuple(duplicate.shape), (1, cuda_moe.HIDDEN))
        self.assertEqual(tuple(unique_t2.shape), (2, cuda_moe.HIDDEN))
        self.assertEqual(self.state.t1_fast_calls, before_fast)
        self.assertEqual(self.state.generic_calls, before_generic + 2)

    def test_n2_duplicate_routes_and_zero_capacity(self):
        self._reset_cache(0)
        x = self._x([1.0, -0.5])
        ids = torch.tensor(
            [[7, 7], [7, 7]], dtype=torch.long, device=self.device
        )
        weights = torch.tensor(
            [[0.25, 0.75], [0.4, 0.6]],
            dtype=torch.float32,
            device=self.device,
        )
        output = cuda_moe.moe_infer(
            x, ids, weights, {7: self._raw_expert()},
            layer_index=12, model_key="real-cuda-n2",
        )
        torch.cuda.synchronize(self.device)
        torch.testing.assert_close(
            output.cpu(),
            self._analytical([1.0, -0.5]),
            atol=2e-5,
            rtol=2e-5,
        )
        self.assertEqual(
            cuda_moe.missing_experts(
                12, [7], self.device, "real-cuda-n2"
            ),
            [7],
        )

    def test_same_id_in_two_layers_keeps_distinct_weights(self):
        self._reset_cache(184)
        x = self._x([1.0])
        ids = torch.tensor([[5]], dtype=torch.long, device=self.device)
        weights = torch.ones((1, 1), device=self.device)
        model = "real-cuda-layer-identity"
        first = cuda_moe.moe_infer(
            x, ids, weights, {5: self._raw_expert(down=2)},
            layer_index=13, model_key=model,
        )
        other = cuda_moe.moe_infer(
            x, ids, weights, {5: self._raw_expert(down=4)},
            layer_index=14, model_key=model,
        )
        repeated = cuda_moe.moe_infer(
            x, ids, weights, {},
            layer_index=13, model_key=model,
        )
        torch.cuda.synchronize(self.device)
        torch.testing.assert_close(first, repeated, atol=0, rtol=0)
        self.assertFalse(torch.equal(first, other))
        torch.testing.assert_close(
            other.cpu(),
            self._analytical([1.0], down=2.0),
            atol=2e-5,
            rtol=2e-5,
        )

    def test_one_slot_eviction_keeps_inflight_expert_alive(self):
        self._reset_cache(1)
        layer = next(
            candidate
            for candidate in range(1, 93)
            if self.state.cache.quota(candidate) == 1
        )
        x = self._x([1.0])
        ids = torch.tensor([[3, 4]], dtype=torch.long, device=self.device)
        weights = torch.tensor(
            [[0.5, 0.5]], dtype=torch.float32, device=self.device
        )
        output = cuda_moe.moe_infer(
            x,
            ids,
            weights,
            {
                3: self._raw_expert(down=2),
                4: self._raw_expert(down=4),
            },
            layer_index=layer,
            model_key="real-cuda-one-slot",
        )
        torch.cuda.synchronize(self.device)
        expected = (
            self._analytical([1.0], down=1.0)
            + self._analytical([1.0], down=2.0)
        ) * 0.5
        torch.testing.assert_close(
            output.cpu(), expected, atol=2e-5, rtol=2e-5
        )
        self.assertEqual(
            len(self.state.cache), 1
        )
        self.assertEqual(
            len(cuda_moe.missing_experts(
                layer,
                [3, 4],
                self.device,
                "real-cuda-one-slot",
            )),
            1,
        )

    def test_cache_hit_waits_for_upload_from_another_stream(self):
        self._reset_cache(184)
        torch.cuda.synchronize(self.device)
        x = self._x([1.0])
        torch.cuda.synchronize(self.device)
        ids = torch.tensor([[9]], dtype=torch.long, device=self.device)
        weights = torch.ones((1, 1), device=self.device)
        stream_a = torch.cuda.Stream(device=self.device)
        stream_b = torch.cuda.Stream(device=self.device)
        model = "real-cuda-cross-stream"
        with torch.cuda.stream(stream_a):
            first = cuda_moe.moe_infer(
                x, ids, weights, {9: self._raw_expert()},
                layer_index=15, model_key=model,
            )
        with torch.cuda.stream(stream_b):
            second = cuda_moe.moe_infer(
                x, ids, weights, {},
                layer_index=15, model_key=model,
            )
        stream_b.synchronize()
        torch.testing.assert_close(
            second.cpu(), self._analytical([1.0]), atol=2e-5, rtol=2e-5
        )
        stream_a.synchronize()
        self.assertTrue(torch.equal(first, second))


class TestCudaSourceInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = os.path.join(TOOLS, "cuda_moe_kernels.cu")
        with open(path, "r", encoding="utf-8") as handle:
            cls.source = handle.read()

    def test_exported_manifest_is_complete(self):
        for symbol in (*cuda_moe._REQUIRED_SYMBOLS, cuda_moe._INT8_GEMV_SYMBOL):
            with self.subTest(symbol=symbol):
                self.assertIn(f'extern "C"', self.source)
                self.assertIn(symbol, self.source)

    def test_native_code_owns_no_cuda_allocations_or_atomic_combine(self):
        compact = self.source.replace(" ", "")
        self.assertNotIn("cudaMalloc(", compact)
        self.assertNotIn("cudaMallocAsync(", compact)
        self.assertNotIn("atomicAdd(", compact)
        self.assertIn("expert_output", self.source)
        self.assertIn("Route-order", cuda_moe.__doc__)

    def test_packed_int8_gemv_is_fp32_and_stateless(self):
        self.assertIn("int8_gemv_kernel", self.source)
        self.assertIn("const float* __restrict__ scales", self.source)
        self.assertIn("const float* __restrict__ x", self.source)
        self.assertIn("fmaf(", self.source)
        self.assertIn('extern "C" int k3_cuda_int8_gemv', self.source)

    def test_packed_int8_warp_variants_are_fixed_tree_and_barrier_free(self):
        self.assertIn("int8_gemv_warp_rows_kernel", self.source)
        self.assertIn("__shfl_down_sync", self.source)
        for symbol in (
            "k3_cuda_int8_gemv_warp4",
            "k3_cuda_int8_gemv_warp8",
        ):
            self.assertIn(f'extern "C" int {symbol}', self.source)
        body = self.source.split(
            "__global__ void int8_gemv_warp_rows_kernel", 1
        )[1].split("int validate_gemv", 1)[0]
        self.assertIn("fmaf(", body)
        self.assertNotIn("__shared__", body)
        self.assertNotIn("__syncthreads", body)
        self.assertNotIn("__dp4a", body)

    def test_stream_is_explicit_and_every_launch_is_checked(self):
        self.assertIn("void* stream_pointer", self.source)
        self.assertIn("cudaPeekAtLastError()", self.source)
        self.assertNotIn("cudaDeviceSynchronize", self.source)
        self.assertIn(
            "static_cast<int64_t>(rows) * static_cast<int64_t>(batches)",
            self.source,
        )
        self.assertIn("1 + (count - 1) / 256", self.source)

    def test_int8_kernel_uses_flattened_64_bit_index(self):
        self.assertIn("int8_dequant_kernel", self.source)
        self.assertIn("const int64_t index", self.source)
        self.assertIn("const int64_t row = index / cols", self.source)

    def test_cuda_compatibility_uses_stable_project_owned_primitives(self):
        self.assertIn("mxfp4_quiet_nan()", self.source)
        self.assertIn("__int_as_float(0x7fffffff)", self.source)
        self.assertNotIn("CUDART_NAN_F", self.source)
        self.assertIn("cudaDevAttrComputeMode", self.source)
        self.assertIn("cudaDevAttrComputeCapabilityMajor", self.source)
        self.assertIn("cudaDevAttrComputeCapabilityMinor", self.source)
        self.assertNotIn(".computeMode", self.source)
        self.assertNotIn("CUDART_VERSION", self.source)

    def test_mxfp4_decode_retains_measured_faster_reference_path(self):
        self.assertIn("switch (code & 7u)", self.source)
        self.assertIn("ldexpf(e2m1_value(code), exponent)", self.source)
        self.assertNotIn("constexpr uint32_t kMagnitudeTwice", self.source)

    def test_expert_layout_constants_match_python(self):
        normalized = self.source.replace("'", "")
        self.assertIn(
            f"constexpr int64_t kExpertSpan = {cuda_moe.EXPERT_SPAN};",
            normalized,
        )
        self.assertIn(
            f"constexpr int kHidden = {cuda_moe.HIDDEN};", normalized
        )
        self.assertIn(
            f"constexpr int kIntermediate = {cuda_moe.INTERMEDIATE};",
            normalized,
        )

    def test_python_bridge_orders_cross_stream_cache_hits(self):
        source = inspect.getsource(cuda_moe.moe_infer)
        self.assertIn(
            "stream.wait_event(resident_expert.ready_event)", source
        )
        self.assertIn("state.upload_waits += 1", source)
        self.assertIn("resident_expert.tensor", source)
        self.assertIn("output.addcmul_(", source)
        self.assertNotIn("output[token].add_(", source)

    def test_int8_runtime_failure_does_not_clear_moe_cache(self):
        source = inspect.getsource(cuda_moe.dequant_int8_into)
        self.assertNotIn("state.cache.clear", source)
        self.assertNotIn("state.enabled = False", source)
        eligibility = inspect.getsource(cuda_moe._dequant_layout_eligible)
        self.assertIn("q.dtype != torch.int8", eligibility)
        self.assertIn("_storage_overlaps(dst, q, sc)", eligibility)


if __name__ == "__main__":
    unittest.main(verbosity=2)
