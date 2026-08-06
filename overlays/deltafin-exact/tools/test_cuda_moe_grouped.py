#!/usr/bin/env python3
"""CPU/mock tests for exact eager-grouped CUDA MoE orchestration."""

from __future__ import annotations

import contextlib
import os
import sys
import unittest
from unittest import mock

import torch


TOOLS = os.path.dirname(os.path.abspath(__file__))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

import cuda_moe  # noqa: E402


class FakeX:
    shape = (1, cuda_moe.HIDDEN)
    device = "cuda:0"


class FakePrefillX:
    shape = (2, cuda_moe.HIDDEN)
    device = "cuda:0"


class FakeStream:
    cuda_stream = 123

    def __init__(self):
        self.waited = []
        self.synchronize_calls = 0

    def wait_event(self, event):
        self.waited.append(event)

    def synchronize(self):
        self.synchronize_calls += 1


class FakeSpan:
    def __init__(self, eid):
        self.eid = eid


class FakeSlotOutput:
    def __init__(self, slot):
        self.slot = slot


class FakeRouteBuffer:
    def __init__(self):
        self.slices = []

    def __getitem__(self, selected):
        if not isinstance(selected, slice) or selected.stop != selected.start + 1:
            raise AssertionError(f"unexpected route output index {selected!r}")
        output = FakeSlotOutput(selected.start)
        self.slices.append(output)
        return output


class EagerIterator:
    def __init__(self, groups):
        self.groups = iter(groups)
        self.close_calls = 0

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.groups)

    def close(self):
        self.close_calls += 1


class EagerBatch:
    def __init__(self, eids, groups):
        self.eids = list(eids)
        self.iterator = EagerIterator(groups)
        self.iter_calls = 0

    def iter(self):
        self.iter_calls += 1
        return self.iterator


def cache_key(layer, expert):
    return cuda_moe._cache_key("model", 0, layer, expert)


class GroupedHarness:
    def __init__(self, route, weights, hits=(), layer=7):
        self.route = list(route)
        self.weights = list(weights)
        self.layer = layer
        self.state = cuda_moe._DeviceState(0, layer_strata=1)
        self.state.enabled = True
        self.state.checked = True
        self.state.cache = cuda_moe._LayerStratifiedCache(16, layer_strata=1)
        for expert in hits:
            self.state.cache.put(
                cache_key(layer, expert),
                cuda_moe._ResidentExpert(
                    FakeSpan(expert), f"hit-event-{expert}"
                ),
            )
        self.stream = FakeStream()
        self.upload_stream = None
        self.route_buffer = FakeRouteBuffer()
        self.launches = []
        self.combine_calls = []
        self.device_sync = mock.Mock()

    def patches(self, *, upload_error=None):
        def upload(_state, _device, raw, _stream):
            expert = int(str(raw).removeprefix("raw-"))
            if expert == upload_error:
                raise RuntimeError(f"upload failed E{expert}")
            return cuda_moe._ResidentExpert(
                FakeSpan(expert), f"miss-event-{expert}"
            )

        def launch(
            _lib,
            _stream,
            _stream_pointer,
            expert_span,
            _x,
            _gate,
            _up,
            direct_output,
            _expert_outputs,
            **_kwargs,
        ):
            self.launches.append((expert_span.eid, direct_output.slot))

        def combine(
            _x,
            expert_outputs,
            ids,
            weights,
            _device,
            _stream,
            **_kwargs,
        ):
            self.combine_calls.append(
                (expert_outputs, [list(row) for row in ids],
                 [list(row) for row in weights])
            )
            return "grouped-output"

        return (
            mock.patch.object(cuda_moe, "_validate_x"),
            mock.patch.object(
                cuda_moe,
                "_canonical_cuda_device",
                return_value=("cuda:0", 0),
            ),
            mock.patch.object(cuda_moe, "available", return_value=True),
            mock.patch.object(cuda_moe, "_load", return_value=object()),
            mock.patch.object(cuda_moe, "_state_for", return_value=self.state),
            mock.patch.object(cuda_moe, "_ensure_cache_budget"),
            mock.patch.object(
                cuda_moe.torch.cuda,
                "device",
                return_value=contextlib.nullcontext(),
            ),
            mock.patch.object(
                cuda_moe.torch.cuda,
                "current_stream",
                return_value=self.stream,
            ),
            mock.patch.object(
                cuda_moe.torch.cuda, "synchronize", self.device_sync
            ),
            mock.patch.object(
                cuda_moe.torch,
                "empty",
                return_value=self.route_buffer,
            ),
            mock.patch.object(
                cuda_moe, "_t1_gate_up", return_value=(object(), object())
            ),
            mock.patch.object(cuda_moe, "_stream_ptr", return_value=object()),
            mock.patch.object(cuda_moe, "_launch_t1_expert", side_effect=launch),
            mock.patch.object(cuda_moe, "_upload_expert", side_effect=upload),
            mock.patch.object(
                cuda_moe, "_ordered_route_combine", side_effect=combine
            ),
            mock.patch.object(cuda_moe, "T1_FAST", True),
            mock.patch.object(cuda_moe, "T1_SCRATCH", False),
            mock.patch.object(cuda_moe, "T1_RECORD_ONCE", False),
        )

    def run(self, batch, *, upload_error=None):
        with contextlib.ExitStack() as stack:
            for patcher in self.patches(upload_error=upload_error):
                stack.enter_context(patcher)
            return cuda_moe.moe_infer_grouped(
                FakeX(),
                [self.route],
                [self.weights],
                batch,
                layer_index=self.layer,
                model_key="model",
            )


class TestGroupedCudaMoe(unittest.TestCase):
    def route(self):
        return [100 + 3 * slot for slot in range(16)]

    def weights(self):
        return [float(slot + 1) / 136.0 for slot in range(16)]

    @staticmethod
    def groups(eids, widths=(3, 4, 5, 4)):
        groups = []
        cursor = 0
        for width in widths:
            selected = list(eids[cursor:cursor + width])
            if selected:
                groups.append(
                    (selected, {eid: f"raw-{eid}" for eid in selected})
                )
            cursor += width
        if cursor < len(eids):
            selected = list(eids[cursor:])
            groups.append(
                (selected, {eid: f"raw-{eid}" for eid in selected})
            )
        return groups

    def test_mixed_hits_launch_first_then_misses_fill_original_slots(self):
        route = self.route()
        hits = [route[4], route[12]]
        misses = [expert for expert in route if expert not in hits]
        batch = EagerBatch(misses, self.groups(misses))
        harness = GroupedHarness(route, self.weights(), hits=hits)

        result = harness.run(batch)

        self.assertEqual(result, "grouped-output")
        expected_slots = [4, 12] + [
            slot for slot, expert in enumerate(route) if expert not in hits
        ]
        expected_experts = hits + misses
        self.assertEqual(
            harness.launches, list(zip(expected_experts, expected_slots))
        )
        self.assertEqual(batch.iter_calls, 1)
        self.assertEqual(batch.iterator.close_calls, 1)
        self.assertEqual(len(harness.combine_calls), 1)
        combined_buffer, combined_ids, combined_weights = harness.combine_calls[0]
        self.assertIs(combined_buffer, harness.route_buffer)
        self.assertEqual(combined_ids, [route])
        self.assertEqual(combined_weights, [self.weights()])
        self.assertEqual(harness.state.grouped_calls, 1)
        self.assertEqual(harness.state.grouped_hits, 2)
        self.assertEqual(harness.state.grouped_misses, 14)
        self.assertEqual(harness.state.grouped_hits_first, 2)
        self.assertEqual(harness.state.grouped_experts, 16)
        self.assertEqual(harness.state.grouped_groups, 4)
        self.assertEqual(harness.state.grouped_failclosed, 0)
        self.assertEqual(harness.state.calls, 1)
        self.assertEqual(harness.state.routes, 16)
        final_lru = next(iter(harness.state.cache._layers.values()))
        self.assertEqual(
            [key[3] for key in final_lru],
            hits + misses,
        )
        harness.device_sync.assert_not_called()

    def test_batch_plan_mismatch_is_counted_and_failclosed(self):
        route = self.route()
        batch = EagerBatch(route[1:], [])
        harness = GroupedHarness(route, self.weights())
        with self.assertRaisesRegex(cuda_moe.CudaMoeError, "grouped fail-closed"):
            harness.run(batch)
        self.assertEqual(harness.state.grouped_plan_mismatches, 1)
        self.assertEqual(harness.state.grouped_slot_mismatches, 0)
        self.assertEqual(harness.state.grouped_failclosed, 1)
        self.assertFalse(harness.state.enabled)
        self.assertEqual(len(harness.state.cache), 0)
        self.assertEqual(harness.stream.synchronize_calls, 1)
        harness.device_sync.assert_called_once_with("cuda:0")

    def test_yield_slot_mismatch_occurs_after_hits_and_failcloses(self):
        route = self.route()
        hit = route[5]
        misses = [expert for expert in route if expert != hit]
        wrong = list(misses)
        wrong[0], wrong[1] = wrong[1], wrong[0]
        batch = EagerBatch(
            misses,
            [(wrong[:2], {eid: f"raw-{eid}" for eid in wrong[:2]})],
        )
        harness = GroupedHarness(route, self.weights(), hits=[hit])
        with self.assertRaisesRegex(cuda_moe.CudaMoeError, "grouped fail-closed"):
            harness.run(batch)
        self.assertEqual(harness.launches, [(hit, 5)])
        self.assertEqual(harness.state.grouped_hits_first, 1)
        self.assertEqual(harness.state.grouped_slot_mismatches, 1)
        self.assertEqual(harness.state.grouped_failclosed, 1)
        self.assertEqual(batch.iterator.close_calls, 1)

    def test_upload_failure_syncs_compute_upload_and_device_then_clears(self):
        route = self.route()
        hit = route[0]
        misses = route[1:]
        batch = EagerBatch(misses, self.groups(misses))
        harness = GroupedHarness(route, self.weights(), hits=[hit])
        harness.upload_stream = FakeStream()
        harness.state.upload_stream = harness.upload_stream
        with self.assertRaisesRegex(cuda_moe.CudaMoeError, "grouped fail-closed"):
            harness.run(batch, upload_error=misses[0])
        self.assertEqual(harness.stream.synchronize_calls, 1)
        self.assertEqual(harness.upload_stream.synchronize_calls, 1)
        harness.device_sync.assert_called_once_with("cuda:0")
        self.assertEqual(harness.state.grouped_failclosed, 1)
        self.assertFalse(harness.state.enabled)
        self.assertEqual(len(harness.state.cache), 0)

    def test_cache_lru_digest_is_deterministic_and_tracks_order(self):
        def traced_cache():
            cache = cuda_moe._LayerStratifiedCache(2, layer_strata=1)
            cache.put(cache_key(3, 7), "seven")
            cache.put(cache_key(3, 9), "nine")
            first = cache.lru_digest()
            cache.get(cache_key(3, 7))
            second = cache.lru_digest()
            cache.put(cache_key(3, 11), "eleven")
            third = cache.lru_digest()
            return cache, (first, second, third)

        left, left_trace = traced_cache()
        right, right_trace = traced_cache()
        self.assertEqual(left_trace, right_trace)
        self.assertNotEqual(left_trace[0], left_trace[1])
        self.assertNotEqual(left_trace[1], left_trace[2])
        self.assertTrue(all(len(value) == 64 for value in left_trace))
        self.assertEqual(left.lru_digest(), right.lru_digest())
        self.assertIsNone(left.peek(cache_key(3, 9)))

    def test_shared_ordered_combine_matches_explicit_fp32_cpu_loop(self):
        x = torch.zeros((1, cuda_moe.HIDDEN), dtype=torch.float32)
        expert_outputs = torch.arange(
            16 * cuda_moe.HIDDEN, dtype=torch.float32
        ).reshape(16, cuda_moe.HIDDEN)
        ids = [list(range(16))]
        weights = [[float(slot + 1) / 136.0 for slot in range(16)]]
        expected = torch.zeros_like(x)
        route_weights = torch.tensor(weights, dtype=torch.float32).unsqueeze(-1)
        by_slot = expert_outputs.view(1, 16, cuda_moe.HIDDEN)
        for slot in range(16):
            expected.addcmul_(
                by_slot[:, slot, :], route_weights[:, slot, :]
            )
        with mock.patch.object(cuda_moe, "_record"):
            actual = cuda_moe._ordered_route_combine(
                x,
                expert_outputs,
                ids,
                weights,
                torch.device("cpu"),
                object(),
                record_once=False,
            )
        self.assertTrue(torch.equal(actual, expected))

    def test_prefill_route_positions_preserve_token_and_slot_order(self):
        ids = [
            [7, 3, 7, 9],
            [3, 11, 7, 11],
        ]
        self.assertEqual(
            cuda_moe._prefill_route_positions(ids),
            {
                7: [(0, 0), (0, 2), (1, 6)],
                3: [(0, 1), (1, 4)],
                9: [(0, 3)],
                11: [(1, 5), (1, 7)],
            },
        )

    def test_prefill_grouped_launches_each_unique_expert_once(self):
        rows = [
            list(range(16)),
            list(range(8, 24)),
        ]
        weights = [[1.0 / 16] * 16 for _ in rows]
        unique = list(range(24))
        hit = 5
        misses = [expert for expert in unique if expert != hit]
        batch = EagerBatch(misses, self.groups(misses, widths=(4,) * 6))
        state = cuda_moe._DeviceState(0, layer_strata=1)
        state.enabled = True
        state.checked = True
        state.cache = cuda_moe._LayerStratifiedCache(32, layer_strata=1)
        state.cache.put(
            cache_key(7, hit),
            cuda_moe._ResidentExpert(FakeSpan(hit), f"hit-event-{hit}"),
        )
        stream = FakeStream()
        launches = []
        combined = []

        def upload(_state, _device, raw, _stream):
            expert = int(str(raw).removeprefix("raw-"))
            return cuda_moe._ResidentExpert(
                FakeSpan(expert), f"miss-event-{expert}"
            )

        def launch(
                _lib, _stream, _stream_pointer, expert_span, _x,
                positions, _expert_outputs):
            launches.append((expert_span.eid, list(positions)))

        def combine(_x, expert_outputs, ids, got_weights, *_args, **_kwargs):
            combined.append((expert_outputs, ids, got_weights))
            return "prefill-output"

        route_buffer = object()
        patches = (
            mock.patch.object(cuda_moe, "_validate_x"),
            mock.patch.object(
                cuda_moe, "_canonical_cuda_device",
                return_value=("cuda:0", 0),
            ),
            mock.patch.object(cuda_moe, "available", return_value=True),
            mock.patch.object(cuda_moe, "_load", return_value=object()),
            mock.patch.object(cuda_moe, "_state_for", return_value=state),
            mock.patch.object(cuda_moe, "_ensure_cache_budget"),
            mock.patch.object(
                cuda_moe.torch.cuda, "device",
                return_value=contextlib.nullcontext(),
            ),
            mock.patch.object(
                cuda_moe.torch.cuda, "current_stream", return_value=stream
            ),
            mock.patch.object(cuda_moe.torch, "empty", return_value=route_buffer),
            mock.patch.object(cuda_moe, "_stream_ptr", return_value=object()),
            mock.patch.object(cuda_moe, "_upload_expert", side_effect=upload),
            mock.patch.object(
                cuda_moe, "_launch_prefill_expert", side_effect=launch
            ),
            mock.patch.object(
                cuda_moe, "_ordered_route_combine", side_effect=combine
            ),
        )
        with contextlib.ExitStack() as stack:
            for patcher in patches:
                stack.enter_context(patcher)
            result = cuda_moe.moe_infer_prefill_grouped(
                FakePrefillX(),
                rows,
                weights,
                batch,
                layer_index=7,
                model_key="model",
            )

        self.assertEqual(result, "prefill-output")
        self.assertEqual([expert for expert, _positions in launches], [hit] + misses)
        self.assertEqual(len(launches), 24)
        self.assertEqual(
            dict(launches)[8], [(0, 8), (1, 16)]
        )
        self.assertEqual(len(combined), 1)
        self.assertIs(combined[0][0], route_buffer)
        self.assertEqual(combined[0][1], rows)
        self.assertEqual(state.prefill_grouped_calls, 1)
        self.assertEqual(state.prefill_grouped_tokens, 2)
        self.assertEqual(state.prefill_grouped_unique_experts, 24)
        self.assertEqual(state.prefill_grouped_hits, 1)
        self.assertEqual(state.prefill_grouped_misses, 23)
        self.assertEqual(state.prefill_grouped_experts, 24)
        self.assertEqual(state.prefill_grouped_groups, 6)
        self.assertEqual(state.prefill_grouped_failclosed, 0)
        self.assertEqual(state.calls, 1)
        self.assertEqual(state.routes, 32)

    def test_prefill_uma_misses_are_mapped_fenced_and_not_cached(self):
        rows = [list(range(16)), list(range(8, 24))]
        weights = [[1.0 / 16] * 16 for _ in rows]
        unique = list(range(24))
        batch = EagerBatch(unique, self.groups(unique, widths=(4,) * 6))
        state = cuda_moe._DeviceState(0, layer_strata=1)
        state.enabled = True
        state.checked = True
        state.cache = cuda_moe._LayerStratifiedCache(32, layer_strata=1)
        stream = FakeStream()
        launches = []
        stages = []

        class Stage:
            def __init__(self, expert):
                self.expert = expert
                self.fences = []

            def fenced_on(self, got_stream):
                self.fences.append(got_stream)

        def upload(_state, raw):
            expert = int(str(raw).removeprefix("raw-"))
            stage = Stage(expert)
            stages.append(stage)
            return cuda_moe._ResidentExpert(
                FakeSpan(expert), None
            ), stage

        def launch(
                _lib, _stream, _stream_pointer, expert_span, _x,
                positions, _expert_outputs):
            launches.append((expert_span.eid, list(positions)))

        patches = (
            mock.patch.object(cuda_moe, "UMA_DIRECT_VIEW", True),
            mock.patch.object(cuda_moe, "_validate_x"),
            mock.patch.object(
                cuda_moe, "_canonical_cuda_device",
                return_value=("cuda:0", 0),
            ),
            mock.patch.object(cuda_moe, "available", return_value=True),
            mock.patch.object(cuda_moe, "_load", return_value=object()),
            mock.patch.object(cuda_moe, "_state_for", return_value=state),
            mock.patch.object(cuda_moe, "_ensure_cache_budget"),
            mock.patch.object(
                cuda_moe.torch.cuda, "device",
                return_value=contextlib.nullcontext(),
            ),
            mock.patch.object(
                cuda_moe.torch.cuda, "current_stream", return_value=stream
            ),
            mock.patch.object(cuda_moe.torch, "empty", return_value=object()),
            mock.patch.object(cuda_moe, "_stream_ptr", return_value=object()),
            mock.patch.object(
                cuda_moe, "_upload_uma_mapped_expert", side_effect=upload
            ),
            mock.patch.object(
                cuda_moe, "_launch_prefill_expert", side_effect=launch
            ),
            mock.patch.object(
                cuda_moe, "_ordered_route_combine",
                return_value="prefill-output",
            ),
        )
        with contextlib.ExitStack() as stack:
            for patcher in patches:
                stack.enter_context(patcher)
            result = cuda_moe.moe_infer_prefill_grouped(
                FakePrefillX(), rows, weights, batch,
                layer_index=7, model_key="model",
            )

        self.assertEqual(result, "prefill-output")
        self.assertEqual([expert for expert, _ in launches], unique)
        self.assertEqual(len(stages), 24)
        self.assertTrue(all(stage.fences == [stream] for stage in stages))
        self.assertEqual(len(state.cache), 0)
        self.assertEqual(state.uma_direct_launches, 24)
        self.assertEqual(state.prefill_grouped_experts, 24)


if __name__ == "__main__":
    unittest.main(verbosity=2)
