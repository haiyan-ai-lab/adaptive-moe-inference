#!/usr/bin/env python3
"""Focused, weight-free gates for the portable X12 routing record.

The native CPU modules are loaded against fake libraries, and the production
``moe_infer_lazy`` function is extracted from its AST so this test never loads
the model, expert files, Metal, CUDA, or ROCm.
"""

from __future__ import annotations

import ast
import importlib.util
import pathlib
import sys
import time
import types
import unittest
from unittest import mock

import numpy as np
import torch


HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import routing_record as routing_records  # noqa: E402
import runtime_platform  # noqa: E402


class FakeFunction:
    def __init__(self, result=None):
        self.result = result
        self.argtypes = None
        self.restype = None

    def __call__(self, *_args):
        return self.result


class FakeLibrary:
    def __init__(self, symbols):
        self.mxfp4_abi_version = FakeFunction(
            runtime_platform.NATIVE_ABI_VERSION)
        for symbol in symbols:
            setattr(self, symbol, FakeFunction())


def load_native_module(filename):
    def fake_loader(_directory, stem, **kwargs):
        return FakeLibrary(kwargs["required_symbols"]), f"/fake/{stem}"

    name = f"_x12_{filename.removesuffix('.py')}"
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    with mock.patch.object(
            runtime_platform, "load_native_library", fake_loader):
        spec.loader.exec_module(module)
    return module


class ConversionState:
    def __init__(self):
        self.to_calls = []
        self.tolist_calls = 0


class RouteTensorSpy:
    """Tensor facade counting only route materialization operations."""

    def __init__(self, tensor, state=None):
        self.tensor = tensor
        self.state = state if state is not None else ConversionState()

    def to(self, *args, **kwargs):
        self.state.to_calls.append((args, kwargs))
        return RouteTensorSpy(
            self.tensor.to(*args, **kwargs), self.state)

    def tolist(self):
        self.state.tolist_calls += 1
        return self.tensor.tolist()

    def view(self, *shape):
        return RouteTensorSpy(self.tensor.view(*shape), self.state)


def route_fixture(tokens):
    if tokens == 1:
        ids = torch.tensor([[7, 3, 9]], dtype=torch.int32)
        # Equal first two weights explicitly exercise stable route-slot ties.
        weights = torch.tensor(
            [[0.25, 0.25, 0.5]], dtype=torch.float64)
    else:
        ids = torch.tensor(
            [[7, 3, 9], [4, 8, 2]], dtype=torch.int64)
        weights = torch.tensor(
            [[0.25, 0.25, 0.5], [0.125, 0.625, 0.25]],
            dtype=torch.float16,
        )
    return ids, weights


def install_fake_experts(module, *, batch):
    calls = []
    if batch:
        def fake_set(raws, x, nthreads=None):
            calls.append((list(raws), nthreads))
            return np.stack([
                np.full_like(x, np.float32(raw), dtype=np.float32)
                for raw in raws
            ])
        module.expert_set_ffn = fake_set
    else:
        def fake_one(raw, x):
            calls.append(raw)
            return np.full_like(x, np.float32(raw), dtype=np.float32)
        module.expert_ffn = fake_one
    return calls


def expected_output(ids, weights, width):
    rows = []
    for id_row, weight_row in zip(ids, weights):
        value = np.float32(0.0)
        for expert, weight in zip(id_row, weight_row):
            value += np.float32(weight) * np.float32(expert)
        rows.append(np.full(width, value, dtype=np.float32))
    return np.stack(rows)


def extract_driver_function(name, namespace):
    tree = ast.parse((HERE / "kimi_run.py").read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == name
    )
    isolated = ast.Module(body=[function], type_ignores=[])
    ast.fix_missing_locations(isolated)
    exec(compile(isolated, str(HERE / "kimi_run.py"), "exec"), namespace)
    return namespace[name]


def extract_moe_infer_lazy(namespace):
    return extract_driver_function("moe_infer_lazy", namespace)


class TraceSpy:
    def __init__(self, enabled):
        self.enabled = enabled
        self.calls = []

    def record(self, step, layer, ids, weights):
        if not self.enabled:
            return
        # Mirror RouterTrace's relevant distinction: lists are consumed
        # directly; tensors would require another materialization.
        rows = (
            weights
            if isinstance(weights, list)
            else weights.view(-1).tolist()
        )
        self.calls.append((step, layer, list(ids), rows))


class FetchSpy:
    def __init__(self):
        self.calls = []
        self.direct_calls = []
        self.direct_attempt = None
        self.eager_calls = []
        self.windowed_calls = []
        self.eager_batch = None

    def fetch_experts(self, layer, ids, dequant):
        self.calls.append((layer, list(ids), dequant))
        return {expert: expert for expert in ids}

    def begin_cuda_direct_pread(self, layer, ids, *, dequant):
        self.direct_calls.append((layer, list(ids), dequant))
        if self.direct_attempt is not None:
            return self.direct_attempt
        return types.SimpleNamespace(
            available=False,
            batch=None,
            fallback_reason="disabled:K3_CUDA_DIRECT_PREAD!=1",
        )

    def begin_layer_groups_eager(self, layer, ids, group_size):
        self.eager_calls.append((layer, list(ids), group_size))
        return self.eager_batch

    def begin_layer_groups_windowed(
            self, layer, ids, group_size, window_groups,
            completion_order=False):
        self.windowed_calls.append(
            (
                layer, list(ids), group_size, window_groups,
                completion_order,
            )
        )
        return self.eager_batch

    @staticmethod
    def cuda_direct_pread_status():
        return {"enabled": False, "pool": None}


class FakeDirectLease:
    def __init__(self, eid):
        self.eid = eid


class FakeDirectBatch:
    def __init__(self, eids):
        self.eids = list(eids)
        self.entered = 0
        self.exited = 0
        self.taken = []

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, exc_type, exc, tb):
        self.exited += 1
        return False

    def take(self, eid):
        self.taken.append(eid)
        return FakeDirectLease(eid)


class FakeEagerBatch:
    def __init__(self, eids, group_size):
        self.eids = list(eids)
        self.group_size = int(group_size)
        self.entered = 0
        self.exited = 0
        self.iterated = []

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, exc_type, exc, tb):
        self.exited += 1
        return False

    def __iter__(self):
        for start in range(0, len(self.eids), self.group_size):
            group = self.eids[start:start + self.group_size]
            self.iterated.extend(group)
            yield group, {expert: expert for expert in group}

    @staticmethod
    def snapshot():
        return {"wait_ns": 1_000_000}


def driver_namespace(*, fast, trace_enabled, backend):
    fetch = FetchSpy()
    trace = TraceSpy(trace_enabled)
    pilot = types.SimpleNamespace(
        enabled=lambda: False,
        on_actual=lambda *_args: None,
    )
    namespace = {
        "_step_ctx": {"layer": 17, "step": 23},
        "routing_records": routing_records,
        "FAST_MOE": fast,
        # ``moe_infer_lazy`` is extracted from the production module for these
        # portability tests.  Mirror the production default so newly added
        # opt-in adaptive pruning telemetry stays inert in the exact fixture.
        "ADAPTIVE_PRUNING": None,
        "ADAPTIVE_ROUTE_STATS": {},
        "w3_activation_capture": types.SimpleNamespace(
            CAPTURE=types.SimpleNamespace(enabled=False)
        ),
        "EXPERT_SEL": {"layer_calls": 0, "uniq": 0, "pos": 0},
        "_LAST_SEL": {},
        "pilot": pilot,
        "GROUPED_MOE_ACTIVE": False,
        "CUDA_GROUPED_ACTIVE": False,
        "CUDA_GROUP_SIZE": 0,
        "CUDA_PREFILL_GROUPED_ACTIVE": False,
        "CUDA_PREFILL_GROUP_SIZE": 4,
        "CUDA_PREFILL_SLOTS": 2,
        "grouped_moe": types.SimpleNamespace(try_infer=lambda *_args: None),
        "fetch_v2": fetch,
        "metal_moe": object(),
        "time": time,
        "k3loader": fetch,
        "_issue_next_expert_prefetch": lambda _layer: None,
        "TIMES": {"expert_fetch": 0.0, "moe_kernel": 0.0},
        "TRACE": trace,
        "_MOE_FN": backend,
        "_CPU_MOE_FN": backend,
        "_CUDA_MOE_ACTIVE": False,
        "_CUDA_MODEL_KEY": "/synthetic/model:4:2",
        "cuda_moe": None,
        "DEV": torch.device("cpu"),
        "PROFILE": False,
        "_device_synchronize": lambda: None,
        "_disable_cuda_moe": lambda _reason: None,
        "_slow_moe_infer": lambda *_args: "slow-result",
        "set_param": lambda *_args: None,
        "torch": torch,
        "_orig_moe_infer": lambda *_args: "slow-result",
    }
    return namespace, fetch, trace


class RoutingRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fast = load_native_module("fast_moe.py")
        cls.batch = load_native_module("fast_moe_batch.py")

    def check_backend(self, module, tokens, *, batch):
        ids_tensor, weights_tensor = route_fixture(tokens)
        expected_ids = ids_tensor.tolist()
        expected_weights = weights_tensor.to(torch.float32).tolist()
        raw = {
            expert: expert
            for row in expected_ids
            for expert in row
        }
        x = torch.ones((tokens, 4), dtype=torch.float32)

        ids = RouteTensorSpy(ids_tensor)
        weights = RouteTensorSpy(weights_tensor)
        rows = ids.tolist()
        record = routing_records.materialize(
            ids, weights, ids=rows)
        self.assertIs(record["ids"], rows)
        self.assertEqual(record["ids"], expected_ids)
        self.assertEqual(record["weights"], expected_weights)
        self.assertEqual(ids.state.tolist_calls, 1)
        self.assertEqual(weights.state.tolist_calls, 1)
        self.assertEqual(len(weights.state.to_calls), 1)
        self.assertEqual(weights.state.to_calls[0][0], (torch.float32,))

        calls = install_fake_experts(module, batch=batch)
        if batch:
            got = module.moe_infer_fast(
                x, ids, weights, raw, nthreads=3,
                routing_record=record)
            self.assertEqual(
                calls,
                [(row, 3) for row in expected_ids],
            )
        else:
            got = module.moe_infer_fast(
                x, ids, weights, raw, routing_record=record)
            self.assertEqual(
                calls,
                [expert for row in expected_ids for expert in row],
            )
        # The backend consumed the exact lists without touching either route
        # tensor again.
        self.assertEqual(ids.state.tolist_calls, 1)
        self.assertEqual(weights.state.tolist_calls, 1)
        self.assertEqual(len(weights.state.to_calls), 1)
        np.testing.assert_array_equal(
            got.numpy(),
            expected_output(expected_ids, expected_weights, x.shape[1]),
        )

        # Omit the record to prove the longstanding public call remains valid.
        legacy_ids = RouteTensorSpy(ids_tensor)
        legacy_weights = RouteTensorSpy(weights_tensor)
        calls.clear()
        if batch:
            legacy = module.moe_infer_fast(
                x, legacy_ids, legacy_weights, raw, 5)
            self.assertEqual(calls, [(row, 5) for row in expected_ids])
        else:
            legacy = module.moe_infer_fast(
                x, legacy_ids, legacy_weights, raw)
            self.assertEqual(
                calls,
                [expert for row in expected_ids for expert in row],
            )
        self.assertEqual(legacy_ids.state.tolist_calls, 1)
        self.assertEqual(legacy_weights.state.tolist_calls, 1)
        self.assertEqual(len(legacy_weights.state.to_calls), 1)
        self.assertTrue(torch.equal(got, legacy))

    def test_fast_moe_record_n1_and_n2(self):
        for tokens in (1, 2):
            with self.subTest(tokens=tokens):
                self.check_backend(self.fast, tokens, batch=False)

    def test_fast_moe_batch_record_n1_and_n2(self):
        for tokens in (1, 2):
            with self.subTest(tokens=tokens):
                self.check_backend(self.batch, tokens, batch=True)

    def test_driver_one_conversion_trace_off_and_on(self):
        for tokens in (1, 2):
            for trace_enabled in (False, True):
                with self.subTest(tokens=tokens, trace=trace_enabled):
                    ids_tensor, weights_tensor = route_fixture(tokens)
                    ids = RouteTensorSpy(ids_tensor)
                    weights = RouteTensorSpy(weights_tensor)
                    captured = []

                    def backend(
                            x, topk_ids, topk_weight, raw,
                            routing_record=None):
                        captured.append(
                            (x, topk_ids, topk_weight, raw, routing_record))
                        return "fast-result"

                    namespace, fetch, trace = driver_namespace(
                        fast=True,
                        trace_enabled=trace_enabled,
                        backend=backend,
                    )
                    infer = extract_moe_infer_lazy(namespace)
                    marker = object()
                    self.assertEqual(
                        infer(None, marker, ids, weights), "fast-result")
                    self.assertEqual(ids.state.tolist_calls, 1)
                    self.assertEqual(weights.state.tolist_calls, 1)
                    self.assertEqual(len(weights.state.to_calls), 1)
                    record = captured[0][4]
                    self.assertEqual(record["ids"], ids_tensor.tolist())
                    self.assertEqual(
                        record["weights"],
                        weights_tensor.to(torch.float32).tolist(),
                    )
                    self.assertEqual(
                        fetch.calls,
                        [(
                            17,
                            sorted(set(ids_tensor.view(-1).tolist())),
                            False,
                        )],
                    )
                    if trace_enabled:
                        self.assertEqual(len(trace.calls), 1)
                        self.assertIs(trace.calls[0][3], record["weights"])
                    else:
                        self.assertEqual(trace.calls, [])

    def test_driver_backend_failure_propagates_without_reconversion(self):
        ids_tensor, weights_tensor = route_fixture(2)
        ids = RouteTensorSpy(ids_tensor)
        weights = RouteTensorSpy(weights_tensor)
        records = []

        class BackendFailure(RuntimeError):
            pass

        def backend(
                _x, _ids, _weights, _raw, routing_record=None):
            records.append(routing_record)
            raise BackendFailure("expected backend failure")

        namespace, fetch, trace = driver_namespace(
            fast=True, trace_enabled=True, backend=backend)
        infer = extract_moe_infer_lazy(namespace)
        with self.assertRaisesRegex(BackendFailure, "expected backend"):
            infer(None, object(), ids, weights)
        self.assertEqual(ids.state.tolist_calls, 1)
        self.assertEqual(weights.state.tolist_calls, 1)
        self.assertEqual(len(weights.state.to_calls), 1)
        self.assertEqual(len(records), 1)
        self.assertIs(trace.calls[0][3], records[0]["weights"])
        self.assertEqual(len(fetch.calls), 1)

    def test_cuda_cache_hits_skip_fetch_and_keep_layer_identity(self):
        ids_tensor, weights_tensor = route_fixture(1)
        ids = RouteTensorSpy(ids_tensor)
        weights = RouteTensorSpy(weights_tensor)
        backend_calls = []
        cache_calls = []

        def backend(
                x, topk_ids, topk_weight, raw, routing_record=None,
                *, layer_index, model_key):
            backend_calls.append((
                x, topk_ids, topk_weight, raw, routing_record,
                layer_index, model_key,
            ))
            return "cuda-result"

        namespace, fetch, _trace = driver_namespace(
            fast=True, trace_enabled=False, backend=backend)
        namespace["_CUDA_MOE_ACTIVE"] = True
        namespace["DEV"] = torch.device("cuda:1")
        namespace["cuda_moe"] = types.SimpleNamespace(
            missing_experts=lambda layer, experts, device, model_key=None: (
                cache_calls.append((
                    layer, list(experts), device, model_key
                ))
                or [3, 9]
            )
        )
        infer = extract_moe_infer_lazy(namespace)
        self.assertEqual(
            infer(None, object(), ids, weights), "cuda-result")
        self.assertEqual(
            cache_calls,
            [(17, [3, 7, 9], torch.device("cuda:1"),
              "/synthetic/model:4:2")],
        )
        self.assertEqual(fetch.calls, [(17, [3, 9], False)])
        self.assertEqual(set(backend_calls[0][3]), {3, 9})
        self.assertEqual(backend_calls[0][5:], (
            17, "/synthetic/model:4:2"))

    def test_cuda_eager_groups_preserve_route_miss_order_and_skip_full_fetch(self):
        route = [7, 3, 9, 4, 8, 2, 11, 5, 13, 6, 15, 1, 12, 10, 14, 0]
        ids = RouteTensorSpy(torch.tensor([route], dtype=torch.int64))
        weights = RouteTensorSpy(torch.full(
            (1, 16), 1.0 / 16, dtype=torch.float32
        ))
        misses = [expert for slot, expert in enumerate(route) if slot % 4]
        batch = FakeEagerBatch(misses, 4)
        query_calls = []
        grouped_calls = []

        def grouped_backend(
                x, topk_ids, topk_weight, eager_batch,
                routing_record=None, *, layer_index, model_key):
            grouped_calls.append((
                x, topk_ids, topk_weight, eager_batch,
                routing_record, layer_index, model_key,
                list(eager_batch),
            ))
            return "grouped-cuda-result"

        def unexpected_ordinary_backend(*_args, **_kwargs):
            self.fail("ordinary CUDA backend ran instead of eager grouping")

        namespace, fetch, _trace = driver_namespace(
            fast=True,
            trace_enabled=False,
            backend=unexpected_ordinary_backend,
        )
        fetch.eager_batch = batch
        namespace.update({
            "_CUDA_MOE_ACTIVE": True,
            "CUDA_GROUPED_ACTIVE": True,
            "CUDA_GROUP_SIZE": 4,
            "DEV": torch.device("cuda:0"),
            "cuda_moe": types.SimpleNamespace(
                missing_experts=lambda layer, experts, device,
                model_key=None: (
                    query_calls.append((
                        layer, list(experts), device, model_key
                    )) or list(misses)
                ),
                moe_infer_grouped=grouped_backend,
                note_direct_pread_fallback=lambda *_args: self.fail(
                    "direct-pread fallback ran during eager grouping"
                ),
            ),
        })

        infer = extract_moe_infer_lazy(namespace)
        x = torch.ones((1, 4), dtype=torch.float32)
        self.assertEqual(
            infer(None, x, ids, weights), "grouped-cuda-result"
        )
        self.assertEqual(
            query_calls,
            [(17, route, torch.device("cuda:0"),
              "/synthetic/model:4:2")],
        )
        self.assertEqual(fetch.eager_calls, [(17, misses, 4)])
        self.assertEqual(fetch.windowed_calls, [])
        self.assertEqual(fetch.calls, [])
        self.assertEqual(fetch.direct_calls, [])
        self.assertEqual((batch.entered, batch.exited), (1, 1))
        self.assertEqual(batch.iterated, misses)
        self.assertEqual(grouped_calls[0][5:7], (
            17, "/synthetic/model:4:2"
        ))
        self.assertEqual(
            [expert for group, _raw in grouped_calls[0][7]
             for expert in group],
            misses,
        )

    def test_cuda_prefill_groups_unique_union_and_skip_full_fetch(self):
        first = list(range(16))
        second = list(range(8, 24))
        ids = RouteTensorSpy(torch.tensor([first, second], dtype=torch.int64))
        weights = RouteTensorSpy(torch.full(
            (2, 16), 1.0 / 16, dtype=torch.float32
        ))
        union = sorted(set(first + second))
        misses = [expert for expert in union if expert % 3]
        batch = FakeEagerBatch(misses, 4)
        grouped_calls = []

        def prefill_backend(
                x, topk_ids, topk_weight, eager_batch,
                routing_record=None, *, layer_index, model_key):
            grouped_calls.append((
                x, topk_ids, topk_weight, eager_batch,
                routing_record, layer_index, model_key,
            ))
            return "prefill-grouped-result"

        namespace, fetch, _trace = driver_namespace(
            fast=True,
            trace_enabled=False,
            backend=lambda *_args, **_kwargs: self.fail(
                "ordinary backend ran instead of prefill grouping"
            ),
        )
        fetch.eager_batch = batch
        namespace.update({
            "_CUDA_MOE_ACTIVE": True,
            "CUDA_PREFILL_GROUPED_ACTIVE": True,
            "CUDA_PREFILL_GROUP_SIZE": 4,
            "DEV": torch.device("cuda:0"),
            "cuda_moe": types.SimpleNamespace(
                missing_experts=lambda _layer, experts, _device,
                model_key=None: [
                    expert for expert in experts if expert in misses
                ],
                moe_infer_prefill_grouped=prefill_backend,
            ),
        })

        infer = extract_moe_infer_lazy(namespace)
        x = torch.ones((2, 4), dtype=torch.float32)
        self.assertEqual(
            infer(None, x, ids, weights), "prefill-grouped-result"
        )
        self.assertEqual(fetch.eager_calls, [])
        self.assertEqual(
            fetch.windowed_calls, [(17, misses, 4, 2, False)]
        )
        self.assertEqual(fetch.calls, [])
        self.assertEqual(fetch.direct_calls, [])
        self.assertEqual((batch.entered, batch.exited), (1, 1))
        self.assertEqual(grouped_calls[0][5:7], (
            17, "/synthetic/model:4:2"
        ))

    def test_cuda_eager_failure_cpu_retry_schedules_and_traces_once(self):
        route = [7, 3, 9, 4, 8, 2, 11, 5, 13, 6, 15, 1, 12, 10, 14, 0]
        ids = RouteTensorSpy(torch.tensor([route], dtype=torch.int64))
        weights = RouteTensorSpy(torch.full(
            (1, 16), 1.0 / 16, dtype=torch.float32
        ))
        misses = route[::2]
        batch = FakeEagerBatch(misses, 4)
        cpu_calls = []
        scheduled = []

        def cpu_backend(
                _x, _ids, _weights, raw, routing_record=None):
            cpu_calls.append((raw, routing_record))
            return "cpu-after-grouped-failure"

        def failing_grouped(*_args, **_kwargs):
            raise RuntimeError("synthetic grouped failure")

        namespace, fetch, trace = driver_namespace(
            fast=True,
            trace_enabled=True,
            backend=cpu_backend,
        )
        fetch.eager_batch = batch
        namespace.update({
            "_CUDA_MOE_ACTIVE": True,
            "CUDA_GROUPED_ACTIVE": True,
            "CUDA_GROUP_SIZE": 4,
            "DEV": torch.device("cuda:0"),
            "_issue_next_expert_prefetch": scheduled.append,
            "cuda_moe": types.SimpleNamespace(
                missing_experts=lambda *_args, **_kwargs: list(misses),
                moe_infer_grouped=failing_grouped,
            ),
        })

        def disable(_reason):
            namespace["_CUDA_MOE_ACTIVE"] = False

        namespace["_disable_cuda_moe"] = disable
        infer = extract_moe_infer_lazy(namespace)
        x = torch.ones((1, 4), dtype=torch.float32)
        self.assertEqual(
            infer(None, x, ids, weights),
            "cpu-after-grouped-failure",
        )
        self.assertEqual(fetch.calls, [(17, sorted(route), False)])
        self.assertEqual(len(cpu_calls), 1)
        self.assertEqual((batch.entered, batch.exited), (1, 1))
        self.assertEqual(scheduled, [17])
        self.assertEqual(len(trace.calls), 1)

    def test_cuda_direct_batch_maps_misses_to_leases_without_raw_fetch(self):
        ids_tensor, weights_tensor = route_fixture(1)
        ids = RouteTensorSpy(ids_tensor)
        weights = RouteTensorSpy(weights_tensor)
        captured = []
        fallbacks = []

        def backend(
                _x, _ids, _weights, raw, routing_record=None,
                *, layer_index, model_key):
            captured.append((raw, routing_record, layer_index, model_key))
            return "direct-result"

        namespace, fetch, _trace = driver_namespace(
            fast=True, trace_enabled=False, backend=backend
        )
        batch = FakeDirectBatch([3, 9])
        fetch.direct_attempt = types.SimpleNamespace(
            available=True, batch=batch, fallback_reason=None
        )
        namespace["_CUDA_MOE_ACTIVE"] = True
        namespace["DEV"] = torch.device("cuda:0")
        namespace["cuda_moe"] = types.SimpleNamespace(
            missing_experts=lambda *_args, **_kwargs: [3, 9],
            note_direct_pread_fallback=lambda _device, reason: (
                fallbacks.append(reason)
            ),
        )

        infer = extract_moe_infer_lazy(namespace)
        self.assertEqual(
            infer(None, object(), ids, weights), "direct-result"
        )
        self.assertEqual(fetch.calls, [])
        self.assertEqual(fetch.direct_calls, [(17, [3, 9], False)])
        self.assertEqual(batch.taken, [3, 9])
        self.assertEqual((batch.entered, batch.exited), (1, 1))
        self.assertEqual(fallbacks, [])
        self.assertEqual(
            {eid: lease.eid for eid, lease in captured[0][0].items()},
            {3: 3, 9: 9},
        )

    def test_cuda_direct_fallback_reason_uses_ordinary_fetch(self):
        ids_tensor, weights_tensor = route_fixture(1)
        ids = RouteTensorSpy(ids_tensor)
        weights = RouteTensorSpy(weights_tensor)
        fallbacks = []

        namespace, fetch, _trace = driver_namespace(
            fast=True,
            trace_enabled=False,
            backend=lambda *_args, **_kwargs: "fallback-result",
        )
        namespace["_CUDA_MOE_ACTIVE"] = True
        namespace["DEV"] = torch.device("cuda:0")
        namespace["cuda_moe"] = types.SimpleNamespace(
            missing_experts=lambda *_args, **_kwargs: [3, 9],
            note_direct_pread_fallback=lambda _device, reason: (
                fallbacks.append(reason)
            ),
        )
        infer = extract_moe_infer_lazy(namespace)
        self.assertEqual(
            infer(None, object(), ids, weights), "fallback-result"
        )
        self.assertEqual(fetch.calls, [(17, [3, 9], False)])
        self.assertEqual(
            fallbacks, ["disabled:K3_CUDA_DIRECT_PREAD!=1"]
        )

    def test_cuda_direct_failure_refetches_complete_raw_for_cpu(self):
        ids_tensor, weights_tensor = route_fixture(1)
        ids = RouteTensorSpy(ids_tensor)
        weights = RouteTensorSpy(weights_tensor)
        cpu_calls = []

        def failing_cuda(*_args, **_kwargs):
            raise RuntimeError("synthetic direct upload failure")

        namespace, fetch, _trace = driver_namespace(
            fast=True, trace_enabled=False, backend=failing_cuda
        )
        batch = FakeDirectBatch([3, 9])
        fetch.direct_attempt = types.SimpleNamespace(
            available=True, batch=batch, fallback_reason=None
        )
        namespace["_CUDA_MOE_ACTIVE"] = True
        namespace["DEV"] = torch.device("cuda:0")
        namespace["cuda_moe"] = types.SimpleNamespace(
            missing_experts=lambda *_args, **_kwargs: [3, 9],
            note_direct_pread_fallback=lambda *_args: None,
        )

        def disable(_reason):
            namespace["_CUDA_MOE_ACTIVE"] = False

        def cpu_backend(
                _x, _ids, _weights, raw, routing_record=None):
            cpu_calls.append((raw, routing_record))
            return "cpu-result"

        namespace["_disable_cuda_moe"] = disable
        namespace["_CPU_MOE_FN"] = cpu_backend
        infer = extract_moe_infer_lazy(namespace)
        self.assertEqual(infer(None, object(), ids, weights), "cpu-result")
        self.assertEqual(batch.taken, [3, 9])
        self.assertEqual((batch.entered, batch.exited), (1, 1))
        # CPU gets complete route, not direct miss leases.
        self.assertEqual(fetch.calls, [(17, [3, 7, 9], False)])
        self.assertEqual(set(cpu_calls[0][0]), {3, 7, 9})

    def test_cuda_failure_refetches_complete_route_for_cpu(self):
        ids_tensor, weights_tensor = route_fixture(1)
        ids = RouteTensorSpy(ids_tensor)
        weights = RouteTensorSpy(weights_tensor)
        cpu_calls = []

        def failing_cuda(*_args, **_kwargs):
            raise RuntimeError("synthetic launch failure")

        namespace, fetch, _trace = driver_namespace(
            fast=True, trace_enabled=False, backend=failing_cuda)
        namespace["_CUDA_MOE_ACTIVE"] = True
        namespace["DEV"] = torch.device("cuda:0")
        namespace["cuda_moe"] = types.SimpleNamespace(
            missing_experts=lambda *_args, **_kwargs: []
        )

        def disable(_reason):
            namespace["_CUDA_MOE_ACTIVE"] = False

        def cpu_backend(
                _x, _ids, _weights, raw, routing_record=None):
            cpu_calls.append((raw, routing_record))
            return "cpu-result"

        namespace["_disable_cuda_moe"] = disable
        namespace["_CPU_MOE_FN"] = cpu_backend
        infer = extract_moe_infer_lazy(namespace)
        self.assertEqual(infer(None, object(), ids, weights), "cpu-result")
        # The all-hit CUDA query does no initial read. Once CUDA fails, the
        # complete unique route—not a partial miss set—is fetched for CPU.
        self.assertEqual(fetch.calls, [(17, [3, 7, 9], False)])
        self.assertEqual(len(cpu_calls), 1)
        self.assertEqual(ids.state.tolist_calls, 1)
        self.assertEqual(weights.state.tolist_calls, 1)

    def test_cuda_cache_query_failure_uses_complete_cpu_route(self):
        ids_tensor, weights_tensor = route_fixture(1)
        ids = RouteTensorSpy(ids_tensor)
        weights = RouteTensorSpy(weights_tensor)
        cpu_calls = []

        def cpu_backend(
                _x, _ids, _weights, raw, routing_record=None):
            cpu_calls.append((raw, routing_record))
            return "cpu-after-query-failure"

        namespace, fetch, _trace = driver_namespace(
            fast=True, trace_enabled=False, backend=cpu_backend)
        namespace["_CUDA_MOE_ACTIVE"] = True
        namespace["DEV"] = torch.device("cuda:0")

        def query_failure(*_args, **_kwargs):
            raise RuntimeError("synthetic cache corruption")

        namespace["cuda_moe"] = types.SimpleNamespace(
            missing_experts=query_failure)

        def disable(_reason):
            namespace["_CUDA_MOE_ACTIVE"] = False

        namespace["_disable_cuda_moe"] = disable
        infer = extract_moe_infer_lazy(namespace)
        self.assertEqual(
            infer(None, object(), ids, weights),
            "cpu-after-query-failure",
        )
        self.assertEqual(fetch.calls, [(17, [3, 7, 9], False)])
        self.assertEqual(len(cpu_calls), 1)

    def test_slow_reference_moves_weights_to_activation_device(self):
        moves = []
        installed = []

        class Weight:
            def __init__(self, name):
                self.name = name

            def to(self, *, device, dtype):
                moves.append((self.name, device, dtype))
                return ("moved", self.name, device, dtype)

        namespace = {
            "set_param": lambda expert, name, value: installed.append(
                (expert, name, value)
            ),
            "_orig_moe_infer": lambda *_args: "reference-result",
            "torch": torch,
        }
        infer = extract_driver_function("_slow_moe_infer", namespace)
        experts = {5: object(), 8: object()}
        owner = types.SimpleNamespace(experts=experts)
        raw = {
            expert: {
                name: Weight(f"{expert}.{name}")
                for name in ("w1", "w2", "w3")
            }
            for expert in experts
        }
        x = types.SimpleNamespace(
            device=torch.device("cuda:1"),
            dtype=torch.float16,
        )
        self.assertEqual(
            infer(owner, x, object(), object(), raw, [5, 8]),
            "reference-result",
        )
        self.assertEqual(len(moves), 6)
        self.assertTrue(all(
            device == torch.device("cuda:1") and dtype == torch.float16
            for _name, device, dtype in moves
        ))
        # Six installed weights followed by six meta releases.
        self.assertEqual(len(installed), 12)

    def test_slow_reference_cleans_partial_install_after_copy_failure(self):
        installed = []
        copy_calls = []

        class Weight:
            def to(self, *, device, dtype):
                copy_calls.append((device, dtype))
                if len(copy_calls) == 2:
                    raise RuntimeError("synthetic accelerator OOM")
                return self

        namespace = {
            "set_param": lambda expert, name, value: installed.append(
                (expert, name, value)
            ),
            "_orig_moe_infer": lambda *_args: self.fail(
                "reference inference ran after a failed weight copy"
            ),
            "torch": torch,
        }
        infer = extract_driver_function("_slow_moe_infer", namespace)
        experts = {5: object(), 8: object()}
        owner = types.SimpleNamespace(experts=experts)
        raw = {
            expert: {name: Weight() for name in ("w1", "w2", "w3")}
            for expert in experts
        }
        x = types.SimpleNamespace(
            device=torch.device("cuda:0"), dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "synthetic accelerator OOM"):
            infer(owner, x, object(), object(), raw, [5, 8])
        released = [
            (expert, name)
            for expert, name, value in installed
            if isinstance(value, torch.Tensor) and value.device.type == "meta"
        ]
        self.assertEqual(
            released,
            [
                (experts[expert], f"{name}.weight")
                for expert in (5, 8)
                for name in ("w1", "w2", "w3")
            ],
        )

    def test_cuda_startup_respects_kill_switch_and_dtype_gate(self):
        available_calls = []
        fake_cuda = types.SimpleNamespace(
            available=lambda device: (
                available_calls.append(device) or True
            ),
            describe=lambda _device: "qualified fake CUDA",
            moe_infer=object(),
        )

        def run(*, fast, dtype):
            disabled = []
            namespace = {
                "cuda_moe": None,
                "_MOE_FN": object(),
                "_CUDA_MOE_ACTIVE": False,
                "FAST_MOE": fast,
                "_disable_cuda_moe": disabled.append,
                "DEV": types.SimpleNamespace(type="cuda"),
                "DT": dtype,
                "torch": torch,
                "print": lambda *_args, **_kwargs: None,
            }
            activate = extract_driver_function(
                "_activate_cuda_moe", namespace)
            with mock.patch.dict(sys.modules, {"cuda_moe": fake_cuda}):
                activate()
            return namespace, disabled

        namespace, disabled = run(fast=False, dtype=torch.float32)
        self.assertEqual(disabled, ["K3_FAST_MOE=0"])
        self.assertFalse(namespace["_CUDA_MOE_ACTIVE"])
        self.assertEqual(available_calls, [])

        namespace, disabled = run(fast=True, dtype=torch.float16)
        self.assertEqual(len(disabled), 1)
        self.assertIn("requires fp32", disabled[0])
        self.assertFalse(namespace["_CUDA_MOE_ACTIVE"])
        self.assertEqual(available_calls, [])

        namespace, disabled = run(fast=True, dtype=torch.float32)
        self.assertEqual(disabled, [])
        self.assertTrue(namespace["_CUDA_MOE_ACTIVE"])
        self.assertIs(namespace["_MOE_FN"], fake_cuda.moe_infer)
        self.assertEqual(len(available_calls), 1)

    def test_disable_cuda_restores_cpu_backend_state(self):
        disabled = []
        messages = []
        cpu_backend = object()
        namespace = {
            "_CUDA_MOE_ACTIVE": True,
            "_CUDA_MOE_FALLBACK_REPORTED": False,
            "MOE_BACKEND": "cuda",
            "_MOE_FN": object(),
            "FAST_MOE": True,
            "_CPU_MOE_FN": cpu_backend,
            "cuda_moe": types.SimpleNamespace(
                disable=lambda device, reason: disabled.append(
                    (device, reason)
                )
            ),
            "DEV": torch.device("cuda:2"),
            "print": lambda message, **_kwargs: messages.append(message),
        }
        disable = extract_driver_function("_disable_cuda_moe", namespace)
        disable("synthetic failure")
        self.assertFalse(namespace["_CUDA_MOE_ACTIVE"])
        self.assertEqual(namespace["MOE_BACKEND"], "cpu")
        self.assertIs(namespace["_MOE_FN"], cpu_backend)
        self.assertTrue(namespace["FAST_MOE"])
        self.assertEqual(
            disabled,
            [(torch.device("cuda:2"), "synthetic failure")],
        )
        self.assertEqual(len(messages), 1)

    def test_cuda_runtime_status_reports_backend_cache_and_allocator(self):
        class FakeCuda:
            @staticmethod
            def memory_allocated(_device):
                return 11

            @staticmethod
            def memory_reserved(_device):
                return 22

            @staticmethod
            def max_memory_allocated(_device):
                return 33

            @staticmethod
            def max_memory_reserved(_device):
                return 44

        namespace = {
            "_MOE_BACKEND_EXPLICIT": "cuda",
            "MOE_BACKEND": "cuda",
            "_CUDA_MOE_ACTIVE": True,
            "_CUDA_MOE_DISABLE_REASON": None,
            "cuda_moe": types.SimpleNamespace(
                stats=lambda device: {
                    "device": str(device),
                    "enabled": True,
                    "reason": None,
                    "budget_ready": True,
                    "capacity": 1472,
                    "calls": 92,
                    "routes": 1472,
                }
            ),
            "DEV": types.SimpleNamespace(type="cuda", __str__=lambda: "cuda:0"),
            "torch": types.SimpleNamespace(cuda=FakeCuda()),
        }
        status = extract_driver_function(
            "_cuda_moe_runtime_status", namespace
        )()
        self.assertTrue(status["active"])
        self.assertEqual(status["requested_backend"], "cuda")
        self.assertEqual(status["selected_backend"], "cuda")
        self.assertEqual(status["capacity"], 1472)
        self.assertEqual(status["memory_allocated"], 11)
        self.assertEqual(status["memory_reserved"], 22)
        self.assertEqual(status["max_memory_allocated"], 33)
        self.assertEqual(status["max_memory_reserved"], 44)

    def test_cuda_runtime_status_preserves_import_failure_reason(self):
        namespace = {
            "_MOE_BACKEND_EXPLICIT": "cuda",
            "MOE_BACKEND": "cpu",
            "_CUDA_MOE_ACTIVE": False,
            "_CUDA_MOE_DISABLE_REASON": "ImportError: synthetic",
            "cuda_moe": None,
            "DEV": types.SimpleNamespace(type="cpu"),
            "torch": torch,
        }
        status = extract_driver_function(
            "_cuda_moe_runtime_status", namespace
        )()
        self.assertFalse(status["active"])
        self.assertEqual(status["selected_backend"], "cpu")
        self.assertEqual(status["reason"], "ImportError: synthetic")

    def test_cuda_runtime_status_is_emitted_on_success_and_error(self):
        source = (HERE / "kimi_run.py").read_text(encoding="utf-8")
        self.assertEqual(
            source.count('"cuda_moe": _cuda_moe_runtime_status()'),
            2,
        )

    def test_slow_fallback_retains_trace_off_and_on_behavior(self):
        for trace_enabled in (False, True):
            with self.subTest(trace=trace_enabled):
                ids_tensor, weights_tensor = route_fixture(1)
                ids = RouteTensorSpy(ids_tensor)
                weights = RouteTensorSpy(weights_tensor)

                def forbidden_backend(*_args, **_kwargs):
                    raise AssertionError(
                        "fast backend called from slow fallback")

                namespace, fetch, trace = driver_namespace(
                    fast=False,
                    trace_enabled=trace_enabled,
                    backend=forbidden_backend,
                )
                infer = extract_moe_infer_lazy(namespace)
                owner = types.SimpleNamespace(
                    experts={
                        expert: object()
                        for expert in ids_tensor.view(-1).tolist()
                    }
                )
                self.assertEqual(
                    infer(owner, object(), ids, weights), "slow-result")
                self.assertEqual(ids.state.tolist_calls, 1)
                # TRACE=off retains zero weight materialization. TRACE=on
                # retains the old trace-owned one tolist without an fp32 cast.
                self.assertEqual(
                    weights.state.tolist_calls,
                    1 if trace_enabled else 0,
                )
                self.assertEqual(weights.state.to_calls, [])
                self.assertEqual(
                    len(trace.calls), 1 if trace_enabled else 0)
                self.assertEqual(fetch.calls[0][2], True)

    def test_driver_wiring_has_no_backend_or_platform_branch(self):
        source = (HERE / "kimi_run.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "moe_infer_lazy"
        )
        text = ast.unparse(function)
        self.assertEqual(text.count("topk_ids.tolist()"), 1)
        self.assertIn("routing_records.materialize", text)
        self.assertIn("if FAST_MOE else None", text)
        self.assertIn("routing_record=routing_record", text)
        self.assertNotIn("MOE_BACKEND", text)
        self.assertNotIn("sys.platform", text)
        self.assertNotIn("platform.", text)


if __name__ == "__main__":
    unittest.main()
