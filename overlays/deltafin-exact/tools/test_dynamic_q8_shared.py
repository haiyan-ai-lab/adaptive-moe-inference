#!/usr/bin/env python3
"""CPU-only contracts for direct-view packed INT8 shared experts."""
import os
import sys
import unittest

import torch
import torch.nn as nn


sys.path.insert(0, os.path.dirname(__file__))
import spine_fast  # noqa: E402


class _Shared(nn.Module):
    def __init__(self, width=8, intermediate=12):
        super().__init__()
        self.gate_proj = nn.Linear(width, intermediate, bias=False)
        self.up_proj = nn.Linear(width, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, width, bias=False)

    def forward(self, hidden):
        return self.down_proj(torch.tanh(self.gate_proj(hidden)) * self.up_proj(hidden))


class _Moe(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_experts = _Shared()


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.block_sparse_moe = _Moe()


class _Backend:
    max_tokens = 2

    @staticmethod
    def supports_tokens(tokens):
        return tokens <= 2

    @staticmethod
    def matmul(hidden, qweight, scale):
        flat = hidden.reshape(-1, hidden.shape[-1])
        output = flat @ (qweight.float() * scale[:, None]).T
        return output.view(*hidden.shape[:-1], qweight.shape[0])

    @staticmethod
    def status():
        return {"name": "reference"}


def _source(index, rows, cols):
    q = (torch.arange(rows * cols, dtype=torch.int32).reshape(rows, cols)
         .remainder(19).sub(9).add(index).to(torch.int8))
    sc = torch.linspace(0.03125 * index, 0.0625 * index, rows, dtype=torch.float16)
    return q, sc


def _pack_for(layer, sources):
    qbuf, scbuf, items = bytearray(), bytearray(), []
    for role in ("gate", "up", "down"):
        q, sc = sources[role]
        qoff, scoff = len(qbuf), len(scbuf) // 2
        qbuf.extend(q.contiguous().reshape(-1).view(torch.uint8).tolist())
        scbuf.extend(sc.contiguous().view(torch.uint8).tolist())
        name = f"block_sparse_moe.shared_experts.{role}_proj.weight"
        items.append((name, "layer." + name, tuple(q.shape), qoff, q.numel(), scoff, q.shape[0]))
    return {
        "lay": {"items": items, "qtotal": len(qbuf), "sctotal": len(scbuf) // 2,
                "oplan": [], "ototal": 0, "other": []},
        "q": qbuf, "sc": scbuf, "other": bytearray(),
    }


class TestDynamicPackedQ8Shared(unittest.TestCase):
    def test_overlap_opt_in_fails_closed_without_cuda(self):
        layer = _Layer()
        state = spine_fast.DynamicQ8State()
        with self.assertRaisesRegex(ValueError, "overlap requires CUDA"):
            spine_fast.install_dynamic_q8_shared(
                layer,
                torch.device("cpu"),
                state,
                _Backend(),
                overlap=True,
            )

    def test_stage_direct_views_are_exact_and_release_after_mlp(self):
        with torch.device("meta"):
            layer = _Layer()
        state = spine_fast.DynamicQ8State()
        controller = spine_fast.install_dynamic_q8_shared(
            layer, torch.device("cpu"), state, _Backend())
        shared = layer.block_sparse_moe.shared_experts
        sources = {
            role: _source(index, *getattr(shared, f"{role}_proj").weight.shape)
            for index, role in enumerate(("gate", "up", "down"), start=1)
        }
        pack = _pack_for(layer, sources)
        spine_fast.apply_pack(
            layer, "layer.", pack, torch.device("cpu"), torch.float32,
            {}, {}, lambda *_args: self.fail("unexpected dense fallback"),
            lambda *_args: self.fail("unexpected resident fallback"))
        hidden = torch.randn(1, 2, 8)
        got = shared(hidden)
        gate = _Backend.matmul(hidden, *sources["gate"])
        up = _Backend.matmul(hidden, *sources["up"])
        expected = _Backend.matmul(torch.tanh(gate) * up, *sources["down"])
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
        self.assertTrue(state.enabled, state.reason)
        self.assertEqual(controller.persistent_weight_bytes, 0)
        self.assertEqual(controller.stage_weight_copy_bytes, 0)
        self.assertGreater(controller.persistent_scale_bytes, 0)
        self.assertGreater(controller.stage_scale_copy_bytes, 0)
        self.assertEqual(controller.packed_project_calls, 3)
        self.assertEqual(controller.stage_bind_count, 1)
        self.assertEqual(controller.stage_release_count, 1)
        self.assertFalse(controller.status()["stage_bound"])

    def test_incomplete_stage_falls_closed_before_forward(self):
        layer = _Layer()
        state = spine_fast.DynamicQ8State()
        controller = spine_fast.install_dynamic_q8_shared(
            layer, torch.device("cpu"), state, _Backend())
        controller.begin_load()
        q, sc = _source(1, 12, 8)
        self.assertFalse(controller.bind_stage(
            q.reshape(-1), sc, {}, object()))
        self.assertFalse(state.enabled)


if __name__ == "__main__":
    unittest.main()
