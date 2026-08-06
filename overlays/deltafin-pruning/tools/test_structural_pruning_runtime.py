"""CPU-only behavior tests for structural MoE runtime hooks."""
from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).parent))
from structural_pruning_policy import structural_plan
import structural_pruning_runtime as runtime_module


class _Shared(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_act="silu")
        self.gate_proj = torch.nn.Linear(2, 4, bias=False)
        self.up_proj = torch.nn.Linear(2, 4, bias=False)
        self.down_proj = torch.nn.Linear(4, 2, bias=False)
        self.act_fn = torch.nn.SiLU()
        with torch.no_grad():
            for parameter in self.parameters():
                parameter.fill_(1.0)

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_experts = _Shared()

    def forward(self, hidden):
        return hidden + self.shared_experts(hidden)


class _Modeling:
    KimiSparseMoeBlock = _Block


class StructuralPruningRuntimeTest(unittest.TestCase):
    def setUp(self):
        # ``install`` mutates class forward; restore test fixture each case.
        _Block.forward = self._forward

    @staticmethod
    def _forward(block, hidden):
        return hidden + block.shared_experts(hidden)

    def test_moe_bypass_returns_zero_without_touching_shared(self):
        plan = structural_plan(total_layers=93, moe_bypass_layers=4, mode="structural")
        context = {"layer": plan.bypass_moe_layers[0]}
        runtime = runtime_module.install(_Modeling, plan, context)
        output = _Block()(torch.ones(1, 2))
        self.assertTrue(torch.equal(output, torch.zeros(1, 2)))
        self.assertEqual(runtime.moe_bypass_calls, 1)
        runtime.uninstall()

    def test_shared_zero_and_one_are_explicit(self):
        x = torch.ones(1, 2)
        zero = structural_plan(total_layers=93, active_layers=84, shared_experts_kept=0, mode="structural")
        runtime = runtime_module.install(_Modeling, zero, {"layer": 1})
        self.assertTrue(torch.equal(_Block()(x), x))
        self.assertEqual(runtime.shared_mask_calls, 1)
        runtime.uninstall()

        one = structural_plan(total_layers=93, active_layers=84, shared_experts_kept=1, mode="structural")
        runtime = runtime_module.install(_Modeling, one, {"layer": 1})
        masked = _Block()(x)
        self.assertGreater(runtime.shared_mask_elements, 0)
        runtime.uninstall()
        baseline = _Block()(x)
        self.assertFalse(torch.equal(masked, baseline))

    def test_uninstall_restores_original_forward(self):
        plan = structural_plan(total_layers=93, active_layers=84, mode="structural")
        expected = _Block()(torch.ones(1, 2))
        runtime = runtime_module.install(_Modeling, plan, {"layer": 1})
        self.assertEqual(runtime.status()["total_layers"], 93)
        runtime.uninstall()
        self.assertTrue(torch.equal(_Block()(torch.ones(1, 2)), expected))

    def test_layer_skip_accounting_rejects_active_layer(self):
        plan = structural_plan(total_layers=93, active_layers=84, mode="structural")
        runtime = runtime_module.install(_Modeling, plan, {"layer": 1})
        skipped = plan.skipped_layers[0]
        runtime.record_layer_skip(skipped)
        self.assertEqual(runtime.status()["layer_skip_calls"], 1)
        with self.assertRaisesRegex(RuntimeError, "active layer"):
            runtime.record_layer_skip(plan.active_layers[0])
        runtime.uninstall()

    def test_spine_read_accounting_rejects_skipped_layer(self):
        plan = structural_plan(total_layers=93, active_layers=84, mode="structural")
        runtime = runtime_module.install(_Modeling, plan, {"layer": 1})
        active = plan.active_layers[1]
        runtime.record_active_layer(active, pinned=False)
        runtime.record_streamed_spine_read(active)
        status = runtime.status()
        self.assertEqual(status["active_layer_calls"], 1)
        self.assertEqual(status["streamed_spine_read_layers"], [active])
        with self.assertRaisesRegex(RuntimeError, "skipped layer"):
            runtime.record_streamed_spine_read(plan.skipped_layers[0])
        runtime.uninstall()

    def test_calibration_records_layer_delta_without_changing_plan(self):
        plan = structural_plan(total_layers=93, active_layers=93, calibration=True,
                               mode="structural")
        runtime = runtime_module.install(_Modeling, plan, {"layer": 1})
        runtime.record_layer_delta(1, torch.ones(1, 2), torch.full((1, 2), 2.0))
        row = runtime.status()["layer_sensitivity"][0]
        self.assertEqual(row["layer"], 1)
        self.assertEqual(row["calls"], 1.0)
        self.assertGreater(row["relative_delta_sum"], 0.0)
        runtime.uninstall()


if __name__ == "__main__":
    unittest.main()
