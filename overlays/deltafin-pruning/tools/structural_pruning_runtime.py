"""Runtime-only structural pruning hooks for Kimi's MoE block.

Used only by pruning worktree after an explicit ``StructuralPlan``.  It does
not alter model configuration, resident files, or expert files.  Whole-layer
skips remain owned by ``forward_pass`` because spine loading must be skipped
before a decoder layer receives its first call.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from structural_pruning_policy import StructuralPlan


@dataclass
class StructuralRuntime:
    modeling: Any
    plan: StructuralPlan
    step_context: dict[str, int]
    original_forward: Any
    installed: bool = False
    moe_bypass_calls: int = 0
    layer_skip_calls: int = 0
    active_layer_calls: int = 0
    pinned_layer_calls: int = 0
    streamed_spine_read_calls: int = 0
    streamed_spine_read_layers: set[int] = field(default_factory=set)
    shared_mask_calls: int = 0
    shared_mask_elements: int = 0
    layer_sensitivity: dict[int, dict[str, float]] = field(default_factory=dict)

    def status(self) -> dict[str, object]:
        return {
            "active": self.installed,
            "strategy": self.plan.strategy,
            "total_layers": self.plan.total_layers,
            "active_layers": list(self.plan.active_layers),
            "skipped_layers": list(self.plan.skipped_layers),
            "bypass_moe_layers": list(self.plan.bypass_moe_layers),
            "shared_experts_kept": self.plan.shared_experts_kept,
            "moe_bypass_calls": self.moe_bypass_calls,
            "layer_skip_calls": self.layer_skip_calls,
            "active_layer_calls": self.active_layer_calls,
            "pinned_layer_calls": self.pinned_layer_calls,
            "streamed_spine_read_calls": self.streamed_spine_read_calls,
            "streamed_spine_read_layers": sorted(self.streamed_spine_read_layers),
            "shared_mask_calls": self.shared_mask_calls,
            "shared_mask_elements": self.shared_mask_elements,
            "calibration": self.plan.calibration,
            "layer_sensitivity": [
                {"layer": layer, **values}
                for layer, values in sorted(self.layer_sensitivity.items())
            ],
        }

    def _shared_forward(self, shared: Any, x: Any) -> Any:
        """Evaluate 0/1 of K3's two shared MLP partitions.

        K3 constructs the shared MLP with intermediate size ``2 * moe_dim``.
        Partitioning its intermediate vector keeps original gate/up/down values
        for selected partitions, while making this quality-changing operation
        visible and reversible.
        """
        kept = self.plan.shared_experts_kept
        if kept == 0:
            self.shared_mask_calls += 1
            return x.new_zeros(x.shape)
        gate = shared.gate_proj(x)
        up = shared.up_proj(x)
        if shared.config.hidden_act == "situ":
            current = shared.act_fn(torch.cat((gate, up), dim=-1))
        else:
            current = shared.act_fn(gate) * up
        width = int(current.shape[-1])
        if width % 2:
            raise RuntimeError("K3 shared MLP width is not divisible by two")
        if kept == 1:
            current = current.clone()
            current[..., width // 2:] = 0
            self.shared_mask_calls += 1
            self.shared_mask_elements += current.numel() // 2
        return shared.down_proj(current)

    def record_layer_skip(self, layer: int) -> None:
        """Account for a whole decoder-layer bypass before spine I/O starts."""
        if layer not in self.plan.skipped_layers:
            raise RuntimeError(f"attempted structural skip for active layer {layer}")
        self.layer_skip_calls += 1

    def record_active_layer(self, layer: int, *, pinned: bool) -> None:
        if layer not in self.plan.active_layers:
            raise RuntimeError(f"attempted structural compute for skipped layer {layer}")
        self.active_layer_calls += 1
        if pinned:
            self.pinned_layer_calls += 1

    def record_streamed_spine_read(self, layer: int) -> None:
        if layer not in self.plan.active_layers:
            raise RuntimeError(f"attempted spine read for skipped layer {layer}")
        self.streamed_spine_read_calls += 1
        self.streamed_spine_read_layers.add(layer)

    def record_layer_delta(self, layer: int, before: Any, after: Any) -> None:
        """Record calibration-only block output change; never influences output."""
        if not self.plan.calibration:
            raise RuntimeError("layer sensitivity recording requires calibration plan")
        if layer not in self.plan.active_layers:
            raise RuntimeError(f"attempted sensitivity record for skipped layer {layer}")
        before_f = before.detach().float()
        after_f = after.detach().float()
        input_l2 = float(torch.linalg.vector_norm(before_f).item())
        delta_l2 = float(torch.linalg.vector_norm(after_f - before_f).item())
        bucket = self.layer_sensitivity.setdefault(
            layer, {"calls": 0.0, "input_l2_sum": 0.0, "delta_l2_sum": 0.0,
                    "relative_delta_sum": 0.0},
        )
        bucket["calls"] += 1.0
        bucket["input_l2_sum"] += input_l2
        bucket["delta_l2_sum"] += delta_l2
        bucket["relative_delta_sum"] += delta_l2 / max(input_l2, 1e-12)

    def install(self) -> None:
        if self.installed:
            return
        runtime = self
        original = self.original_forward

        def wrapped(block: Any, hidden_states: Any) -> Any:
            layer = int(runtime.step_context.get("layer", -1))
            if layer in runtime.plan.bypass_moe_layers:
                runtime.moe_bypass_calls += 1
                return hidden_states.new_zeros(hidden_states.shape)
            if runtime.plan.shared_experts_kept == 2:
                return original(block, hidden_states)
            shared = getattr(block, "shared_experts", None)
            if shared is None:
                raise RuntimeError("structural shared pruning requires shared_experts")
            previous = shared.forward
            shared.forward = lambda x: runtime._shared_forward(shared, x)
            try:
                return original(block, hidden_states)
            finally:
                shared.forward = previous

        self.modeling.KimiSparseMoeBlock.forward = wrapped
        self.installed = True

    def uninstall(self) -> None:
        if self.installed:
            self.modeling.KimiSparseMoeBlock.forward = self.original_forward
            self.installed = False


def install(
    modeling: Any,
    plan: StructuralPlan | None,
    step_context: dict[str, int],
) -> StructuralRuntime | None:
    """Install hooks only for explicit structural plans."""
    if plan is None:
        return None
    runtime = StructuralRuntime(
        modeling=modeling,
        plan=plan,
        step_context=step_context,
        original_forward=modeling.KimiSparseMoeBlock.forward,
    )
    runtime.install()
    return runtime


__all__ = ["StructuralRuntime", "install"]
