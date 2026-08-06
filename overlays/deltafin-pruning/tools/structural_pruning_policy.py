"""Fail-closed planning for approximate K3 structural pruning.

This module owns no model state.  It turns explicit opt-in requests into
deterministic layer/MoE masks, so runners can record exactly what was skipped
without deleting, moving, or rewriting any expert file.  Exact mode never
imports or enables these plans.
"""
from __future__ import annotations

from dataclasses import dataclass


# K3 config in this checkout reports 93 physical decoder layers (0..92).
# Candidate targets deliberately retain user's requested 92/84/72/64 ladder;
# 92 therefore means one physical decoder bypass, not an invented 92-layer
# model baseline.
K3_PHYSICAL_DECODER_LAYERS = 93
# Discovery starts with deliberate large jumps, then bisects a known quality
# boundary.  Permit every physical active-layer count in the explored 16..93
# interval so policy never forces an unjustified equal-step grid.
SUPPORTED_LAYER_COUNTS = tuple(range(16, K3_PHYSICAL_DECODER_LAYERS + 1))
SUPPORTED_MOE_BYPASS_COUNTS = (0, 4, 8, 12, 16, 23)


@dataclass(frozen=True)
class StructuralPlan:
    total_layers: int
    active_layers: tuple[int, ...]
    bypass_moe_layers: tuple[int, ...]
    shared_experts_kept: int
    strategy: str
    calibration: bool = False

    @property
    def skipped_layers(self) -> tuple[int, ...]:
        active = set(self.active_layers)
        return tuple(index for index in range(self.total_layers) if index not in active)


def _int(value: str | int | None, name: str) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _uniform_interior(total_layers: int, count: int) -> tuple[int, ...]:
    """Choose ``count`` spread-out interior layer indexes.

    First and final decoder layers remain active.  Integer arithmetic avoids
    platform-specific float-rounding and cannot duplicate indexes.
    """
    if count < 0 or count > total_layers - 2:
        raise ValueError("requested interior count is out of range")
    return tuple(
        ((ordinal + 1) * (total_layers - 1)) // (count + 1)
        for ordinal in range(count)
    )


def _uniform_candidates(candidates: tuple[int, ...], count: int) -> tuple[int, ...]:
    """Spread a selection across a pre-filtered, ordered candidate set."""
    if count < 0 or count > len(candidates):
        raise ValueError("requested candidate count is out of range")
    return tuple(
        candidates[((ordinal + 1) * (len(candidates) + 1)) // (count + 1) - 1]
        for ordinal in range(count)
    )


def selected_active_layers(total_layers: int, requested_active: str | int) -> tuple[int, ...]:
    requested = _int(requested_active, "K3_PRUNE_ACTIVE_LAYERS")
    if requested not in SUPPORTED_LAYER_COUNTS:
        raise ValueError(
            f"K3_PRUNE_ACTIVE_LAYERS must be one of {SUPPORTED_LAYER_COUNTS}"
        )
    if requested > total_layers:
        raise ValueError("K3_PRUNE_ACTIVE_LAYERS exceeds model layer count")
    skipped = set(_uniform_interior(total_layers, total_layers - requested))
    return tuple(index for index in range(total_layers) if index not in skipped)


def selected_explicit_active_layers(total_layers: int, requested: str) -> tuple[int, ...]:
    """Parse an ordered, explicit active-layer mask without heuristic repair."""
    pieces = [piece.strip() for piece in str(requested).split(",")]
    if not pieces or any(not piece for piece in pieces):
        raise ValueError("K3_PRUNE_LAYER_MASK must be a comma-separated layer list")
    try:
        active = tuple(int(piece) for piece in pieces)
    except ValueError as exc:
        raise ValueError("K3_PRUNE_LAYER_MASK contains a non-integer layer") from exc
    if tuple(sorted(active)) != active or len(set(active)) != len(active):
        raise ValueError("K3_PRUNE_LAYER_MASK must be sorted and unique")
    if len(active) < 16 or len(active) > total_layers:
        raise ValueError("K3_PRUNE_LAYER_MASK must contain 16 through total layer count")
    if active[0] != 0 or active[-1] != total_layers - 1:
        raise ValueError("K3_PRUNE_LAYER_MASK must retain first and final layers")
    if any(index < 0 or index >= total_layers for index in active):
        raise ValueError("K3_PRUNE_LAYER_MASK layer is outside model range")
    return active


def selected_moe_bypass_layers(total_layers: int, requested_bypass: str | int) -> tuple[int, ...]:
    requested = _int(requested_bypass, "K3_PRUNE_MOE_BYPASS_LAYERS")
    if requested not in SUPPORTED_MOE_BYPASS_COUNTS:
        raise ValueError(
            "K3_PRUNE_MOE_BYPASS_LAYERS must be one of "
            f"{SUPPORTED_MOE_BYPASS_COUNTS}"
        )
    return _uniform_interior(total_layers, requested)


def structural_plan(
    *,
    total_layers: int,
    active_layers: str | int = K3_PHYSICAL_DECODER_LAYERS,
    moe_bypass_layers: str | int = 0,
    shared_experts_kept: str | int = 2,
    explicit_active_layers: str | None = None,
    calibration: bool = False,
    mode: str | None = None,
) -> StructuralPlan | None:
    """Return explicit approximate plan, or ``None`` for non-structural mode."""
    selected_mode = str(mode or "").strip().lower()
    if selected_mode not in {"structural", "structural_topk", "structural_layer_topk"}:
        return None
    if total_layers != K3_PHYSICAL_DECODER_LAYERS:
        raise ValueError(
            "structural pruning expects K3's "
            f"{K3_PHYSICAL_DECODER_LAYERS} physical decoder layers, got {total_layers}"
        )
    shared = _int(shared_experts_kept, "K3_PRUNE_SHARED_EXPERTS")
    if shared not in (0, 1, 2):
        raise ValueError("K3_PRUNE_SHARED_EXPERTS must be 0, 1, or 2")
    explicit = str(explicit_active_layers or "").strip()
    active = (
        selected_explicit_active_layers(total_layers, explicit)
        if explicit else selected_active_layers(total_layers, active_layers)
    )
    bypass_count = _int(moe_bypass_layers, "K3_PRUNE_MOE_BYPASS_LAYERS")
    if bypass_count not in SUPPORTED_MOE_BYPASS_COUNTS:
        raise ValueError(
            "K3_PRUNE_MOE_BYPASS_LAYERS must be one of "
            f"{SUPPORTED_MOE_BYPASS_COUNTS}"
        )
    active_interior = tuple(index for index in active if 0 < index < total_layers - 1)
    bypass = _uniform_candidates(active_interior, bypass_count)
    if len(active) == total_layers and not bypass and shared == 2 and not calibration:
        raise ValueError("structural mode needs an explicit pruning change")
    return StructuralPlan(
        total_layers=total_layers,
        active_layers=active,
        bypass_moe_layers=bypass,
        shared_experts_kept=shared,
        strategy=("calibration-v1" if calibration else
                  "explicit-layer-mask-v1" if explicit else "uniform-interior-v1"),
        calibration=bool(calibration),
    )


__all__ = [
    "StructuralPlan",
    "K3_PHYSICAL_DECODER_LAYERS",
    "SUPPORTED_LAYER_COUNTS",
    "SUPPORTED_MOE_BYPASS_COUNTS",
    "selected_active_layers",
    "selected_explicit_active_layers",
    "selected_moe_bypass_layers",
    "structural_plan",
]
