"""Hard quality invariants for the supported Deltafin runtime."""
from __future__ import annotations


_FALSE = {"", "0", "false", "off", "no", "disabled"}
_TRUE = {"1", "true", "on", "yes", "enabled"}


def full_moe_top_k(base_top_k: int, requested: str | None) -> int:
    """Require the model's complete routed-expert count."""
    base_top_k = int(base_top_k)
    if requested is None or not str(requested).strip():
        return base_top_k
    try:
        selected = int(requested)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"K3_MOE_TOP_K must remain {base_top_k}; got {requested!r}"
        ) from exc
    if selected != base_top_k:
        raise ValueError(
            f"K3_MOE_TOP_K={selected} is unsupported: Deltafin's quality "
            f"invariant requires all {base_top_k} routed experts"
        )
    return base_top_k


def pruning_moe_top_k(
    base_top_k: int, requested: str | None, prune_mode: str | None
) -> int:
    """Allow runtime-only routed Top-K reduction in explicit pruning mode.

    This changes model quality. It never deletes expert files and cannot be
    entered accidentally from an exact invocation.
    """
    mode = str(prune_mode or "").strip().lower()
    if mode == "adaptive":
        # Adaptive routing starts from the original Top-16 candidate set.  It
        # chooses a smaller runtime subset inside the gate; config Top-K must
        # therefore remain the unmodified maximum.
        return full_moe_top_k(base_top_k, requested)
    if mode not in {"topk", "structural_topk"}:
        return full_moe_top_k(base_top_k, requested)
    try:
        selected = int(requested or base_top_k)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid K3_MOE_TOP_K={requested!r}") from exc
    if not 1 <= selected <= int(base_top_k):
        raise ValueError(f"K3_MOE_TOP_K must be in [1,{base_top_k}]")
    return selected


def layer_aware_topk_config(
    base_top_k: int,
    noncritical_top_k: str | None,
    critical_layers: str | None,
    prune_mode: str | None,
) -> dict[str, int | tuple[int, ...]] | None:
    """Validate explicit structural layer-aware Top-K pruning.

    Critical layers retain full Top-16. All remaining active layers retain the
    declared smaller prefix of the same upstream Top-16 route ordering. This
    is approximate, runtime-only, and deliberately unavailable to exact mode.
    """
    if str(prune_mode or "").strip().lower() != "structural_layer_topk":
        return None
    try:
        selected = int(noncritical_top_k or 8)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"invalid K3_PRUNE_NONCRITICAL_TOP_K={noncritical_top_k!r}"
        ) from exc
    base_top_k = int(base_top_k)
    if not 1 <= selected < base_top_k:
        raise ValueError(
            f"K3_PRUNE_NONCRITICAL_TOP_K must be in [1,{base_top_k - 1}]"
        )
    raw = str(critical_layers or "").strip()
    if not raw:
        raise ValueError("K3_PRUNE_CRITICAL_TOPK_LAYERS must not be empty")
    try:
        layers = tuple(int(value) for value in raw.split(","))
    except ValueError as exc:
        raise ValueError(
            "K3_PRUNE_CRITICAL_TOPK_LAYERS must be comma-separated integers"
        ) from exc
    if tuple(sorted(set(layers))) != layers:
        raise ValueError("K3_PRUNE_CRITICAL_TOPK_LAYERS must be sorted and unique")
    if any(layer < 0 or layer >= 93 for layer in layers):
        raise ValueError("K3_PRUNE_CRITICAL_TOPK_LAYERS contains an invalid layer")
    return {"default_k": selected, "critical_layers": layers, "max_k": base_top_k}


def adaptive_pruning_config(
    base_top_k: int,
    min_k: str | None,
    mass: str | None,
    prune_mode: str | None,
) -> dict[str, float | int] | None:
    """Validate explicit adaptive Top-K settings without changing exact mode.

    ``mass`` is fraction of raw router score retained from original Top-K
    candidates, rather than a fraction across all 896 sigmoid scores.  This
    keeps its threshold meaningful for Kimi K3's sigmoid gate.
    """
    if str(prune_mode or "").strip().lower() != "adaptive":
        return None
    try:
        selected_min = int(min_k or 2)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid K3_ADAPTIVE_MIN_K={min_k!r}") from exc
    try:
        retained_mass = float(mass or "0.90")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid K3_ADAPTIVE_MASS={mass!r}") from exc
    base_top_k = int(base_top_k)
    if not 1 <= selected_min <= base_top_k:
        raise ValueError(
            f"K3_ADAPTIVE_MIN_K must be in [1,{base_top_k}]"
        )
    if not 0.0 < retained_mass <= 1.0:
        raise ValueError("K3_ADAPTIVE_MASS must be in (0,1]")
    return {"min_k": selected_min, "mass": retained_mass, "max_k": base_top_k}


def require_fp32(
    approximate: str | None,
    dtype: str | None,
) -> None:
    """Reject the former quality-changing activation precision controls."""
    approx = str(approximate or "0").strip().lower()
    if approx in _TRUE:
        raise ValueError(
            "K3_APPROX is unsupported: Deltafin does not trade output "
            "quality for speed"
        )
    if approx not in _FALSE:
        raise ValueError(
            "K3_APPROX must be off/0/false; approximate inference is "
            "unsupported"
        )
    selected_dtype = str(dtype or "fp32").strip().lower()
    if selected_dtype not in {"fp32", "float32"}:
        raise ValueError(
            f"K3_DTYPE={selected_dtype!r} is unsupported: the supported "
            "runtime keeps fp32 activation numerics"
        )


def supported_spine(selected: str) -> str:
    """Allow only spine representations retained by the quality oracle."""
    normalized = str(selected).strip().lower()
    if normalized == "mixed":
        raise ValueError(
            "K3_SPINE=mixed is unsupported: its 4/6-bit research codecs "
            "change target weights and violate Deltafin's quality invariant"
        )
    if normalized not in {"bf16", "int8"}:
        raise ValueError(
            f"unsupported K3_SPINE={selected!r}; expected bf16 or int8"
        )
    return normalized


__all__ = [
    "adaptive_pruning_config",
    "full_moe_top_k",
    "layer_aware_topk_config",
    "pruning_moe_top_k",
    "require_fp32",
    "supported_spine",
]
