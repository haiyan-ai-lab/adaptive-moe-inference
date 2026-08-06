#!/usr/bin/env python3
"""Fail-closed manifest/runtime validator for architecture-aware K3 pruning."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


V1_EXPECTED = {
    "mla64_v1": {"active": 64, "mla": 24, "kda": 40, "contract": "MLA_COMPLETE_V1"},
    "chat64_v1": {"active": 64, "mla": 18, "kda": 46, "contract": "CHAT_STABLE_V1"},
    "mla64_earlyguard_v2": {
        "active": 64,
        "mla": 24,
        "kda": 40,
        "contract": "MLA_COMPLETE_EARLYGUARD_V2",
    },
    "mla56_v1": {"active": 56, "mla": 24, "kda": 32, "contract": "MLA_COMPLETE_V1"},
}
MLA56_EXTRA_SKIPS = {8, 17, 18, 20, 21, 66, 70, 77}
CHAT64_EXTRA_SKIPS = {33, 53, 69, 80}
EARLYGUARD_RESTORES = {9, 10}
EARLYGUARD_REPLACEMENT_SKIPS = {66, 77}


def mask_sha256(active_layers: list[int]) -> str:
    payload = ",".join(str(layer) for layer in active_layers).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _ordered_unique_ints(value: Any, label: str, errors: list[str]) -> list[int]:
    if not isinstance(value, list) or not all(isinstance(item, int) for item in value):
        errors.append(f"{label} must be a list of integers")
        return []
    if value != sorted(value):
        errors.append(f"{label} must be sorted")
    if len(value) != len(set(value)):
        errors.append(f"{label} contains duplicates")
    return value


def validate(
    manifest: dict[str, Any],
    profile_name: str,
    *,
    contract: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    profiles = manifest.get("profiles", {})
    accepted = manifest.get("accepted_final_profiles", [])
    if profile_name not in accepted:
        errors.append(f"profile {profile_name!r} is not accepted for final comparison")
    profile = profiles.get(profile_name)
    if not isinstance(profile, dict):
        errors.append(f"profile {profile_name!r} is missing")
        profile = {}

    runtime_layers = int(manifest.get("architecture", {}).get("runtime_layers", 0))
    universe = set(range(runtime_layers))
    active = _ordered_unique_ints(profile.get("active_layers"), "active_layers", errors)
    skipped = _ordered_unique_ints(profile.get("skipped_layers"), "skipped_layers", errors)
    active_set, skipped_set = set(active), set(skipped)
    if active_set & skipped_set:
        errors.append("active_layers and skipped_layers overlap")
    if active_set | skipped_set != universe:
        errors.append("active/skipped layers do not partition the runtime layer universe")

    architecture = manifest.get("architecture", {})
    mla = set(architecture.get("gated_mla_layers", []))
    starts = set(architecture.get("attnres_block_starts", []))
    ends = set(architecture.get("attnres_block_ends", []))
    expected = V1_EXPECTED.get(profile_name)
    if expected:
        if profile.get("architecture_contract") != expected["contract"]:
            errors.append(
                f"architecture contract {profile.get('architecture_contract')!r} "
                f"!= {expected['contract']!r}"
            )
        if len(active) != expected["active"]:
            errors.append(f"active layer count {len(active)} != {expected['active']}")
        mla_count = len(active_set & mla)
        kda_count = len(active_set - mla)
        if mla_count != expected["mla"]:
            errors.append(f"active MLA count {mla_count} != {expected['mla']}")
        if expected["mla"] == len(mla) and not mla <= active_set:
            errors.append("not all 24 MLA layers are active")
        if kda_count != expected["kda"]:
            errors.append(f"active KDA count {kda_count} != {expected['kda']}")
        missing_boundaries = (starts | ends) - active_set
        if missing_boundaries:
            errors.append(f"inactive AttnRes boundaries: {sorted(missing_boundaries)}")

    if profile_name == "mla56_v1" and "mla64_v1" in profiles:
        active64 = set(profiles["mla64_v1"].get("active_layers", []))
        if not active_set < active64:
            errors.append("mla56_v1 active layers are not a strict subset of mla64_v1")
        if active64 - active_set != MLA56_EXTRA_SKIPS:
            errors.append(
                "mla56_v1 additional skips differ from contract: "
                f"{sorted(active64 - active_set)}"
            )

    if profile_name == "chat64_v1" and "structural68" in profiles:
        active68 = set(profiles["structural68"].get("active_layers", []))
        if not active_set < active68:
            errors.append("chat64_v1 active layers are not a strict subset of structural68")
        if active68 - active_set != CHAT64_EXTRA_SKIPS:
            errors.append(
                "chat64_v1 additional skips differ from contract: "
                f"{sorted(active68 - active_set)}"
            )

    if profile_name == "mla64_earlyguard_v2" and "mla64_v1" in profiles:
        active64 = set(profiles["mla64_v1"].get("active_layers", []))
        expected_active = (active64 | EARLYGUARD_RESTORES) - EARLYGUARD_REPLACEMENT_SKIPS
        if active_set != expected_active:
            errors.append("mla64_earlyguard_v2 restore/replacement layer contract mismatch")
        if not set(range(12)) <= active_set:
            errors.append("mla64_earlyguard_v2 does not preserve complete first block 0-11")

    digest = mask_sha256(active)
    if contract is not None:
        if contract.get("profile") != profile_name:
            errors.append("architecture contract profile differs from requested profile")
        if contract.get("mask_sha256") != digest:
            errors.append("architecture contract mask_sha256 mismatch")
        selected = contract.get("selected_profile", {})
        if selected.get("active_layers") != active or selected.get("skipped_layers") != skipped:
            errors.append("architecture contract selected profile differs from manifest")

    runtime_checked = summary is not None
    if summary is not None and profile_name != "full93":
        structural = summary.get("structural_pruning")
        if not isinstance(structural, dict) or not structural.get("active"):
            errors.append("runtime structural pruning telemetry is missing or inactive")
        else:
            runtime_active = structural.get("active_layers")
            runtime_skipped = structural.get("skipped_layers")
            runtime_streamed = structural.get("streamed_spine_read_layers")
            if runtime_active != active:
                errors.append("runtime active_layers differ from architecture contract")
            if runtime_skipped != skipped:
                errors.append("runtime skipped_layers differ from architecture contract")
            if runtime_streamed != active:
                errors.append("runtime streamed spine layer set differs from active_layers")
    elif summary is not None:
        structural = summary.get("structural_pruning")
        if structural not in (None, {}):
            errors.append("full93 unexpectedly reports structural pruning")

    return {
        "schema": "deltafin.prune_architecture_validation.v1",
        "status": "ok" if not errors else "INVALID_ARCHITECTURE_CONTRACT",
        "valid": not errors,
        "profile": profile_name,
        "mask_sha256": digest,
        "active_count": len(active),
        "skipped_count": len(skipped),
        "mla_count": len(active_set & mla),
        "kda_count": len(active_set - mla),
        "attnres_boundaries_preserved": not bool((starts | ends) - active_set),
        "runtime_checked": runtime_checked,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("profile")
    parser.add_argument("--contract", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    contract = json.loads(args.contract.read_text()) if args.contract else None
    summary = json.loads(args.summary.read_text()) if args.summary else None
    result = validate(manifest, args.profile, contract=contract, summary=summary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    marker = args.output.parent / "INVALID_ARCHITECTURE_CONTRACT"
    if result["valid"]:
        if marker.exists():
            marker.unlink()
        return 0
    marker.write_text("\n".join(result["errors"]) + "\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
