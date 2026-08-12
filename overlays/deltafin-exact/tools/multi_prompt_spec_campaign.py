#!/usr/bin/env python3
"""Fail-closed planning primitives for exact multi-prompt speculation tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


MANIFEST_SCHEMA = "deltafin.multi-prompt-spec-manifest.v1"
PLAN_SCHEMA = "deltafin.multi-prompt-spec-plan.v1"
MEMORY_MAX_BYTES = 96 * 1024**3
EXPERT_SPAN_BYTES = 17_547_264
REQUIRED_CATEGORIES = frozenset(
    ("zh_daily", "en_daily", "code", "math", "research")
)
_PROMPT_ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")


class CampaignContractError(ValueError):
    """Manifest or result violates exact campaign contract."""


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CampaignContractError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise CampaignContractError(f"JSON root must be an object: {path}")
    return value


def _sha256(path: Path) -> str:
    try:
        return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise CampaignContractError(f"cannot hash oracle source {path}: {exc}") from exc


def _token_ids(value, label, expected_length):
    if not isinstance(value, list) or len(value) != expected_length:
        raise CampaignContractError(
            f"{label} must contain exactly {expected_length} token IDs"
        )
    if any(isinstance(token, bool) or not isinstance(token, int) for token in value):
        raise CampaignContractError(f"{label} must contain integer token IDs")
    return list(value)


def _input_token_ids(value, label):
    if not isinstance(value, list) or not value:
        raise CampaignContractError(f"{label} must be a non-empty token-ID list")
    if any(isinstance(token, bool) or not isinstance(token, int) for token in value):
        raise CampaignContractError(f"{label} must contain integer token IDs")
    return list(value)


def _validate_source(prompt, manifest_path, max_new):
    oracle = prompt["oracle"]
    source = oracle.get("source")
    if not isinstance(source, dict):
        raise CampaignContractError(
            f"{prompt['prompt_id']}.oracle.source must be an object"
        )
    rel = source.get("path")
    digest = source.get("sha256")
    if not isinstance(rel, str) or not rel:
        raise CampaignContractError(
            f"{prompt['prompt_id']}.oracle.source.path is required"
        )
    source_path = (manifest_path.parent / rel).resolve()
    if not source_path.is_file():
        raise CampaignContractError(f"oracle source is missing: {source_path}")
    if digest != _sha256(source_path):
        raise CampaignContractError(
            f"{prompt['prompt_id']} oracle source sha256 mismatch"
        )
    document = _read_json(source_path)
    if document.get("valid") is not True or document.get("output_match") is not True:
        raise CampaignContractError(
            f"{prompt['prompt_id']} oracle source was not an accepted exact run"
        )
    command = document.get("command")
    if not isinstance(command, list):
        raise CampaignContractError(
            f"{prompt['prompt_id']} oracle source command is unavailable"
        )
    if command.count("--prompt") != 1:
        raise CampaignContractError(
            f"{prompt['prompt_id']} oracle source must bind exactly one --prompt"
        )
    try:
        observed_prompt = command[command.index("--prompt") + 1]
    except (ValueError, IndexError) as exc:
        raise CampaignContractError(
            f"{prompt['prompt_id']} oracle source has no --prompt binding"
        ) from exc
    if observed_prompt != prompt["prompt"]:
        raise CampaignContractError(
            f"{prompt['prompt_id']} oracle source prompt exact mismatch"
        )
    if ("--chat" in command) is not prompt["chat"]:
        raise CampaignContractError(
            f"{prompt['prompt_id']} oracle source chat mode exact mismatch"
        )
    if command.count("--max-new") != 1:
        raise CampaignContractError(
            f"{prompt['prompt_id']} oracle source must bind exactly one --max-new"
        )
    try:
        observed_max_new = int(command[command.index("--max-new") + 1])
    except (ValueError, IndexError) as exc:
        raise CampaignContractError(
            f"{prompt['prompt_id']} oracle source --max-new is invalid"
        ) from exc
    if observed_max_new != max_new:
        raise CampaignContractError(
            f"{prompt['prompt_id']} oracle source max-new exact mismatch"
        )
    parsed = document.get("parsed")
    if not isinstance(parsed, dict):
        raise CampaignContractError(
            f"{prompt['prompt_id']} oracle source parsed record is unavailable"
        )
    runner_config = parsed.get("runner_config")
    if not isinstance(runner_config, dict):
        raise CampaignContractError(
            f"{prompt['prompt_id']} oracle source runner config is unavailable"
        )
    for key, expected in (
        ("device", "cuda"),
        ("dtype", "torch.float32"),
        ("approx", False),
        ("moe_top_k", 16),
        ("num_routed_experts", 896),
        ("num_shared_experts", 2),
    ):
        if runner_config.get(key) != expected or type(runner_config.get(key)) is not type(expected):
            raise CampaignContractError(
                f"{prompt['prompt_id']} oracle source runner config {key} "
                f"exact mismatch"
            )
    source_ids = _token_ids(
        parsed.get("completion_token_ids"),
        f"{prompt['prompt_id']} oracle source completion",
        max_new,
    )
    source_text = parsed.get("completion_text")
    source_input_ids = _input_token_ids(
        parsed.get("input_token_ids"),
        f"{prompt['prompt_id']} oracle source input",
    )
    if source_ids != oracle["completion_token_ids"]:
        raise CampaignContractError(
            f"{prompt['prompt_id']} oracle token IDs differ from source"
        )
    if source_text != oracle["completion_text"]:
        raise CampaignContractError(
            f"{prompt['prompt_id']} oracle text differs from source"
        )
    if source_input_ids != oracle["input_token_ids"]:
        raise CampaignContractError(
            f"{prompt['prompt_id']} oracle input token IDs differ from source"
        )


def load_manifest(path) -> dict:
    """Load and fully validate one manifest, including collected provenance."""
    manifest_path = Path(path).resolve()
    value = _read_json(manifest_path)
    if value.get("schema") != MANIFEST_SCHEMA:
        raise CampaignContractError("manifest schema exact mismatch")
    campaign_id = value.get("campaign_id")
    if not isinstance(campaign_id, str) or not campaign_id:
        raise CampaignContractError("campaign_id is required")
    max_new = value.get("max_new")
    if isinstance(max_new, bool) or not isinstance(max_new, int) or max_new < 17:
        raise CampaignContractError("max_new must be an integer >= 17")
    if value.get("warmup_steps") != 2:
        raise CampaignContractError("warmup_steps must equal 2")
    if value.get("repetitions") != 3:
        raise CampaignContractError("repetitions must equal 3")
    exact_environment = value.get("exact_environment", {})
    if not isinstance(exact_environment, dict):
        raise CampaignContractError("exact_environment must be an object")
    unknown_exact_environment = sorted(
        set(exact_environment) - {"K3_CUDA_EXPERT_CACHE"}
    )
    if unknown_exact_environment:
        raise CampaignContractError(
            "exact_environment has unsupported keys: "
            + ",".join(unknown_exact_environment)
        )
    if "K3_CUDA_EXPERT_CACHE" in exact_environment:
        cache_capacity = exact_environment["K3_CUDA_EXPERT_CACHE"]
        if isinstance(cache_capacity, bool) or not isinstance(cache_capacity, int):
            raise CampaignContractError(
                "exact_environment.K3_CUDA_EXPERT_CACHE must be an integer"
            )
        if cache_capacity < 0 or (cache_capacity and cache_capacity % 92):
            raise CampaignContractError(
                "exact_environment.K3_CUDA_EXPERT_CACHE must be zero or "
                "positive and divisible by 92 layers"
            )
        exact_environment = {"K3_CUDA_EXPERT_CACHE": str(cache_capacity)}
    value["exact_environment"] = exact_environment
    prompts = value.get("prompts")
    if not isinstance(prompts, list) or len(prompts) < 5:
        raise CampaignContractError("at least five prompts are required")
    seen_ids = set()
    seen_categories = set()
    for index, prompt in enumerate(prompts):
        if not isinstance(prompt, dict):
            raise CampaignContractError(f"prompts.{index} must be an object")
        prompt_id = prompt.get("prompt_id")
        if not isinstance(prompt_id, str) or not _PROMPT_ID.fullmatch(prompt_id):
            raise CampaignContractError(f"prompts.{index}.prompt_id is invalid")
        if prompt_id in seen_ids:
            raise CampaignContractError(f"duplicate prompt_id: {prompt_id}")
        seen_ids.add(prompt_id)
        category = prompt.get("category")
        if category not in REQUIRED_CATEGORIES:
            raise CampaignContractError(f"{prompt_id}.category is invalid")
        seen_categories.add(category)
        if not isinstance(prompt.get("prompt"), str) or not prompt["prompt"]:
            raise CampaignContractError(f"{prompt_id}.prompt is required")
        if not isinstance(prompt.get("chat"), bool):
            raise CampaignContractError(f"{prompt_id}.chat must be boolean")
        oracle = prompt.get("oracle")
        if not isinstance(oracle, dict):
            raise CampaignContractError(f"{prompt_id}.oracle must be an object")
        status = oracle.get("status")
        if status == "missing":
            if any(
                oracle.get(field) is not None
                for field in (
                    "input_token_ids",
                    "completion_token_ids",
                    "completion_text",
                    "source",
                )
            ):
                raise CampaignContractError(
                    f"{prompt_id} missing oracle must use explicit null fields"
                )
        elif status == "collected":
            oracle["input_token_ids"] = _input_token_ids(
                oracle.get("input_token_ids"),
                f"{prompt_id}.oracle.input_token_ids",
            )
            oracle["completion_token_ids"] = _token_ids(
                oracle.get("completion_token_ids"),
                f"{prompt_id}.oracle.completion_token_ids",
                max_new,
            )
            if not isinstance(oracle.get("completion_text"), str):
                raise CampaignContractError(
                    f"{prompt_id}.oracle.completion_text must be a string"
                )
            _validate_source(prompt, manifest_path, max_new)
        else:
            raise CampaignContractError(
                f"{prompt_id}.oracle.status must be missing or collected"
            )
    missing_categories = sorted(REQUIRED_CATEGORIES - seen_categories)
    if missing_categories:
        raise CampaignContractError(
            "required prompt categories missing: " + ",".join(missing_categories)
        )
    value["_manifest_path"] = str(manifest_path)
    return value


def manifest_status(manifest: dict) -> dict:
    """Report whether every fixed prompt has a real immutable oracle."""
    missing = [
        item["prompt_id"]
        for item in manifest["prompts"]
        if item["oracle"]["status"] == "missing"
    ]
    collected = [
        item["prompt_id"]
        for item in manifest["prompts"]
        if item["oracle"]["status"] == "collected"
    ]
    return {
        "launch_ready": not missing,
        "missing_oracle_prompt_ids": missing,
        "collected_oracle_prompt_ids": collected,
    }


COMMON_EXACT_ENV = {
    "K3_DEV": "cuda",
    "K3_SPINE": "int8",
    "K3_DTYPE": "fp32",
    "K3_APPROX": "0",
    "K3_MOE_TOP_K": "16",
    "K3_REQUIRE_EXACT_FULL_MOE": "1",
    "K3_REQUIRE_RUNTIME_IO": "1",
    # 64GiB is the immutable pre-exec admission guard in run_guarded_model.py.
    # Once the full model is resident, checking that same admission value as a
    # runtime minimum rejects every otherwise zero-swap c0 run.  Keep a 56GiB
    # in-run floor (measured c0 minimum 58.06GiB) and require >=80GiB before a
    # campaign service is launched.  This preserves an 8GiB runtime margin.
    "K3_REQUIRE_MIN_MEM_AVAILABLE_GIB": "56",
    "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH": "1",
    "K3_FAST_MOE": "1",
    "K3_FETCH": "v2",
    "K3_EXPERT_READ": "pread",
    "K3_PREAD_NOCACHE": "0",
    "K3_PREAD_WORKERS": "8",
    "K3_PREAD_MAX_FREE": "40",
    "K3_PREAD_DEPTH": "2",
    "K3_PRELOAD": "1",
    "K3_PREFETCH": "1",
    "K3_EXPERT_PREFETCH": "0",
    "K3_PILOT": "0",
    "K3_UAG_DRAFT": "off",
    "K3_TEMPLATES": "1",
    "K3_TRACE": "off",
    "K3_PROFILE": "0",
    "K3_INT8_KDA_QKV": "0",
    "K3_MLA_QUERY_ALIAS": "0",
    "K3_CUDA_INT8_DEQUANT": "on",
    "K3_MOE": "cuda",
    "K3_CUDA_EXPERT_CACHE_LAYERS": "92",
    "K3_CUDA_EXPERT_CACHE_RESERVE": "2GiB",
    # c368 is unsafe here: live admission clamped it to c268 under the 96G
    # contract. c0 is the exact-safe baseline; cache sizing is a later,
    # independent experiment only when requested capacity can be honored.
    "K3_CUDA_EXPERT_CACHE": "0",
    "K3_CUDA_CACHE_TRIM": "1",
    "K3_CUDA_T1_FAST": "1",
    "K3_CUDA_T1_RECORD_ONCE": "0",
    "K3_CUDA_T1_SCRATCH": "0",
    "K3_CUDA_DIRECT_PREAD": "0",
    "K3_CUDA_UPLOAD_PROFILE": "0",
    "K3_CUDA_STAGE_SLOTS": "1",
    "K3_CUDA_UPLOAD_STREAM": "0",
    "K3_CUDA_GROUP_SIZE": "0",
    "K3_PREAD_RING": "0",
    "K3_COMPILE": "0",
    "K3_SHORTCONV": "auto",
    "K3_SHORTCONV_AUTO_MAX_T": "1",
    # Packed LM head mismatched dense-head token/text oracle for a code
    # prompt in the prior multi-prompt fair run.  Keep the exact campaign on
    # dense head until native packed GEMV proves full prompt-set parity.
    "K3_INT8_LM_HEAD": "0",
    "K3_NATIVE_INT8": "on",
    "K3_INT8_LM_HEAD_MAX_T": "1",
    "K3_CUDA_INT8_GEMV_WARPS": "1",
    "K3_SPINE_STREAM_NOCACHE": "1",
    "K3_SPINE_RESIDENT_GB": "0",
    "K3_REQUIRE_SPINE_RESIDENT_LAYERS": "0",
    "K3_REQUIRE_SPINE_RESIDENT_BYTES": "0",
    "K3_SPINE_PRELOAD_DEPTH": "2",
    # Replay diverged from the sequential code oracle after a rejected draft.
    # Use conservative restore-and-rerun until replay re-earns multi-prompt
    # exact status.
    "K3_SPEC_ROLLBACK": "rerun",
    "K3_SPEC_AUDIT": "1",
    "K3_SPEC_ADAPT": "0",
    "K3_SPEC_FUZZ": "0",
    "K3_SPEC_RECUR_MATCH": "1",
    "K3_SPEC_MIN_N": "2",
    "K3_SPEC_MAX_N": "6",
}


def _config(name, *, exact_environment=None, **updates):
    environment = dict(COMMON_EXACT_ENV)
    environment.update(exact_environment or {})
    environment.update({key: str(value) for key, value in updates.items()})
    return {"name": name, "environment": environment}


def _cell(cell_id, configs):
    return {
        "cell_id": cell_id,
        "design": "independent-paired-single-variable",
        "order": "rotate",
        "configs": configs,
    }


def _cells(exact_environment=None):
    # The runner treats every K3_REQUIRE_SPEC_* value as a positive
    # fail-closed minimum.  Do not pass ``0`` for a non-spec baseline: omit
    # the requirement entirely.  Every active exact-spec cell must prove a
    # real target pass and accepted draft rather than silently measuring T1.
    requirements_on = {
        "K3_REQUIRE_SPEC_PASSES": "1",
        "K3_REQUIRE_SPEC_DRAFTED": "1",
        "K3_REQUIRE_SPEC_ACCEPTED": "1",
        "K3_REQUIRE_SPEC_FULL_ACCEPTS": "1",
    }
    cells = [
        _cell(
            "t2-ab",
            [
                _config(
                    "spec-off-t1",
                    exact_environment=exact_environment,
                    K3_SPEC="0",
                    K3_SPEC_DEPTH="1",
                ),
                _config(
                    "spec-on-t2",
                    exact_environment=exact_environment,
                    K3_SPEC="1",
                    K3_SPEC_DEPTH="1",
                    **requirements_on,
                ),
            ],
        )
    ]
    for depth in (2, 4, 8):
        cells.append(
            _cell(
                f"depth{depth}",
                [
                    _config(
                        "spec-depth1",
                        exact_environment=exact_environment,
                        K3_SPEC="1",
                        K3_SPEC_DEPTH="1",
                        **requirements_on,
                    ),
                    _config(
                        f"spec-depth{depth}",
                        exact_environment=exact_environment,
                        K3_SPEC="1",
                        K3_SPEC_DEPTH=str(depth),
                        **requirements_on,
                    ),
                ],
            )
        )
    return cells


def _spine_layer_bytes():
    root = Path(__file__).resolve().parents[1]
    tensor_dir = (root / "k3-resident-int8" / "tensors").resolve()
    try:
        from spine_cache import layer_bytes

        values = layer_bytes(str(tensor_dir), "language_model.model.", 93)
    except (ImportError, OSError):
        values = []
    return {
        "path": str(tensor_dir),
        "layer_count": len(values),
        "bytes_per_target_pass": sum(values),
        "measurement": "installed packed INT8 layer-file stat sum",
    }


def build_plan(
    manifest: dict,
    *,
    matrix="all",
    prompt_ids: tuple[str, ...] | None = None,
    repetitions: int | None = None,
) -> dict:
    """Build immutable run geometry without launching model or CUDA work."""
    choices = {
        cell["cell_id"]: cell
        for cell in _cells(manifest["exact_environment"])
    }
    if matrix == "all":
        selected = list(choices.values())
    elif matrix in choices:
        selected = [choices[matrix]]
    else:
        raise CampaignContractError(
            "matrix must be all, t2-ab, depth2, depth4, or depth8"
        )
    prompts = list(manifest["prompts"])
    known_prompt_ids = {prompt["prompt_id"] for prompt in prompts}
    if prompt_ids is not None:
        unknown = sorted(set(prompt_ids) - known_prompt_ids)
        if unknown:
            raise CampaignContractError(
                "unknown prompt IDs: " + ",".join(unknown)
            )
        selected_ids = set(prompt_ids)
        prompts = [prompt for prompt in prompts if prompt["prompt_id"] in selected_ids]
    if not prompts:
        raise CampaignContractError("at least one prompt is required")
    if repetitions is None:
        effective_repetitions = manifest["repetitions"]
    elif repetitions in (1, 3):
        effective_repetitions = repetitions
    else:
        raise CampaignContractError("repetitions must be 1 or 3")
    missing = [
        item["prompt_id"]
        for item in prompts
        if item["oracle"]["status"] != "collected"
    ]
    status = {
        "launch_ready": not missing,
        "missing_oracle_prompt_ids": missing,
        "collected_oracle_prompt_ids": [
            item["prompt_id"]
            for item in prompts
            if item["oracle"]["status"] == "collected"
        ],
    }
    spine = _spine_layer_bytes()
    spine_inventory_ready = (
        spine["layer_count"] == 93 and spine["bytes_per_target_pass"] > 0
    )
    launch_blockers = [
        f"missing oracle: {prompt_id}"
        for prompt_id in status["missing_oracle_prompt_ids"]
    ]
    if not spine_inventory_ready:
        launch_blockers.append("packed INT8 spine inventory is unavailable")
    units = []
    for prompt in prompts:
        for cell in selected:
            units.append({
                "unit_id": f"{prompt['prompt_id']}--{cell['cell_id']}",
                "prompt_id": prompt["prompt_id"],
                "category": prompt["category"],
                "prompt": prompt["prompt"],
                "chat": prompt["chat"],
                "oracle": prompt["oracle"],
                "cell_id": cell["cell_id"],
                "output_subdir": f"units/{prompt['prompt_id']}--{cell['cell_id']}",
                "config_names": [item["name"] for item in cell["configs"]],
            })
    public_manifest = {
        key: value for key, value in manifest.items() if not key.startswith("_")
    }
    return {
        "schema": PLAN_SCHEMA,
        "campaign_id": manifest["campaign_id"],
        "manifest_path": manifest.get("_manifest_path"),
        "manifest_sha256": "sha256:" + hashlib.sha256(
            json.dumps(
                public_manifest,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "matrix": matrix,
        **status,
        "launch_ready": status["launch_ready"] and spine_inventory_ready,
        "launch_blockers": launch_blockers,
        "max_new": manifest["max_new"],
        "warmup_steps": manifest["warmup_steps"],
        "repetitions": effective_repetitions,
        "selected_prompt_ids": [prompt["prompt_id"] for prompt in prompts],
        "model_contract": {
            "num_routed_experts": 896,
            "num_shared_experts": 2,
            "top_k": 16,
            "activation": "fp32",
            "accumulation": "fp32",
            "approximate": False,
            "output_oracle": "token IDs and decoded text exact",
        },
        "execution_contract": {
            "guarded_runner": "tools/run_guarded_model.py",
            "guarded_runner_uvm_gate": True,
            "memory_max_bytes": MEMORY_MAX_BYTES,
            "memory_swap_max_bytes": 0,
            "minimum_mem_available_bytes": 64 * 1024**3,
            "no_concurrent_kimi": True,
            "protected_workload": True,
        },
        "io_accounting": {
            "physical_read_source": "/proc/<pid>/io read_bytes approximation",
            "logical_read_source": "/proc/<pid>/io rchar",
            "expert_span_bytes": EXPERT_SPAN_BYTES,
            "spine": spine,
            "expert_union_source": (
                "existing [experts] decode stdout; display-derived average, "
                "not route-trace exact"
            ),
        },
        "metric_contract": [
            "steady_tps",
            "prefill_s_as_ttft_proxy",
            "total_wall_s",
            "physical_read_bytes_per_emitted_token",
            "logical_rchar_per_emitted_token",
            "accepted_drafts_per_spec_pass",
            "display_derived_expert_union_unique_per_layer",
            "theoretical_spine_bytes_per_emitted_token",
            "theoretical_expert_union_bytes_per_emitted_token",
            "cuda_upload_bytes_per_emitted_token",
            "process_and_cgroup_swap_bytes",
        ],
        "cells": selected,
        "units": units,
    }
