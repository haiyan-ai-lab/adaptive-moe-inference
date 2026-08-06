#!/usr/bin/env python3
"""Pure fail-closed contract for chat64 combined-service discovery."""

from __future__ import annotations

import copy


SCHEMA = "deltafin.chat64-combined-service-manifest.v1"
DOMAINS = ("zh-daily", "code-python", "math-bayes", "research-rct", "long-context")
PREFIX_IDS = (163587, 2778, 6244, 878, 2482, 1, 163589)


class ContractError(ValueError):
    pass


def validate_manifest(value):
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ContractError(f"manifest.schema must be {SCHEMA!r}")
    if value.get("profile") != "chat64_v1":
        raise ContractError("manifest.profile must be chat64_v1")
    diagnostic = value.get("diagnostic") is True
    run_mode = value.get("run_mode", "paired")
    if run_mode not in {"paired", "t1-only"}:
        raise ContractError("manifest.run_mode must be paired or t1-only")
    expected_max_new = 16 if diagnostic else 64
    expected_checkpoints = [8, 16] if diagnostic else [8, 16, 32, 50, 64]
    if value.get("max_new") != expected_max_new:
        raise ContractError(f"manifest.max_new must be {expected_max_new}")
    if value.get("checkpoints") != expected_checkpoints:
        raise ContractError(f"manifest checkpoints must be {expected_checkpoints}")
    if tuple(value.get("prefix_token_ids") or ()) != PREFIX_IDS:
        raise ContractError("manifest prefix token ids differ from audited common prefix")
    requests = value.get("requests")
    rerun = value.get("rerun_of")
    allowed_lengths = {2, len(DOMAINS)} | ({1} if isinstance(rerun, str) and rerun else set())
    if not isinstance(requests, list) or len(requests) not in allowed_lengths:
        raise ContractError("manifest requires one explicit rerun, first two pilot domains, or all five domains")
    normalized = copy.deepcopy(value)
    for request, domain in zip(normalized["requests"], DOMAINS):
        if not isinstance(request, dict) or request.get("domain") != domain:
            raise ContractError(f"expected domain {domain!r}")
        prompt = request.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ContractError(f"{domain} prompt must be non-empty")
        groups = request.get("required_term_groups")
        if not isinstance(groups, list) or not groups:
            raise ContractError(f"{domain} required_term_groups missing")
        for group in groups:
            if not isinstance(group, list) or not group or not all(
                isinstance(term, str) and term for term in group
            ):
                raise ContractError(f"{domain} has invalid required term group")
        oracle = request.get("t1_oracle")
        if run_mode == "t1-only" and oracle is not None:
            raise ContractError("t1-only manifest cannot carry an external oracle")
        if len(requests) == 1 and oracle is None:
            raise ContractError("one-domain rerun requires t1_oracle")
        if oracle is not None:
            if len(requests) != 1 or not rerun:
                raise ContractError("t1_oracle is only valid for a one-domain explicit rerun")
            ids = oracle.get("completion_token_ids") if isinstance(oracle, dict) else None
            if not isinstance(ids, list) or not ids or not all(type(token) is int and token >= 0 for token in ids):
                raise ContractError("t1_oracle completion_token_ids are invalid")
            if not isinstance(oracle.get("completion_text"), str) or not oracle["completion_text"]:
                raise ContractError("t1_oracle completion_text is invalid")
            if oracle.get("finish_reason") not in {"length", "stop"}:
                raise ContractError("t1_oracle finish_reason is invalid")
            candidate_mode = request.get("candidate_mode", "t2")
            if candidate_mode not in {"t1", "t2"}:
                raise ContractError("candidate_mode must be t1 or t2")
            if candidate_mode == "t1" and not diagnostic:
                raise ContractError("candidate_mode=t1 is diagnostic-only")
    return normalized


def semantic_smoke(text, groups):
    if not isinstance(text, str) or not text.strip():
        return False, ["empty output"]
    lowered = text.casefold()
    obvious = ("the user is asking", "let me think", "###", "<|", "�")
    errors = [f"forbidden marker: {marker}" for marker in obvious if marker in lowered]
    for group in groups:
        if not any(term.casefold() in lowered for term in group):
            errors.append("missing one of: " + " | ".join(group))
    return not errors, errors


__all__ = ["ContractError", "DOMAINS", "PREFIX_IDS", "SCHEMA", "semantic_smoke", "validate_manifest"]
