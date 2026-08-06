#!/usr/bin/env python3
"""Pure contract for four-request pruning/shared-resident service evidence."""

from __future__ import annotations

import copy


SCHEMA = "deltafin.prune-shared-service-manifest.v1"
PHASES = ("cold", "same", "cross-domain", "return")


class ContractError(ValueError):
    pass


def _ids(value, label):
    if not isinstance(value, list) or not value:
        raise ContractError(f"{label} must be a non-empty integer list")
    if any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in value):
        raise ContractError(f"{label} must contain non-negative integers")
    return list(value)


def validate_manifest(value):
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ContractError(f"manifest.schema must be {SCHEMA!r}")
    requests = value.get("requests")
    if not isinstance(requests, list) or len(requests) != 4:
        raise ContractError("manifest.requests must contain exactly four requests")
    normalized = copy.deepcopy(value)
    for index, (request, phase) in enumerate(zip(normalized["requests"], PHASES), start=1):
        if not isinstance(request, dict) or request.get("phase") != phase:
            raise ContractError(f"request {index} phase must be {phase!r}")
        if request.get("endpoint") != "/v1/chat/completions":
            raise ContractError(f"request {index} must use /v1/chat/completions")
        body = request.get("body")
        if not isinstance(body, dict):
            raise ContractError(f"request {index} body must be an object")
        allowed = {"messages", "max_tokens", "stream", "temperature", "thinking"}
        if set(body) - allowed:
            raise ContractError(f"request {index} contains unsupported body controls")
        messages = body.get("messages")
        if (
            not isinstance(messages, list)
            or len(messages) != 1
            or not isinstance(messages[0], dict)
            or messages[0].get("role") != "user"
            or not isinstance(messages[0].get("content"), str)
            or not messages[0]["content"]
        ):
            raise ContractError(f"request {index} requires one non-empty user message")
        if body.get("max_tokens") != 10:
            raise ContractError(f"request {index} max_tokens must be 10")
        if body.get("stream") is not True or body.get("temperature") != 0:
            raise ContractError(f"request {index} must be deterministic streaming")
        if body.get("thinking") is not False:
            raise ContractError(f"request {index} must use thinking=false")
        oracle = request.get("oracle")
        if not isinstance(oracle, dict):
            raise ContractError(f"request {index} oracle must be an object")
        oracle["input_token_ids"] = _ids(oracle.get("input_token_ids"), f"request {index} input ids")
        oracle["completion_token_ids"] = _ids(
            oracle.get("completion_token_ids"), f"request {index} completion ids"
        )
        if len(oracle["completion_token_ids"]) != body["max_tokens"]:
            raise ContractError(f"request {index} oracle must contain 10 completion ids")
        if not isinstance(oracle.get("completion_text"), str) or not oracle["completion_text"]:
            raise ContractError(f"request {index} completion text must be non-empty")
        if oracle.get("finish_reason") != "length":
            raise ContractError(f"request {index} finish reason must be length")
        baseline = request.get("fresh_child_baseline")
        if not isinstance(baseline, dict):
            raise ContractError(f"request {index} fresh-child baseline is required")
        for field in (
            "decode_tps", "e2e_output_tps",
            "physical_read_bytes_per_token", "preload_wait_seconds",
        ):
            metric = baseline.get(field)
            if isinstance(metric, bool) or not isinstance(metric, (int, float)) or metric <= 0:
                raise ContractError(f"request {index} baseline {field} must be positive")
    for index in (1, 3):
        if normalized["requests"][index]["body"] != normalized["requests"][0]["body"]:
            raise ContractError("same and return requests must exactly repeat cold body")
        if normalized["requests"][index]["oracle"] != normalized["requests"][0]["oracle"]:
            raise ContractError("same and return requests must exactly repeat cold oracle")
    if normalized["requests"][2]["body"] == normalized["requests"][0]["body"]:
        raise ContractError("cross-domain request must differ from cold request")
    return normalized


__all__ = ["ContractError", "PHASES", "SCHEMA", "validate_manifest"]
