#!/usr/bin/env python3
"""Pure contract helpers for repeat-request OpenAI cache benchmarks."""

from __future__ import annotations

import copy


MANIFEST_SCHEMA = "deltafin.long-service-cache-manifest.v1"
SERVICE_EVENT_SCHEMA = "deltafin.long-service-cache-service-event.v1"
CLIENT_EVENT_SCHEMA = "deltafin.long-service-cache-client-event.v1"
VERIFICATION_SCHEMA = "deltafin.long-service-cache-verification.v1"


class ContractError(ValueError):
    """Input cannot prove a deterministic long-service cache experiment."""


def _integer_list(value, label):
    if not isinstance(value, list) or not value:
        raise ContractError(f"oracle.{label} must be a non-empty integer list")
    result = []
    for index, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ContractError(f"oracle.{label}.{index} must be a non-negative integer")
        result.append(item)
    return result


def validate_manifest(value):
    """Validate and detach one deterministic repeated raw-completion plan."""
    if not isinstance(value, dict):
        raise ContractError("manifest root must be an object")
    if value.get("schema") != MANIFEST_SCHEMA:
        raise ContractError(f"manifest.schema must be {MANIFEST_SCHEMA!r}")
    name = value.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ContractError("manifest.name must be a non-empty string")
    repetitions = value.get("repetitions")
    if isinstance(repetitions, bool) or not isinstance(repetitions, int):
        raise ContractError("manifest.repetitions must be an integer")
    if repetitions < 5:
        raise ContractError("manifest.repetitions must be at least 5")

    request = value.get("request")
    if not isinstance(request, dict):
        raise ContractError("manifest.request must be an object")
    if request.get("endpoint") != "/v1/completions":
        raise ContractError("request.endpoint must be /v1/completions")
    body = request.get("body")
    if not isinstance(body, dict):
        raise ContractError("request.body must be an object")
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        raise ContractError("request.body.prompt must be a non-empty string")
    max_tokens = body.get("max_tokens")
    if (
        isinstance(max_tokens, bool)
        or not isinstance(max_tokens, int)
        or max_tokens <= 0
    ):
        raise ContractError("request.body.max_tokens must be a positive integer")
    if body.get("stream") is not True:
        raise ContractError("request.body.stream=true is required for TTFT evidence")
    if body.get("temperature", 0) != 0:
        raise ContractError("request.body.temperature must be 0 when present")
    if body.get("n", 1) != 1:
        raise ContractError("request.body.n must be 1 when present")
    allowed_body = {"prompt", "max_tokens", "stream", "temperature", "n"}
    unsupported = sorted(set(body) - allowed_body)
    if unsupported:
        raise ContractError(
            "request.body has unsupported controls: " + ",".join(unsupported)
        )

    oracle = value.get("oracle")
    if not isinstance(oracle, dict):
        raise ContractError("manifest.oracle must be an object")
    input_ids = _integer_list(oracle.get("input_token_ids"), "input_token_ids")
    output_ids = _integer_list(
        oracle.get("completion_token_ids"), "completion_token_ids"
    )
    text = oracle.get("completion_text")
    if not isinstance(text, str) or not text:
        raise ContractError("oracle.completion_text must be a non-empty string")
    finish = oracle.get("finish_reason")
    if finish not in {"length", "stop"}:
        raise ContractError("oracle.finish_reason must be length or stop")
    if len(output_ids) > max_tokens:
        raise ContractError("oracle completion exceeds request max_tokens")
    if finish == "length" and len(output_ids) != max_tokens:
        raise ContractError(
            "length oracle completion_token_ids must equal request max_tokens"
        )

    normalized = copy.deepcopy(value)
    normalized["name"] = name.strip()
    normalized["oracle"]["input_token_ids"] = input_ids
    normalized["oracle"]["completion_token_ids"] = output_ids
    return normalized


def request_phases(repetitions):
    """Stable semantic labels: first cold, second warm-cache, rest steady."""
    if isinstance(repetitions, bool) or not isinstance(repetitions, int):
        raise ContractError("repetitions must be an integer")
    if repetitions < 2:
        raise ContractError("repetitions must be at least 2")
    return ["cold", "second", *(["steady"] * (repetitions - 2))]
