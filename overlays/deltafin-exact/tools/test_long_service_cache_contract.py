#!/usr/bin/env python3
"""GPU-free public-contract tests for long-service cache evidence."""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import long_service_cache_contract as contract


def valid_manifest():
    return {
        "schema": contract.MANIFEST_SCHEMA,
        "name": "raw-france-repeat5",
        "repetitions": 5,
        "request": {
            "endpoint": "/v1/completions",
            "body": {
                "prompt": "The capital of France is",
                "max_tokens": 17,
                "stream": True,
                "temperature": 0,
            },
        },
        "oracle": {
            "input_token_ids": [1008, 10484, 318, 15383, 387],
            "completion_token_ids": [17374, 13],
            "completion_text": " Paris.",
            "finish_reason": "stop",
        },
    }


class ManifestTests(unittest.TestCase):
    def test_valid_fixed_sequence_is_normalized_and_labeled(self):
        parsed = contract.validate_manifest(valid_manifest())
        self.assertEqual(parsed["repetitions"], 5)
        self.assertEqual(
            contract.request_phases(parsed["repetitions"]),
            ["cold", "second", "steady", "steady", "steady"],
        )
        self.assertEqual(parsed["request"]["body"]["stream"], True)
        self.assertEqual(parsed["oracle"]["completion_token_ids"], [17374, 13])

    def test_missing_token_id_oracle_fails_closed(self):
        value = valid_manifest()
        del value["oracle"]["completion_token_ids"]
        with self.assertRaisesRegex(contract.ContractError, "completion_token_ids"):
            contract.validate_manifest(value)

    def test_nonstreaming_or_too_few_requests_fail_closed(self):
        value = valid_manifest()
        value["request"]["body"]["stream"] = False
        with self.assertRaisesRegex(contract.ContractError, "stream=true"):
            contract.validate_manifest(value)
        value = valid_manifest()
        value["repetitions"] = 4
        with self.assertRaisesRegex(contract.ContractError, "at least 5"):
            contract.validate_manifest(value)

    def test_only_deterministic_raw_completion_contract_is_accepted(self):
        value = valid_manifest()
        value["request"]["endpoint"] = "/v1/chat/completions"
        with self.assertRaisesRegex(contract.ContractError, "/v1/completions"):
            contract.validate_manifest(value)
        value = valid_manifest()
        value["request"]["body"]["temperature"] = 0.5
        with self.assertRaisesRegex(contract.ContractError, "temperature"):
            contract.validate_manifest(value)

    def test_unknown_request_controls_and_inconsistent_length_oracle_fail(self):
        value = valid_manifest()
        value["request"]["body"]["stop"] = ["END"]
        with self.assertRaisesRegex(contract.ContractError, "unsupported"):
            contract.validate_manifest(value)
        value = valid_manifest()
        value["oracle"]["finish_reason"] = "length"
        with self.assertRaisesRegex(contract.ContractError, "max_tokens"):
            contract.validate_manifest(value)


if __name__ == "__main__":
    unittest.main(verbosity=2)
