#!/usr/bin/env python3

import copy
import json
from pathlib import Path
import unittest

import chat64_combined_service_contract as contract


ROOT = Path(__file__).resolve().parents[1]


class Chat64CombinedServiceContractTests(unittest.TestCase):
    def setUp(self):
        self.full = json.loads(
            (ROOT / "tools/chat64_combined_service_manifest.json").read_text(encoding="utf-8")
        )
        self.pilot = json.loads(
            (ROOT / "tools/chat64_combined_service_manifest_pilot2.json").read_text(encoding="utf-8")
        )
        self.rerun = json.loads(
            (ROOT / "tools/chat64_combined_service_manifest_zh_t2_rerun.json").read_text(encoding="utf-8")
        )
        self.diagnostic = json.loads(
            (ROOT / "tools/chat64_combined_service_manifest_zh_t1_diagnostic16.json").read_text(encoding="utf-8")
        )

    def test_full_and_pilot_contracts(self):
        self.assertEqual(len(contract.validate_manifest(self.full)["requests"]), 5)
        self.assertEqual(len(contract.validate_manifest(self.pilot)["requests"]), 2)
        self.assertEqual(len(contract.validate_manifest(self.rerun)["requests"]), 1)
        self.assertEqual(len(contract.validate_manifest(self.diagnostic)["requests"]), 1)

    def test_t1_only_pilot_is_valid(self):
        value = copy.deepcopy(self.pilot)
        value["run_mode"] = "t1-only"
        self.assertEqual(contract.validate_manifest(value)["run_mode"], "t1-only")

    def test_one_domain_requires_explicit_oracle_and_source(self):
        for field in ("rerun_of",):
            value = copy.deepcopy(self.rerun)
            value.pop(field)
            with self.assertRaises(contract.ContractError):
                contract.validate_manifest(value)
        value = copy.deepcopy(self.rerun)
        value["requests"][0].pop("t1_oracle")
        with self.assertRaises(contract.ContractError):
            contract.validate_manifest(value)

    def test_non_prefix_domain_order_fails(self):
        value = copy.deepcopy(self.pilot)
        value["requests"].reverse()
        with self.assertRaises(contract.ContractError):
            contract.validate_manifest(value)

    def test_max_new_and_checkpoints_are_fixed(self):
        for field, bad in (("max_new", 50), ("checkpoints", [8, 16, 32, 50])):
            value = copy.deepcopy(self.pilot)
            value[field] = bad
            with self.assertRaises(contract.ContractError):
                contract.validate_manifest(value)

    def test_semantic_smoke(self):
        passed, errors = contract.semantic_smoke(
            "洗手可减少手部病原体，降低接触传播。",
            self.pilot["requests"][0]["required_term_groups"],
        )
        self.assertTrue(passed)
        self.assertEqual(errors, [])
        passed, errors = contract.semantic_smoke(
            "The user is asking. Let me think.",
            self.pilot["requests"][0]["required_term_groups"],
        )
        self.assertFalse(passed)
        self.assertTrue(errors)


if __name__ == "__main__":
    unittest.main()
