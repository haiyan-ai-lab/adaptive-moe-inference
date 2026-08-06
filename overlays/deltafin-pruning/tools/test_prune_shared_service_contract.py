import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).parent))
import prune_shared_service_contract as contract


class PruneSharedServiceContractTest(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).with_name("prune_shared_service_manifest.json")
        self.value = json.loads(path.read_text(encoding="utf-8"))

    def test_repository_manifest_is_valid_and_cross_domain(self):
        value = contract.validate_manifest(self.value)
        self.assertEqual([item["phase"] for item in value["requests"]], list(contract.PHASES))
        self.assertEqual(value["requests"][0]["body"], value["requests"][1]["body"])
        self.assertNotEqual(value["requests"][0]["body"], value["requests"][2]["body"])

    def test_thinking_or_repeat_mutation_fails_closed(self):
        self.value["requests"][0]["body"]["thinking"] = True
        with self.assertRaises(contract.ContractError):
            contract.validate_manifest(self.value)
        self.setUp()
        self.value["requests"][3]["oracle"]["completion_text"] = "changed"
        with self.assertRaises(contract.ContractError):
            contract.validate_manifest(self.value)


if __name__ == "__main__":
    unittest.main()
