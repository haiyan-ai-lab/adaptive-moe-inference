import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from review_router_trace_batch import ORACLES, review


class ReviewRouterTraceBatchTests(unittest.TestCase):
    def test_accepts_matching_fixed_oracle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prompt, expected = next(iter(ORACLES.items()))
            (root / "prompt.txt").write_text(prompt)
            (root / "summary.json").write_text(json.dumps({"completion_text": expected}))
            self.assertTrue(review(root)["accepted"])

    def test_rejects_changed_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prompt = next(iter(ORACLES))
            (root / "prompt.txt").write_text(prompt)
            (root / "summary.json").write_text(json.dumps({"completion_text": "wrong"}))
            result = review(root)
            self.assertFalse(result["accepted"])
            self.assertEqual(result["reason"], "completion differs from accepted semantic oracle")
