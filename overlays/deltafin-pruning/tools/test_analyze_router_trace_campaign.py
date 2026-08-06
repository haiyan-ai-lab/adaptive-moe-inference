import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze_router_trace_campaign import aggregate


def _write_run(root: Path, valid: bool, semantic: bool = True, prompt: str = "test"):
    root.mkdir()
    (root / "prompt.txt").write_text(prompt)
    (root / "summary.json").write_text(json.dumps({
        "valid_resource_and_cuda_gates": valid,
        "event_config": {"moe_top_k": 16},
    }))
    (root / "quality_review.json").write_text(json.dumps({"accepted": semantic}))
    rows = []
    for step in range(2):
        for layer in range(92):
            rows.append({"step": step, "layer": layer,
                         "ids": list(range(16)), "w": [1 / 16] * 16})
    (root / "router_trace.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


class RouterTraceCampaignTests(unittest.TestCase):
    def test_rejects_invalid_resource_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            good, bad = root / "good", root / "bad"
            prompt = "What does Python's with statement guarantee?"
            _write_run(good, True, prompt=prompt)
            _write_run(bad, False, prompt=prompt)
            result = aggregate([good, bad], min_domains=1, min_decode_positions=2)
            self.assertEqual(len(result["accepted_runs"]), 1)
            self.assertEqual(len(result["rejected_runs"]), 1)
            self.assertTrue(result["ready_for_selection"])

    def test_rejects_semantically_invalid_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "bad"
            _write_run(run, True, semantic=False)
            result = aggregate([run], min_domains=1, min_decode_positions=2)
            self.assertEqual(result["accepted_runs"], [])
            self.assertEqual(result["rejected_runs"][0]["reason"], "semantic review rejected")

    def test_counts_unique_domains_not_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            code1, code2 = root / "code-1", root / "code-2"
            _write_run(code1, True, prompt="What does Python's with statement guarantee?")
            _write_run(code2, True, prompt="What does Python's with statement guarantee?")
            result = aggregate([code1, code2], min_domains=2, min_decode_positions=4)
            self.assertEqual(result["accepted_domains"], 1)
            self.assertEqual(result["accepted_domain_names"], ["code"])
            self.assertFalse(result["ready_for_selection"])
