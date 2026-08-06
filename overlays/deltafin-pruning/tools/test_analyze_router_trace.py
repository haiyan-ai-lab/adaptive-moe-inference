import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from analyze_router_trace import split_steps, summarize


def row(step, layer, width):
    return {"step": step, "layer": layer, "ids": list(range(width)), "w": [1.0 / width] * width}


class RouterTraceTests(unittest.TestCase):
    def test_excludes_prefill_and_counts_decode(self):
        rows = [row(0, layer, 32) for layer in range(92)]
        rows += [row(1, layer, 16) for layer in range(92)]
        rows += [row(2, layer, 16) for layer in range(92)]
        result = summarize(rows)
        self.assertEqual(result["prefill_positions"], 1)
        self.assertEqual(result["prefill_rows_excluded"], 92)
        self.assertEqual(result["decode_positions"], 2)
        self.assertEqual(result["decode_rows"], 184)
        self.assertTrue(result["decode_layers_complete"])
        self.assertEqual(result["neighbor_same_layer_overlap_mean"], 1.0)

    def test_rejects_incomplete_trace_step(self):
        result = summarize([row(0, 0, 16)])
        self.assertEqual(len(result["malformed_steps"]), 1)
        self.assertEqual(result["decode_positions"], 0)

    def test_split_steps_returns_only_complete_decode_steps(self):
        rows = [row(0, layer, 32) for layer in range(92)]
        rows += [row(1, layer, 16) for layer in range(92)]
        decode, prefill, malformed = split_steps(rows)
        self.assertEqual(len(decode), 1)
        self.assertEqual(len(prefill), 1)
        self.assertFalse(malformed)


if __name__ == "__main__":
    unittest.main()
