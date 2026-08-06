#!/usr/bin/env python3
"""GPU-free static contract for the exact CUDA candidate campaign."""

from pathlib import Path
import re
import subprocess
import unittest


SCRIPT = Path(__file__).with_name("run_cuda_exact_candidates_fair.sh")


class ExactCandidateScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = SCRIPT.read_text(encoding="utf-8")

    def test_shell_syntax(self):
        result = subprocess.run(
            ["bash", "-n", str(SCRIPT)], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_exact_common_and_capacity_contract(self):
        match = re.search(r'^common="([^"]+)"$', self.source, re.MULTILINE)
        self.assertIsNotNone(match)
        common = dict(token.split("=", 1) for token in match.group(1).split())
        expected = {
            "K3_DEV": "cuda",
            "K3_SPINE": "int8",
            "K3_DTYPE": "fp32",
            "K3_APPROX": "0",
            "K3_MOE_TOP_K": "16",
            "K3_REQUIRE_EXACT_FULL_MOE": "1",
            "K3_REQUIRE_RUNTIME_IO": "1",
            "K3_MOE": "cuda",
            "K3_CUDA_EXPERT_CACHE": "368",
            "K3_CUDA_EXPERT_CACHE_LAYERS": "92",
            "K3_CUDA_EXPERT_CACHE_RESERVE": "2GiB",
            "K3_CUDA_CACHE_TRIM": "1",
            "K3_CUDA_T1_FAST": "1",
            "K3_SPINE_STREAM_NOCACHE": "0",
            "K3_SPINE_RESIDENT_GB": "0",
        }
        for key, value in expected.items():
            self.assertEqual(common.get(key), value, key)

    def test_four_single_attribution_cells(self):
        cells = re.findall(
            r'K3_CUDA_T1_RECORD_ONCE=([01]) '
            r'K3_CUDA_T1_SCRATCH=([01]) '
            r'K3_CUDA_DIRECT_PREAD=([01])',
            self.source,
        )
        self.assertEqual(
            cells,
            [("0", "0", "0"), ("1", "0", "0"),
             ("1", "1", "0"), ("1", "1", "1")],
        )

    def test_fair_shape_and_oracle(self):
        for marker in (
            "--order rotate", "--reps 3", "--tokens 10",
            "--warmup-steps 2", "--keep-going",
            "[17374,13,646,606,142957,37092,387,7081,306,17374]",
            " Paris. The Eiffel Tower is located in Paris",
        ):
            self.assertIn(marker, self.source)

    def test_safety_and_io_semantics(self):
        for marker in (
            "deltafin-verify-tune.service", "[k]imi_run.py",
            "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}",
            "48 * 1024 * 1024", "unset K3_SPINE_CACHE_GB",
            "read_bytes is the physical-read approximation",
            "rchar remains separately",
        ):
            self.assertIn(marker, self.source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
