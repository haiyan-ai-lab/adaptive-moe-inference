#!/usr/bin/env python3
"""GPU-free contract for packed INT8 T1 versus real n-gram T2."""

from pathlib import Path
import re
import subprocess
import unittest


SCRIPT = Path(__file__).with_name("run_cuda_int8_lm_head_spec_fair.sh")


class PackedInt8SpecFairScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = SCRIPT.read_text(encoding="utf-8")

    def test_shell_syntax(self):
        result = subprocess.run(
            ["bash", "-n", str(SCRIPT)], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_exact_packed_cuda_base_is_fixed(self):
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
            "K3_REQUIRE_MIN_MEM_AVAILABLE_GIB": "16",
            "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH": "1",
            "K3_MOE": "cuda",
            "K3_CUDA_EXPERT_CACHE": "368",
            "K3_CUDA_EXPERT_CACHE_LAYERS": "92",
            "K3_CUDA_EXPERT_CACHE_RESERVE": "2GiB",
            "K3_CUDA_CACHE_TRIM": "1",
            "K3_CUDA_T1_FAST": "1",
            "K3_SPINE_STREAM_NOCACHE": "1",
            "K3_SPINE_RESIDENT_GB": "0",
            "K3_INT8_LM_HEAD": "1",
            "K3_NATIVE_INT8": "on",
            "K3_INT8_LM_HEAD_MAX_T": "1",
            "K3_CUDA_INT8_GEMV_WARPS": "1",
            "K3_UAG_DRAFT": "off",
        }
        for key, value in expected.items():
            self.assertEqual(common.get(key), value, key)
        self.assertNotIn("K3_SPEC", common)
        self.assertNotIn("K3_SPEC_DEPTH", common)
        self.assertNotIn("K3_SPEC_ROLLBACK", common)
        self.assertNotIn("K3_SPEC_AUDIT", common)

    def test_only_spec_switch_changes_between_cells(self):
        self.assertIn(
            '"${common} K3_SPEC=0 K3_SPEC_DEPTH=1 '
            'K3_SPEC_ROLLBACK=replay K3_SPEC_AUDIT=1"',
            self.source,
        )
        t2 = re.search(
            r'"\$\{common\} K3_SPEC=1 K3_SPEC_DEPTH=1 '
            r'K3_SPEC_ROLLBACK=replay K3_SPEC_AUDIT=1 ([^"]+)"',
            self.source,
        )
        self.assertIsNotNone(t2)
        requirements = dict(
            token.split("=", 1) for token in t2.group(1).split()
        )
        self.assertEqual(
            requirements,
            {
                "K3_REQUIRE_SPEC_PASSES": "1",
                "K3_REQUIRE_SPEC_DRAFTED": "1",
                "K3_REQUIRE_SPEC_ACCEPTED": "1",
                "K3_REQUIRE_SPEC_FULL_ACCEPTS": "1",
            },
        )
        self.assertIn("--names packed-int8-t1 packed-int8-ngram-t2", self.source)

    def test_real_ngram_draft_has_no_forced_oracle_manifest(self):
        self.assertIn("K3_UAG_DRAFT=off", self.source)
        self.assertIn(
            "unset K3_SPEC_ORACLE_MANIFEST K3_SPEC_ORACLE_CASE", self.source
        )
        self.assertNotIn("K3_SPEC_ORACLE_MANIFEST=", self.source)
        self.assertNotIn("K3_SPEC_ORACLE_CASE=", self.source)
        self.assertNotIn("--spec-oracle", self.source)

    def test_three_rotated_pairs_share_fixed_exact_oracle(self):
        for marker in (
            "--order rotate",
            "--reps 3",
            "--tokens 17",
            "--warmup-steps 2",
            "--timeout 1800",
            "--keep-going",
            "[17374,13,646,606,142957,37092,387,7081,306,17374,13,646,14715,91527,16575,387,1280]",
            " Paris. The Eiffel Tower is located in Paris. The Louvre Museum is also",
        ):
            with self.subTest(marker=marker):
                self.assertIn(marker, self.source)

    def test_resource_and_fresh_output_gates(self):
        for marker in (
            "output directory already exists",
            "deltafin-verify-tune.service",
            "[k]imi_run.py",
            "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}",
            "48 * 1024 * 1024",
            "memory.swap.max",
            '!= "0"',
            "20 * 1024 * 1024",
        ):
            with self.subTest(marker=marker):
                self.assertIn(marker, self.source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
