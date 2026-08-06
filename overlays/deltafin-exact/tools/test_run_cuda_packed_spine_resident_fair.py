#!/usr/bin/env python3
"""GPU-free contract tests for packed-head spine resident campaign."""

from pathlib import Path
import re
import subprocess
import unittest


SCRIPT = Path(__file__).with_name("run_cuda_packed_spine_resident_fair.sh")


class PackedSpineResidentFairScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = SCRIPT.read_text(encoding="utf-8")

    def test_shell_syntax(self):
        result = subprocess.run(
            ["bash", "-n", str(SCRIPT)],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_exact_packed_common_contract(self):
        required = {
            "K3_DEV": "cuda",
            "K3_SPINE": "int8",
            "K3_DTYPE": "fp32",
            "K3_APPROX": "0",
            "K3_MOE_TOP_K": "16",
            "K3_REQUIRE_EXACT_FULL_MOE": "1",
            "K3_REQUIRE_RUNTIME_IO": "1",
            "K3_REQUIRE_MIN_MEM_AVAILABLE_GIB": "16",
            "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH": "1",
            "K3_PREAD_NOCACHE": "0",
            "K3_SPEC": "1",
            "K3_SPEC_DEPTH": "1",
            "K3_SPEC_ROLLBACK": "replay",
            "K3_SPEC_AUDIT": "1",
            "K3_REQUIRE_SPEC_PASSES": "1",
            "K3_REQUIRE_SPEC_DRAFTED": "1",
            "K3_REQUIRE_SPEC_ACCEPTED": "1",
            "K3_REQUIRE_SPEC_FULL_ACCEPTS": "1",
            "K3_MOE": "cuda",
            "K3_CUDA_EXPERT_CACHE_LAYERS": "92",
            "K3_CUDA_EXPERT_CACHE": "368",
            "K3_CUDA_CACHE_TRIM": "1",
            "K3_CUDA_T1_FAST": "1",
            "K3_CUDA_DIRECT_PREAD": "0",
            "K3_CUDA_STAGE_SLOTS": "1",
            "K3_CUDA_UPLOAD_STREAM": "0",
            "K3_CUDA_GROUP_SIZE": "0",
            "K3_COMPILE": "0",
            "K3_INT8_LM_HEAD": "1",
            "K3_NATIVE_INT8": "on",
            "K3_INT8_LM_HEAD_MAX_T": "1",
            "K3_CUDA_INT8_GEMV_WARPS": "1",
            "K3_SPINE_STREAM_NOCACHE": "1",
        }
        match = re.search(r'^common="([^"]+)"$', self.source, re.MULTILINE)
        self.assertIsNotNone(match)
        common = dict(token.split("=", 1) for token in match.group(1).split())
        for key, expected in required.items():
            with self.subTest(key=key):
                self.assertEqual(common.get(key), expected)
        self.assertNotIn("K3_SPINE_RESIDENT_GB", common)

    def test_four_cells_only_change_resident_tier_and_exact_plan_contract(self):
        cells = re.findall(
            r'\$\{common\} K3_SPINE_RESIDENT_GB=([0-9]+)'
            r' K3_REQUIRE_SPINE_RESIDENT_LAYERS=',
            self.source,
        )
        self.assertEqual(cells, ["0", "4", "8", "16"])
        self.assertIn(
            "--names packed-t2-spine-resident0 packed-t2-spine-resident4 "
            "packed-t2-spine-resident8 packed-t2-spine-resident16",
            self.source,
        )
        self.assertEqual(self.source.count("K3_REQUIRE_SPINE_RESIDENT_LAYERS="), 4)
        self.assertEqual(self.source.count("K3_REQUIRE_SPINE_RESIDENT_BYTES="), 4)
        self.assertNotIn("K3_SPINE_RESIDENT_GB=24", self.source)
        self.assertNotIn("K3_SPINE_RESIDENT_GB=32", self.source)

    def test_resident_plan_is_dynamic_and_exact(self):
        self.assertIn("spine_cache.resident_tier", self.source)
        self.assertIn("for gb in (4, 8, 16)", self.source)
        for fragment in (
            "resident4_layers resident4_bytes",
            "resident8_layers resident8_bytes",
            "resident16_layers resident16_bytes",
            "invalid spine resident plan value",
        ):
            self.assertIn(fragment, self.source)

    def test_no_anonymous_spine_cache_or_inherited_speculation(self):
        self.assertIn(
            "unset K3_SPINE_CACHE_GB K3_SPINE_CACHE_AUTO K3_SPINE_CACHE_FLOOR_GB",
            self.source,
        )
        self.assertIn("unset K3_SPEC_ORACLE_MANIFEST", self.source)
        common = re.search(r'^common="([^"]+)"$', self.source, re.MULTILINE).group(1)
        self.assertNotIn("K3_SPINE_CACHE_", common)

    def test_campaign_shape_and_immutable_oracle(self):
        for argument in (
            "--order rotate",
            "--reps 3",
            "--tokens 17",
            "--warmup-steps 2",
            "--timeout 1800",
        ):
            self.assertIn(argument, self.source)
        self.assertIn(
            "readonly expect_token_ids='[17374,13,646,606,142957,37092,387,7081,306,17374,13,646,14715,91527,16575,387,1280]'",
            self.source,
        )
        self.assertIn(
            "readonly expect_text=' Paris. The Eiffel Tower is located in Paris. The Louvre Museum is also'",
            self.source,
        )
        self.assertNotIn("EXPECT_TOKEN_IDS", self.source)
        self.assertNotIn("EXPECT_TEXT", self.source)
        self.assertNotIn("--keep-going", self.source)

    def test_resource_output_disk_and_swap_gates(self):
        for marker in (
            "output directory already exists",
            "deltafin-verify-tune.service",
            "[k]imi_run.py",
            "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}",
            "64 * 1024 * 1024",
            "MemAvailable below 64 GiB",
            "MemoryMax=96G and MemorySwapMax=0",
            "memory.swap.max",
            '!= "0"',
            "20 * 1024 * 1024",
        ):
            with self.subTest(marker=marker):
                self.assertIn(marker, self.source)

    def test_physical_and_logical_io_are_not_conflated(self):
        for marker in (
            "read_bytes is physical-read approximation",
            "rchar is logical",
            "K3_REQUIRE_RUNTIME_IO=1",
            "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH=1",
            "global SwapFree decrease",
        ):
            with self.subTest(marker=marker):
                self.assertIn(marker, self.source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
