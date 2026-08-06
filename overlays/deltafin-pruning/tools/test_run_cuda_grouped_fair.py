#!/usr/bin/env python3
"""Static, GPU-free contract tests for eager grouped CUDA fair matrix."""

from pathlib import Path
import re
import subprocess
import unittest


SCRIPT = Path(__file__).with_name("run_cuda_grouped_fair.sh")


class GroupedFairScriptTests(unittest.TestCase):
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

    def test_exact_common_contract(self):
        required = {
            "K3_DEV": "cuda",
            "K3_SPINE": "int8",
            "K3_DTYPE": "fp32",
            "K3_APPROX": "0",
            "K3_MOE_TOP_K": "16",
            "K3_REQUIRE_EXACT_FULL_MOE": "1",
            "K3_REQUIRE_RUNTIME_IO": "1",
            "K3_MOE": "cuda",
            "K3_PREAD_NOCACHE": "0",
            "K3_CUDA_EXPERT_CACHE": "368",
            "K3_CUDA_EXPERT_CACHE_LAYERS": "92",
            "K3_CUDA_EXPERT_CACHE_RESERVE": "2GiB",
            "K3_CUDA_CACHE_TRIM": "1",
            "K3_CUDA_T1_FAST": "1",
            "K3_CUDA_T1_RECORD_ONCE": "0",
            "K3_CUDA_T1_SCRATCH": "0",
            "K3_CUDA_DIRECT_PREAD": "0",
            "K3_CUDA_STAGE_SLOTS": "2",
            "K3_CUDA_UPLOAD_STREAM": "1",
            "K3_SPINE_STREAM_NOCACHE": "1",
            "K3_SPINE_RESIDENT_GB": "0",
            "K3_REQUIRE_MIN_MEM_AVAILABLE_GIB": "16",
            "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH": "1",
        }
        common_match = re.search(r'^common="([^"]+)"$', self.source, re.MULTILINE)
        self.assertIsNotNone(common_match)
        common = dict(
            token.split("=", 1) for token in common_match.group(1).split()
        )
        for key, expected in required.items():
            self.assertEqual(common.get(key), expected, key)

    def test_only_group_size_varies(self):
        sizes = re.findall(r'K3_CUDA_GROUP_SIZE=([0-9]+)', self.source)
        self.assertEqual(sizes, ["0", "8", "4", "2", "1"])
        self.assertIn(
            "--names group-a0 group-b8 group-c4 group-d2 group-e1",
            self.source,
        )

    def test_campaign_shape_and_exact_oracle(self):
        for argument in (
            "--order rotate",
            "--reps 3",
            "--tokens 10",
            "--warmup-steps 2",
        ):
            self.assertIn(argument, self.source)
        self.assertIn(
            "readonly expect_token_ids='[17374,13,646,606,142957,37092,387,7081,306,17374]'",
            self.source,
        )
        self.assertIn(
            "readonly expect_text=' Paris. The Eiffel Tower is located in Paris'",
            self.source,
        )
        self.assertNotIn("--keep-going", self.source)

    def test_resource_and_io_gates(self):
        for marker in (
            "deltafin-verify-tune.service",
            "[k]imi_run.py",
            "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}",
            "48 * 1024 * 1024",
            "memory.swap.max",
            '!= "0"',
            "read_bytes approximates physical storage",
            "rchar counts logical syscall bytes",
            "original route miss admission",
            "unset K3_SPINE_CACHE_GB",
        ):
            self.assertIn(marker, self.source)


if __name__ == "__main__":
    unittest.main()
