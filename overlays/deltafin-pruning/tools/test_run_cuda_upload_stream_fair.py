#!/usr/bin/env python3
"""Static, GPU-free contract tests for CUDA upload-stream fair matrix."""

from pathlib import Path
import re
import subprocess
import unittest


SCRIPT = Path(__file__).with_name("run_cuda_upload_stream_fair.sh")


class UploadStreamFairScriptTests(unittest.TestCase):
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

    def test_exact_common_contract_and_spine_winner(self):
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
            "K3_CUDA_EXPERT_CACHE": "0",
            "K3_CUDA_EXPERT_CACHE_LAYERS": "92",
            "K3_CUDA_EXPERT_CACHE_RESERVE": "2GiB",
            "K3_CUDA_CACHE_TRIM": "1",
            "K3_CUDA_T1_FAST": "1",
            "K3_CUDA_T1_RECORD_ONCE": "0",
            "K3_CUDA_T1_SCRATCH": "0",
            "K3_CUDA_DIRECT_PREAD": "0",
            "K3_CUDA_UPLOAD_PROFILE": "0",
            "K3_SPINE_STREAM_NOCACHE": "1",
            "K3_SPINE_RESIDENT_GB": "0",
            "K3_REQUIRE_MIN_MEM_AVAILABLE_GIB": "64",
            "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH": "1",
            "K3_CUDA_INT8_DEQUANT": "on",
            "K3_INT8_LM_HEAD": "1",
            "K3_CUDA_GROUP_SIZE": "4",
            "K3_PREAD_RING": "0",
        }
        common_match = re.search(r'^common="([^"]+)"$', self.source, re.MULTILINE)
        self.assertIsNotNone(common_match)
        common = dict(
            token.split("=", 1) for token in common_match.group(1).split()
        )
        for key, expected in required.items():
            self.assertEqual(common.get(key), expected, key)

    def test_matrix_changes_one_variable_per_edge(self):
        cells = re.findall(
            r'K3_CUDA_STAGE_SLOTS=([12]) K3_CUDA_UPLOAD_STREAM=([01])',
            self.source,
        )
        self.assertEqual(cells, [("1", "0"), ("1", "1"), ("2", "1")])
        self.assertIn(
            "--names upload-a-g4-1stage upload-b-g4-stream-1stage "
            "upload-c-g4-stream-2stage",
            self.source,
        )

    def test_campaign_shape_and_exact_oracle(self):
        for argument in (
            "--order rotate",
            "--reps 3",
            "--tokens 17",
            "--warmup-steps 2",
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
        self.assertNotIn("--keep-going", self.source)

    def test_resource_and_io_gates(self):
        for marker in (
            "deltafin-verify-tune.service",
            "[k]imi_run.py",
            "${DELTAFIN_PROTECTED_PROCESS_PATTERN:-a^}",
            "64 * 1024 * 1024",
            "MemoryMax=96G",
            "memory.swap.max",
            '!= "0"',
            "read_bytes approximates physical storage",
            "rchar counts logical syscall bytes",
            "unset K3_SPINE_CACHE_GB",
            "clear_inherited_k3_environment",
            "return 0",
            "run_guarded_model.py",
            "summarize_upload_stream_campaign.py",
            "upload-stream-analysis.json",
            "ROUND_SUMMARY.md",
        ):
            self.assertIn(marker, self.source)


if __name__ == "__main__":
    unittest.main()
