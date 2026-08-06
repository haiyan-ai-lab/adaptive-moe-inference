#!/usr/bin/env python3
"""Static and GPU-free behavior contract for spine preload-depth campaign."""

import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("run_cuda_spine_preload_depth_fair.sh")


class SpinePreloadDepthFairScriptTests(unittest.TestCase):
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

    def test_exact_accepted_common_contract(self):
        match = re.search(r'^common="([^"]+)"$', self.source, re.MULTILINE)
        self.assertIsNotNone(match)
        common = dict(token.split("=", 1) for token in match.group(1).split())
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
            "K3_PRELOAD": "1",
            "K3_SPEC": "1",
            "K3_SPEC_DEPTH": "1",
            "K3_SPEC_ROLLBACK": "replay",
            "K3_SPEC_AUDIT": "1",
            "K3_REQUIRE_SPEC_PASSES": "1",
            "K3_REQUIRE_SPEC_DRAFTED": "1",
            "K3_REQUIRE_SPEC_ACCEPTED": "1",
            "K3_REQUIRE_SPEC_FULL_ACCEPTS": "1",
            "K3_UAG_DRAFT": "off",
            "K3_INT8_KDA_QKV": "0",
            "K3_CUDA_INT8_DEQUANT": "on",
            "K3_MOE": "cuda",
            "K3_CUDA_EXPERT_CACHE_LAYERS": "92",
            "K3_CUDA_EXPERT_CACHE_RESERVE": "2GiB",
            "K3_CUDA_EXPERT_CACHE": "368",
            "K3_CUDA_CACHE_TRIM": "1",
            "K3_CUDA_T1_FAST": "1",
            "K3_CUDA_T1_RECORD_ONCE": "0",
            "K3_CUDA_T1_SCRATCH": "0",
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
            "K3_SPINE_RESIDENT_GB": "0",
            "K3_REQUIRE_SPINE_RESIDENT_LAYERS": "0",
            "K3_REQUIRE_SPINE_RESIDENT_BYTES": "0",
        }
        for key, expected in required.items():
            with self.subTest(key=key):
                self.assertEqual(common.get(key), expected)
        self.assertNotIn("K3_SPINE_PRELOAD_DEPTH", common)

    def test_matrix_only_changes_explicit_contract_depth(self):
        cells = re.findall(
            r'^\s+"\$\{common\} ([^"]+)"$', self.source, re.MULTILINE
        )
        self.assertEqual(
            [dict(token.split("=", 1) for token in cell.split()) for cell in cells],
            [
                {"K3_SPINE_PRELOAD_DEPTH": "1"},
                {"K3_SPINE_PRELOAD_DEPTH": "2"},
                {"K3_SPINE_PRELOAD_DEPTH": "4"},
            ],
        )
        self.assertEqual(self.source.count("K3_SPINE_PRELOAD_DEPTH="), 3)
        self.assertIn(
            "--names packed-t2-spine-preload-depth1 "
            "packed-t2-spine-preload-depth2 packed-t2-spine-preload-depth4",
            self.source,
        )

    def test_campaign_shape_and_immutable_oracle(self):
        for marker in (
            "--order rotate",
            "--reps 3",
            "--tokens 17",
            "--warmup-steps 2",
            "--timeout 1800",
        ):
            with self.subTest(marker=marker):
                self.assertIn(marker, self.source)
        self.assertIn(
            "readonly expect_token_ids="
            "'[17374,13,646,606,142957,37092,387,7081,306,17374,13,646,"
            "14715,91527,16575,387,1280]'",
            self.source,
        )
        self.assertIn(
            "readonly expect_text=' Paris. The Eiffel Tower is located in "
            "Paris. The Louvre Museum is also'",
            self.source,
        )
        self.assertNotIn("--keep-going", self.source)

    def test_resource_and_evidence_gates(self):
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
            'echo "evidence directory: ${output_dir}"',
            '--output-dir "${output_dir}"',
        ):
            with self.subTest(marker=marker):
                self.assertIn(marker, self.source)
        self.assertNotIn("systemctl --user start", self.source)

    def test_cli_rejects_missing_and_existing_output_without_model_execution(self):
        env = dict(os.environ)
        env["DELTAFIN_PYTHON"] = sys.executable

        missing = subprocess.run(
            ["bash", str(SCRIPT)],
            check=False,
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(missing.returncode, 2)
        self.assertIn("usage:", missing.stderr)

        with tempfile.TemporaryDirectory() as existing:
            rejected = subprocess.run(
                ["bash", str(SCRIPT), existing],
                check=False,
                capture_output=True,
                text=True,
                env=env,
            )
        self.assertEqual(rejected.returncode, 2)
        self.assertIn("output directory already exists", rejected.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
