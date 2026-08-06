#!/usr/bin/env python3
"""GPU-free public contract tests for expert pipeline fair harness."""

from pathlib import Path
import os
import re
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).with_name("run_cuda_expert_pipeline_fair.sh")


class ExpertPipelineFairScriptTests(unittest.TestCase):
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

    def test_accepted_exact_common_contract(self):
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
            "K3_REQUIRE_MIN_MEM_AVAILABLE_GIB": "64",
            "K3_REQUIRE_NO_SYSTEM_SWAP_GROWTH": "1",
            "K3_FAST_MOE": "1",
            "K3_FETCH": "v2",
            "K3_EXPERT_READ": "pread",
            "K3_PREAD_NOCACHE": "0",
            "K3_PREAD_WORKERS": "8",
            "K3_PREAD_MAX_FREE": "40",
            "K3_PREAD_DEPTH": "2",
            "K3_PRELOAD": "1",
            "K3_PREFETCH": "1",
            "K3_EXPERT_PREFETCH": "0",
            "K3_PILOT": "0",
            "K3_SPEC": "1",
            "K3_SPEC_DEPTH": "1",
            "K3_SPEC_ROLLBACK": "replay",
            "K3_SPEC_AUDIT": "1",
            "K3_REQUIRE_SPEC_PASSES": "1",
            "K3_REQUIRE_SPEC_DRAFTED": "1",
            "K3_REQUIRE_SPEC_ACCEPTED": "1",
            "K3_REQUIRE_SPEC_FULL_ACCEPTS": "1",
            "K3_UAG_DRAFT": "off",
            "K3_TEMPLATES": "1",
            "K3_TRACE": "off",
            "K3_PROFILE": "0",
            "K3_INT8_KDA_QKV": "0",
            "K3_MLA_QUERY_ALIAS": "0",
            "K3_CUDA_INT8_DEQUANT": "on",
            "K3_MOE": "cuda",
            "K3_CUDA_EXPERT_CACHE_LAYERS": "92",
            "K3_CUDA_EXPERT_CACHE_RESERVE": "2GiB",
            "K3_CUDA_EXPERT_CACHE": "0",
            "K3_CUDA_CACHE_TRIM": "1",
            "K3_CUDA_T1_FAST": "1",
            "K3_CUDA_T1_RECORD_ONCE": "0",
            "K3_CUDA_T1_SCRATCH": "0",
            "K3_CUDA_DIRECT_PREAD": "0",
            "K3_CUDA_UPLOAD_PROFILE": "0",
            "K3_CUDA_STAGE_SLOTS": "1",
            "K3_CUDA_UPLOAD_STREAM": "0",
            "K3_COMPILE": "0",
            "K3_SHORTCONV": "auto",
            "K3_SHORTCONV_AUTO_MAX_T": "1",
            "K3_INT8_LM_HEAD": "1",
            "K3_NATIVE_INT8": "on",
            "K3_INT8_LM_HEAD_MAX_T": "1",
            "K3_CUDA_INT8_GEMV_WARPS": "1",
            "K3_SPINE_STREAM_NOCACHE": "1",
            "K3_SPINE_RESIDENT_GB": "0",
            "K3_REQUIRE_SPINE_RESIDENT_LAYERS": "0",
            "K3_REQUIRE_SPINE_RESIDENT_BYTES": "0",
            "K3_SPINE_PRELOAD_DEPTH": "2",
        }
        for key, expected in required.items():
            with self.subTest(key=key):
                self.assertEqual(common.get(key), expected)
        self.assertEqual(common, required)
        self.assertNotIn("K3_CUDA_GROUP_SIZE", common)
        self.assertNotIn("K3_PREAD_RING", common)

    def test_matrix_has_attributable_group_and_ring_edges(self):
        cells = re.findall(
            r'^\s+"\$\{common\} ([^"]+)"$', self.source, re.MULTILINE
        )
        parsed = [dict(token.split("=", 1) for token in cell.split()) for cell in cells]
        self.assertEqual(
            parsed,
            [
                {"K3_CUDA_GROUP_SIZE": "0", "K3_PREAD_RING": "0"},
                {"K3_CUDA_GROUP_SIZE": "4", "K3_PREAD_RING": "0"},
                {"K3_CUDA_GROUP_SIZE": "8", "K3_PREAD_RING": "0"},
                {"K3_CUDA_GROUP_SIZE": "0", "K3_PREAD_RING": "1"},
                {"K3_CUDA_GROUP_SIZE": "4", "K3_PREAD_RING": "1"},
                {"K3_CUDA_GROUP_SIZE": "8", "K3_PREAD_RING": "1"},
            ],
        )
        self.assertIn(
            "--names pipeline-a-g0-r0 pipeline-b-g4-r0 pipeline-c-g8-r0 "
            "pipeline-d-g0-r1 pipeline-e-g4-r1 pipeline-f-g8-r1",
            self.source,
        )

    def test_campaign_shape_oracle_and_post_verifier(self):
        for marker in (
            "--order rotate",
            "--reps 3",
            "--tokens 17",
            "--warmup-steps 2",
            "--timeout 1800",
            '"${python_bin}" "${verifier}" "${output_dir}"',
            'expert-pipeline-verification.json',
            'summarize_expert_pipeline_campaign.py',
            'expert-pipeline-analysis.json',
            'ROUND_SUMMARY.md',
            '--runner "${root}/tools/run_guarded_model.py"',
        ):
            with self.subTest(marker=marker):
                self.assertIn(marker, self.source)
        self.assertIn(
            "readonly expect_token_ids='[17374,13,646,606,142957,37092,387,"
            "7081,306,17374,13,646,14715,91527,16575,387,1280]'",
            self.source,
        )
        self.assertIn(
            "readonly expect_text=' Paris. The Eiffel Tower is located in Paris. "
            "The Louvre Museum is also'",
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
            "memory.max",
            "memory.swap.max",
            '!= "0"',
            "20 * 1024 * 1024",
            "read_bytes approximates physical reads; rchar is logical I/O only",
            "execution counters do not prove read/H2D/kernel timeline overlap",
            '"${python_bin}" "${guarded_runner}" --check-only',
            'echo "evidence directory: ${output_dir}"',
        ):
            with self.subTest(marker=marker):
                self.assertIn(marker, self.source)
        self.assertNotIn("systemctl --user start", self.source)
        self.assertNotIn("systemctl --user restart", self.source)
        self.assertNotIn("systemctl --user stop", self.source)

    def test_inherited_k3_environment_is_fail_closed_before_campaign(self):
        self.assertIn("readonly -a inherited_k3_allowlist=()", self.source)
        self.assertIn("clear_inherited_k3_environment", self.source)
        self.assertIn('[[ "${key}" == K3_* ]] || continue', self.source)
        self.assertIn('unset "${key}"', self.source)
        clear_call = self.source.index("clear_inherited_k3_environment\n")
        config = self.source.index('common="K3_DEV=cuda')
        bench = self.source.index('"${root}/tools/bench.py"')
        self.assertLess(clear_call, config)
        self.assertLess(clear_call, bench)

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
