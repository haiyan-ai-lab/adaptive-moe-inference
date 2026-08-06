"""Static safety contract for structural discovery runner."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class StructuralDiscoveryRunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = Path(__file__).with_name("run_prune_structural_discovery.sh").read_text()

    def test_requires_user_systemd_and_resource_gates(self):
        self.assertIn('INVOCATION_ID', self.text)
        self.assertIn('K3_MEMORY_MAX_GIB=96|100', self.text)
        self.assertIn('memory_max_gib=${K3_MEMORY_MAX_GIB:-96}', self.text)
        self.assertIn('K3_MEMORY_MAX_GIB must be 96 or 100', self.text)
        self.assertIn('K3_MEMORY_MAX_GIB=$memory_max_gib', self.text)
        self.assertIn('MemorySwapMax=0', self.text)
        self.assertIn('memory.max', self.text)
        self.assertIn('memory.swap.max', self.text)
        self.assertIn("protected MusicGen process", self.text)
        self.assertIn("Kimi process already present", self.text)
        self.assertIn('64 * 1024 * 1024', self.text)

    def test_is_short_explicit_approximate_structural_opt_in(self):
        for item in (
            'prune_mode=structural',
            'prune_mode=structural_topk',
            'prune_mode=structural_layer_topk',
            'K3_PRUNE_NONCRITICAL_TOP_K',
            'K3_PRUNE_CRITICAL_TOPK_LAYERS',
            '--layer-aware',
            'K3_PRUNE_ACTIVE_LAYERS=',
            'K3_PRUNE_MOE_BYPASS_LAYERS=',
            'K3_PRUNE_SHARED_EXPERTS=',
            'K3_MOE_TOP_K=$combo_top_k',
            'ACTIVE_LAYERS must be an integer in [16,93]',
            'K3_DISCOVERY_MAX_NEW must be in [6,10]',
            '--chat --chat-no-thinking',
            'analyzer_args=(--top-k "$combo_top_k" --structural)',
            'K3_DISCOVERY_BASELINE=1',
            'exact-baseline',
            'status=1',
            'quality_gate=${K3_QUALITY_GATE:-0}',
            'quality_early_stop=${K3_QUALITY_EARLY_STOP:-$quality_gate}',
            '--allow-quality-early-stop',
            'prefill_discovery=${K3_PREFILL_DISCOVERY:-0}',
            'prefill discovery requires K3_QUALITY_GATE=0 and K3_DISCOVERY_MAX_NEW=1',
            'long_decode_discovery=${K3_LONG_DECODE_DISCOVERY:-0}',
            'long-decode discovery requires K3_QUALITY_GATE=0 and K3_DISCOVERY_MAX_NEW=32',
            'prefill and long-decode discovery modes are mutually exclusive',
            'case "$max_new" in',
            '50|64',
            'must be 50 or 64 for a quality gate; use one longest pass',
            'Inspect streamed output at token 8/16/32/50',
        ):
            self.assertIn(item, self.text)

    def test_quality_gate_accepts_architecture_64_token_contract(self):
        script = Path(__file__).with_name("run_prune_structural_discovery.sh")
        env = os.environ.copy()
        env.pop("INVOCATION_ID", None)
        env.update({"K3_QUALITY_GATE": "1", "K3_DISCOVERY_MAX_NEW": "64"})
        with tempfile.TemporaryDirectory() as output_dir:
            result = subprocess.run(
                ["bash", str(script), "68", "0", "2", output_dir],
                capture_output=True,
                check=False,
                env=env,
                text=True,
            )
        self.assertEqual(result.returncode, 64, result.stderr)
        self.assertIn("refusing direct full-model run", result.stderr)
        self.assertNotIn("must be 50 or 64", result.stderr)


if __name__ == '__main__':
    unittest.main()
