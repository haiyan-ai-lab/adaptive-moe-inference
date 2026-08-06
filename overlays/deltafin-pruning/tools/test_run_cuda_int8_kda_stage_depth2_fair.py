#!/usr/bin/env python3
"""Static CPU-only contract for the KDA-stage preload-depth harness."""

from pathlib import Path
import unittest


SCRIPT = Path(__file__).with_name("run_cuda_int8_kda_stage_fair.sh")


class KdaStageDepthHarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = SCRIPT.read_text(encoding="utf-8")

    def test_harness_records_explicit_bounded_spine_preload_depth(self):
        self.assertIn(
            'spine_preload_depth="${K3_KDA_STAGE_SPINE_PRELOAD_DEPTH:-1}"',
            self.source,
        )
        self.assertIn(
            'if [[ ! "${spine_preload_depth}" =~ ^[1-4]$ ]]; then',
            self.source,
        )
        self.assertIn('unset K3_SPINE_PRELOAD_DEPTH', self.source)
        self.assertEqual(
            self.source.count('K3_SPINE_PRELOAD_DEPTH=${spine_preload_depth}'),
            1,
        )

    def test_only_kda_stage_changes_between_cells(self):
        self.assertIn('--runner "${root}/tools/run_guarded_model.py"', self.source)
        self.assertIn('${common} K3_INT8_KDA_QKV=0', self.source)
        self.assertIn(
            '${common} K3_INT8_KDA_QKV=1 K3_INT8_KDA_STORAGE=stage',
            self.source,
        )
        self.assertIn('--names packed-t2-kda-off packed-t2-kda-stage-on', self.source)
        self.assertIn('--order rotate', self.source)
        self.assertIn('--reps 3', self.source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
