#!/usr/bin/env python3
"""CPU contracts for exact packed shared-expert host residency."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


sys.path.insert(0, str(Path(__file__).parent))
import spine_fast  # noqa: E402


class SharedResidentTest(unittest.TestCase):
    def setUp(self):
        self.old_limit = spine_fast._SHARED_RESIDENT_LIMIT
        spine_fast._SHARED_RESIDENT_LIMIT = 1024
        spine_fast.reset_shared_resident_cache()

    def tearDown(self):
        spine_fast.reset_shared_resident_cache()
        spine_fast._SHARED_RESIDENT_LIMIT = self.old_limit

    def test_prewarm_reads_only_shared_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shared = root / "layer.shared_experts.weight.i8"
            fixed = root / "layer.self_attn.weight.i8"
            shared.write_bytes(b"shared")
            fixed.write_bytes(b"fixed!")
            layout = {
                "jobs": [
                    (str(shared), 0, 0, 0, 6),
                    (str(fixed), 0, 0, 6, 6),
                ]
            }
            first = spine_fast.prewarm_shared_resident(
                [("language_model.model.layers.1.", layout)], nocache=False
            )
            second = spine_fast.prewarm_shared_resident(
                [("language_model.model.layers.1.", layout)], nocache=False
            )
        self.assertEqual(first["resident_bytes"], 6)
        self.assertEqual(first["entries"], 1)
        self.assertEqual(first["layers"], 1)
        self.assertEqual(first["prewarm_bytes"], 6)
        self.assertEqual(second["resident_bytes"], 6)
        self.assertEqual(second["admissions"], 1)
        self.assertEqual(second["prewarm_calls"], 2)

    def test_replay_is_byte_exact_and_leaves_fixed_job_on_disk(self):
        qbuf = bytearray(b"........")
        scbuf = bytearray(b"....")
        other = bytearray()
        bufs = (memoryview(qbuf), memoryview(scbuf), memoryview(other))
        planned = [
            ("/tmp/layer.shared_experts.up.i8", 0, 0, 0, 4),
            ("/tmp/layer.self_attn.q.i8", 0, 0, 4, 4),
        ]
        key = spine_fast._shared_resident_key(planned[0][0], 0, 4)
        self.assertTrue(spine_fast._shared_resident_admit(
            key, b"ABCD", "model.layers.1."
        ))
        disk_jobs, misses = spine_fast._prepare_shared_resident_jobs(
            planned, bufs, "model.layers.1."
        )
        status = spine_fast.shared_resident_status()
        self.assertEqual(qbuf, bytearray(b"ABCD...."))
        self.assertEqual(len(disk_jobs), 1)
        self.assertEqual(misses, [])
        self.assertEqual(status["resident_bytes"], 4)
        self.assertEqual(status["hit_bytes"], 4)
        self.assertEqual(status["layers"], 1)

    def test_capacity_rejection_is_fail_visible(self):
        with mock.patch.object(spine_fast, "_SHARED_RESIDENT_LIMIT", 3):
            self.assertFalse(spine_fast._shared_resident_admit(
                ("x", 0, 4), b"ABCD", "layer.1."
            ))
            status = spine_fast.shared_resident_status()
        self.assertEqual(status["resident_bytes"], 0)
        self.assertEqual(status["capacity_rejections"], 1)


if __name__ == "__main__":
    unittest.main()
