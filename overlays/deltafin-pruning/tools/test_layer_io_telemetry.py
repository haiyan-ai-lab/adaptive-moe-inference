#!/usr/bin/env python3
"""CPU-only contracts for opt-in per-layer spine and expert I/O evidence."""

import os
import sys
import unittest
from unittest import mock


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch_v2  # noqa: E402
import spine_fast  # noqa: E402


class LayerIOTelemetryTests(unittest.TestCase):
    def tearDown(self):
        fetch_v2.reset_layer_expert_io_stats()
        spine_fast.reset_layer_io_stats()
        spine_fast.reset_shared_resident_cache()

    def test_spine_payload_separates_shared_from_fixed(self):
        lay = {
            "items": [
                ("shared", "model.layers.1.shared_experts.up", (4, 8), 0, 32, 0, 4),
                ("fixed", "model.layers.1.self_attn.q", (8, 8), 32, 64, 4, 8),
            ],
            "oplan": [
                ("norm", "model.layers.1.norm", "BF16", (8,), 0, 16, "/tmp/norm"),
            ],
        }
        payload = spine_fast._layout_io_payload(lay)
        self.assertEqual(payload["shared_bytes"], 40)
        self.assertEqual(payload["fixed_bytes"], 96)
        self.assertEqual(payload["total_bytes"], 136)

        with mock.patch.object(spine_fast, "LAYER_IO_ENABLED", True):
            spine_fast._record_layer_io("model.layers.1.", lay, 0.25)
            spine_fast._record_layer_io("model.layers.1.", lay, 0.50)
            snapshot = spine_fast.layer_io_snapshot()
        self.assertEqual(snapshot["totals"]["calls"], 2)
        self.assertEqual(snapshot["totals"]["shared_bytes"], 80)
        self.assertEqual(snapshot["totals"]["fixed_bytes"], 192)
        self.assertAlmostEqual(snapshot["totals"]["read_s"], 0.75)

    def test_expert_layer_totals_preserve_layer_and_mode(self):
        with mock.patch.object(fetch_v2, "LAYER_IO_ENABLED", True):
            fetch_v2._record_layer_expert_io(7, 16, 15, 10, 20, "grouped_eager")
            fetch_v2._record_layer_expert_io(7, 16, 16, 30, 40, "grouped_eager")
            fetch_v2._record_layer_expert_io(8, 8, 8, 50, 60, "pread_layer")
            snapshot = fetch_v2.layer_expert_io_snapshot()
        self.assertEqual(snapshot["totals"]["calls"], 3)
        self.assertEqual(snapshot["totals"]["requested_experts"], 40)
        self.assertEqual(snapshot["totals"]["completed_experts"], 39)
        self.assertEqual(
            snapshot["totals"]["expert_bytes"],
            39 * fetch_v2.EXPERT_SPAN,
        )
        self.assertEqual(snapshot["by_layer"]["7"]["modes"], {"grouped_eager": 2})
        self.assertEqual(snapshot["by_layer"]["8"]["modes"], {"pread_layer": 1})

    def test_shared_resident_cache_replays_exact_packed_bytes(self):
        qbuf = bytearray(b"........")
        scbuf = bytearray(b"....")
        other = bytearray()
        bufs = (memoryview(qbuf), memoryview(scbuf), memoryview(other))
        planned = [
            ("/tmp/layer.shared_experts.up.i8", 0, 0, 0, 4),
            ("/tmp/layer.self_attn.q.i8", 0, 0, 4, 4),
        ]
        with mock.patch.object(spine_fast, "_SHARED_RESIDENT_LIMIT", 16):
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


if __name__ == "__main__":
    unittest.main()
