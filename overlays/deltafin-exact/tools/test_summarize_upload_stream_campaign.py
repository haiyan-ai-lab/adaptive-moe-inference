#!/usr/bin/env python3
"""GPU-free tests for c0 upload-stream campaign analysis."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_upload_stream_campaign as summary


def result(name, repetition):
    stream = name != summary.CONFIGS[0]
    slots = 2 if name == summary.CONFIGS[2] else 1
    environment = dict(summary.EXPECTED, K3_CUDA_STAGE_SLOTS=str(slots), K3_CUDA_UPLOAD_STREAM="1" if stream else "0")
    cuda = {"active": True, "enabled": True, "selected_backend": "cuda", "requested_capacity": 0, "capacity": 0, "entries": 0, "group_size_requested": 4, "stage_slots": slots, "upload_stream_enabled": stream, "sync_fallbacks": 0, "grouped_failclosed": 0, "upload_stream_created": stream, "upload_events": 20 if stream else 0, "upload_waits": 20 if stream else 0}
    return {"config_name": name, "repetition": repetition, "valid": True, "output_match": True, "timed_out": False, "environment_delta": environment, "parsed": {"completion_token_ids": summary.TOKENS, "completion_text": summary.TEXT, "process_vm_swap_bytes": 0, "system_swap_free_change_bytes": 0, "steady_tps": 1.0 + 0.01 * slots, "prefill_s": 2.0, "inference_s": 3.0, "steady_physical_read_bytes_approx_per_token": 4.0, "steady_logical_rchar_per_token": 5.0, "phase_seconds": {key: 1.0 for key in summary.PHASES}, "runner_runtime": {"cuda_moe": cuda}}}


class SummaryTests(unittest.TestCase):
    def test_valid_campaign_and_corruption_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for rep in (1, 2, 3):
                for index, name in enumerate(summary.CONFIGS):
                    run = root / f"run-{rep}{index}-{name}"
                    run.mkdir()
                    (run / "result.json").write_text(json.dumps(result(name, rep)))
            report = summary.build(root)
            self.assertTrue(report["valid"], report["errors"])
            self.assertEqual(set(report["comparisons"]), {"upload-stream", "two-stage"})
            self.assertIn("## AMPLIFICATION", summary.markdown(report))
            bad = next(root.glob("run-*/result.json"))
            payload = json.loads(bad.read_text())
            payload["parsed"]["runner_runtime"]["cuda_moe"]["capacity"] = 1
            bad.write_text(json.dumps(payload))
            self.assertFalse(summary.build(root)["valid"])


if __name__ == "__main__":
    unittest.main()
