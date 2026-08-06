#!/usr/bin/env python3
"""GPU-free behavior tests for long-lived OpenAI cache instrumentation."""

from __future__ import annotations

import io
import json
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import long_service_cache_benchmark as benchmark


class _Recorder:
    def __init__(self):
        self.events = []

    def emit(self, event, **fields):
        self.events.append({"event": event, **fields})


class _Runtime:
    def __init__(self):
        self.n = 0

    def snapshot(self):
        self.n += 1
        return {"snapshot": self.n}

    def delta(self, before, after):
        return {"before": before["snapshot"], "after": after["snapshot"]}


class InstrumentationTests(unittest.TestCase):
    def test_generation_wrapper_records_exact_ids_io_cache_and_ttft(self):
        recorder = _Recorder()
        runtime = _Runtime()
        cache_states = iter(
            [
                {
                    "active": True,
                    "capacity": 368,
                    "hits": 1,
                    "misses": 2,
                    "uploads": 2,
                    "evictions": 0,
                    "calls": 1,
                    "routes": 16,
                },
                {
                    "active": True,
                    "capacity": 368,
                    "hits": 5,
                    "misses": 6,
                    "uploads": 6,
                    "evictions": 2,
                    "calls": 3,
                    "routes": 48,
                },
            ]
        )

        class KR:
            dequant_calls = 0
            head_calls = 0
            TIMES = {
                "resident_io": 1.0,
                "expert_fetch": 2.0,
                "compute": 3.0,
                "moe_kernel": 4.0,
                "preload_wait": 5.0,
            }

            @staticmethod
            def _cuda_moe_runtime_status():
                return next(cache_states)

            @staticmethod
            def _spec_runtime_status():
                return {
                    "stats": {
                        "passes": 1,
                        "drafted": 1,
                        "accepted": 1,
                        "full_accepts": 1,
                    }
                }

            @staticmethod
            def _lm_head_runtime_status():
                return {
                    "active": True,
                    "native_calls": KR.head_calls,
                    "fallback_calls": 0,
                    "failures": 0,
                }

            class spine_fast:
                @staticmethod
                def cuda_dequant_status(_device):
                    return {
                        "active_at_end": True,
                        "calls": KR.dequant_calls,
                        "fallback_calls": 0,
                        "failures": 0,
                    }

                @staticmethod
                def shared_resident_status():
                    return {"resident_bytes": 8854685696, "hits": 10}

            DEV = "cuda"

        class Server:
            kr = KR()

            @staticmethod
            def _gen(ids, max_new, on_delta=None):
                on_delta(" Paris")
                KR.dequant_calls = 92
                KR.head_calls = 2
                KR.TIMES = {
                    "resident_io": 2.5,
                    "expert_fetch": 4.0,
                    "compute": 7.0,
                    "moe_kernel": 5.0,
                    "preload_wait": 5.5,
                }
                return [17374, 13], " Paris.", "length"

        original = Server._gen
        clock = iter([100, 110, 150])
        with mock.patch.object(
            benchmark.time, "perf_counter_ns", side_effect=lambda: next(clock)
        ):
            benchmark.install_generation_probe(
                Server,
                recorder,
                phases=["cold"],
                runtime_io=runtime,
            )
            deltas = []
            out = Server._gen([1008, 10484], 2, on_delta=deltas.append)
        self.assertEqual(out, ([17374, 13], " Paris.", "length"))
        self.assertEqual(deltas, [" Paris"])
        self.assertIsNot(Server._gen, original)
        event = recorder.events[0]
        self.assertEqual(event["event"], "request_server_end")
        self.assertEqual(event["phase"], "cold")
        self.assertEqual(event["completion_token_ids"], [17374, 13])
        self.assertEqual(event["server_ttft_ns"], 10)
        self.assertEqual(event["server_total_ns"], 50)
        self.assertEqual(event["runtime_io_delta"], {"before": 1, "after": 2})
        self.assertEqual(
            event["cuda_moe_delta"],
            {
                "hits": 4,
                "misses": 4,
                "uploads": 4,
                "evictions": 2,
                "calls": 2,
                "routes": 32,
            },
        )
        self.assertEqual(
            event["phase_time_delta_s"],
            {
                "resident_io": 1.5,
                "expert_fetch": 2.0,
                "compute": 4.0,
                "moe_kernel": 1.0,
                "preload_wait": 0.5,
            },
        )
        self.assertEqual(event["spec_after"]["stats"]["passes"], 1)
        self.assertEqual(
            event["resident_backends_after"]["cuda_int8_dequant"]["calls"],
            92,
        )
        self.assertEqual(
            event["resident_backends_after"]["int8_lm_head"]["native_calls"],
            2,
        )
        self.assertEqual(
            event["resident_backends_after"]["shared_resident"]["resident_bytes"],
            8854685696,
        )

    def test_generation_error_is_recorded_and_reraised(self):
        recorder = _Recorder()
        runtime = _Runtime()

        class KR:
            TIMES = {}
            DEV = "cuda"

            @staticmethod
            def _cuda_moe_runtime_status():
                return {"active": True, "capacity": 368}

            @staticmethod
            def _spec_runtime_status():
                return {"stats": {}}

            @staticmethod
            def _lm_head_runtime_status():
                return {}

            class spine_fast:
                @staticmethod
                def cuda_dequant_status(_device):
                    return {}

        class Server:
            kr = KR()

            @staticmethod
            def _gen(ids, max_new, on_delta=None):
                raise RuntimeError("boom")

        benchmark.install_generation_probe(
            Server, recorder, phases=["cold"], runtime_io=runtime
        )
        with self.assertRaisesRegex(RuntimeError, "boom"):
            Server._gen([1], 1, on_delta=lambda _value: None)
        self.assertEqual(recorder.events[0]["event"], "request_server_error")
        self.assertEqual(recorder.events[0]["error_type"], "RuntimeError")


class StreamingClientTests(unittest.TestCase):
    def test_sse_parser_reports_first_content_text_and_finish(self):
        lines = [
            b'data: {"choices":[{"text":" Paris","finish_reason":null}]}\n',
            b"\n",
            b'data: {"choices":[{"text":".","finish_reason":null}]}\n',
            b"\n",
            b'data: {"choices":[{"text":"","finish_reason":"length"}]}\n',
            b"\n",
            b"data: [DONE]\n",
            b"\n",
        ]
        result = benchmark.consume_completion_sse(iter(lines), now_ns=iter([10, 20]).__next__)
        self.assertEqual(result["text"], " Paris.")
        self.assertEqual(result["finish_reason"], "length")
        self.assertEqual(result["first_content_ns"], 10)
        self.assertEqual(result["done_ns"], 20)

    def test_sse_without_done_or_content_fails_closed(self):
        with self.assertRaisesRegex(benchmark.BenchmarkError, "first content"):
            benchmark.consume_completion_sse(
                iter([b'data: {"choices":[{"text":"","finish_reason":"length"}]}\n']),
                now_ns=lambda: 1,
            )

    def test_chat_sse_parser_reports_content_and_finish(self):
        lines = [
            b'data: {"choices":[{"delta":{"content":"hello"},"finish_reason":null}]}\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n',
            b'data: [DONE]\n',
        ]
        result = benchmark.consume_chat_completion_sse(
            iter(lines), now_ns=iter([10, 20]).__next__
        )
        self.assertEqual(result["text"], "hello")
        self.assertEqual(result["finish_reason"], "length")
        self.assertEqual(result["first_content_ns"], 10)
        self.assertEqual(result["done_ns"], 20)


if __name__ == "__main__":
    unittest.main(verbosity=2)
