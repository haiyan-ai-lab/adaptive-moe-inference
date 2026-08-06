#!/usr/bin/env python3
"""Long-process OpenAI request benchmark with exact cache/I/O evidence.

This is a benchmark wrapper, not an inference implementation. It imports the
normal ``serve_openai`` module, uses its real HTTP handler, and adds opt-in
request-boundary evidence without changing the server or model runtime.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import http.client
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import long_service_cache_contract as contract
import runtime_io_telemetry


class BenchmarkError(RuntimeError):
    """Required benchmark evidence or deterministic HTTP behavior is absent."""


COUNTERS = ("hits", "misses", "uploads", "evictions", "calls", "routes")
PHASE_TIMES = (
    "resident_io",
    "expert_fetch",
    "compute",
    "moe_kernel",
    "preload_wait",
)
SPEC_COUNTERS = (
    "passes",
    "drafted",
    "accepted",
    "full_accepts",
    "emitted",
    "nodraft",
    "replays",
    "reruns",
)


def _counter_delta(before, after):
    result = {}
    for field in COUNTERS:
        old = before.get(field) if isinstance(before, dict) else None
        new = after.get(field) if isinstance(after, dict) else None
        result[field] = (
            new - old
            if type(old) is int and type(new) is int and new >= old
            else None
        )
    return result


def _numeric_delta(before, after, fields):
    result = {}
    for field in fields:
        old = before.get(field) if isinstance(before, dict) else None
        new = after.get(field) if isinstance(after, dict) else None
        result[field] = (
            new - old
            if type(old) in {int, float}
            and type(new) in {int, float}
            and new >= old
            else None
        )
    return result


def _resident_backend_status(server):
    status = {
        "cuda_int8_dequant": server.kr.spine_fast.cuda_dequant_status(
            server.kr.DEV
        ),
        "int8_lm_head": server.kr._lm_head_runtime_status(),
    }
    shared_status = getattr(server.kr.spine_fast, "shared_resident_status", None)
    if callable(shared_status):
        status["shared_resident"] = shared_status()
    structural = getattr(server.kr, "STRUCTURAL_RUNTIME", None)
    if structural is not None and callable(getattr(structural, "status", None)):
        status["structural_pruning"] = structural.status()
    return status


def install_generation_probe(server, recorder, *, phases, runtime_io=None):
    """Wrap server ``_gen`` and record one exact event per real generation.

    Response-memo hits never call ``_gen``. The verifier therefore treats a
    missing request event as hard evidence that the workload was bypassed.
    """
    runtime_io = runtime_io if runtime_io is not None else runtime_io_telemetry
    original = server._gen
    phase_list = list(phases)
    request_index = 0

    @functools.wraps(original)
    def measured(ids, max_new, on_delta=None):
        nonlocal request_index
        request_index += 1
        if request_index > len(phase_list):
            raise BenchmarkError("server received more requests than manifest")
        phase = phase_list[request_index - 1]
        started = time.perf_counter_ns()
        first_delta = None
        io_before = runtime_io.snapshot()
        cuda_before = server.kr._cuda_moe_runtime_status()
        phase_before = dict(server.kr.TIMES)
        spec_before = server.kr._spec_runtime_status()
        resident_before = _resident_backend_status(server)

        def measured_delta(delta):
            nonlocal first_delta
            if delta and first_delta is None:
                first_delta = time.perf_counter_ns()
            if on_delta is not None:
                on_delta(delta)

        try:
            out, text, finish = original(
                ids, max_new, on_delta=measured_delta if on_delta else None
            )
        except Exception as exc:
            ended = time.perf_counter_ns()
            recorder.emit(
                "request_server_error",
                request_index=request_index,
                phase=phase,
                input_token_ids=list(ids),
                max_new=int(max_new),
                started_monotonic_ns=started,
                ended_monotonic_ns=ended,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            raise
        ended = time.perf_counter_ns()
        io_after = runtime_io.snapshot()
        cuda_after = server.kr._cuda_moe_runtime_status()
        phase_after = dict(server.kr.TIMES)
        spec_after = server.kr._spec_runtime_status()
        resident_after = _resident_backend_status(server)
        recorder.emit(
            "request_server_end",
            request_index=request_index,
            phase=phase,
            input_token_ids=list(ids),
            max_new=int(max_new),
            completion_token_ids=list(out),
            completion_text=text,
            finish_reason=finish,
            started_monotonic_ns=started,
            first_delta_monotonic_ns=first_delta,
            ended_monotonic_ns=ended,
            server_ttft_ns=(
                first_delta - started if first_delta is not None else None
            ),
            server_total_ns=ended - started,
            runtime_io_before=io_before,
            runtime_io_after=io_after,
            runtime_io_delta=runtime_io.delta(io_before, io_after),
            cuda_moe_before=cuda_before,
            cuda_moe_after=cuda_after,
            cuda_moe_delta=_counter_delta(cuda_before, cuda_after),
            phase_time_before_s=phase_before,
            phase_time_after_s=phase_after,
            phase_time_delta_s=_numeric_delta(
                phase_before, phase_after, PHASE_TIMES
            ),
            spec_before=spec_before,
            spec_after=spec_after,
            spec_stats_delta=_numeric_delta(
                spec_before.get("stats", {}),
                spec_after.get("stats", {}),
                SPEC_COUNTERS,
            ),
            resident_backends_before=resident_before,
            resident_backends_after=resident_after,
        )
        return out, text, finish

    server._gen = measured
    return measured


def consume_completion_sse(lines, *, now_ns=time.perf_counter_ns):
    """Consume OpenAI raw-completion SSE and return observable client facts."""
    parts = []
    first_content = None
    finish_reason = None
    done = None
    for raw in lines:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="strict")
        line = raw.strip()
        if not line or not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            done = now_ns()
            break
        try:
            value = json.loads(payload)
            choice = value["choices"][0]
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise BenchmarkError(f"invalid completion SSE payload: {exc}") from exc
        text = choice.get("text")
        if not isinstance(text, str):
            raise BenchmarkError("completion SSE choice.text must be a string")
        if text:
            if first_content is None:
                first_content = now_ns()
            parts.append(text)
        observed_finish = choice.get("finish_reason")
        if observed_finish is not None:
            if observed_finish not in {"length", "stop"}:
                raise BenchmarkError(
                    f"unexpected SSE finish_reason: {observed_finish!r}"
                )
            finish_reason = observed_finish
    if first_content is None:
        raise BenchmarkError("SSE stream produced no first content chunk")
    if done is None:
        raise BenchmarkError("SSE stream ended without [DONE]")
    if finish_reason is None:
        raise BenchmarkError("SSE stream ended without finish_reason")
    return {
        "text": "".join(parts),
        "finish_reason": finish_reason,
        "first_content_ns": first_content,
        "done_ns": done,
    }


def consume_chat_completion_sse(lines, *, now_ns=time.perf_counter_ns):
    """Consume OpenAI chat-completion SSE and return observable client facts."""
    parts = []
    first_content = None
    finish_reason = None
    done = None
    for raw in lines:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="strict")
        line = raw.strip()
        if not line or not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            done = now_ns()
            break
        try:
            value = json.loads(payload)
            choice = value["choices"][0]
            delta = choice.get("delta") or {}
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
            raise BenchmarkError(f"invalid chat SSE payload: {exc}") from exc
        content = delta.get("content", "")
        if not isinstance(content, str):
            raise BenchmarkError("chat SSE choice.delta.content must be a string")
        if content:
            if first_content is None:
                first_content = now_ns()
            parts.append(content)
        observed_finish = choice.get("finish_reason")
        if observed_finish is not None:
            if observed_finish not in {"length", "stop"}:
                raise BenchmarkError(
                    f"unexpected chat SSE finish_reason: {observed_finish!r}"
                )
            finish_reason = observed_finish
    if first_content is None:
        raise BenchmarkError("chat SSE stream produced no first content chunk")
    if done is None:
        raise BenchmarkError("chat SSE stream ended without [DONE]")
    if finish_reason is None:
        raise BenchmarkError("chat SSE stream ended without finish_reason")
    return {
        "text": "".join(parts),
        "finish_reason": finish_reason,
        "first_content_ns": first_content,
        "done_ns": done,
    }


class EventRecorder:
    """Exclusive, flushed JSONL evidence writer safe across handler threads."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.path.open("x", encoding="utf-8")
        self._lock = threading.Lock()

    def emit(self, event, **fields):
        record = {
            "schema": contract.SERVICE_EVENT_SCHEMA,
            "event": event,
            "wall_time_ns": time.time_ns(),
            "monotonic_ns": time.perf_counter_ns(),
            **fields,
        }
        with self._lock:
            self._stream.write(
                json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
            )
            self._stream.flush()

    def close(self):
        with self._lock:
            if not self._stream.closed:
                self._stream.close()


def _canonical_sha256(value):
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _read_manifest(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkError(f"cannot read manifest {path}: {exc}") from exc
    try:
        return contract.validate_manifest(value)
    except contract.ContractError as exc:
        raise BenchmarkError(str(exc)) from exc


def _request_once(host, port, endpoint, body):
    started = time.perf_counter_ns()
    connection = http.client.HTTPConnection(host, port, timeout=3600)
    try:
        connection.request(
            "POST",
            endpoint,
            body=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        if response.status != 200:
            detail = response.read(8192).decode("utf-8", errors="replace")
            raise BenchmarkError(f"HTTP {response.status}: {detail}")
        if "text/event-stream" not in response.getheader("Content-Type", ""):
            raise BenchmarkError("server did not return text/event-stream")
        parser = (
            consume_chat_completion_sse
            if endpoint == "/v1/chat/completions"
            else consume_completion_sse
        )
        parsed = parser(iter(response.readline, b""))
    finally:
        connection.close()
    return {
        **parsed,
        "started_monotonic_ns": started,
        "client_ttft_ns": parsed["first_content_ns"] - started,
        "client_total_ns": parsed["done_ns"] - started,
    }


def _build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--events-jsonl", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--gigatoken", choices=("off",), default="off")
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    if args.host not in {"127.0.0.1", "localhost"}:
        raise BenchmarkError("benchmark server must bind loopback only")
    manifest = _read_manifest(args.manifest)
    recorder = EventRecorder(args.events_jsonl)
    server_http = None
    thread = None
    try:
        # Deferred import keeps all contract and parser tests CPU/GPU neutral.
        import serve_openai as server

        if server.RESPONSE_MEMO_ENTRIES != 0:
            raise BenchmarkError(
                "K3_RESPONSE_MEMO_ENTRIES=0 is required; response memo would "
                "bypass target generation and expert-cache measurement"
            )
        cap = server.MAX_TOKENS_CAP
        requested = manifest["request"]["body"]["max_tokens"]
        if cap not in {0, requested}:
            raise BenchmarkError(
                f"K3_SERVER_MAX_TOKENS must be 0 or {requested}, got {cap}"
            )
        run_start = runtime_io_telemetry.snapshot()
        recorder.emit(
            "service_start",
            manifest=manifest,
            manifest_sha256=_canonical_sha256(manifest),
            runtime_io=run_start,
            pid=os.getpid(),
        )
        server._boot(args.gigatoken)
        install_generation_probe(
            server,
            recorder,
            phases=contract.request_phases(manifest["repetitions"]),
        )
        server_http = server.ThreadingHTTPServer(
            (args.host, args.port), server.Handler
        )
        port = int(server_http.server_address[1])
        thread = threading.Thread(
            target=server_http.serve_forever,
            name="deltafin-long-service-cache",
            daemon=True,
        )
        thread.start()
        recorder.emit(
            "service_ready",
            bind_host=args.host,
            bind_port=port,
            response_memo_entries=server.RESPONSE_MEMO_ENTRIES,
            model_id=server.MODEL_ID,
            config={
                "device": str(server.kr.DEV),
                "spine": server.kr.SPINE,
                "dtype": str(server.kr.DT),
                "approx": server.kr.APPROX,
                "moe_backend": server.kr.MOE_BACKEND,
                "moe_top_k": server.kr.MOE_TOP_K,
                "num_routed_experts": int(server.kr.config.num_experts),
                "num_shared_experts": int(server.kr.config.num_shared_experts),
                "performance_environment": server.kr._performance_env(),
                "spec_exactness_config": server.kr._spec_exactness_config(),
            },
            cuda_moe=server.kr._cuda_moe_runtime_status(),
            resident_backends=_resident_backend_status(server),
            runtime_io=runtime_io_telemetry.snapshot(),
        )
        endpoint = manifest["request"]["endpoint"]
        body = manifest["request"]["body"]
        phases = contract.request_phases(manifest["repetitions"])
        for index, phase in enumerate(phases, start=1):
            observed = _request_once(args.host, port, endpoint, body)
            recorder.emit(
                "request_client_end",
                request_index=index,
                phase=phase,
                endpoint=endpoint,
                response_text=observed["text"],
                finish_reason=observed["finish_reason"],
                started_monotonic_ns=observed["started_monotonic_ns"],
                first_content_monotonic_ns=observed["first_content_ns"],
                ended_monotonic_ns=observed["done_ns"],
                client_ttft_ns=observed["client_ttft_ns"],
                client_total_ns=observed["client_total_ns"],
            )
        final_io = runtime_io_telemetry.snapshot()
        recorder.emit(
            "service_end",
            runtime_io=final_io,
            runtime_io_delta=runtime_io_telemetry.delta(run_start, final_io),
            cuda_moe=server.kr._cuda_moe_runtime_status(),
            resident_backends=_resident_backend_status(server),
        )
        return 0
    except Exception as exc:
        recorder.emit(
            "benchmark_error", error_type=type(exc).__name__, error=str(exc)
        )
        raise
    finally:
        if server_http is not None:
            server_http.shutdown()
            server_http.server_close()
        if thread is not None:
            thread.join(timeout=10)
        recorder.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BenchmarkError as exc:
        sys.stderr.write(str(exc) + "\n")
        raise SystemExit(2) from exc
