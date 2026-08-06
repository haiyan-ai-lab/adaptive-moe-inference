#!/usr/bin/env python3
"""Four-request OpenAI service benchmark for 68-layer shared residency."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import long_service_cache_benchmark as base
import gpu_duty_telemetry
import prune_shared_service_contract as contract
import runtime_io_telemetry


def _read_manifest(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        return contract.validate_manifest(value)
    except (OSError, json.JSONDecodeError, contract.ContractError) as exc:
        raise base.BenchmarkError(f"invalid pruning service manifest: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--events-jsonl", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args(argv)
    if args.host not in {"127.0.0.1", "localhost"}:
        raise base.BenchmarkError("benchmark server must bind loopback only")

    manifest = _read_manifest(args.manifest)
    mode = os.environ.get("K3_SHARED_SERVICE_MODE", "lazy").strip().lower()
    if mode not in {"baseline", "lazy", "preloaded"}:
        raise base.BenchmarkError("K3_SHARED_SERVICE_MODE must be baseline, lazy, or preloaded")
    process_started_ns = time.perf_counter_ns()
    recorder = base.EventRecorder(args.events_jsonl)
    server_http = None
    thread = None
    gpu_sampler = None
    try:
        import serve_openai as server

        if server.RESPONSE_MEMO_ENTRIES != 0:
            raise base.BenchmarkError("K3_RESPONSE_MEMO_ENTRIES=0 is required")
        if server.MAX_TOKENS_CAP not in {0, 10}:
            raise base.BenchmarkError("K3_SERVER_MAX_TOKENS must be 0 or 10")
        phases = [item["phase"] for item in manifest["requests"]]
        run_start = runtime_io_telemetry.snapshot()
        recorder.emit(
            "service_start",
            manifest=manifest,
            manifest_sha256=base._canonical_sha256(manifest),
            runtime_io=run_start,
            pid=os.getpid(),
            service_mode=mode,
        )
        gpu_duty_required = os.environ.get("K3_REQUIRE_GPU_DUTY", "0") == "1"
        gpu_sampler = gpu_duty_telemetry.DutySampler(
            recorder, interval_seconds=1.0, required=gpu_duty_required
        )
        gpu_sampler.start()
        server._boot("off")
        preload_event = None
        if mode == "preloaded":
            preload_started_ns = time.perf_counter_ns()
            preload_io_before = runtime_io_telemetry.snapshot()
            preload_status = server.kr.prewarm_shared_resident(server._layers)
            preload_io_after = runtime_io_telemetry.snapshot()
            preload_event = {
                "started_monotonic_ns": preload_started_ns,
                "ended_monotonic_ns": time.perf_counter_ns(),
                "runtime_io_before": preload_io_before,
                "runtime_io_after": preload_io_after,
                "runtime_io_delta": runtime_io_telemetry.delta(
                    preload_io_before, preload_io_after
                ),
                "shared_resident": preload_status,
            }
            recorder.emit("shared_prewarm_end", **preload_event)
        base.install_generation_probe(server, recorder, phases=phases)
        server_http = server.ThreadingHTTPServer((args.host, args.port), server.Handler)
        port = int(server_http.server_address[1])
        thread = threading.Thread(
            target=server_http.serve_forever,
            name="deltafin-prune-shared-service",
            daemon=True,
        )
        thread.start()
        recorder.emit(
            "service_ready",
            bind_host=args.host,
            bind_port=port,
            response_memo_entries=server.RESPONSE_MEMO_ENTRIES,
            model_id=server.MODEL_ID,
            service_mode=mode,
            gpu_duty_required=gpu_duty_required,
            startup_to_ready_ns=time.perf_counter_ns() - process_started_ns,
            prewarm=preload_event,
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
            },
            cuda_moe=server.kr._cuda_moe_runtime_status(),
            resident_backends=base._resident_backend_status(server),
            runtime_io=runtime_io_telemetry.snapshot(),
        )
        for index, request in enumerate(manifest["requests"], start=1):
            recorder.emit(
                "request_client_start",
                request_index=index,
                phase=request["phase"],
                endpoint=request["endpoint"],
            )
            observed = base._request_once(
                args.host, port, request["endpoint"], request["body"]
            )
            recorder.emit(
                "request_client_end",
                request_index=index,
                phase=request["phase"],
                endpoint=request["endpoint"],
                response_text=observed["text"],
                finish_reason=observed["finish_reason"],
                started_monotonic_ns=observed["started_monotonic_ns"],
                first_content_monotonic_ns=observed["first_content_ns"],
                ended_monotonic_ns=observed["done_ns"],
                client_ttft_ns=observed["client_ttft_ns"],
                client_total_ns=observed["client_total_ns"],
            )
        gpu_sampler.stop()
        gpu_sampler = None
        final_io = runtime_io_telemetry.snapshot()
        recorder.emit(
            "service_end",
            runtime_io=final_io,
            runtime_io_delta=runtime_io_telemetry.delta(run_start, final_io),
            cuda_moe=server.kr._cuda_moe_runtime_status(),
            resident_backends=base._resident_backend_status(server),
        )
        return 0
    except Exception as exc:
        recorder.emit("benchmark_error", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        if server_http is not None:
            server_http.shutdown()
            server_http.server_close()
        if thread is not None:
            thread.join(timeout=10)
        if gpu_sampler is not None:
            gpu_sampler.stop(suppress_error=True)
        recorder.close()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except base.BenchmarkError as exc:
        sys.stderr.write(str(exc) + "\n")
        raise SystemExit(2) from exc
