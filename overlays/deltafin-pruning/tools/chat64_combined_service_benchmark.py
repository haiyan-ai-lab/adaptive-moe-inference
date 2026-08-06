#!/usr/bin/env python3
"""One-process paired T1/T2 quality smoke for predicted-best chat64 service."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chat64_combined_service_contract as contract
import gpu_duty_telemetry
import long_service_cache_benchmark as base
import runtime_io_telemetry


EXPECTED_SHARED_BYTES = 8_326_047_744
EXPECTED_SHARED_ENTRIES = 378
EXPECTED_SHARED_LAYERS = 63


def _load_manifest(path):
    try:
        return contract.validate_manifest(json.loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, contract.ContractError) as exc:
        raise base.BenchmarkError(f"invalid combined manifest: {exc}") from exc


def _body(prompt, max_new):
    return {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_new,
        "stream": True,
        "temperature": 0,
        "thinking": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--events-jsonl", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args(argv)
    if args.host not in {"127.0.0.1", "localhost"}:
        raise base.BenchmarkError("benchmark server must bind loopback only")

    manifest = _load_manifest(args.manifest)
    t1_only = manifest.get("run_mode") == "t1-only"
    phases = [
        f"{request['domain']}-{mode}"
        for request in manifest["requests"]
        for mode in (
            (request.get("candidate_mode", "t2"),)
            if request.get("t1_oracle") else (("t1",) if t1_only else ("t1", "t2"))
        )
    ]
    recorder = base.EventRecorder(args.events_jsonl)
    captured_server_events = []
    original_emit = recorder.emit

    def collecting_emit(event, **fields):
        if event == "request_server_end":
            captured_server_events.append(dict(fields))
        original_emit(event, **fields)

    recorder.emit = collecting_emit
    server_http = None
    thread = None
    gpu_sampler = None
    process_started_ns = time.perf_counter_ns()
    run_start = runtime_io_telemetry.snapshot()
    quality_failure = None
    try:
        import serve_openai as server

        if server.RESPONSE_MEMO_ENTRIES != 0:
            raise base.BenchmarkError("K3_RESPONSE_MEMO_ENTRIES=0 is required")
        if server.MAX_TOKENS_CAP != manifest["max_new"]:
            raise base.BenchmarkError("K3_SERVER_MAX_TOKENS must equal manifest max_new")
        recorder.emit(
            "service_start",
            manifest=manifest,
            manifest_sha256=base._canonical_sha256(manifest),
            runtime_io=run_start,
            pid=os.getpid(),
            service_mode="chat64-combined-paired",
        )
        gpu_sampler = gpu_duty_telemetry.DutySampler(recorder, interval_seconds=1.0, required=False)
        gpu_sampler.start()
        server._boot("off")

        for request in manifest["requests"]:
            ids, _, _ = server._encode_chat(
                [{"role": "user", "content": request["prompt"]}], thinking=False
            )
            prefix = list(manifest["prefix_token_ids"])
            if list(ids[: len(prefix)]) != prefix:
                raise base.BenchmarkError(f"{request['domain']} prompt misses audited prefix")
            recorder.emit(
                "prompt_contract_audit",
                domain=request["domain"],
                prompt=request["prompt"],
                input_token_ids=list(ids),
                prefix_token_ids=prefix,
                prefix_match=True,
            )

        preload_started_ns = time.perf_counter_ns()
        preload_io_before = runtime_io_telemetry.snapshot()
        preload_status = server.kr.prewarm_shared_resident(server._layers)
        preload_io_after = runtime_io_telemetry.snapshot()
        if (
            preload_status.get("resident_bytes") != EXPECTED_SHARED_BYTES
            or preload_status.get("entries") != EXPECTED_SHARED_ENTRIES
            or preload_status.get("layers") != EXPECTED_SHARED_LAYERS
            or preload_status.get("capacity_rejections") != 0
        ):
            raise base.BenchmarkError(f"shared prewarm contract failed: {preload_status}")
        recorder.emit(
            "shared_prewarm_end",
            started_monotonic_ns=preload_started_ns,
            ended_monotonic_ns=time.perf_counter_ns(),
            runtime_io_before=preload_io_before,
            runtime_io_after=preload_io_after,
            runtime_io_delta=runtime_io_telemetry.delta(preload_io_before, preload_io_after),
            shared_resident=preload_status,
        )

        prefix_status = server._prefix_cache.status()
        if (
            not prefix_status.get("enabled")
            or not prefix_status.get("ready")
            or prefix_status.get("tokens") != len(manifest["prefix_token_ids"])
        ):
            raise base.BenchmarkError(f"prefix cache not ready: {prefix_status}")

        spec_mode = {"enabled": False}
        request_spec_events = []
        original_generate = server.kr.generate
        original_spec_status = server.kr._spec_runtime_status

        def generate_with_pair_mode(*gargs, **gkwargs):
            if "spec" in gkwargs:
                raise base.BenchmarkError("unexpected explicit spec argument")
            gkwargs["spec"] = bool(spec_mode["enabled"])
            gkwargs["verifier_events"] = request_spec_events
            return original_generate(*gargs, **gkwargs)

        server.kr.generate = generate_with_pair_mode

        def request_spec_status(verifier_events=None):
            selected = request_spec_events if verifier_events is None else verifier_events
            return original_spec_status(selected)

        server.kr._spec_runtime_status = request_spec_status
        base.install_generation_probe(server, recorder, phases=phases)
        server_http = server.ThreadingHTTPServer((args.host, args.port), server.Handler)
        port = int(server_http.server_address[1])
        thread = threading.Thread(target=server_http.serve_forever, daemon=True)
        thread.start()
        recorder.emit(
            "service_ready",
            bind_host=args.host,
            bind_port=port,
            response_memo_entries=server.RESPONSE_MEMO_ENTRIES,
            startup_to_ready_ns=time.perf_counter_ns() - process_started_ns,
            config={
                "profile": manifest["profile"],
                "moe_top_k": server.kr.MOE_TOP_K,
                "num_routed_experts": int(server.kr.config.num_experts),
                "num_shared_experts": int(server.kr.config.num_shared_experts),
                "performance_environment": server.kr._performance_env(),
            },
            cuda_moe=server.kr._cuda_moe_runtime_status(),
            resident_backends=base._resident_backend_status(server),
            runtime_io=runtime_io_telemetry.snapshot(),
        )

        request_index = 0
        for request in manifest["requests"]:
            pair = {}
            candidate_mode = "t1" if t1_only else request.get("candidate_mode", "t2")
            modes = (
                ((candidate_mode, candidate_mode == "t2"),)
                if request.get("t1_oracle") else ((("t1", False),) if t1_only else (("t1", False), ("t2", True)))
            )
            if request.get("t1_oracle"):
                pair["reference"] = dict(request["t1_oracle"])
                recorder.emit(
                    "external_t1_oracle",
                    domain=request["domain"],
                    source=manifest.get("rerun_of"),
                    **pair["reference"],
                )
            for mode, enabled in modes:
                request_index += 1
                spec_mode["enabled"] = enabled
                request_spec_events.clear()
                phase = f"{request['domain']}-{mode}"
                recorder.emit(
                    "request_client_start",
                    request_index=request_index,
                    phase=phase,
                    domain=request["domain"],
                    spec_enabled=enabled,
                )
                observed = base._request_once(
                    args.host,
                    port,
                    "/v1/chat/completions",
                    _body(request["prompt"], manifest["max_new"]),
                )
                recorder.emit(
                    "request_client_end",
                    request_index=request_index,
                    phase=phase,
                    domain=request["domain"],
                    spec_enabled=enabled,
                    response_text=observed["text"],
                    finish_reason=observed["finish_reason"],
                    started_monotonic_ns=observed["started_monotonic_ns"],
                    first_content_monotonic_ns=observed["first_content_ns"],
                    ended_monotonic_ns=observed["done_ns"],
                    client_ttft_ns=observed["client_ttft_ns"],
                    client_total_ns=observed["client_total_ns"],
                )
                if len(captured_server_events) != request_index:
                    raise base.BenchmarkError("missing paired server event")
                pair[mode] = captured_server_events[-1]

            reference = pair["reference"] if "reference" in pair else pair["t1"]
            candidate = pair["t1"] if t1_only else (pair[candidate_mode] if request.get("t1_oracle") else pair["t2"])
            ids_match = None if t1_only else reference.get("completion_token_ids") == candidate.get("completion_token_ids")
            text_match = None if t1_only else reference.get("completion_text") == candidate.get("completion_text")
            if manifest.get("diagnostic") is True:
                semantic_ok, semantic_errors = True, []
            else:
                semantic_ok, semantic_errors = contract.semantic_smoke(
                    candidate.get("completion_text"), request["required_term_groups"]
                )
            exact = True if t1_only else bool(ids_match and text_match)
            recorder.emit(
                "paired_quality_gate",
                domain=request["domain"],
                candidate_mode=candidate_mode,
                run_mode=manifest.get("run_mode", "paired"),
                exact_token_ids=ids_match,
                exact_text=text_match,
                semantic_smoke_pass=semantic_ok,
                semantic_errors=semantic_errors,
                t1_completion_token_ids=reference.get("completion_token_ids"),
                t2_completion_token_ids=candidate.get("completion_token_ids"),
                t1_completion_text=reference.get("completion_text"),
                t2_completion_text=candidate.get("completion_text"),
            )
            if not exact or not semantic_ok:
                quality_failure = {
                    "domain": request["domain"],
                    "exact": exact,
                    "semantic_smoke_pass": semantic_ok,
                    "semantic_errors": semantic_errors,
                }
                recorder.emit("quality_funnel_stop", **quality_failure)
                break

        if gpu_sampler is not None:
            gpu_sampler.stop()
            gpu_sampler = None
        recorder.emit(
            "service_end",
            completed_domains=(
                len(manifest["requests"]) if quality_failure is None
                else next(i for i, item in enumerate(manifest["requests"]) if item["domain"] == quality_failure["domain"]) + 1
            ),
            quality_failure=quality_failure,
            runtime_io=runtime_io_telemetry.snapshot(),
            runtime_io_delta=runtime_io_telemetry.delta(run_start, runtime_io_telemetry.snapshot()),
            cuda_moe=server.kr._cuda_moe_runtime_status(),
            resident_backends=base._resident_backend_status(server),
        )
        return 0 if quality_failure is None else 4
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
