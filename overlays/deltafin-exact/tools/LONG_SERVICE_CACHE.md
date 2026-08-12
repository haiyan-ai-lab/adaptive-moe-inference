# Long-lived OpenAI expert-cache campaign

Purpose: measure one real OpenAI-compatible server process across five
identical exact requests. Request 1 is cold, request 2 is second-request, and
requests 3-5 form steady evidence. This measures process-global CUDA expert
cache reuse. Every request still receives a fresh KV/KDA state cache.

No runtime source is patched. `long_service_cache_benchmark.py` imports the
normal `serve_openai` handler and wraps only its benchmark invocation boundary.
`K3_RESPONSE_MEMO_ENTRIES=0` is mandatory; otherwise identical responses would
bypass model execution and invalidate cache evidence.

## Start

Run from repository root. Pick a new evidence path:

```bash
unit=deltafin-long-service-cache-20260802-r1
out="$PWD/bench-results/cuda-long-service-cache-20260802-r1"
systemd-run --user \
  --unit="$unit" \
  --collect \
  --wait \
  --same-dir \
  --property=Type=exec \
  --property=MemoryMax=96G \
  --property=MemorySwapMax=0 \
  -- \
  tools/run_cuda_long_service_cache.sh "$out"
```

The pre-exec guard refuses to start when any protected workload, concurrent
Kimi/OpenAI service, or non-UI same-user NVIDIA UVM client exists; when
MemAvailable is below 64 GiB; or when cgroup limits differ from 96 GiB/zero
swap. Guard and benchmark share the same model lock across `exec`, closing the
check/start race.

## Observe

```bash
systemctl --user status "$unit" --no-pager
journalctl --user -u "$unit" -n 80 --no-pager
```

Do not restart a running campaign. Its exclusive evidence directory prevents
overwriting or mixing requests from different process lifetimes.

## Roll back / stop

```bash
systemctl --user stop "$unit"
systemctl --user reset-failed "$unit"
```

Stopping only terminates benchmark transient unit. No model files, runtime
defaults, service definitions, or expert files are changed. A stopped campaign
is incomplete evidence and must not be promoted; rerun into a new directory.

## Evidence contract

- `manifest.json`: fixed prompt, input IDs, output IDs/text, max tokens, five
  repetitions.
- `guard.json`: protected-workload, Kimi, OpenAI and UVM checks; lock; >=64 GiB; MemoryMax=96G;
  MemorySwapMax=0.
- `events.jsonl`: service start/ready/end plus paired server/client event for
  every request.
- `long-service-cache-verification.json`: fail-closed raw verification and
  cold/second/steady statistics.
- `ROUND_SUMMARY.md`: measured gain, read effect, Amdahl diagnostic and
  AMPLIFICATION queue.

Metrics include server and client TTFT/total, steady TPS, `/proc/<pid>/io`
`read_bytes`, `rchar`, CUDA cache hit/miss/upload/eviction, fetch/compute phase
timers, exact-spec counters, process/cgroup swap, cgroup OOM events, and global
SwapFree. `read_bytes` is a physical-read approximation; `rchar` is logical
read activity and is never presented as physical storage traffic.

Repeated identical prompts measure combined Linux page-cache and process-global
CUDA expert-cache effects. CUDA hit/miss/upload counters prove CUDA-cache reuse,
but do not alone isolate its causal contribution. A later fresh-process/cache
policy A/B is required for causal attribution.

Verifier rejects any token/text mismatch, response-memo bypass, missing paired
request event, CPU/CUDA fallback, c368 clamp, broken cumulative-cache continuity,
zero CUDA calls/routes, missing exact-spec acceptance, counter reset, OOM, or
swap growth.
