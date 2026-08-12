# Spine preload depth1/depth2 controlled physical-read A/B

Status: harness and CPU-only verifier ready. No GPU/model campaign was started
while implementing this round.

## Purpose

Resolve whether `K3_SPINE_PRELOAD_DEPTH=2` keeps its measured TPS advantage
without increasing physical reads. Only preload depth changes. Both cells keep:

- CUDA exact mode, FP32 activation/accumulation
- 896 routed experts, 2 shared experts, Top-16
- CUDA expert cache capacity 368
- packed INT8 LM head and CUDA INT8 dequant
- exact n-gram T2 and immutable token-ID/text oracle
- expert Linux page cache allowed (`K3_PREAD_NOCACHE=0`)
- streamed spine nocache policy (`K3_SPINE_STREAM_NOCACHE=1`)
- fixed expert pread workers/depth/ring settings

## Safety and launch

Harness refuses protected workload, concurrent `kimi_run.py`, an existing tune
service, `MemAvailable <64 GiB`, wrong cgroup limits, low disk space, or an
existing evidence directory. It also fails before model load when an unrelated
same-user NVIDIA UVM compute client is present; known desktop/session clients
remain allowed. Every child rechecks those gates through `run_guarded_model.py`.

Run only through a new user service:

```bash
cd ${DELTAFIN_ROOT}
systemd-run --user --collect --wait \
  --unit=deltafin-cuda-spine-preload-read-ab-20260802-r1.service \
  -p MemoryMax=96G -p MemorySwapMax=0 \
  -- ./tools/run_cuda_spine_preload_read_ab.sh \
  bench-results/cuda-spine-preload-read-ab-20260802-r1
```

Campaign uses rotated order, 3 repetitions, 17 generated tokens, 2 warmup
decode steps, and `--keep-going`. Invalid child evidence remains visible and
does not prevent later rotated cells from being attempted.

## I/O interpretation

Authoritative per-child evidence:

- `/proc/<pid>/io` `read_bytes`: kernel-accounted storage-layer bytes; physical
  read approximation, not exact device traffic.
- `/proc/<pid>/io` `rchar`: logical read-like syscall traffic including page
  cache hits; never used as physical disk bytes.
- cgroup memory stats: file-cache bytes, refaults, swap current, OOM events.
- global `/proc/meminfo`: MemAvailable and SwapFree.

Per-run leaf `io.stat` is not delegated on this host. Parent user-slice
`io.stat` includes unrelated processes, so neither is used for acceptance. JSON
records this unavailable reason explicitly.

Kernel page cache is not flushed. Initial cache state is therefore
warm/uncontrolled. Rotated pairs reduce order bias, but results must not be
described as cold-cache measurements.

## Outputs and decision gate

Harness writes:

- `campaign.json`, `runs.jsonl`, and each raw `result.json`/events/guard file
- `spine-read-ab-evidence.json`
- `ROUND_SUMMARY.md`

Depth2 becomes eligible for another independent confirmation only when all
conditions pass:

1. Six exact valid runs; exact oracle, CUDA active, capacity exactly 368.
2. Guarded `MemoryMax=96G`, `MemorySwapMax=0`, per-child MemAvailable≥64 GiB.
3. Process and cgroup swap remain zero; global SwapFree never decreases.
4. All three paired TPS changes favor depth2, median gain ≥5%, ranges do not
   overlap.
5. All three paired physical-read changes favor depth2 and median
   `read_bytes` decreases.

Any missing `/proc` I/O counter, output mismatch, fallback, clamp, OOM, swap,
or read amplification yields `do_not_solidify`. Generated AMPLIFICATION section
queues worker-count isolation, reusable two-slot buffers, and long-lived service
confirmation only after this gate passes.

## CPU-only verification

```bash
python3 -m unittest \
  tools.test_run_cuda_spine_preload_read_ab \
  tools.test_summarize_spine_preload_read_ab -v
```
