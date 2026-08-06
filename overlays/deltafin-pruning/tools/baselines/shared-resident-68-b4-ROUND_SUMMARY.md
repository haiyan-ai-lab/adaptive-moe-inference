# Structural-68 B4 shared-resident discovery

Date: 2026-08-04

Classification: approximate throughput discovery. Not promoted.

## Result

- Frozen structural-68 B4 median: 0.219826 aggregate steady TPS.
- Shared-preloaded discovery: 0.219310 aggregate steady TPS (-0.24%).
- TTFT: 92.468 s versus 92.286 s frozen median (+0.20%).
- Wall: 230.565 s versus 217.555 s (+5.98%).
- Physical read: 22.274 GB/emitted token versus 24.783 GB (-10.12%).
- Grouped-window wait: 64.160 s versus 67.162 s (-4.47%).
- Cgroup peak: 63.527 GiB versus 25.703 GiB representative baseline.
- Startup-to-shared-ready: 11.407 s, reported separately from request TTFT.
- Shared cache: 8,854,685,696 bytes, 402 entries, 67 layers, 3,216 hits,
  70,837,485,568 hit bytes, zero rejection.
- CUDA active, zero grouped/sync/direct fallback, process/cgroup swap zero,
  global SwapFree increased.
- Output exactly matches frozen B4 behavior: three independent rows match;
  row 4 retains the same deterministic seven-token numerical divergence and
  the same semantically valid completion.

Evidence:

- `bench-results/max-throughput-68-b4-shared-20260804-r2/result.json`
- `bench-results/max-throughput-68-b4-shared-20260804-r2/events.jsonl`
- `bench-results/max-throughput-68-b4-shared-20260804-r2/contract.txt`

`r1` is `INVALID_NOOP`: the B4 shell contract did not pass the external
shared-resident variables. Its result is preserved but cannot measure this
candidate.

## Decision

Reject shared residency from B4 default. It clears the physical-read trigger
but misses both speed gates: TPS is flat and grouped-window wait does not fall
10%. The large memory increase also removes safe headroom under the 96 GiB
service limit. Stop before three-pair confirmation.

Rollback: unset `K3_SHARED_RESIDENT_GB`,
`K3_REQUIRE_SHARED_RESIDENT_BYTES`, and `K3_B4_PREWARM_SHARED`.

## AMPLIFICATION

- Coverage: all 67 active MoE layers and all two shared experts; logical hits
  prove full deterministic reuse.
- Amdahl limit: B4 already shares work across four requests. Removing 10.12%
  physical bytes changes grouped-window wait only 4.47%, so shared reads are no
  longer the dominant B4 critical path.
- Counter-pressure: anonymous resident bytes plus retained file cache raise
  cgroup peak by about 37.8 GiB; shared-hit copies consume 4.458 s.
- Adjacent scope: retain this feature for long single-stream or long-lived B1
  services where the prior paired campaign measured a repeatable decode gain.
- Do not combine it with B4 hot-expert/cache experiments until a zero-copy
  shared direct-view removes the memory duplication and shows at least 20%
  critical-wait or 5% aggregate-TPS improvement in one discovery.
