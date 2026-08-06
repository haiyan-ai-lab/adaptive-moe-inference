# Structural-66 B4 breakthrough discovery

Date: 2026-08-04

Classification: approximate throughput discovery. Not promoted.

## Result

- Frozen structural-68 B4 median: 0.219826 aggregate steady TPS.
- Structural-66 B4 discovery: 0.224966 aggregate steady TPS (+2.34%).
- Per-request steady TPS: 0.056242.
- TTFT: 85.806 s versus 92.303 s (-7.04%).
- Wall: 207.561 s versus 217.555 s (-4.59%).
- Physical read: 24.215 GB/emitted token versus 24.783 GB (-2.29%).
- Grouped-window wait: 59.359 s versus 67.162 s (-11.62%).
- Cgroup peak: 48.175 GiB; process/cgroup swap zero and global SwapFree
  increased.
- CUDA active, 520 calls, 174,720 routes, zero grouped/sync/direct fallback.
- Runtime proves 66 active layers, 27 skipped layers, and exact streamed-spine
  agreement with the requested layer set.

Evidence:

- `bench-results/max-throughput-66-b4-20260804-r1/result.json`
- `bench-results/max-throughput-66-b4-20260804-r1/events.jsonl`
- `bench-results/max-throughput-66-b4-20260804-r1/contract.txt`

## Quality boundary

All four short completions remain on-topic and readable. Relative to the
independent structural-68 single-row oracle, 15 token positions differ; this
includes the seven already-known B4 row-4 mismatches plus new structural-66
and batch-width drift. Separate structural-66 single-stream gates previously
passed Chinese, code, and science quality, but this B4 run remains an audited
approximate result rather than exact output evidence.

## Decision

Do not replace the frozen structural-68 B4 baseline. Discovery misses all
breakthrough promotion gates: aggregate TPS <5%, TTFT <20%, physical read
<20%, and no >=4 GiB repeatable memory reduction established against a paired
control. Stop before three-pair confirmation.

Retain structural-66 B4 as an optional Pareto point for users preferring about
4.6% shorter eight-token wall time over the frozen baseline's stronger output
stability.

Rollback: unset `K3_B4_ACTIVE_LAYERS`; runner returns to structural-68.

## AMPLIFICATION

- Coverage/Amdahl: two fewer blocks remove 2.94% of remaining structural-68
  work; +2.34% aggregate TPS is close to that bound.
- Counter-bottleneck: grouped-window wait improves 11.62%, but routed expert
  reads and remaining 66-block spine work dominate.
- Adjacent expansion: further layer deletion requires a new B4 quality oracle;
  existing 64-layer evidence is not sufficiently stable, so no blind 64-B4
  run follows.
- Combining structural-66 with shared residency is rejected: shared residency
  already failed B4 speed and consumed 63.5 GiB peak alone.
