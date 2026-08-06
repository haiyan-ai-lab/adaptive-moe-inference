# Full93 shared-expert resident exact promotion

Status: **promoted exact performance component**.  Keep side-stream overlap
disabled.  Final combined release still requires its six-domain quality suite.

## Outcome

Campaign `bench-results/full93-shared-resident-confirm-20260805-r2` used three
rotated sequential/resident pairs.  All six runs matched token IDs
`[17374, 13, 646, 606, 142957, 37092]` and text
` Paris. The Eiffel Tower` exactly.  Runtime proved full93, 896 routed experts,
2 shared experts, Top-16, FP32 activation/accumulation, CUDA active, c368, all
92 per-layer cache quotas, zero CUDA fallback, and zero process/cgroup swap.

| Metric | Sequential | Shared resident | Paired result |
|---|---:|---:|---:|
| steady TPS, median | 0.0723984 | 0.0784961 | **+10.27% paired median; 3/3 beneficial** |
| physical read/token, median | 67.358 GB | 55.760 GB | **-17.31% paired median** |
| preload wait | — | — | **-36.15% paired median** |
| prefill | 30.886 s | 29.387 s | -4.85% aggregate median |
| process HWM | about 6.18 GB | about 18.34 GB | expected 11.324 GiB resident cost |

Resident contract: 12,158,672,896 bytes, 552 packed entries, 92 layers.
Systemd limits: `MemoryMax=100G`, `MemorySwapMax=0`.  The campaign service
peaked below the hard limit and had no OOM event.

## Configuration

```bash
export K3_INT8_SHARED_EXPERTS=1
export K3_INT8_SHARED_OVERLAP=0
export K3_SHARED_RESIDENT_GB=12
export K3_PREWARM_SHARED_RESIDENT=1
export K3_SHARED_RESIDENT_PREWARM_NOCACHE=1
export K3_REQUIRE_SHARED_RESIDENT_BYTES=12158672896
export K3_REQUIRE_SHARED_RESIDENT_ENTRIES=552
export K3_REQUIRE_SHARED_RESIDENT_LAYERS=92
```

Keep existing exact winners: grouped Prefill G4/S4, c368, CUDA INT8 dequant,
and packed INT8 LM head.  Service readiness must wait until the three resident
requirements pass.  Startup/prewarm cost remains deployment cost; do not fold
it into ready-state request TTFT.

## Rejected factor

`K3_INT8_SHARED_OVERLAP=1` remains experimental only.  Factorial evidence in
`bench-results/full93-shared-factorial-20260805-r2` showed overlap-only about
neutral and resident+overlap slower than resident-only.  Do not combine it with
the promoted baseline.

## Benchmark isolation

The first confirmation was invalid because prior cells left roughly 80–90 GB
of routed-expert page cache, reducing free UMA memory and clamping CUDA expert
capacity.  The valid campaign used scoped `POSIX_FADV_DONTNEED` only on flat
`k3-experts` files before each child.  This is benchmark isolation, not a
production startup requirement.  Production still fails closed unless shared
residency is complete and actual CUDA cache capacity is 368.

## AMPLIFICATION

- Coverage: two shared experts run on every MoE layer and every token.
- Amdahl result: removing their repeated I/O raises decode TPS 10.27%; routed
  expert supply, fixed spine work, and expert fetch now dominate.
- Reinvestment: resident cost already consumes 11.324 GiB.  Do not add generic
  spine cache or overlap.  Next independent high-leverage work is FlashKDA KAT,
  representative WarpDecode KAT, then KDA-aware prefix cache.
- Stop rule: any future combination that clamps c368, swaps, changes output, or
  fails to add at least 5% end-to-end performance is rejected.

## Evidence

- `bench-results/full93-shared-resident-confirm-20260805-r2/paired-analysis.json`
- `bench-results/full93-shared-resident-confirm-20260805-r2/paired-runs.csv`
- `bench-results/full93-shared-factorial-20260805-r2`
- `bench-results/full93-shared-overlap-kat-20260805-r1/kat.json`

Rollback: unset the resident variables or set their byte/entry/layer
requirements and `K3_SHARED_RESIDENT_GB` to zero.  Keep
`K3_INT8_SHARED_OVERLAP=0`.
