# ROUND SUMMARY: structural-68 B4

## Outcome correction

**Not row-exact baseline eligible; approximate performance discovery only.** Three runs produced
0.216074, 0.219826, and 0.230963 aggregate steady TPS; median 0.219826 TPS.
This exceeds full-93 exact B4 by 13.47% and structural-68 B2 by 50.18%.
The performance result remains useful, but the later row-exact B4 path is the
only structural-68 fixed-batch path promoted as exact within that profile.

## Contract and evidence

- 93 physical blocks; 68 active; fixed 25-block skip mask.
- 896 routed experts, Top-16, two shared experts, FP32 activation/accumulation.
- Four equal 35-token chat rows; eight output tokens; warmup two decode steps.
- CUDA active; no direct/grouped/sync fallback; batch cache state valid.
- Physical reads: median 24.783 GB per emitted steady token.
- Cgroup peak: 25.68--26.03 GiB. Process/cgroup swap zero; global SwapFree rose.
- Evidence: `bench-results/prune-68-b4-discovery-20260804-r3-audit` through `r5-audit`.

## Quality boundary

Three rows matched independent structural-68 greedy oracles. Fourth row
diverged after its first token in all three runs, but deterministically produced
the semantically valid text `加密通过将数据转换为不可读格式`. Therefore this
profile is not exact-within-68. Audit mode records divergence; it never silently
claims exactness. Use the frozen row-exact B4 contract for profile-relative
exactness, or full-93 exact B4 for the full-model exact fallback.

## Amplification

- Coverage: removing 25 blocks reduces both fixed spine and expert work for all
  four requests. B4 further amortizes fixed spine and expert union across rows.
- Current limiter: per-request steady TPS is only 0.054957; bulk gain trades
  latency for aggregate throughput. Fixed equal lengths also prevent production
  ragged admission.
- Next PoCs: (1) locate batch-size numerical drift at the first divergent layer;
  (2) B4 ragged/paged state with per-row oracle audit; (3) layer-ready I/O and
  compute overlap. Stop each unless aggregate gain is at least 5% or wait time
  falls at least 20% without new quality/resource failures.
- Exact and approximate remain separate. No combination is promoted without a
  new three-run confirmation.

## Run and rollback

Run only with user systemd `MemoryMax=96G`, `MemorySwapMax=0`:

```bash
systemd-run --user --unit=deltafin-max-throughput-68-b4 \
  --property=MemoryMax=96G --property=MemorySwapMax=0 --collect \
  /usr/bin/bash tools/run_max_throughput_68_b4.sh
```

Rollback: full-93 exact B4 for exact bulk; structural-68 B2 for lower latency;
single-stream baseline for one request.
