# B4 exactness diagnosis — 2026-08-04

## Outcome

Structural-68 B4 bulk execution remains a performance discovery, not a
baseline.  Original B4 reaches median aggregate steady TPS 0.219826, but the
independent B1 oracle fails for the encryption row.  A new row-stable execution
mode restores all four two-token oracles while retaining one spine load per
layer.  Its first discovery reaches aggregate decode TPS 0.165454.

## Reproduction and evidence

- Original B4 audits:
  `bench-results/prune-68-b4-discovery-20260804-r3-audit`, `r4-audit`,
  `r5-audit`.
- Duplicated prompt and row rotations:
  `bench-results/b4-row-drift-duplicate-20260804-r1` and
  `b4-row-drift-rotate{0,1,2,3}-20260804-r1`.
- Independent B1 logits:
  `bench-results/b1-encryption-full-logits-20260804-r1`.
- B4 full logits, LM-head T=1:
  `bench-results/b4-lmhead-t1-audit-20260804-r1`.
- Ungrouped-prefill negative isolation:
  `bench-results/b4-prefill-ungrouped-20260804-r1`.
- Fixed runner B=1 exact control:
  `bench-results/fixed-b1-encryption-20260804-r4`.
- Per-layer B1/B4 snapshots:
  `bench-results/fixed-b1-layerdiag-20260804-r1` and
  `bench-results/b4-layerdiag-20260804-r1`.
- Row-stable B4 discoveries:
  `bench-results/b4-row-stable-20260804-r1` and
  `bench-results/b4-row-stable-max8-20260804-r1`.

## Diagnosis

1. Prompt duplication and all four row rotations produce the same divergence,
   excluding row position and cross-row cache contamination.
2. `K3_INT8_LM_HEAD_MAX_T=1` leaves logits unchanged, excluding the packed
   batched LM head.
3. Disabling grouped prefill leaves both full-vocabulary tensors unchanged,
   excluding the expert-union grouped prefill kernel.
4. Fixed-runner B=1 matches independent B1 logits byte-for-byte at both steps.
5. The first B1/B4 hidden difference appears at active layer 0: max absolute
   error `1.2666e-7`.  Repeated batch-shape-dependent GEMM/attention reductions
   amplify it across 68 active layers to final hidden max error about `0.57` and
   full-logit max error about `0.83`.

At the failed step, B1 selects token 4285 at 21.077488 over token 2061 at
20.862999.  B4 leaves token 2061 nearly unchanged at 20.864422 but lowers token
4285 to 20.762913, reversing the order.

## Row-stable PoC

`K3_B4_ROW_STABLE=1` keeps one spine materialization per layer, but executes
each request with B1 tensor shapes and independent MLA/KDA/ShortConv caches.
Expert and resident weights remain shared within the process.

- Oracle: 4/4 rows exact for max-new=2 and max-new=8.
- Max-new=8 aggregate steady TPS: 0.170558.
- Max-new=8 per-request steady TPS: 0.042639.
- Approximate B4 bulk upper bound: median 0.219826.
- Structural-68 B1 reference: about 0.0957 TPS.
- Max-new=8 steady physical read: 441.247 GB for 20 measured emitted tokens,
  about 22.06 GB/token.
- cgroup/process swap: 0; OOM/fallback: 0; max-new=8 peak: 73.93 GiB.
- Global SwapFree fell about 643 MiB in max-new=8.  Current Deltafin cgroup and
  process both report zero swap; system inspection instead shows approximately
  2.4 GiB spread across GNOME, Chrome, MCP/node, and other desktop processes.
  The run still fails the existing system-wide gate and is not promotable until
  that gate is either passed or explicitly reclassified as annotated background
  noise.

## AMPLIFICATION

- Coverage: row-stable execution removes batch-shape numerical drift across all
  resident, attention, KDA, ShortConv, MoE, tail, and LM-head operations.
- Amdahl: it retains fixed-spine and expert-residency I/O sharing, but gives up
  most cross-row matrix batching.  Aggregate TPS lands between B1 and bulk B4.
- Next PoCs:
  1. repeat max-new=8 under a clean system-wide swap gate;
  2. row-stable resident/attention path plus shared expert upload/cache reuse,
     measuring whether expert calls can be regrouped without changing each
     row's reduction order;
  3. only after full oracle success, six-domain max-new=50 quality gate and
     three rotated performance repetitions.
- Stop conditions: any row mismatch, fallback, OOM, process/cgroup swap, or
  aggregate TPS below 1.4x independent B1 rejects promotion.

## Rollback

Unset `K3_B4_ROW_STABLE`; default fixed batch returns to bulk B4 discovery.
Production exact defaults remain B1 and are unchanged.
