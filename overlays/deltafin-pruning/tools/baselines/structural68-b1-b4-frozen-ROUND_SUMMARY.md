# ROUND_SUMMARY — structural68 B1 latency and B4 throughput freeze

Status: **frozen, reproducible approximate-structure baselines**. Both paths
retain 896 routed experts, two shared experts, Top-16 and FP32
activation/accumulation. They are exact against the same independent
structural68 greedy oracle, not exact against full93.

## Frozen results

| profile | steady TPS median | range | prefill median | wall median | process-read proxy GB/emitted steady token |
|---|---:|---:|---:|---:|---:|
| structural68 B1 | 0.095325 | 0.094991–0.095492 | 54.557 s | 128.198 s | 58.523 |
| structural68 row-exact B4 | 0.193977 aggregate | 0.191876–0.214164 | 98.193 s | 241.392 s | 24.619 |

B4 provides **2.0349x aggregate TPS** (+103.49%) and reduces the steady
process-read proxy per emitted token by **57.93%**. It does not improve one user's latency:
median per-request TPS is 0.048494, 49.13% below B1, and prefill is 1.80x
longer.

## Evidence gates

- B1: three fixed-prompt max-new=8 runs, all independent-oracle exact.
- B4: three complete mixed/rotated max-new=8 runs, all 4/4 rows exact.
- B4 quality: six domains have independent B1 oracles; every duplicate B4 row
  matches every token and full text.
- Encryption prompt remains exact when rotated through rows 0, 1, 2 and 3.
- Every confirmation: CUDA active, grouped fail-close=0, sync fallback=0,
  valid batch cache, process/cgroup swap=0, global SwapFree gate valid.
- Peak cgroup memory: B1 21.30–29.73 GiB; B4 31.40–77.10 GiB under the 100 GiB
  cap. The wide B4 peak range is page-cache state, not a model-state contract.

Evidence:

- `bench-results/structural68-b1-max8-20260805-r{1,2,3}`
- `bench-results/b4-row-exact-batched-max8-20260804-r1`
- `bench-results/b4-row-exact-batched-max8-rotate0-20260805-r1`
- `bench-results/b4-row-exact-batched-max8-rotate1-20260805-r1`
- `tools/baselines/b4-row-exact-batched-ROUND_SUMMARY.md`
- `tools/baselines/prune68-vs-full93-quality-ROUND_SUMMARY.md`

## Deployment split

- Single request / interactive latency: structural68 B1.
- Four concurrent equal-length requests / aggregate throughput: row-exact B4.
- Ragged input or independent EOS: fail closed and fall back to B1 until a
  separately verified scheduler exists.
- Full-quality exact default: full93; structural68 remains explicit
  approximate opt-in.

## Rollback

Disable the pruning mask for full93. Disable `K3_B4_ROW_EXACT_BATCHED` for B1.
No expert files are modified or deleted.
